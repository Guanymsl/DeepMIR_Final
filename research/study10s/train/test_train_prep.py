"""CPU tests for the 10-s training prep (configs, credit-off, 10-bin frame map, RM plug-in with MockRM, wrapper
guards, screening rules). No GPU, no ACE-Step weights. Run: python ../rm/minitest.py test_train_prep.py"""
import copy
import inspect
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "rm"))
import reward_adapter as ra  # noqa: E402
import screen_rules as sr  # noqa: E402
import train10 as t10  # noqa: E402

TNFT = t10.DEFAULT_TNFT
STD = json.loads((TNFT / "configs/standard_nft.json").read_text())
_train = None


def train_mod():
    global _train
    if _train is None:
        _train = t10.import_train(TNFT)
    return _train


def tone(amp, seconds=10.0, sr=48000):
    t = np.arange(int(seconds * sr)) / sr
    x = (amp * np.sin(2 * np.pi * 330 * t)).astype(np.float32)
    return np.stack([x, x])


def test_configs_derived_from_standard_with_only_allowed_diffs():
    import hashlib
    assert hashlib.sha256((TNFT / "configs/standard_nft.json").read_bytes()).hexdigest() == t10.STANDARD_NFT_SHA256
    for arm in ("A3", "A1"):
        cfg = t10.load_config(arm)
        t10.check_config(cfg, arm, STD)
        diffs = {k for k in STD if cfg.get(k) != STD[k]}
        assert diffs <= t10.ALLOWED_DIFFS and "duration" in diffs and cfg["duration"] == 10.0
        assert not {"method", "placebo", "reward"} & set(cfg)      # train.py overwrites these keys
    a3, a1 = t10.load_config("A3"), t10.load_config("A1")
    same = {k for k in a3 if k not in ("arm", "method_expected")}
    assert all(a3[k] == a1[k] for k in same)                         # A3 and A1 share everything else
    assert a1["ddpo_passes"] == 2 and a1["ddpo_clip"] == 1e-4 and a1["ddpo_kl_beta"] == 0.04


def test_check_config_rejects_30s_and_temporal_credit():
    base = t10.load_config("A3")
    for bad in ({"duration": 30.0}, {"lambda_local": 1.0}, {"lambda_schedule": {"mode": "step", "knots": [[1, 0.5]]}},
                {"smoothing": "coarse_multiscale"}, {"mapping": "projection"}, {"reward_noise": {"kind": "x"}},
                {"prompts_per_update": 2}, {"credit_resolution_seconds": 10}, {"validation_pool": "pilot_val"},
                {"reward_checkpoint": "outputs/checkpoints/rm/rm_head.pt"}):
        with pytest.raises(ValueError):
            t10.check_config({**base, **bad}, "A3", STD)
    with pytest.raises(ValueError):
        t10.check_config(t10.load_config("A1"), "A3", STD)           # arm/method mismatch


def test_reviewed_trainer_sources_unchanged():
    info = t10.check_sources(TNFT, allow_drift=False)
    assert info["drift"] == {}


def test_bridge_scalar_gives_whole_clip_credit_with_10_bins():
    tr = train_mod()
    rm = ra.MockRM("rms")
    bridge = ra.TrainRewardBridge(rm, 10.0)
    audio = [torch.from_numpy(tone(a))[None] for a in (0.02, 0.05, 0.1, 0.3)]
    rows = [bridge(x, sample_rate=48000) for x in audio]               # train.py: one clip per call
    raw_r, raw_m = torch.stack([b.values[0] for b in rows]), torch.stack([b.mask[0] for b in rows])
    r, mask = tr.aggregate(raw_r, raw_m, 1)
    assert r.shape == (4, 10) and mask.all()
    frames = 250                                                       # 10 s x 25 latent frames/s
    mass = tr.frame_mass(10, frames, duration=10.0, bin_seconds=1).expand_as(r)
    assert torch.allclose(mass[0], torch.full((10,), 0.1))
    scal = torch.tensor(rm.score(torch.cat(audio), 48000), dtype=torch.float32)
    for strength in (0.0, 1.0):                                       # 'standard' ignores lambda entirely
        w, st = tr.credit_weights(r, mask, mass, method="standard", strength=strength, adv_clip=5.0, mapping="clip")
        assert torch.allclose(st["global_reward"], scal, atol=1e-6)
        assert st["local_advantage"].abs().max() == 0
        assert torch.allclose(w, st["global_weight"][:, None].expand_as(w))   # one weight per clip
        assert float(w.std(-1, unbiased=False).max()) == 0.0           # train.py logs this as temporal_weight_sd
    fw, fmask = tr.frame_map(w, frames, 10.0, mask, bin_seconds=1)
    assert fw.shape == (4, 250) and fmask.all()
    assert torch.allclose(fw, w[:, :1].expand(-1, 250))
    idx, _, _ = __import__("tnft.credit", fromlist=["temporal_indices"]).temporal_indices(10, frames, 10.0, 1)
    assert torch.equal(torch.bincount(idx), torch.full((10,), 25))     # 25 frames per 1-s bin


def test_ddpo_credit_off_by_construction():
    tr = train_mod()
    import tnft.ddpo as dd
    assert tr.DDPO_CREDIT["ddpo"] == "standard"
    assert 'lam = 0. if method == "ddpo"' in inspect.getsource(dd.train_group)
    from gcca.ace_step.blocks import block_bounds
    b = block_bounds(250, int(10.0))                                    # DDPOGenerator.n_blocks = int(duration)
    assert len(b) == 10 and all(e - s == 25 for s, e in b)


def test_resolve_records_adapter_and_lr(tmp_path):
    rm = ra.MockRM("rms")
    cfg = t10.resolve("A1", 3e-4, 7, 160, rm, TNFT)
    assert cfg["learning_rate"] == 3e-4 and cfg["seed"] == 7 and cfg["updates"] == 160
    assert cfg["reward_adapter"]["label"] == "SYNTHETIC" and cfg["reward_adapter"]["preprocess"]["duration_s"] == 10.0
    assert cfg["wrapper"]["source_drift"] == []
    with pytest.raises(ValueError):
        t10.resolve("A3", None, 7, 160, rm, TNFT)
    p = tmp_path / "x.json"
    t10.write_resolved(cfg, p, resume=False)
    t10.write_resolved(cfg, p, resume=True)                             # identical -> fine
    cfg2 = copy.deepcopy(cfg)
    cfg2["learning_rate"] = 6e-4
    with pytest.raises(RuntimeError):
        t10.write_resolved(cfg2, p, resume=True)                        # changed lr on resume refused


def test_wrapper_refuses_non_main_rm():
    for rm in ("mock", "mock_random"):
        with pytest.raises(SystemExit):
            t10.main(["--arm", "A3", "--lr", "4e-5", "--rm", rm, "--tag", "s10_A3"])
        with pytest.raises(SystemExit):
            t10.main(["--arm", "A3", "--lr", "4e-5", "--rm", rm, "--tag", "notsmoke", "--smoke"])
    # TeamRM was a stub (NotImplementedError) before M3 arrived; the M3 adapter refuses to build without a
    # Robust_RM checkout (ROBUST_RM_REPO), and with one it still needs --rm-freeze (SystemExit): never trains unvalidated
    with pytest.raises((NotImplementedError, FileNotFoundError, SystemExit)):
        t10.main(["--arm", "A3", "--lr", "4e-5", "--rm", "team", "--tag", "s10_A3"])


def test_caption_tap_and_kl_wrapper():
    tap = ra.CaptionTap()

    class G:
        def sample(self, caption, seeds, old=True):
            return ("s", caption, seeds, old)

        def trajectory(self, caption, seed):
            return ("t", caption, seed)
    T = t10.tapped(G, tap)
    g = T()
    assert g.sample("cap A", [1]) == ("s", "cap A", [1], True) and tap.caption == "cap A"
    assert g.trajectory("cap B", 2) == ("t", "cap B", 2) and tap.caption == "cap B"
    w = t10.ddpo_kl_as_reference_deviation(lambda *a, **k: {"ddpo_reference_transition_kl": 0.01, "loss": 1.0})
    m = w()
    assert m["reference_deviation"] == 0.01 and m["loss"] == 1.0
    # train.py builds the DDPO row as {..., 'reference_deviation': None, ..., **ddpo_metrics}: the wrapper value wins
    row = {"reference_deviation": None, **m}
    assert row["reference_deviation"] == 0.01


def test_screen_flags_and_selection():
    flat = [{"update": i + 1, "reference_deviation": 1.5e-4, "R_mean": 0., "gradient_norm": .01,
             "saturation_ratio": 0.} for i in range(160)]
    assert "NOT_MOVING" in sr.flags(flat, "A3")["flags"]
    moving = [dict(r, reference_deviation=1.5e-4 * (1 + i / 40)) for i, r in enumerate(flat)]
    assert sr.flags(moving, "A3")["flags"] == []
    dd = [{"update": i + 1, "ddpo_reference_transition_kl": 1.5e-4, "ddpo_clip_fraction": 0.0, "R_mean": 0.,
           "gradient_norm": .01} for i in range(160)]
    assert "NOT_MOVING" in sr.flags(dd, "A1")["flags"]                  # the earlier lr-1e-5 DDPO failure mode
    dd2 = [dict(r, ddpo_reference_transition_kl=7e-4, ddpo_clip_fraction=0.048) for r in dd]
    assert sr.flags(dd2, "A1")["flags"] == []
    dd3 = [dict(r, ddpo_reference_transition_kl=0.03) for r in dd]
    assert "UNSTABLE" in sr.flags(dd3, "A1")["flags"]
    rng = np.random.default_rng(0)
    runs = {1e-5: {"flags": ["NOT_MOVING"], "delta": rng.normal(0, 1, 64), "guard_ok": True},
            4e-5: {"flags": [], "delta": rng.normal(.30, 1, 64), "guard_ok": True},
            1e-4: {"flags": [], "delta": rng.normal(.32, 1, 64), "guard_ok": True}}
    s = sr.select_lr(runs, B=2000)
    assert s["selected"] == 4e-5                                         # CI of the difference includes 0
    assert sr.select_lr({1e-5: {"flags": ["NOT_MOVING"], "delta": [0.], "guard_ok": True}})["selected"] is None


def test_screen_v2_guard_missing_and_three_way_tie():
    rng = np.random.default_rng(1)
    d = rng.normal(.5, 1, 80)
    # v2: a run without an explicit guard result is ineligible
    s = sr.select_lr({4e-5: {"flags": [], "delta": d}}, B=500)
    assert s["selected"] is None and s["guard_missing"] == [4e-5]
    # v2: the smallest lr tied with the best is chosen even when it is not the runner-up
    base = rng.normal(0, 1, 80)
    runs = {1e-4: {"flags": [], "delta": base + 0.40, "guard_ok": True},
            6e-4: {"flags": [], "delta": base + 0.39 + rng.normal(0, .3, 80), "guard_ok": True},  # runner-up, tied
            1e-5: {"flags": [], "delta": base + 0.38 + rng.normal(0, .3, 80), "guard_ok": True}}  # third, tied
    s = sr.select_lr(runs, B=2000)
    assert set(s["tied_with_best"]) == {6e-4, 1e-5} and s["selected"] == 1e-5
    # v2: A3 first window skips update 1 (zero deviation at init)
    rows = [{"update": 1, "reference_deviation": 0.0, "R_mean": 0., "gradient_norm": .01, "saturation_ratio": 0.}] + \
           [{"update": i + 2, "reference_deviation": 1.5e-4, "R_mean": 0., "gradient_norm": .01,
             "saturation_ratio": 0.} for i in range(159)]
    assert sr.flags(rows, "A3")["refdev_first20"] == pytest.approx(1.5e-4)


def test_train_instr_pool_derivation(tmp_path, monkeypatch):
    import hashlib as hl
    pdir = tmp_path / "data/manifests/prompts"; pdir.mkdir(parents=True)
    rows = [{"example_id": "a_1", "ytid": "a", "caption": "A male vocalist sings over guitar."},
            {"example_id": "b_1", "ytid": "b", "caption": "Solo piano. There are no vocals."},
            {"example_id": "c_1", "ytid": "c", "caption": "Ambient synth pad with soft drums."}]
    (pdir / "policy_train.json").write_text(json.dumps(rows), encoding="utf-8")
    with pytest.raises(RuntimeError):                                  # pinned real id hash does not match fake data
        t10.ensure_train_instr_pool(tmp_path)
    monkeypatch.setattr(t10, "TRAIN_INSTR_IDS_SHA256", hl.sha256("b_1\nc_1".encode()).hexdigest())
    keep = [rows[1], rows[2]]
    monkeypatch.setattr(t10, "TRAIN_INSTR_FILE_SHA256",
                        hl.sha256((json.dumps(keep, ensure_ascii=False, indent=1) + "\n").encode()).hexdigest())
    info = t10.ensure_train_instr_pool(tmp_path)
    assert info["n"] == 2 and (pdir / "study10s_train_instr_v2.json").exists()
    assert t10.ensure_train_instr_pool(tmp_path)["file_sha256"] == info["file_sha256"]   # idempotent
    (pdir / "study10s_train_instr_v2.json").write_text("[]", encoding="utf-8")
    with pytest.raises(RuntimeError):                                  # an existing different copy is never overwritten
        t10.ensure_train_instr_pool(tmp_path)
    cfg = t10.load_config("A3"); assert cfg["prompt_pool"] == "study10s_train_instr_v2"


def test_main_rm_requires_matching_freeze(tmp_path):
    import rm_validation as rv
    w = tmp_path / "w.bin"
    w.write_bytes(b"v1")

    class MainMock(ra.MockRM):
        label = "MAIN"
    args = ["--arm", "A3", "--lr", "4e-5", "--rm", "team", "--tag", "s10_A3_x", "--resolved-dir", str(tmp_path)]
    with pytest.raises(SystemExit):
        t10.main(args, adapter=MainMock(weights_path=w))                 # no FREEZE.json
    rv.freeze(MainMock(weights_path=w), None, tmp_path, {})
    w.write_bytes(b"v2")                                                 # weights changed after freezing
    with pytest.raises(SystemExit):
        t10.main(args + ["--rm-freeze", str(tmp_path / "FREEZE.json")], adapter=MainMock(weights_path=w))
    assert not (tmp_path / "s10_A3_x.json").exists()                    # refused before anything was written


def test_screen_v21_fail_closed():
    base = [{"update": i + 1, "reference_deviation": 1.5e-4 * (1 + i / 40), "R_mean": 0., "gradient_norm": .01,
             "saturation_ratio": 0.} for i in range(160)]
    assert sr.flags(base[:60], "A3")["flags"] == ["INCOMPLETE"]                     # truncated run is flagged
    nodev = [{k: v for k, v in r.items() if k != "reference_deviation"} for r in base]
    assert "MISSING_METRIC" in sr.flags(nodev, "A3")["flags"]
    dd = [{"update": i + 1, "R_mean": 0., "gradient_norm": .01} for i in range(160)]   # no KL / clip columns
    assert "MISSING_METRIC" in sr.flags(dd, "A1")["flags"]
    dup = base + [dict(base[-1])]                                                   # duplicate row: window unchanged
    assert sr.flags(dup, "A3")["refdev_last20"] == pytest.approx(sr.flags(base, "A3")["refdev_last20"])
    rng = np.random.default_rng(2)
    d = rng.normal(.3, 1, 78)
    nan = d.copy(); nan[3] = np.nan
    s = sr.select_lr({4e-5: {"flags": [], "delta": nan, "guard_ok": True},
                      1e-4: {"flags": [], "delta": d, "guard_ok": np.bool_(True)}}, B=500)
    assert s["selected"] == 1e-4 and s["non_finite_delta"] == [4e-5]               # NaN run never selected
    s = sr.select_lr({4e-5: {"flags": [], "delta": d[:70], "guard_ok": True},
                      1e-4: {"flags": [], "delta": d, "guard_ok": True}}, B=500)
    assert s["selected"] is None and s["reason"].startswith("UNPAIRED")


def test_score_dir_refuses_wrong_split(tmp_path):
    import score_dir
    for n in ("aaaaaaaaaaa_30_k0.wav", "bbbbbbbbbbb_10_k0.wav"):
        (tmp_path / n).write_bytes(b"")
    with pytest.raises(SystemExit):
        score_dir.main(["--dir", str(tmp_path), "--rm", "mock", "--out", str(tmp_path / "o.json"), "--reference-ok",
                        "--expect-split", "dev_screen_instr_v2"], adapter=ra.MockRM())
