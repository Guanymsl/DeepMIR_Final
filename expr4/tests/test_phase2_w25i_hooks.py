"""Wave 25i training hooks (ext/docs/PHASE2_W25I_PREREG.md): stratified timesteps and the M3 spectral-support
reward correction (RC) in ext/train_variant.py, plus the five wave-25i YAMLs and their ORDER entries.
CPU only (fake policy + mock reward for the trainer tests). NOT results."""
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

import common as C
from ext import train_variant as TV
import test_ext_train_helpers as H

EXP = Path(__file__).resolve().parents[1] / "ext" / "experiments"
RC = {"kind": "spectral_band", "feature": "log2_rolloff85", "lo": 9.7243, "hi": 12.7784, "kappa": 1.0}
ARMS = {"P2_WS2_ctrl_weak_s42_u200": {}, "P2_WS2_strong_s42_u200": {"nft.reference_coefficient": 1.0},
        "P2_WS2_RC_s42_u200": {"reward_correction": RC}, "P2_WS2_TS_s42_u200": {"timestep_sampling": "stratified"}}
SMOKE = "P2_WS2_hook_smoke"
PRIORITY = {SMOKE: 57, "P2_WS2_ctrl_weak_s42_u200": 58, "P2_WS2_RC_s42_u200": 59, "P2_WS2_strong_s42_u200": 60,
            "P2_WS2_TS_s42_u200": 61}
needs_tree = pytest.mark.skipif(not H.READY, reason="GCCA project (gcca_experiment) not found; set GCCA_ROOT")


def _load(i):
    return yaml.safe_load((EXP / f"{i}.yaml").read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------------------------------- stratified
def test_strata_boundaries():
    assert TV.strata(50, 4) == [0, 12, 25, 37, 50]
    assert TV.strata(50, 1) == [0, 50] and TV.strata(50, 50) == list(range(51))
    with pytest.raises(ValueError):
        TV.strata(50, 51)
    with pytest.raises(ValueError):
        TV.strata(50, 0)


def test_stratified_draws_one_per_stratum_and_cover_each_stratum():
    seen = [set() for _ in range(4)]
    b = TV.strata(50, 4)
    for s in range(3000):
        ts = TV.stratified_timesteps(50, 4, torch.Generator().manual_seed(s))
        assert ts == sorted(ts) and len(ts) == 4
        for i, t in enumerate(ts):
            assert b[i] <= t < b[i + 1]
            seen[i].add(t)
        assert ts == TV.stratified_timesteps(50, 4, torch.Generator().manual_seed(s))      # deterministic
    assert seen == [set(range(b[i], b[i + 1])) for i in range(4)]                         # uniform support
    assert TV.stratified_timesteps(50, 50, torch.Generator().manual_seed(1)) == list(range(50))


# ---------------------------------------------------------------------------------------------------- overrides
def test_timestep_sampling_override(tmp_path):
    full = C.load_config(root=tmp_path)
    formal = C.train_fingerprint(full)
    for m in C.METHODS:
        u = TV.apply_overrides(full, m, {"timestep_sampling": "uniform"}, n_train=200)
        assert u["train"] == full["train"] and C.train_fingerprint(u) == formal         # formal value = no change
        s = TV.apply_overrides(full, m, {"timestep_sampling": "stratified"}, n_train=200)
        assert s["train"]["ext"] == {"timestep_sampling": "stratified", "changed": ["timestep_sampling"]}
        assert C.train_fingerprint(s) != formal
        assert TV.expected_counts(s) == TV.expected_counts(u)
        with pytest.raises(ValueError, match="timestep_sampling"):
            TV.apply_overrides(full, m, {"timestep_sampling": "sobol"}, n_train=200)


def test_reward_correction_override(tmp_path):
    full = C.load_config(root=tmp_path)
    formal = C.train_fingerprint(full)
    o = TV.apply_overrides(full, "diffusion_nft", {"reward_correction": dict(RC)}, n_train=200)
    assert o["train"]["ext"] == {"reward_correction": RC, "changed": ["reward_correction"]}
    assert C.train_fingerprint(o) != formal
    assert TV.expected_counts(o) == TV.expected_counts(full)
    k2 = TV.apply_overrides(full, "diffusion_nft", {"reward_correction": dict(RC, kappa=2.0)}, n_train=200)
    assert C.train_fingerprint(k2) != C.train_fingerprint(o)
    ints = TV.apply_overrides(full, "diffusion_nft", {"reward_correction": dict(RC, kappa=1)}, n_train=200)
    assert C.train_fingerprint(ints) == C.train_fingerprint(o)                          # 1 and 1.0 resolve alike
    bad = [dict(RC, kind="spectral_shift"), dict(RC, feature="centroid"), dict(RC, extra=1),
           {k: v for k, v in RC.items() if k != "kappa"}, dict(RC, lo=12.7784), dict(RC, lo=13.0),
           dict(RC, kappa=0.0), dict(RC, kappa=-1.0), dict(RC, kappa=float("nan")), dict(RC, hi=float("inf")),
           dict(RC, kappa=True), dict(RC, lo="9.7"), "spectral_band", None]
    for b in bad:
        with pytest.raises(ValueError, match="reward_correction"):
            TV.apply_overrides(full, "diffusion_nft", {"reward_correction": b}, n_train=200)
    for other in ({"adaptive_g": {}}, {"prompt_sampling": "difficulty"}):
        with pytest.raises(ValueError, match="reward_correction"):
            TV.apply_overrides(full, "diffusion_nft", {"reward_correction": dict(RC), **other}, n_train=200)


# ---------------------------------------------------------------------------------------------------- RC math
def test_spectral_band_correction_math():
    R = [0.5, -0.2, 0.1, 0.3, -1.0]
    phi = [9.0, 10.0, 13.5, float("nan"), 12.7784]
    out = TV.spectral_band_correction(R, phi, RC)
    want_d = [9.7243 - 9.0, 0.0, 13.5 - 12.7784, 0.0, 0.0]
    assert np.allclose(out["penalty"], want_d, rtol=0, atol=1e-12)
    assert np.allclose(out["reward_corrected"], np.asarray(R) - 1.0 * np.asarray(want_d), rtol=0, atol=1e-12)
    assert out["phi_nan"] == 1 and math.isnan(out["phi"][3]) and out["reward_corrected"][3] == R[3]
    k3 = TV.spectral_band_correction(R, phi, dict(RC, kappa=3.0))
    assert np.allclose(k3["reward_corrected"], np.asarray(R) - 3.0 * np.asarray(want_d), rtol=0, atol=1e-12)
    with pytest.raises(ValueError):
        TV.spectral_band_correction(R, phi[:3], RC)


def test_phi_reproduces_the_offline_per_clip_path(tmp_path):
    """phi on the in-memory [C, N] float32 rollout = log2(rolloff85_hz + 1) of ext/score.score_set on the FLOAT WAV
    the generator writes (load_wave -> channel mean -> eval.spectral_metrics with the eval config), bit for bit."""
    import eval as EV
    import train as T
    from ext import score as S
    cfg = C.load_config(root=tmp_path)
    sr = int(cfg["sample_rate"])
    g = torch.Generator().manual_seed(7)
    n = sr * 3
    t = torch.arange(n) / sr
    tone = 0.3 * torch.sin(2 * torch.pi * 220 * t) + 0.05 * torch.randn(n, generator=g)
    waves = [torch.stack([tone, 0.5 * tone + 0.1 * torch.randn(n, generator=g)]).float(),
             torch.stack([0.2 * torch.randn(n, generator=g), 0.2 * torch.randn(n, generator=g)]).float(),
             torch.zeros(2, n)]                                                         # silent: rolloff NaN
    got = TV.log2_rolloff85(waves, sr, cfg)
    sc = EV.C.eval_cfg(cfg)["spectral"]
    for i, w in enumerate(waves):
        p = tmp_path / f"c{i}.wav"
        T.write_wav(p, w, sr, "FLOAT")
        x, sr2 = S.load_wave(p)
        off = EV.spectral_metrics(x.mean(axis=0), sr2, sc)["rolloff85_hz"]
        want = math.log2(off + 1.0)
        assert (math.isnan(want) and math.isnan(got[i])) or got[i] == want, (i, got[i], want)
    assert np.isfinite(got[:2]).all() and math.isnan(got[2])


# ---------------------------------------------------------------------------------------------------- trainer
@pytest.fixture
def tree(tmp_path_factory, tmp_path, monkeypatch):
    base = tmp_path_factory.getbasetemp() / "ext_train_formal"
    base.mkdir(exist_ok=True)
    return H.formal_tree(base, monkeypatch, tmp_path)


def _floats(cell):
    return [float(v) if v != "" else float("nan") for v in cell.split(";")]


@needs_tree
def test_stratified_timesteps_through_the_trainer(tree):
    import reward as RW
    import train as T
    cfg, pol = tree
    for m in C.METHODS:
        ft = T.Trainer(cfg, m, pol, RW.MockReward())
        for ov, salt in (({"timestep_sampling": "stratified"}, ()), ({"timestep_sampling": "stratified", "seed": 43},
                                                                      ("s43",))):
            sc = TV.apply_overrides(cfg, m, ov)
            et = TV.ExtTrainer(dict(sc, _run_dir=str(cfg["root"] + f"/ext/S{len(salt)}/run")), m, pol, RW.MockReward())
            differs = False
            for r in (1, 2, 3, 4, 5):
                ts = et.timesteps(r)
                assert ts == [TV.stratified_timesteps(50, 4, torch.Generator().manual_seed(
                    C.seed_for("expr4_train", *salt, r, k, "timestep"))) for k in range(4)]
                assert all(len({TV.stratum(t, 50, 4) for t in clip}) == 4 for clip in ts)
                differs |= ts != ft.timesteps(r)
            assert differs
            assert et.round_seeds(1) == ([C.seed_for("expr4_train", "s43", 1, k) for k in range(4)] if salt
                                         else ft.round_seeds(1))


@needs_tree
def test_rc_advantages_use_corrected_rewards_and_log_raw_m3(tree, monkeypatch):
    import reward as RW
    from algorithms import group_advantages
    cfg, pol = tree
    root = C.root(cfg)
    phis = np.array([8.0, 10.0, 11.0, 14.0])
    monkeypatch.setattr(TV, "log2_rolloff85", lambda waves, sr, c: phis[: len(waves)].copy())
    st = TV.run(cfg, H.exp("T00_rc", "diffusion_nft", {"reward_correction": dict(RC)}), root / "ext" / "T00_rc",
                policy=pol, reward=RW.MockReward(), evd_fn=H.EvdStub())
    assert st["state"] == "PASS", st["failed"]
    rows = C.read_csv(root / "ext" / "T00_rc" / "run" / "training_log.csv")
    assert all(f in rows[0] for f in TV.RC_FIELDS)
    eps = float(cfg["train"]["advantage"]["eps"])
    d = np.maximum(0, RC["lo"] - phis) + np.maximum(0, phis - RC["hi"])
    for r in rows:
        raw = np.asarray(_floats(r["raw_rewards"]))
        assert float(r["reward_mean"]) == float(np.mean(raw))                           # logged reward = raw M3
        assert np.allclose(_floats(r["phi_log2_rolloff85"]), phis) and int(r["rc_phi_nan"]) == 0
        assert np.allclose(_floats(r["rc_penalty"]), d, rtol=0, atol=1e-12)
        rc = np.asarray(_floats(r["reward_corrected"]))
        assert np.allclose(rc, raw - RC["kappa"] * d, rtol=0, atol=1e-12)
        a_rc = group_advantages(rc, eps)[0].tolist()
        assert _floats(r["advantage_values"]) == a_rc
        assert [float(r[f"advantage_{k}"]) for k in range(4)] == a_rc
        assert not np.allclose(a_rc, group_advantages(raw, eps)[0].numpy())
    # no RC: the formal columns only
    st = TV.run(cfg, H.exp("T00_norc", "diffusion_nft", {"timestep_sampling": "stratified"}),
                root / "ext" / "T00_norc", policy=pol, reward=RW.MockReward(), evd_fn=H.EvdStub())
    assert st["state"] == "PASS", st["failed"]
    rows = C.read_csv(root / "ext" / "T00_norc" / "run" / "training_log.csv")
    assert not any(f in rows[0] for f in TV.RC_FIELDS)
    assert list(rows[0]) == list(TV.ExtTrainer.LOG_FIELDS)
    for r in rows:
        assert all(len({TV.stratum(int(t), 50, 4) for t in clip.split(",")}) == 4 for clip in r["timesteps"].split("|"))


@needs_tree
def test_rc_real_phi_on_rollout_audio(tree):
    """Without a stub: phi of the fake policy's 440 Hz rollout clips through the offline spectral path."""
    import reward as RW
    cfg, pol = tree
    root = C.root(cfg)
    st = TV.run(cfg, H.exp("T00_rc_real", "diffusion_nft", {"reward_correction": dict(RC)}),
                root / "ext" / "T00_rc_real", policy=pol, reward=RW.MockReward(), evd_fn=H.EvdStub())
    assert st["state"] == "PASS", st["failed"]
    for r in C.read_csv(root / "ext" / "T00_rc_real" / "run" / "training_log.csv"):
        phi = np.asarray(_floats(r["phi_log2_rolloff85"]))
        assert np.isfinite(phi).all() and np.all(np.abs(phi - math.log2(441.0)) < 0.2)   # ~440 Hz sine, below lo
        assert np.all(np.asarray(_floats(r["rc_penalty"])) > 0)


@needs_tree
def test_resume_equals_uninterrupted_with_both_hooks(tree, tmp_path):
    import shutil
    import reward as RW
    import train as T
    cfg, pol = tree
    e = H.exp("T00_res25i", "diffusion_nft", {"reward_correction": dict(RC), "timestep_sampling": "stratified"})
    a = C.root(cfg) / "ext" / "A"
    st = TV.run(cfg, e, a, policy=pol, reward=RW.MockReward(), evd_fn=H.EvdStub())
    assert st["state"] == "PASS", st["failed"]
    root2 = tmp_path / "second"
    for d in ("data", "runs"):
        shutil.copytree(C.root(cfg) / d, root2 / d)
    cfg2 = C.with_root(cfg, root2)
    b = root2 / "ext" / "B"
    p = TV.plan(cfg2, e, b)
    TV.reset_policy(pol, p["cfg"], 42)
    part = T.train(p["cfg"], "diffusion_nft", policy=pol, reward=RW.MockReward(), until=2, trainer_cls=TV.ExtTrainer)
    assert part["state"] == "RUNNING" and part["rounds_done"] == 2
    pol.assign({k: torch.randn(v.shape) for k, v in pol.reference_state.items()})
    st2 = TV.run(cfg2, e, b, policy=pol, reward=RW.MockReward(), evd_fn=H.EvdStub())
    assert st2["state"] == "PASS" and st2["counts"] == st["counts"]
    assert H.strip(C.read_csv(b / "run" / "training_log.csv")) == H.strip(C.read_csv(a / "run" / "training_log.csv"))
    la = torch.load(a / "run" / "checkpoints" / "round_003" / "state.pt", weights_only=False)
    lb = torch.load(b / "run" / "checkpoints" / "round_003" / "state.pt", weights_only=False)
    assert all(torch.equal(la["lora"][k], lb["lora"][k]) for k in la["lora"])
    assert {"eval.py", "eval_common.py"} <= set(la["code_sha256"])                    # RC depends on the spectral code


@needs_tree
def test_hook_smoke_yaml_runs_on_cpu(tmp_path, monkeypatch):
    import reward as RW
    (tmp_path / "cache").mkdir()
    cfg, pol = H.formal_tree(tmp_path / "cache", monkeypatch, tmp_path / "t")
    exp = _load(SMOKE)
    out = C.root(cfg) / "ext" / SMOKE
    before = H.snapshot(C.root(cfg) / "runs")
    evd = H.EvdStub()
    res = TV.run(cfg, exp, out, policy=pol, reward=RW.MockReward(), evd_fn=evd)
    assert res["state"] == "PASS", res["failed"]
    checks = res["extra"]["checks"]
    for k in ("nft_rc_resume_restores_state", "nft_ts_resume_restores_state", "nft_rc_rc_columns_consistent",
              "nft_ts_timesteps_stratified", "nft_rc_run_verified", "nft_ts_run_verified", "nft_rc_counts",
              "nft_ts_counts"):
        assert checks[k] is True, k
    assert "nft_ts_rc_columns_consistent" not in checks and "nft_rc_timesteps_stratified" not in checks
    assert res["counts"]["nft_rc"]["rounds"] == 3 == res["counts"]["nft_ts"]["rounds"]
    assert not evd.calls
    assert H.snapshot(C.root(cfg) / "runs") == before


# ---------------------------------------------------------------------------------------------------- YAMLs
@pytest.mark.parametrize("i", sorted(ARMS))
def test_w25i_arm_yaml(i, tmp_path):
    e = _load(i)
    full = C.load_config(root=tmp_path)
    assert e["id"] == i and e["type"] == "train_variant" and e["method"] == "diffusion_nft"
    assert e["overrides"] == ARMS[i] and "PHASE2_W25I_PREREG.md" in e["question"]
    cfg = TV.apply_overrides(full, TV._method(e), e["overrides"], n_train=200)
    assert TV.expected_counts(cfg) == e["expected"] and e["expected"]["rounds"] == 200
    assert cfg["seed"] == 42 and cfg["train"]["rounds"] == 200
    if ARMS[i]:
        assert set(cfg["train"]["ext"]["changed"]) == set(ARMS[i]) and C.train_fingerprint(cfg) != C.train_fingerprint(full)
    else:                                       # the 1686 config (P2_Q4_modern_base_s42 also has overrides: {})
        assert _load("P2_Q4_modern_base_s42")["overrides"] == {} and C.train_fingerprint(cfg) == C.train_fingerprint(full)
    assert e["minutes_estimate"] == 42
    c = e["controller"]
    assert c == {"lane": 1, "minutes": 77, "mem_gb": 40, "cpus": 6, "ws2_shared_clap": True,
                 "after": [SMOKE, "P2_WS2_rep_evd", "P2_WS2_clap_parity"]}


def test_w25i_arms_differ_from_each_other(tmp_path):
    full = C.load_config(root=tmp_path)
    fps = {i: C.train_fingerprint(TV.apply_overrides(full, "diffusion_nft", _load(i)["overrides"], n_train=200))
           for i in ARMS}
    assert len(set(fps.values())) == 4


def test_w25i_smoke_yaml(tmp_path):
    e = _load(SMOKE)
    full = C.load_config(root=tmp_path)
    assert e["type"] == "train_variant" and "PHASE2_W25I_PREREG.md" in e["question"]
    assert [v["name"] for v in e["variants"]] == ["nft_rc", "nft_ts"]
    for v in e["variants"]:
        cfg = TV.apply_overrides(full, TV._method(v), v["overrides"], n_train=200)
        assert cfg["train"]["rounds"] == 3 and not v.get("evd")
        assert set(cfg["train"]["ext"]["changed"]) == set(v["overrides"])
    assert e["variants"][0]["overrides"]["reward_correction"] == RC
    assert e["variants"][1]["overrides"]["timestep_sampling"] == "stratified"
    assert e["controller"]["minutes"] <= 20 and e["controller"]["lane"] == 1
    assert e["controller"]["after"] == ["P2_WS2_rep_evd", "P2_WS2_resume_smoke", "P2_WS2_clap_parity"]


NOT_QUEUED = {"P2_WS2_RC_s42_u200", "P2_WS2_strong_s42_u200"}


def test_w25i_order_entries():
    order = json.loads((EXP / "ORDER.json").read_text(encoding="utf-8"))
    items = order["items"]
    assert all(set(x) == {"exp_prefix", "lane", "priority"} for x in items)
    assert len({x["exp_prefix"] for x in items}) == len(items)
    queued = {k: p for k, p in PRIORITY.items() if k not in NOT_QUEUED}
    got = {x["exp_prefix"]: (x["lane"], x["priority"]) for x in items if x["exp_prefix"] in PRIORITY}
    assert got == {k: (1, p) for k, p in queued.items()}
    # RC failed its pre-registered offline gate O2 (PHASE2_W25I_PREREG.md); it and its c=1 comparator are not queued
    assert not any(xid.startswith(x["exp_prefix"]) for xid in NOT_QUEUED for x in items)
    lane1 = [x["priority"] for x in items if x["lane"] == 1]
    assert len(lane1) == len(set(lane1))
    for xid in queued:                                           # the controller takes the longest matching prefix
        hits = [x["exp_prefix"] for x in items if xid.startswith(x["exp_prefix"])]
        assert max(hits, key=len) == xid
        assert (EXP / f"{xid}.yaml").is_file()
