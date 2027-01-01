"""RD1 runs: the band_reward override in ext/train_variant.py + ext/rd1.py + ext/band_reward.py. CPU only, fake policy."""
import csv
import json
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
import yaml

import common as C
import test_ext_train_helpers as H

from ext import rd1 as RD  # noqa: E402
from ext import run_ext as R  # noqa: E402

EXT = Path(__file__).resolve().parent.parent / "ext"
EXP = EXT / "experiments"
PKG = Path(__file__).resolve().parents[4] / "notes" / "hack_theory_20261223" / "rd1"       # the frozen request (not in this repo)
ARMS, SEEDS = ("A", "B", "C", "W"), (42, 43, 44)
RUNS = [f"RD_{a}_s{s}" for s in SEEDS for a in ARMS]
W = [round(0.05 * (b - 7.5), 3) for b in range(16)]
OV = {"alpha": 0.5, "w": W}
ZERO = {"alpha": 1, "w": [0] * 16}
needs_tree = pytest.mark.skipif(not H.READY, reason="GCCA project (gcca_experiment) not found; set GCCA_ROOT")
needs_pkg = pytest.mark.skipif(not (PKG / "rd1_extract.py").is_file(), reason="the frozen RD1 package is not next to this checkout")


def _nonretryable():
    from algorithms import NonRetryableError
    return NonRetryableError


def _waves(n=4, seed=0, peak=RD.B.PEAK):
    import torch
    g = torch.Generator().manual_seed(seed)
    x = [torch.randn(2, 48000, generator=g) * torch.tensor([[1.0], [0.3]]) for _ in range(n)]
    return [v / v.abs().max() * peak for v in x]


# ---------------------------------------------------------------------------------------------------- the frozen file
def test_band_reward_is_the_frozen_file(tmp_path):
    RD.check_band_file()
    bad = tmp_path / "band_reward.py"
    bad.write_bytes((EXT / "band_reward.py").read_bytes() + b"\n")
    with pytest.raises(RuntimeError, match="frozen"):
        RD.check_band_file(bad)


@needs_pkg
def test_golden_levels_with_the_copy_used_by_the_trainer(tmp_path):
    for f in ("test_band_reward.py", "rd1_weights.json", "rd1_golden.json"):
        shutil.copy(PKG / f, tmp_path / f)
    shutil.copy(EXT / "band_reward.py", tmp_path / "band_reward.py")
    r = subprocess.run([sys.executable, "-X", "utf8", "test_band_reward.py"], cwd=tmp_path, capture_output=True, text=True)
    assert r.returncode == 0 and "PASS" in r.stdout, r.stdout + r.stderr
    sums = dict(reversed(x.split(maxsplit=1)) for x in (PKG / "SHA256SUMS").read_text(encoding="utf-8").splitlines())
    assert {k.lstrip("*"): v for k, v in sums.items()}["band_reward.py"] == RD.BAND_SHA256


# ---------------------------------------------------------------------------------------------------- settings
def test_settings_refuse_everything_else():
    nft = "diffusion_nft"
    assert RD.settings(OV, nft, {"rounds": 125, "seed": 43, "band_reward": OV}) == OV
    assert RD.settings(ZERO, nft, {"band_reward": ZERO}) == {"alpha": 1.0, "w": [0.0] * 16}
    for v, m, ov in ((OV, "ddpo", {}), ({"alpha": 1}, nft, {}), ({**OV, "scale": 1}, nft, {}), (1, nft, {}), (None, nft, {}),
                     ({"alpha": 1, "w": W[:15]}, nft, {}), ({"alpha": 1, "w": 0.0}, nft, {}), ({"alpha": True, "w": W}, nft, {}),
                     ({"alpha": float("nan"), "w": W}, nft, {}), ({"alpha": 1, "w": [*W[:15], float("inf")]}, nft, {}),
                     ({"alpha": "1", "w": W}, nft, {}), ({"alpha": 1, "w": [*W[:15], None]}, nft, {}),
                     *((OV, nft, {"band_reward": OV, k: 1}) for k in ("reward_sign", "reward_shuffle", "reward_correction",
                                                                      "spectral_constraint", "reward_head", "learning_rate"))):
        with pytest.raises(ValueError):
            RD.settings(v, m, ov)


# ---------------------------------------------------------------------------------------------------- one round
def test_levels_come_from_the_transposed_waveform():
    """The trainer holds [channel, sample]; the frozen function wants [sample, channel] and refuses the other way round."""
    waves, m3 = _waves(), [0.1, -0.2, 0.3, 0.05]
    s = RD.step(m3, waves, 48000, OV)
    for i, w in enumerate(waves):
        a = w.numpy()
        assert s["levels"][i].tolist() == RD.B.band_levels(a.T, 48000).tolist() and s["peak"][i] == float(np.abs(a).max())
        assert abs(s["reward_used"][i] - (0.5 * m3[i] + sum(b * l for b, l in zip(W, s["levels"][i])))) < 1e-9
        with pytest.raises(ValueError):
            RD.B.band_levels(a, 48000)
    assert RD.step(m3, waves, 48000, RD.settings(ZERO, "diffusion_nft", {}))["reward_used"].tolist() == m3      # check 6


def test_a_value_error_of_band_reward_is_not_retried():
    import torch
    nan = _waves()
    nan[2][0, 5] = float("nan")
    mono, short = [w[:1] for w in _waves()], [w[:, :8000] for w in _waves()]
    for waves, sr, m3 in ((nan, 48000, [0.0] * 4), (_waves(), 44100, [0.0] * 4), (mono, 48000, [0.0] * 4), (short, 48000, [0.0] * 4),
                          (_waves(), 48000, [0.0, 1.0, float("nan"), 2.0]), (_waves(3), 48000, [0.0] * 4)):
        with pytest.raises(_nonretryable()) as e:
            RD.step(m3, waves, sr, OV)
        assert getattr(e.value, "retry_allowed", None) is False and isinstance(e.value.__cause__, ValueError)
    assert torch.isfinite(torch.as_tensor(RD.step([0.0] * 4, _waves(), 48000, OV)["reward_used"])).all()


def _rows(tmp, m3, levels, st, adv=None):
    from algorithms import group_advantages
    used = RD.B.combine(np.array(m3), np.array(levels), st["alpha"], st["w"])
    s = {"reward_used": used, "m3": np.array(m3), "levels": np.array(levels), "peak": [0.9] * 4}
    return RD.write_rows(tmp, 1, "p0", s, group_advantages(used, RD.EPS)[0] if adv is None else adv)


@pytest.mark.parametrize("name", [None, "RD_A", "RD_B", "RD_C", "RD_W"])
def test_check2_passes_on_float32_advantages_and_finds_a_change(tmp_path, name):
    """Groups of ordinary, tiny and zero spread, with the trainer's own float32 advantages; then one changed number."""
    st = OV if name is None else yaml.safe_load((EXP / f"{name}_s42.yaml").read_text(encoding="utf-8"))["overrides"]["band_reward"]
    rng = np.random.default_rng(1)
    spreads = [1, 1, 1, 1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 0] * 6
    for k, sp in enumerate(spreads):
        d = tmp_path / str(k)
        base = rng.uniform(-60, -15, 16)
        rows = _rows(d, 0.3 + sp * rng.normal(size=4), base + 5 * sp * rng.normal(size=(4, 16)), st)
        assert len(rows) == 4 and RD.check_rows(rows, st) == [], (k, sp)
        if sp < 1e-3:
            continue
        # the limits of the request, recomputed here; a change of 3 limits must be found, one of a tenth of a limit must not
        used = np.array([float(r["reward_used"]) for r in rows])
        size = np.array([1 + abs(float(r["m3"])) + sum(abs(float(r[c]) * b) for c, b in zip(RD.LEVELS, st["w"])) for r in rows])
        lim = {"reward_used": 1e-6 * size[1], "advantage": 1e-5 + 4e-6 * size.max() / (used.std() + 1e-4)}
        for col in lim:
            for by, found in ((3 * lim[col], True), (-3 * lim[col], True), (float("nan"), True), (0.1 * lim[col], False)):
                bad = [dict(r) for r in rows]
                bad[1][col] = repr(float(float(bad[1][col]) + by))
                if found or col == "advantage":                       # a tiny change of the reward may move a tiny-spread advantage
                    miss = RD.check_rows(bad, st)
                    assert bool(miss) == found and "cannot be read" not in str(miss), (k, sp, col, by, miss)
        swapped = [dict(r) for r in rows]
        swapped[0]["advantage"], swapped[1]["advantage"] = rows[1]["advantage"], rows[0]["advantage"]
        if abs(float(rows[0]["advantage"]) - float(rows[1]["advantage"])) > 2 * lim["advantage"]:
            assert RD.check_rows(swapped, st)
    assert RD.check_rows(rows[:3], st) and RD.check_rows([*rows, rows[0]], st) and RD.check_rows([dict(rows[0], m3=""), *rows[1:]], st)


@needs_pkg
def test_check2_has_the_constants_of_the_frozen_analysis():
    src = " ".join((PKG / "GPU_REQUEST_RD1.md").read_text(encoding="utf-8").split())
    assert "1e-6 * size" in src and "1e-5 + 4e-6 * (largest size of the 4 clips) / den" in src and "den = s + 1e-4" in src


def test_resume_goes_to_a_kept_checkpoint_only(tmp_path):
    m = lambda r: {"round": r}                                                                                      # noqa: E731
    assert RD.resume_round({}) is None
    assert RD.resume_round({"round_000": m(0), "latest": m(37)}) == 0
    assert RD.resume_round({"round_000": m(0), "round_050": m(50), "latest": m(88)}) == 50
    with pytest.raises(_nonretryable()):
        RD.resume_round({"latest": m(37)})
    go = lambda: json.loads((tmp_path / RD.RUN).read_text(encoding="utf-8"))["continued_from"]                      # noqa: E731
    with pytest.raises(_nonretryable()):
        RD.record_start(tmp_path, 50, 125)                                           # no record of what happened before
    RD.record_start(tmp_path, None, 125)
    assert go() == []
    for r, want in ((0, [0]), (50, [0, 50]), (50, [0, 50, 50]), (100, [0, 50, 50, 100]), (125, [0, 50, 50, 100])):
        RD.record_start(tmp_path, r, 125)
        assert go() == want


# ---------------------------------------------------------------------------------------------------- experiments
def test_experiments_differ_from_the_finished_run_only_where_they_say():
    prio = []
    for rid in RUNS:
        e, old = R.load_experiment(rid), R.load_experiment(f"P2_RSF_base_s{rid[-2:]}")
        assert set(e["overrides"]) - set(old["overrides"]) == {"band_reward"}
        assert {k: v for k, v in e["overrides"].items() if k != "band_reward"} == old["overrides"]
        skip = {"id", "question", "overrides", "minutes_estimate", "controller"}
        assert {k: v for k, v in e.items() if k not in skip} == {k: v for k, v in old.items() if k not in skip}
        cs = {"priority", "minutes", "after", "queue"}
        assert {k: v for k, v in e["controller"].items() if k not in cs} == {k: v for k, v in old["controller"].items() if k not in cs}
        first = ["P2_RSF_base_s" + rid[-2:], "XS_smoke_train", "X00_devset"]
        assert e["controller"]["after"] == first + ([] if rid == "RD_A_s42" else ["RD1_FIRST_CHECK"])      # one run, then a look at it
        prio.append(e["controller"]["priority"])
        assert R.optional_code(e) == ["ext/rd1.py", "ext/band_reward.py"]
    assert prio == sorted(set(prio))                                                 # all s42, then s43, then s44
    g = R.load_experiment("RD1_FIRST_CHECK")
    assert prio[0] < g["controller"]["priority"] < prio[1] and g["controller"]["after"] == g["requires_pass"] == ["RD_A_s42"] == [g["run"]]
    assert g["files"] == [f"run/{x}" for x in (RD.CLIPS, RD.RUN, RD.DISPLACEMENT)] and R.optional_code(g) == []
    for a in (*ARMS, "M3"):
        e = R.load_experiment(f"RD50_{a}")
        runs = [f"P2_RSF_base_s{s}" if a == "M3" else f"RD_{a}_s{s}" for s in SEEDS]
        assert e["type"] == "gen_eval" and e["dev_n"] == 100 and e["expected"] == {"clips": 300} and e["controller"]["after"] == runs
        assert e["grid"] == [{"block": "evd", "models": [f"ext:{r}:r050" for r in runs], "cfg_scale": [1], "steps": [50], "k": [0]}]
        assert e["controller"]["priority"] > prio[-1] and R.optional_code(e) == []


def test_resolved_config_differs_from_the_finished_run_only_in_the_switch():
    from ext import train_variant as TV
    full = C.load_config()
    for rid in RUNS:
        e, old = R.load_experiment(rid), R.load_experiment(f"P2_RSF_base_s{rid[-2:]}")
        a, b = (TV.apply_overrides(full, TV._method(x), x["overrides"], n_train=200) for x in (old, e))
        assert b["train"]["ext"].pop("band_reward") == e["overrides"]["band_reward"]
        assert b["train"]["ext"]["changed"] == sorted([*a["train"]["ext"]["changed"], "band_reward"])
        b["train"]["ext"]["changed"].remove("band_reward")
        assert a == b


@needs_pkg
def test_the_frozen_config_check_accepts_all_runs_and_refuses_a_change(tmp_path):
    """`python rd1_extract.py --config NEW FINISHED ITEM`, as the request asks before the first training, for all 12 runs."""
    from ext import train_variant as TV
    full, jobs = C.load_config(), []
    for s in SEEDS:
        old = R.load_experiment(f"P2_RSF_base_s{s}")
        (tmp_path / f"old{s}.yaml").write_text(
            yaml.safe_dump(TV.apply_overrides(full, TV._method(old), old["overrides"], n_train=200)), encoding="utf-8")
    for rid in RUNS:
        e = R.load_experiment(rid)
        cfg = TV.apply_overrides(full, TV._method(e), e["overrides"], n_train=200)
        (tmp_path / f"{rid}.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
        jobs.append((rid, rid, 0))
    cfg["train"]["lr_changed_by_the_test"] = 1
    (tmp_path / "extra.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    jobs += [("extra", RUNS[-1], 1), ("RD_B_s44", "RD_C_s44", 1), ("RD_A_s42", "RD_A_s43", 1)]

    def check(job):
        new, item, want = job
        r = subprocess.run([sys.executable, "-X", "utf8", str(PKG / "rd1_extract.py"), "--config", str(tmp_path / f"{new}.yaml"),
                            str(tmp_path / f"old{item[-2:]}.yaml"), item], capture_output=True, text=True, encoding="utf-8")
        return job, r.returncode == want and ("OK" in r.stdout) == (want == 0), r.stdout[-300:] + r.stderr[-300:]
    with ThreadPoolExecutor(4) as ex:
        for job, ok, text in ex.map(check, jobs):
            assert ok, (job, text)


def test_existing_items_do_not_see_the_new_code():
    from ext import train_variant as TV
    full, seen = C.load_config(), 0
    assert [k for k, files in R.TRAINER_CODE.items() if any("rd1" in f or "band_reward" in f for f in files)] == ["rd1_first_check"]      # the new type only
    for p in sorted(EXP.glob("*.yaml")):
        e = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        uses = "band_reward" in (e.get("overrides") or {})
        assert uses == (p.stem in RUNS) and ("ext/rd1.py" in R.optional_code(e)) == uses, p.stem
        if uses or e.get("type") != "train_variant" or e.get("variants"):
            continue
        try:
            r = TV.apply_overrides(full, TV._method(e), e.get("overrides") or {}, n_train=200)
        except (ValueError, NotImplementedError):
            continue
        assert "band_reward" not in (r["train"].get("ext") or {}), p.stem
        seen += 1
    assert seen >= 10


# ---------------------------------------------------------------------------------------------------- trainer (fake policy)
BASE = "P2_RSF_base_s42"


@pytest.fixture
def tree(tmp_path_factory, tmp_path, monkeypatch):
    base = tmp_path_factory.getbasetemp() / "ext_train_formal"
    base.mkdir(exist_ok=True)
    cfg, pol = H.formal_tree(base, monkeypatch, tmp_path)
    kept = [int(c) for c in cfg["train"]["checkpoint_rounds"] if 0 < int(c) < 3]
    monkeypatch.setattr(RD, "EARLY", kept[-1])                                       # 3 rounds instead of 125
    monkeypatch.setattr(RD, "LAST", 3)
    return cfg, pol


def _run(cfg, pol, xid, ov):
    import reward as RW
    from ext import train_variant as TV
    out = C.root(cfg) / "ext" / xid
    st = TV.run(cfg, H.exp(xid, "diffusion_nft", ov), out, policy=pol, reward=RW.MockReward(), evd_fn=H.EvdStub())
    return st, C.read_csv(out / "run" / "training_log.csv"), out / "run"


def _state(run, r=3):
    import torch
    return torch.load(run / "checkpoints" / f"round_{r:03d}" / "state.pt", weights_only=False)


def _clips(run):
    with open(run / RD.CLIPS, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _same_lora(a, b):
    import torch
    return all(torch.equal(a["lora"][k], b["lora"][k]) for k in a["lora"])


def _names(st):
    return [Path(f).name for f in st["outputs"]]


@needs_tree
def test_alpha_one_and_zero_weights_is_the_old_path_bit_for_bit(tree):
    """Check 6: same log columns, same LoRA. The run without the switch has none of the new files, columns, hashes or outputs."""
    cfg, pol = tree
    a, ra, da = _run(cfg, pol, BASE, {})
    b, rb, db = _run(cfg, pol, "TD_zero", {"band_reward": dict(ZERO)})
    assert a["state"] == b["state"] == "PASS", (a["failed"], b["failed"])
    assert list(ra[0]) == list(rb[0]) and H.strip(ra) == H.strip(rb)
    la, lb = _state(da), _state(db)
    assert _same_lora(la, lb)
    assert not any("rd1" in k or "band_reward" in k for k in la["code_sha256"])
    assert sum(k.endswith(("rd1.py", "band_reward.py")) for k in lb["code_sha256"]) == 2
    assert not list(da.glob("rd1_*")) and not set(_names(a)) & set(RD.OUTPUTS) and not any("RD1" in n for n in a["notes"])
    assert _names(b)[-4:] == list(RD.OUTPUTS) and _names(b)[:-4] == _names(a)
    for x, y in zip(_clips(db), [v for r in rb for v in r["raw_rewards"].split(";")]):
        assert x["reward_used"] == x["m3"] == y


@needs_tree
@pytest.mark.parametrize("seed", [None, 43])
def test_band_run(tree, seed):
    """The run trains on the new reward, keeps the true scores, and leaves the three records of the request."""
    cfg, pol = tree
    ov = {} if seed is None else {"seed": seed}
    a, ra, da = _run(cfg, pol, f"P2_RSF_base_s{seed or 42}", ov)
    b, rb, db = _run(cfg, pol, "TD_band", {**ov, "band_reward": dict(OV)})
    assert a["state"] == b["state"] == "PASS", (a["failed"], b["failed"])
    assert ra[0]["raw_rewards"] == rb[0]["raw_rewards"] and ra[0]["advantage_values"] != rb[0]["advantage_values"]
    assert not _same_lora(_state(da), _state(db))
    x = _clips(db)
    assert list(x[0]) == RD.FIELDS and len(RD.FIELDS) == 23
    assert [(v["round"], v["clip"]) for v in x] == [(str(r), str(i)) for r in (1, 2, 3) for i in range(4)]
    assert all(repr(float(v[k])) == v[k] for v in x for k in RD.FIELDS[3:])          # full double precision
    rec = C.read_json(db / RD.RUN)
    ck = C.read_json(db / "STATUS.json")["checkpoints"]
    assert rec == {"standardisation": {"formula": "std_plus_epsilon", "ddof": 0, "epsilon": 0.0001}, "continued_from": [],
                   "checkpoints": {str(r): ck[f"round_{r:03d}"] for r in (RD.EARLY, RD.LAST)}}
    d = C.read_json(db / RD.DISPLACEMENT)
    assert list(d) == ["definition", "0", str(RD.EARLY), "3"] and d["0"] == 0.0 and d["3"] > 0 and d[str(RD.EARLY)] > 0
    assert any("check 2 passed in 3 rounds" in n for n in b["notes"])
    # the log checks of verify_run
    full = {"train": {**cfg["train"], "ext": {"band_reward": OV}}}
    assert all(RD.log_checks(db, rb, full).values())
    p, text = db / RD.CLIPS, (db / RD.CLIPS).read_text(encoding="utf-8")
    lines = text.splitlines(True)
    for bad, key in ((text + lines[-1], "rounds_once"), ("".join(lines[:-1]), "rounds_once"), ("".join(lines[:1] + lines[5:]), "rounds_once"),
                     (text.replace("reward_used", "used", 1), "columns"), (text.replace(x[5]["m3"], repr(float(x[5]["m3"]) + 1)), "check2"),
                     (text.replace(x[5]["m3"], repr(float(x[5]["m3"]) + 1)), "same_as_training_log")):
        p.write_bytes(bad.encode("utf-8"))
        assert not RD.log_checks(db, rb, full)[key], key
    p.write_bytes(text.encode("utf-8"))
    # a second call finds the finished run and changes none of the four files
    before = [(db / f).read_bytes() for f in RD.OUTPUTS]
    c, _, _ = _run(cfg, pol, "TD_band", {**ov, "band_reward": dict(OV)})
    assert c["state"] == "PASS" and [(db / f).read_bytes() for f in RD.OUTPUTS] == before and _names(c) == _names(b)


@needs_tree
def test_a_killed_run_goes_back_to_the_kept_checkpoint(tree, monkeypatch):
    """Killed in the update of round 3 (its clip rows are on disk, `latest` is at round 2): the run continues from the kept
    checkpoint, every round is in the log once, and the result is that of the run that was never killed."""
    from ext import train_variant as TV
    cfg, pol = tree
    _run(cfg, pol, BASE, {})
    b, rb, db = _run(cfg, pol, "TD_whole", {"band_reward": dict(OV)})
    monkeypatch.setattr(RD, "EARLY", 0)                                              # below: no kept checkpoint between 0 and 3
    update, n = TV.ExtTrainer.update, {"left": 2}

    def dies(self, r, *a, **k):
        if r == 3 and n["left"]:
            n["left"] -= 1
            raise RuntimeError("killed by the test")
        return update(self, r, *a, **k)
    monkeypatch.setattr(TV.ExtTrainer, "update", dies)
    dd = C.root(cfg) / "ext" / "TD_killed" / "run"
    kept = max(int(c) for c in cfg["train"]["checkpoint_rounds"] if int(c) < 3)
    for k in (1, 2):
        with pytest.raises(RuntimeError, match="killed"):
            _run(cfg, pol, "TD_killed", {"band_reward": dict(OV)})
        assert [v["round"] for v in _clips(dd)] == [str(r) for r in (1, 2, 3) for _ in range(4)]
        assert C.read_json(dd / "checkpoints" / "latest" / "META.json")["round"] == 2
        assert C.read_json(dd / RD.RUN)["continued_from"] == [kept] * (k - 1)
    d, rd, _ = _run(cfg, pol, "TD_killed", {"band_reward": dict(OV)})
    assert d["state"] == "PASS" and C.read_json(dd / RD.RUN)["continued_from"] == [kept, kept]
    assert (dd / RD.CLIPS).read_bytes() == (db / RD.CLIPS).read_bytes() and H.strip(rd) == H.strip(rb)
    assert _same_lora(_state(db), _state(dd))
    assert list((dd / "discarded").glob(f"*{RD.CLIPS}"))                             # the cut rows are archived, not lost


@needs_tree
@pytest.mark.parametrize("what", ["value_error", "reward", "advantage", "round1"])
def test_a_failed_check_stops_before_the_update_and_is_not_repeated(tree, monkeypatch, what):
    from ext import train_variant as TV
    cfg, pol = tree
    _, ra, da = _run(cfg, pol, BASE, {})
    step, adv, at = RD.step, TV.ExtTrainer.advantages, {"value_error": 2, "reward": 2, "advantage": 2, "round1": 1}[what]
    calls = {"n": 0}

    def new_step(rewards, waves, sr, st):
        calls["n"] += 1
        if what == "value_error" and calls["n"] == at:
            waves = [w * float("nan") for w in waves]
        s = step(rewards, waves, sr, st)
        if what == "reward" and calls["n"] == at:
            s["reward_used"] = s["reward_used"] + np.array([0, 1e-3, 0, 0])
        return s

    def new_adv(self, rewards):
        a, z, sp = adv(self, rewards)
        return (a + 1e-2 if what == "advantage" and calls["n"] == at else a), z, sp
    monkeypatch.setattr(RD, "step", new_step)
    monkeypatch.setattr(TV.ExtTrainer, "advantages", new_adv)
    if what == "round1":
        p = da / "training_log.csv"
        first = ra[0]["raw_rewards"]
        p.write_text(p.read_text(encoding="utf-8").replace(first, ";".join([repr(float(first.split(";")[0]) + .06), *first.split(";")[1:]])),
                     encoding="utf-8")
    with pytest.raises(_nonretryable(), match={"value_error": "not finite", "round1": "check 3"}.get(what, "check 2")):
        _run(cfg, pol, "TD_stop", {"band_reward": dict(OV)})
    out = C.root(cfg) / "ext" / "TD_stop"
    for st in (C.read_json(out / "STATUS.json"), C.read_json(out / "run" / "STATUS.json")):
        assert st["state"] == "FAIL" and st["retry_allowed"] is False
    log = C.read_csv(out / "run" / "training_log.csv") if (out / "run" / "training_log.csv").is_file() else []
    assert len(log) == at - 1                                                        # no update in the round that failed
    assert len(_clips(out / "run")) == 4 * (at if what != "value_error" else at - 1)  # its rows are kept


@needs_tree
def test_no_training_without_the_finished_run(tree):
    cfg, pol = tree
    with pytest.raises(FileNotFoundError, match=BASE):
        _run(cfg, pol, "TD_noref", {"band_reward": dict(OV)})
    assert not (C.root(cfg) / "ext" / "TD_noref" / "run" / RD.CLIPS).exists()


@needs_tree
def test_a_displacement_failure_is_only_a_note(tree, monkeypatch):
    cfg, pol = tree
    _run(cfg, pol, BASE, {})
    monkeypatch.setattr(RD, "_displacement", lambda d: 1 / 0)
    b, _, db = _run(cfg, pol, "TD_nodisp", {"band_reward": dict(OV)})
    assert b["state"] == "PASS" and not (db / RD.DISPLACEMENT).exists() and RD.DISPLACEMENT not in _names(b)
    assert any("displacement not computed" in n for n in b["notes"])


@needs_tree
def test_plumbing_run_then_the_real_run(tree):
    """A limited run with the mock reward needs no finished run and is moved aside by the real run."""
    import reward as RW
    from ext import train_variant as TV
    cfg, pol = tree
    out, e = C.root(cfg) / "ext" / "TD_plumb", H.exp("TD_plumb", "diffusion_nft", {"band_reward": dict(OV)})
    st = TV.run(dict(cfg, ext_run={"limit_rounds": 1, "mock_rm": True}), e, out, policy=pol, reward=RW.MockReward(), evd_fn=H.EvdStub())
    assert st["state"] == "PASS" and st["limited"] and len(_clips(out / "run")) == 4
    _run(cfg, pol, BASE, {})
    b, _, db = _run(cfg, pol, "TD_plumb", {"band_reward": dict(OV)})
    assert b["state"] == "PASS" and not b["limited"] and len(_clips(db)) == 12 and C.read_json(db / RD.RUN)["continued_from"] == []


# ---------------------------------------------------------------------------------------------------- the check after the first run
FAKE = {"rd1_extract.py": """import json
LOG = ("round", "prompt_id")
class X:
    @staticmethod
    def record(root, name, p): pass
    @staticmethod
    def rd(p): return [{"round": "1", "prompt_id": "a"}]
def stamped(): print("")
def need(rows, columns, what): return rows
def run_record(root, it):
    a = json.loads((root / "answer.json").read_text())
    if a == "refuse": raise SystemExit("the config differs")
    if a == "broken": raise KeyError("x")
    return {"notes": ["a note"]}, {"checkpoints": {"125": "f" * 64}}
def base_rows(root): return [{"prompt_id": "a"}], {}
def in_run(root, it, name, prompts, *shas): return [], {}
def first_round(root, s): return []
def displacement(root, it): print("said"); return {"50": 1.0, "125": 2.0}
""", "rd1_analyze.py": """def check_run(item, cfg, run, rows, ref): return [item + ": a deviation"]
"""}


def _gate(tmp, answer="ok", drop=None, state="PASS", stamp=None):
    import hashlib
    from ext import rd1_gate as G
    root, pk, out = tmp / "expr4", tmp / "hack" / "rd1", tmp / "out"
    for d in (root / "ext/RD_A_s42", pk, out):
        d.mkdir(parents=True, exist_ok=True)
    for n, t in FAKE.items():
        (pk / n).write_text(t, encoding="utf-8")
    (pk / "SHA256SUMS").write_text("x\n", encoding="utf-8")
    (root / "answer.json").write_text(json.dumps(answer), encoding="utf-8")
    e = R.load_experiment("RD1_FIRST_CHECK")
    C.write_json(root / "ext/RD_A_s42/STATUS.json", {"state": state, "outputs": {f"ext/RD_A_s42/{f}": "0" for f in e["files"] if f != drop}})
    e["package"] = {"folder": "hack/rd1", "sha256": stamp or hashlib.sha256((pk / "SHA256SUMS").read_bytes()).hexdigest(), "timeout_s": 60}
    r = G.run({"paths": {"root": str(root)}}, e, out, lambda *_: None)
    return r, json.loads((out / "rd1_first_check.json").read_text(encoding="utf-8"))


def test_the_check_after_the_first_run(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "root", lambda cfg: Path(cfg["paths"]["root"]))
    r, j = _gate(tmp_path / "ok")
    assert r["counts"] == r["expected"] == {"gate_pass": 1} and r["failed"] == [] and j["pass"] is True
    assert r["notes"] == ["RD_A_s42: a deviation", "a note", "said"] and [p.name for p in r["outputs"]] == ["rd1_first_check.json"]
    for k, (kw, name, text) in enumerate([
            (dict(drop="run/rd1_displacement.json"), "in_outputs:run/rd1_displacement.json", "not read"),
            (dict(drop="run/rd1_run.json"), "in_outputs:run/rd1_run.json", "not read"),
            (dict(state="ATTEMPT"), "RD_A_s42_is_PASS", "not read"),
            (dict(answer="refuse"), "readable_by_the_frozen_package", "SystemExit: the config differs"),
            (dict(answer="broken"), "readable_by_the_frozen_package", "KeyError"),
            (dict(stamp="0" * 64), "readable_by_the_frozen_package", "another stamp")]):
        r, j = _gate(tmp_path / str(k), **kw)
        assert r["counts"] == {"gate_pass": 0} and r["failed"] == [name] and text in r["notes"][0] and j["pass"] is False, kw


@needs_pkg
def test_the_check_names_the_frozen_package_and_imports_it():
    import hashlib
    from ext import rd1_gate as G
    e = R.load_experiment("RD1_FIRST_CHECK")
    assert hashlib.sha256((PKG / "SHA256SUMS").read_bytes()).hexdigest() == e["package"]["sha256"]
    r = subprocess.run([sys.executable, "-I", "-B", "-X", "utf8", G.__file__, str(PKG), str(PKG / "none"), "RD_A_s42", e["package"]["sha256"]],
                       capture_output=True, text=True, encoding="utf-8")
    a = json.loads(r.stdout.split(G.MARK)[1])                       # the real modules load; the run is not there
    assert r.returncode == 0 and a["error"] and "STATUS.json" in a["error"] and "ImportError" not in a["error"]
