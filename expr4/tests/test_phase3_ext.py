"""Phase 3 EXTENSION (ext/p3e.py, ext/p3e_matched.py, ext/experiments/P3E_*.yaml; phase3/docs/P3E_PREREG.md).
CPU, fake policy + mock M3 / Audiobox, stages scaled down (original S1 2 / S2 4 / S3 6, extension S4 -> 8, S5 -> 12, 24 train
prompts). SYNTHETIC rewards: NOT results. Covers: R3 arm and R0-R2 byte-identical behaviour, the config regression, the fork
(checksums, read-only source, state migration), fork + continue == one uninterrupted run, the prompt schedule, the gates, the
evaluation items, the matched-update analysis and the YAML set (barrier, ids, hygiene)."""
import hashlib
import json
import os
import stat
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

import test_ext_train_helpers as H

pytestmark = pytest.mark.skipif(not H.READY, reason="GCCA project (gcca_experiment) not found; set GCCA_ROOT")

import common as C  # noqa: E402
import train as T  # noqa: E402
from test_phase3_trainer import FakeEval, N_TRAIN, _exp, _ok, _run, _scorer, p3tree  # noqa: E402,F401

HERE = Path(__file__).resolve().parent
EXP = HERE.parent / "ext" / "experiments"
FORBIDDEN = ("bach" + "elor1", "icc" + "id")
BARRIER = {"P3X_TEST_R0_s44", "P3X_TEST_R1_s44", "P3X_TEST_R2_s44"}


@pytest.fixture
def p3etree(p3tree, monkeypatch):
    from ext import p3e as X
    cfg, pol = p3tree
    monkeypatch.setattr(X, "STAGES_E", {"S1": 2, "S2": 4, "S3": 6, "S4": 8, "S5": 12})
    monkeypatch.setattr(X, "PREVIOUS_E", {"S1": 0, "S2": 2, "S3": 4, "S4": 6, "S5": 8})
    monkeypatch.setattr(X, "SAVE_ROUNDS_E", (1, 2, 4, 5, 6, 8, 10, 12))
    monkeypatch.setattr(X, "VAL_ROUNDS_E", (2, 4, 6, 8, 10, 12))
    monkeypatch.setattr(X, "RAW_VAL_ROUNDS_E", (4, 6, 8, 10, 12))
    monkeypatch.setattr(X, "SELECT_ROUNDS_E", (2, 4, 6, 8, 10, 12))
    monkeypatch.setattr(X, "EXT_FINALS", (8, 12))
    monkeypatch.setattr(X, "FORK_ROUND", 6)
    return cfg, pol


def _ecls(diag=True):
    from ext import p3e as X

    class E(X.P3ETrainer):
        def __init__(self, cfg, *a, **k):
            cfg = dict(cfg, _p3=dict(cfg["_p3"], diagnostics=diag))
            super().__init__(cfg, *a, **k)

        def make_evaluator(self):
            return FakeEval()
    return E


def _eexp(arm, stage, seed=42, **kw):
    return {"id": f"P3E_{arm}_{stage}_t", "type": "p3e_train", "arm": arm, "stage": stage, "seed": seed,
            "calibration": "ext/P3_CAL/calibration.json", **kw}


def _erun(cfg, pol, exp):
    from ext import p3e as X
    H.reset(pol)
    return X.run_train(cfg, exp, C.root(cfg) / "ext" / exp["id"], policy=pol, reward=_scorer(cfg), trainer_cls=_ecls())


def _fork_exp(arm, seed=42, **kw):
    return {"id": f"P3E_FORK_{arm}_t", "type": "p3e_fork", "arm": arm, "seed": seed, "src_round": 6,
            "calibration": "ext/P3_CAL/calibration.json", **kw}


def _gate_open(cfg, name="G"):
    C.write_json(C.root(cfg) / "ext" / name / "p3e_gate.json", {"open": True, "reasons": []})


# ---------------------------------------------------------------------------------------------------- math / regression
def test_r3_arm_and_r0_r2_unchanged():
    from ext import p3_math as M
    from ext import p3e as X
    rng = np.random.default_rng(0)
    m3, ce, pq = rng.normal(0.4, 0.2, 200), rng.normal(5.5, 1.0, 200), rng.normal(6.5, 0.8, 200)
    cal = M.calibration_stats(m3, ce, pq)
    c = M.components(m3, ce, pq, cal["stats"])
    for a in ("R0", "R1", "R2"):
        assert np.array_equal(X.arm_reward(a, c), M.arm_reward(a, c))                 # delegates: bit-identical
    r3 = X.arm_reward("R3", c)
    assert np.array_equal(r3, c["z_ab"]) and r3 is not c["z_ab"]
    assert np.std(r3) == pytest.approx(1.0) and np.mean(r3) == pytest.approx(0, abs=1e-12)
    assert "R3" not in M.ARMS and X.ARMS_E == ("R0", "R1", "R2", "R3")                 # the original constant is untouched
    orig = M.arm_reward
    with X._r3_patch():
        assert M.arm_reward is X.arm_reward
        assert np.array_equal(M.arm_reward("R3", c), c["z_ab"])
    assert M.arm_reward is orig
    with pytest.raises(ValueError):
        M.arm_reward("R3", c)                                                        # original function still refuses R3


def test_select_checkpoint_e_matches_original_and_extends():
    from ext import p3_math as M
    from ext import p3e as X
    val = {r: {"dclap": 0.0, "dkl": 0.0, "score": s} for r, s in ((10, 0.1), (20, 0.3), (25, 0.2), (50, 0.3))}
    assert X.select_checkpoint_e(val) == M.select_checkpoint(val)                      # same arithmetic, ties -> earlier
    val[100] = {"dclap": 0.0, "dkl": 0.0, "score": 0.5}
    val[75] = {"dclap": -0.02, "dkl": 0.0, "score": 0.9}                              # fails dCLAP >= -0.01
    assert X.select_checkpoint_e(val)["round"] == 100 and X.select_checkpoint_e(val, upto=50)["round"] == 20
    assert M.select_checkpoint(val)["round"] == 20                                    # the original rule never sees 100
    assert X.select_checkpoint_e({})["label"] == "NA"


def test_config_regression_and_extended_differences():
    import yaml as _y  # noqa: F401
    from ext import p3_math as M
    from ext import p3_train as P3
    from ext import p3e as X
    from ext import train_variant as TV
    full = C.load_config(root=Path("."))
    cal = {"_sha256": "x" * 64, "n": 200, "stats": {k: {"mean": 0.1, "std": 1.2} for k in ("m3", "ce", "pq", "ab_raw")}}
    for arm in ("R0", "R1", "R2"):
        for seed in (42, 43):
            orig = P3.resolve_train(full, arm, cal, n_train=200, seed=seed)
            mine = X._resolve(full, arm, cal, 200, seed, 50, M.SAVE_ROUNDS, M.VAL_ROUNDS, M.RAW_VAL_ROUNDS, repeat=False)
            assert C.train_fingerprint(orig) == C.train_fingerprint(mine)             # same resolver output, byte-identical
            assert C.canonical(orig["train"]) == C.canonical(mine["train"])
        assert C.train_fingerprint(X.resolve_base(full, arm, cal, 200, 42)) == \
            C.train_fingerprint(P3.resolve_train(full, arm, cal, n_train=200))
    # R3 differs from R0 only through train.ext.p3.arm
    r0, r3 = (X.resolve_base(full, a, cal, 200, 42)["train"] for a in ("R0", "R3"))
    assert r0["ext"]["p3"]["arm"] == "R0" and r3["ext"]["p3"]["arm"] == "R3"
    r3["ext"]["p3"]["arm"] = "R0"
    assert C.canonical(r0) == C.canonical(r3)
    # the extension changes exactly: rounds, prompt order, checkpoint rounds and the three p3 round lists
    o = X.resolve_base(full, "R1", cal, 200, 42)["train"]
    e = X.resolve_ext(full, "R1", cal, 200, 42)["train"]
    assert e["rounds"] == 200 and o["rounds"] == 50 and e["ext"]["prompt_order"] == "repeat" and "prompt_order" not in o["ext"]
    assert e["checkpoint_rounds"] == [0, 5, 10, 20, 25, 30, 40, 50, 75, 100, 125, 150, 175, 200]
    assert e["ext"]["p3"]["save_rounds"][:7] == [5, 10, 20, 25, 30, 40, 50] and e["ext"]["p3"]["save_rounds"][7:] == \
        [75, 100, 125, 150, 175, 200]
    assert e["ext"]["p3"]["val_rounds"][-6:] == [75, 100, 125, 150, 175, 200] and 75 in e["ext"]["p3"]["raw_val_rounds"]
    for t in (o, e):
        for k in ("rounds", "checkpoint_rounds"):
            t.pop(k)
        t["ext"].pop("prompt_order", None)
        t["ext"].pop("changed")                    # bookkeeping list: formal rounds = 200 is dropped, prompt_order appears
        for k in ("save_rounds", "val_rounds", "raw_val_rounds"):
            t["ext"]["p3"].pop(k)
    assert C.canonical(o) == C.canonical(e)                    # LR, c_ref, EMA, 4 x 4, timesteps, LoRA, ... identical
    assert e["methods"]["diffusion_nft"]["learning_rate"] == 4e-5 and e["diffusion_nft"]["reference_coefficient"] == 1.0
    assert e["ext"]["ema"]["decay"] == 0.99 and e["prompts_per_round"] == 4 and e["group_size"] == 4
    # existing experiments: formal DDPO / NFT and an existing variant resolve exactly as the pre-P3E gold
    gold = json.loads((HERE / "data" / "p3_port_train_variant_resolution.json").read_text(encoding="utf-8"))["entries"]
    assert C.train_fingerprint(full) == gold["formal"]["train_fingerprint"]
    for m in ("ddpo", "diffusion_nft"):
        assert C.train_fingerprint(TV.apply_overrides(full, m, {}, n_train=200)) == gold["formal"]["train_fingerprint"]
    ex = yaml.safe_load((EXP / "P2_Q4_modern_highstrong_s42.yaml").read_text(encoding="utf-8"))
    v = ex if not ex.get("variants") else ex["variants"][0]
    r = TV.apply_overrides(full, TV._method(v), v.get("overrides") or {}, n_train=200)
    want = gold["P2_Q4_modern_highstrong_s42"]
    assert C.train_fingerprint(r) == want["train_fingerprint"]
    assert hashlib.sha256(C.canonical(r["train"])).hexdigest() == want["train_sha256"]


def test_gate_rules_pure():
    from ext import p3e as X
    ok = {"stopped": False, "have100": True, "drift75": 1.0, "drift100": 1.05, "m3_raw50": 0.0, "m3_raw100": 0.0}
    grow = dict(ok, drift100=1.10)
    up = dict(ok, m3_raw100=0.01)
    assert not X.s5_gate({"R0": ok, "R1": ok, "R2": ok})["open"]                      # plateau
    assert X.s5_gate({"R0": ok, "R1": grow, "R2": ok})["open"]                        # drift grew 10 % (>= 10 %)
    assert not X.s5_gate({"R0": ok, "R1": dict(ok, drift100=1.0999), "R2": ok})["open"]
    assert X.s5_gate({"R0": up, "R1": ok, "R2": ok})["open"]                          # raw val M3 up
    g = X.s5_gate({"R0": grow, "R1": dict(grow, stopped=True), "R2": grow})
    assert not g["open"] and any("stop rule" in r for r in g["reasons"])              # a stopped arm closes the triplet
    assert not X.s5_gate({"R0": dict(grow, have100=False), "R1": grow, "R2": grow})["open"]
    assert not X.s5_gate({})["open"]
    e = {"stopped": False, "have50": True, "diag_ready": True}
    assert X.entry_gate({"R0": e, "R1": e, "R2": e}, True)["open"]
    assert not X.entry_gate({"R0": e, "R1": dict(e, stopped=True), "R2": e}, True)["open"]
    assert not X.entry_gate({"R0": e, "R1": e, "R2": e}, False)["open"]               # no consent record
    assert not X.entry_gate({"R0": e, "R1": e, "R2": e}, True, seed_ok=False)["open"]
    assert not X.entry_gate({"R0": e, "R1": e, "R2": e}, True, {"D-STEP": False, "D-EMA": False}, True)["open"]
    assert X.entry_gate({"R0": e, "R1": e, "R2": e}, True, {"D-STEP": True, "D-EMA": False}, True)["open"]


def _fake_run(root, name, rounds=(50,), stop=False, drift=None, m3raw=None, summary=True, gd=True):
    """A hand-made run folder (complete checkpoints with a dummy state.pt, p3_checkpoints.csv, raw val records)."""
    rd = root / "ext" / name / "run"
    for r in rounds:
        d = rd / "checkpoints" / f"round_{r:03d}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "state.pt").write_bytes(b"x" * (r + 1))
        C.write_json(d / "META.json", {"round": r, "state_sha256": C.sha256_file(d / "state.pt")})
    rows = [{"round": r, "drift_raw": (drift or {}).get(r), "gd_cos": -0.1 if gd else "", "gd_ratio_ref_nft": 0.3,
             "ema_raw_dw_ratio": 0.5} for r in (30, 40, 50, 75, 100)]
    C.write_csv(rd / "p3_checkpoints.csv", rows, ["round", "drift_raw", "gd_cos", "gd_ratio_ref_nft", "ema_raw_dw_ratio"])
    if summary:
        C.write_json(rd / "p3_val_summary.json", {"selection_final": {"round": 50}})
    for r, m in (m3raw or {}).items():
        C.write_json(rd / "val" / f"round_{r:03d}" / "p3_val.json", {"weights": {"raw": {"means": {"m3": m}}}})
    if stop:
        C.write_json(rd / "P3_STOP.json", {"reason": "test"})
    return rd


def test_gate_items_read_the_run_folders(tmp_path):
    from ext import p3e as X
    cfg = C.load_config(root=tmp_path)
    root = C.root(cfg)
    for a in ("R0", "R1", "R2"):
        _fake_run(root, f"P3_{a}_run", (50,), drift={30: 1.0, 40: 1.2, 50: 1.4})
        _fake_run(root, f"P3E_{a}_run", (50, 75, 100), drift={75: 2.0, 100: 2.0 if a != "R1" else 2.3},
                  m3raw={50: 0.1, 100: 0.1})
    ent = {"id": "P3E_GATE_ENT_s42", "type": "p3e_gate", "gate": "entry", "seed": 42, "arms": ["R0", "R1", "R2"],
           "require_consent": True, "consent_file": "ext/P3E_CONSENT/consent.json"}
    r = X.run_gate(cfg, ent, root / "ext" / ent["id"])
    g = C.read_json(root / "ext" / ent["id"] / "p3e_gate.json")
    assert r["extra"]["open"] is False and "no teammate-consent record" in g["reasons"]
    C.write_json(root / "ext" / "P3E_CONSENT" / "consent.json", {"teammate_consent": True})
    X.run_gate(cfg, ent, root / "ext" / ent["id"])
    assert C.read_json(root / "ext" / ent["id"] / "p3e_gate.json")["open"] is True
    (root / "ext" / "P3_R1_run" / "run" / "P3_STOP.json").write_text("{}")
    X.run_gate(cfg, ent, root / "ext" / ent["id"])
    assert C.read_json(root / "ext" / ent["id"] / "p3e_gate.json")["open"] is False
    s5 = {"id": "P3E_GATE_S5_s42", "type": "p3e_gate", "gate": "s5", "seed": 42, "arms": ["R0", "R1", "R2"]}
    X.run_gate(cfg, s5, root / "ext" / s5["id"])
    g = C.read_json(root / "ext" / s5["id"] / "p3e_gate.json")
    assert g["open"] is True and g["evidence"]["R1"]["drift_growth_75_100"] == pytest.approx(0.15)       # one arm moves
    assert g["evidence"]["R0"]["progress"] is False
    s43 = {"id": "P3E_GATE_S5_s43", "type": "p3e_gate", "gate": "s5", "seed": 43, "arms": ["R0"],
           "seed_gate": {"seed": 42, "item": "P3E_GATE_S5_s42"}}
    _fake_run(root, "P3E_R0_s43_run", (50, 75, 100), drift={75: 2.0, 100: 3.0})
    X.run_gate(cfg, s43, root / "ext" / s43["id"])
    assert C.read_json(root / "ext" / s43["id"] / "p3e_gate.json")["open"] is True
    C.write_json(root / "ext" / "P3E_GATE_S5_s42" / "p3e_gate.json", {"open": False})
    X.run_gate(cfg, s43, root / "ext" / s43["id"])
    assert C.read_json(root / "ext" / s43["id"] / "p3e_gate.json")["open"] is False


# ---------------------------------------------------------------------------------------------------- trainer / fork
def _keys_equal(a, b, skip=()):
    return all(torch.equal(a[k].float(), b[k].float()) for k in a if k not in skip)


def test_fork_continue_equals_uninterrupted_and_source_untouched(p3etree):
    from ext import p3_train as P3
    from ext import p3e as X
    cfg, pol = p3etree
    root = C.root(cfg)
    for st in ("S1", "S2", "S3"):
        assert _ok(_run(cfg, pol, "R0", st))
    src = root / "ext" / "P3_R0_run" / "run"
    for st in ("S1", "S2", "S3"):                                         # R1 too, to see a second arm fork
        assert _ok(_run(cfg, pol, "R1", st))
    before = X.tree_manifest(src)
    mt = {f: f.stat().st_mode for f in src.rglob("*")}
    if os.name == "posix":                                              # opened read-only: any write would raise
        for f in sorted(src.rglob("*"), reverse=True):
            f.chmod(stat.S_IMODE(f.stat().st_mode) & ~0o222)
        src.chmod(stat.S_IMODE(src.stat().st_mode) & ~0o222)
    try:
        fe = _fork_exp("R0")
        st = X.run_fork(cfg, fe, root / "ext" / fe["id"])
    finally:
        if os.name == "posix":
            for f in [src, *sorted(src.rglob("*"))]:
                f.chmod(mt.get(f, 0o755) if f != src else 0o755)
    assert _ok(st), (st["failed"], st["counts"], st["expected"])
    assert X.tree_manifest(src) == before                                 # path / size / mtime / sha256 of the source
    dst = root / "ext" / "P3E_R0_run" / "run"
    mk = C.read_json(dst / X.FORK_MARKER)
    assert mk["verified"] and mk["payload_digest"] and all(k.endswith("ext/p3e.py") for k in mk["code_diff"]) and mk["migrated_fields"] == [
        "fingerprint", "code_sha256", "ext_state.ckpt_rounds", "cursor.next_prompt"]
    for name, sha in mk["files"].items():                                 # every copied file checksum-verified
        assert C.sha256_file(dst / name) == sha == (C.sha256_file(src / name) if (src / name).is_file() else sha)
    a = torch.load(src / "checkpoints" / "round_006" / "state.pt", weights_only=False)
    b = torch.load(dst / "checkpoints" / "round_006" / "state.pt", weights_only=False)
    skip = X.STATE_MIGRATED
    assert X.payload_digest(a, skip) == X.payload_digest(b, skip) == mk["payload_digest"]
    assert a["fingerprint"] != b["fingerprint"] and b["round"] == 6 and a["counters"] == b["counters"]
    assert _keys_equal(a["lora"], b["lora"]) and _keys_equal(a["ext_state"]["ema"], b["ext_state"]["ema"])
    assert b["ext_state"]["ema_step"] == a["ext_state"]["ema_step"] == 6
    assert torch.equal(a["rng"]["torch"], b["rng"]["torch"]) and a["optimizer"]["state"][0]["step"] == b["optimizer"]["state"][0]["step"]
    for t in ("raw", "ema"):
        assert C.sha256_file(dst / "checkpoints" / "round_006" / f"lora_{t}.pt") == \
            C.sha256_file(src / "checkpoints" / "round_006" / f"lora_{t}.pt")
    assert not (dst / "STATUS.json").exists() and not (dst / "resolved_config.yaml").exists()
    # idempotent; a different or half-made destination is refused
    again = X.run_fork(cfg, fe, root / "ext" / fe["id"])
    assert again["extra"]["payload_digest"] == mk["payload_digest"]
    (dst / X.FORK_MARKER).unlink()
    from algorithms import NonRetryableError
    with pytest.raises(NonRetryableError, match="refusing to touch"):
        X.run_fork(cfg, fe, root / "ext" / fe["id"])
    (dst / X.FORK_MARKER).write_text(json.dumps(mk), encoding="utf-8")
    # ---- continue S4 / S5 from the fork
    s4 = _erun(cfg, pol, _eexp("R0", "S4", run_name="P3E_R0_run"))
    assert _ok(s4), (s4["failed"], s4["counts"], s4["expected"])
    assert s4["counts"]["checkpoints"] == [6, 8] and s4["counts"]["val_rounds"] == [0, 1, 2, 4, 5, 6, 8]
    s5 = _erun(cfg, pol, _eexp("R0", "S5", run_name="P3E_R0_run"))
    assert _ok(s5), (s5["failed"], s5["counts"], s5["expected"])
    rows = C.read_csv(dst / "training_log.csv")
    assert [int(r["round"]) for r in rows] == list(range(1, 13))
    assert rows[6]["p3_prompts"] == rows[0]["p3_prompts"] and rows[11]["p3_prompts"] == rows[5]["p3_prompts"]   # cycled order
    seen = [p for r in rows[:6] for p in r["p3_prompts"].split(";")]
    assert len(set(seen)) == 24                                           # epoch 1 = each prompt once, as in the original
    assert [r["p3_inv_pass"] in ("1", "True") for r in rows] == [True] * 12
    summ = C.read_json(dst / "p3_val_summary.json")
    assert set(summ["rounds"]) == {"2", "4", "6", "8", "10", "12"} and set(summ["selection_by_final"]) == {"6", "8", "12"}
    assert set(summ["rounds"]["8"]) == {"ema", "raw"} and C.read_csv(dst / "p3_checkpoints.csv")[-1]["round"] == "12"
    # the original folder is still exactly as it was
    assert X.tree_manifest(src) == before
    # uninterrupted run with the extended config from scratch gives the same trajectory
    exp_u = _eexp("R0", "S5", run_name="P3E_R0_unint")
    p = X.plan(cfg, exp_u, root / "ext" / "unint")
    H.reset(pol)
    TV = __import__("ext.train_variant", fromlist=["x"])
    TV.reset_policy(pol, p["cfg"], int(p["cfg"]["train"]["lora"]["init_seed"]))
    T.train(p["cfg"], "diffusion_nft", policy=pol, reward=_scorer(cfg), log=lambda *_: None, trainer_cls=_ecls(), until=8)
    u = torch.load(p["run_dir"] / "checkpoints" / "round_008" / "state.pt", weights_only=False)
    f = torch.load(dst / "checkpoints" / "round_008" / "state.pt", weights_only=False)
    ex = (*X.STATE_MIGRATED, ("counters", "elapsed"))
    assert X.payload_digest(u, ex) == X.payload_digest(f, ex)             # raw, EMA, AdamW, RNG, counters all equal
    assert u["fingerprint"] == f["fingerprint"]
    # R1 fork exists independently; R0 and R1 forks share nothing
    X.run_fork(cfg, _fork_exp("R1"), root / "ext" / "P3E_FORK_R1_t")
    assert (root / "ext" / "P3E_R1_run" / "run" / X.FORK_MARKER).is_file()
    # the R0 invariance record of the extension rounds
    assert all(float(r["p3_inv_max_abs_dA"]) <= 1e-5 for r in rows)
    assert P3 is not None


def test_fork_refusals(p3etree):
    from algorithms import NonRetryableError
    from ext import p3e as X
    cfg, pol = p3etree
    root = C.root(cfg)
    for st in ("S1", "S2", "S3"):
        assert _ok(_run(cfg, pol, "R2", st))
    src = root / "ext" / "P3_R2_run" / "run"
    with pytest.raises(NonRetryableError, match="code differs"):
        X.fork_run(src, root / "ext" / "X1" / "run", src_round=6, want_src_fp=C.read_json(
            src / "checkpoints" / "round_006" / "META.json")["fingerprint"], new_fp="f" * 64,
            new_code=dict(X.full_code_record(), **{"expr4/train.py": "0" * 64}), new_ckpt_rounds=[0, 6], next_prompt=None)
    assert not (root / "ext" / "X1").exists() or not (root / "ext" / "X1" / "run").exists()
    with pytest.raises(NonRetryableError, match="fingerprint differs"):
        X.fork_run(src, root / "ext" / "X2" / "run", src_round=6, want_src_fp="e" * 64, new_fp="f" * 64,
                   new_code=X.full_code_record(), new_ckpt_rounds=[0, 6], next_prompt=None)
    with pytest.raises(NonRetryableError, match="missing or incomplete"):
        X.fork_run(src, root / "ext" / "X3" / "run", src_round=3, want_src_fp="e" * 64, new_fp="f" * 64,
                   new_code=X.full_code_record(), new_ckpt_rounds=[0, 6], next_prompt=None)
    (src / "P3_STOP.json").write_text("{}")
    with pytest.raises(NonRetryableError, match="stop rule"):
        X.run_fork(cfg, _fork_exp("R2"), root / "ext" / "F")
    (src / "P3_STOP.json").unlink()
    # a code difference confined to the allowed new module is accepted (and recorded)
    rec = X.fork_run(src, root / "ext" / "X4" / "run", src_round=6, want_src_fp=C.read_json(
        src / "checkpoints" / "round_006" / "META.json")["fingerprint"], new_fp="f" * 64,
        new_code=X.full_code_record(), new_ckpt_rounds=[0, 6], next_prompt=None)
    assert rec["code_diff"] and all(k.endswith("ext/p3e.py") for k in rec["code_diff"])
    # S4 on a folder that is not a verified fork
    with pytest.raises(NonRetryableError, match="not a verified fork"):
        _erun(cfg, pol, _eexp("R2", "S4", run_name="X9"))
    with pytest.raises(ValueError, match="only R3 is trained from scratch"):
        _erun(cfg, pol, _eexp("R1", "S1"))


def test_code_record_matches_trainer_and_p3_digests_unmoved(p3etree):
    from ext import p3_train as P3
    from ext import p3e as X
    cfg, pol = p3etree
    exp = _eexp("R3", "S1")
    p = X.plan(cfg, exp, C.root(cfg) / "ext" / "t")
    tr = _ecls()(p["cfg"], "diffusion_nft", pol, _scorer(cfg), log=lambda *_: None)
    assert tr.code == X.full_code_record()                                # what the fork writes == what S4 expects
    # the Phase 3 trainer's own record never mentions the P3E module
    pt = _trainer_plain(p, pol, cfg)
    assert not any(k.endswith("p3e.py") for k in pt.code) and any(k.endswith("p3e.py") for k in tr.code)
    assert P3.P3_CODE == ("p3_math.py", "p3_reward.py", "p3_metrics.py", "p3_train.py", "num_refdev_unified.py")


def _trainer_plain(p, pol, cfg):
    from ext import p3_train as P3
    from test_phase3_trainer import _trainer_cls
    return _trainer_cls()(p["cfg"], "diffusion_nft", pol, _scorer(cfg), log=lambda *_: None)


def test_r3_trains_and_r0_r2_path_is_bit_identical(p3etree):
    from ext import p3_train as P3
    from ext import p3e as X
    cfg, pol = p3etree
    root = C.root(cfg)
    for st in ("S1", "S2", "S3"):
        r = _erun(cfg, pol, _eexp("R3", st))
        assert _ok(r), (st, r["failed"], r["counts"], r["expected"])
    rd = root / "ext" / "P3E_R3_base_run" / "run"
    rows = C.read_csv(rd / "training_log.csv")
    assert [int(x["round"]) for x in rows] == [1, 2, 3, 4, 5, 6]
    for x in rows:                                                         # the training reward IS z_Audiobox
        got = [float(v) for v in x["raw_rewards"].split(";")]
        assert len(got) == 16 and got == pytest.approx([float(v) for v in x["p3_z_ab"].split(";")], abs=1e-12)
        assert got != pytest.approx([float(v) for v in x["p3_z_m3"].split(";")], abs=1e-9)
    assert C.read_json(rd / "p3_val_summary.json")["selection_final"] is not None
    # R0 / R1 / R2 through P3ETrainer (the P3 handler with the P3E trainer class) == through P3Trainer
    for arm in ("R0", "R1", "R2"):
        H.reset(pol)
        e = _exp(arm, "S1", run_name=f"P3_{arm}_plain")
        P3.run(cfg, e, root / "ext" / e["id"], policy=pol, reward=_scorer(cfg), trainer_cls=_plain_cls())
        H.reset(pol)
        e2 = dict(_exp(arm, "S1", run_name=f"P3_{arm}_viaE"), id=f"P3_{arm}_S1_viaE")
        P3.run(cfg, e2, root / "ext" / e2["id"], policy=pol, reward=_scorer(cfg), trainer_cls=_ecls())
        a = torch.load(root / "ext" / f"P3_{arm}_plain" / "run" / "checkpoints" / "round_002" / "state.pt", weights_only=False)
        b = torch.load(root / "ext" / f"P3_{arm}_viaE" / "run" / "checkpoints" / "round_002" / "state.pt", weights_only=False)
        ex = (("code_sha256",),)
        assert X.payload_digest(a, ex + (("counters", "elapsed"),)) == X.payload_digest(b, ex + (("counters", "elapsed"),))
        la = C.read_csv(root / "ext" / f"P3_{arm}_plain" / "run" / "training_log.csv")
        lb = C.read_csv(root / "ext" / f"P3_{arm}_viaE" / "run" / "training_log.csv")
        assert [x["raw_rewards"] for x in la] == [x["raw_rewards"] for x in lb]
        assert [x["p3_weights_r"] for x in la] == [x["p3_weights_r"] for x in lb]


def _plain_cls():
    from test_phase3_trainer import _trainer_cls
    return _trainer_cls()


def test_closed_gate_skips_and_open_gate_runs(p3etree):
    from ext import p3e as X
    cfg, pol = p3etree
    root = C.root(cfg)
    for st in ("S1", "S2", "S3"):
        assert _ok(_run(cfg, pol, "R0", st))
    X.run_fork(cfg, _fork_exp("R0"), root / "ext" / "F")
    C.write_json(root / "ext" / "GC" / "p3e_gate.json", {"open": False, "reasons": ["plateau"]})
    e = _eexp("R0", "S4", run_name="P3E_R0_run", gate="GC")
    st = _erun(cfg, pol, e)
    assert _ok(st) and st["extra"]["skipped_by_gate"] and any("SKIPPED by gate" in n for n in st["notes"])
    assert not (root / "ext" / "P3E_R0_run" / "run" / "STATUS.json").exists()
    assert [d.name for d in (root / "ext" / "P3E_R0_run" / "run" / "checkpoints").glob("*")] == ["round_006"]
    from algorithms import NonRetryableError
    with pytest.raises(NonRetryableError, match="has no record"):
        _erun(cfg, pol, _eexp("R0", "S4", run_name="P3E_R0_run", gate="NOPE"))
    _gate_open(cfg, "GO")
    st = _erun(cfg, pol, _eexp("R0", "S4", run_name="P3E_R0_run", gate="GO"))
    assert _ok(st) and not st["extra"].get("skipped_by_gate")


def test_eval_items_and_matched_analysis(p3etree):
    from ext import p3_eval as PE
    from ext import p3e as X
    from ext import p3e_matched as MA
    cfg, pol = p3etree
    root = C.root(cfg)
    for st in ("S1", "S2", "S3"):
        assert _ok(_run(cfg, pol, "R0", st))
        assert _ok(_erun(cfg, pol, _eexp("R3", st)))
    X.run_fork(cfg, _fork_exp("R0"), root / "ext" / "F0")
    X.run_fork(cfg, _fork_exp("R3", source_run="P3E_R3_base_run"), root / "ext" / "F3")
    for arm in ("R0", "R3"):
        for st in ("S4", "S5"):
            assert _ok(_erun(cfg, pol, _eexp(arm, st, run_name=f"P3E_{arm}_run")))
    sc = _scorer(cfg)
    H.reset(pol)
    ce = {"id": "P3E_CK_R0_s42_S5", "type": "p3e_ckpt_eval", "arm": "R0", "seed": 42, "source": "ext", "split": "val",
          "checkpoints": [8, 12], "weights": ["raw", "ema"], "calibration": "ext/P3_CAL/calibration.json"}
    st = X.run_ckpt_eval(cfg, ce, root / "ext" / ce["id"], policy=pol, scorer=sc, evaluator=FakeEval())
    assert _ok(st), (st["failed"], st["counts"], st["expected"])
    rep = C.read_json(root / "ext" / ce["id"] / "p3_ckpt_eval.json")
    assert set(rep["sets"]) == {"raw_u8", "ema_u8", "raw_u12", "ema_u12"}
    assert rep["sets"]["raw_u12"]["drift"]["D_mean"] > rep["sets"]["ema_u12"]["drift"]["D_mean"] > 0
    assert PE._arm_setup.__name__ == "_arm_setup"                          # the patch is undone
    H.reset(pol)
    ce3 = dict(ce, id="P3E_CK_R3_s42_S3", arm="R3", source="base", checkpoints=[4, 6])
    st = X.run_ckpt_eval(cfg, ce3, root / "ext" / ce3["id"], policy=pol, scorer=sc, evaluator=FakeEval())
    assert _ok(st), (st["failed"], st["counts"], st["expected"])
    H.reset(pol)
    te = {"id": "P3E_TEST_R0_s42", "type": "p3e_test", "arm": "R0", "seed": 42, "source": "ext", "final": "auto",
          "picks": ["ema_final", "raw_final", "valsel"], "calibration": "ext/P3_CAL/calibration.json"}
    st = X.run_test(cfg, te, root / "ext" / te["id"], policy=pol, scorer=sc, evaluator=FakeEval())
    assert _ok(st), (st["failed"], st["notes"])
    idx = C.read_json(root / "ext" / te["id"] / "p3e_test_index.json")
    assert idx["final"] == 12 and list(idx["records"])[:2] == ["R0e_ema_u12", "R0e_raw_u12"]
    clips = C.read_csv(root / "ext" / te["id"] / "R0e_ema_u12" / "clips.csv")
    assert [int(x["seed"]) for x in clips] == [C.seed_for("expr4_test", x["prompt_id"]) for x in clips]
    H.reset(pol)
    t50 = dict(te, id="P3E_TEST50_R3_s42", arm="R3", source="base", final=6)
    st = X.run_test(cfg, t50, root / "ext" / t50["id"], policy=pol, scorer=sc, evaluator=FakeEval())
    assert _ok(st) and "R3_ema_u6" in C.read_json(root / "ext" / t50["id"] / "p3e_test_index.json")["records"]
    # a stopped / missing arm is reported as stopped, no substitute
    (root / "ext" / "P3E_R3_run" / "run" / "P3_STOP.json").write_text("{}")
    t3 = dict(te, id="P3E_TEST_R3_s42", arm="R3")
    st = X.run_test(cfg, t3, root / "ext" / t3["id"], policy=pol, scorer=sc, evaluator=FakeEval())
    assert _ok(st) and st["extra"]["stopped"]
    (root / "ext" / "P3E_R3_run" / "run" / "P3_STOP.json").unlink()
    H.reset(pol)
    tb = {"id": "P3_TEST_B0", "type": "p3_test", "baselines": {"B0": "formal:baseline"},
          "calibration": "ext/P3_CAL/calibration.json"}
    assert _ok(PE.run_test(cfg, tb, root / "ext" / tb["id"], policy=pol, scorer=sc, evaluator=FakeEval()))
    ss = {"id": "P3E_TEST_STATS_s42", "type": "p3e_test_stats", "items": ["P3E_TEST_R0_s42"],
          "phase3_items": ["P3_TEST_B0"], "references": ["B0", "R0e_ema_u8", "R0e_ema_u12"]}
    st = X.run_test_stats(cfg, ss, root / "ext" / ss["id"])
    assert _ok(st), st["notes"]
    comps = C.read_json(root / "ext" / ss["id"] / "p3e_test_stats.json")["comparisons"]
    assert "R0e_ema_u12__vs__B0" in comps and "R0e_raw_u12__vs__R0e_ema_u12" in comps
    assert not any("u8" in k for k in comps if "R0e_ema_u8__vs" in k)       # u8 reference has no record: not compared
    # ---- matched effective update analysis (CPU, analysis only)
    ex = {"id": "P3E_MATCHED", "type": "p3e_matched", "grid_points": 4, "series": [
        {"name": "R0", "run": "ext/P3E_R0_run/run", "earlier_runs": ["ext/P3_R0_run/run"]},
        {"name": "R3", "run": "ext/P3E_R3_run/run", "earlier_runs": ["ext/P3E_R3_base_run/run"]},
        {"name": "GONE", "run": "ext/NOPE/run"}]}
    src_before = X.tree_manifest(root / "ext" / "P3_R0_run" / "run", with_hash=False)
    st = MA.run(cfg, ex, root / "ext" / ex["id"])
    assert st["counts"] == {"series": 2} and any("GONE" in n for n in st["notes"]) and not st["failed"]
    rep = C.read_json(root / "ext" / ex["id"] / "p3e_matched.json")
    assert "analysis only" in rep["status"] and set(rep["series"]) == {"R0", "R3"}
    rr = rep["rows"]["R0"]
    assert [r["round"] for r in rr] == [0, 1, 2, 4, 5, 6, 8, 10, 12] and rr[0]["drift"] == 0.0
    assert rep["series"]["R0"]["path_kind"].startswith("exact") and rr[-1]["path_exact"] > rr[-1]["drift"] > 0
    assert rr[-1]["adam_eff"] > 0 and rr[-1]["dw_fro"] > 0
    assert any(k.startswith("R0__vs__R3__drift__") for k in rep["comparisons"])
    assert X.tree_manifest(root / "ext" / "P3_R0_run" / "run", with_hash=False) == src_before   # inputs read-only


# ---------------------------------------------------------------------------------------------------- pure analysis helpers
def test_matched_helpers():
    from ext import p3e_matched as MA
    assert MA.interp([0, 1, 2], [0, 10, 20], 1.5) == pytest.approx(15) and MA.interp([0, 1], [0, 1], 2) is None
    a = {"x": {"drift": [0, 1, 2, 3]}, "y": {"m3_raw": [0.0, 0.1, 0.2, 0.3]}}
    b = {"x": {"drift": [0, 2, 4]}, "y": {"m3_raw": [0.0, 0.1, 0.2]}}
    t = MA.matched_table(a, b, "drift", "m3_raw", points=3)
    assert t["status"] == "OK" and t["range"] == [0.0, 3.0]
    assert t["rows"][-1]["a"] == pytest.approx(0.3) and t["rows"][-1]["b"] == pytest.approx(0.15)      # matched drift 3
    assert MA.matched_table(a, {"x": {"drift": [5, 6]}, "y": {"m3_raw": [1, 2]}}, "drift", "m3_raw")["status"] == "NA"
    ser = {"x": {"updates": [0, 10, 20], "drift": [0.0, 1.0, 3.0]}}
    assert MA.inverse_updates(ser, "drift", 2.0) == pytest.approx(15) and MA.inverse_updates(ser, "drift", 9.0) is None
    st = {"state": {0: {"step": torch.tensor(10.0), "exp_avg": torch.full((4,), 0.2), "exp_avg_sq": torch.full((4,), 0.04)}},
          "param_groups": [{"lr": 4e-5, "betas": (0.9, 0.999), "eps": 1e-8}]}
    m, v = 0.2 / (1 - 0.9 ** 10), 0.04 / (1 - 0.999 ** 10)
    assert MA.adam_effective_step(st) == pytest.approx(np.sqrt(4) * 4e-5 * m / (np.sqrt(v) + 1e-8), rel=1e-6)
    assert MA.adam_effective_step({}) is None


def test_payload_digest_and_migration_are_sensitive():
    from ext import p3e as X
    sd = {"lora": {"a": torch.arange(4.0)}, "ext_state": {"ckpt_rounds": [0, 5], "ema": {"a": torch.ones(2)}},
          "cursor": {"next_prompt": None, "next_round": 51}, "fingerprint": "a", "code_sha256": {"f": "1"},
          "optimizer": {"state": {0: {"step": torch.tensor(5.0)}}}, "rng": {"numpy": ("MT19937", np.arange(3), 1, 0, 0.0)}}
    m = X.migrate_state(sd, "b", {"f": "2"}, [0, 5, 10], "p")
    assert sd["fingerprint"] == "a" and m["fingerprint"] == "b" and m["cursor"]["next_prompt"] == "p"
    assert X.payload_digest(sd, X.STATE_MIGRATED) == X.payload_digest(m, X.STATE_MIGRATED)
    assert X.payload_digest(sd) != X.payload_digest(m)
    bad = dict(m, lora={"a": torch.arange(4.0) + 1e-7})
    assert X.payload_digest(bad, X.STATE_MIGRATED) != X.payload_digest(sd, X.STATE_MIGRATED)
    bad = dict(m, optimizer={"state": {0: {"step": torch.tensor(6.0)}}})
    assert X.payload_digest(bad, X.STATE_MIGRATED) != X.payload_digest(sd, X.STATE_MIGRATED)
    bad = dict(m, rng={"numpy": ("MT19937", np.arange(3) + 1, 1, 0, 0.0)})
    assert X.payload_digest(bad, X.STATE_MIGRATED) != X.payload_digest(sd, X.STATE_MIGRATED)


# ---------------------------------------------------------------------------------------------------- YAML set
def _ids():
    # wave 33 E3 (arm RPC, item types p3e_pc_*) is a separate, later item set: tests/test_p3e_pc.py
    return sorted(p.stem for p in EXP.glob("P3E_*.yaml") if "_RPC_" not in p.stem)


def _closure(items, i, seen=None):
    seen = set() if seen is None else seen
    c = items[i]["controller"]
    for d in list(c.get("after") or []) + list(c.get("after_ended") or []):
        if d not in seen:
            seen.add(d)
            if d in items:
                _closure(items, d, seen)
    return seen


def test_p3e_yamls(tmp_path):
    from ext import run_ext as R
    ids = _ids()
    assert len(ids) == 102
    items = {i: R.load_experiment(i) for i in ids}
    existing = {p.stem for p in EXP.glob("*.yaml")}
    for i, e in items.items():
        assert len(i) <= 48 and i.replace("_", "").isalnum() and not any(i.endswith(f"_r{n}") for n in range(2, 10))
        c = e["controller"]
        assert c["priority"] == {0: 120, 1: 85}[c["lane"]] and c["minutes"] >= e["minutes_estimate"] and isinstance(c.get("after"), list)
        assert c["lane"] in (0, 1)
        txt = (EXP / f"{i}.yaml").read_text(encoding="utf-8")
        assert not any(w in txt.lower() for w in FORBIDDEN) and "/shared/" not in txt and "/home/" not in txt
        R.handler(e["type"])                                                # handler imports
        for d in list(c["after"]) + list(c.get("after_ended") or []):
            assert d in existing, (i, d)                                     # every dependency is a real item
        if c["lane"] == 0:                                                   # TRACK_RULES lane-0 barrier
            assert BARRIER <= _closure(items, i) | set(c.get("after_ended") or []), i
            assert BARRIER <= set(c.get("after_ended") or []), i
        if e["type"] in ("p3e_matched", "p3e_test_stats", "p3e_gate", "p3e_ckpt_eval", "p3e_fork"):
            assert c["lane"] == 1                                           # analysis / CPU items stay off lane 0
    # no id is a prefix of another id of the whole experiment set (the deploy builder matches exp_prefix by string prefix)
    allids = sorted(existing)
    bad = [(a, b) for a in ids for b in allids if a != b and (a.startswith(b) or b.startswith(a))]
    assert bad == []
    # the deployed Phase 3 YAMLs are not edited: their types are the Phase 3 ones and none lists a P3E item
    for p in EXP.glob("P3_*.yaml"):
        assert "P3E" not in p.read_text(encoding="utf-8")
    for p in EXP.glob("P3X_*.yaml"):
        assert "P3E" not in p.read_text(encoding="utf-8")
    # seeds, arms and stages
    for s in (42, 43, 44):
        for a in ("R0", "R1", "R2", "R3"):
            for st in ("S4", "S5"):
                e = items[f"P3E_{a}_s{s}_S{st[1]}"]
                assert e["arm"] == a and e["stage"] == st and e["seed"] == s and e["gate"]
            assert items[f"P3E_FORK_{a}_s{s}"]["controller"]["lane"] == 1
            assert items[f"P3E_{a}_s{s}_S4"]["controller"]["after"][-1] == "P3E_SMOKE_CONT"     # smoke gate
        for st in ("S1", "S2", "S3"):
            e = items[f"P3E_R3_s{s}_{st}"]
            assert e["arm"] == "R3" and e["stage"] == st and e["controller"]["lane"] == 0
        assert items[f"P3E_R3_s{s}_S1"]["controller"]["after"][-1] == "P3E_SMOKE_R3"
        assert items[f"P3E_GATE_ENT_s{s}"]["require_consent"] is True
    assert items["P3E_GATE_ENT_s43"]["seed_gate"]["seed"] == 42 and items["P3E_GATE_S5_s44"]["seed_gate"]["item"] == "P3E_GATE_S5_s42"
    for s in (43, 44):                                                       # no R0-R2 s43 / s44 0-50 duplicates here
        assert not [i for i in ids if i.startswith(f"P3E_R{0}_s{s}_S1") or i.startswith(f"P3E_R1_s{s}_S1")]
    assert items["P3E_SMOKE_CONT"]["smoke_rounds"] == 6 and items["P3E_SMOKE_R3"]["smoke_rounds"] == 3


def test_yaml_files_reload_through_the_real_checks(tmp_path):
    """Every train / fork / ckpt-eval / test YAML resolves against the real config machinery with a synthetic calibration."""
    from ext import p3e as X
    from ext import run_ext as R
    from ext import train_variant as TV
    full = C.load_config(root=tmp_path)
    cal = {"_sha256": "y" * 64, "n": 200, "stats": {k: {"mean": 0.1, "std": 1.2} for k in ("m3", "ce", "pq", "ab_raw")}}
    for i in _ids():
        e = R.load_experiment(i)
        if e["type"] == "p3e_train":
            X.check_keys_e(e)
            smoke = e.get("smoke_rounds")
            if e["stage"] in X.EXT_STAGES:
                t = X.resolve_ext(full, e["arm"], cal, 200, e["seed"], smoke=(e.get("smoke_src_round", 3), smoke) if smoke else None)
            else:
                t = X.resolve_base(full, e["arm"], cal, 200, e["seed"], smoke_rounds=smoke)
            assert C.train_fingerprint(t) and t["train"]["ext"]["p3"]["arm"] == e["arm"]
        elif e["type"] == "p3e_fork":
            assert set(e) - X.FORK_KEYS == set()
        elif e["type"] == "p3e_ckpt_eval":
            from ext import p3_eval as PE
            assert set(e) - X.CK_EXTRA - PE.CK_KEYS == set()
        elif e["type"] == "p3e_test":
            assert set(e) <= X.TEST_KEYS
        elif e["type"] == "p3e_gate":
            assert set(e) <= X.GATE_KEYS
    assert TV is not None
