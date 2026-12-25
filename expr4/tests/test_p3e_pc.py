"""Wave 33 / E3 (ext/p3e_pc.py, ext/experiments/P3E_*RPC*.yaml; phase3/docs/e3/E3_PREREG.md): Audiobox PC as the only reward.
CPU, fake policy, mock M3 / Audiobox, stages scaled down as in test_phase3_ext.py. SYNTHETIC rewards: NOT results."""
import copy
import inspect
import math

import numpy as np
import pytest
import torch

import test_ext_train_helpers as H

pytestmark = pytest.mark.skipif(not H.READY, reason="GCCA project (gcca_experiment) not found; set GCCA_ROOT")

import common as C  # noqa: E402
import train as T  # noqa: E402
from test_phase3_ext import EXP, FORBIDDEN, _eexp, _erun, p3etree  # noqa: E402,F401
from test_phase3_trainer import FakeEval, _ok, _scorer, p3tree  # noqa: E402,F401

CAL = "ext/P3_CAL/calibration.json"


def _cls():
    from ext import p3e_pc as PC

    class E(PC.PCTrainer):
        def make_evaluator(self):
            return FakeEval()
    return E


@pytest.fixture
def pctree(p3etree, monkeypatch):
    """p3etree + per-clip scores in the synthetic calibration, pinned in place of the real one."""
    from ext import p3e_pc as PC
    cfg, pol = p3etree
    f = C.root(cfg) / "ext" / "P3_CAL" / "calibration.json"
    cal = C.read_json(f)
    pc = [float(x) for x in np.random.default_rng(5).normal(3.0, 0.01, 200)]
    C.write_json(f, dict(cal, scores={"pc": pc}))
    monkeypatch.setattr(PC, "PIN", {"sha256": C.sha256_file(f), "n": 200, "mean": float(np.mean(pc)), "std": float(np.std(pc))})
    return cfg, pol, pc


def _exp(cfg, stage, seed=42, **kw):
    return {"id": f"P3E_RPC_s{seed}_{stage}", "type": "p3e_pc_train", "arm": "RPC", "stage": stage, "seed": seed, "calibration": CAL,
            "calibration_sha256": C.sha256_file(C.root(cfg) / "ext" / "P3_CAL" / "calibration.json"), **kw}


def _train(cfg, pol, stage, seed=42, **kw):
    from ext import p3e_pc as PC
    H.reset(pol)
    e = _exp(cfg, stage, seed, **kw)
    return PC.run_train(cfg, e, C.root(cfg) / "ext" / e["id"], policy=pol, reward=_scorer(cfg), trainer_cls=_cls())


def _fork(cfg, seed=42):
    from ext import p3e_pc as PC
    e = _exp(cfg, "S1", seed)
    e = {k: v for k, v in e.items() if k != "stage"} | {"id": f"P3E_FORK_RPC_s{seed}", "type": "p3e_pc_fork", "src_round": 6}
    return PC.run_fork(cfg, e, C.root(cfg) / "ext" / e["id"])


def _names():
    from ext import p3_math as M
    from ext import p3_train as P3
    from ext import p3e as X
    return (M.arm_reward, M.ARMS, P3.LIST_KEYS, P3.resolve_train, X.base_run_name, X.check_keys_e, X.full_code_record, X.ARMS_E,
            X.arm_reward)


# ---------------------------------------------------------------------------------------------------- pure parts
def test_calibration_statistics_and_pins(monkeypatch):
    from ext import p3e_pc as PC
    x = [float(v) for v in np.random.default_rng(0).normal(4, 1.3, 200)]
    cal = {"n": 200, "scores": {"pc": x}, "_sha256": "z" * 64}
    st = PC.pc_stats(cal)
    assert st["mean"] == pytest.approx(np.mean(x), abs=1e-12) and st["std"] == pytest.approx(np.std(x, ddof=0), abs=1e-12)
    assert abs(st["std"] - np.std(x, ddof=1)) > 1e-3                                   # not the sample std
    for bad in ({**cal, "scores": {}}, {**cal, "scores": {"pc": x[:-1]}}, {**cal, "scores": {"pc": x[:-1] + [math.nan]}},
                {**cal, "scores": {"pc": [4.0] * 200}}):
        with pytest.raises(RuntimeError):
            PC.pc_stats(bad)
    with pytest.raises(RuntimeError, match="pinned"):                                  # the real file must give the real constants
        PC.pc_stats({**cal, "_sha256": PC.PIN["sha256"]})
    assert PC.PIN["sha256"].startswith("bcd1391c") and PC.PIN["n"] == 200
    assert (round(PC.PIN["mean"], 9), round(PC.PIN["std"], 9)) == (3.999331430, 1.302418282)      # the preregistered constants


def test_reward_is_z_of_pc_only():
    from ext import p3_math as M
    from ext import p3e_pc as PC
    rng = np.random.default_rng(1)
    c = M.components(rng.normal(size=8), rng.normal(6, 1, 8), rng.normal(7, 1, 8), M.calibration_stats(
        rng.normal(size=200), rng.normal(6, 1, 200), rng.normal(7, 1, 200))["stats"])
    st = {"mean": 4.0, "std": 1.3}
    pc = rng.normal(4, 1, 8)
    r = PC.pc_reward("RPC", {**c, "pc": pc}, st)
    assert np.array_equal(r, (pc - 4.0) / 1.3)
    assert np.array_equal(r, PC.pc_reward("RPC", {**{k: v * 0 + 9 for k, v in c.items()}, "pc": pc}, st))   # nothing else enters
    with pytest.raises(ValueError):
        PC.pc_reward("R0", {**c, "pc": pc}, st)


def test_scope_adds_one_arm_and_restores_everything(tmp_path):
    from ext import p3_math as M
    from ext import p3_train as P3
    from ext import p3e as X
    from ext import p3e_pc as PC
    full = C.load_config(root=tmp_path)
    stats = {k: {"mean": 0.1, "std": 1.2} for k in ("m3", "ce", "pq", "ab_raw")}
    x = [float(v) for v in np.random.default_rng(0).normal(4, 1.3, 200)]
    cal = {"_sha256": "x" * 64, "n": 200, "stats": stats, "scores": {"pc": x}}
    before = _names()
    fp = {(a, s): (C.train_fingerprint(X.resolve_base(full, a, cal, 200, s)), C.train_fingerprint(X.resolve_ext(full, a, cal, 200, s)))
          for a in ("R0", "R1", "R2", "R3") for s in (42, 43)}
    with PC.arm_scope():
        for (a, s), want in fp.items():                                                 # every other arm: identical fingerprints
            assert (C.train_fingerprint(X.resolve_base(full, a, cal, 200, s)),
                    C.train_fingerprint(X.resolve_ext(full, a, cal, 200, s))) == want
        assert X.base_run_name("R3", 43) == before[4]("R3", 43) and X.base_run_name("R0", 42) == before[4]("R0", 42)
        for f in (X.resolve_base, X.resolve_ext):
            r3, pc = f(full, "R3", cal, 200, 42)["train"], f(full, "RPC", cal, 200, 42)["train"]
            assert pc["ext"]["p3"]["calibration"]["stats"].pop("pc") == PC.pc_stats(cal)
            assert pc["ext"]["p3"].pop("reward").startswith("z(PC)") and pc["ext"]["p3"].pop("arm") == "RPC"
            assert r3["ext"]["p3"].pop("arm") == "R3"
            assert C.canonical(pc) == C.canonical(r3)                                   # the arm is the ONLY difference to R3
        assert (X.base_run_name("RPC"), X.base_run_name("RPC", 43)) == ("P3E_RPC_base_run", "P3E_RPC_s43_base_run")
        assert (X.ext_run_name("RPC"), X.ext_run_name("RPC", 43)) == ("P3E_RPC_run", "P3E_RPC_s43_run")
        extra = set(X.full_code_record()) - set(before[6]())
        assert len(extra) == 1 and next(iter(extra)).endswith("ext/p3e_pc.py")
    assert all(a is b for a, b in zip(_names(), before))
    with pytest.raises(ZeroDivisionError):
        with PC.arm_scope():
            1 / 0
    with pytest.raises(ZeroDivisionError):
        with PC._reward_scope({"mean": 0, "std": 1}):
            1 / 0
    assert all(a is b for a, b in zip(_names(), before)) and "RPC" not in M.ARMS + X.ARMS_E and "pc" not in P3.LIST_KEYS


def test_item_checks():
    from ext import p3e_pc as PC
    ok = {"id": "t", "arm": "RPC", "seed": 42, "calibration_sha256": PC.PIN["sha256"]}
    PC.check_item({}, ok)
    for bad, msg in ((dict(ok, arm="R3"), "arm"), (dict(ok, arm="R0"), "arm"), (dict(ok, seed=45), "seed"), (dict(ok, seed="42"), "seed"),
                     ({k: v for k, v in ok.items() if k != "seed"}, "seed"), (dict(ok, gate="G"), "keys"), (dict(ok, smoke_rounds=3), "keys"),
                     (dict(ok, calibration_sha256=None), "pinned"), (dict(ok, calibration_sha256="0" * 64), "calibration of the other arms")):
        with pytest.raises(ValueError, match=msg):
            PC.check_item({}, bad)
    PC.check_item({"ext_run": {"mock_rm": True}}, dict(ok, calibration_sha256="0" * 64))             # plumbing runs only
    with pytest.raises(ValueError, match="unchanged code"):
        PC.run_fork({}, dict(ok, allow_code_diff=["x"]), None)
    with pytest.raises(ValueError, match="unchanged code"):
        PC.run_fork({}, dict(ok, src_round=40), None)
    for kw in ({"source": "base", "split": "val"}, {"source": "ext", "split": "test"}, {}):
        with pytest.raises(ValueError, match="validation"):
            PC.run_ckpt_eval({}, dict(ok, **kw), None)


# ---------------------------------------------------------------------------------------------------- the whole chain
def test_chain_trains_on_pc_forks_extends_and_evaluates(pctree):
    from ext import p3e as X
    from ext import p3e_pc as PC
    cfg, pol, pcs = pctree
    root = C.root(cfg)
    names = _names()
    r3 = _erun(cfg, pol, _eexp("R3", "S1"))
    assert _ok(r3)
    for st in ("S1", "S2", "S3"):
        r = _train(cfg, pol, st)
        assert _ok(r), (st, r["failed"], r["counts"], r["expected"])
    base = root / "ext" / "P3E_RPC_base_run" / "run"
    fk = _fork(cfg)
    assert _ok(fk), fk["failed"]
    ext = root / "ext" / "P3E_RPC_run" / "run"
    mk = C.read_json(ext / X.FORK_MARKER)
    assert mk["verified"] and mk["code_diff"] in ({}, []) and mk["source_run"] == "P3E_RPC_base_run"      # no code tolerance used
    for st in ("S4", "S5"):
        r = _train(cfg, pol, st)
        assert _ok(r), (st, r["failed"], r["counts"], r["expected"])
    rows = C.read_csv(ext / "training_log.csv")
    assert [int(x["round"]) for x in rows] == list(range(1, 13))
    mean, std = float(np.mean(pcs)), float(np.std(pcs))
    for x in rows:                                                                      # the reward trained on IS z(PC)
        got, raw = ([float(v) for v in x[k].split(";")] for k in ("raw_rewards", "p3_pc"))
        assert len(got) == len(raw) == 16 and got == pytest.approx([(v - mean) / std for v in raw], abs=1e-9)
        assert float(x["p3_pc_mean"]) == pytest.approx(np.mean(raw), abs=1e-9) and x["p3_arm"] == "RPC"
        assert got != pytest.approx([float(v) for v in x["p3_z_ab"].split(";")], abs=1e-6)
    # same initial LoRA, prompts, seeds and first clips as R3; another reward
    a = C.read_csv(root / "ext" / "P3E_R3_base_run" / "run" / "training_log.csv")[0]
    assert (a["seeds"], a["p3_prompts"], a["p3_m3"]) == (rows[0]["seeds"], rows[0]["p3_prompts"], rows[0]["p3_m3"])
    assert a["raw_rewards"] != rows[0]["raw_rewards"]
    i0, i1 = (torch.load(root / "ext" / n / "run" / "checkpoints" / "round_000" / "state.pt", weights_only=False)["lora"]
              for n in ("P3E_R3_base_run", "P3E_RPC_base_run"))
    assert all(torch.equal(i0[k], i1[k]) for k in i0)
    sd = torch.load(ext / "checkpoints" / "round_012" / "state.pt", weights_only=False)
    assert any(k.endswith("ext/p3e_pc.py") for k in sd["code_sha256"])
    gd = [x for x in C.read_csv(base / "p3_checkpoints.csv") if int(x["round"]) > 0]
    assert gd and all(x["gd_norm_nft"] not in ("", None) for x in gd)                    # the diagnostic batch uses the same reward
    # evaluation: the files the stamped analysis reads
    H.reset(pol)
    ce = _exp(cfg, "S5") | {"id": "P3E_CK_RPC_s42_S5", "type": "p3e_pc_ckpt_eval", "source": "ext", "split": "val",
                            "checkpoints": [8, 12], "weights": ["raw", "ema"]}
    ce.pop("stage")
    st = PC.run_ckpt_eval(cfg, ce, root / "ext" / ce["id"], policy=pol, scorer=_scorer(cfg), evaluator=FakeEval())
    assert _ok(st), (st["failed"], st["counts"], st["expected"])
    out = root / "ext" / ce["id"]
    rep = C.read_json(out / "p3_ckpt_eval.json")
    assert rep["arm"] == "RPC" and rep["split"] == "val" and {"raw_u12", "ema_u12"} <= set(rep["sets"])
    assert rep["sets"]["raw_u12"]["meta"]["round"] == 12 and rep["sets"]["raw_u12"]["meta"]["weights"] == "raw"
    per = C.read_csv(out / "raw_u12" / "per_clip_p3.csv")
    assert {"prompt_id", "seed", "sha256", "silent", "m3", "pc", "centroid_hz", "rolloff85_hz"} <= set(per[0])
    assert all(math.isfinite(float(x["pc"])) for x in per) and (out / "base" / "per_clip_p3.csv").is_file()
    assert all(a is b for a, b in zip(_names(), names))


def test_extended_run_equals_uninterrupted_run(pctree):
    from ext import p3e as X
    from ext import p3e_pc as PC
    cfg, pol, _ = pctree
    root = C.root(cfg)
    for st in ("S1", "S2", "S3"):
        assert _ok(_train(cfg, pol, st, 43))
    assert _ok(_fork(cfg, 43)) and _ok(_train(cfg, pol, "S4", 43))
    with PC.arm_scope():
        p = X.plan(cfg, _exp(cfg, "S5", 43, run_name="P3E_RPC_unint"), root / "ext" / "unint")
        H.reset(pol)
        TV = __import__("ext.train_variant", fromlist=["x"])
        TV.reset_policy(pol, p["cfg"], int(p["cfg"]["train"]["lora"]["init_seed"]))
        T.train(p["cfg"], "diffusion_nft", policy=pol, reward=_scorer(cfg), log=lambda *_: None, trainer_cls=_cls(), until=8)
    u, f = (torch.load(d / "checkpoints" / "round_008" / "state.pt", weights_only=False)
            for d in (p["run_dir"], root / "ext" / "P3E_RPC_s43_run" / "run"))
    ex = (*X.STATE_MIGRATED, ("counters", "elapsed"))
    assert u["fingerprint"] == f["fingerprint"] and X.payload_digest(u, ex) == X.payload_digest(f, ex)


def test_code_record_and_stop_rule(pctree):
    from algorithms import NonRetryableError
    from ext import p3e as X
    from ext import p3e_pc as PC
    cfg, pol, pcs = pctree
    root = C.root(cfg)
    with PC.arm_scope():
        p = X.plan(cfg, _exp(cfg, "S1"), root / "ext" / "t")
        tr = _cls()(p["cfg"], "diffusion_nft", pol, _scorer(cfg), log=lambda *_: None)
        assert tr.code == X.full_code_record()                                          # what the fork writes == what S4 expects
        q = copy.deepcopy(p["cfg"])
        q["train"]["ext"]["p3"]["arm"] = "R3"
        with pytest.raises(ValueError, match="RPC"):
            _cls()(q, "diffusion_nft", pol, _scorer(cfg), log=lambda *_: None)
        spy = _scorer(cfg)                                                              # the logged gradient diagnostic: z(PC) too
        fn, seen = spy.components, []
        spy.components = lambda *a: seen.append(fn(*a)) or seen[-1]
        gd = _cls()(p["cfg"], "diffusion_nft", pol, spy, log=lambda *_: None)._make_gdiag_batch()
        assert len(seen) == 1 and len(gd["rewards"]) == len(seen[0]["pc"]) > 1
        assert gd["rewards"] == pytest.approx([(float(v) - np.mean(pcs)) / np.std(pcs) for v in seen[0]["pc"]], abs=1e-6)
        assert np.argsort(gd["advantages"]).tolist() == np.argsort(seen[0]["pc"]).tolist()
    sc = _scorer(cfg)
    real = sc.components
    bad = {"on": False}
    sc.components = lambda *a: {**(c := real(*a)), "pc": c["pc"] * (float("nan") if bad["on"] else 1.0)}   # only PC breaks

    class Late(_cls()):
        def _batch_rewards(self, *a):                                                   # not in the round-0 diagnostic batch
            bad["on"] = True
            return super()._batch_rewards(*a)
    H.reset(pol)
    e = _exp(cfg, "S1", 44)
    with pytest.raises(NonRetryableError, match="nonfinite reward component pc"):
        PC.run_train(cfg, e, root / "ext" / e["id"], policy=pol, reward=sc, trainer_cls=Late)
    assert C.read_json(root / "ext" / "P3E_RPC_s44_base_run" / "run" / "P3_STOP.json")["arm"] == "RPC"
    with pytest.raises(SystemExit, match="previous FAIL needs diagnosis"):              # a stopped seed never resumes by itself
        _train(cfg, pol, "S1", 44)


# ---------------------------------------------------------------------------------------------------- items
def test_items_match_the_generator_and_the_r3_items(tmp_path):
    from ext import p3_eval as PE
    from ext import p3e as X
    from ext import p3e_pc as PC
    from ext import p3e_pc_make_yaml as MK
    from ext import run_ext as R
    want = MK.items()
    on_disk = sorted(p.stem for p in EXP.glob("*RPC*.yaml"))
    assert on_disk == sorted(want) and len(want) == 24
    existing = {p.stem for p in EXP.glob("*.yaml")}
    assert not [(a, b) for a in want for b in existing if a != b and (a.startswith(b) or b.startswith(a))]    # prefix rule of the builder
    full = C.load_config(root=tmp_path)
    cal = {"_sha256": "y" * 64, "n": 200, "stats": {k: {"mean": 0.1, "std": 1.2} for k in ("m3", "ce", "pq", "ab_raw")},
           "scores": {"pc": [float(v) for v in np.random.default_rng(0).normal(4, 1.3, 200)]}}
    prio = []
    for i, w in want.items():
        e = R.load_experiment(i)
        assert e == w and e["arm"] == "RPC" and e["seed"] in (42, 43, 44) and e["calibration_sha256"] == PC.PIN["sha256"]
        PC.check_item({}, e)
        assert inspect.signature(R.handler(e["type"])).parameters and "gate" not in e
        r3 = R.load_experiment(i.replace("RPC", "R3"))
        c, c3 = e["controller"], r3["controller"]
        assert c["lane"] == 0 and (c["minutes"], c["mem_gb"], c["cpus"]) == (c3["minutes"], c3["mem_gb"], c3["cpus"])
        for k in ("stage", "src_round", "copy_audio", "source", "split", "checkpoints", "weights", "calibration", "val_refs"):
            assert e.get(k) == r3.get(k), (i, k)                                         # the same work as the R3 item
        txt = (EXP / f"{i}.yaml").read_text(encoding="utf-8")
        assert not any(x in txt.lower() for x in FORBIDDEN) and "/shared/" not in txt and "/home/" not in txt
        prio.append(c["priority"])
        with PC.arm_scope():
            if e["type"] == "p3e_pc_train":
                X.check_keys_e(e)
                t = (X.resolve_ext if e["stage"] in X.EXT_STAGES else X.resolve_base)(full, "RPC", cal, 200, e["seed"])
                assert C.train_fingerprint(t) and t["train"]["ext"]["p3"]["arm"] == "RPC"
            elif e["type"] == "p3e_pc_fork":
                assert set(e) <= X.FORK_KEYS
            else:
                assert set(e) <= X.CK_EXTRA | PE.CK_KEYS
    assert len(set(prio)) == 24
    for s in (42, 43, 44):
        t = f"P3E_RPC_s{s}"
        assert [want[x]["controller"]["after"] for x in (f"{t}_S1", f"{t}_S2", f"{t}_S3", f"P3E_FORK_RPC_s{s}", f"{t}_S4", f"{t}_S5",
                                                         f"P3E_CK_RPC_s{s}_S5", f"P3E_CK_RPC_s{s}_S4")] == [
            ["P3_CAL", "P3_VALREF"], [f"{t}_S1"], [f"{t}_S2"], [f"{t}_S3"], [f"P3E_FORK_RPC_s{s}"], [f"{t}_S4"], [f"{t}_S5"], [f"{t}_S5"]]


def test_registration_leaves_other_item_types_alone():
    from ext import run_ext as R
    mine = {"p3e_pc_train", "p3e_pc_fork", "p3e_pc_ckpt_eval"}
    assert mine <= set(R.HANDLERS)
    for t, files in R.TRAINER_CODE.items():
        assert ("ext/p3e_pc.py" in files) == (t in mine), t
    assert "ext/p3e_pc.py" not in R.CODE_FILES
    for a, b in (("p3e_pc_train", "p3e_train"), ("p3e_pc_fork", "p3e_fork"), ("p3e_pc_ckpt_eval", "p3e_ckpt_eval")):
        assert set(R.TRAINER_CODE[a]) == set(R.TRAINER_CODE[b]) | {"ext/p3e_pc.py"}
