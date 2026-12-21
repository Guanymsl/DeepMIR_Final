"""Phase 3 trainer (ext/p3_train.py) end to end on the CPU fake policy + mock M3 + mock Audiobox, with the stages
scaled down (S1 2 / S2 4 / S3 6 updates, 24 train prompts): 4 prompts x 4 clips x 4 timesteps per update, one
optimizer step + one EMA update, raw / EMA checkpoints, R0 invariance, resume across stages, bit-identical trajectory
with the diagnostics on and off, identical LoRA init across arms, the full-batch vs microbatch gradient, and the
evaluation items on the fake tree. SYNTHETIC rewards: NOT results."""
import json

import numpy as np
import pytest
import torch

import test_ext_train_helpers as H

pytestmark = pytest.mark.skipif(not H.READY, reason="GCCA project (gcca_experiment) not found; set GCCA_ROOT")

import common as C  # noqa: E402
import reward as RW  # noqa: E402

N_TRAIN = 24
STAGES = {"S1": 2, "S2": 4, "S3": 6}


class FakeEval:
    """Formal-metric stand-in: constant CLAP / KL per clip (no collapse), FAD None."""

    def __init__(self, clap=0.30, kl=1.0):
        self.clap, self.kl, self.calls = clap, kl, 0

    def __call__(self, rows, prompts, out_dir, model):
        self.calls += 1
        return {"per_clip": {r["prompt_id"]: {"clap": self.clap, "kl_passt": self.kl, "spectral_centroid_hz": 1000.0,
                                              "spectral_rolloff_hz": 4000.0} for r in rows}, "fad": None}


@pytest.fixture
def p3tree(tmp_path_factory, tmp_path, monkeypatch):
    from ext import p3_math as M
    from ext import p3_train as P3
    base = tmp_path_factory.getbasetemp() / "p3_formal"
    base.mkdir(exist_ok=True)
    cfg, pol = H.formal_tree(base, monkeypatch, tmp_path)
    import trainer_fakes as F
    F.write_data(C.root(cfg), n_train=N_TRAIN)                  # same first 3 train rows, val and test unchanged
    monkeypatch.setattr(M, "STAGES", dict(STAGES))
    monkeypatch.setattr(M, "SAVE_ROUNDS", (1, 2, 4, 5, 6))
    monkeypatch.setattr(M, "VAL_ROUNDS", (2, 4, 6))
    monkeypatch.setattr(M, "RAW_VAL_ROUNDS", (4, 6))
    monkeypatch.setattr(P3, "CHECKPOINT_ROUNDS", [0, 1, 2, 4, 5, 6])
    monkeypatch.setattr(P3, "P3_OVERRIDES", dict(P3.P3_OVERRIDES, rounds=6))
    root = C.root(cfg)
    cal = {"stats": {"m3": {"mean": 0.0, "std": 1.0}, "ce": {"mean": 5.0, "std": 0.5}, "pq": {"mean": 6.0, "std": 0.5},
                     "ab_raw": {"mean": 0.0, "std": 1.0}}, "n": 200, "problems": []}
    C.write_json(root / "ext" / "P3_CAL" / "calibration.json", cal)
    return cfg, pol


def _trainer_cls(diag=True):
    from ext import p3_train as P3

    class T(P3.P3Trainer):
        def __init__(self, cfg, *a, **k):
            cfg = dict(cfg, _p3=dict(cfg["_p3"], diagnostics=diag))
            super().__init__(cfg, *a, **k)

        def make_evaluator(self):
            return FakeEval()
    return T


def _exp(arm, stage, **kw):
    return {"id": f"P3_{arm}_{stage}", "type": "p3_train", "arm": arm, "stage": stage,
            "calibration": "ext/P3_CAL/calibration.json", **kw}


def _scorer(cfg, run_name="P3_R0_run"):
    from ext import p3_reward as PR
    cal = PR.load_calibration(C.root(cfg) / "ext" / "P3_CAL" / "calibration.json")
    return PR.P3Scorer(RW.MockReward(), PR.MockAudiobox(), cal)


def _ok(st):
    """run_ext's verdict: PASS iff no failed check and counts == expected."""
    return not st["failed"] and st["counts"] == st["expected"]


def _run(cfg, pol, arm, stage, diag=True, **kw):
    from ext import p3_train as P3
    H.reset(pol)
    e = _exp(arm, stage, **kw)
    return P3.run(cfg, e, C.root(cfg) / "ext" / e["id"], policy=pol, reward=_scorer(cfg),
                  trainer_cls=_trainer_cls(diag))


def test_three_stages_counts_checkpoints_invariance(p3tree):
    cfg, pol = p3tree
    root = C.root(cfg)
    st1 = _run(cfg, pol, "R0", "S1")
    assert _ok(st1), (st1["failed"], st1["counts"], st1["expected"])
    st2 = _run(cfg, pol, "R0", "S2")
    assert _ok(st2), (st2["failed"], st2["counts"], st2["expected"])
    st3 = _run(cfg, pol, "R0", "S3")
    assert _ok(st3), (st3["failed"], st3["counts"], st3["expected"])
    rd = root / "ext" / "P3_R0_run" / "run"
    rows = C.read_csv(rd / "training_log.csv")
    assert [int(r["round"]) for r in rows] == [1, 2, 3, 4, 5, 6]
    for r in rows:
        skip = r["zero_signal_skipped"] in ("1", "True")
        assert int(r["p3_rollouts"]) == 16 and len(set(r["p3_prompts"].split(";"))) == 4
        assert int(r["backward_calls"]) == (0 if skip else 64) and int(r["optimizer_steps"]) == (0 if skip else 1)
        assert r["p3_inv_pass"] in ("1", "True") and float(r["p3_inv_max_abs_dA"]) <= 1e-5
        assert float(r["p3_adv_max_abs"]) <= np.sqrt(12) + 1e-9
        assert float(r["p3_update_norm"]) > 0 and float(r["p3_drift_raw"]) > 0 and float(r["p3_drift_ema"]) > 0
    prompts = [p for r in rows for p in r["p3_prompts"].split(";")]
    assert len(prompts) == len(set(prompts)) == 24                               # each train prompt once
    st3c = st3["counts"]
    assert st3["extra"]["zero_signal_skips"] == 0
    assert st3c["checkpoints"] == [0, 1, 2, 4, 5, 6] and st3c["raw_ema_weights"] == [1, 2, 4, 5, 6]
    ck = C.read_csv(rd / "p3_checkpoints.csv")
    assert [int(x["round"]) for x in ck] == [0, 1, 2, 4, 5, 6]                  # round 0 = init record
    assert all(x["gd_norm_nft"] not in ("", None) and x["gd_cos"] not in ("", None) for x in ck[1:])
    assert float(ck[0]["gd_norm_ref"]) == 0.0 and float(ck[0]["delta_w_raw"]) == 0.0      # theta_0 = reference
    assert float(ck[1]["ema_raw_dw_ratio"]) == pytest.approx(0.01, rel=1e-3)              # constant decay .99
    # EMA = 0.99 EMA of the raw trajectory (constant decay), separate from the NFT old policy
    w6 = rd / "checkpoints" / "round_006"
    raw, ema = torch.load(w6 / "lora_raw.pt", weights_only=False), torch.load(w6 / "lora_ema.pt", weights_only=False)
    sd = torch.load(w6 / "state.pt", weights_only=False)
    assert all(torch.equal(raw[k].float(), sd["lora"][k].float()) for k in raw)
    assert any(not torch.equal(raw[k], ema[k]) for k in raw)
    assert "old_state" not in json.dumps(list(ema)) and sd["ext_state"]["ema_step"] == st3c["optimizer_steps"]
    summ = C.read_json(rd / "p3_val_summary.json")
    assert set(summ["rounds"]) == {"2", "4", "6"} and summ["selection_final"] is not None
    assert set(summ["rounds"]["4"]) == {"ema", "raw"} and set(summ["rounds"]["2"]) == {"ema"}
    # a later stage never restarts: S2 again is a no-op PASS at round 4? (S3 done: the folder is past it)
    assert C.read_json(rd / "STATUS.json")["state"] == "PASS"


def test_diagnostics_do_not_change_the_trajectory(p3tree):
    cfg, pol = p3tree
    root = C.root(cfg)
    a = _run(cfg, pol, "R1", "S1", diag=True, run_name="P3_R1_diag")
    b = _run(cfg, pol, "R1", "S1", diag=False, run_name="P3_R1_nodiag")
    assert _ok(a) and _ok(b), (a["failed"], b["failed"])
    la = torch.load(root / "ext" / "P3_R1_diag" / "run" / "checkpoints" / "round_002" / "state.pt", weights_only=False)
    lb = torch.load(root / "ext" / "P3_R1_nodiag" / "run" / "checkpoints" / "round_002" / "state.pt", weights_only=False)
    assert all(torch.equal(la["lora"][k], lb["lora"][k]) for k in la["lora"])
    assert all(torch.equal(la["ext_state"]["ema"][k], lb["ext_state"]["ema"][k]) for k in la["ext_state"]["ema"])
    ra = C.read_csv(root / "ext" / "P3_R1_diag" / "run" / "training_log.csv")
    rb = C.read_csv(root / "ext" / "P3_R1_nodiag" / "run" / "training_log.csv")
    assert [x["raw_rewards"] for x in ra] == [x["raw_rewards"] for x in rb]


def test_arms_share_the_lora_init_and_differ_only_in_reward(p3tree):
    cfg, pol = p3tree
    root = C.root(cfg)
    for arm in ("R0", "R1", "R2"):
        st = _run(cfg, pol, arm, "S1")
        assert _ok(st), (arm, st["failed"])
    inits = [torch.load(root / "ext" / f"P3_{a}_run" / "run" / "checkpoints" / "round_000" / "state.pt",
                        weights_only=False) for a in ("R0", "R1", "R2")]
    assert all(torch.equal(inits[0]["lora"][k], x["lora"][k]) for x in inits[1:] for k in inits[0]["lora"])
    rows = {a: C.read_csv(root / "ext" / f"P3_{a}_run" / "run" / "training_log.csv") for a in ("R0", "R1", "R2")}
    assert rows["R0"][0]["seeds"] == rows["R1"][0]["seeds"] == rows["R2"][0]["seeds"]
    assert rows["R0"][0]["p3_prompts"] == rows["R2"][0]["p3_prompts"]
    assert rows["R0"][0]["raw_rewards"] != rows["R1"][0]["raw_rewards"]
    assert rows["R0"][0]["p3_m3"] == rows["R1"][0]["p3_m3"]                   # same first rollouts, other reward


def test_stage_order_is_enforced(p3tree):
    from algorithms import NonRetryableError
    cfg, pol = p3tree
    with pytest.raises(NonRetryableError, match="no restart from scratch"):
        _run(cfg, pol, "R2", "S2")


def test_full_batch_vs_microbatch_gradient():
    """nft_update's one-backward-per-term accumulation (loss / 64) equals one backward of the 64-term mean."""
    torch.manual_seed(0)
    w = torch.randn(5, requires_grad=True)
    xs = torch.randn(64, 5)
    ys = torch.randn(64)
    for i in range(64):
        ((xs[i] @ w - ys[i]) ** 2 / 64).backward()
    g_micro = w.grad.clone()
    w.grad = None
    ((xs @ w - ys) ** 2).mean().backward()
    assert torch.allclose(g_micro, w.grad, atol=1e-6)


def test_eval_items_on_the_fake_tree(p3tree):
    """p3_ckpt_eval (raw + EMA + same-card Base on VAL), p3_test (per-arm records + B0), p3_test_stats."""
    from ext import p3_eval as PE
    cfg, pol = p3tree
    root = C.root(cfg)
    for stage in ("S1", "S2", "S3"):
        assert _ok(_run(cfg, pol, "R0", stage))
    sc = _scorer(cfg)
    H.reset(pol)
    ce = {"id": "P3_RAWEMA_R0_S2", "type": "p3_ckpt_eval", "arm": "R0", "split": "val", "checkpoints": [1, 2],
          "weights": ["raw", "ema"], "calibration": "ext/P3_CAL/calibration.json"}
    st = PE.run_ckpt_eval(cfg, ce, root / "ext" / ce["id"], policy=pol, scorer=sc, evaluator=FakeEval())
    assert _ok(st), (st["failed"], st["counts"], st["expected"])
    rep = C.read_json(root / "ext" / ce["id"] / "p3_ckpt_eval.json")
    assert set(rep["sets"]) == {"raw_u1", "ema_u1", "raw_u2", "ema_u2"} and rep["base"]["drift"]["D_mean"] == 0.0
    assert rep["sets"]["raw_u2"]["drift"]["D_mean"] > rep["sets"]["ema_u2"]["drift"]["D_mean"] > 0
    base_clips = C.read_csv(root / "ext" / ce["id"] / "base" / "clips.csv")
    assert [int(x["seed"]) for x in base_clips] == [C.seed_for("expr4_val", x["prompt_id"]) for x in base_clips]
    H.reset(pol)
    te = {"id": "P3_TEST_R0", "type": "p3_test", "arm": "R0", "picks": ["ema_u50", "raw_u50", "valsel"],
          "calibration": "ext/P3_CAL/calibration.json"}
    st = PE.run_test(cfg, te, root / "ext" / te["id"], policy=pol, scorer=sc, evaluator=FakeEval())
    assert _ok(st), (st["failed"], st["notes"])
    idx = C.read_json(root / "ext" / te["id"] / "p3_test_index.json")
    assert list(idx["records"])[:2] == ["R0_ema_u6", "R0_raw_u6"]
    clips = C.read_csv(root / "ext" / te["id"] / "R0_ema_u6" / "clips.csv")
    assert [int(x["seed"]) for x in clips] == [C.seed_for("expr4_test", x["prompt_id"]) for x in clips]
    H.reset(pol)
    tb = {"id": "P3_TEST_B0", "type": "p3_test", "baselines": {"B0": "formal:baseline"},
          "calibration": "ext/P3_CAL/calibration.json"}
    st = PE.run_test(cfg, tb, root / "ext" / tb["id"], policy=pol, scorer=sc, evaluator=FakeEval())
    assert _ok(st), (st["failed"], st["notes"])
    ss = {"id": "P3_TEST_STATS", "type": "p3_test_stats", "items": ["P3_TEST_B0", "P3_TEST_R0"]}
    st = PE.run_test_stats(cfg, ss, root / "ext" / ss["id"])
    assert _ok(st), st["notes"]
    rep = C.read_json(root / "ext" / ss["id"] / "p3_test_stats.json")
    assert "R0_ema_u6__vs__B0" in rep["comparisons"] and "R0_raw_u6__vs__R0_ema_u6" in rep["comparisons"]
    assert rep["comparisons"]["R0_ema_u6__vs__B0"]["gq"]["gq"] == "NA"          # no FAD reference in the fake tree
