"""Wave 26j: the mechanical ar2_replication / reg_replication modes of ext/phase2_quality_gate.py
(ext/docs/PHASE2X_AR2_PREREG.md section 5 + amendment A1; ext/docs/PHASE2X_REG_PREREG.md section 7) and the 4 gate +
12 replicate YAMLs. CPU only, synthetic run folders (training_log.csv, val_m3.csv, D100 per_clip.csv /
set_metrics.json / VGGish frames, STATUS.json with sha256 outputs). NOT results."""
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
import pytest
import yaml

import common as C
from ext import phase2_quality_gate as Q
from ext import run_ext as R
from ext import score as S
from ext import train_variant as TV

EXP = Path(__file__).resolve().parents[1] / "ext" / "experiments"
GATED = EXP.parent / "gated"
IDS = [f"D{i:03d}" for i in range(100)]
GPU90, GPU70 = "NVIDIA GeForce RTX 5090", "NVIDIA GeForce RTX 5070 Ti"
FP = "a" * 64
FORBIDDEN = ("bach" + "elor1", "icc" + "id")              # cluster account / host names (spelled split on purpose)
BARRIER = ["P3X_TEST_R0_s44", "P3X_TEST_R1_s44", "P3X_TEST_R2_s44"]
REF_SHA = "349c5e1b73ed52f4ade78ca0971b36ee823e0fbe057df7217da46c819299ffa1"

AR2_GATES = {"P2X_AR2_rep_gate_pirl": "P2X_AR2_pirl_d12_s42", "P2X_AR2_rep_gate_piemadb": "P2X_AR2_piemadb_d12_s42"}
AR2_PI, AR2_C1 = "P2X_AR2_ctl_pi_d12_s42", "P2_WS2_strong_s42_u200"
# gate -> (X = ablation, N = control, (c) or None)
REG_GATES = {"P2X_REG_rep_gate_ddpo": ("P2X_REG_ddpo_mse_s42", "P2X_REG_ddpo_kl_s42", "P2X_REG_ddpo_wmse_s42"),
             "P2X_REG_rep_gate_nft": ("P2X_REG_nft_wmse_s42", "P2X_REG_nft_mse_s42", None)}
AR2_REPS = {f"P2X_AR2_{a}_d12_s{s}": (f"P2X_AR2_{a}_d12_s42", f"P2X_AR2_rep_gate_{a}", s)
            for a in ("pirl", "piemadb") for s in (43, 44)}
REG_REPS = {f"P2X_REG_{a}_s{s}": (f"P2X_REG_{a}_s42", f"P2X_REG_rep_gate_{a.split('_')[0]}", s)
            for a in ("ddpo_mse", "ddpo_kl", "nft_wmse", "nft_mse") for s in (43, 44)}
REPS = {**AR2_REPS, **REG_REPS}
NEW_IDS = sorted(AR2_GATES) + sorted(REG_GATES) + sorted(REPS)
PRIORITY = {"P2X_REG_rep_gate_ddpo": 204, "P2X_REG_rep_gate_nft": 205,
            "P2X_REG_ddpo_mse_s43": 206, "P2X_REG_ddpo_kl_s43": 207, "P2X_REG_ddpo_mse_s44": 208,
            "P2X_REG_ddpo_kl_s44": 209, "P2X_REG_nft_wmse_s43": 210, "P2X_REG_nft_mse_s43": 211,
            "P2X_REG_nft_wmse_s44": 212, "P2X_REG_nft_mse_s44": 213,
            "P2X_AR2_rep_gate_pirl": 214, "P2X_AR2_rep_gate_piemadb": 215,
            "P2X_AR2_pirl_d12_s43": 216, "P2X_AR2_pirl_d12_s44": 217, "P2X_AR2_piemadb_d12_s43": 218,
            "P2X_AR2_piemadb_d12_s44": 219}
# sha256 (LF line endings) of the four ext/gated/ files at db14935, before wave 26j moved them to ext/experiments/
GATED_SHA256 = {"P2X_AR2_piemadb_d12_s43": "2051772b0ad772dffdd2fabf69fc3e2c07cdeeac1c6523aceaca147f59dfcccb",
                "P2X_AR2_piemadb_d12_s44": "772fa13131a61d3d7205939da90ef7440da94544c1a0f2f5ea36e0bde323a163",
                "P2X_AR2_pirl_d12_s43": "e053e059e4108d088043608d97b4289b0861add76e2e617acc6868941a02bcca",
                "P2X_AR2_pirl_d12_s44": "43d073c6399f27e1688518f7e0da5518e39d35c2b5d2ca96a9fcca19a187f195"}
GATED_HEADER = {"pirl": "# Adaptive Reference V2 (PHASE2X_AR2_PREREG.md): V2 arm A (pi_rl)",
                "piemadb": "# Adaptive Reference V2 (PHASE2X_AR2_PREREG.md): V2 arm B (pi_ema_db)"}


def _load(i):
    return yaml.safe_load((EXP / f"{i}.yaml").read_text(encoding="utf-8"))


def _text(i):
    return (EXP / f"{i}.yaml").read_bytes().decode("utf-8").replace("\r\n", "\n")


def _status(d, root, files, *, name, method, overrides, gpu, state="PASS", fp=FP, extra=None):
    if state != "PASS":                                       # a FAILed / running run: STATUS only
        C.write_json(d / "STATUS.json", {"state": state, "type": "train_variant", "failed": ["error"]})
        return
    C.write_json(d / "STATUS.json", {
        "state": "PASS", "type": "train_variant", "mock_rm": False, "limited": False, "failed": [], "gpu": gpu,
        "code_sha256": "c" * 64, "counts": {"rounds": 200, "optimizer_steps": 200},
        "outputs": {Path(f).relative_to(root).as_posix(): C.sha256_file(f) for f in files},
        "result": {"method": method, "overrides": overrides, "formal_train_fingerprint": fp, **(extra or {})}})


def _training_log(rd, rows, fields):
    rd.mkdir(parents=True, exist_ok=True)
    C.write_csv(rd / "training_log.csv", rows, fields)
    return rd / "training_log.csv"


# ======================================================================================================= AR2
def _ar2_run(root, name, cs, drifts, m3, *, delta=0.0012, gpu=GPU70, overrides=None, state="PASS", fp=FP, n=4):
    """ext/<name>/run/{training_log.csv, val_m3.csv} + STATUS (the arm / control's own YAML method and overrides)."""
    own = _load(name)
    d = root / "ext" / name
    rd = d / "run"
    rows = [{"round": i, "reference_coefficient_used": c, "reference_deviation": x * delta, "dual_D": x * delta}
            for i, (c, x) in enumerate(zip(cs, drifts), 1)]
    log = _training_log(rd, rows, ["round", "reference_coefficient_used", "reference_deviation", "dual_D"])
    val = [{"round": r, "sample_id": f"v{i}", "m3": (m3 if r == 200 else 0.0)} for r in (0, 200) for i in range(n)]
    C.write_csv(rd / "val_m3.csv", val, ["round", "sample_id", "m3"])
    _status(d, root, [log, rd / "val_m3.csv"], name=name, method=own["method"],
            overrides=own["overrides"] if overrides is None else overrides, gpu=gpu, state=state, fp=fp)


GOOD_C = [math.exp(0.01 * math.sin(i / 7)) for i in range(200)]       # bounded, no rail, slow, few sign changes


@pytest.fixture
def ar2(tmp_path):
    root = tmp_path / "root"
    _ar2_run(root, AR2_PI, GOOD_C, [7.5] * 200, -1.0)
    _ar2_run(root, AR2_C1, [1.0] * 200, [0.0] * 200, -1.0)
    return root


def _ar2_gate(root, gate_id):
    out = root / "ext" / gate_id
    out.mkdir(parents=True, exist_ok=True)
    res = Q.run({"root": str(root), "ext_run": {}}, _load(gate_id), out, log=lambda *a: None)
    return res, C.read_json(out / "AR2_GATE.json")


@pytest.mark.parametrize("gate", sorted(AR2_GATES))
def test_ar2_pass(ar2, gate):
    arm = AR2_GATES[gate]
    _ar2_run(ar2, arm, GOOD_C, [1.5] * 200, -1.01)
    res, rec = _ar2_gate(ar2, gate)
    assert rec["decision"] == "PASS" and res["failed"] == [] and res["extra"]["decision"] == "PASS"
    assert res["counts"] == res["expected"] == {"runs": 3, "conditions": 3}
    assert rec["conditions"] == {"G1_c_stability": True, "G2_drift_tracking": True, "G3_m3_non_inferior_to_c1": True}
    assert rec["gate_result"]["deploy_s43_s44"] is True
    ar = _load(arm)["overrides"]["adaptive_reference"]                 # parameters: the arm YAML
    assert {k: rec["parameters"][k] for k in Q.AR2_PARAMS} == {k: float(ar[k]) for k in Q.AR2_PARAMS}
    assert rec["parameters"] == {"delta": 0.0012, "lo": 0.1, "hi": 10.0, "step_max": 0.25,
                                 "source": f"ext/experiments/{arm}.yaml overrides.adaptive_reference"}
    g2 = rec["gate_result"]["G2_drift_tracking"]
    assert g2["arm_max_drift_ratio"] == pytest.approx(1.5) and g2["pi_control_max_drift_ratio"] == pytest.approx(7.5)
    assert rec["gate_result"]["G3_m3_non_inferior_to_c1"]["mean_diff_vs_c1"] == pytest.approx(-0.01)
    assert rec["g3_round200_samples"] == {"arm": 4, "c1_control": 4} == {
        k: rec["gate_result"]["G3_m3_non_inferior_to_c1"]["n_paired"] for k in ("arm", "c1_control")}
    assert rec["roles"] == {"arm": arm, "pi_control": AR2_PI, "c1_control": AR2_C1}
    assert rec["thresholds"]["DRIFT_CEILING"] == 5.0 and rec["thresholds"]["HI_RAIL_FRAC"] == 0.999
    assert rec["gate_script_sha256"] == C.sha256_file(Q.AR2_SCRIPT) == res["extra"]["ar2_gate_script_sha256"]
    for name, inp in rec["inputs"].items():
        assert sorted(Path(k).name for k in inp["verified_outputs"]) == ["training_log.csv", "val_m3.csv"]
        assert all(C.sha256_file(ar2 / k) == v for k, v in inp["verified_outputs"].items())
        assert inp["status_sha256"] == C.sha256_file(ar2 / "ext" / name / "STATUS.json")


@pytest.mark.parametrize("case,failing", [
    ("g1_rail", "G1_c_stability"),             # first 100 rounds on the upper rail (and a jump > step_max)
    ("g1_below_arm_lo", "G1_c_stability"),     # c = .05: inside the PI control's lo .01, outside the arm's lo .1
    ("g2_not_below_pi", "G2_drift_tracking"),  # arm drift 3.0 <= 5 but not strictly below the PI control's 3.0
    ("g2_ceiling", "G2_drift_tracking"),       # arm drift 5.5 > 5 although below the PI control (7.5)
    ("g3_m3", "G3_m3_non_inferior_to_c1")])    # arm - c=1 mean val M3 = -.06 < -.05
def test_ar2_not_qualified(ar2, case, failing):
    cs, dr, m3 = GOOD_C, [1.5] * 200, -1.0
    if case == "g1_rail":
        cs = [10.0] * 100 + GOOD_C[:100]
    elif case == "g1_below_arm_lo":
        cs = [0.05] * 200
    elif case == "g2_not_below_pi":
        dr = [3.0] * 200
        _ar2_run(ar2, AR2_PI, GOOD_C, [3.0] * 200, -1.0)               # rewrite the PI control: drift 3.0 too
    elif case == "g2_ceiling":
        dr = [5.5] * 200
    else:
        m3 = -1.06
    _ar2_run(ar2, "P2X_AR2_pirl_d12_s42", cs, dr, m3)
    res, rec = _ar2_gate(ar2, "P2X_AR2_rep_gate_pirl")
    assert rec["decision"] == "NOT_QUALIFIED" and res["failed"] == ["scientific_gate_not_qualified"]
    assert [k for k, ok in rec["conditions"].items() if not ok] == [failing]
    assert rec["gate_result"]["deploy_s43_s44"] is False


@pytest.mark.parametrize("problem,why", [
    ("tampered", "differs from accepted STATUS"), ("wrong_card", "registered card"),
    ("wrong_overrides", "registered cell"), ("failed_control", "accepted full training record"),
    ("lock_mismatch", "formal train locks"), ("missing_c1", "accepted full training record")])
def test_ar2_inputs_fail_loudly(tmp_path, problem, why):
    root = tmp_path / "root"
    _ar2_run(root, "P2X_AR2_pirl_d12_s42", GOOD_C, [1.5] * 200, -1.0)
    kw = {"wrong_card": {"gpu": GPU90}, "failed_control": {"state": "FAIL"}, "lock_mismatch": {"fp": "d" * 64},
          "wrong_overrides": {"overrides": {"adaptive_reference": dict(_load(AR2_PI)["overrides"]["adaptive_reference"],
                                                                       delta=0.0006)}}}.get(problem, {})
    _ar2_run(root, AR2_PI, GOOD_C, [7.5] * 200, -1.0, **kw)
    if problem != "missing_c1":
        _ar2_run(root, AR2_C1, [1.0] * 200, [0.0] * 200, -1.0)
    if problem == "tampered":
        with open(root / "ext" / AR2_PI / "run" / "training_log.csv", "a", encoding="utf-8") as f:
            f.write("201,1.0,0.0,0.0\n")
    with pytest.raises(ValueError, match=why):
        _ar2_gate(root, "P2X_AR2_rep_gate_pirl")
    assert not (root / "ext" / "P2X_AR2_rep_gate_pirl" / "AR2_GATE.json").exists()


def test_ar2_wiring_and_flags_are_refused(ar2):
    exp = _load("P2X_AR2_rep_gate_pirl")
    Q.check_ar2_keys(exp)
    for bad in (dict(exp, pi_control="P2X_AR2_ctl_dual_d12_s42"), dict(exp, c1_control="P2X_AR2_ctl_c3_s42_u200"),
                dict(exp, arm="P2X_AR2_pirl_d12_s43"), dict(exp, gpu_contains="5090")):
        with pytest.raises(ValueError, match="wiring"):
            Q.check_ar2_keys(bad)
    for bad in ({k: v for k, v in exp.items() if k != "gpu_contains"}, dict(exp, runs={})):
        with pytest.raises(ValueError, match="gate keys"):
            Q.check_ar2_keys(bad)
    for flags in ({"mock_rm": True}, {"limit_rounds": 2}):
        with pytest.raises(ValueError, match="full s42"):
            Q.run({"root": str(ar2), "ext_run": flags}, exp, ar2, log=lambda *a: None)


def test_ar2_run_ext_status_contract(ar2):
    """Through run_ext (what the controller reads): PASS releases, NOT_QUALIFIED ends FAIL."""
    _ar2_run(ar2, "P2X_AR2_piemadb_d12_s42", GOOD_C, [1.5] * 200, -1.0)
    st = R.run_experiment("P2X_AR2_rep_gate_piemadb", root=str(ar2))
    assert st["state"] == "PASS" and st["result"]["decision"] == "PASS" and st["counts"] == {"runs": 3, "conditions": 3}
    _ar2_run(ar2, "P2X_AR2_piemadb_d12_s42", GOOD_C, [1.5] * 200, -1.2)
    st = R.run_experiment("P2X_AR2_rep_gate_piemadb", root=str(ar2))          # collect: never idempotent
    assert st["state"] == "FAIL" and st["failed"] == ["scientific_gate_not_qualified"]
    assert C.read_json(ar2 / "ext/P2X_AR2_rep_gate_piemadb/AR2_GATE.json")["decision"] == "NOT_QUALIFIED"


# ======================================================================================================= REG decision
def _pt(fad=8.0, m3=0.0, gq=True, d=1.0):
    return {"fad": fad, "m3": m3, "gq": gq, "d": d}


def _eq(fad=8.0, m3=0.0, gq=True):
    return {"fad": fad, "m3": m3, "gq": gq}


def _on(conditions):
    return sorted(k for k, c in conditions.items() if c["triggered"])


@pytest.mark.parametrize("x,want", [
    (_pt(fad=12.5), ["T1_fad_point"]), (_pt(fad=3.5), ["T1_fad_point"]),             # |delta| 4.5, both sides
    (_pt(m3=.81), ["T2_m3_point"]), (_pt(m3=-.81), ["T2_m3_point"]),
    (_pt(gq=False), ["T3_gq_differs"]),
    (_pt(d=2.5), ["T4_drift_ratio"]), (_pt(d=.4), ["T4_drift_ratio"])])
@pytest.mark.parametrize("pair", ["nft", "ddpo"])
def test_reg_each_trigger_alone_passes(x, want, pair):
    kw = {} if pair == "nft" else {"equivalence_state": "PASS"}
    acc, cond, g1 = Q.reg_replication_decision(x, _pt(), _eq() if pair == "ddpo" else None, **kw)
    assert acc and _on(cond) == want and g1["hold"] is False and g1["applicable"] is (pair == "ddpo")


def test_reg_no_trigger_is_not_qualified():
    acc, cond, g1 = Q.reg_replication_decision(_pt(fad=12.3, m3=.79, d=1.99), _pt())
    assert not acc and _on(cond) == [] and g1 == {"applicable": False, "hold": False, "conditions": {},
                                                 "reason": "NFT pair: no implementation-equivalence arm"}
    t = cond["T4_drift_ratio"]
    assert t["ablation_d"] == 1.99 and t["control_d"] == 1.0 and t["ratio"] == 1.99 and t["band"] == [.5, 2.0]
    assert cond["T1_fad_point"]["abs_delta"] == pytest.approx(4.3) and cond["T1_fad_point"]["threshold"] == 4.4
    assert cond["T2_m3_point"]["threshold"] == .8 and cond["T3_gq_differs"]["ablation_gq_pass"] is True


def test_reg_boundaries_are_strict():
    assert 12.4 - 8.0 == 4.4 and 1.3 - .5 == .8 and 1.0 / 2.0 == .5            # exact in binary floating point
    for x, n in ((_pt(fad=12.4, m3=1.3, d=1.0), _pt(fad=8.0, m3=.5, d=2.0)),     # +4.4, +.80, ratio exactly 1/2
                 (_pt(fad=8.0, m3=.5, d=2.0), _pt(fad=12.4, m3=1.3, d=1.0))):    # -4.4, -.80, ratio exactly 2
        acc, cond, _ = Q.reg_replication_decision(x, n)
        assert not acc and _on(cond) == [], cond
    up = math.nextafter(2.0, 3.0)
    assert _on(Q.reg_replication_decision(_pt(d=up), _pt())[1]) == ["T4_drift_ratio"]
    assert _on(Q.reg_replication_decision(_pt(fad=8.0 + math.nextafter(4.4, 5)), _pt())[1]) == ["T1_fad_point"]
    # G1: exactly 4.4 / .80 between (c) and (a) is not a HOLD
    acc, cond, g1 = Q.reg_replication_decision(_pt(fad=8.0, m3=.5, d=5.0), _pt(fad=8.0, m3=.5), _eq(fad=12.4, m3=1.3),
                                               equivalence_state="PASS")
    assert acc and not g1["hold"] and _on(cond) == ["T4_drift_ratio"] and _on(g1["conditions"]) == []
    assert g1["conditions"]["fad_point_vs_control"]["abs_delta"] == 4.4
    assert not g1["conditions"]["fad_point_vs_control"]["triggered"]
    assert not g1["conditions"]["m3_point_vs_control"]["triggered"]


@pytest.mark.parametrize("cause", ["not_pass", "fad", "m3", "gq"])
def test_reg_each_g1_hold_cause(cause):
    """Every G2 trigger fires (T1-T4) and the pair would replicate, but a G1 HOLD makes the gate NOT_QUALIFIED."""
    x = _pt(fad=20.0, m3=1.0, gq=False, d=5.0)
    eq = {"not_pass": None, "fad": _eq(fad=12.5), "m3": _eq(m3=-.81), "gq": _eq(gq=False)}[cause]
    state = "FAIL" if cause == "not_pass" else "PASS"
    acc, cond, g1 = Q.reg_replication_decision(x, _pt(), eq, equivalence_state=state)
    assert not acc and g1["hold"] and g1["applicable"]
    assert _on(cond) == ["T1_fad_point", "T2_m3_point", "T3_gq_differs", "T4_drift_ratio"]  # recorded, not applied
    key = {"not_pass": "equivalence_not_pass", "fad": "fad_point_vs_control", "m3": "m3_point_vs_control",
           "gq": "gq_differs_from_control"}[cause]
    assert _on(g1["conditions"]) == [key]
    if cause == "not_pass":
        assert g1["conditions"]["equivalence_not_pass"]["state"] == "FAIL"
        assert all(g1["conditions"][k]["evaluable"] is False for k in g1["conditions"] if k != key)
    acc, _, g1 = Q.reg_replication_decision(x, _pt(), _eq(), equivalence_state="PASS")   # the same without the cause
    assert acc and not g1["hold"]


def test_reg_decision_refuses_inconsistent_inputs():
    for args, kw in (((_pt(), _pt(), None), {"equivalence_state": "PASS"}),       # PASS needs (c)'s values
                     ((_pt(), _pt(), _eq()), {"equivalence_state": "FAIL"}),      # FAIL has no EVD values
                     ((_pt(), _pt(), None), {"equivalence_state": "RUNNING"}),
                     ((_pt(), _pt(), _eq()), {}),                                 # (c) without a state
                     ((_pt(gq=1), _pt()), {}), ((_pt(), _pt(d=0.0)), {}), ((_pt(d=-1.0), _pt()), {}),
                     ((_pt(fad=float("nan")), _pt()), {}), ((_pt(d=float("inf")), _pt()), {})):
        with pytest.raises(ValueError):
            Q.reg_replication_decision(*args, **kw)


# ======================================================================================================= REG end to end
def _fad(frames, ref):
    E = S.E()
    return float(E.frechet_distance(*E.ClipStats(list(frames)).stats(), *E.ClipStats(list(ref)).stats()))


class Tree:
    """A synthetic $EXPR4_ROOT with accepted D100 EVDs (one clip per prompt, CFG 1, 50 steps) and training logs."""

    def __init__(self, root):
        self.root = Path(root)
        rng = np.random.default_rng(11)
        self.ref = rng.normal(size=(100, 10, 128))
        self.frames = rng.normal(size=(100, 10, 128))
        self.clap = rng.uniform(.2, .4, 100)
        self.kl = rng.uniform(.5, 1.5, 100)
        self.m3 = rng.normal(0, 1, 100)

    def _rows(self, model, clap, kl, m3):
        return [{"model": model, "cfg_scale": 1.0, "steps": 50, "k": 0, "prompt_id": pid, "clap": float(c),
                 "kl_passt": float(k), "m3": float(m)} for pid, c, k, m in zip(IDS, clap, kl, m3)]

    def _evd(self, evd, rows, group, frames, feature_file, feature_key):
        evd.mkdir(parents=True, exist_ok=True)
        C.write_csv(evd / "per_clip.csv", rows, ["model", "cfg_scale", "steps", "k", "prompt_id", "clap", "kl_passt", "m3"])
        C.write_json(evd / "set_metrics.json", {group: {"n_prompts": 100, "fad": _fad(frames, self.ref)}})
        np.savez(evd / feature_file, keys=np.array([S.clip_key(r) for r in rows]), **{feature_key: frames})
        return [evd / f for f in ("per_clip.csv", "set_metrics.json", feature_file)]

    def arm(self, name, *, clap=0.0, kl=0.0, m3=0.0, shift=0.0, d=1e-3, state="PASS", overrides=None, gpu=GPU90):
        """Training run (its own YAML's method / overrides) whose EVD = Base + offsets, training_log
        reference_deviation = d in every round (or a per-round sequence)."""
        own = _load(name)
        dd = self.root / "ext" / name
        dd.mkdir(parents=True, exist_ok=True)
        if state != "PASS":
            _status(dd, self.root, [], name=name, method=own["method"], overrides=own["overrides"], gpu=gpu, state=state)
            return
        spec, group = f"ext:{name}:r200", f"evd|ext:{name}:r200|cfg1|s50"
        files = self._evd(dd / "run" / "evd", self._rows(spec, self.clap + clap, self.kl + kl, self.m3 + m3), group,
                          self.frames + shift, "_features.npz", "vggish")
        ds = list(d) if isinstance(d, (list, tuple)) else [d] * 200
        log = _training_log(dd / "run", [{"round": r, "reference_deviation": x} for r, x in enumerate(ds, 1)],
                            ["round", "reference_deviation"])
        _status(dd, self.root, files + [log], name=name, method=own["method"],
                overrides=own["overrides"] if overrides is None else overrides, gpu=gpu,
                extra={"evd": {"spec": spec, "returned_groups": [group]}})

    def base(self):
        d = self.root / "ext" / "X01_cfg_1v7"
        files = self._evd(d, self._rows("base", self.clap, self.kl, self.m3), "main|base|cfg1|s50", self.frames,
                          "embeddings.npz", "vggish_frames")
        C.write_json(d / "STATUS.json", {"state": "PASS", "type": "gen_eval", "mock_rm": False, "limited": False,
                                         "failed": [], "gpu": GPU90, "code_sha256": "b" * 64,
                                         "outputs": {f.relative_to(self.root).as_posix(): C.sha256_file(f) for f in files}})


_FAD_CACHE = {}
_REAL_DRAWS_FOR = Q.draws_for


def _cached_draws_for(values, frames, reference, signed_fad, draws):
    """The real draws_for; its 1,001 FAD recomputations (with the point-reproduction check) run once per distinct
    (frames, reference, draws, signed FAD)."""
    key = tuple(hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest() for a in (frames, reference, draws)) + (
        signed_fad,)
    if key not in _FAD_CACHE:
        _FAD_CACHE[key] = _REAL_DRAWS_FOR(values, frames, reference, signed_fad, draws)["fad"]
    return {**_REAL_DRAWS_FOR(values, None, reference, signed_fad, draws), "fad": _FAD_CACHE[key]}


@pytest.fixture
def tree(tmp_path, monkeypatch):
    t = Tree(tmp_path / "root")
    monkeypatch.setattr(Q, "draws_for", _cached_draws_for)
    monkeypatch.setattr(C, "verify_lock", lambda cfg: {})
    monkeypatch.setattr(Q.devset, "dev_paths", lambda cfg: None)
    monkeypatch.setattr(Q.devset, "load_dev", lambda paths: [{"sample_id": pid} for pid in IDS])
    monkeypatch.setattr(Q, "locked_reference", lambda cfg, exp, paths, rows, ordered: t.ref.astype(np.float64))
    t.base()
    return t


def _reg_gate(t, gate_id):
    out = t.root / "ext" / gate_id
    out.mkdir(parents=True, exist_ok=True)
    res = Q.run({"root": str(t.root), "ext_run": {}}, _load(gate_id), out, log=lambda *a: None)
    return res, C.read_json(out / "D100_GATE.json")


GQ_PASS = {"clap": .02}                                # identical frames, CLAP +.02 (independent gain)
GQ_FAIL = {"clap": .02, "kl": .2}                      # KL-PaSST upper bound +.2 > +.05
DDPO_X, DDPO_N, DDPO_C = REG_GATES["P2X_REG_rep_gate_ddpo"]
NFT_X, NFT_N, _ = REG_GATES["P2X_REG_rep_gate_nft"]


def test_reg_ddpo_equivalent_c_and_m3_trigger(tree):
    tree.arm(DDPO_X, m3=.9, d=1.9e-3, **GQ_PASS)
    tree.arm(DDPO_N, d=2.0e-3, **GQ_PASS)
    tree.arm(DDPO_C, d=2.0e-3, **GQ_PASS)
    res, rec = _reg_gate(tree, "P2X_REG_rep_gate_ddpo")
    assert rec["decision"] == "PASS" and res["failed"] == [] and rec["outcome"] == "REPLICATE"
    assert _on(rec["conditions"]) == ["T2_m3_point"] and rec["g2_applied"] is True
    assert res["counts"] == res["expected"] == {"prompts": 100, "training_seeds": 1}
    g1 = rec["g1_implementation_equivalence"]
    assert g1["applicable"] and not g1["hold"] and _on(g1["conditions"]) == []
    assert g1["conditions"]["fad_point_vs_control"]["abs_delta"] == 0.0
    assert g1["conditions"]["gq_differs_from_control"]["equivalence_gq_pass"] is True
    assert rec["equivalence_selection"]["state"] == "PASS" and rec["roles"]["equivalence"] == DDPO_C
    assert rec["roles"] == {"ablation": DDPO_X, "control": DDPO_N, "equivalence": DDPO_C, "base": "X01_cfg_1v7"}
    assert set(rec["inputs"]) == {DDPO_X, DDPO_N, DDPO_C, "X01_cfg_1v7"} and set(rec["gq_vs_base"]) == {DDPO_X, DDPO_N, DDPO_C}
    assert rec["conditions"]["T2_m3_point"]["delta"] == pytest.approx(.9)
    t4 = rec["conditions"]["T4_drift_ratio"]
    assert t4["ablation_d"] == pytest.approx(1.9e-3) and t4["control_d"] == pytest.approx(2e-3) and not t4["triggered"]
    drift = rec["reference_deviation"][DDPO_X]
    assert drift["rounds"] == [181, 200] and len(drift["values"]) == 20
    assert drift["training_log_sha256"] == C.sha256_file(tree.root / drift["training_log"])
    assert rec["points"][DDPO_X]["m3"] == pytest.approx(float((tree.m3 + .9).mean()))
    assert rec["points"][DDPO_N]["fad"] == pytest.approx(_fad(tree.frames, tree.ref))
    assert rec["prereg"] == "ext/docs/PHASE2X_REG_PREREG.md" and rec["limits"]["d_ratio_outside_closed"] == [.5, 2.0]
    assert rec["bootstrap_draws"] == {"mean": 4000, "fad": 1000} and rec["reference_features_sha256"] == REF_SHA


def test_reg_ddpo_c_failed_is_hold(tree):
    tree.arm(DDPO_X, m3=.9, **GQ_PASS)                  # T2 would trigger
    tree.arm(DDPO_N, **GQ_PASS)
    tree.arm(DDPO_C, state="FAIL")
    res, rec = _reg_gate(tree, "P2X_REG_rep_gate_ddpo")
    assert rec["decision"] == "NOT_QUALIFIED" and res["failed"] == ["scientific_gate_not_qualified"]
    assert rec["outcome"] == "HOLD" and rec["g2_applied"] is False and _on(rec["conditions"]) == ["T2_m3_point"]
    g1 = rec["g1_implementation_equivalence"]
    assert g1["hold"] and _on(g1["conditions"]) == ["equivalence_not_pass"]
    assert rec["equivalence_selection"]["state"] == "FAIL" and rec["equivalence_selection"]["failed"] == ["error"]
    assert rec["roles"]["equivalence"] is None and DDPO_C not in rec["inputs"] and DDPO_C not in rec["gq_vs_base"]


def test_reg_ddpo_no_trigger_is_not_qualified(tree):
    tree.arm(DDPO_X, m3=.7, d=4e-3, **GQ_PASS)          # |dM3| = .70 and D ratio exactly 2: neither triggers
    tree.arm(DDPO_N, d=2e-3, **GQ_PASS)
    tree.arm(DDPO_C, d=2e-3, **GQ_PASS)
    res, rec = _reg_gate(tree, "P2X_REG_rep_gate_ddpo")
    assert rec["decision"] == "NOT_QUALIFIED" and res["failed"] == ["scientific_gate_not_qualified"]
    assert rec["outcome"] == "NO_MEASURABLE_DIFFERENCE_AT_PREREGISTERED_THRESHOLDS" and rec["g2_applied"] is True
    assert _on(rec["conditions"]) == [] and not rec["g1_implementation_equivalence"]["hold"]
    assert rec["conditions"]["T4_drift_ratio"]["ratio"] == 2.0
    assert rec["conditions"]["T2_m3_point"]["abs_delta"] == pytest.approx(.7)


@pytest.mark.parametrize("cause,kw", [("gq_differs_from_control", GQ_FAIL), ("fad_point_vs_control", {"shift": .5}),
                                      ("m3_point_vs_control", {"m3": -.85})])
def test_reg_ddpo_c_differs_is_hold(tree, cause, kw):
    tree.arm(DDPO_X, m3=.9, **GQ_PASS)
    tree.arm(DDPO_N, **GQ_PASS)
    tree.arm(DDPO_C, **({**GQ_PASS, **kw}))
    res, rec = _reg_gate(tree, "P2X_REG_rep_gate_ddpo")
    assert rec["decision"] == "NOT_QUALIFIED" and rec["outcome"] == "HOLD" and rec["g2_applied"] is False
    on = _on(rec["g1_implementation_equivalence"]["conditions"])
    # a FAD shift of (c) also fails (c)'s own GQ (FAD CI upper > +.50): two HOLD causes; the others are single
    assert on == ([cause, "gq_differs_from_control"] if cause == "fad_point_vs_control" else [cause]), on


@pytest.mark.parametrize("state", ["RUNNING", None, "REVIEW"])
def test_reg_ddpo_c_without_terminal_record_stops_the_gate(tree, state):
    tree.arm(DDPO_X, m3=.9, **GQ_PASS)
    tree.arm(DDPO_N, **GQ_PASS)
    if state is not None:
        d = tree.root / "ext" / DDPO_C
        d.mkdir(parents=True)
        C.write_json(d / "STATUS.json", {"state": state})
    with pytest.raises(ValueError, match="terminal"):
        _reg_gate(tree, "P2X_REG_rep_gate_ddpo")
    assert not (tree.root / "ext" / "P2X_REG_rep_gate_ddpo" / "D100_GATE.json").exists()


@pytest.mark.parametrize("kx,kn,want", [
    ({"d": 3e-4}, {"d": 1e-4}, ["T4_drift_ratio"]),            # ratio 3
    ({"d": 1e-4}, {"d": 2e-4}, []),                             # ratio exactly 1/2: not outside [1/2, 2]
    ({"shift": .5}, {}, ["T1_fad_point"]),
    (GQ_PASS, GQ_FAIL, ["T3_gq_differs"]),
    ({}, {}, [])])
def test_reg_nft_gate(tree, kx, kn, want):
    tree.arm(NFT_X, **{"d": 1e-4, **kx})
    tree.arm(NFT_N, **{"d": 1e-4, **kn})
    res, rec = _reg_gate(tree, "P2X_REG_rep_gate_nft")
    assert _on(rec["conditions"]) == want and rec["g1_implementation_equivalence"]["applicable"] is False
    assert rec["decision"] == ("PASS" if want else "NOT_QUALIFIED") and rec["equivalence_selection"] is None
    assert rec["outcome"] == ("REPLICATE" if want else "NO_MEASURABLE_DIFFERENCE_AT_PREREGISTERED_THRESHOLDS")
    assert set(rec["inputs"]) == {NFT_X, NFT_N, "X01_cfg_1v7"}


def test_reg_d_uses_rounds_181_to_200_only(tree):
    seq = [1.0] * 180 + [4e-4] * 20                  # huge early drift is ignored
    tree.arm(NFT_X, d=seq)
    tree.arm(NFT_N, d=1e-4)
    _, rec = _reg_gate(tree, "P2X_REG_rep_gate_nft")
    t4 = rec["conditions"]["T4_drift_ratio"]
    assert t4["ablation_d"] == pytest.approx(4e-4) and t4["ratio"] == pytest.approx(4.0) and t4["triggered"]
    assert rec["reference_deviation"][NFT_X]["values"] == [4e-4] * 20


@pytest.mark.parametrize("problem,why", [("tampered_log", "training_log.csv differs"),
                                         ("short_log", "rounds 181-200"), ("nan_log", "non-finite"),
                                         ("c_wrong_overrides", "registered cell"), ("x_failed", "accepted full EVD"),
                                         ("wrong_card", "registered card")])
def test_reg_inputs_fail_loudly(tree, problem, why):
    gate = "P2X_REG_rep_gate_ddpo"
    kx = {"gpu": GPU70} if problem == "wrong_card" else {"state": "FAIL"} if problem == "x_failed" else {}
    kx = {**kx, "d": [1e-3] * 199} if problem == "short_log" else kx
    kx = {**kx, "d": [1e-3] * 190 + [float("nan")] * 10} if problem == "nan_log" else kx
    tree.arm(DDPO_X, **kx)
    tree.arm(DDPO_N)
    tree.arm(DDPO_C, overrides={"reference_term": {"form": "ddpo_weighted_mse", "kl_beta": 0.02}}
             if problem == "c_wrong_overrides" else None)
    if problem == "tampered_log":
        with open(tree.root / "ext" / DDPO_X / "run" / "training_log.csv", "a", encoding="utf-8") as f:
            f.write("201,0.5\n")
    with pytest.raises(ValueError, match=why):
        _reg_gate(tree, gate)
    assert not (tree.root / "ext" / gate / "D100_GATE.json").exists()


def test_mode_constants():
    """The lr / v1 modes keep their record keys: reg-only fields are added only in reg_replication."""
    assert Q.MECHANICAL_MODES == ("lr_replication", "v1_expansion", "reg_replication")
    assert Q.MODE_KEYS["lr_replication"] == ({"cell", "neighbor", "lr1e4_cell", "base", "runs"}, {"neighbor_if_failed"})
    assert Q.MODE_KEYS["v1_expansion"] == ({"arm", "cell", "base", "runs"}, set())
    assert (Q.REG_FAD_POINT_LIMIT, Q.REG_M3_POINT_LIMIT, Q.REG_D_RATIO_BAND, Q.REG_D_ROUNDS) == (4.4, .8, (.5, 2.0),
                                                                                              (181, 200))


# ======================================================================================================= YAMLs
def test_new_ids_are_unambiguous():
    ids = {p.stem for p in EXP.glob("*.yaml")}
    order = json.loads((EXP / "ORDER.json").read_text(encoding="utf-8"))
    prefixes = {x["exp_prefix"] for x in order["items"]}
    assert set(NEW_IDS) <= ids and len(NEW_IDS) == 16 and set(PRIORITY) == set(NEW_IDS)
    old = (ids - set(NEW_IDS)) | prefixes
    for i in NEW_IDS:                       # <= 44: the controller item id adds a 4-character prefix (48 max)
        assert len(i) <= 44 and re.fullmatch(r"[A-Za-z0-9_]+", i) and not re.search(r"_r[2-9]$", i), i
        assert not [o for o in old if o.startswith(i) or i.startswith(o)], i
        assert not [o for o in NEW_IDS if o != i and (o.startswith(i) or i.startswith(o))], i
    assert not [f for f in GATED_SHA256 if (GATED / f"{f}.yaml").exists()]          # moved, not copied


@pytest.mark.parametrize("i", NEW_IDS)
def test_yaml_loads_and_resolves_through_run_ext(i, tmp_path):
    e = R.load_experiment(i)
    R.handler(e["type"])
    cfg, exp = R.resolve(i, root=str(tmp_path))
    assert exp == e and cfg["ext"] is exp and "final_eval" not in json.dumps(e)
    c = e["controller"]
    assert set(c) <= {"lane", "priority", "minutes", "mem_gb", "cpus", "after", "after_ended", "ws2_shared_clap"}
    assert {"lane", "priority", "minutes", "mem_gb", "cpus", "after"} <= set(c)
    assert c.get("ws2_shared_clap", True) is True and ("ws2_shared_clap" not in c or c["lane"] == 1)
    assert all(isinstance(c[k], int) and not isinstance(c[k], bool) for k in ("lane", "priority", "minutes", "mem_gb", "cpus"))
    assert c["priority"] == PRIORITY[i] and c["lane"] == (1 if i.startswith("P2X_AR2_") else 0)
    bounds = {0: (600, 100), 1: (1200, 50)}[c["lane"]]
    assert 10 <= c["minutes"] <= bounds[0] and 1 <= c["mem_gb"] <= bounds[1] and 1 <= c["cpus"] <= 16
    deps = c["after"] + c.get("after_ended", [])
    assert all((EXP / f"{a}.yaml").is_file() for a in deps) and len(set(deps)) == len(deps)
    text = _text(i)
    assert not re.search(r"/home/|/scratch/|/shared/|/mnt/|/Users/|[A-Za-z]:[\\/]|youtube|ytid", text, re.I)
    assert not any(w in text.lower() for w in FORBIDDEN)
    assert "26j" in text.split("\nid:")[0]                                          # header comment names the wave


def _barrier_reached(i, seen=None):
    """True if item i carries the lane-0 P3X s44 barrier in after_ended, directly or through its `after` chain."""
    seen = set() if seen is None else seen
    if i in seen or not (EXP / f"{i}.yaml").is_file():
        return False
    seen.add(i)
    c = _load(i).get("controller") or {}
    return set(BARRIER) <= set(c.get("after_ended") or []) or any(_barrier_reached(a, seen) for a in c.get("after") or [])


@pytest.mark.parametrize("i", [i for i in NEW_IDS if not i.startswith("P2X_AR2_")])
def test_lane0_items_inherit_the_p3x_barrier(i):
    c = _load(i)["controller"]
    assert c["lane"] == 0 and _barrier_reached(i)
    assert not (set(c.get("after_ended") or []) & set(BARRIER))          # inherited through `after`, never restated
    assert not _barrier_reached("X00_devset") and _barrier_reached("P2X_REG_smoke")     # the walk can say no


@pytest.mark.parametrize("gate", sorted(AR2_GATES))
def test_ar2_gate_yaml(gate):
    e = _load(gate)
    Q.check_ar2_keys(e)
    arm = AR2_GATES[gate]
    assert e["type"] == "collect" and e["phase2_quality_gate"] is True and e["mode"] == Q.AR2_MODE
    assert (e["arm"], e["pi_control"], e["c1_control"], e["gpu_contains"]) == (arm, AR2_PI, AR2_C1, "5070")
    assert e["controller"] == {"lane": 1, "priority": PRIORITY[gate], "minutes": 10, "mem_gb": 24, "cpus": 6,
                               "after": [arm, AR2_PI, AR2_C1]}
    assert e["expected"] == {"runs": 3, "conditions": 3}
    assert Q.ar2_parameters(arm) == {"delta": 0.0012, "lo": 0.1, "hi": 10.0, "step_max": 0.25}
    for name in (arm, AR2_PI, AR2_C1):                 # every input is a lane-1 s42 200-round NFT run
        own = _load(name)
        assert own["method"] == "diffusion_nft" and own["controller"]["lane"] == 1 and "seed" not in own["overrides"]
        assert own["expected"]["rounds"] == 200


@pytest.mark.parametrize("gate", sorted(REG_GATES))
def test_reg_gate_yaml(gate, tmp_path):
    e = _load(gate)
    Q.check_gate_keys(e)
    x, n, c = REG_GATES[gate]
    assert e["type"] == "collect" and e["phase2_quality_gate"] is True and e["mode"] == Q.REG_MODE
    assert (e["ablation"], e["control"], e.get("equivalence"), e["base"], e["gpu_contains"]) == (x, n, c, "X01_cfg_1v7", "5090")
    assert e["reference_features_sha256"] == REF_SHA == _load("P2_LR_rep_gate_ddpo_lr1e4")["reference_features_sha256"]
    assert e["expected"] == {"prompts": 100, "training_seeds": 1}
    want = {"lane": 0, "priority": PRIORITY[gate], "minutes": 10, "mem_gb": 24, "cpus": 6, "after": ["X01_cfg_1v7", x, n]}
    assert e["controller"] == (dict(want, after_ended=[c]) if c else want)             # (c): after_ended, not after
    assert set(e["runs"]) == {x, n, c} - {None}
    for name, spec in e["runs"].items():                                 # `runs` restates each input's own YAML
        own = _load(name)
        assert spec["method"] == own["method"] and json.dumps(spec["overrides"], sort_keys=True) == json.dumps(
            own["overrides"], sort_keys=True)
        assert own["controller"]["lane"] == 0
    if c:
        d = tmp_path / "ext" / c
        d.mkdir(parents=True)
        for state, used in (("PASS", c), ("FAIL", None)):
            C.write_json(d / "STATUS.json", {"state": state})
            roles, sel = Q.reg_roles(tmp_path, e)
            assert roles == {"ablation": x, "control": n, "equivalence": used, "base": "X01_cfg_1v7"} and sel["state"] == state
    else:
        assert Q.reg_roles(tmp_path, e) == ({"ablation": x, "control": n, "equivalence": None, "base": "X01_cfg_1v7"}, None)


def test_reg_gate_wiring_is_refused_when_it_differs(tmp_path):
    ddpo, nft = _load("P2X_REG_rep_gate_ddpo"), _load("P2X_REG_rep_gate_nft")
    for bad in ({k: v for k, v in ddpo.items() if k != "runs"}, dict(nft, neighbor="x"),
                {k: v for k, v in nft.items() if k != "reference_features_sha256"}):
        with pytest.raises(ValueError, match="gate keys"):
            Q.check_gate_keys(bad)
    for bad in ({k: v for k, v in ddpo.items() if k != "equivalence"}, dict(ddpo, ablation="P2X_REG_ddpo_kl_s42"),
                dict(ddpo, control="P2X_REG_ddpo_wmse_s42"), dict(nft, equivalence="P2X_REG_ddpo_wmse_s42"),
                dict(nft, ablation="P2X_REG_nft_mse_s42", control="P2X_REG_nft_wmse_s42"), dict(nft, pair="rubric"),
                dict(ddpo, base="X01b_ctrl_5070")):
        with pytest.raises(ValueError):
            Q.reg_roles(tmp_path, bad)


def _restore_gated(i):
    """The former ext/gated/ bytes, rebuilt from the moved file: original header, priority 150, gate not in `after`."""
    s42, gate, seed = AR2_REPS[i]
    text = _text(i)
    lines = text.split("\n")
    body = "\n".join(lines[next(k for k, line in enumerate(lines) if not line.startswith("#")):])
    assert body.count(f"  priority: {PRIORITY[i]}\n") == 1 and body.count(f"  after:\n  - {gate}\n") == 1
    body = body.replace(f"  priority: {PRIORITY[i]}\n", "  priority: 150\n").replace(f"  after:\n  - {gate}\n", "  after:\n")
    return GATED_HEADER[i.split("_")[2]] + "\n" + body


@pytest.mark.parametrize("i", sorted(AR2_REPS))
def test_ar2_replicate_is_the_gated_file_except_after_priority_comment(i):
    restored = _restore_gated(i)
    assert hashlib.sha256(restored.encode("utf-8")).hexdigest() == GATED_SHA256[i]


@pytest.mark.parametrize("i", sorted(REPS))
def test_replicate_changes_only_the_allowed_fields(i, tmp_path):
    s42, gate, seed = REPS[i]
    e, src = _load(i), _load(s42)
    assert set(e) == set(src) and e["id"] == i and e["id"] != src["id"]
    for key in src:
        if key in ("id", "question", "overrides", "controller"):
            continue
        assert e[key] == src[key], key
    assert e["overrides"] == {"seed": seed, **(src["overrides"] or {})}
    assert e["controller"] == dict(src["controller"], after=[gate] + src["controller"]["after"], priority=PRIORITY[i])
    assert e["question"] != src["question"] and f"s{seed}" in e["question"]
    if i in REG_REPS:
        assert f"s{seed} with" in e["question"] and e["question"].split(":")[0] == src["question"].split(":")[0]
        assert gate in e["question"] and s42 in e["question"]
        text, old = _text(i).split("\n"), _text(s42).split("\n")       # textual copy: only these lines differ
        k = next(k for k, line in enumerate(text) if not line.startswith("#"))
        assert old[:2] == [line for line in old if line.startswith("#")]
        new_lines = [line for line in text[k:] if line not in old[2:]]
        gone = [line for line in old[2:] if line not in text[k:]]
        empty = not src["overrides"]
        assert new_lines == [f"id: {i}", next(line for line in text if line.startswith("question: "))] + (
            ["overrides:"] if empty else []) + [f"  seed: {seed}", f"  priority: {PRIORITY[i]}", f"  - {gate}"], new_lines
        assert gone == [f"id: {s42}", next(line for line in old if line.startswith("question: "))] + (
            ["overrides: {}"] if empty else []) + [f"  priority: {src['controller']['priority']}"], gone
    full = C.load_config(root=tmp_path)
    m = TV._method(e)
    cfg = TV.apply_overrides(full, m, e["overrides"], n_train=200)       # test_ext_train_yaml checks
    assert TV.expected_counts(cfg) == e["expected"]
    assert set(cfg["train"]["ext"]["changed"]) <= set(e["overrides"]) | {"prompt_order"}
    p = TV.plan(dict(full, ext=e), e, tmp_path / i)                      # YAML `expected` == resolved plan
    tx = p["cfg"]["train"]["ext"]
    assert tx["seed"] == seed and "seed" in tx["changed"] and p["cfg"]["train"]["lora"]["init_seed"] == seed
    q = TV.plan(dict(full, ext=src), src, tmp_path / s42)
    assert p["expected"] == q["expected"] and p["method"] == q["method"]
    a, b = json.loads(json.dumps(p["cfg"]["train"], default=str)), json.loads(json.dumps(q["cfg"]["train"], default=str))
    a["lora"].pop("init_seed"), b["lora"].pop("init_seed")
    a["ext"]["changed"].remove("seed")
    a["ext"].pop("seed", None)
    if "ext" not in b:                       # formal s42 control (overrides {}): no train.ext block at all
        assert not src["overrides"] and a.pop("ext") == {"changed": []}
    assert a == b                                                        # nothing but the seed differs from s42
    assert R.optional_code(e) == R.optional_code(src)                    # same code record (reference_term -> reg_match)


def test_equivalence_arm_is_never_replicated():
    assert not [p.stem for p in EXP.glob("P2X_REG_ddpo_wmse_s*.yaml") if p.stem != "P2X_REG_ddpo_wmse_s42"]
    assert not [i for i, (s42, _, _) in REPS.items() if s42 == "P2X_REG_ddpo_wmse_s42"]
