"""Wave 25r (ext/docs/PHASE2_W25R_PREREG.md): the mechanical lr_replication / v1_expansion modes of
ext/phase2_quality_gate.py and the 18 wave-25r YAMLs. CPU only, synthetic D100 fixtures (per_clip.csv,
set_metrics.json, VGGish frames, STATUS.json with sha256 outputs). NOT results."""
import hashlib
import json
import math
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
IDS = [f"D{i:03d}" for i in range(100)]
GPU = "NVIDIA GeForce RTX 5090"
FP = "a" * 64
LR_GATES = {"P2_LR_rep_gate_ddpo_lr1e4": "P2_LR_ddpo_lr1e4_s42", "P2_LR_rep_gate_ddpo_lr4e5": "P2_LR_ddpo_lr4e5_s42",
            "P2_LR_rep_gate_nft_lr6e4_weak": "P2_LR_nft_lr6e4_weak_s42",
            "P2_LR_rep_gate_nft_lr6e4_strong": "P2_LR_nft_lr6e4_strong_s42"}
V1_GATES = {"P2_V1_exp_gate_formal": "P2_V1_nft_formal_s42", "P2_V1_exp_gate_strong": "P2_V1_nft_strong_s42"}
GATES = {**LR_GATES, **V1_GATES}
TRAIN = {f"{s42[:-4]}_s{seed}": (s42, gate, seed) for gate, s42 in GATES.items() for seed in (43, 44)}
NEW_IDS = sorted(GATES) + sorted(TRAIN)
# identity of every training input the gates read (what the gate YAML `runs` blocks restate)
RUNS = {"P2_LR_ddpo_lr1e4_s42": ("ddpo", {"learning_rate": 0.0001}),
        "P2_LR_ddpo_lr4e5_s42": ("ddpo", {"learning_rate": "4e-05"}),           # PyYAML reads 4e-05 as a string
        "P2_DDPO_lr3e4": ("ddpo", {"learning_rate": 0.0003}),
        "P2_LR_nft_lr6e4_weak_s42": ("diffusion_nft", {"learning_rate": 0.0006}),
        "P2_LR_nft_lr6e4_strong_s42": ("diffusion_nft", {"learning_rate": 0.0006, "nft.reference_coefficient": 1.0}),
        "P2_Q4_modern_base_s42": ("diffusion_nft", {}),
        "P2_Q4_modern_highstrong_s42": ("diffusion_nft", {"nft.reference_coefficient": 1.0}),
        "P2_V1_nft_formal_s42": ("diffusion_nft", {"backend": "acestep_v1"}),
        "P2_V1_nft_strong_s42": ("diffusion_nft", {"backend": "acestep_v1", "nft.reference_coefficient": 1.0})}


def _load(i):
    return yaml.safe_load((EXP / f"{i}.yaml").read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------------------------------- fixtures
def _fad(frames, ref):
    E = S.E()
    return float(E.frechet_distance(*E.ClipStats(list(frames)).stats(), *E.ClipStats(list(ref)).stats()))


class Tree:
    """A synthetic $EXPR4_ROOT with accepted EVDs on D100 (one clip per prompt, CFG 1, 50 steps)."""

    def __init__(self, root):
        self.root = Path(root)
        rng = np.random.default_rng(7)
        self.ref = rng.normal(size=(100, 10, 128))
        self.frames = rng.normal(size=(100, 10, 128))
        self.clap = rng.uniform(.2, .4, 100)
        self.kl = rng.uniform(.5, 1.5, 100)
        self.m3 = rng.normal(0, 1, 100)

    def _write(self, d, evd, rows, group, frames, feature_file, feature_key):
        evd.mkdir(parents=True, exist_ok=True)
        fields = ["model", "cfg_scale", "steps", "k", "prompt_id", "clap", "kl_passt", "m3"]
        C.write_csv(evd / "per_clip.csv", rows, fields)
        C.write_json(evd / "set_metrics.json", {group: {"n_prompts": 100, "fad": _fad(frames, self.ref)}})
        np.savez(evd / feature_file, keys=np.array([S.clip_key(r) for r in rows]), **{feature_key: frames})
        return {C.rel({"root": str(self.root)}, evd / f): C.sha256_file(evd / f)
                for f in ("per_clip.csv", "set_metrics.json", feature_file)}

    def _rows(self, model, clap, kl, m3):
        return [{"model": model, "cfg_scale": 1.0, "steps": 50, "k": 0, "prompt_id": pid, "clap": float(c),
                 "kl_passt": float(k), "m3": float(m)} for pid, c, k, m in zip(IDS, clap, kl, m3)]

    def arm(self, name, *, clap=0.0, kl=0.0, m3=0.0, shift=0.0, state="PASS", gpu=GPU, method=None, overrides=None,
            rounds=200, fp=FP):
        """Training run whose EVD = Base + offsets (clap/kl/m3 per clip, VGGish frames + shift)."""
        d = self.root / "ext" / name
        meth, ov = RUNS[name]
        spec, group = f"ext:{name}:r{rounds:03d}", f"evd|ext:{name}:r{rounds:03d}|cfg1|s50"
        if state != "PASS":                                   # a FAILed / running run: STATUS only
            d.mkdir(parents=True, exist_ok=True)
            C.write_json(d / "STATUS.json", {"state": state, "type": "train_variant", "failed": ["error"]})
            return
        outputs = self._write(d, d / "run" / "evd", self._rows(spec, self.clap + clap, self.kl + kl, self.m3 + m3),
                              group, self.frames + shift, "_features.npz", "vggish")
        C.write_json(d / "STATUS.json", {
            "state": "PASS", "type": "train_variant", "mock_rm": False, "limited": False, "failed": [], "gpu": gpu,
            "code_sha256": "c" * 64, "counts": {"rounds": rounds, "optimizer_steps": rounds}, "outputs": outputs,
            "result": {"method": method or meth, "overrides": ov if overrides is None else overrides,
                       "formal_train_fingerprint": fp, "evd": {"spec": spec, "returned_groups": [group]}}})

    def base(self, name, *, gpu=GPU, backend=None):
        d = self.root / "ext" / name
        rows = self._rows("base", self.clap, self.kl, self.m3)
        other = self._rows("ddpo_u200", self.clap, self.kl, self.m3)          # X01 holds other models too
        block = "main" if name == "X01_cfg_1v7" else "evd"
        outputs = self._write(d, d, rows + other, f"{block}|base|cfg1|s50", self.frames, "embeddings.npz",
                              "vggish_frames")
        sm = C.read_json(d / "set_metrics.json")
        sm[f"{block}|ddpo_u200|cfg1|s50"] = {"n_prompts": 100, "fad": 99.0}
        C.write_json(d / "set_metrics.json", sm)
        outputs[f"ext/{name}/set_metrics.json"] = C.sha256_file(d / "set_metrics.json")
        status = {"state": "PASS", "type": "gen_eval", "mock_rm": False, "limited": False, "failed": [], "gpu": gpu,
                  "code_sha256": "b" * 64, "outputs": outputs}
        if backend is not None:
            text = f"# resolved\next:\n  id: {name}\n  backend: {backend}\n"
            (d / "resolved_config.yaml").write_text(text, encoding="utf-8")
            status["resolved_config_sha256"] = C.sha256_file(d / "resolved_config.yaml")
        C.write_json(d / "STATUS.json", status)


_FAD_CACHE = {}
_REAL_DRAWS_FOR = Q.draws_for


def _cached_draws_for(values, frames, reference, signed_fad, draws):
    """The real draws_for; its 1,001 FAD recomputations (with the point-reproduction check) run once per distinct
    (frames, reference, draws, signed FAD): the synthetic arms share only a few frame sets."""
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
    t.base("X01_cfg_1v7")
    return t


def _gate(t, gate_id):
    out = t.root / "ext" / gate_id
    out.mkdir(parents=True, exist_ok=True)
    res = Q.run({"root": str(t.root), "ext_run": {}}, _load(gate_id), out, log=lambda *a: None)
    return res, C.read_json(out / "D100_GATE.json")


def _triggered(record):
    return sorted(k for k, c in record["conditions"].items() if c["triggered"])


# GQ against the Base: identical frames (FAD delta 0 in every draw), CLAP +.02 (independent gain), KL unchanged.
GQ_PASS = {"clap": .02}
GQ_FAIL = {"clap": .02, "kl": .2}                     # KL-PaSST upper bound +.2 > +.05


# ---------------------------------------------------------------------------------------------------- lr decision
def test_lr_point_limits_are_strict_and_two_sided():
    assert 12.4 - 8.0 == 4.4 and 1.3 - .5 == .8                     # exact boundary values in binary floating point
    acc, cond = Q.lr_replication_decision({"fad": (12.4, 8.0), "m3": (1.3, .5)}, True, True)
    assert not acc and not cond["fad_point_vs_adjacent"]["triggered"] and not cond["m3_point_vs_adjacent"]["triggered"]
    acc, cond = Q.lr_replication_decision({"fad": (8.0, 12.4), "m3": (.5, 1.3)}, False, False)
    assert not acc                                                    # exactly -4.4 / -.80: not exceeding either
    up = math.nextafter(4.4, 10)
    acc, cond = Q.lr_replication_decision({"fad": (up, 0.0), "m3": (0.0, 0.0)}, True, True)
    assert acc and _triggered({"conditions": cond}) == ["fad_point_vs_adjacent"]
    acc, cond = Q.lr_replication_decision({"fad": (8.0, 12.5), "m3": (0.0, 0.0)}, True, True)
    assert acc and cond["fad_point_vs_adjacent"]["delta"] == pytest.approx(-4.5)      # |delta|: the lower side too
    acc, cond = Q.lr_replication_decision({"fad": (8.0, 8.0), "m3": (.5, math.nextafter(1.3, 2))}, True, True)
    assert acc and _triggered({"conditions": cond}) == ["m3_point_vs_adjacent"]
    acc, cond = Q.lr_replication_decision({"fad": (8.0, 8.0), "m3": (-.31, .5)}, True, True)
    assert acc and cond["m3_point_vs_adjacent"]["abs_delta"] == pytest.approx(.81)
    assert cond["fad_point_vs_adjacent"]["threshold"] == 4.4 and cond["m3_point_vs_adjacent"]["threshold"] == .8


def test_lr_gq_condition():
    flat = {"fad": (8.0, 8.0), "m3": (0.0, 0.0)}
    assert Q.lr_replication_decision(flat, True, False)[0] and Q.lr_replication_decision(flat, False, True)[0]
    assert not Q.lr_replication_decision(flat, True, True)[0] and not Q.lr_replication_decision(flat, False, False)[0]
    acc, cond = Q.lr_replication_decision(flat, True, None)              # not applicable: never triggers
    assert not acc and cond["gq_differs_from_lr1e4"]["applicable"] is False
    with pytest.raises(ValueError):
        Q.lr_replication_decision({"fad": (float("nan"), 8.0), "m3": (0.0, 0.0)}, True, True)
    with pytest.raises(ValueError):
        Q.lr_replication_decision(flat, 1, True)
    assert (Q.LR_FAD_POINT_LIMIT, Q.LR_M3_POINT_LIMIT, Q.V1_FAD_UPPER_LIMIT) == (4.4, .8, .5)


# ---------------------------------------------------------------------------------------------------- v1 decision
def _metrics(clap=(.01, .03), fad=(-.2, .3), kl=(-.02, .01)):
    return {"clap": {"delta": sum(clap) / 2, "ci95": list(clap)}, "fad": {"delta": sum(fad) / 2, "ci95": list(fad)},
            "kl_passt": {"delta": sum(kl) / 2, "ci95": list(kl)}, "m3": {"delta": 0.0, "ci95": [-.1, .1]}}


def test_v1_rules():
    gq_pass = _metrics()
    assert Q.quality(gq_pass, strict=True)
    for arm in ("formal", "strong"):
        acc, cond = Q.v1_expansion_decision(arm, gq_pass)
        assert acc and cond["gq_vs_v1_base"]["triggered"]
    no_gain_fad_ok = _metrics(clap=(-.005, .01), fad=(-.1, .5), kl=(-.01, .02))      # margins hold, no independent gain
    assert not Q.quality(no_gain_fad_ok, strict=True)
    acc, cond = Q.v1_expansion_decision("formal", no_gain_fad_ok)                   # FAD upper exactly +.50: qualifies
    assert acc and _triggered({"conditions": cond}) == ["fad_upper_vs_v1_base"]
    acc, cond = Q.v1_expansion_decision("strong", no_gain_fad_ok)                   # strong arm: GQ only
    assert not acc and cond["fad_upper_vs_v1_base"]["applicable"] is False
    clap_bad = _metrics(clap=(-.2, -.1), fad=(-.4, .2), kl=(.3, .5))                # FAD fine, CLAP / KL degraded
    assert Q.v1_expansion_decision("formal", clap_bad)[0] and not Q.v1_expansion_decision("strong", clap_bad)[0]
    over = _metrics(clap=(-.2, -.1), fad=(.1, math.nextafter(.5, 1)), kl=(.3, .5))
    assert not Q.v1_expansion_decision("formal", over)[0]
    degraded = _metrics(clap=(-.16, -.10), fad=(5.9, 9.4), kl=(.49, .91))           # the 1.5 formal NFT pattern
    assert not Q.v1_expansion_decision("formal", degraded)[0] and not Q.v1_expansion_decision("strong", degraded)[0]
    with pytest.raises(ValueError):
        Q.v1_expansion_decision("weak", gq_pass)
    with pytest.raises(ValueError):
        Q.v1_expansion_decision("formal", _metrics(fad=(0.0, float("nan"))))


# ---------------------------------------------------------------------------------------------------- input checks
def test_gate_keys_and_wiring_are_refused_when_they_differ(tmp_path):
    exp = _load("P2_LR_rep_gate_ddpo_lr4e5")
    Q.check_gate_keys(exp)
    for bad in ({k: v for k, v in exp.items() if k != "runs"}, dict(exp, neighbour_if_failed="P2_DDPO_lr3e4"),
                {k: v for k, v in exp.items() if k != "gpu_contains"}):
        with pytest.raises(ValueError, match="gate keys"):
            Q.check_gate_keys(bad)
    for bad in (dict(exp, neighbor_if_failed=None), dict(exp, neighbor="P2_DDPO_lr3e4"), dict(exp, base="X01b_ctrl_5070"),
                dict(exp, cell="P2_LR_ddpo_lr4e5_s43"), dict(_load("P2_LR_rep_gate_nft_lr6e4_weak"), lr1e4_cell=None)):
        with pytest.raises(ValueError):
            Q.lr_roles(tmp_path, bad)
    with pytest.raises(ValueError):
        Q.v1_roles(dict(_load("P2_V1_exp_gate_formal"), cell="P2_V1_nft_strong_s42"))
    with pytest.raises(ValueError):
        Q.v1_roles(dict(_load("P2_V1_exp_gate_strong"), base="X01_cfg_1v7"))


@pytest.mark.parametrize("state,used,lr1e4", [("PASS", "P2_LR_ddpo_lr1e4_s42", "P2_LR_ddpo_lr1e4_s42"),
                                               ("FAIL", "P2_DDPO_lr3e4", None)])
def test_adjacent_fallback_selection(tmp_path, state, used, lr1e4):
    d = tmp_path / "ext" / "P2_LR_ddpo_lr1e4_s42"
    d.mkdir(parents=True)
    C.write_json(d / "STATUS.json", {"state": state})
    roles, sel = Q.lr_roles(tmp_path, _load("P2_LR_rep_gate_ddpo_lr4e5"))
    assert roles == {"cell": "P2_LR_ddpo_lr4e5_s42", "neighbor": used, "lr1e4": lr1e4, "base": "X01_cfg_1v7"}
    assert sel["primary_state"] == state and sel["used"] == used


@pytest.mark.parametrize("state", ["RUNNING", None, "REVIEW"])
def test_adjacent_without_terminal_record_stops_the_gate(tmp_path, state):
    if state is not None:
        d = tmp_path / "ext" / "P2_LR_ddpo_lr1e4_s42"
        d.mkdir(parents=True)
        C.write_json(d / "STATUS.json", {"state": state})
    with pytest.raises(ValueError, match="terminal"):
        Q.lr_roles(tmp_path, _load("P2_LR_rep_gate_ddpo_lr4e5"))


def test_run_identity():
    want = {"method": "ddpo", "overrides": {"learning_rate": 4.0e-05}}
    ok = {"type": "train_variant", "counts": {"rounds": 200, "optimizer_steps": 200},
          "result": {"method": "ddpo", "overrides": {"learning_rate": "4e-05"}, "formal_train_fingerprint": FP}}
    Q.check_run_identity("x", ok, want)                                   # '4e-05' (YAML string) == 4.0e-05
    bad = [dict(ok, type="gen_eval"), dict(ok, counts={"rounds": 150, "optimizer_steps": 150}),
           dict(ok, result=dict(ok["result"], method="diffusion_nft")),
           dict(ok, result=dict(ok["result"], overrides={"learning_rate": 1e-4})),
           dict(ok, result=dict(ok["result"], overrides={"learning_rate": "4e-05", "seed": 43})),
           dict(ok, result=dict(ok["result"], overrides={"learning_rate": "4e-05", "kl_beta": .02})),
           dict(ok, result=dict(ok["result"], formal_train_fingerprint=None))]
    for status in bad:
        with pytest.raises(ValueError, match="registered cell"):
            Q.check_run_identity("x", status, want)
    Q.check_run_identity("x", dict(ok, result=dict(ok["result"], overrides={"learning_rate": 4e-5, "seed": 42})), want | {
        "overrides": {"learning_rate": 4e-5, "seed": 42}})


# ---------------------------------------------------------------------------------------------------- end to end
def test_ddpo_lr1e4_no_trigger_even_when_gq_differs(tree):
    tree.arm("P2_LR_ddpo_lr1e4_s42", **GQ_FAIL)
    tree.arm("P2_DDPO_lr3e4", **GQ_PASS)
    res, rec = _gate(tree, "P2_LR_rep_gate_ddpo_lr1e4")
    assert rec["decision"] == "NOT_QUALIFIED" and res["failed"] == ["scientific_gate_not_qualified"]
    assert res["counts"] == res["expected"] == {"prompts": 100, "training_seeds": 1}
    assert rec["gq_vs_base"]["P2_LR_ddpo_lr1e4_s42"]["pass"] is False and rec["gq_vs_base"]["P2_DDPO_lr3e4"]["pass"]
    c = rec["conditions"]
    assert c["gq_differs_from_lr1e4"]["applicable"] is False and "DDPO LR 1e-4 cell" in c["gq_differs_from_lr1e4"]["reason"]
    assert c["fad_point_vs_adjacent"]["delta"] == 0.0 and c["m3_point_vs_adjacent"]["abs_delta"] == pytest.approx(0, abs=1e-12)
    assert rec["roles"] == {"cell": "P2_LR_ddpo_lr1e4_s42", "neighbor": "P2_DDPO_lr3e4", "lr1e4": None,
                            "base": "X01_cfg_1v7"}
    files = rec["inputs"]["P2_LR_ddpo_lr1e4_s42"]["verified_outputs"]
    assert sorted(Path(k).name for k in files) == ["_features.npz", "per_clip.csv", "set_metrics.json"]
    assert all(C.sha256_file(tree.root / k) == v for k, v in files.items())
    assert sorted(Path(k).name for k in rec["inputs"]["X01_cfg_1v7"]["verified_outputs"]) == [
        "embeddings.npz", "per_clip.csv", "set_metrics.json"]
    assert rec["inputs"]["X01_cfg_1v7"]["status_sha256"] == C.sha256_file(tree.root / "ext/X01_cfg_1v7/STATUS.json")


def test_ddpo_lr1e4_m3_trigger(tree):
    tree.arm("P2_LR_ddpo_lr1e4_s42", m3=.9, **GQ_FAIL)
    tree.arm("P2_DDPO_lr3e4", **GQ_FAIL)
    res, rec = _gate(tree, "P2_LR_rep_gate_ddpo_lr1e4")
    assert rec["decision"] == "PASS" and res["failed"] == [] and _triggered(rec) == ["m3_point_vs_adjacent"]
    assert rec["conditions"]["m3_point_vs_adjacent"]["delta"] == pytest.approx(.9)


def test_nft_weak_gq_trigger(tree):
    tree.arm("P2_LR_nft_lr6e4_weak_s42", **GQ_PASS)
    tree.arm("P2_Q4_modern_base_s42", **GQ_FAIL)
    res, rec = _gate(tree, "P2_LR_rep_gate_nft_lr6e4_weak")
    assert rec["decision"] == "PASS" and _triggered(rec) == ["gq_differs_from_lr1e4"]
    assert rec["conditions"]["gq_differs_from_lr1e4"]["cell_gq_pass"] is True


def test_nft_strong_fad_trigger_and_same_gq(tree):
    tree.arm("P2_LR_nft_lr6e4_strong_s42", shift=.5, **GQ_FAIL)       # FAD far above the adjacent cell
    tree.arm("P2_Q4_modern_highstrong_s42", **GQ_FAIL)
    res, rec = _gate(tree, "P2_LR_rep_gate_nft_lr6e4_strong")
    assert rec["decision"] == "PASS" and _triggered(rec) == ["fad_point_vs_adjacent"]
    assert rec["conditions"]["fad_point_vs_adjacent"]["delta"] > 4.4
    assert rec["conditions"]["gq_differs_from_lr1e4"]["applicable"] and not rec["conditions"]["gq_differs_from_lr1e4"]["triggered"]


def test_ddpo_lr4e5_uses_this_waves_lr1e4_cell(tree):
    tree.arm("P2_LR_ddpo_lr4e5_s42", m3=.5, **GQ_PASS)
    tree.arm("P2_LR_ddpo_lr1e4_s42", **GQ_PASS)
    tree.arm("P2_DDPO_lr3e4", m3=-2.0, shift=.5, **GQ_FAIL)           # would trigger if (wrongly) used
    res, rec = _gate(tree, "P2_LR_rep_gate_ddpo_lr4e5")
    assert rec["decision"] == "NOT_QUALIFIED" and _triggered(rec) == []
    assert rec["roles"]["neighbor"] == rec["roles"]["lr1e4"] == "P2_LR_ddpo_lr1e4_s42"
    assert rec["neighbor_selection"]["primary_state"] == "PASS" and "P2_DDPO_lr3e4" not in rec["inputs"]


def test_ddpo_lr4e5_falls_back_to_lr3e4_when_lr1e4_failed(tree):
    tree.arm("P2_LR_ddpo_lr4e5_s42", m3=.85, **GQ_PASS)
    tree.arm("P2_LR_ddpo_lr1e4_s42", state="FAIL")
    tree.arm("P2_DDPO_lr3e4", **GQ_PASS)
    res, rec = _gate(tree, "P2_LR_rep_gate_ddpo_lr4e5")
    assert rec["decision"] == "PASS" and _triggered(rec) == ["m3_point_vs_adjacent"]
    assert rec["roles"]["neighbor"] == "P2_DDPO_lr3e4" and rec["roles"]["lr1e4"] is None
    g = rec["conditions"]["gq_differs_from_lr1e4"]
    assert g["applicable"] is False and "ended FAIL" in g["reason"] and not g["triggered"]


def test_ddpo_lr4e5_fallback_without_trigger(tree):
    tree.arm("P2_LR_ddpo_lr4e5_s42", **GQ_PASS)                        # GQ PASS, but the 1e-4 cell has no GQ verdict
    tree.arm("P2_LR_ddpo_lr1e4_s42", state="FAIL")
    tree.arm("P2_DDPO_lr3e4", **GQ_FAIL)
    res, rec = _gate(tree, "P2_LR_rep_gate_ddpo_lr4e5")
    assert rec["decision"] == "NOT_QUALIFIED" and res["failed"] == ["scientific_gate_not_qualified"]


@pytest.mark.parametrize("problem", ["missing_adjacent", "adjacent_failed", "mock", "wrong_card", "wrong_lr",
                                     "tampered", "lock_mismatch"])
def test_incomplete_or_inconsistent_inputs_fail_loudly(tree, problem):
    tree.arm("P2_LR_nft_lr6e4_weak_s42", **GQ_PASS)
    if problem != "missing_adjacent":
        kw = {"adjacent_failed": {"state": "FAIL"}, "wrong_card": {"gpu": "NVIDIA GeForce RTX 5070 Ti"},
              "wrong_lr": {"overrides": {"learning_rate": 0.0003}}, "lock_mismatch": {"fp": "d" * 64}}.get(problem, {})
        tree.arm("P2_Q4_modern_base_s42", **GQ_FAIL, **kw)
    d = tree.root / "ext" / "P2_Q4_modern_base_s42"
    if problem == "mock":
        st = C.read_json(d / "STATUS.json")
        C.write_json(d / "STATUS.json", dict(st, mock_rm=True))
    if problem == "tampered":
        (d / "run" / "evd" / "per_clip.csv").write_text("model\n", encoding="utf-8")
    why = {"missing_adjacent": "accepted full EVD", "adjacent_failed": "accepted full EVD", "mock": "accepted full EVD",
           "wrong_card": "registered card", "wrong_lr": "registered cell", "tampered": "differs from accepted STATUS",
           "lock_mismatch": "formal train locks"}[problem]
    with pytest.raises(ValueError, match=why):
        _gate(tree, "P2_LR_rep_gate_nft_lr6e4_weak")
    assert not (tree.root / "ext" / "P2_LR_rep_gate_nft_lr6e4_weak" / "D100_GATE.json").exists()


def test_signed_eval_default_rule_unchanged(tree):
    """Existing modes call signed_eval without `base`: X01 is the Base, every other name a trainer run/evd."""
    tree.arm("P2_Q4_modern_base_s42", **GQ_FAIL)
    tree.base("P2_V1_base_evd", backend="acestep_v1")
    x01 = Q.signed_eval(tree.root, "X01_cfg_1v7", require_features=True)
    assert x01[0] == IDS and x01[2].shape == (100, 10, 128) and x01[3] == pytest.approx(_fad(tree.frames, tree.ref))
    explicit = Q.signed_eval(tree.root, "X01_cfg_1v7", require_features=True, base=True)
    assert all(np.array_equal(x01[1][k], explicit[1][k]) for k in x01[1]) and np.array_equal(x01[2], explicit[2])
    arm = Q.signed_eval(tree.root, "P2_Q4_modern_base_s42", require_features=False)          # factorial_entry path
    assert arm[2] is None and np.allclose(arm[1]["kl_passt"], tree.kl + .2)
    with pytest.raises((ValueError, KeyError, FileNotFoundError)):                            # not a Base by default
        Q.signed_eval(tree.root, "P2_V1_base_evd", require_features=True)
    v1 = Q.signed_eval(tree.root, "P2_V1_base_evd", require_features=True, base=True)
    assert v1[0] == IDS and np.array_equal(v1[2], tree.frames)


def test_limited_or_mock_runs_are_refused(tree):
    for flags in ({"mock_rm": True}, {"limit_prompts": 2}):
        with pytest.raises(ValueError, match="production"):
            Q.run({"root": str(tree.root), "ext_run": flags}, _load("P2_LR_rep_gate_ddpo_lr1e4"), tree.root,
                  log=lambda *a: None)


@pytest.mark.parametrize("arm,kw,want", [("formal", {"clap": -.2, "kl": .3}, ("PASS", ["fad_upper_vs_v1_base"])),
                                         ("strong", {"clap": -.2, "kl": .3}, ("NOT_QUALIFIED", [])),
                                         ("strong", GQ_PASS, ("PASS", ["gq_vs_v1_base"])),
                                         ("formal", {"shift": .5}, ("NOT_QUALIFIED", []))])
def test_v1_gate_end_to_end(tree, arm, kw, want):
    tree.base("P2_V1_base_evd", backend="acestep_v1")
    gate, cell = f"P2_V1_exp_gate_{arm}", V1_GATES[f"P2_V1_exp_gate_{arm}"]
    tree.arm(cell, **kw)
    res, rec = _gate(tree, gate)
    assert (rec["decision"], _triggered(rec)) == want
    assert rec["roles"] == {"cell": cell, "base": "P2_V1_base_evd"} and "X01_cfg_1v7" not in rec["inputs"]
    assert res["failed"] == ([] if want[0] == "PASS" else ["scientific_gate_not_qualified"])


@pytest.mark.parametrize("backend", ["acestep_15", None])
def test_v1_gate_needs_the_v1_base(tree, backend):
    if backend is None:
        tree.base("P2_V1_base_evd", backend="acestep_v1")
        (tree.root / "ext" / "P2_V1_base_evd" / "resolved_config.yaml").write_text("ext: {backend: acestep_v1}\n",
                                                                                  encoding="utf-8")   # sha differs
    else:
        tree.base("P2_V1_base_evd", backend=backend)
    tree.arm("P2_V1_nft_formal_s42", **GQ_PASS)
    with pytest.raises(ValueError, match="P2_V1_base_evd"):
        _gate(tree, "P2_V1_exp_gate_formal")


def test_run_ext_status_contract(tree, monkeypatch):
    """Through run_ext (what the controller reads): PASS releases, NOT_QUALIFIED and errors end FAIL."""
    tree.arm("P2_LR_nft_lr6e4_weak_s42", **GQ_PASS)
    tree.arm("P2_Q4_modern_base_s42", **GQ_FAIL)
    st = R.run_experiment("P2_LR_rep_gate_nft_lr6e4_weak", root=str(tree.root))
    assert st["state"] == "PASS" and st["result"]["decision"] == "PASS" and st["result"]["gate_source_sha256"]
    tree.arm("P2_Q4_modern_base_s42", **GQ_PASS)
    st = R.run_experiment("P2_LR_rep_gate_nft_lr6e4_weak", root=str(tree.root))     # collect: never idempotent
    assert st["state"] == "FAIL" and st["failed"] == ["scientific_gate_not_qualified"]
    assert C.read_json(tree.root / "ext/P2_LR_rep_gate_nft_lr6e4_weak/D100_GATE.json")["decision"] == "NOT_QUALIFIED"
    st = R.run_experiment("P2_LR_rep_gate_ddpo_lr4e5", root=str(tree.root))         # inputs absent
    assert st["state"] == "FAIL" and st["failed"] == ["error"] and "terminal" in st["error"]


# ---------------------------------------------------------------------------------------------------- YAMLs
def _all_ids():
    ids = {p.stem for p in EXP.glob("*.yaml")}
    order = json.loads((EXP / "ORDER.json").read_text(encoding="utf-8"))
    return ids, {x["exp_prefix"] for x in order["items"]}


def test_new_ids_are_unambiguous():
    ids, prefixes = _all_ids()
    assert set(NEW_IDS) <= ids and len(NEW_IDS) == 18
    old = (ids - set(NEW_IDS)) | prefixes
    for i in NEW_IDS:
        assert len(i) <= 48 and not any(i.endswith(f"_r{k}") for k in range(2, 10)), i
        clash = sorted(o for o in old if o.startswith(i) or i.startswith(o))
        assert not clash, (i, clash)
    for a in NEW_IDS:
        assert not [b for b in NEW_IDS if b != a and b.startswith(a)], a


@pytest.mark.parametrize("i", NEW_IDS)
def test_yaml_loads_through_run_ext(i):
    e = R.load_experiment(i)
    assert e["id"] == i and "final_eval" not in json.dumps(e)
    c = e["controller"]
    assert set(c) == {"lane", "minutes", "mem_gb", "cpus", "after"} and c["lane"] == 0
    assert all(isinstance(c[k], int) and not isinstance(c[k], bool) for k in ("lane", "minutes", "mem_gb", "cpus"))
    assert 10 <= c["minutes"] <= 600 and 1 <= c["mem_gb"] <= 100 and 1 <= c["cpus"] <= 16
    assert all((EXP / f"{a}.yaml").is_file() for a in c["after"]) and len(set(c["after"])) == len(c["after"])


@pytest.mark.parametrize("gate", sorted(GATES))
def test_gate_yaml(gate):
    e = _load(gate)
    Q.check_gate_keys(e)
    assert e["type"] == "collect" and e["phase2_quality_gate"] is True and e["gpu_contains"] == "5090"
    assert e["controller"] == {"lane": 0, "minutes": 10, "mem_gb": 24, "cpus": 6, "after": e["controller"]["after"]}
    assert e["expected"] == {"prompts": 100, "training_seeds": 1}
    assert e["reference_features_sha256"] == _load("P2_Q4_low_u600_gate")["reference_features_sha256"]
    assert e["cell"] == GATES[gate]
    for name, spec in e["runs"].items():                                 # `runs` restates each input's own YAML
        own = _load(name)
        assert spec["method"] == own["method"] == RUNS[name][0]
        assert {k: Q._norm(v) for k, v in spec["overrides"].items()} == {k: Q._norm(v) for k, v in
                                                                           (own["overrides"] or {}).items()}
    after = e["controller"]["after"]
    if e["mode"] == "lr_replication":
        nb, fb, q = Q.LR_CELLS[e["cell"]]
        assert (e["neighbor"], e.get("neighbor_if_failed"), e["lr1e4_cell"], e["base"]) == (nb, fb, q, "X01_cfg_1v7")
        assert set(e["runs"]) == {e["cell"], nb, fb, q} - {None}
        reads = {"X01_cfg_1v7", e["cell"], fb or nb} | ({q} if q and not fb else set())
        assert set(after) == reads                                       # every PASS-required input, nothing else
        if fb:                                                           # 4e-5: its FAIL selects the fallback
            assert nb not in after
    else:
        assert e["base"] == "P2_V1_base_evd" and e["cell"] == Q.V1_CELLS[e["arm"]] and set(e["runs"]) == {e["cell"]}
        assert after == ["P2_V1_base_evd", e["cell"]]


@pytest.mark.parametrize("i", sorted(TRAIN))
def test_replication_yaml_changes_only_seed(i, tmp_path):
    s42, gate, seed = TRAIN[i]
    e, src = _load(i), _load(s42)
    assert set(e) == set(src)
    for key in src:
        if key in ("id", "question", "overrides", "controller"):
            continue
        assert e[key] == src[key], key
    assert e["overrides"] == {"seed": seed, **(src["overrides"] or {})}
    assert e["controller"] == dict(src["controller"], after=[gate] + src["controller"]["after"])
    assert e["controller"]["minutes"] == math.ceil(1.5 * e["minutes_estimate"])
    full = C.load_config(root=tmp_path)
    p = TV.plan(dict(full, ext=e), e, tmp_path / i)                      # YAML `expected` == resolved plan
    tx = p["cfg"]["train"]["ext"]                                       # the trainer salts its streams with ext.seed
    assert tx["seed"] == seed and "seed" in tx["changed"] and p["cfg"]["train"]["lora"]["init_seed"] == seed
    q = TV.plan(dict(full, ext=src), src, tmp_path / s42)
    assert p["expected"] == q["expected"] and p["method"] == q["method"]
    a, b = json.loads(json.dumps(p["cfg"]["train"], default=str)), json.loads(json.dumps(q["cfg"]["train"], default=str))
    a["lora"].pop("init_seed"), b["lora"].pop("init_seed")
    a["ext"]["changed"].remove("seed")
    a["ext"].pop("seed", None)
    assert a == b                                                        # nothing but the seed differs from s42


# ---------------------------------------------------------------------------------------------------- wave 26e
def _unregister_features(t, name):
    d = t.root / "ext" / name
    st = C.read_json(d / "STATUS.json")
    st["outputs"] = {k: v for k, v in st["outputs"].items() if not k.endswith("_features.npz")}
    C.write_json(d / "STATUS.json", st)                  # written after the features file, as in the real runs
    return d


def test_w26e_legacy_unregistered_features_verified_by_fad(tree):
    """Legacy names with the key absent: accepted, reported apart from STATUS outputs, content checked through
    draws_for's unchanged FAD reproduction; the gate decision equals the one with registered features."""
    tree.arm("P2_LR_nft_lr6e4_weak_s42", **GQ_PASS)
    tree.arm("P2_Q4_modern_base_s42", **GQ_FAIL)
    _, registered = _gate(tree, "P2_LR_rep_gate_nft_lr6e4_weak")
    d = _unregister_features(tree, "P2_Q4_modern_base_s42")
    _, legacy = _gate(tree, "P2_LR_rep_gate_nft_lr6e4_weak")
    assert legacy["decision"] == registered["decision"] and legacy["conditions"] == registered["conditions"]
    rec = legacy["legacy_unregistered_features"]
    assert list(rec) == ["P2_Q4_modern_base_s42"]
    assert rec["P2_Q4_modern_base_s42"]["sha256"] == C.sha256_file(d / "run" / "evd" / "_features.npz")
    assert not any(k.endswith("_features.npz") for k in legacy["inputs"]["P2_Q4_modern_base_s42"]["verified_outputs"])
    assert registered["legacy_unregistered_features"] == {}


@pytest.mark.parametrize("problem", ["wrong_frames", "registered_mismatch", "not_listed", "newer_than_status"])
def test_w26e_legacy_rule_does_not_relax_anything_else(tree, problem):
    import os
    tree.arm("P2_LR_nft_lr6e4_weak_s42", **GQ_PASS)
    tree.arm("P2_Q4_modern_base_s42", **GQ_FAIL)
    name = "P2_LR_nft_lr6e4_weak_s42" if problem == "not_listed" else "P2_Q4_modern_base_s42"
    d = tree.root / "ext" / name
    feat = d / "run" / "evd" / "_features.npz"
    if problem == "registered_mismatch":                    # key present with another hash: fails as before
        np.savez(feat, keys=np.load(feat)["keys"], vggish=tree.frames + 1.0)
        why = "differs from accepted STATUS"
    else:
        _unregister_features(tree, name)
        if problem == "wrong_frames":                       # unregistered but different content: FAD check refuses
            with np.load(feat) as a:
                keys = a["keys"]
            np.savez(feat, keys=keys, vggish=tree.frames + 0.5)
            st = d / "STATUS.json"
            os.utime(feat, ns=(st.stat().st_mtime_ns - 10**6,) * 2)
            why = "do not reproduce the accepted FAD"
        elif problem == "not_listed":                       # absent key on a non-legacy name: fails as before
            why = "differs from accepted STATUS"
        else:
            st = d / "STATUS.json"
            os.utime(feat, ns=(st.stat().st_mtime_ns + 10**6,) * 2)
            why = "newer than the accepted STATUS"
    with pytest.raises(ValueError, match=why):
        _gate(tree, "P2_LR_rep_gate_nft_lr6e4_weak")
    assert not (tree.root / "ext" / "P2_LR_rep_gate_nft_lr6e4_weak" / "D100_GATE.json").exists()


def test_w26e_legacy_list_is_exactly_the_three_registered_inputs():
    assert Q.LEGACY_UNREGISTERED_FEATURES == {"P2_DDPO_lr3e4", "P2_Q4_modern_base_s42", "P2_Q4_modern_highstrong_s42"}
