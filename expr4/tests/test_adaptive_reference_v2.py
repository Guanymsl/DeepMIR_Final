"""Adaptive Reference V2 (ext/adaptive_ref_v2.py; controllers pi_rl, pi_ema_db): controller sequences on synthetic
drift signals, existing-mode byte-identity regression, YAML load. CPU. NOT results (the toy plant below is a design
sanity check, not a model of the real drift)."""
import math
from pathlib import Path

import pytest
import torch  # noqa: F401  (train_variant imports torch)
import yaml

import common as C
import test_ext_train_helpers as H
from ext import adaptive_ref_v2 as V2
from ext import train_variant as TV

needs_gcca = pytest.mark.skipif(not H.READY, reason="GCCA project (gcca_experiment) not found; set GCCA_ROOT")
EXP = Path(TV.__file__).resolve().parent / "experiments"
GATED = Path(TV.__file__).resolve().parent / "gated"

# Fingerprints / resolved train-config digests of EXISTING experiments, computed with the pre-V2 trainer (git b1ba8eb).
GOLD = {
    "formal": "6dd49a6579ead421db8e3b4de317fa193580565a8d3d193a1c026531c6f825b9",
    "ddpo_legacy_dual": "2791547535f75a00e58e94d35d0854ef685d2b950bcb49061a8181d010f6edb4",
    "P2_AR_WS2_pi_d12_s43": ["0ea5179ddfb0076f5fe207ab5c4fde12bafa106a912c7fa8fc7d715be6f1b40a",
                             "3fc958a4ee02b35be5aa4b6e81a7cd0765bc91833ba06fa1c59919063a8433f3"],
    "P2_AR_dual_d12_s42": ["e8fdff8177e81b9828e64e0a16586845c2ac6c2de90c2404063b2cd0434d81cf",
                           "8471666a1995890686e3081322ed8080af0b28db9eb69ade4706fac5929d00fc"],
    "P2_AR_prop_d12_s42": ["2c581e23fa7c46d7e63e42ff81ad5b892b8814f18fbf22276a76e1fbf4534ae9",
                           "de69b6d8f86a80eae26b96669fd9f9d8231b43747a6d2b75a2573df498190e39"],
    "P2_WS2_strong_s42_u200": ["1ecd473f75da03fcc14fc274eae80e7b4be71b47c502c92d431b26720bfc05ce",
                               "d7f6ae4471667f661e82cbce0a16d3ce2ebf9a342cba2d0fabeed2734a3d8894"],
    "P2_WS2_ctrl_weak_s42_u200": ["6dd49a6579ead421db8e3b4de317fa193580565a8d3d193a1c026531c6f825b9",
                                  "c7826ab159bcf954cd9e1a76a644857be1801ae6458d434471b358f5c3060a98"],
}
A = dict(k_i=0.05, k_p=0.3, step_max=0.25, delta=1.2e-3, window=10, c0=1.0, lo=0.1, hi=10.0)
SPEC_A = dict(A, controller="pi_rl")
SPEC_B = dict(A, controller="pi_ema_db", ema_alpha=0.3, deadband=0.25)


def _full(tmp_path):
    return C.load_config(root=tmp_path)


def _res(spec, method="diffusion_nft", guard=20):
    return TV.adaptive_reference_settings(spec, method, guard)


def _drive(a, d_of_round, n, c_of=None):
    """Run the controller open loop (d_of_round(r, c)) and return c_used per round and the infos."""
    c, st, guard, cs, infos = float(a["init"]), V2.new_state(), [], [], []
    for r in range(1, n + 1):
        d = d_of_round(r, c)
        guard = (guard + [d])[-20:]
        w = guard[-int(a["window"]):]
        nxt, st, info = V2.step(a, c, d, sum(w) / len(w), st, r)
        cs.append(c)
        infos.append(info)
        c = nxt
    return cs, infos


# ---------------------------------------------------------------------------------------------------- regression
def test_existing_modes_resolve_byte_identically(tmp_path):
    full = _full(tmp_path)
    assert C.train_fingerprint(full) == GOLD["formal"]
    for m in ("ddpo", "diffusion_nft"):                                # formal DDPO / formal NFT: no train.ext at all
        o = TV.apply_overrides(full, m, {}, n_train=200)
        assert "ext" not in o["train"] and C.train_fingerprint(o) == GOLD["formal"]
    o = TV.apply_overrides(full, "ddpo", {"adaptive_reference": {"delta": 0.01}}, n_train=200)
    assert C.train_fingerprint(o) == GOLD["ddpo_legacy_dual"]
    for name in ("P2_AR_WS2_pi_d12_s43", "P2_AR_dual_d12_s42", "P2_AR_prop_d12_s42", "P2_WS2_strong_s42_u200",
                 "P2_WS2_ctrl_weak_s42_u200"):
        exp = yaml.safe_load((EXP / f"{name}.yaml").read_text(encoding="utf-8"))
        p = TV.plan(full, exp, tmp_path / name)
        import hashlib
        got = [p["train_fingerprint"], hashlib.sha256(C.canonical(p["cfg"]["train"]).decode().encode()).hexdigest()]
        assert got == GOLD[name], name


@pytest.mark.parametrize("spec", [dict(SPEC_A, ema_alpha=0.3), dict(SPEC_A, deadband=0.1), {"step_max": 0.2, "rate": 0.1},
                                  {"controller": "pi", "k_i": 0.05, "k_p": 0.3, "step_max": 0.25},
                                  {"controller": "proportional", "gain": 1.0, "ema_alpha": 0.3}])
def test_v2_keys_do_not_leak_into_existing_controllers(tmp_path, spec):
    spec = dict(spec)
    if spec.get("controller") == "pi_rl":
        spec["controller"] = "pi_rl"                                  # V2 spec with a foreign key
    with pytest.raises(ValueError, match="unknown"):
        TV.apply_overrides(_full(tmp_path), "diffusion_nft", {"adaptive_reference": spec}, n_train=200)


def test_legacy_path_does_not_import_v2(tmp_path):
    import sys
    sys.modules.pop("ext.adaptive_ref_v2", None)
    full = _full(tmp_path)
    for spec in ({"delta": 0.05}, {"controller": "pi", "k_i": 0.05, "k_p": 0.3},
                 {"controller": "proportional", "gain": 1.0}):
        TV.apply_overrides(full, "diffusion_nft", {"adaptive_reference": spec}, n_train=200)
        TV.adaptive_reference_replay(TV.adaptive_reference_settings(spec, "diffusion_nft", 20), [1e-3] * 5)
    assert "ext.adaptive_ref_v2" not in sys.modules


# ---------------------------------------------------------------------------------------------------- resolution
def test_v2_resolution_and_code_record(tmp_path):
    full = _full(tmp_path)
    a = _res(SPEC_B)
    assert a == {"param": "reference_coefficient", "controller": "pi_ema_db", "init": 1.0, "lo": 0.1, "hi": 10.0,
                 "delta": 1.2e-3, "window": 10, "update_every": 1, "k_i": 0.05, "k_p": 0.3, "step_max": 0.25,
                 "ema_alpha": 0.3, "deadband": 0.25}
    assert _res(SPEC_A)["controller"] == "pi_rl" and "ema_alpha" not in _res(SPEC_A)
    o = TV.apply_overrides(full, "diffusion_nft", {"adaptive_reference": SPEC_A}, n_train=200)
    assert o["train"]["ext"]["adaptive_reference"] == _res(SPEC_A) and C.train_fingerprint(o) != GOLD["formal"]
    assert C.train_fingerprint(o) != C.train_fingerprint(
        TV.apply_overrides(full, "diffusion_nft", {"adaptive_reference": SPEC_B}, n_train=200))
    assert "adaptive_ref_v2.py" not in " ".join(TV.ext_code_record())     # the module is recorded per run, only when used


@pytest.mark.parametrize("spec,match", [
    (dict(SPEC_A, step_max=0.0), "step_max must be"),
    (dict(SPEC_A, step_max=float("nan")), "step_max must be"),
    (dict(SPEC_A, lo=2.0, c0=1.0), "lo <= c0 <= hi"),
    (dict(SPEC_A, lo=10.0), "lo < hi"),
    (dict(SPEC_A, window=21), "window must be an integer"),
    (dict(SPEC_A, update_every=0), "update_every must be an integer"),
    ({k: v for k, v in SPEC_A.items() if k != "step_max"}, r"needs \['step_max'\]"),
    ({k: v for k, v in SPEC_B.items() if k != "deadband"}, r"needs \['deadband'\]"),
    (dict(SPEC_B, ema_alpha=1.5), "ema_alpha must be in"),
    (dict(SPEC_B, deadband=-0.1), "deadband must be"),
    (dict(SPEC_A, gain=1.0), "unknown"),
    (dict(SPEC_A, rate=0.1), "unknown"),
])
def test_v2_validation_errors(tmp_path, spec, match):
    with pytest.raises(ValueError, match=match):
        TV.apply_overrides(_full(tmp_path), "diffusion_nft", {"adaptive_reference": spec}, n_train=200)


@pytest.mark.parametrize("spec", [SPEC_A, SPEC_B])
def test_v2_is_nft_only(tmp_path, spec):
    with pytest.raises(ValueError, match="diffusion_nft only"):
        TV.apply_overrides(_full(tmp_path), "ddpo", {"adaptive_reference": spec}, n_train=200)


# ---------------------------------------------------------------------------------------------------- controller sequences
@pytest.mark.parametrize("spec", [SPEC_A, SPEC_B])
def test_bounded_and_rate_limited_on_adversarial_drift(spec):
    """Spiky / alternating / huge drift: c stays in [lo, hi], |delta log c| <= step_max per update, finite."""
    a = _res(spec)
    seqs = [lambda r, c: 1e-3 * (1 + 50 * (r % 7 == 0)), lambda r, c: 1e-9 if r % 2 else 5.0,
            lambda r, c: 1e6, lambda r, c: 0.0]
    for f in seqs:
        cs, _ = _drive(a, f, 300)
        assert all(math.isfinite(x) and a["lo"] <= x <= a["hi"] for x in cs)
        for x, y in zip(cs, cs[1:]):
            assert abs(math.log(y / x)) <= a["step_max"] + 1e-12


@pytest.mark.parametrize("spec", [SPEC_A, SPEC_B])
def test_floor_is_binding_under_persistently_low_drift(spec):
    a = _res(spec)
    cs, _ = _drive(a, lambda r, c: 1e-5, 400)                     # D << delta forever: c decays to the floor, stays
    assert cs[-1] == a["lo"] and min(cs) == a["lo"] and cs[-50:] == [a["lo"]] * 50


def test_step_input_no_limit_cycle_open_loop():
    """Step in drift from 0.2 delta to 3 delta at round 100 (constant afterwards): c is monotone non-increasing before,
    monotone non-decreasing after (no sign alternation of delta log c), and ends on the rail, for both controllers."""
    for spec in (SPEC_A, SPEC_B):
        a = _res(spec)
        cs, _ = _drive(a, lambda r, c: (0.2 if r < 100 else 3.0) * a["delta"], 300)
        dl = [math.log(y / x) for x, y in zip(cs, cs[1:])]
        pre, post = dl[:99], dl[104:]                               # dl[i] uses round i+1 data; skip 5 rounds of window/EMA lag after the step
        assert all(x <= 1e-12 for x in pre)
        assert all(x >= -1e-12 for x in post) and cs[-1] == a["hi"]


def _closed_loop(spec, delay, gain=0.5, n=400):
    """Toy plant (design sanity only): steady drift delta (c*/c)^gain through a first-order lag and a `delay`-round
    transport delay; c* steps 0.5 -> 2 at round 100."""
    a = _res(spec)
    hist, d = [1.0] * (delay + 1), a["delta"]

    def f(r, c):
        nonlocal d
        hist.append(c)
        cstar = 0.5 if r < 100 else 2.0
        d = 0.7 * d + 0.3 * a["delta"] * (cstar / hist[-1 - delay]) ** gain
        return d
    cs, _ = _drive(a, f, n)
    return cs


@pytest.mark.parametrize("spec", [SPEC_A, SPEC_B])
@pytest.mark.parametrize("delay", [0, 3, 5, 10])
def test_step_input_closed_loop_settles_without_limit_cycle(spec, delay):
    cs = _closed_loop(spec, delay)
    tail = [math.log(x) for x in cs[-100:]]
    assert max(tail) - min(tail) < 0.02                             # settled: no sustained oscillation in the last 100 rounds
    sign_changes = sum(1 for i in range(len(tail) - 2) if (tail[i + 1] - tail[i]) * (tail[i + 2] - tail[i + 1]) < -1e-12)
    assert sign_changes == 0


def test_deadband_holds_c_inside_the_band_and_ema_state():
    a = _res(SPEC_B)
    cs, infos = _drive(a, lambda r, c: a["delta"] * 1.2, 50)        # |e| = 0.2 < deadband 0.25: nothing moves
    assert cs == [1.0] * 50 and all(i["error_eff"] == 0.0 for i in infos)
    assert infos[0]["signal"] == pytest.approx(1.2 * a["delta"]) and infos[-1]["signal"] == pytest.approx(1.2 * a["delta"])
    # EMA recursion, updated every round even between held updates (update_every 3)
    a3 = _res(dict(SPEC_B, update_every=3))
    st, c = V2.new_state(), 1.0
    for r, d in enumerate([1e-3, 2e-3, 4e-3, 1e-3], start=1):
        c, st, info = V2.step(a3, c, d, d, st, r)
    ema = 1e-3
    for d in (2e-3, 4e-3, 1e-3):
        ema = 0.3 * d + 0.7 * ema
    assert st["ema_D"] == pytest.approx(ema) and st["updates"] == 1 and st["last_update_round"] == 3


def test_pi_rl_equals_legacy_pi_when_no_limit_binds():
    """With a huge step_max and the same floor/box window, pi_rl is the legacy `pi` law (guards the shared maths)."""
    a2 = _res(dict(SPEC_A, step_max=1e6, lo=0.01))
    a1 = _res({"controller": "pi", "k_i": 0.05, "k_p": 0.3, "delta": 1.2e-3, "window": 10, "c0": 1.0, "lo": 0.01,
               "hi": 10.0})
    ds = [1.2e-3 * (0.3 + 0.1 * (r % 17)) for r in range(120)]
    r1, r2 = TV.adaptive_reference_replay(a1, ds), TV.adaptive_reference_replay(a2, ds)
    assert [x["c_next"] for x in r1] == pytest.approx([x["c_next"] for x in r2], rel=1e-12)


# ---------------------------------------------------------------------------------------------------- trainer (GCCA tree)
@needs_gcca
@pytest.mark.parametrize("name", ["pi_rl", "pi_ema_db"])
def test_trainer_follows_the_v2_controller_and_resumes(tmp_path, monkeypatch, name):
    """Logged c / signal / error = replay of the run's own reference_deviation column; checkpoint holds the EMA state;
    a state_dict round trip restores it; the run records the V2 module in its code record."""
    import reward as RW
    import train as T
    (tmp_path / "cache").mkdir()
    cfg, pol = H.formal_tree(tmp_path / "cache", monkeypatch, tmp_path / "t")
    spec = dict(SPEC_A if name == "pi_rl" else SPEC_B, delta=2e-7, c0=0.5, lo=0.05, window=3, step_max=0.25)
    c = dict(TV.apply_overrides(cfg, "diffusion_nft", {"adaptive_reference": spec, "rounds": 7,
                                                       "prompt_order": "repeat"}),
             _run_dir=str(tmp_path / "t" / "ext" / "V" / "run"))
    tr = TV.ExtTrainer(c, "diffusion_nft", pol, RW.MockReward())
    assert tr.ar_ext and tr.LOG_FIELDS[-2:] == TV.AR_FIELDS and tr.dual == 0.5
    assert "ema_D" in tr.dual_ctl and "ext/adaptive_ref_v2.py" in " ".join(tr._code_record()).replace("\\", "/")
    tr.guards["refdev"] = [1e-7, 3e-7, 5e-7]
    out = tr.controller_step(1, tr.dual)
    nxt, st, info = V2.step(c["train"]["ext"]["adaptive_reference"], 0.5, 5e-7, 3e-7, V2.new_state(), 1)
    assert out["dual_next"] == nxt and out["dual_D"] == info["signal"] and out["dual_error"] == info["error"]
    sd = tr.state_dict()
    assert sd["ext_state"]["dual_ctl"] == st
    tr2 = TV.ExtTrainer(c, "diffusion_nft", pol, RW.MockReward())
    tr2.load_state_dict(sd)
    assert tr2.dual_ctl == st and tr2.dual == nxt
    legacy = dict(TV.apply_overrides(cfg, "diffusion_nft", {"adaptive_reference": {"delta": 0.05}}),
                  _run_dir=str(tmp_path / "t" / "ext" / "L" / "run"))
    assert "adaptive_ref_v2.py" not in " ".join(TV.ExtTrainer(legacy, "diffusion_nft", pol, RW.MockReward())._code_record())


# ---------------------------------------------------------------------------------------------------- YAML load
def _yamls():
    # wave 26j Part B: the four s43/s44 files moved from ext/gated/ to ext/experiments/ (still counted here); its two
    # P2X_AR2_rep_gate_* collect items are not training YAMLs and are tested in test_w26j_rep_gates.py
    return sorted(f for f in EXP.glob("P2X_AR2_*.yaml") if not f.stem.startswith("P2X_AR2_rep_gate_")) + sorted(
        GATED.glob("P2X_AR2_*.yaml"))


def test_yaml_load_and_ids():
    files = _yamls()
    assert len(files) == 11
    ids = [yaml.safe_load(f.read_text(encoding="utf-8"))["id"] for f in files]
    assert ids == [f.stem for f in files] and len(set(ids)) == 11
    existing = [f.stem for f in EXP.glob("*.yaml") if not f.stem.startswith("P2X_AR2_")]
    import re
    for i in ids:
        assert len(i) <= 48 and re.fullmatch(r"[A-Za-z0-9_]+", i) and not re.search(r"_r[2-9]$", i)
        assert not any(e.startswith(i) or i.startswith(e) for e in existing), i
        assert not any(o != i and (o.startswith(i) or i.startswith(o)) for o in ids), i


W26G_PRIORITY = {"P2X_AR2_smoke": 160, "P2X_AR2_pirl_d12_s42": 161, "P2X_AR2_piemadb_d12_s42": 162,
                 "P2X_AR2_ctl_c3_s42_u200": 163, "P2X_AR2_ctl_pi_d12_s42": 164, "P2X_AR2_ctl_dual_d12_s42": 165,
                 "P2X_AR2_ctl_prop_d12_s42": 166}
W26J_PRIORITY = {"P2X_AR2_pirl_d12_s43": 216, "P2X_AR2_pirl_d12_s44": 217, "P2X_AR2_piemadb_d12_s43": 218,
                 "P2X_AR2_piemadb_d12_s44": 219}                  # wave 26j Part B: released by the AR2 gate items


def test_yaml_resolve_and_plan(tmp_path):
    full = _full(tmp_path)
    for f in _yamls():
        exp = yaml.safe_load(f.read_text(encoding="utf-8"))
        ctl = exp["controller"]
        assert ctl["lane"] == 1 and isinstance(ctl["after"], list)
        assert ctl["priority"] == {**W26G_PRIORITY, **W26J_PRIORITY}.get(exp["id"], 150)    # deployed 26g / gated 26j
        if exp["id"].endswith("smoke"):
            assert [v["name"] for v in exp["variants"]] == ["nft_ar2_pirl", "nft_ar2_piemadb"]
            for v in exp["variants"]:
                o = TV.apply_overrides(full, v["method"], v["overrides"], n_train=200)
                assert o["train"]["ext"]["adaptive_reference"]["controller"] in V2.CONTROLLERS
            continue
        p = TV.plan(full, exp, tmp_path / exp["id"])
        assert p["cfg"]["train"]["rounds"] == 200
        if "smoke" not in exp["id"] and exp["id"].startswith(("P2X_AR2_pirl", "P2X_AR2_piemadb")):
            assert "P2X_AR2_smoke" in ctl["after"]
            assert p["cfg"]["train"]["ext"]["adaptive_reference"]["controller"] in V2.CONTROLLERS
            assert p["cfg"]["train"]["ext"]["adaptive_reference"]["lo"] == 0.1
    # legacy controls are the 25l recipe unchanged (same adaptive_reference mapping as the lane-0/lane-1 originals)
    for name, orig in (("pi", "P2_AR_WS2_pi_d12_s43"), ("dual", "P2_AR_dual_d12_s42"), ("prop", "P2_AR_prop_d12_s42")):
        a = yaml.safe_load((EXP / f"P2X_AR2_ctl_{name}_d12_s42.yaml").read_text(encoding="utf-8"))["overrides"]
        b = yaml.safe_load((EXP / f"{orig}.yaml").read_text(encoding="utf-8"))["overrides"]
        assert a["adaptive_reference"] == b["adaptive_reference"] and "seed" not in a
    c3 = yaml.safe_load((EXP / "P2X_AR2_ctl_c3_s42_u200.yaml").read_text(encoding="utf-8"))["overrides"]
    assert c3 == {"nft.reference_coefficient": 3.0}


# ---------------------------------------------------------------------------------------------------- gate script
def _fake_run(d: Path, cs, drifts, delta, m3_shift, n=4, signal=None):
    import csv
    d.mkdir(parents=True)
    signal = drifts if signal is None else signal          # dual_D = the controller's own signal (may differ)
    with open(d / "training_log.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["round", "reference_coefficient_used", "reference_deviation", "dual_D"])
        for i, (c, x, s) in enumerate(zip(cs, drifts, signal), 1):
            w.writerow([i, c, x * delta, s * delta])
    with open(d / "val_m3.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["round", "sample_id", "m3"])
        for i in range(n):
            w.writerow([200, f"s{i}", -1.0 + m3_shift])


def test_gate_script_pass_and_each_failure(tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("gate", Path(TV.__file__).resolve().parent / "analysis" / "p2x_ar2_gate.py")
    G = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(G)
    kw = dict(delta=1e-3, lo=0.1, hi=10.0, step_max=0.25)
    good_c = [1.0 * math.exp(0.01 * math.sin(i / 7)) for i in range(200)]
    good_d = [1.5] * 200
    pi_d = [7.5] * 200
    _fake_run(tmp_path / "pi", good_c, pi_d, 1e-3, 0.0)
    _fake_run(tmp_path / "c1", [1.0] * 200, [0.0] * 200, 1e-3, 0.0)
    _fake_run(tmp_path / "ok", good_c, good_d, 1e-3, -0.01)
    r = G.gate(tmp_path / "ok", tmp_path / "pi", tmp_path / "c1", **kw)
    assert r["deploy_s43_s44"] and all(r[k]["pass"] for k in ("G1_c_stability", "G2_drift_tracking", "G3_m3_non_inferior_to_c1"))
    rail = [10.0] * 100 + good_c[:100]                                    # G1: on the upper rail
    _fake_run(tmp_path / "rail", rail, good_d, 1e-3, 0.0)
    assert not G.gate(tmp_path / "rail", tmp_path / "pi", tmp_path / "c1", **kw)["G1_c_stability"]["pass"]
    osc = good_c[:100] + [0.5 if i % 2 else 1.0 for i in range(100)]      # G1: late chatter (and step > step_max)
    _fake_run(tmp_path / "osc", osc, good_d, 1e-3, 0.0)
    assert not G.gate(tmp_path / "osc", tmp_path / "pi", tmp_path / "c1", **kw)["G1_c_stability"]["pass"]
    _fake_run(tmp_path / "drift", good_c, [1.5] * 100 + [6.0] * 100, 1e-3, 0.0)   # G2: drift above the ceiling
    assert not G.gate(tmp_path / "drift", tmp_path / "pi", tmp_path / "c1", **kw)["G2_drift_tracking"]["pass"]
    _fake_run(tmp_path / "m3", good_c, good_d, 1e-3, -0.2)                # G3: M3 below c=1 by more than the margin
    r = G.gate(tmp_path / "m3", tmp_path / "pi", tmp_path / "c1", **kw)
    assert not r["G3_m3_non_inferior_to_c1"]["pass"] and not r["deploy_s43_s44"]


def test_gate_amendment_a1(tmp_path):
    """A1: G2 uses the 10-round box mean of the logged reference_deviation for every run (never dual_D);
    G1 counts c >= 0.999 * hi as on the upper rail."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("gate", Path(TV.__file__).resolve().parent / "analysis" / "p2x_ar2_gate.py")
    G = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(G)
    kw = dict(delta=1e-3, lo=0.1, hi=10.0, step_max=0.25)
    good_c = [1.0 * math.exp(0.01 * math.sin(i / 7)) for i in range(200)]
    _fake_run(tmp_path / "pi", good_c, [7.5] * 200, 1e-3, 0.0)
    _fake_run(tmp_path / "c1", [1.0] * 200, [0.0] * 200, 1e-3, 0.0)
    # a smooth EMA signal (dual_D) that hides a raw drift spike above the ceiling must still fail G2
    raw = [1.5] * 120 + [60.0] + [1.5] * 79                 # one spike: box mean 1.5 + 58.5 / 10 = 7.35 > 5
    _fake_run(tmp_path / "ema", good_c, raw, 1e-3, 0.0, signal=[1.5] * 200)
    g2 = G.gate(tmp_path / "ema", tmp_path / "pi", tmp_path / "c1", **kw)["G2_drift_tracking"]
    assert not g2["pass"] and abs(g2["arm_max_drift_ratio"] - 7.35) < 1e-9
    _, box = G.c_and_drift(tmp_path / "ema", 1e-3)
    assert box[0] == 1.5 and abs(box[120] - 7.35) < 1e-9 and abs(box[130] - 1.5) < 1e-9
    # rail: 0.9995 * hi counts as on the rail (it did not under the pre-amendment 1 - 1e-9 tolerance)
    near = [9.995] * 20 + good_c[20:]
    _fake_run(tmp_path / "near", near, [1.5] * 200, 1e-3, 0.0)
    g1 = G.gate(tmp_path / "near", tmp_path / "pi", tmp_path / "c1", **kw)["G1_c_stability"]
    assert g1["frac_on_hi"] == 20 / 200 and not g1["pass"]
