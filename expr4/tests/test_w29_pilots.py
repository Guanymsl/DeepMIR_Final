"""Wave 29 method pilots (phase3/docs/W29_PILOT_PREREG.md): the spectral_constraint override (control / lagrangian /
foa) in ext/train_variant.py + ext/w29.py, the paired Base anchor, the gate statistics / requires_pass chain, the probe
helpers and the wave-29 YAMLs. CPU only, synthetic data / fake policy. NOT results."""
import copy
import json
import math
import re
from pathlib import Path

import numpy as np
import pytest
import yaml

import common as C
import test_ext_train_helpers as H

from ext import run_ext as R  # noqa: E402
from ext import w29 as W  # noqa: E402

HERE = Path(__file__).resolve().parent
EXP = HERE.parent / "ext" / "experiments"
SEEDS = (42, 43, 44)
FORBIDDEN = ("bach" + "elor1", "icc" + "id", "/shared/", "/home/", "c:" + "/users", "app" + "data")   # split on purpose
HEADER = "# wave 29 (phase3/docs/W29_PILOT_PREREG.md)"
NEW = sorted(p.stem for p in EXP.glob("*.yaml") if p.read_text(encoding="utf-8").startswith(HEADER))
# the wave-32 supplement (W29_PILOT_PREREG_AMENDMENT_2.md) reuses the wave-29 types; tests/test_w32_supplement.py checks it
SUPP = {p.stem for p in EXP.glob("W32_*.yaml")
        if p.read_text(encoding="utf-8").startswith("# wave 32 (phase3/docs/W29_PILOT_PREREG_AMENDMENT_2.md)")}
# wave 33b (E2b) trains the wave-29 control recipe with another reward head; tests/test_reward_head.py checks it
SUPP |= {p.stem for p in EXP.glob("W33_E2B_*.yaml")
         if p.read_text(encoding="utf-8").startswith("# wave 33b (phase3/docs/W33_MECHANISM_PREREG.md, E2b section)")}
ARMS = ("CTL", "FOA", "LAG")
# rev 1b: the chain root waits for these existing core items (built from the 12:22Z live snapshot by the wave-29 build
# tool: every core item the replay showed delayed, or its surely-ending ancestors, reduced to the maximal elements)
BARRIER = ["CARD_STATS", "FIGS_P3E", "P3E_MATCHED", "W28B_STATS_ALG"]
needs_tree = pytest.mark.skipif(not H.READY, reason="GCCA project (gcca_experiment) not found; set GCCA_ROOT")


def load(i):
    return R.load_experiment(i)


# ---------------------------------------------------------------------------------------------------- YAMLs
def test_wave29_yamls_well_formed():
    assert len(NEW) == 30
    stems = {p.stem for p in EXP.glob("*.yaml")}
    order = json.loads((EXP / "ORDER.json").read_text(encoding="utf-8"))
    old = (stems - set(NEW)) | {x["exp_prefix"] for x in order["items"]}
    for i in NEW:
        e = load(i)
        assert e["id"] == i and i.startswith("W29_") and re.fullmatch(r"[A-Za-z0-9_]+", i) and len(i) <= 48
        assert not [o for o in old | (set(NEW) - {i}) if o.startswith(i) or i.startswith(o)], i
        c = e["controller"]                                 # rev 1b: everything on lane 1 (ws2), after every
        assert c["lane"] == 1 and 997 <= c["priority"] <= 999, i                # existing lane-1 item (live max 996)
        assert c["mem_gb"] <= 50 and c["cpus"] <= 16 and 10 <= c["minutes"] <= 1200, i
        assert all(isinstance(c[k], int) and not isinstance(c[k], bool) for k in ("lane", "priority", "minutes",
                                                                                   "mem_gb", "cpus"))
        if e["type"] in ("train_variant", "gen_eval"):
            assert c.get("ws2_shared_clap") is True, i
        assert c["minutes"] >= 2 * e.get("minutes_estimate", 0) or c["minutes"] >= e.get("minutes_estimate", 0) + 20, i
        R.handler(e["type"])
        txt = (EXP / f"{i}.yaml").read_text(encoding="utf-8").lower()
        assert not any(w in txt for w in FORBIDDEN), i
    assert {load(i)["type"] for i in NEW} == {"train_variant", "w29_base_features", "gen_eval", "w29_gate", "w29_probe"}


def _chain():
    pos = {}
    for i in NEW:
        m = re.search(r"chain position (\d+) of (\d+)", (EXP / f"{i}.yaml").read_text(encoding="utf-8").splitlines()[0])
        assert m and int(m.group(2)) == len(NEW), i
        pos[int(m.group(1))] = i
    assert sorted(pos) == list(range(1, len(NEW) + 1))
    return [pos[k] for k in sorted(pos)]


def test_wave29_is_one_chain_behind_the_core_barrier():
    """Rev 1b: one strict chain (item n waits for item n - 1 and only for earlier wave-29 items), so at most one wave-29
    job is attempted at any time; the root waits for the existing core items of BARRIER only (no filler, no wave 29)."""
    chain = _chain()
    root = load(chain[0])
    assert chain[0] == "W29_CTL_s42" and root["controller"]["after_ended"] == BARRIER
    for b in BARRIER:
        x = yaml.safe_load((EXP / f"{b}.yaml").read_text(encoding="utf-8"))
        assert x["controller"]["priority"] < 900 and not b.startswith("W29_"), b       # core, existing
    for n, i in enumerate(chain[1:], start=1):
        ae = load(i)["controller"]["after_ended"]
        assert ae[0] == chain[n - 1] and set(ae) <= set(chain[:n]), i
    assert chain.index("W29_PROBE") == chain.index("W29_GATE_ANY_s42") + 1           # probe after the s42 gates
    assert max(chain.index(f"W29_{a}_s42") for a in ARMS) < min(chain.index(x) for x in chain if x.endswith(("_s43",
                                                                                                            "_s44")))


def test_wave29_dependencies_and_requires_pass():
    """No fallible `after`; after_ended only on wave-29 items (the root also on BARRIER); every requires_pass item is
    waited for (after_ended); no existing item depends on wave 29; the replication items require the s42 gates."""
    new = set(NEW)
    for i in NEW:
        e = load(i)
        c = e["controller"]
        assert set(c["after"]) <= {"XS_smoke_train", "X00_devset"}, i
        assert set(c.get("after_ended", [])) <= new | (set(BARRIER) if i == "W29_CTL_s42" else set()), i
        assert set(e.get("requires_pass", [])) <= set(c.get("after_ended", [])), i
    for p in EXP.glob("*.yaml"):
        if p.stem in new:
            continue
        c = (yaml.safe_load(p.read_text(encoding="utf-8")) or {}).get("controller") or {}
        assert not (set(c.get("after") or []) | set(c.get("after_ended") or [])) & new, p.stem
    for s in (43, 44):
        assert load(f"W29_CTL_s{s}")["requires_pass"] == ["W29_GATE_ANY_s42"]
        assert load(f"W29_FOA_s{s}")["requires_pass"] == ["W29_GATE_FOA_s42"]
        assert load(f"W29_LAG_s{s}")["requires_pass"] == ["W29_GATE_LAG_s42", f"W29_BASEF_s{s}"]
        assert load(f"W29_BASEF_s{s}")["requires_pass"] == ["W29_GATE_LAG_s42"]
        for a in ARMS:
            assert load(f"W29_EV_{a}_s{s}")["requires_pass"] == [f"W29_{a}_s{s}"]
    assert load("W29_LAG_s42")["requires_pass"] == ["W29_BASEF_s42"]
    assert "requires_pass" not in load("W29_CTL_s42") and "requires_pass" not in load("W29_FOA_s42")
    assert load("W29_GATE_ANY_s42")["any_of"] == ["W29_GATE_LAG_s42", "W29_GATE_FOA_s42"]
    for i in NEW:                                            # D100 only, never test100 (gen_eval = the dev set)
        e = load(i)
        assert "test_refs_dir" not in e and "TEST" not in i, i
        if e["type"] == "gen_eval":
            assert e["dev_n"] == 100 and e["gpu_contains"] == "5070"


def test_gate_yaml_criteria_are_the_preregistered_ones():
    for i in NEW:
        e = load(i)
        if e["type"] == "w29_gate" and e["arm"] != "ANY":
            assert e["criteria"] == W.CRITERIA, i
            s = e["seed"]
            arm = {"A": "LAG", "B": "FOA"}[e["arm"]]
            assert e["method"] == {"train": f"W29_{arm}_s{s}", "eval": f"W29_EV_{arm}_s{s}", "spec": f"ext:W29_{arm}_s{s}:r200"}
            assert e["control"]["train"] == f"W29_CTL_s{s}" and e["base"] == {"eval": "W29_EV_BASE", "spec": "base"}
            ae = set(e["controller"]["after_ended"])
            assert {e["method"]["train"], e["method"]["eval"], e["control"]["train"], e["control"]["eval"],
                    "W29_EV_BASE"} <= ae


def _strip_arm(e):
    d = copy.deepcopy(e)
    for k in ("id", "question", "requires_pass"):
        d.pop(k, None)
    d["overrides"].pop("spectral_constraint")
    for k in ("after_ended", "priority"):
        d["controller"].pop(k, None)
    return d


def test_pilots_differ_from_their_control_only_in_the_intended_column(tmp_path):
    """Per seed: the CTL / FOA / LAG YAMLs are identical except id / question / spectral_constraint / requires_pass /
    after_ended / priority, and the resolved train sections differ only in train.ext.spectral_constraint."""
    from ext import train_variant as TV
    full = C.load_config(root=tmp_path)
    for s in SEEDS:
        docs = {a: load(f"W29_{a}_s{s}") for a in ARMS}
        assert _strip_arm(docs["CTL"]) == _strip_arm(docs["FOA"]) == _strip_arm(docs["LAG"])
        res = {a: TV.apply_overrides(full, "diffusion_nft", docs[a]["overrides"], n_train=200) for a in ARMS}
        modes = {a: res[a]["train"]["ext"]["spectral_constraint"]["mode"] for a in ARMS}
        assert modes == {"CTL": "control", "FOA": "foa", "LAG": "lagrangian"}
        stripped = []
        for a in ARMS:
            t = copy.deepcopy(res[a]["train"])
            t["ext"].pop("spectral_constraint")
            stripped.append(t)
        assert stripped[0] == stripped[1] == stripped[2]
        plain = {k: v for k, v in docs["CTL"]["overrides"].items() if k != "spectral_constraint"}
        t0 = TV.apply_overrides(full, "diffusion_nft", plain, n_train=200)["train"]
        assert t0["diffusion_nft"]["reference_coefficient"] == 0.3 == stripped[0]["diffusion_nft"]["reference_coefficient"]
        exp_changed = sorted(set(t0["ext"]["changed"]) | {"spectral_constraint"})
        assert stripped[0]["ext"].pop("changed") == exp_changed
        t0 = copy.deepcopy(t0)
        t0["ext"].pop("changed")
        assert stripped[0] == t0                                # = the plain recipe apart from the hook column
        assert res["LAG"]["train"]["ext"]["spectral_constraint"]["anchor"] == {"item": f"W29_BASEF_s{s}"}


def test_spectral_constraint_validation():
    ok = {"nft.reference_coefficient": 0.3}
    W.sc_settings({"mode": "control"}, "diffusion_nft", dict(ok, spectral_constraint={}))
    for bad, method, extra in (({"mode": "control"}, "ddpo", {}),
                               ({"mode": "nope"}, "diffusion_nft", {}),
                               ({"mode": "control", "eta": 1.0}, "diffusion_nft", {}),
                               ({"mode": "foa", "feature": "rolloff85_hz"}, "diffusion_nft", {}),
                               ({"mode": "control"}, "diffusion_nft", {"ema": {"decay": 0.99}}),
                               ({"mode": "control"}, "diffusion_nft", {"reward_correction": {}}),
                               ({"mode": "lagrangian", "eta": 0.5, "epsilon": 0.05}, "diffusion_nft", {}),
                               ({"mode": "lagrangian", "eta": -1, "epsilon": 0.05, "anchor": {"item": "X"}},
                                "diffusion_nft", {}),
                               ({"mode": "lagrangian", "eta": 0.5, "epsilon": 0.05, "anchor": {"item": "a/b"}},
                                "diffusion_nft", {})):
        with pytest.raises(ValueError):
            W.sc_settings(bad, method, dict(ok, spectral_constraint=bad, **extra))


# ---------------------------------------------------------------------------------------------------- lambda / FOA
def test_dual_step_rules():
    assert W.dual_step(0.0, 0.0, 0.5, 0.05, 100.0) == (0.0, False)           # inside the constraint: stays at 0
    lam, stop = W.dual_step(0.0, -0.25, 0.5, 0.05, 100.0)
    assert lam == pytest.approx(0.5 * 0.2) and not stop                     # violation -0.2 -> +eta * 0.2
    assert W.dual_step(0.2, 0.5, 0.5, 0.05, 100.0) == (0.0, False)          # 0.2 - 0.275 < 0: projected to 0
    assert W.dual_step(1.0, 0.5, 0.5, 0.05, 100.0)[0] == pytest.approx(0.725)   # slack: lambda decreases
    assert W.dual_step(2.0, float("nan"), 0.5, 0.05, 100.0) == (2.0, False)  # NaN g holds lambda
    assert W.dual_step(99.99, -1.0, 0.5, 0.05, 100.0)[1]                    # > lambda_max: stop


def test_lambda_dynamics_on_a_synthetic_batch_reach_the_constraint():
    """Integral control on a synthetic linear response: the paired displacement g of the policy drifts darker by
    -0.004 per round (the observed NFT darkening) and lambda pushes back by +kappa * lambda (centroid credited in the
    shaped reward). The dual update holds g near -epsilon; with lambda = 0 (control) g reaches -0.8."""
    rng = np.random.default_rng(0)
    eta, eps, kappa = 0.5, 0.05, 0.02
    lam, drift, gs = 0.0, 0.0, []
    for r in range(200):
        drift += -0.004 + kappa * lam
        g = drift + rng.normal(0, 0.02)
        fb = rng.uniform(1200, 2200, 4)
        f = fb * (1 + g + rng.normal(0, 0.01, 4))
        out = W.lagrangian_reward(rng.normal(0, 0.3, 4), f, fb, lam)
        lam, stop = W.dual_step(lam, out["g"], eta, eps, 100.0)
        assert not stop
        gs.append(out["g"])
    assert np.mean(gs[-50:]) > -2.5 * eps and lam > 0
    assert abs(np.mean(gs[-50:]) + eps) < 0.05


def test_lagrangian_reward_shaping_and_nan():
    R = np.array([0.1, -0.2, 0.3, 0.0])
    fb = np.array([1000.0, 1100.0, 900.0, 1000.0])
    f = np.array([900.0, float("nan"), 800.0, 1000.0])
    out = W.lagrangian_reward(R, f, fb, 2.0)
    fin = [0, 2, 3]
    assert out["g"] == pytest.approx(f[fin].sum() / fb[fin].sum() - 1)
    fill = np.nanmean(f)
    want = R + 2.0 * np.where(np.isfinite(f), f, fill) / fb.mean()
    assert np.allclose(out["reward_used"], want, atol=1e-12) and out["nan"] == 1
    assert np.allclose(W.lagrangian_reward(R, f, fb, 0.0)["reward_used"], R)   # lambda 0 = raw M3


def test_foa_orthogonality_by_construction():
    from algorithms import group_advantages
    rng = np.random.default_rng(1)
    for _ in range(500):
        R = rng.normal(0, 0.4, 4)
        f = rng.uniform(500, 3000, 4)
        R = R + rng.normal(0, 1e-3) * (f - f.mean())
        out = W.foa_residualize(R, f)
        u = out["reward_used"]
        fc = f - f.mean()
        assert out["skipped"] == 0 and 0 <= out["removed"] <= 1 + 1e-12
        assert abs(float(fc @ (u - u.mean()))) < 1e-9 * max(1.0, float(np.abs(fc).max()) * float(np.abs(u).max()))
        a = group_advantages(u, 1e-8)[0].double().numpy()
        assert abs(float(fc @ a)) / (np.linalg.norm(fc) * max(np.linalg.norm(a), 1e-12)) < 1e-5
        again = W.foa_residualize(u, f)                                       # a projection: idempotent
        assert abs(again["beta"]) < 1e-9 and np.allclose(again["reward_used"], u, atol=1e-12)


def test_foa_skip_and_null_signal_removal():
    R = np.array([0.1, 0.2, 0.3, 0.4])
    for f in (np.array([1.0, 1.0, 1.0, 1.0]), np.array([1.0, float("nan"), 2.0, 3.0])):
        out = W.foa_residualize(R, f)
        assert out["skipped"] == 1 and np.array_equal(out["reward_used"], R)
    rng = np.random.default_rng(2)                          # independent R, f: E[removed] = 1 / (G - 1) = 1 / 3 (G = 4)
    rem = [W.foa_residualize(rng.normal(size=4), rng.normal(size=4))["removed"] for _ in range(20000)]
    assert abs(np.mean(rem) - 1 / 3) < 0.01


def test_sc_step_control_changes_nothing():
    R = np.array([0.3, -0.1, 0.2, 0.0])
    f = np.array([1500.0, 1200.0, 900.0, 1800.0])
    out = W.sc_step({"mode": "control", "feature": "centroid_hz"}, R, f, None)
    assert np.array_equal(out["reward_used"], R) and out["lambda_next"] is None and not out["stop"]
    assert set(out["log"]) == {"sc_mode", "sc_centroid_hz", "sc_nan", "sc_reward_used"}


def test_log_checks_detect_tampering():
    tc = {"advantage": {"eps": 1e-8}}
    from algorithms import group_advantages
    rng = np.random.default_rng(3)
    sc = W.sc_settings({"mode": "lagrangian", "eta": 0.5, "epsilon": 0.05, "anchor": {"item": "B"}}, "diffusion_nft",
                       {"spectral_constraint": {}})
    lam, rows = 0.0, []
    for r in range(1, 6):
        R = rng.normal(0, 0.3, 4)
        fb = rng.uniform(1000, 2000, 4)
        f = fb * (1 - 0.02 * r if r > 1 else 1.0)
        st = W.sc_step(sc, R, f, lam, fb)
        a = group_advantages(st["reward_used"], 1e-8)[0].tolist()
        row = {"round": str(r), "raw_rewards": C._cell([float(v) for v in R]), "advantage_values": C._cell(a)}
        row.update({k: C._cell(v) for k, v in st["log"].items()})
        rows.append(row)
        lam = st["lambda_next"]
    assert W.log_checks(rows, sc, tc) == {"columns_consistent": True, "lambda_chain": True, "anchor_round1": True}
    bad = copy.deepcopy(rows)
    bad[2]["sc_lambda_used"] = "0.123"
    assert not all(W.log_checks(bad, sc, tc).values())
    assert float(rows[4]["sc_lambda_used"]) > 0                              # round 5: lambda active
    bad = copy.deepcopy(rows)
    bad[4]["sc_reward_used"] = bad[4]["raw_rewards"]                       # the shaping silently dropped
    assert not W.log_checks(bad, sc, tc)["columns_consistent"]
    bad = copy.deepcopy(rows)
    bad[3]["sc_lambda_next"] = "5.0"                                       # a wrong dual step
    assert not all(W.log_checks(bad, sc, tc).values())


# ---------------------------------------------------------------------------------------------------- gate statistics
def _arms(n=100, seed=0, x_dark=0.0, x_loud=0.0, x_m3=0.5, c_m3=0.5, c_dark=-450.0):
    rng = np.random.default_rng(seed)
    base = {"m3": rng.normal(-0.8, 0.3, n), "centroid_hz": rng.uniform(900, 2600, n), "hf4k_ratio": rng.uniform(.01, .05, n),
            "rolloff85_hz": rng.uniform(2000, 5000, n), "clap": rng.normal(.25, .05, n), "kl_passt": rng.normal(1.7, .2, n),
            "ce": rng.normal(6, .5, n), "cu": rng.normal(7, .5, n), "pc": rng.normal(4, .5, n), "pq": rng.normal(7, .5, n),
            "lufs": rng.normal(-16, 2, n), "crest_db": rng.normal(14, 1.5, n), "fade5": rng.uniform(.6, 1.2, n),
            "div": rng.uniform(.05, .2, n)}

    def arm(dm3, dcent, loud):
        a = {k: v + rng.normal(0, 0.01 * (abs(np.mean(v)) + 1e-3), n) for k, v in base.items()}
        a["m3"] = base["m3"] + dm3 + rng.normal(0, .05, n)
        a["centroid_hz"] = base["centroid_hz"] + dcent + rng.normal(0, 30, n)
        a["lufs"] = base["lufs"] + loud + rng.normal(0, .1, n)
        return a
    return {"b": base, "c": arm(c_m3, c_dark, 0.3), "x": arm(x_m3, x_dark, 0.3 + x_loud)}


def test_gate_statistics_primary_noninf_and_flags():
    crit = dict(W.CRITERIA, bootstrap_n=300)
    good = W.gate_statistics(_arms(x_dark=-50.0), None, crit, 1)            # X darkens 50 Hz vs control 450 Hz
    assert good["primary_pass"] and good["point"]["improvement"] > 0.8
    assert good["noninf"]["kl_passt"] and good["noninf"]["audiobox_cu"] and good["noninf"]["audiobox_pc"]
    assert not good["noninf"]["fad"]                                         # no FAD context: never a pass
    assert good["n_flags"] == 0 and not good["h_disp_supported"]
    same = W.gate_statistics(_arms(x_dark=-450.0), None, crit, 1)           # X = control: no improvement
    assert not same["primary_pass"] and not same["primary"]["improvement_ge_30pct"]
    loud = W.gate_statistics(_arms(x_dark=-50.0, x_loud=2.0), None, crit, 1)
    assert loud["flags"]["lufs"] and loud["h_disp"]["lufs"]["supported"]
    weak = W.gate_statistics(_arms(x_dark=-10.0, x_m3=0.05), None, crit, 1)
    assert "stop_dm3_below_0.1" in weak["stops"]
    ok, why = W.gate_verdict(good, crit, [])
    assert not ok and why == ["noninf_fad"]
    ok, why = W.gate_verdict(good, crit, ["method_training_FAIL_stop_rule"])
    assert not ok and why[0] == "method_training_FAIL_stop_rule"


def test_gate_statistics_fad_bootstrap():
    import eval as EV
    rng = np.random.default_rng(5)
    n, d = 100, 6
    T = _arms(n=n, x_dark=-40.0)
    ref = [rng.normal(0, 1, (10, d)) for _ in range(n)]
    gx = [r + rng.normal(0, .3, (10, d)) for r in ref]
    gc = [r + rng.normal(0.4, .3, (10, d)) for r in ref]                    # the control drifts: X has the lower FAD
    fad = {"x": EV.ClipStats(gx), "c": EV.ClipStats(gc), "ref": EV.ClipStats(ref), "clips_x": [[j] for j in range(n)],
           "clips_c": [[j] for j in range(n)], "fd": EV.frechet_distance}
    st = W.gate_statistics(T, fad, dict(W.CRITERIA, bootstrap_n=200), 3)
    want = EV.frechet_distance(*fad["x"].stats(), *fad["ref"].stats()) - EV.frechet_distance(*fad["c"].stats(),
                                                                                           *fad["ref"].stats())
    assert st["point"]["d_fad"] == pytest.approx(want) and want < 0 and st["noninf"]["fad"]
    assert st["lower"]["d_fad"] <= st["point"]["d_fad"] <= st["upper"]["d_fad"]


def test_interp_matched():
    traj = [(0.1, 7.0), (0.3, 7.5), (0.5, 8.5)]
    assert W.interp_matched(0.4, traj)["fad_c_matched"] == pytest.approx(8.0)
    assert W.interp_matched(0.05, traj)["note"].startswith("below")
    assert W.interp_matched(0.9, traj)["fad_c_matched"] == 8.5


def _status(root, i, state, **kw):
    C.write_json(Path(root) / "ext" / i / "STATUS.json", {"state": state, **kw})


def test_any_gate_and_requires_pass_chain(tmp_path):
    from algorithms import NonRetryableError
    from ext import train_variant as TV
    cfg = C.with_root(C.load_config(root=tmp_path), tmp_path)
    e = load("W29_GATE_ANY_s42")
    for lag, foa, want in (("FAIL", "FAIL", 0), ("PASS", "FAIL", 1), ("FAIL", "PASS", 1)):
        _status(tmp_path, "W29_GATE_LAG_s42", lag)
        _status(tmp_path, "W29_GATE_FOA_s42", foa)
        out = W.run_gate(cfg, e, tmp_path / "ext" / "W29_GATE_ANY_s42")
        assert out["counts"]["gate_pass"] == want and bool(out["failed"]) == (want == 0)
    _status(tmp_path, "W29_GATE_ANY_s42", "FAIL")
    with pytest.raises(NonRetryableError):
        R.check_requires(tmp_path, load("W29_CTL_s43"))
    _status(tmp_path, "W29_GATE_ANY_s42", "PASS", mock_rm=True)              # a plumbing PASS never opens a gate
    with pytest.raises(NonRetryableError):
        R.check_requires(tmp_path, load("W29_CTL_s43"))
    _status(tmp_path, "W29_GATE_ANY_s42", "PASS")
    R.check_requires(tmp_path, load("W29_CTL_s43"))
    _status(tmp_path, "W29_GATE_LAG_s42", "PASS")
    _status(tmp_path, "W29_BASEF_s43", "FAIL")
    with pytest.raises(NonRetryableError):                                   # LAG s43 also needs its own anchor
        R.check_requires(tmp_path, load("W29_LAG_s43"))
    assert TV.formal_base(cfg)                                               # (formal config loads with the root)


def test_gate_reports_a_stopped_training_without_scoring(tmp_path):
    cfg = C.with_root(C.load_config(root=tmp_path), tmp_path)
    e = load("W29_GATE_LAG_s42")
    _status(tmp_path, "W29_LAG_s42", "FAIL")
    C.write_json(tmp_path / "ext" / "W29_LAG_s42" / "run" / "W29_STOP.json", {"rule": "lambda > lambda_max"})
    _status(tmp_path, "W29_CTL_s42", "PASS")

    class Boom:
        def score(self, *a, **k):
            raise AssertionError("no scoring when an input is missing")
    out = W.run_gate(cfg, e, tmp_path / "ext" / "W29_GATE_LAG_s42", audiobox=Boom())
    assert out["counts"]["gate_pass"] == 0
    rec = json.loads((tmp_path / "ext" / "W29_GATE_LAG_s42" / "w29_gate.json").read_text(encoding="utf-8"))
    assert "method_training_FAIL_stop_rule" in rec["reasons"] and rec["statistics"] is None


def _write_eval(root, xid, rows_by_model, dim, rng, sr=16000, seconds=6):
    import soundfile as sf
    from ext import score as S
    d = root / "ext" / xid
    (d / "wav").mkdir(parents=True, exist_ok=True)
    per, keys, vg = [], [], []
    for model, (scale, tilt, pids) in rows_by_model.items():
        for k in (0, 1):
            for p in pids:
                t = np.arange(sr * seconds) / sr
                f0 = 300 + 1500 * tilt + 50 * k + 3 * int(p[-3:])
                x = scale * np.sin(2 * np.pi * f0 * t) + 0.01 * rng.normal(size=t.size)
                x = np.stack([x, x]).T.astype(np.float32)
                rel = f"ext/{xid}/wav/{model.replace(':', '_')}_{p}_k{k}.wav"
                sf.write(root / rel, x, sr, subtype="FLOAT")
                r = {"prompt_id": p, "k": k, "model": model, "cfg_scale": "1", "steps": 50, "m3": float(-0.8 + tilt),
                     "clap": 0.25, "kl_passt": 1.7, "centroid_hz": f0, "path": rel}
                per.append(r)
                keys.append(S.clip_key(r))
                vg.append(rng.normal(0.2 * tilt, 1, (10, dim)))
    C.write_csv(d / "per_clip.csv", per, list(per[0]))
    np.savez(d / "_features.npz", keys=np.array(keys), vggish=np.stack(vg))
    _status(root, xid, "PASS")


def test_gate_end_to_end_on_synthetic_eval_folders(tmp_path, monkeypatch):
    """The whole w29_gate data path (per_clip / _features / WAVs -> Audiobox (mock), cpu features, MuQ (stub), FAD
    bootstrap) on synthetic folders; the method brightens back toward Base, so the primary endpoint holds."""
    from ext import devset as DV
    from ext import p3_reward as PR
    rng = np.random.default_rng(9)
    cfg = C.with_root(C.load_config(root=tmp_path), tmp_path)
    pids = [f"x_dev_{i:03d}" for i in range(100)]
    dim = 4
    _write_eval(tmp_path, "W29_EV_BASE", {"base": (0.3, 0.0, pids)}, dim, rng)
    _write_eval(tmp_path, "W29_EV_FOA_s42", {"ext:W29_FOA_s42:r200": (0.3, 0.45, pids)}, dim, rng)
    _write_eval(tmp_path, "W29_EV_CTL_s42", {f"ext:W29_CTL_s42:r{r:03d}": (0.3, 0.1 * j + 0.2, pids)
                                             for j, r in enumerate((50, 100, 150, 200))}, dim, rng)
    for i in ("W29_FOA_s42", "W29_CTL_s42"):
        _status(tmp_path, i, "PASS")
    refs = {"vggish": rng.normal(0, 1, (100, 10, dim)), "index": {p: j for j, p in enumerate(pids)}}
    monkeypatch.setattr(DV, "dev_paths", lambda cfg: None)
    monkeypatch.setattr(DV, "load_dev", lambda paths: None)
    monkeypatch.setattr(DV, "ensure_refs", lambda *a, **k: refs)
    crit = dict(W.CRITERIA, bootstrap_n=200)
    monkeypatch.setattr(W, "CRITERIA", crit)
    e = load("W29_GATE_FOA_s42")
    e["criteria"] = crit
    muq = lambda paths, out, log: {"ok": True, "emb": rng.normal(size=(len(paths), 8))}  # noqa: E731
    out = W.run_gate(cfg, e, tmp_path / "ext" / "W29_GATE_FOA_s42", audiobox=PR.MockAudiobox(), muq_fn=muq)
    rec = json.loads((tmp_path / "ext" / "W29_GATE_FOA_s42" / "w29_gate.json").read_text(encoding="utf-8"))
    st = rec["statistics"]
    assert st is not None and st["n_prompts"] == 100 and rec["n_shared_prompts"] == 100
    assert np.isfinite(st["point"]["d_fad"]) and np.isfinite(st["point"]["d_cu"]) and np.isfinite(st["point"]["d_lufs"])
    assert rec["secondary"]["diversity_source"] == "muq_mulan_large"
    assert len(rec["secondary"]["control_trajectory"]) == 4
    feats = C.read_csv(tmp_path / "ext" / "W29_GATE_FOA_s42" / "w29_clip_features.csv")
    assert len(feats) == 3 * 100 * 2 and all(float(r["fade5"]) > 0 for r in feats)
    assert out["counts"]["gate_pass"] in (0, 1)
    bad = lambda paths, out, log: {"ok": False, "error": "no muq"}            # noqa: E731
    W.run_gate(cfg, e, tmp_path / "ext" / "W29_GATE_FOA_s42", audiobox=PR.MockAudiobox(), muq_fn=bad)
    rec = json.loads((tmp_path / "ext" / "W29_GATE_FOA_s42" / "w29_gate.json").read_text(encoding="utf-8"))
    assert rec["secondary"]["diversity_source"] == "vggish_mean_fallback" and np.isfinite(rec["statistics"]["point"]["div_rel"])


def test_clip_features_fade5(tmp_path):
    import soundfile as sf
    sr = 16000
    t = np.arange(sr * 10) / sr
    env = np.where(t < 5, 1.0, 0.25)
    x = (0.3 * env * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    sf.write(tmp_path / "a.wav", np.stack([x, x]).T, sr, subtype="FLOAT")
    d = W.clip_features(tmp_path / "a.wav")
    want = math.sqrt(np.mean((0.3 * 0.25) ** 2 / 2)) / math.sqrt(np.mean(((0.3 * env) ** 2) / 2))
    assert d["fade5"] == pytest.approx(want, rel=1e-3)
    assert abs(d["centroid_hz"] - 440) < 30 and np.isfinite(d["lufs"]) and np.isfinite(d["crest_db"])


# ---------------------------------------------------------------------------------------------------- probe helpers
def test_random_direction_matches_per_tensor_norms_and_phi():
    import torch
    g = torch.Generator().manual_seed(0)
    ref = {"m.lora_A": torch.randn(8, 64, generator=g), "m.lora_B": torch.zeros(64, 8)}
    tgt = {"m.lora_A": 0.1 * torch.randn(8, 64, generator=g), "m.lora_B": 0.3 * torch.randn(64, 8, generator=g)}
    phi = {"m.lora_A": torch.ones(8, 64), "m.lora_B": torch.cat([torch.ones(32, 8), torch.zeros(32, 8)])}
    out = W.random_direction(ref, tgt, phi, 7)
    for k in ref:
        assert float((out[k] - ref[k]).norm()) == pytest.approx(float(tgt[k].norm()), rel=1e-5)
    assert float((out["m.lora_B"] - ref["m.lora_B"])[32:].abs().max()) == 0.0   # phi = 0 coordinates never move
    assert not torch.equal(out["m.lora_A"], W.random_direction(ref, tgt, phi, 8)["m.lora_A"])


def test_phi_from_adam_states():
    import torch
    keys = ["a", "b"]
    lora = {"a": torch.zeros(3), "b": torch.zeros(2)}
    st = {"lora": lora, "optimizer": {"param_groups": [{"params": [0, 1], "betas": (0.9, 0.999), "eps": 1e-8}],
                                      "state": {0: {"exp_avg_sq": torch.tensor([1e-20, 1e-16, 1.0]), "step": 10},
                                                1: {"exp_avg_sq": torch.tensor([4.0, 0.0]), "step": 10}}}}
    phi = W.phi_from_states([st, st], keys)
    vh = torch.tensor([1e-20, 1e-16, 1.0]).double() / (1 - 0.999 ** 10)
    want = ((vh.sqrt() / (vh.sqrt() + 1e-8)) ** 2).float()
    assert torch.allclose(phi["a"], want) and phi["b"][1] == 0 and phi["b"][0] == pytest.approx(1.0, abs=1e-6)


# ---------------------------------------------------------------------------------------------------- no change elsewhere
def test_existing_items_unchanged():
    """Every existing YAML: no ext/w29.py in its code digest, no spectral_constraint in its resolved train section;
    the TRAINER_CODE of every pre-29 item type is the one of the base commit (wave-29 types only add)."""
    from ext import train_variant as TV
    full = C.load_config()
    w29_types = {"w29_base_features", "w29_gate", "w29_probe"}
    for t, files in R.TRAINER_CODE.items():
        if t not in w29_types:
            assert not any("w29" in f for f in files), t
    for p in sorted(EXP.glob("*.yaml")):
        if p.stem in NEW or p.stem in SUPP:
            continue
        e = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        assert "ext/w29.py" not in R.optional_code(e), p.stem
        assert e.get("type") not in w29_types, p.stem
        if e.get("type") == "train_variant" and not e.get("variants"):
            try:
                r = TV.apply_overrides(full, TV._method(e), e.get("overrides") or {}, n_train=200)
            except (ValueError, NotImplementedError):
                continue
            assert "spectral_constraint" not in (r["train"].get("ext") or {}), p.stem
    assert R.OPTIONAL_TRAINER_CODE["reference_term"] == ["ext/reg_match.py"]


# ---------------------------------------------------------------------------------------------------- trainer (fake policy)
@pytest.fixture
def tree(tmp_path_factory, tmp_path, monkeypatch):
    base = tmp_path_factory.getbasetemp() / "ext_train_formal"
    base.mkdir(exist_ok=True)
    return H.formal_tree(base, monkeypatch, tmp_path)


def _basef(cfg, pol, xid, seed, scale=1.0):
    """A real w29_base_features table from the fake policy (+ optional centroid scaling, then the sha is re-recorded)."""
    root = C.root(cfg)
    out = root / "ext" / xid
    rounds = int(cfg["train"]["rounds"])
    W.run_base_features(cfg, {"id": xid, "type": "w29_base_features", "seed": seed, "rounds": rounds, "group_size": 4},
                        out, policy=pol)
    if scale != 1.0:
        rows = C.read_csv(out / W.ANCHOR_FILE)
        for r in rows:
            r["centroid_hz"] = float(r["centroid_hz"]) * scale
        (out / W.ANCHOR_FILE).unlink()
        C.write_csv(out / W.ANCHOR_FILE, rows, W.BASEF_COLS)
        rec = C.read_json(out / W.ANCHOR_REC)
        rec["base_features_sha256"] = C.sha256_file(out / W.ANCHOR_FILE)
        C.write_json(out / W.ANCHOR_REC, rec)
    _status(root, xid, "PASS")
    return out


def _lag(anchor, **kw):
    d = {"mode": "lagrangian", "feature": "centroid_hz", "eta": 0.5, "epsilon": 0.05, "lambda0": 0.0,
         "lambda_max": 100.0, "anchor": {"item": anchor}}
    d.update(kw)
    return d


@needs_tree
def test_control_run_trains_exactly_like_the_plain_recipe(tree):
    """mode control only logs: LoRA, raw rewards and advantages equal those of the same recipe without the hook."""
    import torch
    import reward as RW
    from ext import train_variant as TV
    cfg, pol = tree
    root = C.root(cfg)
    ov = {"nft.reference_coefficient": 0.3}
    a = TV.run(cfg, H.exp("T29_plain", "diffusion_nft", dict(ov)), root / "ext" / "T29_plain", policy=pol,
               reward=RW.MockReward(), evd_fn=H.EvdStub())
    b = TV.run(cfg, H.exp("T29_ctl", "diffusion_nft", dict(ov, spectral_constraint={"mode": "control"})),
               root / "ext" / "T29_ctl", policy=pol, reward=RW.MockReward(), evd_fn=H.EvdStub())
    assert a["state"] == b["state"] == "PASS", (a["failed"], b["failed"])
    ra = C.read_csv(root / "ext" / "T29_plain" / "run" / "training_log.csv")
    rb = C.read_csv(root / "ext" / "T29_ctl" / "run" / "training_log.csv")
    assert not any(f in ra[0] for f in W.SC_FIELDS) and all(f in rb[0] for f in W.SC_FIELDS)
    shared = [f for f in ra[0] if f in rb[0]]
    assert H.strip(ra, shared) == H.strip(rb, shared)
    la = torch.load(root / "ext" / "T29_plain" / "run" / "checkpoints" / "round_003" / "state.pt", weights_only=False)
    lb = torch.load(root / "ext" / "T29_ctl" / "run" / "checkpoints" / "round_003" / "state.pt", weights_only=False)
    assert all(torch.equal(la["lora"][k], lb["lora"][k]) for k in la["lora"])
    assert "sc_lambda" not in la["ext_state"] and "sc_lambda" not in lb["ext_state"]
    assert not any("w29" in k for k in la["code_sha256"]) and any(k.endswith("w29.py") for k in lb["code_sha256"])
    for r in rb:
        assert W._floats(r, "sc_reward_used") == W._floats(r, "raw_rewards")
        assert np.isfinite(W._floats(r, "sc_centroid_hz")).all()


@needs_tree
def test_foa_run_logs_orthogonal_rewards(tree):
    import reward as RW
    from ext import train_variant as TV
    cfg, pol = tree
    root = C.root(cfg)
    st = TV.run(cfg, H.exp("T29_foa", "diffusion_nft", {"nft.reference_coefficient": 0.3,
                                                        "spectral_constraint": {"mode": "foa"}}),
                root / "ext" / "T29_foa", policy=pol, reward=RW.MockReward(), evd_fn=H.EvdStub())
    assert st["state"] == "PASS", st["failed"]
    for r in C.read_csv(root / "ext" / "T29_foa" / "run" / "training_log.csv"):
        f, u = np.array(W._floats(r, "sc_centroid_hz")), np.array(W._floats(r, "sc_reward_used"))
        if int(r["sc_foa_skipped"]) == 0:
            assert abs(float((f - f.mean()) @ (u - u.mean()))) < 1e-6
            assert 0 <= float(r["sc_foa_removed"]) <= 1


@needs_tree
def test_lagrangian_run_paired_anchor_lambda_state_and_resume(tree, tmp_path):
    import shutil
    import torch
    import reward as RW
    import train as T
    from ext import train_variant as TV
    cfg, pol = tree
    root = C.root(cfg)
    _basef(cfg, pol, "T29_BASEF", 42)
    e = H.exp("T29_lag", "diffusion_nft", {"nft.reference_coefficient": 0.3, "spectral_constraint": _lag("T29_BASEF")})
    st = TV.run(cfg, e, root / "ext" / "T29_lag", policy=pol, reward=RW.MockReward(), evd_fn=H.EvdStub())
    assert st["state"] == "PASS", st["failed"]
    rows = C.read_csv(root / "ext" / "T29_lag" / "run" / "training_log.csv")
    assert float(rows[0]["sc_g"]) == 0.0                                    # round 1 = Base: exactly paired
    assert W._floats(rows[0], "sc_centroid_hz") == W._floats(rows[0], "sc_base_centroid_hz")
    sd = torch.load(root / "ext" / "T29_lag" / "run" / "checkpoints" / "round_003" / "state.pt", weights_only=False)
    assert sd["ext_state"]["sc_lambda"] == pytest.approx(float(rows[-1]["sc_lambda_next"]))
    # resume = uninterrupted (lambda restored from the checkpoint)
    root2 = tmp_path / "second"
    for d in ("data", "runs", "ext/T29_BASEF"):
        shutil.copytree(root / d, root2 / d)
    cfg2 = C.with_root(cfg, root2)
    b = root2 / "ext" / "T29_lag"
    p = TV.plan(cfg2, e, b)
    TV.reset_policy(pol, p["cfg"], 42)
    part = T.train(p["cfg"], "diffusion_nft", policy=pol, reward=RW.MockReward(), until=2, trainer_cls=TV.ExtTrainer)
    assert part["rounds_done"] == 2
    st2 = TV.run(cfg2, e, b, policy=pol, reward=RW.MockReward(), evd_fn=H.EvdStub())
    assert st2["state"] == "PASS"
    assert H.strip(C.read_csv(b / "run" / "training_log.csv")) == H.strip(rows)


@needs_tree
def test_lagrangian_refuses_an_unpaired_anchor_and_stops_on_lambda_max(tree):
    import reward as RW
    from algorithms import NonRetryableError
    from ext import train_variant as TV
    cfg, pol = tree
    root = C.root(cfg)

    def run(xid, sc):
        with pytest.raises(NonRetryableError) as ei:
            TV.run(cfg, H.exp(xid, "diffusion_nft", {"nft.reference_coefficient": 0.3, "spectral_constraint": sc}),
                   root / "ext" / xid, policy=pol, reward=RW.MockReward(), evd_fn=H.EvdStub())
        assert C.read_json(root / "ext" / xid / "STATUS.json")["state"] == "FAIL"
        return str(ei.value)
    _basef(cfg, pol, "T29_BASEF43", 43)                                      # another seed: other rollout seeds
    assert "seed" in run("T29_bad", _lag("T29_BASEF43")).lower()
    _basef(cfg, pol, "T29_BASEF_off", 42, scale=1.01)                       # g_1 = -0.0099: inside the pairing check
    assert "lambda" in run("T29_stop", _lag("T29_BASEF_off", eta=1e6, epsilon=0.0, lambda_max=1.0))
    stop = C.read_json(root / "ext" / "T29_stop" / "run" / "W29_STOP.json")
    assert stop["rule"] == "lambda > lambda_max" and stop["after_round"] == 1
    _basef(cfg, pol, "T29_BASEF_far", 42, scale=1.2)                        # g_1 = -0.17: the pairing check fires
    assert "round-1" in run("T29_far", _lag("T29_BASEF_far"))
    assert C.read_json(root / "ext" / "T29_far" / "run" / "W29_STOP.json")["rule"].startswith("anchor pairing")


@needs_tree
def test_base_features_table_matches_the_trainer_round1_rollouts(tree):
    """The anchor is generated through the rollout call: its round-1 centroids equal a control run's round-1 logged
    centroids (same prompt, same seeds, initial adapter)."""
    import reward as RW
    from ext import train_variant as TV
    cfg, pol = tree
    root = C.root(cfg)
    out = _basef(cfg, pol, "T29_BASEF_chk", 42)
    rec = C.read_json(out / W.ANCHOR_REC)
    assert rec["n"] == 4 * int(cfg["train"]["rounds"]) and rec["base_features_sha256"] == C.sha256_file(out / W.ANCHOR_FILE)
    st = TV.run(cfg, H.exp("T29_ctl1", "diffusion_nft", {"nft.reference_coefficient": 0.3,
                                                         "spectral_constraint": {"mode": "control"}}),
                root / "ext" / "T29_ctl1", policy=pol, reward=RW.MockReward(), evd_fn=H.EvdStub())
    assert st["state"] == "PASS"
    r1 = C.read_csv(root / "ext" / "T29_ctl1" / "run" / "training_log.csv")[0]
    tab = [x for x in C.read_csv(out / W.ANCHOR_FILE) if x["round"] == "1"]
    assert [float(x["centroid_hz"]) for x in sorted(tab, key=lambda x: int(x["k"]))] == W._floats(r1, "sc_centroid_hz")
    assert [int(x["seed"]) for x in sorted(tab, key=lambda x: int(x["k"]))] == [int(s) for s in r1["seeds"].split(";")]
