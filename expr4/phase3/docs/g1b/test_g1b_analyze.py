#!/usr/bin/env python3
"""Tests of g1b_analyze.py (pre-registration v2.2; T8 = independent brute-force recomputation). Run: python test_g1b_analyze.py
The real pool file is read from the environment variable G1B_POOL if it is set, else from a path relative to this file."""
import contextlib
import copy
import csv
import io
import itertools
import json
import os
import re
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np

import g1b_analyze as g

HERE = Path(__file__).resolve().parent
LV = {"0.8": 0.8, "0.6": 0.6, "0.4": 0.4}
RESULTS, SKIPPED = [], []


class Skip(Exception):
    pass


def test(name):
    def deco(fn):
        try:
            msg = fn()
            RESULTS.append(True)
            print(f"PASS {name}{': ' + msg if msg else ''}", flush=True)
        except Skip as e:
            SKIPPED.append(f"{name.split()[0]} {e}")
            print(f"SKIPPED {name}: {e}", flush=True)
        except Exception as e:                          # report and go on with the other tests
            RESULTS.append(False)
            print(f"FAIL {name}: {type(e).__name__}: {e}", flush=True)
            if not isinstance(e, AssertionError):
                traceback.print_exc()
        return fn
    return deco


def r2(tau, t):
    return (1 - t) ** 2 * tau ** 2 / ((1 - t) ** 2 * tau ** 2 + t ** 2)


def truth(tau, t):
    w = tau ** 2 / (tau ** 2).sum()
    return (w * np.sqrt(r2(tau, t))).sum(), (w * r2(tau, t)).sum()


# ------------------------------------------------------------------------------------------------------------- T1
@test("T1a Gaussian world, 4000 prompts: every estimator within 4.5 boot sd of its truth")
def _():
    rng = np.random.default_rng(11)
    tau = rng.uniform(0.4, 1.2, 4000)
    a, su = -300.0, 400.0
    pr, pc, d = g.simulate(rng, tau, a=a, su=su)
    for q, sd in (("r", 2.0), ("c", 500.0)):            # prompt means, shared by the pool and all new clips of a prompt
        off = rng.normal(0, sd, 4000)
        pool = pr if q == "r" else pc
        pool += off[:, None]
        for k in ("trunk", "ode", "sde"):
            x = d[f"{k}_{q}"]
            x += off.reshape((-1,) + (1,) * (x.ndim - 1))
    r = g.analyse(pr, pc, d, boot=500, seed=3)
    e = r["estimates"]
    vr, vu = tau ** 2, su ** 2
    vc = (a * a * vr + vu).sum()
    worst, count = 0, 0
    for lk, t in LV.items():
        Q, R2 = truth(tau, t)
        R2c = (a * a * vr * r2(tau, t) + vu * r2(su, t)).sum() / vc
        T = {"VR": 1, "VRhat": 1, "rho_r": Q, "R2_lo": Q * Q, "d_ode": 0, "d_ode_centroid_hz": 0, "K_hi": 1, "K_lo": 1}
        for s, q in (("lin", Q), ("exp", Q), ("om4", (tau * np.sqrt(r2(tau, t))).sum() / tau.sum()), ("eqp", np.sqrt(r2(tau, t)).mean())):
            T[f"Q_r|{s}"] = T[f"Q_c|{s}"] = T[f"Qn_r|{s}"] = q
        if lk == "0.6":
            T.update({"T3": R2 - Q * Q, "T4": Q - R2, "branch_slope_hz_per_m3": a, "branch_slope_rel": 1})
            for q, v in (("r", R2), ("c", R2c)):
                T.update({f"{k}_{q}": v for k in ("R2_br", "R2_tr", "R2_ex", "R2_cov")})
                T.update({f"D_{q}": 1, f"TVR_{q}": 1, f"d_sde_{q}": 0})
        for k, v in T.items():
            x = e[f"{k}|{lk}"]
            dev = abs(x["value"] - v) / x["boot_sd"]
            worst, count = max(worst, dev), count + 1
            assert dev < 4.5, f"{k}|{lk}: {x['value']:.4f} vs {v:.4f}, sd {x['boot_sd']:.4f}"
            if k in ("Q_r|lin", "Q_r|exp", "Q_r|om4", "Q_r|eqp", "Qn_r|exp", "Qn_r|om4", "R2_lo", "R2_ex_r", "R2_tr_r", "R2_br_r", "VR", "D_r", "TVR_r"):
                tol = 0.10 if k == "D_r" else 0.06      # D is a ratio of fourth-moment quantities; its sd here is 0.026
                assert abs(x["value"] - v) < tol and x["boot_sd"] < 0.03, f"{k}|{lk} absolute tolerance, {x}"
    for s in g.DECISION:
        q = [e[f"Q_r|{s}|{lk}"]["value"] for lk in ("0.4", "0.6", "0.8")]
        assert abs(e[f"DQ_hi|{s}"]["value"] - (q[0] - q[1])) < 1e-12 and abs(e[f"DQ_lo|{s}"]["value"] - (q[1] - q[2])) < 1e-12
    assert "DQ_hi|eqp" not in e and not any(k.startswith(("R2_ex", "D_", "T3")) and not k.endswith("|0.6") for k in e)
    assert abs(e["pool_slope_hz_per_m3"]["value"] - a) < 4.5 * e["pool_slope_hz_per_m3"]["boot_sd"]
    assert r["validity"]["valid"], r["validity"]
    return f"{count} estimates, largest deviation {worst:.2f} sd"


@test("T1b coverage of the 95 % intervals, 48 prompts, 300 replications: 90-99 %")
def _():
    rng = np.random.default_rng(12)
    tau = np.linspace(0.4, 0.9, 48)
    Q, R2 = truth(tau, 0.6)
    keys = {"Q_r|lin|0.6": Q, "R2_ex_r|0.6": R2, "R2_tr_r|0.6": R2}
    hit = dict.fromkeys(keys, 0)
    for i in range(300):
        pr, pc, d = g.simulate(rng, tau)
        per = g.per_prompt(pr, pc, d, om4=False)
        e = g.bootstrap(per, 32, 600, i, sels=("lin",), om4=False)
        for k, v in keys.items():
            lo, hi = e[k]["ci95"]
            hit[k] += lo <= v <= hi
    cov = {k: v / 300 for k, v in hit.items()}
    assert all(0.90 <= v <= 0.99 for v in cov.values()), cov
    return ", ".join(f"{k} {v:.3f}" for k, v in cov.items())


# ------------------------------------------------------------------------------------------------------------- T2
@test("T2 bias correction: corrected Q unbiased, Qhat biased towards 1 (lin, exp, om4, eqp)")
def _():
    msg = []
    for sel, P, reps in (("lin", 400, 400), ("exp", 400, 400), ("om4", 100, 160), ("eqp", 400, 400)):
        rng = np.random.default_rng(13)
        tau = np.linspace(0.6, 0.7, P)
        q = {"Q_r": [], "Qhat_r": []}
        for _i in range(reps):
            pr, pc, d = g.simulate(rng, tau)
            per = g.per_prompt(pr, pc, d, eta=1.6 if sel == "exp" else None, om4=sel == "om4")
            E = g.estimators({k: v.sum() for k, v in per.items()}, 32, sels=("lin", sel), om4=sel == "om4")
            for k in q:
                q[k].append(E[f"{k}|{sel}|0.8"][0])
        w = {"om4": tau, "eqp": np.ones(P)}.get(sel, tau ** 2)
        t = (w * np.sqrt(r2(tau, 0.8))).sum() / w.sum()
        b, se = np.mean(q["Q_r"]) - t, np.std(q["Q_r"], ddof=1) / np.sqrt(reps)
        bh = np.mean(q["Qhat_r"]) - t
        assert abs(b) < 3 * se and abs(b) < abs(bh) and bh > 3 * se, f"{sel}: bias {b:.4f}, uncorrected {bh:.4f}, MC se {se:.4f}"
        msg.append(f"{sel} {b:+.4f} (uncorrected {bh:+.4f}, MC se {se:.4f})")
    return "; ".join(msg)


@test("T2b om4 normaliser: R2_ex, R2_tr, R2_br of the om4 reward nearly unbiased with the factor ((n-1)/n)^2, biased without")
def _():
    rng = np.random.default_rng(17)
    P, reps, n = 48, 60, 32
    tau = np.full(P, 0.63)
    rho = np.sqrt(r2(0.63, 0.6))
    x, wx = np.polynomial.hermite_e.hermegauss(24)
    wx = wx / wx.sum()
    grid = np.linspace(-5, 5, 401) * 0.63
    keys = ("R2_ex_o", "R2_tr_o", "R2_br_o")
    dif, raw = [], []
    for _i in range(reps):
        pr, pc, d = g.simulate(rng, tau)
        per = g.per_prompt(pr, pc, d)
        E = g.estimators({k: v.sum() for k, v in per.items()}, n, sels=("lin", "om4"))
        ev = va = 0.0
        for p in range(P):                              # truth for the om_p of this pool: E Var(om_p(r) | x_t) / Var(om_p(r))
            h = g.om4_prompt(pr[p], grid)[0]
            y = np.interp(0.63 * (rho * x[:, None] + np.sqrt(1 - rho ** 2) * x[None]), grid, h)
            m1, m2 = y @ wx, (y * y) @ wx
            ev += wx @ (m2 - m1 ** 2)
            va += wx @ m2 - (wx @ m1) ** 2
        t = 1 - ev / va
        v = np.array([E[f"{k}|0.6"][0] for k in keys])
        dif.append(v - t)
        raw.append(1 - (1 - v) * ((n - 1) / n) ** 2 - t)
    b, se, bu = np.mean(dif, 0), np.std(dif, 0, ddof=1) / np.sqrt(reps), np.mean(raw, 0)
    assert (np.abs(b) < 0.01 + 3 * se).all() and (bu > 0.04).all() and (np.abs(b) < bu / 2).all(), (b, se, bu)
    return "bias " + ", ".join(f"{k} {u:+.4f} (without {v:+.4f}, MC se {w:.4f})" for k, u, v, w in zip(keys, b, bu, se))


# ------------------------------------------------------------------------------------------------------------- T3
@test("T3 mis-calibrated branch sampler: R2_br, R2_tr limits and the lower-bound property")
def _():
    tau = np.linspace(0.5, 1.5, 6000)
    for gamma, s in ((1.4, 0.0), (0.6, 0.3), (1.5, 0.5), (1.0, 0.4)):
        rng = np.random.default_rng(14)
        pr, pc, d = g.simulate(rng, tau, gamma=gamma, shrink=s)
        per = g.per_prompt(pr, pc, d, om4=False)
        e = g.bootstrap(per, 32, 200, 1, sels=("lin",), om4=False)
        t, R2 = 0.6, truth(tau, 0.6)[1]
        beta = s * s * (tau ** 2 * r2(tau, t)).sum() / (tau ** 2 * (1 - r2(tau, t))).sum()
        for k, v in (("R2_br_r", 1 - gamma * (1 - R2)), ("R2_tr_r", 1 - (1 + beta) * (1 - R2)),
                     ("R2_ex_r", 1 - (1 + beta + 2 * gamma) * (1 - R2) / 3)):
            x = e[f"{k}|0.6"]
            assert abs(x["value"] - v) < 4.5 * x["boot_sd"], f"gamma {gamma} s {s} {k}: {x['value']:.4f} vs {v:.4f}"
        assert e["R2_tr_r|0.6"]["value"] <= R2 + 4.5 * e["R2_tr_r|0.6"]["boot_sd"]
    return "4 samplers; R2_br, R2_tr, R2_ex against the formulas of sec. 4"


# ------------------------------------------------------------------------------------------------------------- T4
REF, SE = 0.9613860666, (0.9714638877 - 0.9499282298) / 3.92


def est(value, sd=0.02, ci=None, tag=None):
    return {"value": value, "boot_sd": sd, "ci95": (None if tag else ci or [value - 2 * sd, value + 2 * sd]), "tag": tag}


def at_z(z, sd=0.02, ref=REF, se=SE):                   # estimate with a prescribed z value
    return est(ref + z * np.sqrt(sd ** 2 + se ** 2), sd)


def three(z, zn=None, eqp=0.0):                         # Q_r and Qn_r dicts with prescribed z values
    f = lambda v, sd: {**{w: at_z(x, sd) for w, x in zip(g.DECISION, v)}, "eqp": at_z(eqp, sd)}
    return f(z, 0.02), f(z if zn is None else zn, 0.01)


VR1, VR_OFF = est(1.0, 0.05, [0.9, 1.1]), est(1.1, 0.03, [1.0001, 1.2])
VR_WHY = "the 95 % interval of VR does not contain 1"
ABOVE, BELOW, CONS, WDEP = "ADAPTER_ABOVE_SELECTION", "ADAPTER_BELOW_SELECTION", "SELECTION_CONSISTENT", "WEIGHT_DEPENDENT"


@test("T4a P1 and P1n: 27 x 27 combinations of z and zn, both flags, boundaries, NO_TEST, eqp in no rule")
def _():
    label = {}
    for combo in itertools.product("<=>", repeat=3):
        label[combo] = {("<",) * 3: ABOVE, (">",) * 3: BELOW, ("=",) * 3: CONS}.get(combo, WDEP)
    assert len(label) == 27 and list(label.values()).count(WDEP) == 24
    z = {"<": -1.97, "=": 0.5, ">": 1.97}
    for c, cn in itertools.product(label, label):
        for a1, vr in itertools.product((False, True), (VR1, VR_OFF)):
            q, qn = three([z[x] for x in c], [z[x] for x in cn], eqp=9 if a1 else -9)
            r = g.decide_p1(q, qn, vr, a1)
            nonrep = c in (("<",) * 3, (">",) * 3) and cn != c
            assert r["label_without_suffix"] == label[c] and r["label"] == label[c] + "_A1FLAG" * (a1 or vr is VR_OFF or nonrep), (c, cn, a1)
            assert len(r["suffix_reasons"]) == a1 + (vr is VR_OFF) + nonrep and all(isinstance(x, str) for x in r["suffix_reasons"])
            n = r["P1n"]
            assert n["label_without_suffix"] == label[cn] and n["label"] == label[cn] + "_A1FLAG" * (a1 or vr is VR_OFF)
            assert len(n["suffix_reasons"]) == a1 + (vr is VR_OFF)
            assert all(abs(r["weights"][w]["z"] - z[x]) < 1e-9 and abs(r["weights"][w]["zn"] - z[y]) < 1e-9 for w, x, y in zip(g.DECISION, c, cn))
    r = g.decide_p1(*three([-3, -3, -3], [-3, -1, -3]), VR1, False)          # the reproduction requirement
    assert r["label"] == ABOVE + "_A1FLAG" and "not reproduced" in r["suffix_reasons"][0] and r["P1n"]["label"] == WDEP
    for ci, off in (([1.0, 1.2], False), ([0.8, 1.0], False), ([0.8, 0.9999], True), (None, True)):
        r = g.decide_p1(*three([-3] * 3), dict(VR1, ci95=ci), False)
        for x in (r, r["P1n"]):                         # directional, reproduced: the VR interval is the only reason
            assert x["label"] == ABOVE + "_A1FLAG" * off and x["suffix_reasons"] == [VR_WHY] * off
        assert r["R3_CHECK"]["label"] == "NOT_REJECTED" + "_A1FLAG" * off and r["R3_CHECK"]["suffix_reasons"] == [VR_WHY] * off
        for z, want in (([0] * 3, CONS), ([-3, 0, -3], WDEP)):      # non-directional labels get it as well
            r = g.decide_p1(*three(z), dict(VR1, ci95=ci), False)
            assert r["label"] == want + "_A1FLAG" * off and r["suffix_reasons"] == [VR_WHY] * off
    r = g.decide_p1(*three([-3] * 3, [-3, -1, -3]), VR_OFF, True)   # all three reasons
    assert [any(k in s for s in r["suffix_reasons"]) for k in ("A1_ODE", VR_WHY, "not reproduced")] == [True] * 3 and len(r["suffix_reasons"]) == 3
    J = g.joint_label
    assert J([-1.96] * 3) == J([1.96] * 3) == CONS and J([-1.96, -2, -2]) == J([1.96, 2, 2]) == WDEP
    bad = lambda q, w: dict(q, **{w: dict(q[w], tag="UNSTABLE", ci95=None)})
    q, qn = three([-3] * 3)
    for w in g.DECISION:                                # one unstable decision weight
        r = g.decide_p1(bad(q, w), bad(qn, w), VR1, False)
        assert r["label"] == r["P1n"]["label"] == "NO_TEST" and r["L_min"] is None and r["weights"][w]["z"] < -1.96
        r = g.decide_p1(bad(q, w), bad(qn, w), VR_OFF, False)       # NO_TEST keeps the suffix
        assert r["label"] == r["P1n"]["label"] == "NO_TEST_A1FLAG" and r["suffix_reasons"] == [VR_WHY]
        r = g.decide_p1(q, bad(qn, w), VR1, False)      # only the Qn is unstable: P1 keeps its label, not reproduced
        assert r["label"] == ABOVE + "_A1FLAG" and r["P1n"]["label"] == "NO_TEST" and "NO_TEST" in r["suffix_reasons"][0]
        r = g.decide_p1(three([0] * 3)[0], bad(qn, w), VR1, False)
        assert r["label"] == CONS
        r = g.decide_p1(bad(q, w), bad(qn, w), VR_OFF, True, valid=False)
        assert r["label"] == r["P1n"]["label"] == r["R3_CHECK"]["label"] == "UNTESTABLE"         # precedence over NO_TEST
    r = g.decide_p1(bad(q, "eqp"), bad(qn, "eqp"), VR1, False)
    assert r["label"] == r["P1n"]["label"] == ABOVE     # an unstable eqp has no effect


@test("T4b P1 numbers, L_min, R3_CHECK in all cases, UNTESTABLE")
def _():
    e = {"lin": est(0.95, 0.03, [0.88, 0.99]), "exp": est(0.93, 0.02, [0.86, 0.98]), "om4": est(0.96, 0.02, [0.9, 1.0]),
         "eqp": est(0.5, 0.02, [0.4, 0.6])}
    en = {w: est(0.94, 0.01, [0.1, 0.99]) for w in g.SELECTIONS}
    r = g.decide_p1(e, en, VR1, False)
    assert r["adapter_share_above_t"] == REF and abs(r["se_G2"] - SE) < 1e-15 and r["L_min"] == 0.86 and r["VR"] == VR1
    assert abs(r["weights"]["lin"]["z"] - (0.95 - REF) / np.sqrt(0.03 ** 2 + SE ** 2)) < 1e-12
    assert abs(r["weights"]["exp"]["zn"] - (0.94 - REF) / np.sqrt(0.01 ** 2 + SE ** 2)) < 1e-12
    for z, zn, a1, want in ((1.97, 1.97, False, "REJECTED"), (1.97, 1.95, False, "REJECTED_A1FLAG"), (1.97, 1.97, True, "REJECTED_A1FLAG"),
                            (1.97, 0, True, "REJECTED_A1FLAG"), (1.95, 1.97, False, "NOT_REJECTED"), (1.95, 0, True, "NOT_REJECTED_A1FLAG"),
                            (-5, -5, False, "NOT_REJECTED"), (-5, 5, False, "NOT_REJECTED")):
        for other in (-5, 0, 5):                        # only the om4 weight counts
            r = g.decide_p1(*three([other, other, z], [other, other, zn], eqp=5), VR1, a1)
            x = r["R3_CHECK"]
            assert x["label"] == want and len(x["suffix_reasons"]) == a1 + (z > 1.96 >= zn), (z, zn, a1, x)
            y = g.decide_p1(*three([other, other, z], [other, other, zn], eqp=5), VR_OFF, a1)["R3_CHECK"]       # VR reason
            assert y["label"] == x["label_without_suffix"] + "_A1FLAG" and VR_WHY in y["suffix_reasons"]
            assert len(y["suffix_reasons"]) == len(x["suffix_reasons"]) + 1
            assert r["label_without_suffix"] != BELOW or x["label_without_suffix"] == "REJECTED"
    q, qn = three([5] * 3)
    un = lambda d, w: dict(d, **{w: dict(d[w], tag="UNSTABLE", ci95=None)})
    R3 = lambda *a: g.decide_p1(*a)["R3_CHECK"]["label"]
    assert R3(un(q, "om4"), un(qn, "om4"), VR1, False) == "NO_TEST" and R3(un(q, "lin"), un(qn, "lin"), VR1, False) == "REJECTED"
    assert R3(q, un(qn, "om4"), VR1, False) == "REJECTED_A1FLAG"
    assert R3(un(q, "om4"), un(qn, "om4"), VR_OFF, False) == "NO_TEST_A1FLAG"
    assert g.decide_p1(q, qn, VR_OFF, False)["R3_CHECK"]["suffix_reasons"] == [VR_WHY]
    r = g.decide_p1(q, qn, VR1, True, valid=False)
    assert r["label"] == r["R3_CHECK"]["label"] == r["P1n"]["label"] == "UNTESTABLE" and r["weights"]["om4"]["z"] > 1.96     # numbers are still written


@test("T4c validity C1, C2 per level; flags at their thresholds")
def _():
    v = lambda m, x, a, b: g.decide_validity(m, x, dict(zip(g.LK, a)), b, 192, 96)
    full = (192, 192, 192)
    assert v(0.35, 1.6, (183, 183, 183), 92)["valid"] and v(-0.35, 0.55, full, 96)["valid"]
    for m, x in ((0.3501, 1), (-0.3501, 1), (0, 0.5499), (0, 1.6001), (None, None)):
        r = v(m, x, full, 96)
        assert not r["valid"] and not r["C1"]["pass"] and r["C2"]["pass"]
    for a, b in (((182, 192, 192), 96), ((192, 182, 192), 96), ((192, 192, 182), 96), (full, 91)):
        r = v(0, 1, a, b)
        assert not r["valid"] and r["C1"]["pass"] and not r["C2"]["pass"]

    base = {f"d_ode|{lk}": 0.0 for lk in LV}
    base.update({f"VR|{lk}": (0.9, 1.1) for lk in LV})
    base.update({"d_sde_r|0.6": 0.0, "TVR_r|0.6": (0.9, 1.1), "D_r|0.6": (0.9, 1.1), "T3|0.6": (-0.1, 0.1)})
    base.update({f"{d}|{w}": (-0.1, 0.1) for d in ("DQ_hi", "DQ_lo") for w in g.DECISION})

    def f(k=None, x=None):
        e = {n: {"value": u, "ci95": None} if not isinstance(u, tuple) else {"value": 1, "ci95": list(u)} for n, u in base.items()}
        if k:
            e[k] = {"value": x, "ci95": None} if not isinstance(x, tuple) else {"value": 1, "ci95": list(x)}
        r = g.decide_flags(e)
        return [f"A1_ODE{lk}" for lk in g.LK if r["A1_ODE"][lk]] + [n for n in ("A1_SDE", "T3_VIOLATED") if r[n]] \
            + [f"MONO_{w}" for w in g.DECISION if r["Q_NOT_MONOTONE"][w]] + ([("missing", *r["missing_intervals"])] if r["missing_intervals"] else [])
    assert f() == []
    for lk in LV:
        assert f(f"d_ode|{lk}", 0.2501) == f(f"d_ode|{lk}", -0.2501) == [f"A1_ODE{lk}"] and f(f"d_ode|{lk}", 0.25) == f(f"d_ode|{lk}", -0.25) == []
        assert f(f"d_ode|{lk}", None) == [f"A1_ODE{lk}"]                    # d_ode cannot be computed
    for k, want in (("VR|0.8", "A1_ODE0.8"), ("VR|0.6", "A1_ODE0.6"), ("TVR_r|0.6", "A1_SDE"), ("D_r|0.6", "A1_SDE")):
        assert f(k, (1.2501, 1.4)) == f(k, (0.6, 0.7999)) == [want] and f(k, None) == [want, ("missing", k)]
        assert f(k, (1.25, 1.4)) == f(k, (0.6, 0.80)) == f(k, (1.01, 1.2)) == f(k, (0.5, 1.5)) == []    # not a material deviation
    assert f("d_sde_r|0.6", 0.2501) == ["A1_SDE"] and f("d_sde_r|0.6", 0.25) == []
    assert f("T3|0.6", (-0.2, -0.0001)) == ["T3_VIOLATED"] and f("T3|0.6", (-0.2, 0.0)) == []
    assert f("T3|0.6", None) == [("missing", "T3|0.6")]    # not raised without an interval, but reported
    for d in ("DQ_hi", "DQ_lo"):
        for w in g.DECISION:
            k = f"{d}|{w}"
            assert f(k, (-0.2, -0.0001)) == [f"MONO_{w}"] and f(k, (-0.2, 0.0)) == [] and f(k, None) == [("missing", k)]


@test("T4d secondary comparisons: share above t, same sign convention as P1")
def _():
    for gate, v in (("low04", 0.0124405260), ("low06", 0.0438037593), ("low08", 0.2089156041)):
        ref, se = g.g2_share(gate, "m3")
        lo, hi = g.C["g2"][gate]["m3"][1:]
        assert ref == 1 - v and abs(se - (hi - lo) / 3.92) < 1e-15
        for z, want in ((-3, ABOVE), (0, CONS), (3, BELOW)):
            q, q0 = [{w: at_z(x, ref=ref, se=se) for w in g.SELECTIONS} for x in (z, 0)]
            r = g.compare(q, q, VR1, False, ref, se)
            assert r["label"] == r["P1n"]["label"] == want and (r["weights"]["lin"]["Q"] < ref) == (z < 0)
            r = g.compare(q, q0, VR_OFF, False, ref, se)   # suffix rules of P1 and P1n at this level
            assert r["label"] == want + "_A1FLAG" and r["P1n"]["label"] == CONS + "_A1FLAG"
            assert r["suffix_reasons"][0] == VR_WHY and len(r["suffix_reasons"]) == 1 + (z != 0)
            r = g.compare(q, q, VR1, True, ref, se)
            assert r["label"] == r["P1n"]["label"] == want + "_A1FLAG"
    assert g.g2_share("high06", "m3")[0] == REF
    rng = np.random.default_rng(18)                     # end to end: a base model with much smaller shares above t than the adapter
    r = g.analyse(*g.simulate(rng, np.full(48, 0.63)), boot=300)
    assert r["P1"]["label_without_suffix"] == "ADAPTER_ABOVE_SELECTION" and r["P1"]["R3_CHECK"]["label_without_suffix"] == "NOT_REJECTED"
    assert [(x["gate"], x["label_without_suffix"]) for x in r["secondary"].values()] == [(k, "ADAPTER_ABOVE_SELECTION") for k in ("low04", "low06", "low08")]
    for lk, x in r["secondary"].items():                # each level uses its own estimates and its own flag
        assert x["VR"] == r["estimates"][f"VR|{lk}"] and x["weights"]["exp"]["Qn"] == r["estimates"][f"Qn_r|exp|{lk}"]["value"]
        assert any("A1_ODE" in s for s in x["suffix_reasons"]) == r["flags"]["A1_ODE"][lk] == any("A1_ODE" in s for s in x["P1n"]["suffix_reasons"])
    c = r["secondary_centroid"]
    assert [(x["gate"], x["level"]) for x in c] == [("high06", "0.6"), ("low04", "0.4"), ("low06", "0.6"), ("low08", "0.8")]
    assert {x["label"] for x in c} == {"NOT_INTERPRETED"} and all(x["z"] is not None for x in c)
    assert c[0]["adapter_share_above_t"] == 0.9695750256 and c[3]["adapter_share_above_t"] == 1 - 0.1626097509


@test("T4e P2 and T4 rules, and which statistics enter which comparison")
def _():
    I = lambda *ci: est(0.5, ci=list(ci))
    NO = est(0.5, tag="UNSTABLE")
    u, b, t4 = g.decide_upper, g.decide_lower, g.decide_t4
    assert u([I(0.95, 0.99), I(0.1, 0.2)], 0.94) == u([I(0.1, 0.2), I(0.95, 0.99)], 0.94) == "REJECTED"
    assert u([I(0.94, 0.99)], 0.94) == u([I(0.1, 0.99), I(0.94, 0.95)], 0.94) == "NOT_REJECTED"
    lo, tr, br, B = I(0.5, 0.95), I(0.6, 0.88), I(0.7, 0.87), 0.8862
    for blocked in (False, True):
        bel = "OPEN" if blocked else "BELOW"            # BELOW is blocked by T3_VIOLATED, A1_SDE or a missing T3 interval
        assert b([lo, tr], [tr, br], B, blocked) == bel
        for x, y in ((tr, I(0.7, 0.89)), (I(0.7, 0.9), br), (tr, I(0.7, 0.8862))):
            assert b([lo, x], [x, y], B, blocked) == "OPEN"
        assert b([I(0.8862, 0.95), tr], [tr, br], B, blocked) == ("RESPECTED" if blocked else "OPEN_CONFLICT")
        top = I(0.8862, 0.9)
        assert b([lo, top], [top, br], B, blocked) == b([top, tr], [tr, I(0.7, 0.9)], B, blocked) == "RESPECTED"
        assert b([I(0.5, 0.6)], [], B, blocked) == "OPEN" and b([top], [], B, blocked) == "RESPECTED"    # t = 0.4, 0.8: BELOW does not exist
        for x in (([NO, tr], [tr, br]), ([top, NO], [NO, br]), ([top, tr], [tr, NO]), ([NO], [])):
            assert b(*x, B, blocked) == "NO_TEST" and b(*x, B, blocked, False) == "UNTESTABLE"
    assert u([NO], 0.9) == u([NO, I(0.95, 1)], 0.9) == t4(NO) == "NO_TEST"
    assert (t4(I(0.01, 0.1)), t4(I(-0.1, -0.01)), t4(I(-0.1, 0.1)), t4(I(0, 0.1))) == ("HOLDS", "VIOLATED", "OPEN", "OPEN")
    assert u([NO], 0.9, False) == t4(NO, False) == t4(I(0.01, 0.1), False) == "UNTESTABLE"
    rng = np.random.default_rng(19)                     # end to end: labels recomputed from the written intervals
    for tau in (0.63, 1.8, 6.0):
        pr, pc, d = g.simulate(rng, np.full(48, tau))
        s = 0.7 / tau                                   # brings the rewards back to a scale where eta* exists
        r = g.analyse(pr * s, pc, {k: v * s if k.endswith("_r") else v for k, v in d.items()}, boot=300)
        ci = lambda k: r["estimates"][k]["ci95"]
        assert r["validity"]["valid"]
        may = ci("T3|0.6") is not None and ci("T3|0.6")[1] >= 0 and not r["flags"]["A1_SDE"]
        rule = lambda resp, bel: {(1, 1): "OPEN_CONFLICT", (1, 0): "RESPECTED", (0, 1): "BELOW", (0, 0): "OPEN"}[int(resp), int(bel)]
        for lk in LV:
            low = [ci(f"R2_lo|{lk}")[0]] + ([ci("R2_tr_r|0.6")[0]] if lk == "0.6" else [])
            for m, x in r["P2"][lk]["upper"].items():
                assert x["bound"] == g.C["r2_upper"][m][lk] and x["label"] == ("REJECTED" if max(low) > x["bound"] else "NOT_REJECTED")
            for m, x in r["P2"][lk]["lower_reward"].items():
                below = lk == "0.6" and may and max(ci("R2_tr_r|0.6")[1], ci("R2_br_r|0.6")[1]) < x["bound"]
                assert x["bound"] == g.C["r2_lower"][m][lk] and x["label"] == rule(max(low) >= x["bound"], below)
            assert ("lower_om4_reward" in r["P2"][lk]) == (lk == "0.6") == ("L_direct" in r["P2"][lk]["lower_reward"])
        om = r["P2"]["0.6"]["lower_om4_reward"]
        assert {m: x["bound"] for m, x in om.items()} == {"L_low_om": 0.7922209, "L_direct_om": 0.8066806}
        for x in om.values():
            tro, bro = ci("R2_tr_o|0.6"), ci("R2_br_o|0.6")
            assert x["label"] == rule(tro[0] >= x["bound"], may and max(tro[1], bro[1]) < x["bound"])
    # the branch sampler is flagged (shifted mean) or T3 has no interval: BELOW must disappear in the full analysis
    pr, pc, d = g.simulate(np.random.default_rng(19), np.full(48, 0.63))
    lab = lambda r: {x["label"] for k in ("lower_reward", "lower_om4_reward") for x in r["P2"]["0.6"][k].values()}
    r = g.analyse(pr, pc, d, boot=300)
    assert lab(r) == {"BELOW"} and not r["flags"]["A1_SDE"]
    r = g.analyse(pr, pc, dict(d, sde_r=d["sde_r"] + 0.3), boot=300)
    assert r["flags"]["A1_SDE"] and lab(r) == {"OPEN"}


@test("T4f UNSTABLE by sign change of the denominator")
def _():
    rng = np.random.default_rng(15)
    out = {}
    for a, su in ((300.0, 100.0), (-300.0, 100.0), (0.0, 600.0)):
        pr, pc, d = g.simulate(rng, np.full(48, 0.63), a=a, su=su)
        per = g.per_prompt(pr, pc, d, om4=False)
        out[a] = g.bootstrap(per, 32, 1000, 1, sels=("lin",), om4=False)["Q_c|lin|0.6"]
    for a in (300.0, -300.0):                           # stably positive and stably negative denominators
        x = out[a]
        assert x["tag"] is None and x["ci95"][0] < x["value"] < x["ci95"][1] and x["frac_denominator_zero_or_sign_change"] == 0
    assert out[0.0]["tag"] == "UNSTABLE" and out[0.0]["ci95"] is None and out[0.0]["value"] is not None

    # threshold: P prompts, one of which flips the sign of the denominator whenever it is absent from the resample
    per = g.per_prompt(*g.simulate(rng, np.full(8, 0.63)), om4=False)
    per["A0.6_lin_r_den"] = np.array([1.0] + [0.0] * 7)  # zero denominator if prompt 0 is absent: (7/8)^8 = 34 % of resamples
    e = g.bootstrap(per, 32, 1000, 1, sels=("lin",), om4=False)
    x = e["Q_r|lin|0.6"]
    cnt = np.random.default_rng(1).integers(0, 8, size=(1000, 8))
    assert x["frac_denominator_zero_or_sign_change"] == (~(cnt == 0).any(1)).mean() and x["tag"] == "UNSTABLE"
    assert e["T4|0.6"]["tag"] == e["K_hi|0.6"]["tag"] == e["R2_lo|0.6"]["tag"] == e["DQ_hi|lin"]["tag"] == "UNSTABLE"
    assert e["Q_r|lin|0.8"]["tag"] is None and e["R2_ex_r|0.6"]["tag"] is None
    assert e["Qn_r|lin|0.6"]["tag"] == "UNSTABLE" and e["Qn_r|lin|0.8"]["tag"] is None      # Q_r unstable: Qn_r is unstable
    assert "posthoc" not in json.dumps(e)


@test("T4g UNSTABLE of Qn_r through VR <= 0, in the sample and in resamples, and through the full analysis")
def _():
    rng = np.random.default_rng(23)
    per = g.per_prompt(*g.simulate(rng, np.full(8, 0.63)), eta=1.6, om4=False)
    key = next(k for k in per if k.startswith("A0.6") and k.endswith("ro2"))
    rt2 = per["A0.6_rt2"]
    cnt = np.random.default_rng(1).integers(0, 8, size=(1000, 8))
    for first, value_ok in ((1.0, True), (0.0, False)):    # VR = VRhat + (VRhat - 1)/32 <= 0 if sum ro^2 <= sum rt^2/33
        ro2 = np.zeros(8)
        ro2[0] = first * rt2.sum()
        q = dict(per, **{key: ro2})
        e = g.bootstrap(q, 32, 1000, 1, sels=("lin", "exp"), om4=False)
        vrh = ro2[cnt].sum(1) / rt2[cnt].sum(1)
        neg = (vrh + (vrh - 1) / 32 <= 0).mean()
        for w in ("lin", "exp"):
            x = e[f"Qn_r|{w}|0.6"]
            assert neg > 0.01 and x["tag"] == "UNSTABLE" and x["ci95"] is None and (x["value"] is not None) == value_ok
            assert e[f"Q_r|{w}|0.6"]["tag"] is None and e[f"Qn_r|{w}|0.8"]["tag"] is None
            assert x["frac_denominator_zero_or_sign_change"] == (neg if value_ok else 1.0)
        assert e["rho_r|0.6"]["tag"] == e["R2_lo|0.6"]["tag"] == e["T3|0.6"]["tag"] == "UNSTABLE"
    pr, pc, d = g.simulate(rng, np.full(48, 0.63))      # one level with regenerated reward = pool mean: VR < 0 there
    d["ode_r"][:, :, 1] = pr.mean(1)[:, None]
    r = g.analyse(pr, pc, d, boot=200)
    p = r["P1"]
    assert p["label"] == "ADAPTER_ABOVE_SELECTION_A1FLAG" and len(p["suffix_reasons"]) == 3 and p["P1n"]["label"] == "NO_TEST_A1FLAG"
    assert r["P2"]["0.6"]["upper"]["U_tilt"]["label"] == "NO_TEST" == r["P2"]["0.6"]["lower_reward"]["L_low"]["label"]
    assert "T3|0.6" in r["flags"]["missing_intervals"] and r["P2"]["0.6"]["lower_om4_reward"]["L_low_om"]["label"] == "OPEN"
    json.dumps(r, allow_nan=False)
    g.summary(r)


# ------------------------------------------------------------------------------------------------------------- T5
CM = json.loads((HERE / "g1b_colmap.json").read_text(encoding="utf-8"))


def world(seed=21):
    rng = np.random.default_rng(seed)
    return g.simulate(rng, np.linspace(0.5, 0.8, 48))


def rows_of(pr, pc, d):
    pool = [dict(prompt_id=f"x_dev_{p:03d}", k=k, model=m, m3=repr(float(pr[p % 48, k]) + (m != "base")), centroid_hz=repr(float(pc[p % 48, k])))
            for m in ("base", "nft") for p in range(50) for k in range(32)]
    rows = []
    names = ("prompt_id,k,model,kind,t_start,trunk,branch,x0_key,m3,centroid_hz,rolloff85_hz,hf_ratio,bw30_hz,peak,rms,silent,"
             "seed,eps_seed,step_seed,steps,path,sha256").split(",")

    def add(p, kind, j, t, b, r, c):                    # exactly the columns of the real file
        rows.append(dict(zip(names, (f"x_dev_{p:03d}", 0, f"g1b_{kind}", kind, t, j, b, f"x_dev_{p:03d}_j{j}", repr(float(r)), repr(float(c)),
                                     900.0, 1e-5, 1400.0, 0.9, 0.1, 0, len(rows), "" if kind == "trunk" else 1, 2 if kind == "sde" else "",
                                     100 if kind == "sde" else 50, "audio/x.wav", "0" * 64))))
    for p, j in itertools.product(range(48), range(4)):
        add(p, "trunk", j, "trunk", "", d["trunk_r"][p, j], d["trunk_c"][p, j])
        for l, t in enumerate(("0.8", "0.6", "0.4")):
            add(p, "ode", j, t, 0, d["ode_r"][p, j, l], d["ode_c"][p, j, l])
        for b in range(2 if j < 2 else 0):
            add(p, "sde", j, "0.6", b, d["sde_r"][p, j, b], d["sde_c"][p, j, b])
    return pool, rows


def run(tmp, pool, rows, colmap=CM, boot=200, out="out"):
    tmp = Path(tmp)
    for name, rr in (("pool.csv", pool), ("g1b.csv", rows)):
        with open(tmp / name, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rr[0]))
            w.writeheader()
            w.writerows(rr)
    (tmp / "cm.json").write_text(json.dumps(colmap), encoding="utf-8")
    err, sout = io.StringIO(), io.StringIO()
    with contextlib.redirect_stderr(err), contextlib.redirect_stdout(sout):
        rc = g.main(["--pool", str(tmp / "pool.csv"), "--g1b", str(tmp / "g1b.csv"), "--colmap", str(tmp / "cm.json"),
                     "--out", str(tmp / out), "--boot", str(boot)])
    res = json.loads((tmp / out / "g1b_result.json").read_text(encoding="utf-8")) if rc == 0 else None
    assert "NaN" not in json.dumps(res) and "Infinity" not in json.dumps(res)
    return rc, res, err.getvalue(), sout.getvalue()


CELLS = {"trunk": {"trunk": 192}, "ode": {"0.8": 192, "0.6": 192, "0.4": 192}, "sde": {"0.6": 192}}


@test("T5a clean input: 960 rows in the real layout, pool filter, CSV path equals direct call, summary <= 80 lines")
def _():
    pr, pc, d = world()
    pool, rows = rows_of(pr, pc, d)
    assert len(rows) == 960
    with tempfile.TemporaryDirectory() as tmp:
        rc, r, err, out = run(tmp, pool, rows)
    assert rc == 0, err
    direct = json.loads(json.dumps(g.analyse(pr, pc, d, boot=200)))
    assert all(r[k] == v for k, v in direct.items())
    assert r["validity"]["C2"]["complete_A"] == {"0.8": 192, "0.6": 192, "0.4": 192} and r["validity"]["C2"]["complete_B"] == 96
    assert {k: {l: c["expected"] for l, c in x.items()} for k, x in r["clips"]["by_kind_and_level"].items()} == CELLS
    assert out.isascii() and len(out.splitlines()) <= 80 and out.startswith("P1 (primary)")
    pos = [out.index(s) for s in ("P1 (primary)", "VR(0.6) = ", "  lin: Q_r(0.6)", "  exp: Q_r", "  om4: Q_r", "L_min", "P1n (secondary", "R3_CHECK: ", "C1 ")]
    assert pos == sorted(pos)
    return f"{len(out.splitlines())} summary lines, verdict {r['verdict']}"


@test("T5b missing and silent clips, completeness for A and B, counts per kind and level, UNTESTABLE via C2 and via C1")
def _():
    pr, pc, d = world()
    pool, rows = rows_of(pr, pc, d)
    key = lambda r: (r["prompt_id"], r["kind"], r["trunk"], r["t_start"], r["branch"])
    rr = copy.deepcopy(rows)
    for r in rr:                                       # silent trunks (3 A cells each; 1 B cell for trunk 1), a silent ODE clip
        if key(r) in (("x_dev_003", "trunk", 1, "trunk", ""), ("x_dev_004", "trunk", 3, "trunk", "")):
            r.update(silent="1", centroid_hz="", rolloff85_hz="nan", hf_ratio="", bw30_hz="inf")
        if key(r) == ("x_dev_005", "ode", 0, "0.6", 0):
            r.update(silent="True", m3="nan", centroid_hz="nan")
    rr = [r for r in rr if key(r) != ("x_dev_007", "sde", 1, "0.6", 1)]     # one missing branch
    with tempfile.TemporaryDirectory() as tmp:
        rc, r, err, _o = run(tmp, pool, rr)
        assert rc == 0, err
        c2, c = r["validity"]["C2"], r["clips"]["by_kind_and_level"]
        assert c2["complete_A"] == {"0.8": 190, "0.6": 189, "0.4": 190} and c2["complete_B"] == 94 and r["validity"]["valid"], c2
        assert c["trunk"]["trunk"] == {"expected": 192, "missing": 0, "silent": 2, "unusable": 2}
        assert c["ode"]["0.6"]["silent"] == 1 == c["sde"]["0.6"]["missing"] == c["sde"]["0.6"]["unusable"] and c["ode"]["0.8"]["unusable"] == 0
        drop = lambda n, kind, t: [r for r in rows if not (r["kind"] == kind and r["t_start"] == t and r["trunk"] == 0 and r["branch"] == 0 and int(r["prompt_id"][-3:]) < n)]
        for n, kind, t, valid in ((9, "ode", "0.4", True), (10, "ode", "0.4", False), (4, "sde", "0.6", True), (5, "sde", "0.6", False)):
            rc, r, err, _o = run(tmp, pool, drop(n, kind, t))      # one level or part B alone decides
            assert rc == 0 and r["validity"]["C2"]["pass"] == valid and r["validity"]["C1"]["pass"], err
            assert (r["verdict"] == "UNTESTABLE") != valid
        labels = [x["label"] for x in r["secondary"].values()] + [r["P1"]["R3_CHECK"]["label"], r["P1"]["P1n"]["label"], r["P2"]["0.6"]["T4"]]
        labels += [x["label"] for q in r["P2"].values() for k in ("upper", "lower_reward", "lower_om4_reward") for x in q.get(k, {}).values()]
        labels += [x["P1n"]["label"] for x in r["secondary"].values()]
        assert {x["label"] for x in r["secondary_centroid"]} == {"NOT_INTERPRETED"}
        assert set(labels) == {"UNTESTABLE"} and r["P1"]["weights"]["lin"]["z"] is not None and set(r["flags"]) >= {"A1_ODE", "A1_SDE"}
        off = [dict(r, m3=float(r["m3"]) + 0.5) if r["kind"] == "trunk" else r for r in rows]
        rc, r, err, _o = run(tmp, pool, off)
        assert rc == 0 and r["verdict"] == "UNTESTABLE" and not r["validity"]["C1"]["pass"] and r["validity"]["C2"]["pass"]


@test("T5c degenerate input never crashes: a level missing, all sde missing, all clips silent, one row, constant scores")
def _():
    pr, pc, d = world()
    pool, rows = rows_of(pr, pc, d)
    cases = {"no ode 0.6": [r for r in rows if not (r["kind"] == "ode" and r["t_start"] == "0.6")],
             "no sde": [r for r in rows if r["kind"] != "sde"], "all silent": [dict(r, silent=1, m3="", centroid_hz="") for r in rows],
             "one row": rows[:1], "constant": [dict(r, m3=1.0, centroid_hz=1000.0) for r in rows],
             "pool mean": [dict(r, m3=repr(float(pr[int(r["prompt_id"][-3:])].mean()))) for r in rows],
             "huge": [dict(r, m3=1e6) for r in rows]}
    with tempfile.TemporaryDirectory() as tmp:
        for name, rr in cases.items():
            rc, r, err, out = run(tmp, pool, rr)
            assert rc == 0 and r["verdict"] == "UNTESTABLE" and out, f"{name}: {err}"
    return f"{len(cases)} cases"


@test("T5d rejected inputs exit with code 2 and write nothing")
def _():
    pr, pc, d = world()
    pool, rows = rows_of(pr, pc, d)
    ed = lambda i, **k: rows[:i] + [dict(rows[i], **k)] + rows[i + 1:]       # rows 0-5: trunk, ode x 3, sde x 2 of trunk 0
    j2 = next(i for i, r in enumerate(rows) if r["kind"] == "ode" and r["trunk"] == 2)
    cases = {"duplicate trunk": (pool, rows + [rows[0]], "duplicate"), "duplicate sde": (pool, ed(5, branch=0), "duplicate"),
             "duplicate ode": (pool, ed(2, t_start="0.80"), "duplicate"),
             "kind": (pool, ed(0, kind="base"), "unknown kind"), "prompt": (pool, ed(0, prompt_id="x_dev_048"), "unknown prompt"),
             "ode level": (pool, ed(1, t_start="0.7"), "unknown level"), "ode level text": (pool, ed(1, t_start="trunk"), "finite"),
             "trunk level": (pool, ed(0, t_start="0.6"), "trunk row"), "trunk branch": (pool, ed(0, branch="0"), "trunk row"),
             "sde at 0.8": (pool, ed(4, t_start="0.8"), "unexpected sde"), "sde at 0.4": (pool, ed(4, t_start="0.4"), "unexpected sde"),
             "sde trunk 2": (pool, ed(4, trunk=2), "unexpected sde"), "sde trunk 3": (pool, rows + [dict(rows[4], trunk=3)], "unexpected sde"),
             "silent unexpected sde": (pool, ed(4, trunk=2, silent=1), "unexpected sde"),
             "sde branch": (pool, ed(4, branch=2), "branch"), "sde branch empty": (pool, ed(4, branch=""), "branch"),
             "ode branch": (pool, ed(1, branch=1), "branch"), "trunk index 4": (pool, ed(0, trunk=4), "trunk index"),
             "trunk index -1": (pool, ed(j2, trunk=-1), "trunk index"), "trunk index 0.5": (pool, ed(0, trunk=0.5), "trunk index"),
             "score": (pool, ed(0, m3=""), "finite"), "score nan": (pool, ed(4, m3="nan"), "finite"), "centroid inf": (pool, ed(1, centroid_hz="inf"), "finite"),
             "silent flag": (pool, ed(0, silent="maybe"), "silent flag"), "silent empty": (pool, ed(0, silent=""), "silent flag"),
             "31 pool clips": (pool[1:], rows, "exactly 32"), "33 pool clips": (pool + [dict(pool[0], k=32)], rows, "exactly 32"),
             "duplicate pool": (pool + [pool[0]], rows, "duplicate"), "pool prompt": ([r for r in pool if r["prompt_id"] != "x_dev_047"], rows, "exactly 32"),
             "pool nan": ([dict(pool[0], m3="nan")] + pool[1:], rows, "finite")}
    with tempfile.TemporaryDirectory() as tmp:
        for name, (p, r, word) in cases.items():
            rc, _r, err, _o = run(tmp, p, r)
            assert rc == 2 and word in err, f"{name}: rc {rc}, {err!r}"
        for col in ("trunk", "silent", "branch", "m3"):
            rc, _r, err, _o = run(tmp, pool, [{k: v for k, v in r.items() if k != col} for r in rows])
            assert rc == 2 and "missing columns" in err
        cm = copy.deepcopy(CM)
        del cm["g1b"]["columns"]["silent"]
        assert run(tmp, pool, rows, cm)[0] == 2
        assert run(tmp, pool, rows)[0] == 0
        path = Path(tmp) / "g1b.csv"                    # a truncated last line
        path.write_text(path.read_text(encoding="utf-8").rstrip()[:-80], encoding="utf-8")
        (Path(tmp) / "new").mkdir()
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            for f in ("g1b.csv", "absent.csv"):
                rc = g.main(["--pool", f"{tmp}/pool.csv", "--g1b", f"{tmp}/{f}", "--colmap", f"{tmp}/cm.json", "--out", f"{tmp}/new"])
                assert rc == 2 and not list((Path(tmp) / "new").iterdir())
    return f"{len(cases) + 7} cases"


@test("T5e colmap with other column names, value encodings, number formats and shuffled rows gives the same estimates")
def _():
    pr, pc, d = world()
    pool, rows = rows_of(pr, pc, d)
    names = dict(prompt_id="pid", kind="role", trunk="j", t_start="t0", branch="b", m3="m3_score", centroid_hz="cen", silent="is_silent")
    kv = {"trunk": "fresh", "ode": "ode_regen", "sde": ["sde_a", "sde_b"]}
    alt = []
    for i in np.random.default_rng(0).permutation(len(rows)):
        r = {k: rows[i][k] for k in names}
        r["silent"] = "ok"
        r["kind"] = kv[r["kind"]] if r["kind"] != "sde" else kv["sde"][int(r["branch"])]
        r["trunk"] = f"{r['trunk']}.0"
        r["t_start"], r["branch"] = ("none", "-") if r["kind"] == "fresh" else (f"{float(r['t_start']) + 1e-7:.9f}", f"{r['branch']}.0")
        alt.append({names[k]: v for k, v in r.items()})
    pn = dict(prompt_id="P", k="idx", model="arm", m3="M", centroid_hz="C")
    apool = [{pn[k]: v for k, v in r.items()} for r in pool[::-1]]
    cm = {"pool": pn, "g1b": {"columns": names, "kind_values": kv, "silent_values": ["SILENT"], "not_silent_values": ["ok"],
                              "trunk_t_start_values": ["none"], "trunk_branch_values": ["-"]}}
    with tempfile.TemporaryDirectory() as tmp:
        rc, a, err, _o = run(tmp, pool, rows)
        rc2, b, err2, _o = run(tmp, apool, alt, cm)
        assert rc == rc2 == 0, err + err2
        assert a["estimates"] == b["estimates"] and a["P1"] == b["P1"]


# ------------------------------------------------------------------------------------------------------------- T6
@test("T6 om4 against a brute-force triple loop, |advantage| <= sqrt(3), leave-one-out, eta*")
def _():
    rng = np.random.default_rng(16)
    pool = np.append(rng.normal(3, 0.6, 8), [3.0, 3.0, 3.0])                # with ties
    xs = np.array([2.0, 3.0, 9.0, np.nan])

    def brute(x, ref):
        v = []
        for a in range(len(ref)):
            for b in range(a + 1, len(ref)):
                for c in range(b + 1, len(ref)):
                    q = np.array([x, ref[a], ref[b], ref[c]])
                    v.append(min(5.0, max(-5.0, (x - q.mean()) / (np.sqrt(((q - q.mean()) ** 2).mean()) + 1e-4))))
        assert max(map(abs, v)) <= np.sqrt(3)
        return np.mean(v)

    om, loo = g.om4_prompt(pool, xs)
    assert np.allclose(om[:3], [brute(x, pool) for x in xs[:3]], atol=1e-12, rtol=0) and np.isnan(om[3])
    assert np.allclose(loo, [brute(pool[k], np.delete(pool, k)) for k in range(len(pool))], atol=1e-12, rtol=0)
    assert not np.allclose(loo, g.om4_prompt(pool, pool)[0], atol=1e-3)
    assert abs(loo.mean()) < 1e-12                     # group advantages sum to zero, so the centring term is zero
    assert np.abs(g.om4_prompt(rng.normal(0, 1, 32), np.array([-1e6, 1e6]))[0]).max() <= np.sqrt(3)
    pr = rng.normal(0, 0.63, (48, 32)) + rng.normal(0, 1, (48, 1))
    eta, _g = g.solve_eta(pr)
    lhs = np.mean([(r * np.exp(eta * r)).sum() / np.exp(eta * r).sum() - r.mean() for r in pr])
    assert abs(lhs - 0.6072979553) < 1e-8, lhs
    try:
        g.solve_eta(pr * 0.01)
        raise AssertionError("unreachable target accepted")
    except g.InputError:
        pass
    return f"eta* = {eta:.4f}, residual {lhs - 0.6072979553:.1e}"


REAL_POOL = (Path(os.environ["G1B_POOL"]) if "G1B_POOL" in os.environ
             else HERE.joinpath("..", "..", "..", "..", "tmp", "expr4_report_20261221", "data", "X06_bonpool", "per_clip.csv"))


@test("T6b kappa of sec. 5 from the real pool, and kappa^2 times the bounds")
def _():
    c = g.C
    for m, src in (("L_low_om", "L_low"), ("L_direct_om", "L_direct")):
        assert set(c["r2_lower_om4"][m]) == set(c["r2_lower"][src])
    if not REAL_POOL.is_file():
        assert "G1B_POOL" not in os.environ, "G1B_POOL is set but is not a file; kappa was NOT recomputed"
        raise Skip("needs the pool file; set G1B_POOL")
    assert g.sha256(REAL_POOL) in (HERE / "G1B_PREREG.md").read_text(encoding="utf-8")
    pr, _c = g.load_pool(REAL_POOL, CM)
    o = np.stack([g.om4_prompt(r, r[:1])[1] for r in pr])
    x, y = pr - pr.mean(1, keepdims=True), o - o.mean(1, keepdims=True)
    kappa = (x * y).sum() / np.sqrt((x ** 2).sum() * (y ** 2).sum())
    assert x.size == 1536 and abs(kappa - c["kappa"]) < 1e-6 and abs(kappa ** 2 - c["kappa2"]) < 1e-6, kappa
    for m, src in (("L_low_om", "L_low"), ("L_direct_om", "L_direct")):
        for lk, v in c["r2_lower_om4"][m].items():
            assert abs(kappa ** 2 * c["r2_lower"][src][lk] - v) < 1e-6, (m, lk)
    return f"kappa = {kappa:.8f}, kappa^2 = {kappa ** 2:.8f}"


# ------------------------------------------------------------------------------------------------------------- T7
@test("T7a determinism: byte-identical JSON except the time field")
def _():
    pool, rows = rows_of(*world())
    with tempfile.TemporaryDirectory() as tmp:
        texts = []
        for _i in range(2):
            assert run(tmp, pool, rows)[0] == 0
            b = (Path(tmp) / "out" / "g1b_result.json").read_text(encoding="utf-8")
            texts.append(re.sub(r'"utc_time": "[^"]*"', '"utc_time": ""', b))
    assert texts[0] == texts[1] and '"utc_time": ""' in texts[0]


@test("T7b constants equal the numbers in G1B_PREREG.md")
def _():
    txt = (HERE / "G1B_PREREG.md").read_text(encoding="utf-8")

    def find(pat, where, name):                         # patterns and sentences are matched on normalised white space
        m = re.search(pat, where)
        assert m, f"not found in G1B_PREREG.md: {name}"
        return m
    s5 = txt.split("## 5.")[1].split("## 6.")[0]
    num = r"(-?\d+\.\d+)"
    cell = rf"{num} \[{num}, {num}\]"
    tab = re.findall(rf"^\| (\w+)[^|]*\| {cell} \| {cell} \|", s5, re.M)
    assert len(tab) == 4
    doc = {t[0]: {"m3": [float(x) for x in t[1:4]], "centroid": [float(x) for x in t[4:7]]} for t in tab}
    assert doc == g.C["g2"], doc
    flat = " ".join(s5.split())
    find(re.escape("Values at t = 0.4 / 0.6 / 0.8"), flat, "Values at t = 0.4 / 0.6 / 0.8")
    lv, U, L = ("0.4", "0.6", "0.8"), g.C["r2_upper"], g.C["r2_lower"]
    trip = r"([\d.]+\d) / ([\d.]+\d) / ([\d.]+\d)"
    get = lambda pat: dict(zip(lv, map(float, find(pat, flat, pat).groups())))
    assert get(rf"U_tilt = {trip}") == U["U_tilt"] and get(rf"L_low = {trip}") == L["L_low"]
    nft = {f"U_nft_bg{b}": dict(zip(lv, map(float, v))) for *v, b in re.findall(trip + r" \(background (?:variance )?([\d.]+)\)", flat)}
    assert nft == {k: v for k, v in U.items() if k != "U_tilt"} and len(nft) == 3
    m = find(r"L_direct = ([\d.]+) = ([\d.]+)\^2 \(t = 0.6 only\)", flat, "L_direct = ... (t = 0.6 only)")
    assert L["L_direct"] == {"0.6": float(m[1])} and float(m[2]) == g.C["g2"]["high06"]["m3"][1]
    assert round(float(m[2]) ** 2, 7) == L["L_direct"]["0.6"] and set(L) == {"L_low", "L_direct"}
    for lk in lv:                                       # L_low = (1 - upper end of the low-gate M3 fraction)^2
        assert round((1 - g.C["g2"]["low0" + lk[-1]]["m3"][2]) ** 2, 7) == L["L_low"][lk]
    assert "(upper - lower)/3.92" in flat and g.C["se_divisor"] == 3.92
    O = g.C["r2_lower_om4"]
    assert get(rf"L_low_om = {trip}") == O["L_low_om"] and set(O) == {"L_low_om", "L_direct_om"}
    assert {"0.6": float(find(r"L_direct_om = ([\d.]+\d)", flat, "L_direct_om = ...")[1])} == O["L_direct_om"]
    m = find(r"kappa = ([\d.]+\d), kappa\^2 = ([\d.]+\d)", flat, "kappa = ..., kappa^2 = ...")
    assert (float(m[1]), float(m[2])) == (g.C["kappa"], g.C["kappa2"])
    m = find(r"M3 \+([\d.]+) \[(-[\d.]+), ([\d.]+)\]", flat, "additivity defect of M3")
    assert [float(x) for x in m.groups()] == g.C["additivity_defect_m3"]
    f = " ".join(txt.split())
    for s in (f"= {g.C['eta_target_gain']} (the control", "bisection on [0, 20], tolerance 1e-10", "(std4 + 1e-4), -5, 5)", "10000 resamples of the 48 prompts",
              "default_rng(20261225)", "more than 1 % of resamples", "<= 0.35", "in [0.55, 1.60]", "at least 95 % of the 192 part-A cells",
              "(183 or more)", "at least 95 % of the 96 part-B cells (92 or more)", "|d_ode(t)| > 0.25", "|d_sde| > 0.25",
              "VR(t) lies entirely outside [0.80, 1.25]", "of D lies entirely outside [0.80, 1.25]", "(Q_r(0.6; w) - 0.9613860666)", "(Qn_r(0.6; w) - 0.9613860666)",
              "ADAPTER_ABOVE_SELECTION if all three are < -1.96;", "ADAPTER_BELOW_SELECTION if all three are > 1.96;",
              "SELECTION_CONSISTENT if all three are in [-1.96, 1.96];", "REJECTED if z_om4 > 1.96; else NOT_REJECTED",
              "or if it is REJECTED and zn_om4 is not > 1.96", "zn_om4 is not > 1.96; the suffix is attached to NO_TEST as well",
              "Suffix _A1FLAG if A1_ODE(0.6) is raised, or if the 95 % interval of VR(0.6) does not contain 1 (a missing interval counts as not containing 1), or if the label is ADAPTER_ABOVE_SELECTION or ADAPTER_BELOW_SELECTION and L(zn_lin, zn_exp, zn_om4) is not the same label (also when a Qn_r is UNSTABLE). The suffix is attached to NO_TEST as well.",
              "Suffix _A1FLAG if A1_ODE(0.6) is raised, or if the 95 % interval of VR(0.6) does not contain 1 (a missing interval counts as not containing 1), or if it is REJECTED",
              "Suffix _A1FLAG if A1_ODE(0.6) is raised or if the 95 % interval of VR(0.6) does not contain 1 (a missing interval counts as not containing 1); the suffix is attached to NO_TEST as well",
              "every label is UNTESTABLE, without suffix", "or d_ode(t) cannot be computed", "(with the same conditions on T3 and A1_SDE)",
              "A comparison is NO_TEST if any statistic it uses at that level is UNSTABLE.",
              "L_low_om(0.6) = 0.7922209 and L_direct_om = 0.8066806", "T3 has an interval, and neither T3_VIOLATED nor A1_SDE is raised",
              "OPEN_CONFLICT if RESP and BEL; RESPECTED if only RESP; BELOW if only BEL; else OPEN", "Levels t0 in {0.8, 0.6, 0.4}",
              "J = 4 new base samples per prompt, trunk index 0-3", "only t0 = 0.6 and trunks 0 and 1, B = 2"):
        find(re.escape(" ".join(s.split())), f, s)
    c = g.C
    assert (c["eta_bracket"], c["eta_tol"], c["om4_eps"], c["om4_clip"], c["boot"], c["seed"], c["unstable_fraction"]) == ([0, 20], 1e-10, 1e-4, 5, 10000, 20261225, 0.01)
    assert (c["c1_max_abs_mean"], c["c1_var_range"], c["c2_min_complete"], c["flag_shift"], c["flag_ratio_range"], c["z_crit"]) == (0.35, [0.55, 1.6], 0.95, 0.25, [0.8, 1.25], 1.96)
    assert (c["n_prompts"], c["n_pool"], c["n_trunk"], c["n_sde_trunk"], c["n_branch"], c["levels"], c["sde_level"]) == (48, 32, 4, 2, 2, [0.8, 0.6, 0.4], 0.6)


# ------------------------------------------------------------------------------------------------------------- T8
@test("T8 independent plain-loop recomputation of all estimators and of the bootstrap, with missing clips")
def _():
    pr, pc, d = world(31)
    pr, pc, d = pr[:7], pc[:7], {k: v[:7].copy() for k, v in d.items()}
    for q in "rc":
        d["trunk_" + q][1, 0] = d["ode_" + q][2, 1, 1] = d["sde_" + q][3, 0, 1] = np.nan
    eta = 1.5
    per = g.per_prompt(pr, pc, d, eta)
    boot = 40
    got = g.bootstrap(per, 32, boot, 5)
    OM = [g.om4_prompt(pr[p], np.r_[d["trunk_r"][p], d["sde_r"][p].ravel()]) for p in range(7)]     # checked in T6
    cov = lambda x, y: ((x - x.mean()) * (y - y.mean())).sum() / 31

    def brute(ps):
        E = {}
        Vb = np.mean([cov(pr[p], pr[p]) for p in ps])
        slope = np.sum([cov(pc[p], pr[p]) for p in ps]) / np.sum([cov(pr[p], pr[p]) for p in ps])
        fin = lambda *a: all(np.isfinite(x) for x in a)
        tr = [(p, j) for p in ps for j in range(4) if fin(d["trunk_r"][p, j])]
        dev = [d["trunk_r"][p, j] - pr[p].mean() for p, j in tr]
        E["C1_mean"] = np.mean([v / np.sqrt(cov(pr[p], pr[p])) for v, (p, _j) in zip(dev, tr)])
        E["C1_var"] = np.mean(np.square(dev)) / Vb - 1 / 32
        for l, lk in enumerate(g.LK):
            A = [(p, j) for p, j in tr if fin(d["ode_r"][p, j, l])]
            for sel in g.SELECTIONS:
                for y, pool in (("r", pr), ("c", pc)):
                    N = Dn = 0
                    for p, j in A:
                        x = d["trunk_r"][p, j]
                        w = {"lin": x - pr[p].mean(), "exp": np.exp(eta * x) / np.exp(eta * pr[p]).mean() - 1,
                             "om4": OM[p][0][j] - OM[p][1].mean(), "eqp": (x - pr[p].mean()) / cov(pr[p], pr[p])}[sel]
                        N += (d["ode_" + y][p, j, l] - pool[p].mean()) * w
                        Dn += (d["trunk_" + y][p, j] - pool[p].mean()) * w
                    E[f"Qhat_{y}|{sel}|{lk}"] = N / Dn
                    E[f"Q_{y}|{sel}|{lk}"] = N / Dn + (N / Dn - 1) / 32
            o, t = [np.array([d[k][(p, j, l) if k == "ode_r" else (p, j)] - pr[p].mean() for p, j in A]) for k in ("ode_r", "trunk_r")]
            h = (o ** 2).sum() / (t ** 2).sum()
            E[f"VR|{lk}"] = h + (h - 1) / 32
            E[f"rho_r|{lk}"] = E[f"Q_r|lin|{lk}"] / np.sqrt(E[f"VR|{lk}"])
            E.update({f"Qn_r|{s}|{lk}": E[f"Q_r|{s}|{lk}"] / E[f"VR|{lk}"] ** 0.5 for s in g.SELECTIONS})
            E[f"R2_lo|{lk}"] = E[f"Q_r|lin|{lk}"] ** 2 / E[f"VR|{lk}"]
            E[f"d_ode|{lk}"] = np.mean(o - t) / np.sqrt(Vb)
            E[f"d_ode_centroid_hz|{lk}"] = np.mean([d["ode_c"][p, j, l] - d["trunk_c"][p, j] for p, j in A])
            E[f"K_hi|{lk}"] = E[f"Q_c|lin|{lk}"] / E[f"Q_r|lin|{lk}"]
            E[f"K_lo|{lk}"] = (1 - E[f"Q_c|lin|{lk}"]) / (1 - E[f"Q_r|lin|{lk}"])
            if lk != "0.6":
                continue
            B = [(p, j) for p, j in tr if j < 2 and fin(*d["sde_r"][p, j])]
            for q in "rco":
                if q == "o":
                    f = lambda p, j: np.r_[OM[p][0][j], OM[p][0][4:].reshape(2, 2)[j]] - OM[p][1].mean()
                    V = np.mean([cov(OM[p][1], OM[p][1]) for p in ps]) * (31 / 32) ** 2
                else:
                    pool = {"r": pr, "c": pc}[q]
                    f = lambda p, j: np.r_[d["trunk_" + q][p, j], d["sde_" + q][p, j]] - pool[p].mean()
                    V = np.mean([cov(pool[p], pool[p]) for p in ps])
                X = np.array([f(p, j) for p, j in B])
                m, Wm = X[:, 1:].mean(1), np.mean((X[:, 1] - X[:, 2]) ** 2 / 2)
                z = X[:, 0] - m
                E[f"R2_br_{q}|{lk}"] = 1 - Wm / V
                E[f"R2_tr_{q}|{lk}"] = 1 - (np.mean(z ** 2) - Wm / 2) / V
                E[f"R2_ex_{q}|{lk}"] = 1 - np.mean(X.var(1, ddof=1)) / V
                E[f"R2_cov_{q}|{lk}"] = np.mean(X[:, 0] * m) / V - 1 / 32
                E[f"D_{q}|{lk}"] = np.mean(z ** 2) / (1.5 * Wm)
                E[f"d_sde_{q}|{lk}"] = np.mean(-z) / np.sqrt(V)
                E[f"TVR_{q}|{lk}"] = np.mean(X[:, 1:] ** 2) / V - 1 / 32
            Q, R2 = E[f"Q_r|lin|{lk}"], E[f"R2_ex_r|{lk}"]
            E.update({f"T3|{lk}": R2 - E[f"R2_lo|{lk}"], f"T4|{lk}": Q - R2})
            dr, dc = [np.array([d["sde_" + q][p, j, 0] - d["sde_" + q][p, j, 1] for p, j in B]) for q in "rc"]
            E[f"branch_slope_rel|{lk}"] = (dr * dc).sum() / (dr ** 2).sum() / slope
        for s in ("lin", "exp", "om4"):
            E[f"DQ_hi|{s}"] = E[f"Q_r|{s}|0.4"] - E[f"Q_r|{s}|0.6"]
            E[f"DQ_lo|{s}"] = E[f"Q_r|{s}|0.6"] - E[f"Q_r|{s}|0.8"]
        return E

    point = brute(range(7))
    for k, v in point.items():
        assert abs(got[k]["value"] - v) < 1e-9 * max(1, abs(v)), f"{k}: {got[k]['value']} vs {v}"
    idx = np.random.default_rng(5).integers(0, 7, size=(boot, 7))
    bs = [brute(i) for i in idx]
    for k in point:
        v = np.array([b[k] for b in bs])
        assert abs(got[k]["boot_sd"] - v.std(ddof=1)) < 1e-8 * max(1, v.std(ddof=1)), k
        if got[k]["ci95"]:
            assert np.allclose(got[k]["ci95"], np.percentile(v, [2.5, 97.5]), rtol=1e-8), k
    return f"{len(point)} estimators, {boot} resamples"


@test("T9 --selftest, usage errors")
def _():
    with contextlib.redirect_stdout(io.StringIO()):
        assert g.main(["--selftest"]) == 0
    with contextlib.redirect_stderr(io.StringIO()):
        try:
            g.main(["--pool", "x"])
            raise AssertionError("incomplete arguments accepted")
        except SystemExit as e:
            assert e.code == 2
    src = (HERE / "g1b_analyze.py").read_text(encoding="utf-8")
    assert not re.search(r"^\s*(import|from)\s+(scipy|pandas)", src, re.M) and "np.random.seed" not in src


@test("T10 package files: ASCII, LF, no absolute path")
def _():
    names = ("g1b_analyze.py", "test_g1b_analyze.py", "g1b_colmap.json", "g1b_power.py")
    for name in names:
        if name == "g1b_power.py" and not (HERE / name).exists():
            continue
        b = (HERE / name).read_bytes()
        assert b.isascii() and b"\r" not in b and b.endswith(b"\n"), name
        assert not re.search(rb"[A-Za-z]:[\\/](?!/)[A-Za-z]|/(home|Users|mnt|work|data)/", b.replace(rb"|/(home|Users|mnt|work|data)/", b"")), name


if __name__ == "__main__":
    bad = RESULTS.count(False)
    skip = f" ({len(SKIPPED)} skipped: {'; '.join(SKIPPED)})" if SKIPPED else ""
    print((f"ALL {len(RESULTS)} TESTS PASSED" if not bad else f"{bad} OF {len(RESULTS)} TESTS FAILED") + skip)
    sys.exit(bool(bad))
