"""CPU tests of g2_analyze.py (synthetic data only).   python test_g2_analyze.py"""
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

import g2_analyze as G

rng = np.random.default_rng(7)


def close(a, b, tol=1e-9):
    return abs(a - b) <= tol


# ---- 1. comparator ------------------------------------------------------------------------------------------------
y = np.array([[0, .25, .5, .75, 1.0]])
c = G.comparator(y, [0.3]); assert c["branch"][0] == 1 and c["j"][0] == 1 and close(c["w"][0], 0.2) and close(c["lam"][0], 0.3)
assert G.comparator(y, [0.0])["branch"][0] == 0 and G.comparator(y, [-0.2])["branch"][0] == 0
c = G.comparator(y, [1.2]); assert c["branch"][0] == 2 and c["j"][0] == 4 and close(G.at(y, c)[0], 1.0)
c = G.comparator(y, [1.0]); assert c["branch"][0] == 1 and close(c["lam"][0], 1.0)            # exactly the maximum: on the line
u = np.array([[0, .5, .9, 1.0, .8]])                                                        # inverted U
c = G.comparator(u, [0.95]); assert c["branch"][0] == 1 and close(c["lam"][0], 0.625)
c = G.comparator(u, [1.05]); assert c["branch"][0] == 2 and c["j"][0] == 3 and close(c["lam"][0], 0.75)
c = G.comparator(u, [0.85]); assert c["branch"][0] == 1 and close(c["lam"][0], 0.25 + 0.25 * 0.875)   # FIRST reach, not the descent
dip = np.array([[0, -.1, .3, .5, .6]])
c = G.comparator(dip, [0.1]); assert c["branch"][0] == 1 and close(c["lam"][0], 0.375)
v = np.array([[0., 10., 20., 30., 40.]])
assert close(G.at(v, G.comparator(y, [0.3]))[0], 12.0) and close(G.at(v, G.comparator(y, [-1]))[0], 0.0)
cb = G.comparator(np.repeat(u, 3, 0), [0.95, 1.05, -1])                                      # vectorised = row by row
assert list(cb["branch"]) == [1, 2, 0] and close(cb["lam"][0], 0.625) and cb["j"][1] == 3
print("comparator ok")

# ---- 2. FAD against an independent computation -------------------------------------------------------------------
n, nf, d = 40, 5, 6
A = rng.normal(size=(d, d))
fr, rf = rng.normal(size=(n, nf, d)) @ A, rng.normal(size=(60, nf, d)) @ A * 1.2 + 0.3
ref = G.ref_stats(rf)
got = G.fad_to_ref(G.CS(fr), np.full((1, n), 1.0 / n), ref)[0]
X, Y = fr.reshape(-1, d), rf.reshape(-1, d)
s1, s2 = np.cov(X.T, ddof=1), np.cov(Y.T, ddof=1)
ev = np.linalg.eigvals(s1 @ s2)
want = ((X.mean(0) - Y.mean(0)) ** 2).sum() + np.trace(s1) + np.trace(s2) - 2 * np.sqrt(np.clip(ev.real, 0, None)).sum()
assert abs(got - want) < 1e-8 * max(1, abs(want)), (got, want)
cnt = rng.multinomial(n, np.ones(n) / n)                                                     # a resample = repeated clips
got = G.fad_to_ref(G.CS(fr), (cnt / n)[None], ref)[0]
Xr = np.repeat(fr, cnt, 0).reshape(-1, d); s1 = np.cov(Xr.T, ddof=1)
want = ((Xr.mean(0) - Y.mean(0)) ** 2).sum() + np.trace(s1) + np.trace(s2) - 2 * np.sqrt(np.clip(np.linalg.eigvals(s1 @ s2).real, 0, None)).sum()
assert abs(got - want) < 1e-8 * max(1, abs(want)), (got, want)
print("fad ok")


# ---- 3. synthetic checkpoints -------------------------------------------------------------------------------------
def make(shape_m, shape_d, gates, n=100, idio=0.1, full=(0.6, 470.0), seed=0, with_fad=False, fad_shape=None):
    """gates: {name: (lam_g, sigma_true)}: the gate has the reward of dose lam_g and sigma x that dose's darkening."""
    r = np.random.default_rng(seed)
    e = r.standard_normal((n, 2)) * np.array([0.67, 0.8])
    per = {"base": {"m3": np.zeros(n), "cen": np.zeros(n), "cs": None}}
    arms = [(x, l, 1.0) for x, l in zip(G.NODES[1:], G.LAM[1:])] + [(x, l, s) for x, (l, s) in gates.items()]
    for x, l, s in arms:
        per[x] = {"m3": full[0] * (shape_m(l) * (1 + e[:, 0]) + idio * r.standard_normal(n)),
                  "cen": -full[1] * (s * shape_d(l) * (1 + e[:, 1]) + idio * r.standard_normal(n)), "cs": None}
    if with_fad:
        dd, nf2 = 5, 4
        base_fr = r.standard_normal((n, nf2, dd))
        per["base"]["cs"] = G.CS(base_fr)
        for x, l, s in arms:
            shift = np.zeros(dd); shift[0] = (fad_shape or (lambda q: q))(l) * (s if x in gates else 1.0)
            per[x]["cs"] = G.CS(base_fr + shift)                                         # FAD grows with the shift
        return per, G.ref_stats(r.standard_normal((n, nf2, dd)))
    return per, None


lin = lambda q: q
GT = {"low04": (0.2, 1.0), "low06": (0.4, 1.0), "low08": (0.8, 1.0), "high06": (0.6, 1.0)}


def run(per, ref=None, B=600, seed=1):
    pt, bt, _ = G.tables(per, ref, B, seed)
    return G.analyse(pt, bt)


# (a) a gate that IS a dose point: sigma = 1, never SELECTIVE
per, _ = make(lin, lin, GT, idio=0.0)
r = run(per)
s = r["gates"]["low06"]["sigma_cen"]
assert s["testable"] and r["labels"]["H4"] == "NOT_SELECTIVE", (s, r["labels"])
for k in ("up", "lo", "lin"):                                                              # linear in both: all three agree
    assert abs(s[k]["value"] - 1) < 1e-9 and abs(s[k]["ci95"][0] - 1) < 1e-6 and abs(s[k]["ci95"][1] - 1) < 1e-6, s
assert abs(r["gates"]["low06"]["dose_match"]["lambda_star"] - 0.4) < 1e-9 and not r["e1_criterion"]["met"]
# (b) clearly selective gate: sigma 0.4
per, _ = make(lin, lin, dict(GT, low06=(0.4, 0.4)), idio=0.05)
r = run(per)
assert r["labels"]["H4"] == "SELECTIVE" and r["e1_criterion"]["met"] and abs(r["gates"]["low06"]["sigma_cen"]["up"]["value"] - 0.4) < 0.08, r["gates"]["low06"]["sigma_cen"]
# (c) reviewer finding 1: CI [0.85, 0.95] is NOT "holds"; it is the small-difference sub-label of NOT_SELECTIVE
per, _ = make(lin, lin, dict(GT, low06=(0.4, 0.9)), idio=0.01)
r = run(per)
s = r["gates"]["low06"]["sigma_cen"]
assert 0.8 < s["lo"]["ci95"][0] and s["up"]["ci95"][1] < 1 and r["labels"]["H4"] == "NOT_SELECTIVE_SMALL_DIFFERENCE" and not r["e1_criterion"]["met"], s
# (d) reviewer finding 3: rho_c .30, rho_M3 .25 -> more darkening per reward than the dose line: no E1
per, _ = make(lin, lin, dict(GT, low06=(0.25, 1.2)), idio=0.02)
r = run(per)
assert abs(r["gates"]["low06"]["rho_m3"]["value"] - 0.25) < 0.03 and r["gates"]["low06"]["sigma_cen"]["lo"]["value"] > 1.05 and not r["e1_criterion"]["met"]
#     and the converse: rho_c .5 with rho_M3 .9 is selective and passes
per, _ = make(lin, lin, dict(GT, low06=(0.9, 0.55)), idio=0.02)
r = run(per)
assert r["e1_criterion"]["met"] and r["labels"]["H4"] == "SELECTIVE", (r["gates"]["low06"]["sigma_cen"], r["labels"])
# (e) gate with no reward: untestable, with the reason
per, _ = make(lin, lin, dict(GT, low06=(0.0, 1.0)), idio=0.3)
r = run(per)
s = r["gates"]["low06"]["sigma_cen"]
assert not s["testable"] and "gate dM3 CI includes 0" in s["why_untestable"] and r["labels"]["H4"] == "UNTESTABLE" and not r["e1_criterion"]["met"], s
# (f) reviewer finding 4: inverted-U dose line, gate = plain scale 0.7 (no selectivity), reward above every node:
#     sigma has no comparator (u2); D_dom compares with the argmax node (0.75), never `full`
inv = lambda q: q * (1.4 - q) / 0.4
quad = lambda q: 1.5 * q ** 2
per, ref = make(inv, lin, dict(GT, low06=(0.7, 1.0), low08=(0.7, 1.0)), idio=0.0, with_fad=True, fad_shape=quad)
r = run(per, ref)
o = r["gates"]["low08"]
assert o["dose_match"]["branch"] == 2 and r["dose_line"]["argmax_node"] == "scale075" and not r["dose_line"]["dM3_monotone"]
assert not o["sigma_cen"]["testable"] and o["sigma_cen"]["undefined_fraction"]["u2"] > 0.95 and o["sigma_cen"]["up"] == {"value": None, "ci95": [None, None]}
want = r["delta"]["low08"]["fad"]["value"] - r["delta"]["scale075"]["fad"]["value"]
assert close(o["D_dom"]["value"], want) and close(o["D_FAD_interp"]["value"], want) and want < 0
# (g) H1 / H2 / H3 labels
per, _ = make(lin, lin, {"low04": (0.2, 0.5), "low06": (0.4, 0.5), "low08": (0.8, 0.9), "high06": (0.6, 1.3)}, idio=0.02)
r = run(per)
assert r["labels"]["H1"] == "AS_PREDICTED" and r["labels"]["H2"] == "NOT_VIOLATED" and r["labels"]["H3_cen"] in ("ADDITIVE", "UNCERTAIN"), r["labels"]
per, _ = make(lin, lin, {"low04": (0.9, 1.0), "low06": (0.7, 1.0), "low08": (0.3, 1.0), "high06": (0.2, 1.0)}, idio=0.02)
r = run(per)
assert r["labels"]["H1"] == "CONTRARY" and r["labels"]["H2"] == "VIOLATED" and r["labels"]["H3_cen"] in ("ADDITIVE", "UNCERTAIN"), r["labels"]
per, _ = make(lin, lin, {"low04": (0.2, 1.0), "low06": (0.9, 1.0), "low08": (0.95, 1.0), "high06": (0.9, 1.0)}, idio=0.02)
assert run(per)["labels"]["H3_cen"] == "NON_ADDITIVE"
# (h) full LoRA does not darken: every centroid statistic is untestable
per, _ = make(lin, lambda q: 0.0 * q, GT, idio=0.3)
r = run(per)
assert r["labels"]["H1"] == r["labels"]["H2"] == r["labels"]["H3_cen"] == r["labels"]["H4"] == "UNTESTABLE" and not r["guards"]["full_dC_ci_below_0"]
# (i) convex dose line (M3 linear, darkening and FAD quadratic): pure shrinking is never selective, never E1, never USEFUL
sq = lambda q: q ** 2
for noise in (0.0, 0.05):
    for l in (0.15, 0.3, 0.65, 0.85):
        per, ref = make(lin, sq, dict(GT, low06=(l, 1.0)), idio=noise, with_fad=True, fad_shape=lin, seed=int(100 * l))
        r = run(per, ref, B=300)
        o = r["gates"]["low06"]
        assert r["labels"]["H4"] != "SELECTIVE" and not r["e1_criterion"]["met"] and o["useful"]["label"] == "NOT_USEFUL", (l, noise, o)
        if noise == 0.0:                                    # c is a power of y: the power-law comparator is exact
            s = o["sigma_cen"]
            assert s["testable"] and close(s["up"]["value"], 1.0, 1e-9) and s["lin"]["value"] < 1 - 1e-3 and s["lo"] == s["lin"], (l, s)
print("analyse ok")

# ---- 3b. sigma_rows: undefined cases, the two interpolations ------------------------------------------------------
YL = np.array([G.LAM])
sg = lambda t, dc, cc, yy=YL: {k: v[0] for k, v in G.sigma_rows(yy, cc, [t], [dc]).items() if k != "cmp"}
CQ = -400.0 * YL ** 2
assert sg(0.0, -9, CQ)["code"] == 0 and sg(-0.1, -9, CQ)["code"] == 0                                       # u0
assert sg(0.1, -9, CQ)["code"] == 1 and sg(0.125, -9, CQ)["code"] == 1 and sg(0.1251, -9, CQ)["code"] == -1  # u1 (a = Base)
assert sg(1.01, -9, CQ)["code"] == 2 and sg(1.0, -400, CQ)["code"] == -1                                     # u2
up = np.array([[0, -5., 5., 5., -300., -400.]])
q = sg(0.3, -9, up); assert q["code"] == 3 and q["c_lin"] == 5 and np.isnan(q["up"])                         # u3 (c_lin kept)
q = sg(0.1875, -9, np.array([[0, -5., 5., 5., 5., 5.]])); assert q["code"] == 3 and q["c_lin"] == 0          # c_lin = 0 is u3 too
q = sg(0.35, -30.0, CQ)
assert close(q["c_lin"], -25 * 0.6 - 100 * 0.4) and close(q["lin"], 30 / 55) and close(q["up"], 30 / (400 * 0.35 ** 2)) and q["lo"] == q["lin"]
q = sg(0.7, -200.0, np.array([[0, -5., 5., -100., -200., -400.]])); assert q["up"] >= q["lin"] >= q["lo"]
q = sg(0.45, -30.0, np.array([[0, -5., 5., -100., -200., -400.]])); assert q["code"] == -1 and q["up"] == q["lin"] == q["lo"]   # c_a > 0: no power law
R = np.random.default_rng(3)                                 # sigma_up >= sigma_lin >= sigma_lo whenever dC(g) < 0
yy = np.cumsum(np.c_[np.zeros(4000), R.uniform(.01, .4, (4000, 5))], 1)
cc = np.c_[np.zeros(4000), R.normal(-100, 80, (4000, 5))]
q = G.sigma_rows(yy, cc, R.uniform(-.1, 1.3, 4000), -R.uniform(1, 300, 4000))
k = q["code"] == -1
assert k.sum() > 1000 and (q["up"][k] >= q["lin"][k]).all() and (q["lin"][k] >= q["lo"][k]).all() and (q["up"][k] > q["lo"][k]).any()
assert np.isnan(q["up"][~k]).all() and {0, 1, 2, 3} <= set(q["code"].tolist())
for g_ in (0.5, 1.0, 2.0, 3.0):                              # c = -k y^g without noise: sigma_up or sigma_lo is exactly 1 for a pure shrink
    t = np.array([.13, .15, .3, .5, .65, .85, 1.0])
    yq = (np.array([G.LAM]) ** 0.6 * 0.6).repeat(len(t), 0)
    tt = 0.6 * t ** 0.6
    q = G.sigma_rows(yq, -300 * yq ** g_, tt, -300 * tt ** g_)
    assert np.allclose(q["up"] if g_ >= 1 else q["lo"], 1.0, atol=1e-9) and np.allclose(q["lin"], q["lo"] if g_ >= 1 else q["up"])
print("sigma ok")

# ---- 3c. decision lines, on constructed point estimates and resamples ---------------------------------------------
NB = 1000
Z = (np.arange(NB) + 0.5) / NB                               # a uniform quantile: ci() of a + b (Z - .5) is a -+ .475 b
assert np.allclose(G.ci(np.arange(1001.0)), [25, 975])


def pb(gate=None, nodes=None, res=None, cshape=None):
    """Dose line dM3 = lambda, dC = -400 lambda (or cshape), dF = lambda; gates (m3, cen, fad); res {(arm, metric): [B]}."""
    pt = {x: {"m3": l, "cen": -400.0 * l if cshape is None else float(cshape(l)), "fad": l} for x, l in zip(G.NODES, G.LAM)}
    pt.update({x: {"m3": .5, "cen": -200.0, "fad": .5} for x in G.GATES})
    for x, v in {**(nodes or {}), **(gate or {})}.items():
        pt[x] = dict(zip(("m3", "cen", "fad"), v))
    bt = {x: {m: np.full(NB, float(v)) for m, v in a.items()} for x, a in pt.items()}
    for (x, m), v in (res or {}).items():
        bt[x][m] = np.asarray(v, float)
    return G.analyse(pt, bt)


H4 = lambda r: r["labels"]["H4"]
# E1 line: the POINT of sigma_up at exactly 0.7 passes, .71 does not; .65 passes even when its CI reaches above the line
r = pb({"low06": (.5, -140.0, .5)}); assert r["gates"]["low06"]["sigma_cen"]["up"]["value"] == 0.7 and r["e1_criterion"]["met"]
r = pb({"low06": (.5, -142.0, .5)}); assert not r["e1_criterion"]["met"] and H4(r) == "SELECTIVE"
r = pb({"low06": (.5, -130.0, .5)}, res={("low06", "cen"): -130 - 80 * (Z - .5)}); assert r["e1_criterion"]["met"] and H4(r) == "UNCERTAIN"
# H4 line .8: a CI at .78 is SELECTIVE, at .82 it is the small-difference label, across the line UNCERTAIN
assert H4(pb({"low06": (.5, -156.0, .5)})) == "SELECTIVE" and H4(pb({"low06": (.5, -164.0, .5)})) == "NOT_SELECTIVE_SMALL_DIFFERENCE"
assert H4(pb({"low06": (.5, -210.0, .5)})) == "NOT_SELECTIVE" and H4(pb({"low06": (.5, -160.0, .5)}, res={("low06", "cen"): -160 - 40 * (Z - .5)})) == "UNCERTAIN"
# the two interpolations differ (convex line, T = .35: sigma_lo = .891 sigma_up): "small" needs sigma_up, "large" needs sigma_lo
cv = lambda k: pb({x: (.35, -k * 49.0, .5) for x in ("low06", "high06")}, cshape=lambda l: -400 * l * l)
r = cv(.72); s = r["gates"]["low06"]["sigma_cen"]
assert close(s["up"]["value"], .72) and close(s["lo"]["value"], .72 * 49 / 55) and s["lo"]["value"] < .7 and not r["e1_criterion"]["met"]
assert [H4(cv(k)) for k in (.75, .85, .95, 1.05)] == ["SELECTIVE", "UNCERTAIN", "NOT_SELECTIVE_SMALL_DIFFERENCE", "NOT_SELECTIVE"]
assert [cv(k)["labels"]["H4b_high06"] for k in (.95, 1.05, 1.2)] == ["CONTRADICTED", "UNCERTAIN", "AS_PREDICTED"]
r = pb({"high06": (.5, -200.0, .5)}, res={("high06", "cen"): -200 - 40 * (Z - .5)}); assert r["labels"]["H4b_high06"] == "UNCERTAIN"
# testability of sigma: each requirement alone makes it untestable (sigma itself is .4)
sel = {"low06": (.5, -80.0, .5)}
few = lambda f, bad, good: np.where(Z < f, bad, good)


def why(r):
    s = r["gates"]["low06"]["sigma_cen"]
    assert (H4(r) == "UNTESTABLE") == (not s["testable"]) == bool(s["why_untestable"]) and (s["testable"] or not r["e1_criterion"]["met"])
    assert close(s["undefined_fraction"]["total"], sum(s["undefined_fraction"][u] for u in ("u0", "u1", "u2", "u3")))
    return s["why_untestable"]


assert why(pb(sel)) == [] and pb(sel)["e1_criterion"]["met"]
w1 = why(pb(sel, res={("low06", "m3"): few(.04, -.1, .5)})); assert w1 == ["gate dM3 CI includes 0"], w1
w1 = why(pb(sel, res={("scale025", "cen"): few(.04, 900., -100.), ("scale050", "cen"): few(.04, 900., -200.)}))
assert w1 == ["dose-matched dC CI includes 0"], w1
w1 = why(pb({"low06": (.1, -80.0, .5)}, res={("low06", "m3"): few(0, 0, .5)}))
assert w1 == ["undefined point estimate: match below the smallest measured dose"], w1
for bad, u in ((.1, "u1"), (1.2, "u2")):
    w1 = why(pb(sel, res={("low06", "m3"): few(.08, bad, .5)})); assert len(w1) == 1 and "more than 5 %" in w1[0] and u + " 0.080" in w1[0], w1
    assert why(pb(sel, res={("low06", "m3"): few(.04, bad, .5)})) == []
r = pb(sel, res={("low06", "m3"): np.where(Z < .03, .1, np.where(Z > .97, 1.2, .5))}); assert "more than 5 %" in why(r)[0]     # the TOTAL counts
assert "undefined point estimate: gate dM3 above every dose node" in why(pb({"low06": (1.2, -80.0, .5)}))
assert "undefined point estimate: gate dM3 <= 0" in why(pb({"low06": (-.1, -80.0, .5)}))
r = pb(sel, cshape=lambda l: 50 * l); assert "undefined point estimate: no darkening at the matched dose" in why(r) and r["gates"]["low06"]["sigma_cen"]["undefined_fraction"]["u3"] == 1
# USEFUL
US = lambda r, x="low06": r["gates"][x]["useful"]["label"]
assert US(pb({"low06": (.6, -80.0, .4)})) == "USEFUL"                                     # dF .4 < min(.5, .75), rho .6
assert US(pb({"low06": (.6, -80.0, .55)})) == "NOT_USEFUL"                                # below the interpolation (.6), not below both doses
assert pb({"low06": (.6, -80.0, .55)})["gates"]["low06"]["D_FAD_interp"]["ci95"][1] < 0
assert US(pb({"low06": (.4, -80.0, .1)})) == "NOT_USEFUL"                                 # rho .4
assert US(pb({"low06": (.6, -80.0, .4)}, res={("low06", "fad"): .4 + .4 * (Z - .5)})) == "NOT_USEFUL"      # CI upper .59 > .5
assert US(pb({"low06": (.6, -80.0, .4)}, res={("low06", "m3"): few(.04, -.1, .6)})) == "NOT_USEFUL"        # gate dM3 CI
r = pb({"low06": (.6, -80.0, .4)}, res={("full", "m3"): 1 + 3 * (Z - .5)}); assert US(r) == "UNTESTABLE" and not r["gates"]["low06"]["rho_m3"]["testable"]
r = pb({"low06": (.1, -80.0, .05), "low04": (.1, -80.0, -.05)}); assert close(r["gates"]["low06"]["D_dom"]["value"], .05) and close(r["gates"]["low04"]["D_dom"]["value"], -.05)   # a = Base counts as 0
r = pb({"low06": (1.2, -80.0, .9)}); assert close(r["gates"]["low06"]["D_dom"]["value"], -.1) and US(r) == "USEFUL"     # above every node: only `full`
r = pb({"low06": (1.2, -80.0, .9)}, nodes={"scale075": (1.0, -300.0, .75)}); assert close(r["gates"]["low06"]["D_dom"]["value"], .15)   # tie: smallest lambda
r = pb({"low06": (1.2, -80.0, .9)}, nodes={"scale075": (1.1, -300.0, .75), "full": (1.0, -400.0, .3)}); assert close(r["gates"]["low06"]["D_dom"]["value"], .15)   # only the peak, not its right neighbour
r = pb({"low06": (-.1, -80.0, -.9)}); assert r["gates"]["low06"]["D_dom"]["value"] is None or np.isnan(r["gates"]["low06"]["D_dom"]["value"]); assert US(r) == "NOT_USEFUL"
r = pb({"low06": (.6, -80.0, .4)}, res={("low06", "m3"): few(.1, .3, .6)}); s = r["gates"]["low06"]["D_dom"]           # the segment is decided per resample
assert close(s["ci95"][1], .15) and close(s["ci95"][0], -.1) and US(r) == "NOT_USEFUL", s
r = pb({"low06": (.6, -80.0, .4)}, nodes={"scale075": (.75, -300.0, .3)}); assert close(r["gates"]["low06"]["D_dom"]["value"], .1) and r["dose_line"]["dose_fad_monotone"] is False
assert pb()["dose_line"]["dose_fad_monotone"] is True and pb(nodes={"full": (1., -400., np.nan)})["dose_line"]["dose_fad_monotone"] is None
# H1, H2, H3
L1 = lambda lo, hi, **k: pb({"low06": (.5, -400.0 * lo, .5), "high06": (.5, -400.0 * hi, .5), "low04": (.5, -10., .5), "low08": (.5, -390., .5)}, **k)["labels"]
assert L1(.4, .6)["H1"] == "AS_PREDICTED" and L1(.4, .4)["H1"] == "MIXED" and L1(.6, .6)["H1"] == "CONTRARY" and L1(.4, .55)["H1"] == "AS_PREDICTED"
assert L1(.4, .6, res={("low04", "cen"): -150 - 100 * (Z - .5)})["H2"] == "NOT_VIOLATED"          # the pair low06 - low04 straddles 0
assert L1(.4, .6, res={("low04", "cen"): -200 - 10 * (Z - .5)})["H2"] == "VIOLATED"
assert L1(.4, .6)["H3_cen"] == "ADDITIVE" and L1(.2, .3)["H3_cen"] == "NON_ADDITIVE" and L1(.2, .5, res={("low06", "cen"): -80 - 100 * (Z - .5)})["H3_cen"] == "UNCERTAIN"
# Base is resampled together with the arms: a constant offset has no sampling error, an unpaired one has
bm = np.random.default_rng(5).normal(size=50)
per = {x: {"m3": bm + l, "cen": -9 * bm - l, "cs": None} for x, l in [("base", 0.)] + [(x, .1 * i) for i, x in enumerate(G.CONDS, 1)]}
p1, b1, _ = G.tables(per, None, 200, 1); assert np.ptp(b1["full"]["m3"]) < 1e-9 and np.ptp(b1["full"]["cen"]) < 1e-9 and close(p1["full"]["m3"], .5)
per["base"]["m3"] = np.zeros(50); b1, b2, b3 = (G.tables(per, None, 200, k)[1]["full"]["m3"] for k in (1, 1, 2))
assert np.ptp(b1) > .1 and (b1 == b2).all() and not (b1 == b3).all()                               # the seed is used
print("lines ok")

# ---- 4. counting rules and the E1 decision ------------------------------------------------------------------------
mk = lambda h4="UNCERTAIN", met=False, h1="AS_PREDICTED", h2="NOT_VIOLATED", us="NOT_USEFUL": {
    "labels": {"H1": h1, "H2": h2, "H3_cen": "ADDITIVE", "H3_m3": "ADDITIVE", "H4": h4, "H4b_high06": "UNCERTAIN"},
    "gates": {x: {"useful": {"label": us if x == "low06" else "NOT_USEFUL"}} for x in G.GATES}, "e1_criterion": {"met": met}}
three = lambda k, *v: G.overall({c: mk(**{k: l}) for c, l in zip("ABC", v)}, "A")[0]
assert three("h1", "AS_PREDICTED", "AS_PREDICTED", "UNTESTABLE")["H1"] == "SUPPORTED" and three("h1", "AS_PREDICTED", "AS_PREDICTED", "MIXED")["H1"] == "UNCERTAIN"
assert three("h1", "CONTRARY", "AS_PREDICTED", "MIXED")["H1"] == "UNCERTAIN" and three("h1", "CONTRARY", "CONTRARY", "MIXED")["H1"] == "FALSIFIED"
assert three("h2", "VIOLATED", "NOT_VIOLATED", "NOT_VIOLATED")["H2"] == "NOT_VIOLATED" and three("h2", "VIOLATED", "VIOLATED", "NOT_VIOLATED")["H2"] == "VIOLATED"
ug = lambda *v: three("us", *v)["useful_gates"]["low06"]["label"]
assert ug("USEFUL", "USEFUL", "NOT_USEFUL") == ug("USEFUL", "USEFUL", "UNTESTABLE") == "CANDIDATE_MITIGATION"
assert ug("USEFUL", "NOT_USEFUL", "NOT_USEFUL") == "NOT_CANDIDATE" and ug("USEFUL", "UNTESTABLE", "UNTESTABLE") == "UNTESTABLE"
assert three("us", "USEFUL", "USEFUL", "USEFUL")["useful_gates"]["low08"]["label"] == "NOT_CANDIDATE"
ov, go, why, met = G.overall({"CTL": mk("SELECTIVE", True), "A": mk("SELECTIVE", True), "B": mk("UNCERTAIN", False)}, "CTL")
assert ov["H4"] == "SUPPORTED" and go
ov, go, why, met = G.overall({"CTL": mk("UNCERTAIN", False), "A": mk("SELECTIVE", True), "B": mk("SELECTIVE", True)}, "CTL")
assert ov["H4"] == "SUPPORTED" and not go and "control" in why
ov, go, why, met = G.overall({"CTL": mk("SELECTIVE", True), "A": mk("NOT_SELECTIVE", False), "B": mk("NOT_SELECTIVE_SMALL_DIFFERENCE", False)}, "CTL")
assert ov["H4"] == "FALSIFIED" and not go and "only" in why
ov, go, why, met = G.overall({"CTL": mk("SELECTIVE", True), "A": mk("UNTESTABLE", False), "B": mk("UNTESTABLE", False)}, "CTL")
assert ov["H4"] == "UNTESTABLE" and not go
ov, go, why, met = G.overall({"CTL": mk("SELECTIVE", True), "A": mk("NOT_SELECTIVE", False), "B": mk("UNCERTAIN", True)}, "CTL")
assert ov["H4"] == "UNCERTAIN" and go
ov, go, why, met = G.overall({"A": mk("SELECTIVE", True), "B": mk("SELECTIVE", True)}, "CTL")
assert not go and "not in the table" in why
A_ = lambda *v: {"audio": list(v)}
h = [f"h{i}" for i in range(20)]
assert G.same_audio({"base": A_(*h), "full": A_(*h[:2], *"abcdefghijklmnopqr")}, "c")["max_same_fraction"] == .1       # 10 % is allowed, 15 % is not
for f, a, b in ((G.same_audio, {"base": A_(*h), "full": A_(*h[:3], *"abcdefghijklmnopq")}, "c"), (G.same_audio, {"base": A_("a", "b"), "full": A_("c", None)}, "c"),
                (G.same_audio_across, {"A": {"full": A_(*h)}, "B": {"low06": A_(*h[:3], *"abcdefghijklmnopq")}}, None)):
    try:
        f(a, b) if b else f(a)
    except ValueError as e_:
        assert "audio" in str(e_)
    else:
        raise AssertionError("same audio not refused")
print("overall ok")

# ---- 5. end to end through the files (the three map layouts), and the error paths --------------------------------
T = Path(tempfile.mkdtemp(prefix="g2t_"))


def call(mp, out, *extra, full_boot=False):
    p = subprocess.run([sys.executable, "g2_analyze.py", str(mp), str(T / out), *([] if "--boot" in extra or full_boot else ["--boot", "300"]), *extra],
                       capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-800:]
    o = json.loads((T / out).read_text())
    assert isinstance(o["e1_go"], bool) and o["reason"].strip() and o["reason"] == o["e1_reason"] and len(o["meta"]["self_sha256"]) == 64
    if o["status"] == "ERROR":
        assert o["e1_go"] is False and o["file_hashes_verified"] is False and "overall" not in o
    elif not full_boot:                                       # a small bootstrap can never start E1
        assert o["e1_go"] is False and o["reason"].startswith("--boot 300 is below 1000") and isinstance(o["e1_go_computed"], bool)
    return o


try:
    n, nf, d = 100, 3, 6
    pids = [f"x_dev_{i:03d}" for i in range(n)]
    (T / "ext/refs/data").mkdir(parents=True); (T / "ext/refs/eval/cache/av").mkdir(parents=True)
    with open(T / "ext/refs/data/test.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["sample_id", "split"]); w.writerows([[p, "ext_view"] for p in pids])
    np.savez(T / "ext/refs/eval/cache/av/reference.npz", vggish=rng.normal(size=(n, nf, d)).astype(np.float32))
    base_fr = rng.normal(size=(n, nf, d))
    e = rng.standard_normal((n, 2)) * np.array([0.67, 0.8])

    def arm(folder, model, lam, sig=1.0, extra_model=None, audio=None, blank=False, dup=None):
        dd = T / folder; dd.mkdir(parents=True, exist_ok=True)
        m3 = -0.8 + 0.6 * lam * (1 + e[:, 0]) + 0.02 * rng.standard_normal(n)
        cen = 2000 - 470 * sig * lam * (1 + e[:, 1]) + 5 * rng.standard_normal(n)
        rows = [{"prompt_id": p, "k": 0, "model": model, "m3": m3[i], "centroid_hz": cen[i], "sha256": "" if blank and i == 7 else f"{audio or folder}-{p}"} for i, p in enumerate(pids)]
        rows += [{"prompt_id": p, "k": 1, "model": model, "m3": 7.0, "centroid_hz": 7.0, "sha256": f"{folder}-{p}-k1"} for p in pids[:5]]   # k = 1 is ignored
        keys = [f"{model}|cfg1|s50|{p}|k0" for p in pids] + [f"{model}|cfg1|s50|{p}|k1" for p in pids[:5]]
        fr = np.concatenate([base_fr + np.eye(d)[0] * lam, base_fr[:5] + 50.0])
        if extra_model:                                                   # a second model in the same folder
            rows += [{"prompt_id": p, "k": 0, "model": extra_model, "m3": 9.0, "centroid_hz": 9.0, "sha256": f"x-{p}"} for p in pids]
            keys += [f"{extra_model}|cfg1|s50|{p}|k0" for p in pids]
            fr = np.concatenate([fr, base_fr])
        if dup == "csv":
            rows, keys, fr = rows + [rows[0]], keys + [f"other|cfg1|s50|{pids[0]}|k0"], np.concatenate([fr, base_fr[:1]])
        if dup == "npz":                                                  # the same (model, prompt, k = 0) twice in the features
            rows, keys, fr = rows + [dict(rows[-1], prompt_id="zz", k=1)], keys + [keys[3]], np.concatenate([fr, base_fr[:1]])
        order = rng.permutation(len(rows))                                # the row order must not matter
        with open(dd / "per_clip.csv", "w", newline="") as f:
            w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows([rows[i] for i in order])
        np.savez(dd / "_features.npz", keys=np.array(keys)[order], vggish=fr[order].astype(np.float32))

    spec = {"ctl_s42": 0.4, "weak_s43": 0.4, "weak_s44": 1.0}
    folders = {}
    for cname, sig in spec.items():
        folders[cname] = {"base": f"ext/G2_{cname}/evd/base"}
        arm(folders[cname]["base"], "base", 0.0)
        for x, lam in zip(G.NODES[1:], G.LAM[1:]):
            arm(f"ext/G2_{cname}/evd/{x}", f"ext:{cname}:r200@{x}", lam); folders[cname][x] = f"ext/G2_{cname}/evd/{x}"
        for x, (lam, s0) in {"low04": (0.2, 1.0), "low06": (0.4, sig), "low08": (0.8, 1.0), "high06": (0.6, 1.2)}.items():
            arm(f"ext/G2_{cname}/evd/{x}", f"ext:{cname}:r200@{x}", lam, s0); folders[cname][x] = f"ext/G2_{cname}/evd/{x}"
    sha = {c: {x: {f: G.sha256(T / fo / f) for f in G.FILES} for x, fo in folders[c].items()} for c in spec}
    # layout 1 (W33_G2_MAP): relative folders + sha256, root from --root
    m1 = {"id": "W33_G2_MAP", "paths": "relative to the expr4 root", "base_condition": "base",
          "checkpoints": {c: {"item": f"G2_{c}", "folders": folders[c], "sha256": sha[c]} for c in spec}}
    (T / "m1.json").write_text(json.dumps(m1))
    o1 = call(T / "m1.json", "o1.json", "--root", str(T), "--refs", "ext/refs", "--e1-control", "ctl_s42", full_boot=True)
    assert o1["status"] == "OK" and o1["e1_go"] is True and o1["e1_go_computed"] is True and o1["meta"]["bootstrap"] == 2000 and o1["file_hashes_verified"] is True and o1["overall"]["H4"] == "SUPPORTED", (o1["reason"], o1.get("overall"))
    assert o1["checkpoints"]["weak_s44"]["labels"]["H4"].startswith("NOT_SELECTIVE") and len(o1["meta"]["map_sha256"]) == 64
    assert o1["checkpoints"]["ctl_s42"]["delta"]["full"]["fad"]["value"] > 0 and o1["checkpoints"]["ctl_s42"]["audio_identity"]["arms_with_audio_sha256"] == 10
    assert abs(o1["checkpoints"]["ctl_s42"]["raw_means"]["base"]["m3"] + 0.8) < 0.02          # k = 1 rows (m3 = 7) were ignored
    for c in spec:                                                                             # the reason names every checkpoint
        assert f"{c}: low06 testable, sigma_up " in o1["reason"], o1["reason"]
    assert o1["reason"].count("E1 criterion met") == 2 and o1["reason"].count("E1 criterion not met") == 1
    # layout 2 (the E1 gate): top-level names, absolute folders, no root; default control name
    m2 = {c: {"item": f"G2_{c}", "folders": {x: str(T / fo) for x, fo in folders[c].items()}} for c in spec}
    (T / "m2.json").write_text(json.dumps(m2))
    o2 = call(T / "m2.json", "o2.json", "--refs", str(T / "ext/refs"), "--boot", "1000", full_boot=True)            # 1000 is enough
    assert o2["status"] == "OK" and o2["e1_go"] is True and o2["file_hashes_verified"] is False and o2["e1_control"] == "ctl_s42"
    assert o2["checkpoints"]["ctl_s42"]["gates"]["low06"]["sigma_cen"]["up"]["value"] == o1["checkpoints"]["ctl_s42"]["gates"]["low06"]["sigma_cen"]["up"]["value"]
    # layout 3 (tests): root / refs / control in the map, one shared base
    m3 = {"root": str(T), "refs": "ext/refs", "base": folders["ctl_s42"]["base"], "e1_control": "weak_s43",
          "checkpoints": {c: {x: fo for x, fo in folders[c].items() if x != "base"} for c in spec}}
    (T / "m3.json").write_text(json.dumps(m3))
    o3 = call(T / "m3.json", "o3.json")
    assert o3["status"] == "OK" and o3["e1_go_computed"] is True and o3["e1_control"] == "weak_s43"
    # the control checkpoint is the non-selective one -> no E1, with the reason; an unknown control name -> no E1
    o = call(T / "m1.json", "o4.json", "--root", str(T), "--refs", "ext/refs", "--e1-control", "weak_s44")
    assert o["status"] == "OK" and o["e1_go_computed"] is False and "criterion not met on the control checkpoint" in o["reason"]
    o = call(T / "m1.json", "o5.json", "--root", str(T), "--refs", "ext/refs", "--e1-control", "W29_CTL_s42")
    assert o["status"] == "ERROR" and "not in the table" in o["reason"]
    # --g2-map (D5)
    (T / "g2.json").write_text(json.dumps(m1))
    L2 = ("--refs", str(T / "ext/refs"), "--root", str(T))
    o = call(T / "m2.json", "g1.json", *L2, "--g2-map", str(T / "g2.json"))
    assert o["status"] == "OK" and o["file_hashes_verified"] is True and o["e1_go_computed"] is True, o["reason"]

    def bad_map(tag, edit, src, text, *extra):
        """An edited copy of the map `src` must give an ERROR whose reason holds `text`."""
        mm = json.loads(json.dumps(src)); edit(mm)
        (T / f"{tag}.json").write_text(json.dumps(mm))
        main_map = T / "m2.json" if "--g2-map" in extra else T / f"{tag}.json"
        o = call(main_map, f"{tag}_o.json", *L2, *extra)
        assert o["status"] == "ERROR" and text in o["reason"], (tag, o["reason"])

    for tag, edit, text in (
            ("ga", lambda m: m["checkpoints"]["ctl_s42"]["folders"].update(low06=folders["weak_s43"]["low06"]), "another folder"),
            ("gb", lambda m: m["checkpoints"]["ctl_s42"]["sha256"]["low06"].update({"_features.npz": "0" * 64}), "differs from the one in the g2 map"),
            ("gc", lambda m: m["checkpoints"]["ctl_s42"]["sha256"]["low06"].update({"per_clip.csv": "0" * 64}), "differs from the one in the g2 map"),
            ("gd", lambda m: m["checkpoints"]["ctl_s42"]["sha256"]["base"].pop("per_clip.csv"), "no recorded sha256"),
            ("ge", lambda m: m["checkpoints"].pop("weak_s44"), "its checkpoints are not"),
            ("gf", lambda m: m["checkpoints"]["weak_s44"]["folders"].pop("low04"), "other conditions")):
        bad_map(tag, edit, m1, text, "--g2-map", str(T / f"{tag}.json"))
    o = call(T / "m2.json", "gn.json", *L2, "--g2-map", str(T / "nope.json")); assert o["status"] == "ERROR"
    # D1: exactly three checkpoints with exactly these conditions
    bad_map("d1a", lambda m: m.pop("weak_s44"), m2, "exactly 3 checkpoints")
    bad_map("d1b", lambda m: m.update(fourth=m["weak_s44"]), m2, "exactly 3 checkpoints")
    bad_map("d1c", lambda m: m["weak_s44"]["folders"].update(scale090="x"), m2, "unexpected conditions ['scale090']")
    bad_map("d1d", lambda m: m["weak_s44"]["folders"].pop("scale0125"), m2, "missing conditions ['scale0125']")

    def swap(tag, cond, text, model, lam=0.5, ck="weak_s43", **k):
        """Replace one arm of one checkpoint by a newly written one."""
        arm(f"ext/bad_{tag}/{cond}", model, lam, **k)
        bad_map(tag, lambda m: m[ck]["folders"].update({cond: str(T / f"ext/bad_{tag}/{cond}")}), m2, text)

    # D2: model tags
    swap("d2a", "low06", "it must end with '@low06'", "ext:weak_s43:r200@low08")
    swap("d2b", "low06", "it must end with '@low06'", "ext:weak_s43:r200")
    swap("d2c", "low06", "different runs", "ext:weak_s44:r200@low06")
    swap("d2d", "base", "not 'base'", "ext:weak_s43:r200@base", lam=0.0)
    bad_map("d2e", lambda m: m.update(weak_s44=m["weak_s43"]), m2, "the same run")
    # D3: audio identity
    swap("d3a", "low06", "without audio sha256 in ['low06']", "ext:weak_s43:r200@low06", blank=True)
    swap("d3b", "low06", "same audio", "ext:weak_s43:r200@low06", audio=folders["weak_s43"]["base"])                 # the audio of Base
    swap("d3c", "low06", "checkpoints share audio", "ext:weak_s43:r200@low06", audio=folders["ctl_s42"]["high06"])
    # D4 and the prompt checks
    swap("d4", "low06", "features occur twice", "ext:weak_s43:r200@low06", dup="npz")
    swap("d4b", "low06", "duplicated prompt", "ext:weak_s43:r200@low06", dup="csv")
    keep, pids = pids, pids[:-1] + ["x_dev_999"]
    arm("ext/bad_ps/low06", "ext:weak_s43:r200@low06", 0.4)
    for c in spec:
        arm(f"ext/bad_ps/{c}/base", "base", 0.0)
    pids = keep
    bad_map("ps1", lambda m: m["weak_s43"]["folders"].update(low06=str(T / "ext/bad_ps/low06")), m2, "the prompts differ from the Base arm")
    bad_map("ps2", lambda m: [m[c]["folders"].update(base=str(T / f"ext/bad_ps/{c}/base")) for c in spec], m2, "exactly the reference prompts")
    # D6: options
    for tag, ex, text in (("o1", ("--seeds", "3"), "unknown option '--seeds'"), ("o2", ("stray",), "unknown option 'stray'"), ("o3", ("--seed",), "has no value"),
                          ("o4", ("--seed", "1", "--seed", "2"), "given twice"), ("o5", ("--boot", "0"), "must be positive")):
        o = call(T / "m2.json", f"{tag}.json", *L2, *ex); assert o["status"] == "ERROR" and text in o["reason"], o["reason"]
    o = call(T / "m2.json", "s1.json", *L2, "--seed", "5")
    assert o["meta"]["seed"] == 5 and o["checkpoints"]["ctl_s42"]["delta"]["full"]["m3"]["ci95"] != call(T / "m2.json", "s2.json", *L2)["checkpoints"]["ctl_s42"]["delta"]["full"]["m3"]["ci95"]
    # D8: output that cannot be written or encoded, too few arguments
    env = dict(os.environ, PYTHONIOENCODING="ascii")
    cmd = lambda *a: subprocess.run([sys.executable, "g2_analyze.py", *map(str, a)], capture_output=True, text=True, env=env)
    p = cmd(T / "nope_\u6df1.json", T / "enc_\u6df1.json"); assert p.returncode == 0 and json.loads((T / "enc_\u6df1.json").read_text())["status"] == "ERROR"
    p = cmd(T / "nope.json", T / "list_dir" / "\u6df1"); assert p.returncode == 0
    (T / "dir_\u6df1.json").mkdir(); p = cmd(T / "nope.json", T / "dir_\u6df1.json"); assert p.returncode == 0 and "could not write" in p.stdout, p.stderr
    env0 = {k: v for k, v in os.environ.items() if not k.endswith("_NUM_THREADS")}                  # D7: set before numpy, never overridden
    code = "import builtins, os, sys\nK = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')\nimp = builtins.__import__\n" \
           "def f(n, *a, **k):\n    if n == 'numpy' and 'numpy' not in sys.modules: print(*[os.environ.get(x) for x in K])\n    return imp(n, *a, **k)\n" \
           "builtins.__import__ = f\nimport g2_analyze"
    for ev, want in ((env0, "2 2 2"), (dict(env0, OMP_NUM_THREADS="7"), "7 2 2")):
        p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=ev); assert p.stdout.split("\n")[0].strip() == want, (p.stdout, p.stderr)
    for a in ((), (T / "m2.json",), (T / "m2.json", "--boot", "5")):
        p = cmd(*a); assert p.returncode == 2 and "g2_analyze.py <map.json> <out.json>" in p.stdout
    # error paths: each gives a JSON with status ERROR, e1_go false, exit code 0
    o = call(T / "m1.json", "e0.json", "--refs", "ext/refs")                                   # relative folders, no root
    assert o["status"] == "ERROR" and o["e1_go"] is False and "no root" in o["reason"], o["reason"]
    o = call(T / "nope.json", "e1.json")
    assert o["status"] == "ERROR" and o["e1_go"] is False
    (T / "bad.json").write_text("{not json")
    assert call(T / "bad.json", "e2.json")["status"] == "ERROR"
    (T / "list.json").write_text("[1, 2]")
    assert "not a JSON object" in call(T / "list.json", "e2b.json")["reason"]
    mm = json.loads(json.dumps(m1)); del mm["checkpoints"]["weak_s44"]["folders"]["scale025"]
    (T / "e3.json").write_text(json.dumps(mm))
    assert "missing conditions ['scale025']" in call(T / "e3.json", "e3o.json", "--root", str(T), "--refs", "ext/refs")["reason"]
    mm = json.loads(json.dumps(m1)); del mm["checkpoints"]["weak_s43"]["folders"]["base"]
    (T / "e3b.json").write_text(json.dumps(mm))
    assert "missing conditions ['base']" in call(T / "e3b.json", "e3bo.json", "--root", str(T), "--refs", "ext/refs")["reason"]
    mm = json.loads(json.dumps(m1)); mm["checkpoints"]["weak_s43"]["sha256"]["low06"]["per_clip.csv"] = "0" * 64
    (T / "e4.json").write_text(json.dumps(mm))
    assert "sha256 differs" in call(T / "e4.json", "e4o.json", "--root", str(T), "--refs", "ext/refs")["reason"]
    arm("ext/G2_dup/evd/scale050", "ext:weak_s43:r200@scale050", 0.5, audio="ext/G2_weak_s43/evd/full")   # scaling not applied: the audio of `full`
    mm = json.loads(json.dumps(m2)); mm["weak_s43"]["folders"]["scale050"] = str(T / "ext/G2_dup/evd/scale050")
    (T / "e5.json").write_text(json.dumps(mm))
    r = call(T / "e5.json", "e5o.json", "--refs", str(T / "ext/refs"))
    assert r["status"] == "ERROR" and "same audio" in r["reason"] and "scale050" in r["reason"] and "full" in r["reason"], r["reason"]
    arm("ext/G2_two/evd/low08", "ext:weak_s43:r200@low08", 0.8, extra_model="other")                   # two models in one folder
    mm = json.loads(json.dumps(m2)); mm["weak_s43"]["folders"]["low08"] = str(T / "ext/G2_two/evd/low08")
    (T / "e6.json").write_text(json.dumps(mm))
    assert "expected exactly one model" in call(T / "e6.json", "e6o.json", "--refs", str(T / "ext/refs"))["reason"]
    mm["weak_s43"]["folders"]["low08"] = {"dir": str(T / "ext/G2_two/evd/low08"), "model": "ext:weak_s43:r200@low08"}   # ... unless it is named
    (T / "e6b.json").write_text(json.dumps(mm))
    assert call(T / "e6b.json", "e6bo.json", "--refs", str(T / "ext/refs"))["status"] == "OK"
    shutil.rmtree(T / "ext/G2_weak_s43/evd/low06")
    r = call(T / "m2.json", "e7.json", "--refs", str(T / "ext/refs"))
    assert r["status"] == "ERROR" and r["e1_go"] is False and "analysis failed" in r["reason"]
    with open(T / "ext/G2_weak_s44/evd/full/per_clip.csv") as f:                                    # a NaN score
        txt = f.read().splitlines()
    j = next(i for i, l in enumerate(txt[1:], 1) if l.split(",")[1] == "0")                  # a k = 0 row
    cells = txt[j].split(","); cells[3] = "nan"; txt[j] = ",".join(cells)
    (T / "ext/G2_weak_s44/evd/full/per_clip.csv").write_text("\n".join(txt) + "\n")
    arm("ext/G2_weak_s43/evd/low06", "ext:weak_s43:r200@low06", 0.4, 0.4)
    (T / "e8.json").write_text(json.dumps(m2))
    r = call(T / "e8.json", "e8o.json", "--refs", str(T / "ext/refs"))
    assert r["status"] == "ERROR" and "non-finite" in r["reason"], r["reason"]
    p = subprocess.run([sys.executable, "g2_analyze.py", str(T / "m2.json"), str(T / "x.json"), "--boot", "abc"], capture_output=True, text=True)
    assert p.returncode == 0 and json.loads((T / "x.json").read_text())["e1_go"] is False          # a bad option is an ERROR JSON too
finally:
    shutil.rmtree(T, ignore_errors=True)
print("end-to-end ok")
print("g2_analyze: all checks passed")
