"""CPU tests of e1_analyze.py (synthetic data only).   python test_e1_analyze.py"""
import contextlib
import copy
import csv
import io
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

import e1_analyze as E
import g2_analyze as G

EPS = 1e-9
# ---- 1. pure rules, just on both sides of every line -------------------------------------------------------------------------
L = E.label
assert L("low", .7 - EPS, .1, True) == "SUPPORTED" and L("low", .7, .1, True) == "UNCERTAIN"
assert L("low", 2, .7 + EPS, True) == "FALSIFIED" and L("low", 2, .7, True) == "UNCERTAIN"
assert L("high", 2, .5 + EPS, True) == "SUPPORTED" and L("high", 2, .5, True) == "UNCERTAIN"
assert L("high", .5 - EPS, .1, True) == "FALSIFIED" and L("high", .5, .1, True) == "UNCERTAIN"
assert L("low", .1, .1, False) == "UNTESTABLE" and L("high", None, None, True) == "UNTESTABLE"
S, F, U, X = "SUPPORTED", "FALSIFIED", "UNCERTAIN", "UNTESTABLE"
for a in (S, F, U, X):
    for b in (S, F, U, X):
        v, basis, agree = E.combine(a, b)
        if a == X:
            assert (v, basis, agree) == (X, None, None)
        elif b == X:
            assert (v, basis, agree) == (U, "slope_ratio_only", None)
        else:
            assert (v, agree) == ((a, True) if a == b else (U, False)) and basis == "slope_ratio_and_matched_gain"
bands = lambda g, *v: [E.band(g, x) for x in v]
assert len(set(bands("low", -EPS, 0, .2, .5, .7 + EPS))) == 5 and "brighter" in E.band("low", -EPS) and "stronger" in E.band("low", 0)
assert E.band("low", .7) == E.band("low", .5) and E.band("low", .5 - EPS) == E.band("low", .2) and E.band("low", None) is None
assert len(set(bands("high", -EPS, 0, .5, .8))) == 4 and E.band("high", .5 - EPS) == E.band("high", 0)


def low_rec(r=.6, rt=True, m=.6, mt=True):
    return {"R_slope_ratio": {"testable": rt, "value": r}, "R_matched_gain": {"testable": mt, "up": {"value": m}}}


assert E.more_seeds(low_rec(.7, True, .7, True)) and not E.more_seeds(None)
for bad in (low_rec(r=.7 + EPS), low_rec(m=.7 + EPS), low_rec(rt=False), low_rec(mt=False), low_rec(m=None, mt=False)):
    assert not E.more_seeds(bad)

# ---- 2. testability: constant resamples, 30 of 1000 (3 %) moved, so exactly one condition fails at a time ----------------------
B, ARMS = 1000, ("C050", "C100", "C150", "C200")


def const(low=(.375, -100.), high=(.375, -290.), ctl=((.15, -117.5), (.3, -235.), (.45, -352.5), (.6, -470.))):
    pt = {a: {"m3": m, "cen": c} for a, (m, c) in zip(ARMS + ("low", "high"), ctl + (low, high))}
    return pt, {a: {k: np.full(B, x) for k, x in r.items()} for a, r in pt.items()}


def groups(pt, bt):
    return E.analyse(pt, bt)["groups"]


pt, bt = const()
o = E.analyse(pt, bt)
g = o["groups"]["low"]
want = (-100 / .375) / (-470 / .6)
assert abs(g["R_slope_ratio"]["value"] - want) < 1e-12 and abs(g["R_matched_gain"]["lin"]["value"] - 100 / 293.75) < 1e-12
assert g["verdict"] == S and o["groups"]["high"]["verdict"] == S and o["more_seeds_condition_met"] and g["labels_agree"] is True
assert abs(g["R_matched_gain"]["matched_round"] - 125) < 1e-9 and o["control_trajectory"]["dM3"] == [0, .15, .3, .45, .6]


def moved(arm, m, value, k=30):
    pt, bt = const()
    for a in ([arm] if isinstance(arm, str) else arm):
        bt[a][m][:k] = value
    return groups(pt, bt)["low"]


g = moved("low", "m3", -.01)                                  # the CI of dM3(X) reaches below 0, the point does not
assert g["verdict"] == X and g["R_slope_ratio"]["why_untestable"] == ["gated arm dM3 CI includes 0"], g
assert g["R_matched_gain"]["why_untestable"] == ["gated arm dM3 CI includes 0"] and g["label_R_matched"] == X
assert g["R_matched_gain"]["undefined_fraction"]["u0"] == .03
g = moved("C200", "m3", -.01)
assert g["verdict"] == X and g["R_slope_ratio"]["why_untestable"] == ["control dM3 CI includes 0"], g
g = moved("C200", "cen", 1.)
assert g["verdict"] == X and g["R_slope_ratio"]["why_untestable"] == ["control dC CI includes 0"], g
g = moved(("C100", "C150"), "cen", 1.)                        # matched control darkening not established
assert g["verdict"] == U and g["basis"] == "slope_ratio_only" and g["label_R"] == S and g["labels_agree"] is None, g
assert g["R_matched_gain"]["why_untestable"] == ["matched control dC CI includes 0"] and g["R_matched_gain"]["undefined_fraction"]["u3"] == .03
assert g["R_matched_gain"]["up"]["ci95"] == [None, None]
g = moved("low", "m3", .7, k=50)                              # exactly 5 % above every node: allowed
assert g["R_matched_gain"]["testable"] and g["R_matched_gain"]["undefined_fraction"]["u2"] == .05 and g["verdict"] == S, g
g = moved("low", "m3", .7, k=51)
assert not g["R_matched_gain"]["testable"] and "5 % undefined" in g["R_matched_gain"]["why_untestable"][0] and g["verdict"] == U
g = moved("low", "m3", .1, k=51)                              # 5.1 % in the first segment: the same
assert not g["R_matched_gain"]["testable"] and g["R_matched_gain"]["undefined_fraction"]["u1"] == .051
g = moved("low", "m3", -.1, k=60)
assert "more than 5 % undefined resamples" in g["R_slope_ratio"]["why_untestable"]
# point estimate undefined: first segment (u1), above the control (u2), dM3 <= 0 (u0), no control darkening (u3)
for low, code in (((.14, -30.), "u1"), ((.61, -100.), "u2"), ((-.1, -30.), "u0")):
    g = groups(*const(low=low))["low"]
    assert g["R_matched_gain"]["point_code"] == code and g["label_R_matched"] == X and g["verdict"] == (X if code == "u0" else U), (code, g)
g = groups(*const(ctl=((.15, 5.), (.3, 5.), (.45, 5.), (.6, -470.))))["low"]
assert g["R_matched_gain"]["point_code"] == "u3" and g["label_R"] == S and g["verdict"] == U
pt, bt = const()
pt["low"]["m3"] = .7                                          # only the point estimate is undefined
g = groups(pt, bt)["low"]
assert g["R_matched_gain"]["why_untestable"] == ["undefined point estimate: u2"] and g["label_R_matched"] == X and g["verdict"] == U, g
g = groups(*const(low=(.375, 60.)))["low"]                    # brighter than its Base
assert g["R_slope_ratio"]["value"] < 0 and "brighter" in g["point_band"]
# the envelope: "small" needs the larger ratio, "large" the smaller one.  Convex nodes: linear and power interpolation differ.
q = np.array([.25, .5, .75, 1.])
ctl = tuple(zip(.6 * q, -470 * q ** 2))
M = groups(*const(low=(.375, -100.), ctl=ctl))["low"]["R_matched_gain"]
want = G.sigma_rows([[0, *(.6 * q)]], [[0, *(-470 * q ** 2)]], [.375], [-100.])
assert M["up"]["value"] == want["up"][0] > M["lo"]["value"] == want["lo"][0]
clin, cpow = -470 * (.25 + .5625) / 2, -470 * .625 ** 2
for grp, line in (("low", .7), ("high", .5)):                 # a dC between line * c_pow and line * c_lin: up and lo straddle the line
    r = groups(*const(**{grp: (.375, line * (clin + cpow) / 2)}, ctl=ctl))[grp]
    assert r["R_matched_gain"]["lo"]["value"] < line < r["R_matched_gain"]["up"]["value"] and r["label_R_matched"] == U, r

# ---- 2b. case B: X above every control node -> its own trajectory at the r200 gain of the control (.6; there the control has -470)
CONVEX = ((.2, -20.), (.5, -100.), (.8, -200.), (.9, -300.))    # .6 is 1/3 of the way from r100 to r150


def caseb(x=CONVEX, drop=(), g="low", change=(), **kw):
    """x: X at r050, r100, r150, r200; change: (arm, metric, value, k) for the first k resamples"""
    pt, bt = const(**{g: x[3]}, **kw)
    for r, (m, c) in zip(("050", "100", "150"), x):
        if r not in drop:
            pt[g + r] = {"m3": m, "cen": c}
            bt[g + r] = {"m3": np.full(B, m), "cen": np.full(B, c)}
    for arm, m, v, k in change:
        bt[arm][m][:k] = v
    r = groups(pt, bt)[g]
    return r, r["R_matched_gain"]


def values(M):
    return [M[k]["value"] for k in ("lo", "lin", "up")]


near = lambda a, b, tol=1e-5: max(abs(x - y) for x, y in zip(a, b)) < tol
r, M = caseb()                                                # by hand: linear -133.3333, power -200 * .75 ** (ln 2 / ln 1.6) = -130.8498
assert near(values(M), (.278404, .283688, .283688)) and near(M["up"]["ci95"] + M["lo"]["ci95"], (.283688,) * 2 + (.278404,) * 2), M
assert M["match_mode"][0] == "B" and M["mode_fraction"] == {"A": 0, "B": 1} and M["point_code"] == "defined" and M["case_b_unavailable"] is None
assert M["matched_round_of"] == "low" and near([M["matched_round"], *M["matched_round_ci95"]], [350 / 3] * 3) and M["matched_control_dC"] == {"value": -470, "ci95": [-470, -470]}
assert r["verdict"] == S and r["label_R_matched"] == S and "stronger" not in M["point_band"]
r, M = caseb(((.2, -20.), (.4, -160.), (.8, -200.), (.9, -300.)))    # concave: linear -180, power -200 * .75 ** (ln 1.25 / ln 2) = -182.3093
assert near(values(M), (.382979, .382979, .387892)), M
r, M = caseb(((.2, -20.), (.5, 20.), (.8, -200.), (.9, -300.)))      # linear only (one end is not darker): 20 - 220 / 3 = -53.3333
assert near(values(M), (.113475,) * 3) and "stronger" in M["point_band"], M
r, M = caseb(((-.1, -20.), (-.2, -100.), (.8, -200.), (.9, -300.)))  # linear only (the gain of one end is below 0): -100 - 100 * .8
assert near(values(M), (180 / 470,) * 3), M
for x, val in ((10., -10 / 470), (0., 0.)):                   # X not darker at that gain: defined, not above 0, usual bands
    up = ((.2, x), (.5, x), (.8, x), (.9, -300.))
    r, M = caseb(up)
    assert near(values(M), (val,) * 3) and M["testable"] and r["label_R_matched"] == S and ("brighter" in M["point_band"]) == (x > 0), M
    r, M = caseb(up, g="high")
    assert r["label_R_matched"] == F and M["matched_round_of"] == "high" and near([M["matched_round"]], [350 / 3])
r, M = caseb(tuple((m, 4 * c) for m, c in CONVEX), g="high")
assert r["label_R_matched"] == S and near(values(M), (1.113617, 1.134752, 1.134752), 1e-5)
# T equal to the r200 gain of the control: A.  Just above it: B, with the same value
end = ((.2, -20.), (.4, -100.), (.5, -200.))
(_, a), (_, b) = caseb(end + ((.6, -300.),)), caseb(end + ((.6 + 1e-9, -300.),))
assert a["match_mode"][0] == "A" and b["match_mode"][0] == "B" and near(values(a), values(b), 1e-6) and near(values(a), (300 / 470,) * 3), (a, b)
assert a["matched_round_of"] == "control" and a["matched_round"] == 200
# the control goes back at the end (r150 .7, r200 .6): below .7 it is case A, above it case B with the r200 gain, not the largest gain
hump = ((.15, -117.5), (.3, -235.), (.7, -500.), (.6, -470.))
_, M = caseb(((.2, -20.), (.5, -100.), (.55, -200.), (.65, -300.)), ctl=hump)
assert M["match_mode"][0] == "A" and near([M["lin"]["value"], M["matched_round"]], [300 / (235 + 265 * .875), 143.75]), M
_, M = caseb(ctl=hump)
assert M["match_mode"][0] == "B" and near(values(M), (.278404, .283688, .283688)), M
# undefined in case B, by the point estimate
low, neg, pos = ((.6, -100.),), ((.15, -117.5), (.3, -235.), (.45, -352.5), (-.01, -470.)), ((.15, -117.5), (.3, -235.), (.45, -352.5), (.6, 0.))
for kw, code in (({"x": low + CONVEX[1:]}, "b1"), ({"ctl": neg}, "b0"), ({"ctl": pos}, "b2")):
    r, M = caseb(**kw)
    assert M["point_code"] == code and M["undefined_fraction"][code] == 1 == M["undefined_fraction"]["total"] and not M["testable"], (code, M)
    assert values(M) == [None] * 3 and "undefined point estimate: " + code in M["why_untestable"] and r["label_R_matched"] == X and M["match_mode"][0] == "B"
    assert M["matched_round"] is None and M["point_band"] is None
for gone in (("100",), ("050",), ("150",), ("050", "100", "150")):   # a round of X is missing: stays undefined, with the reason
    r, M = caseb(drop=gone)
    assert M["point_code"] == "u2" and M["undefined_fraction"]["u2"] == 1 and r["verdict"] == U and M["match_mode"][0] == "B", M
    assert M["case_b_unavailable"] == "rounds of the gated arm not evaluated: " + ", ".join("r" + x for x in gone), M
    assert M["why_untestable"][0] == "undefined point estimate: u2" and np.isnan(M["matched_control_dC"]["value"])
_, M = caseb(((.1, -20.), (.2, -40.), (.3, -80.), (.375, -100.)), drop=("100",))    # case A does not need them
assert M["testable"] and M["case_b_unavailable"] is None and M["match_mode"][0] == "A"
# undefined in case B, by the resamples: 5 % is allowed, 5.1 % is not; case A and case B codes are added
for k, ok in ((50, True), (51, False)):
    _, M = caseb(change=[("low050", "m3", .65, k)])
    assert M["testable"] == ok and M["undefined_fraction"]["b1"] == k / 1000 == M["undefined_fraction"]["total"], M
    _, M = caseb(change=[("low050", "m3", .65, k), ("low", "m3", .1, 26)])
    assert M["testable"] == ok and M["undefined_fraction"]["u1"] == .026 and M["undefined_fraction"]["b1"] == (k - 26) / 1000, M
    assert M["mode_fraction"] == {"A": .026, "B": .974}
_, M = caseb(change=[("C200", "cen", 1., 30)])                # the control at r200 not established as darker: only this condition fails
assert M["why_untestable"] == ["matched control dC CI includes 0"] and M["undefined_fraction"]["b2"] == .03, M
_, M = caseb(change=[("C200", "cen", 1., 20)])
assert M["testable"] and M["undefined_fraction"]["b2"] == .02
# resamples of both cases: each with its own control darkening and its own rule; the round of the other case is left out
_, M = caseb(change=[("low", "m3", .375, 400)])               # A: -300 / -293.75
assert M["match_mode"][0] == "B" and M["mode_fraction"] == {"A": .4, "B": .6} and near(M["up"]["ci95"], (.283688, 300 / 293.75)), M
assert near(M["matched_control_dC"]["ci95"], (-470, -293.75)) and near(M["matched_round_ci95"], [350 / 3] * 2)
_, M = caseb(((.2, -20.), (.5, -100.), (.8, -200.), (.375, -300.)), change=[("low", "m3", .9, 400)])
assert M["match_mode"][0] == "A" and M["mode_fraction"] == {"A": .6, "B": .4} and near(M["matched_round_ci95"], (125, 125)) and M["matched_round_of"] == "control"

# ---- 3. noisy data ----------------------------------------------------------------------------------------------------------
rng = np.random.default_rng(11)
n = 100


def sim(nodes=(.25, .5, .75, 1.), p=1., low=(.7, .37), high=(.7, 1.3), idio=.05):
    """gated arms: (gain relative to the control, true matched-gain ratio); control darkening = gain ** p"""
    e, W = rng.standard_normal((n, 2)) * [.67, .8], rng.multinomial(n, np.full(n, 1 / n), 1000) / n
    pt, bt = {}, {}
    for a, gm, gc in [(a, x, x ** p) for a, x in zip(ARMS, nodes)] + [(a, g, s * g ** p) for a, (g, s) in (("low", low), ("high", high))]:
        m = .6 * (gm * (1 + e[:, 0]) + idio * rng.standard_normal(n))
        c = -470 * (gc * (1 + e[:, 1]) + idio * rng.standard_normal(n))
        pt[a], bt[a] = {"m3": m.mean(), "cen": c.mean()}, {"m3": W @ m, "cen": W @ c}
    return E.analyse(pt, bt)


o = sim()                                                     # as predicted
assert o["groups"]["low"]["verdict"] == S and o["groups"]["high"]["verdict"] == S and o["more_seeds_condition_met"], o["groups"]
o = sim(low=(.7, 1.), high=(.7, .2))                          # the opposite
assert o["groups"]["low"]["verdict"] == F and o["groups"]["high"]["verdict"] == F and not o["more_seeds_condition_met"]
g = sim(p=2., low=(.45, 1.))["groups"]["low"]                 # convex curve, no selectivity: R looks small, R' does not
assert g["label_R"] == S and g["label_R_matched"] == F and g["verdict"] == U and g["labels_agree"] is False, g
g = sim(p=2., low=(.12, 1.))["groups"]["low"]                 # the same, inside the first segment: R' has no value
assert g["label_R"] == S and g["label_R_matched"] == X and g["verdict"] == U and g["basis"] == "slope_ratio_only"
assert "u1" in g["verdict_reason"], g
g = sim(low=(1.6, .4))["groups"]["low"]                       # gains more than the control ever does (used to be matched to round 200)
assert g["label_R"] == S and g["R_matched_gain"]["point_code"] == "u2" and g["verdict"] == U and g["R_matched_gain"]["up"]["value"] is None

# ---- 4. files ---------------------------------------------------------------------------------------------------------------
T = Path(tempfile.mkdtemp(prefix="e1t_"))
ids = [f"y_dev_{i:03d}" for i in range(n)]
em, ec, base_m, base_c = rng.standard_normal(n) * .6, rng.standard_normal(n) * .8, rng.normal(0, .5, n), rng.normal(2000, 300, n)
other_m, other_c = base_m + rng.normal(.4, .3, n), base_c + rng.normal(200, 90, n)          # the Base of another job
FIELDS = ["prompt_id", "k", "model", "m3", "centroid_hz", "sha256"]


def rows_of(model, m3, cen, ks=(0,), ids=ids, sha=None):
    """k = 1 rows hold absurd values: they must never be read."""
    return [{"prompt_id": p, "k": k, "model": model, "m3": m3[i] if k == 0 else 99., "centroid_hz": cen[i] if k == 0 else 9e4,
             "sha256": f"{sha or model}-{p}-{k}"} for k in ks for i, p in enumerate(ids)]


def write(folder, rows):
    d = T / folder
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "per_clip.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, FIELDS)
        wr.writeheader()
        wr.writerows(rows)
    np.savez(d / "_features.npz", keys=np.array([f"{r['model']}|cfg1|s50|{r['prompt_id']}|k{r['k']}" for r in rows]),
             vggish=np.random.default_rng(0).standard_normal((len(rows), 2, 4)).astype(np.float32))


def arm(run, r, gain, ratio, base=(base_m, base_c), own=False, **kw):
    """per prompt dC = ratio * (-470 / .6) * dM3 exactly; own: the centroid has its own prompt noise, common to all arms"""
    dm = .6 * gain * (1 + em)
    return rows_of(f"ext:{run}:{r}", base[0] + dm, base[1] - ratio * 470 * gain * (1 + (ec if own else em)), **kw)


def call(mp, out="o.json", args=("--boot", "1000"), refs=True):
    (T / "map.json").write_text(mp if isinstance(mp, str) else json.dumps(mp))
    with contextlib.redirect_stdout(io.StringIO()):
        rc = E.main(["e1_analyze.py", str(T / "map.json"), str(T / out), "--root", str(T), *(["--refs", "refs"] if refs else []), *args])
    assert rc == 0
    return json.loads((T / out).read_text())


GAINS = dict(zip(E.RKEYS, (.25, .5, .75, 1.)))
try:
    (T / "refs/data").mkdir(parents=True)
    (T / "refs/data/test.csv").write_text("sample_id\n" + "\n".join(ids))
    write("EV_BASE", rows_of("base", base_m, base_c, (0, 1)))
    write("EV_BASE2", rows_of("base", other_m, other_c, (0, 1), sha="base2"))
    # the real layout: several models in one folder, k = 1 rows for r200 only
    write("EV_CTL", sum((arm("W29_CTL_s42", r, x, 1., ks=(0, 1) if r == "r200" else (0,)) for r, x in GAINS.items()), []))
    write("EV_LOW", arm("W33_E1_LOW_s42", "r100", .4, .5) + arm("W33_E1_LOW_s42", "r200", .6, .4) + arm("OTHER_LOW", "r200", 3, 3.)
          + arm("W33_E1_LOW_s42", "r150", .5, .4, ks=(1,)))   # only k = 1: not an arm
    write("EV_HIGH", arm("W33_E1_HIGH_s42", "r200", .7, 1.2, base=(other_m, other_c)))
    MAP = {"base": "EV_BASE", "control": {"run": "W29_CTL_s42", "dir": "EV_CTL"}, "low": {"run": "W33_E1_LOW_s42", "dir": "EV_LOW"},
           "high": {"run": "W33_E1_HIGH_s42", "dir": "EV_HIGH", "base": "EV_BASE2"}, "notes": "test"}

    def edit(**kw):                                           # edit(low__run="x") sets MAP["low"]["run"]; None deletes
        m = copy.deepcopy(MAP)
        for k, v in kw.items():
            *path, last = k.split("__")
            d = m
            for p in path:
                d = d[p]
            if v is None:
                del d[last]
            else:
                d[last] = v
        return m

    o = call(MAP)
    assert o["status"] == "OK", o["reason"]
    lo, hi = o["groups"]["low"], o["groups"]["high"]
    # every arm on the same resampled prompts, M3 and centroid too: with exactly proportional differences the CIs have no width
    for g, want in ((lo, .4), (hi, 1.2)):
        assert max(abs(x + want * 470 / .6) for x in g["slope_hz_per_m3"]["ci95"]) < 1e-6, g["slope_hz_per_m3"]
    for r, want in ((lo["R_slope_ratio"], .4), (lo["R_matched_gain"]["up"], .4), (hi["R_slope_ratio"], 1.2), (hi["R_matched_gain"]["lo"], 1.2)):
        assert abs(r["value"] - want) < 1e-6 and max(abs(x - want) for x in r["ci95"]) < 1e-6, r
    assert o["delta"]["low"]["m3"]["ci95"][1] - o["delta"]["low"]["m3"]["ci95"][0] > .03
    assert lo["verdict"] == S and hi["verdict"] == S and o["more_seeds_condition_met"] and o["n_prompts"] == 100
    assert set(o["trajectory_descriptive"]) == {*(f"control:{r}" for r in E.RKEYS), "low:r100", "low:r200", "high:r200"}
    assert abs(o["trajectory_descriptive"]["low:r100"]["slope_hz_per_m3"]["value"] + .5 * 470 / .6) < 1e-6
    assert o["inputs"]["control:r050"]["dir"] == o["inputs"]["control:r200"]["dir"] and o["audio_check"] == {"arms": 7, "max_same_audio_fraction": 0}
    assert o["inputs"]["high:base"]["dir"].endswith("EV_BASE2") and o["meta"]["bootstrap"] == 1000
    write("OWN", sum((arm("W29_CTL_s42", r, x, 1., own=True) for r, x in GAINS.items()), []) + arm("W33_E1_LOW_s42", "r200", .6, .4, own=True))
    o = call(edit(control__dir="OWN", low__dir="OWN", high=None))["groups"]["low"]
    for x in (o["R_slope_ratio"], o["R_matched_gain"]["up"]): # exact only when the arm and the control use the same prompts
        assert max(abs(v - .4) for v in x["ci95"]) < 1e-6, x
    assert o["slope_hz_per_m3"]["ci95"][1] - o["slope_hz_per_m3"]["ci95"][0] > 20
    # overrides of a single round, and only one gated group
    write("EV_LOW_B", arm("W33_E1_LOW_s42", "r200", .6, .4) + arm("x_W33_E1_LOW_s42", "r200", .6, 1., sha="v"))
    o = call(edit(low__r200="EV_LOW_B", high=None))
    assert o["status"] == "OK" and o["groups"]["low"]["verdict"] == S and set(o["groups"]) == {"low"}, o["reason"]
    o = call(edit(low__r200={"dir": "EV_LOW_B", "model": "x_W33_E1_LOW_s42:r200"}, low__r100="EV_LOW"))
    assert "expected exactly one model" in o["reason"]
    o = call(edit(low__r200={"dir": "EV_LOW_B", "model": "ext:x_W33_E1_LOW_s42:r200"}))
    assert o["status"] == "OK" and abs(o["groups"]["low"]["R_slope_ratio"]["value"] - 1) < 1e-6, o["reason"]
    o = call(edit(low=None))
    assert o["status"] == "OK" and set(o["groups"]) == {"high"} and o["more_seeds_condition_met"] is False

    # the rounds r050-r150 of a gated arm: used by case B, differences to the Base of that arm, a round missing = undefined
    far = dict(zip(E.RKEYS, (.4, .8, 1.2, 1.5)))
    lowb, highb = ({r: arm(run, r, x, k, base=b) for r, x in far.items()} for run, k, b in
                   (("W33_E1_LOW_s42", .4, (base_m, base_c)), ("W33_E1_HIGH_s42", 1.2, (other_m, other_c))))
    write("LOW_B", sum(lowb.values(), []))
    write("HIGH_B", sum(highb.values(), []))
    write("LOW_B3", lowb["r050"] + lowb["r150"] + lowb["r200"])
    o = call(edit(low__dir="LOW_B", high__dir="HIGH_B"))
    for g, want in (("low", .4), ("high", 1.2)):
        M = o["groups"][g]["R_matched_gain"]
        assert M["match_mode"][0] == "B" and M["mode_fraction"]["B"] == 1 and near([*values(M), *M["up"]["ci95"], *M["lo"]["ci95"]], [want] * 7, 1e-6), M
        assert near([M["matched_round"]], [125]) and o["groups"][g]["verdict"] == S
    M = call(edit(low__dir="LOW_B3"))["groups"]["low"]["R_matched_gain"]
    assert M["point_code"] == "u2" and M["case_b_unavailable"].endswith("evaluated: r100") and not M["testable"], M

    # wrong input: every line must give an ERROR JSON with its own reason
    write("CTL_3", sum((arm("W29_CTL_s42", r, GAINS[r], 1.) for r in ("r050", "r100", "r200")), []))
    write("LOW_NO200", arm("W33_E1_LOW_s42", "r100", .4, .5))
    write("LOW_4", arm("W33_E1_LOW_s42", "r200", .6, .4)[:4])
    write("LOW_BLANK", [{**r, "sha256": " " if i == 7 else r["sha256"]} for i, r in enumerate(arm("W33_E1_LOW_s42", "r200", .6, .4))])
    write("BASE_BLANK", [{**r, "sha256": ""} for r in rows_of("base", base_m, base_c)])
    write("BASE_4", rows_of("base", base_m, base_c)[:4])
    write("BASE_TAG", rows_of("ext:W29_CTL_s42:r000", base_m, base_c))
    write("LOW_NAN", [{**r, "m3": "nan"} for r in arm("W33_E1_LOW_s42", "r200", .6, .4)])

    def share(k, sha):                                        # k of the 100 clips of low r200 have the audio of `sha`
        a = arm("W33_E1_LOW_s42", "r200", .6, .4)
        for r in a[:k]:
            r["sha256"] = f"{sha}-{r['prompt_id']}-0"
        return a

    write("SHARE_CTL10", share(10, "ext:W29_CTL_s42:r150"))
    write("SHARE_CTL11", share(11, "ext:W29_CTL_s42:r150"))
    write("SHARE_BASE11", share(11, "base"))
    write("SHARE_SELF", share(11, "ext:W33_E1_LOW_s42:r100") + arm("W33_E1_LOW_s42", "r100", .4, .5))
    assert call(edit(low__dir="SHARE_CTL10"))["status"] == "OK"
    early = []                                                # the same checks for r050-r150 of the gated arms
    for grp, run, d in (("low", "W33_E1_LOW_s42", lowb), ("high", "W33_E1_HIGH_s42", highb)):
        for rd in ("r050", "r100", "r150"):
            def bad(kind, new):
                write(f"{grp}_{rd}_{kind}", sum(({**d, rd: new}).values(), []))
                return edit(**{f"{grp}__dir": f"{grp}_{rd}_{kind}"})

            early += [(bad("99", d[rd][:99]), "prompts differ"), (bad("blank", [{**d[rd][0], "sha256": ""}] + d[rd][1:]), f"without audio sha256 in ['{grp}:{rd}']"),
                      (bad("nan", [{**d[rd][0], "m3": "nan"}] + d[rd][1:]), "non-finite"),
                      (bad("share", [{**x, "sha256": y["sha256"]} for x, y in zip(d[rd][:11], d["r200"])] + d[rd][11:]), f"{grp}:{rd} and {grp}:r200 have the same audio for 11 %"),
                      (edit(**{f"{grp}__{rd}": {"dir": "EV_CTL", "model": f"ext:W29_CTL_s42:{rd}"}}), "does not contain the run name"),
                      (edit(**{f"{grp}__{rd}": {"dir": f"{grp.upper()}_B", "model": f"ext:{run}:r200"}}), f"does not end with :{rd}")]
    swapped = edit(low__dir="EV_HIGH", high__dir="EV_LOW")
    cases = [(edit(hihg={}), "unknown keys in the map"), (edit(root=str(T)), "unknown keys in the map"), (edit(low__r20="EV_LOW"), "group low: unknown keys"),
             (edit(control=None), "no control group"), (edit(low=None, high=None), "neither a low nor a high"), ([], "not a JSON object"),
             (edit(low="EV_LOW"), "group low: not an object"), (edit(low__run=None), '"run" is missing'), (edit(low__run=7), '"run" is missing'),
             (edit(low__run=" "), '"run" is missing'), (edit(low__dir=None), '"dir" is missing'), (edit(base=None), "no Base arm"),
             (edit(control__run="W33_E1_LOW_s42"), "does not contain CTL"), (edit(low__run="W33_E1_HIGH_s42"), "does not contain LOW"),
             (edit(high__run="W33_E1_LOW_s42"), "does not contain HIGH"),
             (edit(control__run="CTL_LOW", low__run="CTL_LOW"), "used by two groups"),
             (swapped, "found []"), (edit(low__dir="EV_CTL"), "found []"), (edit(control__dir="CTL_3"), "found []"), (edit(low__dir="LOW_NO200"), "found []"),
             (edit(low__r200={"dir": "EV_CTL", "model": "ext:W29_CTL_s42:r200"}), "does not contain the run name"),
             (edit(low__r200={"dir": "EV_LOW", "model": "ext:W33_E1_LOW_s42:r100"}), "does not end with :r200"),
             (edit(control__r050={"dir": "EV_CTL", "model": "ext:W29_CTL_s42:r200"}), "does not end with :r050"),
             (edit(low__dir="LOW_4"), "prompts differ"), (edit(base="BASE_4"), "does not hold exactly the 100 reference"),
             (edit(high__base="BASE_4"), "group high: the Base arm does not hold"), (edit(base="EV_CTL"), "expected exactly one model"),
             (edit(base="BASE_TAG"), "not 'base'"), (edit(low__dir="LOW_BLANK"), "without audio sha256 in ['low:r200']"),
             (edit(base="BASE_BLANK"), "without audio sha256"), (edit(low__dir="SHARE_CTL11"), "control:r150 and low:r200 have the same audio for 11 %"),
             (edit(low__dir="SHARE_BASE11"), "low:r200 and low:base have the same audio"), (edit(low__dir="SHARE_SELF"), "low:r100 and low:r200 have the same audio"),
             (edit(low__dir="LOW_NAN"), "non-finite"), (edit(low__dir="nowhere"), "FileNotFoundError"), ("{", "JSONDecodeError"), *early]
    for mp, text in cases:
        o = call(mp)
        assert o["status"] == "ERROR" and text in o["reason"] and "groups" not in o, (text, o["reason"])
    write("LOWER", arm("w33_e1_low_s42", "r200", .6, .4))     # the marks are not case sensitive
    assert call(edit(low={"run": "w33_e1_low_s42", "dir": "LOWER"}))["status"] == "OK"
    for text, rows in (("found 99", ids[:99]), ("found 100", ids[:99] + ids[:1]), ("found 101", ids + ["z"])):
        (T / "refs_bad/data").mkdir(parents=True, exist_ok=True)
        (T / "refs_bad/data/test.csv").write_text("sample_id\n" + "\n".join(rows))
        o = call(MAP, args=("--refs", "refs_bad", "--boot", "1000"), refs=False)
        assert o["status"] == "ERROR" and text in o["reason"], o["reason"]
    # options
    for args, text in ((("--bot", "1000"), "unknown option"), (("--boot",), "has no value"), (("--boot", "--seed"), "has no value"),
                       (("--boot", "1000", "--boot", "2000"), "given twice"), (("--boot", "999"), "at least 1000"), (("--perm", "1000"), "unknown option"), (("--g2-map", "x"), "unknown option"),
                       (("--boot", "x"), "ValueError")):
        o = call(MAP, args=args)
        assert o["status"] == "ERROR" and text in o["reason"], (args, o["reason"])
    assert G.OPTIONS != E.OPTIONS
    # output: a real process; a path that cannot be written gives stderr and a non-zero code, nothing is left behind
    (T / "map.json").write_text(json.dumps(MAP))
    (T / "folder").mkdir()
    for out, rc in (("sub/new.json", 0), ("folder", 1)):
        p = subprocess.run([sys.executable, "e1_analyze.py", str(T / "map.json"), str(T / out), "--root", str(T), "--refs", "refs", "--boot", "1000"],
                           capture_output=True, text=True, cwd=Path(__file__).resolve().parent)
        assert p.returncode == rc and ("could not write" in p.stderr) == bool(rc), (p.returncode, p.stderr)
    assert json.loads((T / "sub/new.json").read_text())["status"] == "OK" and not list(T.rglob("*.tmp"))
    old, E.os.replace = E.os.replace, lambda a, b: (_ for _ in ()).throw(OSError("disk"))
    try:
        before = (T / "o.json").read_text()
        with contextlib.redirect_stderr(io.StringIO()) as err, contextlib.redirect_stdout(io.StringIO()):
            assert E.main(["x", str(T / "map.json"), str(T / "o.json")]) == 1 and "disk" in err.getvalue()
        assert (T / "o.json").read_text() == before and not list(T.rglob("*.tmp"))
    finally:
        E.os.replace = old
    with contextlib.redirect_stdout(io.StringIO()):
        assert E.main(["x", "m.json"]) == 2 and E.main(["x", "m.json", "--boot"]) == 2
finally:
    shutil.rmtree(T, ignore_errors=True)
print("e1_analyze: all checks passed")
