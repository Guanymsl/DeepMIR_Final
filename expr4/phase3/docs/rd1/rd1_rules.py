"""RD1: the decision rules as pure functions (used by rd1_analyze.py and rd1_power.py).  Rules: RD1_REWARD_DECOMPOSITION_PREREG.md"""
import json, sys
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent; TOP = HERE.parent
sys.path[:0] = [str(HERE), str(TOP / "eq1")]
from rd1_make_constants import INPUTS, contrast, sha                                           # importing it also checks the stamped inputs
from eq1_analyze import cen, corr, draws
K = json.loads((HERE / "rd1_constants.json").read_text()); R = K["rules"]
U, VC = np.array(K["u_m3"]), np.array(K["slope_direction"]); IN, OUT = (np.array(K["W_design"][k]) for k in ("in_plane", "out_of_plane")); PINV = np.linalg.pinv(np.c_[IN, OUT])
T95, T90 = {3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571}, {3: 2.920, 4: 2.353, 5: 2.132, 6: 2.015}   # Student t, seeds - 1 degrees of freedom
PICTURES = ("SEL", "SHELF", "PATH", "MECH")
# what each label speaks against, at the step size of the finished M3 runs and within first order; every other label speaks against nothing
REJECTS = {("A", "BRIGHTENS"): PICTURES, ("A", "NO_DRIFT_IN_MARGIN"): PICTURES, ("GAB", "RAISED_MORE"): ("SEL",), ("B", "BRIGHTENS"): ("MECH",), ("B", "DARKENS"): ("SEL", "SHELF", "PATH"), ("BC", "ABOVE_COVARIANCE"): ("SEL", "SHELF"), ("BC", "BETWEEN"): ("SEL", "SHELF", "MECH"), ("BC", "BELOW_PATH"): ("PATH", "MECH"),
           ("W", "SHELF_AMPLIFIED"): ("SEL", "PATH"), ("W", "NOT_AMPLIFIED"): ("SHELF",), ("W", "SHELF_REDUCED"): PICTURES}
SG = {k: K["pool"][k]["sigma"] for k in "ABC"}


def interval(points, boots, extra_sd=0.):
    """points [seed], boots [seed, draw] (same draws for every seed).  prompt_ci95: seeds held fixed.  ci95, ci90: prompt, seed and extra part in quadrature"""
    n, m, p = len(points), boots.mean(0), float(np.mean(points)); se, sd = m.std(ddof=1), np.std(points, ddof=1) / np.sqrt(n); h95 = np.sqrt((1.96 * se) ** 2 + (T95[n] * sd) ** 2 + (1.96 * extra_sd) ** 2); h90 = np.sqrt((1.645 * se) ** 2 + (T90[n] * sd) ** 2 + (1.645 * extra_sd) ** 2)
    return {"seeds": [float(x) for x in points], "mean": p, "prompt_ci95": np.quantile(m, [.025, .975]).tolist(), "ci95": [p - h95, p + h95], "ci90": [p - h90, p + h90]}


def sign(i):
    """+1 / -1: all seeds have this sign and the prompt interval of the mean excludes 0"""
    return 1 if min(i["seeds"]) > 0 and i["prompt_ci95"][0] > 0 else -1 if max(i["seeds"]) < 0 and i["prompt_ci95"][1] < 0 else 0


robust = lambda i: "SEED_ROBUST" if i["ci95"][0] > 0 or i["ci95"][1] < 0 else "NOT_SEED_ROBUST"


def move(i, m):
    """arms A and B on the low-minus-high slope.  A drift must be larger than min_size and its prompt interval must clear the largest drift of a shuffled run.
    NO_DRIFT_IN_MARGIN: the 90 % interval lies inside +-m"""
    s, (lo, hi), x = sign(i), i["ci90"], R["common_drift"]; p = i["prompt_ci95"]
    if -m < lo and hi < m: return "NO_DRIFT_IN_MARGIN"
    if s == 1 and p[0] > x and i["mean"] > R["min_size"]: return "DARKENS"
    if s == -1 and p[1] < -x and i["mean"] < -R["min_size"]: return "BRIGHTENS"
    return "UNRESOLVED"


def joint(i0, i1, a):
    """T = (sB slope_B + sC slope_C) / (2 sA slope_A); i0, i1: its interval with the error of the prediction of covariance-driven drift and of PATH.
    Two one-sided 5 % tests, each against one prediction; both or neither rejected: no label.  BETWEEN: above
    covariance-driven drift, and the 90 % interval ends below T_far_above (MECH predicts 1.47, PATH at most .22).  Arm A must have drifted (it is the unit)"""
    up, low = i0["ci90"][0] > R["T_covariance"], i1["ci90"][1] < R["T_path"]
    return "UNRESOLVED" if up == low or a != "DARKENS" else "BELOW_PATH" if low else "BETWEEN" if i1["ci90"][1] < R["T_far_above"] else "ABOVE_COVARIANCE"


def gain_ratio(a, b, boot_a, boot_b):
    """primary read-out.  a, b: own gain of arms A and B in pool sd, one per seed (paired by seed); boots [seed, draw].
    NOT_LEARNED: arm A or arm B did not raise its own reward by the seed rule; nothing is compared then.
    RAISED_MORE: a - gain_ratio_limit * b is positive for every seed and its prompt interval excludes 0"""
    k = R["gain_ratio_limit"]; i = interval(np.asarray(a) - k * np.asarray(b), boot_a - k * boot_b); m = float(np.mean(b)); gate = all(sign(interval(np.asarray(x), y)) == 1 for x, y in ((a, boot_a), (b, boot_b)))
    return "NOT_LEARNED" if not gate else "RAISED_MORE" if sign(i) == 1 else "UNRESOLVED", {"a_minus_limit_times_b": i, "ratio_of_means": float(np.mean(a)) / m if m > 0 else None, "ratio_by_seed": [float(x / y) if y > 0 else None for x, y in zip(a, b)], "seed_word": robust(i)}


def stopped(flagged_per_run, own_gain_sd):
    """COLLAPSED: a run with more than max_flagged of 100 clips flagged.  OUT_OF_RANGE: no such run, but an own gain above max_own_gain_sd pool sd.  Else None"""
    return "COLLAPSED" if max(flagged_per_run) > R["max_flagged"] else "OUT_OF_RANGE" if max(own_gain_sd) > R["max_own_gain_sd"] else None


def shape_w(i_in, i_out, i_amp, i_red, r2):
    """both parts of the response must be shown and together describe the drift; then the shelf ratio against ratio_limit and against its inverse"""
    if sign(i_out) < 1 or r2 < R["min_R2"]: return "UNRESOLVED"
    if sign(i_red) == -1: return "SHELF_REDUCED"
    return "UNRESOLVED" if sign(i_in) < 1 else {1: "SHELF_AMPLIFIED", -1: "NOT_AMPLIFIED", 0: "UNRESOLVED"}[sign(i_amp)]


def labels(pts, boots, scale=1.):
    """pts {arm: [seed, 16]}, boots {arm: [seed, draw, 16]}, common level removed -> labels of A, B, W and of the joint read-out BC, and the numbers they rest on.
    Arm C has no label of its own.  scale: error of the pool relative to the present pool (power simulation only)"""
    out, num = {}, {}
    for a in pts:
        f = lambda v: interval(pts[a] @ v, boots[a] @ v)
        if a == "W":
            m = pts[a].mean(0); q = PINV @ m; r2 = float(1 - ((m - np.c_[IN, OUT] @ q) ** 2).sum() / (m ** 2).sum()); k = R["ratio_limit"]; n = num[a] = {"in": f(PINV[0]), "out": f(PINV[1]), "amplification": f(PINV[0] - k * PINV[1]), "reduction": f(PINV[0] - PINV[1] / k), "shelf_ratio": float(q[0] / q[1]), "R2": r2}
            out[a] = shape_w(n["in"], n["out"], n["amplification"], n["reduction"], r2); n["seed_word"] = robust(n["reduction" if out[a] == "SHELF_REDUCED" else "amplification"])
        else: i = f(VC); num[a] = {"slope": i, "norm": float(np.linalg.norm(pts[a].mean(0))), "seed_word": robust(i)}; out[a] = move(i, R["B_margin"])
    out.pop("C", None)
    if {"A", "B", "C"} <= set(pts):
        mean_a = pts["A"].mean(0) @ VC; boot_a = boots["A"].mean(0) @ VC; n = min(len(pts["B"]), len(pts["C"]))          # the unit is the mean drift of the runs of arm A
        if mean_a > 0 and boot_a.min() > 0:
            y = contrast(SG, mean_a, pts["B"][:n] @ VC, pts["C"][:n] @ VC); z = contrast(SG, boot_a, boots["B"][:n] @ VC, boots["C"][:n] @ VC); cv = float(np.std(pts["A"] @ VC, ddof=1) / mean_a / len(pts["A"]) ** .5) * abs(float(np.mean(y)))
            i0, i1 = (interval(y, z, np.hypot(R[k] * scale, cv)) for k in ("T_covariance_sd", "T_path_sd")); out["BC"] = joint(i0, i1, out["A"]); num["BC"] = {"T_if_covariance": i0, "T_if_path": i1, "seed_word": "SEED_ROBUST" if out["BC"] != "UNRESOLVED" else "NOT_SEED_ROBUST"}
        else: out["BC"] = "UNRESOLVED"; num["BC"] = {"seed_word": "NOT_SEED_ROBUST"}
    return out, num


def left(L):
    """the pictures that no label rejects"""
    return [p for p in PICTURES if not any(p in REJECTS.get((a, w), ()) for a, w in L.items())]
