"""RD1: probability of every label under every picture.  python rd1_power.py [OUT.json]   (about 10 minutes; no RD1 result is read)
Noise: prompt residuals of finished runs, resampled; seed noise from the finished runs.  The simulation calls rd1_rules.labels and rd1_rules.gain_ratio
(with its learning gate).  It leaves out flagged clips, the range rule (separate table below), the learning gates of BC, A, B and W, and the fallback to update 50."""
import sys
from statistics import NormalDist
import numpy as np
import rd1_make_constants as M
import rd1_rules as Q
from rd1_make_constants import load, moments, write
from eq1_analyze import cen
K = Q.K; ARM = "ABCW"; NSIM = 1000; NB = 200
v = {a: np.array(K["arms"][a]["w"]) for a in ARM}; al = {a: K["arms"][a]["alpha"] for a in ARM}; sg = {a: K["pool"][a]["sigma"] for a in ("M3", *ARM)}
g = {a: np.array(K["pool"][a]["group_differential"]) for a in ("M3", *ARM)}; S, P, c, h, beta = (np.array(K[k]) for k in ("S", "P12", "c", "h", "beta")); D = np.array(K["m3_drift_seeds"]); N = np.array(K["shuffled_drift_seeds"]); Dm = D.mean(0); size = np.linalg.norm(cen(Dm))
RES = [cen(x) - cen(Dm) * float(cen(x) @ cen(Dm)) / size ** 2 for x in D]


PC = np.array(K["P_centred"]); EX = K["errors"]; SECOND = np.array(EX["second_order_C_over_M3"]) * size; SE_BETA = EX["se_of_slope_of_S_beta"] / EX["slope_of_S_beta"]; ARMS = {a: (al[a], v[a]) for a in ARM}
_, _, L_, M_, REAL_, _ = load(); MO = moments(L_ - L_.mean(1, keepdims=True), M_ - M_.mean(1, keepdims=True)); M0 = [x.mean(0) for x in MO]; UP = max(1., EX["b_error_fold_over_bootstrap"])
DESIGNS = {"frozen: 3 seeds per arm": ({}, 1.), "3 seeds, all pool moments also from 32 clips on each of 125 training prompts": ({}, .53), "5 seeds for B and C (16 runs)": ({"B": 5, "C": 5}, 1.)}
SENSITIVITY = {"step of B and C half that of A": {"B": .5, "C": .5}, "step of B and C 0.7 of A": {"B": .7, "C": .7}, "step of A twice that of B and C": {"A": 2.}}


LARGE, SMALL, HOLD = 1.11, 1.3, "drawn from the sampling error, both conditions hold"


def holding(rng):
    """true / measured slopes, drawn until the measured slopes are neither too large by LARGE nor too small by SMALL"""
    while True:
        f = 1 + rng.normal() * SE_BETA
        if 1 / LARGE < f < SMALL: return f


def conditions():
    """chance that the sampling error of the edit slopes alone breaks each condition: true / measured = 1 + se z, and the other reading, measured / true = 1 + se z"""
    p = NormalDist().cdf; s = SE_BETA
    return {"relative_se": s, **{f"{w} by {k}": {"distance_in_se": abs(f - 1) / s, "chance": p(-abs(f - 1) / s), "chance_other_reading": p(-abs(1 / f - 1) / s)} for w, k, f in (("too large", LARGE, 1 / LARGE), ("too small", SMALL, SMALL), ("too large", 1.2, 1 / 1.2), ("too small", 1.4, 1.4), ("too large", 1.8, 1 / 1.8))}}


def world(name, rng, b_scale, a_d_h=M.PATH_RATIO, slopes=None):
    """mean drifts in one possible world: the pool prompts are drawn again (so the true covariance differs from the one behind b and beta).
    slopes: true band slopes = this factor x the measured ones; default: a random factor with the sampling error of the edits"""
    if name == "NOTHING": return {a: 0 * c for a in ARM}
    i = rng.integers(50, size=50); m = [a + UP * b_scale * (b[i].mean(0) - a) for a, b in zip(M0, MO)]; x = M.truth(name, *m, ARMS, beta, Dm, PC, a_d_h, holding(rng) if slopes == HOLD else slopes or 1 + rng.normal() * SE_BETA * (name == "PATH")); return x | {"C": x["C"] + cen(SECOND)}


def simulate(mu, s, seeds, rng, ri, rs, n_seeds, step, cv=.2, cap=1.5):
    """one experiment.  Drift of a run = s * step * mu * lognormal(cv), limited to cap x the size of the M3 drift (this cuts mainly arms A and W); plus seed noise:
    a shuffled mean drift with random sign and an M3-run residual scaled by the drift size ('finished') or at full size whatever the drift ('pessimistic');
    plus prompt noise"""
    idx = rng.integers(100, size=100); pts, bo = {}, {}; W = rng.multinomial(100, np.full(100, .01), NB) / 100
    for a in ARM:
        y, z = [], []
        for _ in range(n_seeds.get(a, 3)):
            m = cen(s * step.get(a, 1.) * mu[a] * np.exp(rng.normal(0, cv))); n = np.linalg.norm(m) / size; m = m * min(1, cap / max(n, 1e-9)); n = min(n, cap)
            m = m + rng.choice([-1, 1]) * cen(N[rng.integers(3)]) + rng.choice([-1, 1]) * RES[rng.integers(3)] * (n if seeds == "finished" else 1.); e = rs[rng.integers(3)][idx] + n * ri[rng.integers(3)][idx]
            y.append(m + e.mean(0)); z.append(m + W @ e)
        pts[a], bo[a] = np.array(y), np.array(z)
    return pts, bo


def cell(what, name, s, seeds, ri, rs, n_seeds={}, b_scale=1., step={}, ratio=M.PATH_RATIO, cap=1.5, slopes=None):
    rng = np.random.default_rng(7); KEYS = ("A", "B", "BC", "W"); T = {a: {} for a in (*KEYS, "left")}; rob = {a: 0 for a in KEYS}; kept = only = 0
    for _ in range(NSIM):
        L, num = Q.labels(*simulate(world(name, rng, b_scale, ratio, slopes), s, seeds, rng, ri, rs, n_seeds, step, cap=cap), b_scale); l = Q.left(L); kept += name in l; only += l == [name]
        for a in KEYS: rob[a] += num[a]["seed_word"] == "SEED_ROBUST"
        for k, w in (L | {"left": "+".join(l) or "NONE"}).items(): T[k][w] = T[k].get(w, 0) + 1
    x = {"case": what, "seed_noise": seeds, "picture": name, "s": s, "a_h_over_a_d": ratio if name == "PATH" else None, "cap": cap, "true_slopes_over_measured": slopes, "true_picture_not_rejected": round(kept / NSIM, 3), "only_true_picture_left": round(only / NSIM, 3), **{k: {w: round(n / NSIM, 3) for w, n in sorted(t.items())} for k, t in T.items()}, "seed_robust": {a: round(n / NSIM, 3) for a, n in rob.items()}}
    print(what[:34], "|", seeds[:4], name, x["a_h_over_a_d"] or "", s, f"kept {kept / NSIM:.2f} only {only / NSIM:.2f} |", *(" ".join(f"{w[:10]}:{p:.2f}" for w, p in x[k].items()) + " |" for k in ("B", "BC", "W")), flush=True); return x


def readouts():
    """why the joint read-out: chance to lie above the 95 % point that SEL gives at s = 1 without a cap, for five read-outs (3 seeds; seed noise 1.4 dB on the slope)"""
    rng = np.random.default_rng(5); f = {"B": lambda a, b, c: b, "C": lambda a, b, c: c, "B / A": lambda a, b, c: b / a * SGB, "C / A": lambda a, b, c: c / a * SGC, "(B + C) / 2A": lambda a, b, c: (b * SGB + c * SGC) / 2 / a}; SGB, SGC = sg["B"] / sg["A"], sg["C"] / sg["A"]; n = 4 * NSIM
    wd = {(k, r): [world(k, rng, 1., r) for _ in range(n)] for k, r in (("SEL", 0), ("SHELF", 0), ("PATH", 0.), ("PATH", M.PATH_RATIO), ("PATH", .5), ("PATH", .75))}
    def draw(w, s, cap, step={}):
        o = []
        for a in "ABC": x = np.array([y[a] for y in w])[:, None] * s * step.get(a, 1.) * np.exp(rng.normal(0, .2, (n, 3, 1))); o.append((x * np.minimum(1, cap * size / np.linalg.norm(x, axis=2, keepdims=True)) @ Q.VC + rng.normal(0, 1.4, (n, 3))).mean(1))
        return {k: g(*o) for k, g in f.items()}
    lim = {k: np.quantile(x, .95) for k, x in draw(wd["SEL", 0], 1., 99.).items()}; cases = {"s=1": (1., 99.), "s=1, cap 1.5": (1., 1.5), "s=0.5, cap 1.5": (.5, 1.5), "s=1.5, cap 1.5": (1.5, 1.5), "s=1, B and C at half step": (1., 99., {"B": .5, "C": .5})}
    return {c: {f"{k} {r}" if k == "PATH" else k: {o: round(float(np.mean(x > lim[o])), 3) for o, x in draw(w, *a).items()} for (k, r), w in wd.items()} for c, a in cases.items()}


def gain_power(pair, truth, n, limits=(1.25, 1.4, 1.74)):
    """chance of RAISED_MORE for own gains truth = (A, B) in pool sd (a number, or one number per run).  Run-to-run noise: log-normal with the sd of the finished M3 gains, of which the share
    `pair` is common to the two runs of a seed (the true share is unknown); plus the gains of a shuffled run with random sign; prompt noise of finished runs"""
    rng = np.random.default_rng(11); G = K["gains"]; sd, s, be = G["log_sd_over_seeds_of_M3_gain"], np.array(G["pool_sd"]), beta; f = lambda x: np.stack([x[:, :16] @ be, x[:, 16] - x[:, :16] @ be], 1) / s[:2]
    inf, sh = ([f(REAL_[f"{a}_s{k}"]) - f(REAL_["base"]) for k in (42, 43, 44)] for a in ("inf", "shuf")); W = rng.multinomial(100, np.full(100, .01), NB) / 100; o = {k: [0, 0, 0] for k in limits}; keep = Q.R["gain_ratio_limit"]
    for _ in range(NSIM):
        idx = rng.integers(100, size=100); common = rng.normal(0, sd * pair ** .5, n); pt, bo = [], []
        for j, g0 in enumerate(np.array([np.broadcast_to(x, n) for x in truth])):
            x = np.array([g0[i] * np.exp(z + rng.normal(0, sd * (1 - pair) ** .5)) * (e / e.mean())[idx] + rng.choice([-1, 1]) * sh[rng.integers(3)][idx, j] for i, z in enumerate(common) for e in [inf[rng.integers(3)][:, j]]]); pt.append(x.mean(1)); bo.append((W @ x.T).T)
        for k in limits: Q.R["gain_ratio_limit"] = k; l, i = Q.gain_ratio(*pt, *bo); o[k][0] += l == "RAISED_MORE"; o[k][1] += l == "RAISED_MORE" and i["seed_word"] == "SEED_ROBUST"; o[k][2] += l == "NOT_LEARNED"
    Q.R["gain_ratio_limit"] = keep; return {str(k): {"label": a / NSIM, "label_and_SEED_ROBUST": b / NSIM, "NOT_LEARNED": c / NSIM} for k, (a, b, c) in o.items()}


def gain_table():
    G = K["gains"]["pictures_fitted_to_the_M3_runs"]; own = {k: (x["N"][0][0], x["N"][1][1]) for k, x in G.items()}; T = {"SEL (ratio 1)": own["SEL"], "true ratio 1.25 (exact selection at 2 sd)": (1.25, 1.), "MECH": own["MECH"], "PATH": own["PATH"], "PATH, A limited to 1.6 sd": (1.6, own["PATH"][1]), "PATH at half step": tuple(x / 2 for x in own["PATH"]), "SHELF": own["SHELF"], "PATH with a_h/a_d = 0.253": (own["PATH"][1] / M.PATH_RATIO, own["PATH"][1])}
    return [{"truth": k, "own_gain_A_B": [round(x, 3) for x in t], "share_of_seed_noise_common_to_A_and_B": p, "seeds": n, "by_limit": gain_power(p, t, n)} for k, t in T.items() for n in (3, 4, 5) for p in ((0., .5, .8) if n == 3 else (.5,))]


def unequal_steps():
    """SEL (true ratio 1, gain fit): chance of a false RAISED_MORE when arm B moves less far than arm A, or when one or two runs of B do not move at all"""
    k = K["gains"]["pictures_fitted_to_the_M3_runs"]["SEL"]["N"][0][0]; T = {**{f"step of B {f}": k * f for f in (1., .8, .7, .6, .5, .3, .1, 0., -.2)}, "one run of B stalls": [k, k, 0.], "two runs of B stall": [k, 0., 0.]}
    return [{"case": n, "share_of_seed_noise_common_to_A_and_B": p, **gain_power(p, (k, b), 3, (Q.R["gain_ratio_limit"],))[str(Q.R["gain_ratio_limit"])]} for n, b in T.items() for p in (0., .5, .8)]


def range_rule(pic):
    """chance that the range rule fires although nothing collapsed: own gain of a run = predicted gain x lognormal(seed sd of the M3 gain), runs independent.
    Steps of the drift fit.  The drift fit does not give the own gain of B and C (except SEL, equal to A); they are given the larger value of A and W: an upper bound"""
    sd = K["gains"]["log_sd_over_seeds_of_M3_gain"]; p = lambda g0, k: 1 - NormalDist().cdf(float(np.log(k / g0)) / sd); o = []
    for n, x in pic.items():
        A, W = (float(cen(x[a]) @ v[a] / sg[a]) for a in "AW")
        for s in (1., 1.5):
            for k in (6., Q.R["max_own_gain_sd"]): a, w = (1 - (1 - p(s * g0, k)) ** 3 for g0 in (A, W)); o.append({"picture": n, "s": s, "limit": k, "own_gain_A": round(s * A, 2), "own_gain_W": round(s * W, 2), "arm_A": round(a, 4), "arm_W": round(w, 4), "any_of_four_at_most": round(1 - (1 - a) * (1 - w) * (1 - max(a, w)) ** 2, 4)})
    return o


def main(out):
    *_, real, _ = load(); f = lambda a: [(x := cen(real[f"{a}_s{s}"][:, :16] - real["base"][:, :16])) - x.mean(0) for s in (42, 43, 44)]; ri, rs = f("inf"), f("shuf"); pic = {k: M.truth(k, *M0, ARMS, beta, Dm, PC) for k in Q.PICTURES}
    y = cen(S @ v["W"]); rat = lambda x: float((y @ PC @ x / (y @ PC @ y)) / ((y @ x - y @ PC @ x) / (y @ y - y @ PC @ y))); J = {"n_sim": NSIM, "largest_monte_carlo_se": round(.5 / NSIM ** .5, 3), "noise_free_slope_at_s1": {k: {a: round(float(x[a] @ Q.VC), 2) for a in ARM} for k, x in pic.items()},
         "shelf_ratio_of_W": {k: round(rat(x["W"]), 2) for k, x in pic.items()}, "noise_free_norm_at_s1_over_M3_before_cap": {k: {a: round(float(np.linalg.norm(x[a]) / size), 2) for a in ARM} for k, x in pic.items()}}
    J["own_gain_ratio"] = gain_table()
    for x in J["own_gain_ratio"]: print(x["truth"], x["seeds"], x["share_of_seed_noise_common_to_A_and_B"], [(k, *y.values()) for k, y in x["by_limit"].items()])
    J["false GAB label when A and B make unequal steps"] = unequal_steps(); J["range rule without a collapse"] = range_rule(pic)
    for x in J["false GAB label when A and B make unequal steps"] + J["range rule without a collapse"]: print(*x.values())
    J["readouts"] = readouts(); print(*J["readouts"].items(), sep="\n"); C = J["cells"] = []
    for d, (design, (n, b)) in enumerate(DESIGNS.items()):
        for seeds in ("finished", "pessimistic")[:1 if d else 2]:
            for name in (*Q.PICTURES, "NOTHING"): C += [cell(design, name, s, seeds, ri, rs, n, b) for s in ((1.,) if name == "NOTHING" or d else (.5, .75, 1., 1.5))]
    for r in (0., .4, .5, .75): C.append(cell("frozen, other a_h/a_d", "PATH", 1., "finished", ri, rs, ratio=r))
    for k, st in SENSITIVITY.items(): C += [cell(k, n, 1., "finished", ri, rs, step=st) for n in ("SEL", "SHELF", "PATH")]
    for n in Q.PICTURES: C.append(cell("no cap on the drift of a run", n, 1., "finished", ri, rs, cap=99.))
    for f in (.7, .75, .8, 1 / 1.2, .85, 1 / LARGE, 1., 1.1, 1.2, 1.3, 1.4, 1.5, 1.8): C += [cell("error of the measured slopes", "PATH", s, "finished", ri, rs, slopes=round(f, 3)) for s in (.5, 1., 1.5)]
    C += [cell("slope conditions hold", "PATH", s, "finished", ri, rs, slopes=HOLD) for s in (.5, 1., 1.5)]; J["slope conditions"] = conditions(); print(J["slope conditions"])
    write(out, J)


if __name__ == "__main__": main(sys.argv[1] if len(sys.argv) > 1 else Q.HERE / "rd1_power.json")
