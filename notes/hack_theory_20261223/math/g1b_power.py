#!/usr/bin/env python3
"""Power of the P1 and P1n rules of G1B_PREREG.md v2.2 (sec. 8), by simulation with the functions of g1b_analyze.py.

  python g1b_power.py --pool POOL.csv [--reps 400] [--boot 400] [--seed 20261224]

World: per prompt, 4 of the 32 real pool clips (reward and centroid) are drawn without replacement as trunks; the other
28 are the pool of that replication (n = 28 in all estimators). Regenerated reward at every level
= mu_p + sqrt(VR) [rho (r - mu_p) + sqrt(1 - rho^2) sqrt(V_p) xi], xi ~ N(0, 1), with mu_p, V_p of the 32 clips.
eta* is solved on the 28-clip pool of each replication, as the analysis would do. The SDE branches and the regenerated
centroids are copies of the trunk values; they enter neither P1 nor P1n. Replication i uses the same random draws in
every row. Plain ASCII markdown goes to standard output.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

import g1b_analyze as g

ROWS = [(rho, 1.0) for rho in (0.80, 0.86, 0.90, 0.93, 0.9614, 0.99)] + [(0.9614, vr) for vr in (0.95, 0.90, 0.85, 0.80, 1.10)]
LABELS = ("ADAPTER_ABOVE_SELECTION", "SELECTION_CONSISTENT", "ADAPTER_BELOW_SELECTION", "WEIGHT_DEPENDENT", "NO_TEST")


def world(rng, r, c, rho, vr):
    """One synthetic audit: (pool_r, pool_c, data) in the layout of g1b_analyze.per_prompt."""
    P, n = r.shape
    J, JB = g.C["n_trunk"], g.C["n_sde_trunk"]
    order = rng.permuted(np.tile(np.arange(n), (P, 1)), axis=1)
    tr, rest = order[:, :J], np.sort(order[:, J:], axis=1)
    rt, ct = np.take_along_axis(r, tr, 1), np.take_along_axis(c, tr, 1)
    mu, sd = r.mean(1)[:, None, None], np.sqrt(r.var(1, ddof=1))[:, None, None]
    xi = rng.standard_normal((P, J, len(g.LEVELS)))
    data = {"trunk_r": rt, "trunk_c": ct,
            "ode_r": mu + np.sqrt(vr) * (rho * (rt[..., None] - mu) + np.sqrt(1 - rho ** 2) * sd * xi),
            "ode_c": np.repeat(ct[..., None], len(g.LEVELS), 2),
            "sde_r": np.repeat(rt[:, :JB, None], 2, 2), "sde_c": np.repeat(ct[:, :JB, None], 2, 2)}
    return np.take_along_axis(r, rest, 1), np.take_along_axis(c, rest, 1), data


def replicate(r, c, rho, vr, seed, i, boot):
    pr, pc, data = world(np.random.default_rng([seed, i]), r, c, rho, vr)
    e = g.bootstrap(g.per_prompt(pr, pc, data, g.solve_eta(pr)[0]), pr.shape[1], boot, seed + 1 + i)
    a1 = g.decide_flags(e)["A1_ODE"]["0.6"]
    p = g.decide_p1({w: e[f"Q_r|{w}|0.6"] for w in g.SELECTIONS}, {w: e[f"Qn_r|{w}|0.6"] for w in g.SELECTIONS}, e["VR|0.6"], a1)
    get = lambda k: [p["weights"][w][k] for w in g.DECISION]
    return {**{k: get(k) for k in ("Q", "sd_boot", "z", "Qn", "Qn_sd_boot", "zn")},
            "VR": e["VR|0.6"]["value"], "A1": a1, "P1": p["label"], "P1n": p["P1n"]["label"]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pool", required=True)
    ap.add_argument("--reps", type=int, default=400)
    ap.add_argument("--boot", type=int, default=400)
    ap.add_argument("--seed", type=int, default=20261224)
    a = ap.parse_args(argv)
    colmap = json.loads((Path(__file__).resolve().parent / "g1b_colmap.json").read_text(encoding="utf-8"))
    r, c = g.load_pool(a.pool, colmap)
    ref, se = g.g2_share("high06", "m3")
    f = lambda v, d: "/".join(f"{x:.{d}f}" for x in v)
    crit = g.C["z_crit"]
    tab = {"Q": [], "Qn": [], "lab": []}
    for rho, vr in ROWS:
        res = [replicate(r, c, rho, vr, a.seed, i, a.boot) for i in range(a.reps)]
        col = lambda k: np.array([x[k] for x in res], float)
        head = f"| {rho:g} | {vr:.2f} | "
        for q, sd, z in (("Q", "sd_boot", "z"), ("Qn", "Qn_sd_boot", "zn")):
            tab[q].append(head + " | ".join((f(col(q).mean(0), 3), f(col(sd).mean(0), 4), f(col(q).std(0, ddof=1), 4),
                          f(100 * (col(z) < -crit).mean(0), 1), f(100 * (col(z) > crit).mean(0), 1))) + " |")
        for rule in ("P1", "P1n"):
            lab = [x[rule] for x in res]
            rate = [f"{100 * lab.count(k + s) / a.reps:.1f}" for s in ("", "_A1FLAG") for k in LABELS]
            tab["lab"].append(head + rule + " | " + " | ".join(rate) + " | "
                              + (f"{col('VR').mean():.3f} ({col('VR').std(ddof=1):.3f}) | {100 * col('A1').mean():.1f} |" if rule == "P1" else "| |"))
        print(f"row rho = {rho:g}, VR = {vr:g} done", file=sys.stderr, flush=True)

    print(f"{a.reps} replications per row, {a.boot} bootstrap resamples, seed {a.seed}; n = {r.shape[1] - g.C['n_trunk']} pool clips per prompt")
    print(f"in each replication. Reference {ref:.10f}, se_G2 {se:.6f}. Triples are lin/exp/om4; rates in percent,")
    print(f"Monte Carlo standard error at most {50 / np.sqrt(a.reps):.1f}. Validity checks are not applied.")
    print(f"sha256 pool {g.sha256(a.pool)}")
    print(f"sha256 g1b_analyze.py {g.sha256(g.__file__)}")
    for q, name in (("Q", "Q_r(0.6; w), z_w"), ("Qn", "Qn_r(0.6; w), zn_w")):
        print(f"\n{name}:\n\n| rho | VR | mean | mean bootstrap sd | empirical sd | z < -1.96 | z > 1.96 |".replace("| z ", "| zn " if q == "Qn" else "| z "))
        print("|---|---|---|---|---|---|---|\n" + "\n".join(tab[q]))
    print("\nLabels; columns with + carry the suffix _A1FLAG (CONS = SELECTION_CONSISTENT, WDEP = WEIGHT_DEPENDENT, NT = NO_TEST;")
    print("VR(0.6) = mean (empirical sd) of its estimate; A1 = rate of the flag A1_ODE(0.6)):\n")
    print("| rho | VR | rule | ABOVE | CONS | BELOW | WDEP | NT | ABOVE+ | CONS+ | BELOW+ | WDEP+ | NT+ | VR(0.6) | A1 |")
    print("|" + "---|" * 15 + "\n" + "\n".join(tab["lab"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
