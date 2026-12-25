"""E3 power simulation, part 2: false-positive rate and power of alternative primary rules.  python e3_power2.py controls.csv OUT_JSON
Arm x seed deltas are simulated as effect + seed shift + prompt effect + residual, all resampled/estimated from the existing arms."""
import csv, json, sys
from collections import defaultdict
import numpy as np
SEEDS = (42, 43, 44); NB, NSIM = 1000, 4000; rng = np.random.default_rng(20261226)
T = defaultdict(dict)
for r in csv.DictReader(open(sys.argv[1], newline="")): T[(r["arm"], int(r["train_seed"]), r["stage"], r["set"])][r["prompt_id"]] = r
pids = sorted(T[("R0", 42, "S5", "base")])
def delta(arm, col): return np.array([[float(T[(arm, s, "S5", "raw_u200")][p][col]) - float(T[(arm, s, "S5", "base")][p][col]) for p in pids] for s in SEEDS])
D = {a: delta(a, "centroid_hz") for a in ("R0", "R1", "R2", "R3")}
sd_seed = float(np.sqrt(np.mean([D[a].mean(1).var(ddof=1) for a in D])))
W = np.zeros((NB, 20)); np.add.at(W, (np.repeat(np.arange(NB), 20), rng.integers(0, 20, (NB, 20)).ravel()), 1 / 20)
T19 = {.95: 2.0930, .975: 2.4334, .99: 2.8609}
def rules(X):                                  # X [NSIM, 3, 20] -> dict rule -> (up, down)
    m = X.mean(1); b = np.einsum("sp,bp->sb", m, W); mu = m.mean(1); se = m.std(1, ddof=1) / np.sqrt(20); sm = X.mean(2)
    q = {l: np.quantile(b, l, axis=1) for l in (.005, .025, .975, .995)}
    allp, alln = (sm > 0).all(1), (sm < 0).all(1)
    pct = (q[.025] > 0, q[.975] < 0); t95 = (mu - T19[.95] * se > 0, mu + T19[.95] * se < 0)
    se2 = np.sqrt(se ** 2 + sm.var(1, ddof=1) / 3); t2 = (mu - T19[.95] * se2 > 0, mu + T19[.95] * se2 < 0)
    return {"pct95": pct, "pct95+3seeds": (pct[0] & allp, pct[1] & alln), "pct99": (q[.005] > 0, q[.995] < 0), "t95": t95,
            "t95+3seeds": (t95[0] & allp, t95[1] & alln), "t95_seedvar": t2, "t95_seedvar+3seeds": (t2[0] & allp, t2[1] & alln)}
out = {"sd_seed": sd_seed, "table": {}}
for src in D:
    c = D[src] - D[src].mean(1, keepdims=True)
    for eff in (0, 40, 75, 120, 160):
        q = rng.integers(0, 20, (NSIM, 20)); X = np.transpose(c[:, q], (1, 0, 2)) + rng.normal(0, sd_seed, (NSIM, 3, 1)) + eff
        out["table"][f"{src}|{eff}"] = {k: [float(u.mean()), float(d.mean())] for k, (u, d) in rules(X).items()}
json.dump(out, open(sys.argv[2], "w"), indent=1)
ks = list(out["table"]["R0|0"]); print("sd_seed %.1f" % sd_seed); print("%-9s" % "src|eff", *("%-19s" % k for k in ks))
for k, v in out["table"].items(): print("%-9s" % k, *("%-19s" % ("%.3f / %.3f" % tuple(v[r])) for r in ks))
print("real arms:", {a: {k: ("UP" if u[0] else "DOWN" if d[0] else "-") for k, (u, d) in rules(D[a][None]).items()} for a in D})
