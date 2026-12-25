"""E3 power simulation, part 4: what the change of the interval does to the label DARKENS, and how often a darkened arm is called UNTESTABLE.
python e3_power4.py controls.csv OUT_JSON.  old = mean +- 1.96 * prompt-only standard error (stand-in for the percentile interval of the draft)."""
import csv, json, sys
from collections import defaultdict
import numpy as np
SEEDS = (42, 43, 44); NSIM = 30000; TQ = 2.093024054408263; SD_C, SD_P = 25.9, .058; rng = np.random.default_rng(1)
T = defaultdict(dict)
for r in csv.DictReader(open(sys.argv[1], newline="")): T[(r["arm"], int(r["train_seed"]), r["stage"], r["set"])][r["prompt_id"]] = r
pids = sorted(T[("R0", 42, "S5", "base")])
D = lambda a, c: np.array([[float(T[(a, s, "S5", "raw_u200")][p][c]) - float(T[(a, s, "S5", "base")][p][c]) for p in pids] for s in SEEDS])
res = lambda X: X - X.mean(1, keepdims=True)
def ival(x):
    m, s = x.mean(1), x.mean(2); mu = m.mean(1)
    h, o = TQ * np.sqrt(m.var(1, ddof=1) / 20 + s.var(1, ddof=1) / 3), 1.96 * m.std(1) / np.sqrt(20)
    return mu - h, mu + h, mu - o, mu + o
out = {}
for a in ("R1", "R3"):
    for eC in (0, -75, -120):
        for eP in (.1, .2, .3):
            q = rng.integers(0, 20, (NSIM, 20)); take = lambda M: np.transpose(M[:, q], (1, 0, 2)); sh = lambda sd: rng.normal(0, sd, (NSIM, 3, 1))
            c = ival(take(res(D(a, "centroid_hz"))) + sh(SD_C) + eC); g = ival(take(res(D(a, "pc")) - res(D("R0", "pc"))) + sh(SD_P) - sh(SD_P) + eP)
            v = {"DARKENS_new": (c[1] < 0) & (g[0] > 0), "DARKENS_old": (c[3] < 0) & (g[2] > 0), "UNTESTABLE_with_centroid_hi_below_0": (c[1] < 0) & (g[0] <= 0)}
            out[f"{a}|{eC}|{eP}"] = {k: round(float(x.mean()), 4) for k, x in v.items()}; print(a, eC, eP, out[f"{a}|{eC}|{eP}"])
json.dump(out, open(sys.argv[2], "w"), indent=1)
