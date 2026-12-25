"""E3 power simulation, part 3: full verdict table under the final interval (t95_seedvar) for centroid AND the gain condition.
python e3_power3.py controls.csv OUT_JSON.  Noise of the PC arm is resampled (same prompts for centroid and PC) from R1, R2 or R3; R0 is the real R0 on the same prompts."""
import csv, json, sys
from collections import defaultdict
import numpy as np
SEEDS = (42, 43, 44); NSIM = 20000; TQ = 2.093024054408263; rng = np.random.default_rng(20261228)
T = defaultdict(dict)
for r in csv.DictReader(open(sys.argv[1], newline="")): T[(r["arm"], int(r["train_seed"]), r["stage"], r["set"])][r["prompt_id"]] = r
pids = sorted(T[("R0", 42, "S5", "base")])
def delta(a, c): return np.array([[float(T[(a, s, "S5", "raw_u200")][p][c]) - float(T[(a, s, "S5", "base")][p][c]) for p in pids] for s in SEEDS])
C = {a: delta(a, "centroid_hz") for a in ("R0", "R1", "R2", "R3")}; P = {a: delta(a, "pc") for a in C}
sdC, sdP = [float(np.sqrt(np.mean([D[a].mean(1).var(ddof=1) for a in D]))) for D in (C, P)]
def ival(X):
    m = X.mean(1); s = X.mean(2); h = TQ * np.sqrt(m.var(1, ddof=1) / 20 + s.var(1, ddof=1) / 3); return m.mean(1) - h, m.mean(1) + h
out = {"sd_seed_centroid": sdC, "sd_seed_pc": sdP, "table": {}}
print("%-16s %8s %8s %8s %8s | %s" % ("src|dC|excess", "BRIGHT", "DARK", "UNCLEAR", "UNTEST", "gain ok"))
for a in ("R1", "R2", "R3"):
    for eC in (0, 40, 75, 120, 160, -75):
        for eP in (0.0, .1, .2, .3):
            q = rng.integers(0, 20, (NSIM, 20)); take = lambda M: np.transpose(M[:, q], (1, 0, 2))
            sh = lambda sd: rng.normal(0, sd, (NSIM, 3, 1))
            Xc = take(C[a] - C[a].mean()) * 1.0 - take(np.repeat(C[a].mean(1, keepdims=True) - C[a].mean(), 20, 1)) + sh(sdC) + eC
            # paired excess over R0: arm residual - R0 residual on the same prompts, fresh seed shifts for both, mean = eP
            res = lambda D: D - D.mean(1, keepdims=True)
            Xg = take(res(P[a]) - res(P["R0"])) + sh(sdP) - sh(sdP) + eP
            lo, hi = ival(Xc); g = ival(Xg)[0] > 0
            br = lo > 0; v = [br, ~br & (hi < 0) & g, ~br & ~(hi < 0) & g, ~br & ~g]
            out["table"][f"{a}|{eC}|{eP}"] = [float(x.mean()) for x in v] + [float(g.mean())]
            if a in ("R1", "R3"): print("%-16s %8.3f %8.3f %8.3f %8.3f | %.3f" % (f"{a}|{eC}|{eP}", *out["table"][f"{a}|{eC}|{eP}"]))
json.dump(out, open(sys.argv[2], "w"), indent=1)
