"""Independent pure-Python (stdlib only, no NumPy) re-computation of the A6 - A3 random-effects meta-analysis, run on
a different machine (A12 CPU cluster) with a different RNG (random.Random) as a cross-check of stats_extra.py.
Input: anonymised paired differences (no ids). usage: python3 meta_pure.py IN.json OUT.json"""
import json, math, random, sys
d = json.load(open(sys.argv[1]))["diffs"]
res = {}
for m in ("PQ", "CU", "CE", "MuQ_text_sim", "fade_cancel"):
    ys, vs, per = [], [], {}
    for fam, v in d.items():
        x = v[m]; n = len(x); g = random.Random(f"{fam}:{m}:a12")
        bs = [sum(x[g.randrange(n)] for _ in range(n)) / n for _ in range(10000)]
        mu = sum(bs) / len(bs); se = math.sqrt(sum((b - mu) ** 2 for b in bs) / (len(bs) - 1))
        ys.append(sum(x) / n); vs.append(se ** 2); per[fam] = {"mean": ys[-1], "se": se}
    w = [1 / v for v in vs]; yf = sum(wi * y for wi, y in zip(w, ys)) / sum(w)
    Q = sum(wi * (y - yf) ** 2 for wi, y in zip(w, ys)); k = len(ys)
    tau2 = max(0.0, (Q - (k - 1)) / (sum(w) - sum(wi * wi for wi in w) / sum(w)))
    ws = [1 / (v + tau2) for v in vs]; yr = sum(wi * y for wi, y in zip(ws, ys)) / sum(ws); se = math.sqrt(1 / sum(ws))
    res[m] = {"per_family": per, "mean": yr, "ci95": [yr - 1.96 * se, yr + 1.96 * se], "tau": math.sqrt(tau2),
              "I2": max(0.0, (Q - (k - 1)) / Q) if Q > 0 else 0.0}
    print(f"{m}: {yr:+.4f} [{yr-1.96*se:+.4f},{yr+1.96*se:+.4f}] tau={math.sqrt(tau2):.4f} I2={res[m]['I2']:.3f}")
json.dump(res, open(sys.argv[2], "w"), indent=1)
