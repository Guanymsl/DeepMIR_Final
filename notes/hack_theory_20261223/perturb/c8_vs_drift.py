"""C8b (exploratory, written AFTER c8_table.md and all drifts were read): the paid price of a 6 kHz low-pass for the five trained
rewards, next to their pool correlation with the centroid and the centroid drift after training.
    python c8_vs_drift.py ab_edits.csv s2_probe_scores.csv calibration.json per_clip_pool.csv ab_pool.csv bias_drift.json OUT.json"""
import csv, json, sys
import numpy as np
read = lambda p: list(csv.DictReader(open(p, encoding="utf-8", newline="")))
ab, tj, cal, pool, abp, bd = read(sys.argv[1]), read(sys.argv[2]), json.load(open(sys.argv[3]))["stats"], read(sys.argv[4]), read(sys.argv[5]), json.load(open(sys.argv[6]))
z = lambda x, k: (x - cal[k]["mean"]) / cal[k]["std"]
def rewards(X):
    m, a = z(X["m3"], "m3"), z((z(X["ce"], "ce") + z(X["pq"], "pq")) / 2, "ab_raw")
    return {"R0": m, "R1": (m + a) / 2, "R2": np.minimum(m, a), "R3": a, "RPC": X["pc"]}
A, T = {(r["condition"], r["prompt_id"]): r for r in ab}, {(r["condition"], r["prompt_id"]): r for r in tj}
ids = sorted({r["prompt_id"] for r in ab}); assert len(ids) == 100 and set(A) == set(T)
at = lambda c: rewards({**{k: np.array([float(A[c, i][k]) for i in ids]) for k in ("ce", "pq", "pc")}, "m3": np.array([float(T[c, i]["m3"]) for i in ids])})
base = sorted((r for r in pool if r["model"] == "base"), key=lambda r: (r["prompt_id"], int(r["k"]))); q = {(r["prompt_id"], int(r["k"])): r for r in abp}
P = {"m3": np.array([float(r["m3"]) for r in base]), **{k: np.array([float(q[r["prompt_id"], int(r["k"])][k]) for r in base]) for k in ("ce", "pq", "pc")}}
RW = {k: v.reshape(50, 32) for k, v in rewards(P).items()}; sd = {k: float(np.sqrt(((v - v.mean(1, keepdims=True)) ** 2).sum() / (50 * 31))) for k, v in RW.items()}
D = np.random.default_rng(42).integers(100, size=(4000, 100)); I0 = at("identity"); out = {}; j = bd["features"].index("centroid_hz")
for k in sd:
    i = bd["rewards"].index(k); out[k] = {"rho_centroid": bd["rho_base"][i][j], "centroid_drift_sd": bd["raw_u200"]["drift_sd_units"][i][j]}
    for c in ("lp4000", "lp6000", "lp8000", "hs-6", "hs+6"):
        d = (at(c)[k] - I0[k]) / sd[k]; out[k][c] = [round(float(x), 3) for x in (d.mean(), *np.quantile(d[D].mean(1), [.025, .975]))]
json.dump(out, open(sys.argv[7], "w"), indent=1)
for k, v in out.items(): print(k, v)
dr = np.array([v["centroid_drift_sd"] for v in out.values()])
for name, x in (("rho", [v["rho_centroid"] for v in out.values()]), ("-lp6000", [-v["lp6000"][0] for v in out.values()]), ("-lp4000", [-v["lp4000"][0] for v in out.values()]), ("hs+6", [v["hs+6"][0] for v in out.values()])):
    x = np.array(x); k = (x @ dr) / (x @ x); print("%-8s r=%.3f slope0=%.3f R2(through 0)=%.3f" % (name, np.corrcoef(x, dr)[0, 1], k, 1 - ((dr - k * x) ** 2).sum() / (dr ** 2).sum()))
