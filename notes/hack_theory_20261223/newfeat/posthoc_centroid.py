"""POST HOC (written after newfeat_result.json was read): are the ten new drifts only the centroid drift in disguise?
Two predictions with ONE fitted constant each over the 50 raw cells: direct k*rho[r,f]; via centroid k*drift[r,centroid]*corr(centroid,f).
Then the direct rule after the centroid is partialled out of reward and feature in the pool, and out of the drift.  python posthoc_centroid.py OLD_DATA_DIR NEW.csv OUT.json"""
import csv, json, sys, itertools
from pathlib import Path
import numpy as np
from features import F
D, NEW = Path(sys.argv[1]), sys.argv[2]; ARMS = ["R0", "R1", "R2", "R3", "RPC"]; read = lambda p: list(csv.DictReader(open(p, newline="", encoding="utf-8")))
V = {r["key"]: np.array([float(r[f]) for f in F]) for r in read(NEW)}; cal = json.loads((D / "P3_CAL/calibration.json").read_text())["stats"]; z = lambda x, k: (x - cal[k]["mean"]) / cal[k]["std"]
rows = {(r["prompt_id"], int(r["k"])): r for r in read(D / "X06_bonpool/per_clip.csv") if r["model"] == "base"}; ab = {(r["prompt_id"], int(r["k"])): r for r in read(D / "out/c6/ab_pool.csv")}
pids = sorted({p for p, _ in rows}); g = lambda t, c: np.array([[float(t[p, k][c]) for k in range(32)] for p in pids]); cw = lambda x: (x - x.mean(-1, keepdims=True)).reshape(*x.shape[:-2], -1)
zm, zab = z(g(rows, "m3"), "m3"), z((z(g(ab, "ce"), "ce") + z(g(ab, "pq"), "pq")) / 2, "ab_raw")
R = cw(np.array([zm, (zm + zab) / 2, np.minimum(zm, zab), zab, g(ab, "pc")])); P = cw(np.array([[V[f"pool|{p}|{k}"] for k in range(32)] for p in pids]).transpose(2, 0, 1)); c = cw(g(rows, "centroid_hz"))
u = lambda A: A / np.sqrt((A ** 2).mean(-1, keepdims=True)); R, P, c = u(R), u(P), u(c); n = c.size; rho = R @ P.T / n; rc, fc = R @ c / n, P @ c / n
sdP = np.sqrt((cw(np.array([[V[f"pool|{p}|{k}"] for k in range(32)] for p in pids]).transpose(2, 0, 1)) ** 2).sum(-1) / (50 * 31)); sdc = np.sqrt((cw(g(rows, "centroid_hz")) ** 2).sum() / (50 * 31))
O, Oc = np.zeros((5, 10)), np.zeros(5)
for i, a in enumerate(ARMS):
    for s in (42, 43, 44):
        d = D / f"P3E_CK_{a}_s{s}_S5"; t, b = ({r["prompt_id"]: float(r["centroid_hz"]) for r in read(d / m / "per_clip_p3.csv")} for m in ("raw_u200", "base"))
        Oc[i] += np.mean([t[p] - b[p] for p in t]) / sdc / 3; O[i] += np.mean([(V[f"run|{a}|{s}|raw_u200|{p}"] - V[f"run|{a}|{s}|base|{p}"]) / sdP for p in t], 0) / 3
fit = lambda x, y: (lambda k: (float(k), float(1 - ((y - k * x) ** 2).sum() / (y ** 2).sum())))((x * y).sum() / (x * x).sum())
via = np.outer(Oc, fc); prho = R @ (P - np.outer(fc, c)).T / n; pO = O - via
cr = lambda x, y: (lambda a, b: float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum())))(x - x.mean(0), y - y.mean(0))
res = {"corr_feature_centroid": dict(zip(F, fc.round(3).tolist())), "centroid_drift_sd": Oc.round(3).tolist(), "direct": fit(rho, O), "via_centroid": fit(via, O), "centroid_removed": fit(prho, pO), "centroid_removed_centred_r": cr(prho, pO),
       "per_feature_best_kappa": {f: round(fit(rho[:, j], O[:, j])[0], 2) for j, f in enumerate(F)}, "per_feature_skill_own_kappa": {f: round(fit(rho[:, j], O[:, j])[1], 2) for j, f in enumerate(F)},
       "perm_rank_centroid_removed_r": sum(cr(prho[list(p)], pO) >= cr(prho, pO) - 1e-12 for p in itertools.permutations(range(5)))}
Path(sys.argv[3]).write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=0))
