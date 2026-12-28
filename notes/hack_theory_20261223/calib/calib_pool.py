"""Can the M3 reward be corrected before training so that it no longer pays for a darker sound?   EXPLORATORY, no verdict.  CPU, seconds.
Rules fixed before the first run (2026-12-26):
 * corrected reward = M3 - lam * b * x, with x = centroid (one regressor) or centroid and rolloff (two); b = within-prompt least-squares slope
   of M3 on x in the Base pool; lam = 1 (main) or 2 (over-correction).
 * b is always estimated on other prompts than the ones it is tested on (5 folds of 10 prompts).
 * Test = best-of-n selection inside the pool, n = 4 (as many clips per prompt as one training round) and 32: mean feature of the selected clip
   minus mean of all clips of that prompt, in within-prompt SD.  Expected value over random groups of 4 is computed exactly from the ranks.
 * Second reading: the retrospective rule drift = kappa * rho with kappa = 0.328 (f3_predictions.json).
 * Comparison: the mixtures R1 and R2 that were really trained, and M3 itself.  Interval: 4000 bootstraps over prompts.
python calib_pool.py DATA_DIR OUT.json"""
import csv, json, sys
from math import comb
from pathlib import Path
import numpy as np
D = Path(sys.argv[1]); F = ["m3", "ce", "cu", "pc", "pq", "clap", "centroid_hz", "rolloff85_hz"]; K = 0.3283
rd = lambda p: list(csv.DictReader(open(D / p, newline="", encoding="utf-8")))
ab = {(r["prompt_id"], r["k"]): r for r in rd("out/c6/ab_pool.csv")}
rows = [r for r in rd("X06_bonpool/per_clip.csv") if r["model"] == "base"]; pid = sorted({r["prompt_id"] for r in rows})
X = np.full((50, 32, 8), np.nan)
for r in rows: X[pid.index(r["prompt_id"]), int(r["k"])] = [float((ab[r["prompt_id"], r["k"]] if f in ("ce", "cu", "pc", "pq") else r)[f]) for f in F]
assert np.isfinite(X).all()
W = X - X.mean(1, keepdims=True); sd = np.sqrt((W ** 2).sum((0, 1)) / (50 * 31)); W = W / sd
cal = json.loads((D / "P3_CAL/calibration.json").read_text())["stats"]; z = lambda x, k: (x - cal[k]["mean"]) / cal[k]["std"]
zm, zab = z(X[..., 0], "m3"), z((z(X[..., 1], "ce") + z(X[..., 4], "pq")) / 2, "ab_raw")
fold = np.random.default_rng(20261226).permutation(50) % 5
def corrected(cols, lam):
    out = np.empty((50, 32)); bs = []
    for f in range(5):
        a = W[fold != f].reshape(-1, 8); b = np.linalg.lstsq(a[:, cols], a[:, 0], rcond=None)[0]; bs.append(b)
        out[fold == f] = W[fold == f][:, :, 0] - lam * W[fold == f][:, :, cols] @ b
    return out, np.mean(bs, 0).round(3).tolist()
R, slopes = {"M3": W[..., 0], "R1 mean(M3, Audiobox)": (zm + zab) / 2, "R2 min(M3, Audiobox)": np.minimum(zm, zab)}, {}
for n, c, l in (("M3 - centroid", [6], 1), ("M3 - 2 x centroid", [6], 2), ("M3 - centroid - rolloff", [6, 7], 1)): R[n], slopes[n] = corrected(c, l)
boot = np.random.default_rng(1).integers(0, 50, (4000, 50))
def sel(r, n):
    """expected feature of the best of n clips drawn without replacement out of the 32, per prompt [50, 8]"""
    w = np.array([comb(i, n - 1) for i in range(32)]) / comb(32, n)
    return np.einsum("k,pkf->pf", w, np.take_along_axis(W, np.argsort(r, 1)[..., None], 1))
res = {}
for n, r in R.items():
    c = r - r.mean(1, keepdims=True); rho = np.einsum("pk,pkf->f", c, W) / np.sqrt((c ** 2).sum() * (W ** 2).sum((0, 1)))
    res[n] = {"rho": dict(zip(F, rho.round(3).tolist())), "kappa_rho_centroid_hz": round(K * rho[6] * sd[6], 1)}
    for m in (4, 32):
        s = sel(r, m); b = s[boot].mean(1); lo, hi = np.percentile(b, [2.5, 97.5], 0)
        res[n][f"best_of_{m}"] = {f: [round(float(v), 3) for v in (s[:, j].mean(), lo[j], hi[j])] for j, f in enumerate(F)}
        res[n][f"best_of_{m}"]["centroid in Hz"] = [round(float(v) * sd[6]) for v in (s[:, 6].mean(), lo[6], hi[6])]
        q = b[:, 0] / sel(R["M3"], m)[boot].mean(1)[:, 0]
        res[n][f"best_of_{m}"]["share of the M3 gain kept"] = [round(float(v), 3) for v in (s[:, 0].mean() / sel(R["M3"], m)[:, 0].mean(), *np.percentile(q, [2.5, 97.5]))]
json.dump({"slopes": slopes, "results": res}, open(sys.argv[2], "w"), indent=1); print(slopes)
for n, v in res.items():
    print(f"{n:26s} rho_m3 {v['rho']['m3']:+.2f} rho_cent {v['rho']['centroid_hz']:+.3f} |", *(f"bo{m}: M3 kept {v[f'best_of_{m}']['share of the M3 gain kept']} centroid Hz {v[f'best_of_{m}']['centroid in Hz']} |" for m in (4, 32)))
    print(" " * 27 + "bo32 SD:", *(f"{f[:5]} {v['best_of_32'][f][0]:+.2f}" for f in F))
