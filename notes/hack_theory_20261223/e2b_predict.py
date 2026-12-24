"""E2b predictions from the Base pool, BEFORE any NFT run against another head exists (GPU_SPEC.md section 3.3).

    python e2b_predict.py <EXPR4_ROOT> <out/c4 dir> <out dir>

Reads (read-only): <c4 dir>/s3_pool_scores.csv (heads m0..m3 [, tunejury] on the Base pool, 50 prompts x 16 clips,
from c4_multihead.py), ext/X06_bonpool/per_clip.csv (spectral features) and ext/X06_bonpool/_features.npz (embeddings).
Writes e2b_predictions.json and one direction file g_<head>_<space>.npy per head and embedding space.

For every head h (scores s_h):
  b_h(f)   = pooled within-prompt regression slope Cov(f, s_h) / Var(s_h) of the spectral feature f on the score,
             i.e. the first-order prediction of  d f / d s_h  under selection / exponential tilt (THEORY.md T1);
  r_h(f)   = pooled within-prompt Pearson correlation;
  g_h      = mean over prompts of the within-prompt covariance Cov_k(s_h, e) in an embedding space (the C5 direction);
  sd_h     = pooled within-prompt SD of s_h (the unit in which a gain is "one within-prompt SD").
CIs: bootstrap over the 50 prompts (2000 draws, seed 20261223).  Also cos(g_h, g_m3) with CI and the split-half
reliability of g_h (random halves of the prompts, Spearman-Brown).  numpy only.
"""
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT, C4, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
OUT.mkdir(parents=True, exist_ok=True)
B, SPLITS, SEED, K = 2000, 200, 20261223, 16
FEATS = ("centroid_hz", "rolloff85_hz", "hf_ratio", "bw30_hz", "rms")
SPACES = ("vggish", "clap_audio", "passt_logits")
t0 = time.time()


def read(p):
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


s3 = read(C4 / "s3_pool_scores.csv")
HEADS = [h for h in ("m0", "m1", "m2", "m3", "tunejury") if h in s3[0]]
keys = [r["key"] for r in s3]
pids = sorted({r["prompt_id"] for r in s3})
assert len(s3) == 800 and len(set(keys)) == 800 and len(pids) == 50, (len(s3), len(set(keys)), len(pids))
pi = {p: i for i, p in enumerate(pids)}
S = {h: np.full((50, K), np.nan) for h in HEADS}
for r in s3:
    _, pid, k = r["key"].split("|")
    for h in HEADS:
        S[h][pi[pid], int(k[1:])] = float(r[h])
assert all(np.isfinite(S[h]).all() for h in HEADS), "pool scores incomplete"

pc = {(r["prompt_id"], int(r["k"])): r for r in read(ROOT / "ext/X06_bonpool/per_clip.csv") if r["model"] == "base"}
F = {f: np.array([[float(pc[(p, k)][f]) for k in range(K)] for p in pids]) for f in FEATS}
prod = np.array([[float(pc[(p, k)]["m3"]) for k in range(K)] for p in pids])
z = np.load(ROOT / "ext/X06_bonpool/_features.npz", allow_pickle=True)
zi = {str(k): i for i, k in enumerate(z["keys"].tolist())}
rows = np.array([[zi[f"base|cfg1|s50|{p}|k{k}"] for k in range(K)] for p in pids])
E = {}
for s in SPACES:
    a = np.asarray(z[s], dtype=np.float64)
    a = a.mean(1) if a.ndim == 3 else a                         # VGGish: frame mean
    E[s] = a[rows]                                              # [50, 16, d]

rng = np.random.default_rng(SEED)
picks = rng.integers(0, 50, (B, 50))
W = np.zeros((B, 50))
np.add.at(W, (np.repeat(np.arange(B), 50), picks.ravel()), 1.0 / 50)


def ci(v):
    return [float(np.nanquantile(v, .025)), float(np.nanquantile(v, .975))]


def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


res = {"meta": {"bootstrap": B, "splits": SPLITS, "seed": SEED, "prompts": 50, "K": K, "heads": HEADS,
                "m3_cpu_vs_production_max_abs_diff": float(np.abs(S["m3"] - prod).max())}, "heads": {}}
G = {}
for h in HEADS:
    sc = S[h] - S[h].mean(1, keepdims=True)
    var_p = (sc ** 2).sum(1) / (K - 1)                          # per-prompt within variance [50]
    out = {"sd_within": float(np.sqrt(var_p.mean())), "sd_within_ci95": ci(np.sqrt(W @ var_p)),
           "sd_total": float(S[h].std(ddof=1)), "mean": float(S[h].mean()), "features": {}, "spaces": {}}
    for f in FEATS:
        fc = F[f] - F[f].mean(1, keepdims=True)
        cov_p = (sc * fc).sum(1) / (K - 1)
        fvar_p = (fc ** 2).sum(1) / (K - 1)
        b = float(cov_p.mean() / var_p.mean())
        bb = (W @ cov_p) / (W @ var_p)
        r = float(cov_p.mean() / np.sqrt(var_p.mean() * fvar_p.mean()))
        rb = (W @ cov_p) / np.sqrt((W @ var_p) * (W @ fvar_p))
        out["features"][f] = {"slope_per_score_unit": b, "slope_ci95": ci(bb), "slope_per_within_sd": b * out["sd_within"],
                              "r_within": r, "r_ci95": ci(rb), "slope_ci_excludes_0": bool(ci(bb)[0] > 0 or ci(bb)[1] < 0)}
    for s in SPACES:
        ec = E[s] - E[s].mean(1, keepdims=True)
        cp = np.einsum("pk,pkd->pd", sc, ec) / (K - 1)          # per-prompt covariance vectors [50, d]
        g = cp.mean(0)
        G[(h, s)] = (g, cp)
        np.save(OUT / f"g_{h}_{s}.npy", g)
        rel = []
        r2 = np.random.default_rng(SEED + 1)
        for _ in range(SPLITS):
            perm = r2.permutation(50)
            rel.append(cos(cp[perm[:25]].mean(0), cp[perm[25:]].mean(0)))
        half = float(np.mean(rel))
        out["spaces"][s] = {"norm": float(np.linalg.norm(g)), "reliability_half": half,
                            "reliability_full": float(2 * half / (1 + half)) if half > -1 else None}
    res["heads"][h] = out
for h in HEADS:
    for s in SPACES:
        g, cp = G[(h, s)]
        g3, cp3 = G[("m3", s)]
        gb, g3b = W @ cp, W @ cp3
        cb = np.einsum("bd,bd->b", gb, g3b) / (np.linalg.norm(gb, axis=1) * np.linalg.norm(g3b, axis=1))
        res["heads"][h]["spaces"][s].update(cos_with_m3=cos(g, g3), cos_with_m3_ci95=ci(cb))
res["meta"]["seconds"] = time.time() - t0
(OUT / "e2b_predictions.json").write_text(json.dumps(res, indent=1))
print("m3 parity (CPU head vs production) max abs diff:", res["meta"]["m3_cpu_vs_production_max_abs_diff"])
for h in HEADS:
    o = res["heads"][h]
    c = o["features"]["centroid_hz"]
    print("%-8s sd_within %.3f | centroid slope %+.0f Hz/unit [%+.0f, %+.0f] r %+.3f [%+.3f, %+.3f] | cos(g, g_m3) vggish %.3f [%.2f, %.2f] rel %.2f" % (
        h, o["sd_within"], c["slope_per_score_unit"], *c["slope_ci95"], c["r_within"], *c["r_ci95"],
        o["spaces"]["vggish"]["cos_with_m3"], *o["spaces"]["vggish"]["cos_with_m3_ci95"], o["spaces"]["vggish"]["reliability_full"]))
    print("         " + "  ".join("%s %+.3g%s" % (f, o["features"][f]["slope_per_score_unit"], "" if o["features"][f]["slope_ci_excludes_0"] else "(ns)") for f in FEATS))
