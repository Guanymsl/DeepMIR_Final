"""Are the real per-second training rewards heavy-tailed enough to matter for group-standardized credit?  (REAL check of
RB7; D1-ext reward samples at one checkpoint; development prompts.)  Every statistic is compared with a Gaussian null
that has the same pooled within-group covariance V, the same group sizes and the same centering, so small-G centering
effects and the strong time correlation are in the null.  The real value can exceed it through non-Gaussian tails, through
per-prompt scale differences (kurt_pooled only; the other statistics cancel pure scale), or through per-prompt
differences in covariance shape (all statistics, e.g. clip_frac; see review/RB7_MATH_REVIEW.md finding 4).
Statistics (fully observed samples only, groups with >= 3 of them):
  kurt_pooled   excess kurtosis of within-group residuals r - mean_group, each second scaled by its pooled sd
  kurt_groupstd same, each group's residuals scaled by that group's own residual sd (removes prompt-to-prompt scale)
  maxA_frac     fraction of groups whose largest |global advantage| (population std, as in RB7) exceeds 0.95 sqrt(G-1)
  clip_frac     fraction of double-centered local credits (lambda = 1, divided by the group std of R) with |.| > 5
  spike_share   mean over groups of the largest single |local credit|^2 over the sum of squares of the group's credit
usage: python heavy_tail_check.py OUT.json d1x_gram.pt [--groups a:b] [--null 400]"""
import json, sys
import numpy as np
sys.path.insert(0, ".")
from d1_analysis import load, subset   # noqa: E402

CLIP = 5.0


def valid(groups):
    out = []
    for g in groups:
        r = g["r"][g["mask"].all(1)]
        if len(r) >= 3:
            out.append(r)
    return out


def stats(rs, sd):
    e_all, e_grp, maxA, clip, spike = [], [], [], [], []
    for r in rs:
        G, T = r.shape
        e = r - r.mean(0, keepdims=True)
        e_all.append((e / sd).ravel())
        e_grp.append((e / (e.std() + 1e-12)).ravel())
        R = r.mean(1)
        s = R.std()                                    # population std
        A = (R - R.mean()) / (s + 1e-12)
        maxA.append(np.abs(A).max() > 0.95 * np.sqrt(G - 1))
        D = r - R[:, None]
        D = D - D.mean(0, keepdims=True)
        D = D - D.mean(1, keepdims=True)
        L = D / (s + 1e-12)
        clip.append(np.abs(L) > CLIP)
        q = L.ravel() ** 2
        spike.append(q.max() / q.sum())
    kurt = lambda x: float(np.mean(x ** 4) / np.mean(x ** 2) ** 2 - 3)
    return {"kurt_pooled": kurt(np.concatenate(e_all)), "kurt_groupstd": kurt(np.concatenate(e_grp)),
            "maxA_frac": float(np.mean(maxA)), "clip_frac": float(np.mean(np.concatenate([c.ravel() for c in clip]))),
            "spike_share": float(np.mean(spike))}


def main(out, path, keep=None, n_null=400):
    d = load(path)
    if keep is not None:
        d = subset(d, keep)
    rs = valid(d["groups"])
    T = rs[0].shape[1]
    S, dof = np.zeros((T, T)), 0
    for r in rs:
        c = r - r.mean(0, keepdims=True)
        S += c.T @ c
        dof += len(r) - 1
    V = S / dof
    sd = np.sqrt(np.diag(V))
    real = stats(rs, sd)
    rng = np.random.default_rng(0)
    Lc = np.linalg.cholesky(V + 1e-9 * np.eye(T))
    null = [stats([rng.standard_normal(r.shape) @ Lc.T for r in rs], sd) for _ in range(n_null)]
    res = {"label": "REAL per-second training rewards (D1-ext, one checkpoint, development prompts) vs Gaussian null "
                    "with the same within-group covariance, group sizes and centering",
           "file": path.replace("\\", "/").split("/")[-2], "groups": len(rs), "group_sizes": sorted({len(r) for r in rs}),
           "n_null": n_null, "real": real, "null_mean": {}, "null_q95": {}, "p_upper": {}}
    for k in real:
        v = np.array([x[k] for x in null])
        res["null_mean"][k] = float(v.mean())
        res["null_q95"][k] = float(np.quantile(v, 0.95))
        res["p_upper"][k] = float((1 + (v >= real[k]).sum()) / (1 + len(v)))
    json.dump(res, open(out, "w"), indent=1)
    for k in real:
        print(f"{k:14s} real {real[k]:.4f}  null mean {res['null_mean'][k]:.4f}  q95 {res['null_q95'][k]:.4f}  "
              f"p {res['p_upper'][k]:.3f}")


if __name__ == "__main__":
    args, keep, n_null = sys.argv[1:], None, 400
    if "--groups" in args:
        i = args.index("--groups"); a, b = map(int, args[i + 1].split(":")); keep = range(a, b); args = args[:i] + args[i + 2:]
    if "--null" in args:
        i = args.index("--null"); n_null = int(args[i + 1]); args = args[:i] + args[i + 2:]
    main(args[0], args[1], keep, n_null)
