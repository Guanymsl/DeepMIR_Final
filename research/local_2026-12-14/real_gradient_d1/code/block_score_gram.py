"""Within-sample Gram of the unit-credit block gradients (REAL D1): K[b,b'] = mean_{g,i} <d_{g,i,b}, d_{g,i,b'}>, the
analogue of the window-score Gram K in RB5 (rm_robustness/RB5_NOISE_CORRELATION.md).  Reports tr(PK)/tr(K) (share of
block-gradient energy along the common direction) and, for RM error correlation rho between blocks, the RM-noise
variance of the local part at lambda = 1 relative to the global part:
    ratio(rho) = (1 - rho) tr((I-P)K) / ((1 + (T-1) rho) tr(PK)).
usage: python block_score_gram.py OUT.json FILE.pt [...]"""
import json, sys
import numpy as np
from d1_analysis import load

out = []
for p in sys.argv[2:]:
    d = load(p)
    G, lab = np.asarray(d["gram"]), d["labels"]
    idx = {tuple(l): k for k, l in enumerate(lab)}
    n = 1 + max(l[0] for l in lab); gs = 1 + max(l[1] for l in lab); T = 1 + max(l[3] for l in lab)
    Ks = []
    for g in range(n):
        for i in range(gs):
            ii = [idx[(g, i, "unit", b)] for b in range(T)]
            Ks.append(G[np.ix_(ii, ii)])
    K = np.mean(Ks, 0)
    P = np.ones((T, T)) / T
    # group jackknife of the energy shares and tr(PK)/tr(K) (review T6)
    per_group = np.array(Ks).reshape(n, gs, T, T).mean(1)

    def stats(Kx):
        return np.concatenate([np.diag(Kx) / np.trace(Kx), [np.trace(P @ Kx) / np.trace(Kx)]])
    jk = np.array([stats(np.delete(per_group, g, 0).mean(0)) for g in range(n)])
    jk_se = np.sqrt((n - 1) / n * ((jk - jk.mean(0)) ** 2).sum(0))
    tPK, tQK = float(np.trace(P @ K)), float(np.trace((np.eye(T) - P) @ K))
    corr = K / np.sqrt(np.outer(np.diag(K), np.diag(K)))
    out.append({"file": p.replace("\\", "/").split("/")[-2], "T_blocks": T, "K_diag_share": (np.diag(K) / np.trace(K)).tolist(),
                "K_corr": corr.tolist(), "trPK_over_trK": tPK / (tPK + tQK),
                "K_diag_share_jackknife_se": jk_se[:T].tolist(), "trPK_over_trK_jackknife_se": float(jk_se[T]),
                "local_over_global_noise_var_lambda1": {f"{r:g}": (1 - r) * tQK / ((1 + (T - 1) * r) * tPK)
                                                         for r in (-.1, 0., .3, .6, .9)}})
    print(out[-1]["file"], "trPK/trK %.3f" % out[-1]["trPK_over_trK"],
          {k: round(v, 2) for k, v in out[-1]["local_over_global_noise_var_lambda1"].items()},
          "mean offdiag corr %.2f" % float((corr.sum() - T) / (T * T - T)))
json.dump(out, open(sys.argv[1], "w"), indent=1)
