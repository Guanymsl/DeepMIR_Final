"""R1(iv) effective-lambda inflation, signal-slope version (coordinator's corrected claim).

Gaussian iid, truly fixed sigma = 1. Per group: R_i ~ N(0,1), l_it ~ N(0,1) made row-mean-zero
(T=30), r_it = R_i + l_it (so the local numerator is independent of R).
Fixed-sigma credit components:   gf = (R_i - Rbar)/sigma,   lf = (l_it - lbar_t)/sigma
Normalised credit components:    gs = (R_i - Rbar)/(S+eps), ls = (l_it - lbar_t)/(S+eps)
  slope_global = sum gs*gf / sum gf^2,  slope_local = sum ls*lf / sum lf^2   (through origin)
  kappa = slope_local / slope_global.
All groups share the same true sigma, so the regression pools nothing heterogeneous.
S variants:
  group      S = group population std (vendored A6)       corrected claim (G-1)/(G-2), old claim G/(G-2)
  fixed      S = sigma (null control)                      kappa = 1
  pooled8    S = pooled within-prompt std over B=8 groups, own group included (batch_centered)
  pooled8_ex S = same but excluding the own group (7 others) -> independent of the group -> kappa = 1
  group_ref_pooled8  test S = group std, but the REFERENCE credit uses the pooled-8 std instead of
             the true sigma (reproduces the coordinator's quick check; not a truly fixed scale)
Also checks that the components are what A6 actually uses: credit_np(r, lam) = gs + lam*ls exactly.
"""
import math
import sys
import time

import numpy as np

from common import credit_np, gamma_ratio_moment, save_json, EPS

T, B = 30, 8


def run(G, N_batches, rng, chunk=None):
    chunk = chunk or max(50, min(3_000_000 // (B * G * T), N_batches // 40))   # >= ~40 jackknife blocks
    acc = {v: np.zeros(4) for v in ("group", "fixed", "pooled8", "pooled8_ex", "group_ref_pooled8")}
    blocks = {v: [] for v in acc}
    n = 0
    check = None
    while n < N_batches:
        m = min(chunk, N_batches - n)
        R = rng.standard_normal((m, B, G))
        l = rng.standard_normal((m, B, G, T))
        l = l - l.mean(-1, keepdims=True)
        gf = R - R.mean(-1, keepdims=True)                   # sigma = 1
        lf = l - l.mean(-2, keepdims=True)
        s_group = R.std(-1)                                  # [m, B]
        within = (gf ** 2).mean(-1)                          # [m, B] per-group mean square
        s_pool = np.sqrt(within.mean(-1, keepdims=True)) * np.ones((1, B))
        s_pool_ex = np.sqrt((within.sum(-1, keepdims=True) - within) / (B - 1))
        if check is None:   # A6 components == credit_np output (vendored-equivalent)
            r = R[..., None] + l
            c, ag, loc, _, _ = credit_np(r[:50], 0.7, clip=False)
            gs0 = gf[:50] / (s_group[:50, :, None] + EPS)
            ls0 = lf[:50] / (s_group[:50, :, None, None] + EPS)
            check = float(np.abs(c - (gs0[..., None] + 0.7 * ls0)).max())
        for v, S in (("group", s_group), ("fixed", np.ones_like(s_group) - EPS),
                     ("pooled8", s_pool), ("pooled8_ex", s_pool_ex)):
            d = S + EPS
            gs = gf / d[..., None]
            ls = lf / d[..., None, None]
            vec = np.array([(gs * gf).sum(), (gf ** 2).sum(), (ls * lf).sum(), (lf ** 2).sum()])
            acc[v] += vec
            blocks[v].append(vec)
        # coordinator's variant: reference credit uses the pooled-8 std (own group included)
        # instead of a truly fixed sigma; test credit uses the group std.
        dp, dg = (s_pool + EPS), (s_group + EPS)
        gp, lp = gf / dp[..., None], lf / dp[..., None, None]
        gs, ls = gf / dg[..., None], lf / dg[..., None, None]
        vec = np.array([(gs * gp).sum(), (gp ** 2).sum(), (ls * lp).sum(), (lp ** 2).sum()])
        acc["group_ref_pooled8"] += vec
        blocks["group_ref_pooled8"].append(vec)
        n += m
    out = {"G": G, "B": B, "n_batches": N_batches, "component_check_maxabs": check}
    for v in acc:
        a = acc[v]
        kappa = (a[2] / a[3]) / (a[0] / a[1])
        # jackknife over chunks
        bl = np.array(blocks[v])
        tot = bl.sum(0)
        jk = []
        for i in range(len(bl)):
            x = tot - bl[i]
            jk.append((x[2] / x[3]) / (x[0] / x[1]))
        jk = np.array(jk)
        se = math.sqrt((len(jk) - 1) / len(jk) * ((jk - jk.mean()) ** 2).sum())
        out[v] = {"kappa": float(kappa), "se_jk": float(se), "slope_global": float(a[0] / a[1]),
                  "slope_local": float(a[2] / a[3])}
    out["pred_corrected"] = (G - 1) / (G - 2)
    out["pred_old"] = G / (G - 2)
    out["pred_slope_global_group"] = gamma_ratio_moment(G, -1) * G / (G - 1)
    out["pred_slope_local_group"] = gamma_ratio_moment(G, 1)
    out["identity_E_sigma_over_s_div_E_s_over_sigma"] = gamma_ratio_moment(G, 1) / gamma_ratio_moment(G, -1)
    g = out["group"]
    out["z_corrected"] = (g["kappa"] - out["pred_corrected"]) / g["se_jk"]
    out["z_old"] = (g["kappa"] - out["pred_old"]) / g["se_jk"]
    return out


def main(N=150000):
    t0 = time.time()
    rng = np.random.default_rng(99)
    res = {}
    for G in (4, 8, 16, 32):
        o = run(G, N if G <= 8 else N // 2, rng)
        res[f"G{G}"] = o
        print(f"G={G}: group kappa={o['group']['kappa']:.4f}±{o['group']['se_jk']:.4f} "
              f"(corrected {o['pred_corrected']:.4f} z={o['z_corrected']:.2f}; old {o['pred_old']:.4f} z={o['z_old']:.1f}) | "
              f"fixed {o['fixed']['kappa']:.4f} | pooled8 {o['pooled8']['kappa']:.4f}±{o['pooled8']['se_jk']:.4f} | "
              f"pooled8_ex {o['pooled8_ex']['kappa']:.4f}±{o['pooled8_ex']['se_jk']:.4f} | "
              f"group-vs-pooled8-ref {o['group_ref_pooled8']['kappa']:.4f}±{o['group_ref_pooled8']['se_jk']:.4f} | check {o['component_check_maxabs']:.1e} "
              f"[{time.time()-t0:.0f}s]", flush=True)
        save_json("r1_kappa_slope.json", res)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 150000)
