"""Study 1: closed-form quantities as functions of G (Gaussian noise unless stated), plus fixed-seed MC spot checks.

Output: results/closed_forms_G.json.   Run: python closed_forms_G.py  (about 20 s)
Quantities (Study 1 RECORD.md sections 5-6):
  rho2(mean, A*) = (G-1)/G (any noise law) ; rho2(current, Z*) = kappa_G^2 ; rho2(current, A*) = kappa_G^2 H ;
  rho2(rank, Z*) = 3(G-1)/(pi(G+1)) ; sign accuracy of the mean family (Sheppard) ;
  |a| <= sqrt(G-1) (Samuelson), P(|a| > 5) from a_i^2/(G-1) ~ Beta(1/2,(G-2)/2) ; E a^4 = 3(G-1)/(G+1) ;
  NFT weight range 0.5 +- min(sqrt(G-1), 5)/10 ; LOO-SD law sqrt(G/(G-1)) t_{G-2} (variance finite iff G >= 5) ;
  per-group-SD-vs-pooled boundary d0* = G + 1 (exact) ; EB(limma) and optimal-scale rho2 at the old-RM prior d0 = 16.4.
"""
import json
import math
import time
from pathlib import Path

import numpy as np
from scipy import stats

import glib
from glib import L

OUT = Path(__file__).resolve().parent / "results"
GS = [2, 3, 4, 6, 8, 12, 16, 24, 32]
D0_OLD = 16.4          # old-RM 30-s limma fit (REAL_DATA_ESTIMATORS.md)
D0_10S = 21.16         # old RM on the 10-s instrumental pool (study2 results/real_pool.json)


def mc_checks(G, rng, n=400_000):
    R = rng.standard_normal((n, G))
    a = L.current(R, eps=0.0, clip=None)
    out = {"max_abs_a": float(np.abs(a).max()), "E_a4_mc": float((a ** 4).mean()),
           "rho2_current_Z_mc": float((a * R).mean() ** 2 / ((a * a).mean() * (R * R).mean())),
           "rho2_mean_A_mc": L.adv_metrics(L.mean_centred(R), R)["rho2"]}
    if G >= 3:
        al, be = L.current_beta_params(G)
        out["ks_beta_p"] = float(stats.kstest(a[:, 0] ** 2 / (G - 1), "beta", args=(al, be)).pvalue)
    return out


def main():
    t0 = time.time()
    OUT.mkdir(exist_ok=True)
    rng = np.random.default_rng(20261215)
    rows = []
    for G in GS:
        k2 = L.kappa(G) ** 2
        row = {"G": G, "kappa2": k2, "rho2_mean_A": L.rho2_mean_A(G), "rho2_current_Z": k2,
               "rho2_current_A_H_old": k2 * L.H_of_d0(D0_OLD), "rho2_rank_Z": L.rho2_rank_vs_Z_gauss(G),
               "cost_of_sd_vs_mean_Z_homo": k2 / L.rho2_mean_A(G),
               "sign_acc_mean_family": L.sign_acc_mean_family_gauss(G), "samuelson_bound": math.sqrt(G - 1),
               "P_abs_a_gt_5": L.current_tail_prob(5.0, G), "E_a4": L.current_E_a4(G),
               "nft_weight_range": [0.5 - min(math.sqrt(G - 1), 5) / 10, 0.5 + min(math.sqrt(G - 1), 5) / 10],
               "loo_sd_variance_finite": G >= 5,
               "loo_sd_P_abs_gt_5": (2 * stats.t.sf(5 / math.sqrt(G / (G - 1)), df=G - 2)) if G >= 3 else None,
               "boundary_d0_numeric": L.boundary_d0(G), "boundary_d0_claim": G + 1}
        for lab, d0 in (("old30s", D0_OLD), ("pool10s", D0_10S)):
            sig2, wp = L.prior_nodes("sichi2", d0=d0, s0sq=1.0)
            w = L.eb_weight(d0, G)
            for alpha in (0.0, 1.0):
                row[f"{lab}_a{int(alpha)}_current"] = L.scale_rho2(L.family_c(1.0, 1.0, 1.0), G, sig2, wp, alpha)
                row[f"{lab}_a{int(alpha)}_pooled"] = L.scale_rho2(L.family_c(1.0, 0.0, 1.0), G, sig2, wp, alpha)
                row[f"{lab}_a{int(alpha)}_eb"] = L.scale_rho2(L.family_c(1.0, w, 1.0), G, sig2, wp, alpha)
                row[f"{lab}_a{int(alpha)}_optimal"] = L.optimal_scale_rho2(G, sig2, wp, alpha)
        row["mc"] = mc_checks(G, rng)
        rows.append(row)
        print(G, round(time.time() - t0, 1), flush=True)
    with open(OUT / "closed_forms_G.json", "w", encoding="utf8") as f:
        json.dump({"script": "closed_forms_G.py", "seconds": time.time() - t0, "rows": rows}, f, indent=1,
                  default=L.json_default)


if __name__ == "__main__":
    main()
