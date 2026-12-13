"""R1: random group std effects for G in {4,8,16,32}.

All expectations are means over groups of per-group statistics (no pooling of correlations
across groups with different scales). Gaussian R_i ~ N(0, sigma^2), sigma = 1 w.l.o.g.

(i)   max |a_i| vs sqrt(G-1)  (Gaussian, Cauchy and adversarial one-outlier groups)
(ii)  E[a_i z_i] vs E[s/sigma] formula
(iii) E[sigma/s] formula
(iv)  effective-lambda inflation. Model: r_it = R_i + l_it - mean_t l_it with l_it ~ N(0, sl^2)
      independent of R ("local numerator orthogonal to R"); score proxy h_it = z_i + l_it/sl.
      A6 credit (vendored-equivalent credit_np, group s + eps) vs the same credit with a fixed
      sigma.  kappa_eff = [E(local part)/E(global part)]_random-s / [same]_fixed-sigma.
      Claim: G/(G-2) (= E[sigma/s]/E[s/sigma]).  Alternative derivation: (G-1)/(G-2).
(v)   E[sigma^2/s^2] = G/(G-3); E[sigma^4/s^4] finite iff G > 5 (running means + Hill tail index)
(vi)  l/s ~ sqrt(G/(G-1)) t_{G-1} (KS test), kurtosis behaviour
Null control: sigma known (fixed) -> kappa = 1, l/sigma Gaussian.
"""
import math
import sys
import time

import numpy as np
from scipy import stats

from common import credit_np, gamma_ratio_moment, save_json, EPS

T = 30


def hill(x, k):
    """Hill estimator of the tail index alpha from the k largest values of positive x."""
    xs = np.sort(x)[-(k + 1):]
    return 1.0 / np.mean(np.log(xs[1:] / xs[0]))


def part_i_to_iii_v_vi(G, N, rng):
    out = {}
    chunk = 500000
    acc = {k: [] for k in ("az", "s", "inv_s", "inv_s2", "inv_s4", "maxabs_a")}
    ratios_s = []
    lt = []
    n = 0
    while n < N:
        m = min(chunk, N - n)
        R = rng.standard_normal((m, G))
        mu_hat = R.mean(1, keepdims=True)
        s = R.std(1)
        a = (R - mu_hat) / (s[:, None] + EPS)
        acc["az"].append((a * R).mean(1))                 # z_i = R_i (sigma=1, mu=0)
        acc["s"].append(s)
        acc["inv_s"].append(1 / s)
        acc["inv_s2"].append(1 / s ** 2)
        acc["inv_s4"].append(1 / s ** 4)
        acc["maxabs_a"].append(np.abs(a).max(1))
        l = rng.standard_normal(m)                         # independent local numerator
        lt.append(l / s)
        n += m
    for k in acc:
        acc[k] = np.concatenate(acc[k])
    lt = np.concatenate(lt)
    # (i)
    out["i_bound"] = math.sqrt(G - 1)
    out["i_max_abs_a_gauss"] = float(acc["maxabs_a"].max())
    Rc = rng.standard_cauchy((200000, G))
    ac = (Rc - Rc.mean(1, keepdims=True)) / (Rc.std(1, keepdims=True) + EPS)
    out["i_max_abs_a_cauchy"] = float(np.abs(ac).max())
    adv = np.zeros(G); adv[0] = 1.0
    out["i_adversarial_one_outlier"] = float(np.abs((adv - adv.mean()) / (adv.std() + EPS)).max())
    out["i_violations"] = int((acc["maxabs_a"] > math.sqrt(G - 1) + 1e-12).sum() + (np.abs(ac) > math.sqrt(G - 1) + 1e-12).sum())
    # (ii) (iii)
    for key, arr, pred in (("ii_E_az", acc["az"], gamma_ratio_moment(G, -1)),
                           ("ii_E_s_over_sigma", acc["s"], gamma_ratio_moment(G, -1)),
                           ("iii_E_sigma_over_s", acc["inv_s"], gamma_ratio_moment(G, 1))):
        mu, se = arr.mean(), arr.std(ddof=1) / math.sqrt(len(arr))
        out[key] = {"mc": float(mu), "se": float(se), "pred": pred, "z": float((mu - pred) / se)}
    out["ii_fixed_scale_null_E_az"] = {"pred": (G - 1) / G}
    # distribution of G s^2 / sigma^2 vs chi2_{G-1}
    ks = stats.kstest(G * acc["s"][:200000] ** 2, stats.chi2(G - 1).cdf)
    out["chi2_law_ks"] = {"stat": float(ks.statistic), "p": float(ks.pvalue)}
    # (v) moments; SE only meaningful when the next moment is finite
    for key, arr, p in (("v_E_sigma2_over_s2", acc["inv_s2"], 2), ("v_E_sigma4_over_s4", acc["inv_s4"], 4)):
        pred = gamma_ratio_moment(G, p)
        finite_var = math.isfinite(gamma_ratio_moment(G, 2 * p))
        mu = arr.mean()
        se = arr.std(ddof=1) / math.sqrt(len(arr))
        # running mean at N/64, N/16, N/4, N (divergence diagnostic) and batch-of-16 spread
        Ns = [len(arr) // 64, len(arr) // 16, len(arr) // 4, len(arr)]
        running = [float(arr[:k].mean()) for k in Ns]
        batches = arr[: (len(arr) // 16) * 16].reshape(16, -1).mean(1)
        out[key] = {"mc": float(mu), "se_naive": float(se), "se_valid": finite_var, "pred": pred,
                    "running_means": running, "running_N": Ns,
                    "batch16_median": float(np.median(batches)), "batch16_min": float(batches.min()),
                    "batch16_max": float(batches.max())}
    # tail index of sigma/s: theory alpha = G-1 (density of chi2 near 0)
    out["v_hill_tail_index_sigma_over_s"] = {"k=1000": float(hill(acc["inv_s"], 1000)),
                                             "k=10000": float(hill(acc["inv_s"], 10000)),
                                             "theory": G - 1}
    # (vi) l/s ~ sqrt(G/(G-1)) t_{G-1}
    scaled = lt * math.sqrt((G - 1) / G)
    ks = stats.kstest(scaled[:500000], stats.t(G - 1).cdf)
    var_pred = G / (G - 1) * (G - 1) / (G - 3) if G > 3 else math.inf
    mu4 = np.mean(lt ** 4)
    kurt_pred = 3 + 6 / (G - 1 - 4) if G - 1 > 4 else math.inf
    Ns = [len(lt) // 64, len(lt) // 16, len(lt) // 4, len(lt)]
    kurt_running = [float(np.mean(lt[:k] ** 4) / np.mean(lt[:k] ** 2) ** 2) for k in Ns]
    out["vi_t_law"] = {"ks_stat": float(ks.statistic), "ks_p": float(ks.pvalue),
                       "var_mc": float(lt.var()), "var_pred": var_pred,
                       "var_se_naive": float(np.std(lt ** 2, ddof=1) / math.sqrt(len(lt))),
                       "kurtosis_running": kurt_running, "kurtosis_N": Ns, "kurtosis_pred": kurt_pred,
                       "hill_tail_index_abs": float(hill(np.abs(lt), 10000)), "tail_theory": G - 1}
    # null control: known sigma -> l/sigma is N(0,1), kurtosis 3
    ln = rng.standard_normal(len(lt) // 4)
    out["vi_null_fixed_sigma_kurtosis"] = float(np.mean(ln ** 4) / np.mean(ln ** 2) ** 2)
    return out


def part_iv(G, N, rng, sl=1.0, chunk=None):
    """Effective-lambda inflation of A6 under random group s, Gaussian, orthogonal local part."""
    chunk = chunk or max(1000, 4_000_000 // (G * T))
    keys = ("gG_r", "gL_r", "gG_f", "gL_f")
    per = {k: [] for k in keys}
    n = 0
    while n < N:
        m = min(chunk, N - n)
        R = rng.standard_normal((m, G))
        l = sl * rng.standard_normal((m, G, T))
        l = l - l.mean(-1, keepdims=True)
        r = R[..., None] + l
        hz = R                                  # global score proxy z_i (sigma = 1)
        hl = l / sl                             # local score proxy
        for tag, scale in (("r", None), ("f", 1.0 - EPS)):
            _, ag, loc, _, _ = credit_np(r, 1.0, scale=scale, clip=False)
            per["gG_" + tag].append((ag * hz).mean(1))                      # global part
            per["gL_" + tag].append((loc * hl).mean((1, 2)))                # local part
        n += m
    for k in keys:
        per[k] = np.concatenate(per[k])
    E = {k: per[k].mean() for k in keys}
    # ratio-of-means with delta-method SE (per-group influence)
    kappa = (E["gL_r"] / E["gG_r"]) / (E["gL_f"] / E["gG_f"])
    infl = (per["gL_r"] / E["gL_r"] - per["gG_r"] / E["gG_r"] - per["gL_f"] / E["gL_f"] + per["gG_f"] / E["gG_f"])
    se = kappa * infl.std(ddof=1) / math.sqrt(N)
    claim = G / (G - 2)
    alt = (G - 1) / (G - 2)
    res = {"kappa_eff_mc": float(kappa), "se": float(se), "claim_G_over_Gm2": claim,
           "alt_Gm1_over_Gm2": alt, "z_vs_claim": float((kappa - claim) / se), "z_vs_alt": float((kappa - alt) / se),
           "global_mult_rand_over_fixed": float(E["gG_r"] / E["gG_f"]),
           "global_mult_pred": gamma_ratio_moment(G, -1) * G / (G - 1),
           "local_mult_rand_over_fixed": float(E["gL_r"] / E["gL_f"]),
           "local_mult_pred": gamma_ratio_moment(G, 1),
           "E_gG_fixed": float(E["gG_f"]), "E_gG_fixed_pred": (G - 1) / G,
           "E_gG_rand": float(E["gG_r"]), "E_gG_rand_pred": gamma_ratio_moment(G, -1)}
    # null control: both arms fixed sigma -> kappa = 1 exactly (deterministic), and
    # randomisation null: random s but local numerator replaced by an independent copy (no signal)
    return res


def main(N=8_000_000, N_iv=1_000_000):
    t0 = time.time()
    rng = np.random.default_rng(424242)
    out = {}
    for G in (4, 8, 16, 32):
        o = part_i_to_iii_v_vi(G, N, rng)
        o["iv"] = part_iv(G, N_iv if G <= 16 else N_iv // 2, rng)
        out[f"G{G}"] = o
        print(f"G={G} done {time.time()-t0:.0f}s  kappa_eff={o['iv']['kappa_eff_mc']:.4f}±{o['iv']['se']:.4f} "
              f"(claim {o['iv']['claim_G_over_Gm2']:.4f}, alt {o['iv']['alt_Gm1_over_Gm2']:.4f}); "
              f"E[az]={o['ii_E_az']['mc']:.4f} pred {o['ii_E_az']['pred']:.4f}; "
              f"E s2inv={o['v_E_sigma2_over_s2']['mc']:.4f} pred {o['v_E_sigma2_over_s2']['pred']:.4f}", flush=True)
        save_json("r1_groupstd.json", out)


if __name__ == "__main__":
    main(*(int(a) for a in sys.argv[1:]))
