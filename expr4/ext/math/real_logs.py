"""Theory applied to the REAL Expr4 formal training logs (M3 rewards, G = 4 per round). Not new training.

Inputs : expr4/results/training_logs.csv (public; identical to the private run copies, checked 2026-12-17)
         optional: $EXPR4_PRIVATE/results_cluster/runs/<method>/val_m3.csv (per-prompt V20 M3; only aggregates kept)
Outputs: math_mc/real_logs.json, math_mc/real_logs_empirical_pool.json (standardised residual pools + reward groups,
         consumed by the MC scripts), math_mc/real_logs_*.png
"""
from __future__ import annotations

import csv
import os
import time
from pathlib import Path

import numpy as np
from scipy import optimize

import mc_common as mc

SEED = 20261217
G = 4
C2 = (G - 1) / G                       # sum c^2 of the residual R_i - Rbar
C3 = ((G - 1) / G) ** 3 - (G - 1) / G ** 3
C4 = ((G - 1) / G) ** 4 + (G - 1) / G ** 4
SKEW_BLUR = C3 / C2 ** 1.5             # skew(residual) = SKEW_BLUR * skew(R)  (iid within group)
KURT_BLUR = C4 / C2 ** 2               # exkurt(residual) = KURT_BLUR * exkurt(R)
PRIV = Path(os.environ.get("EXPR4_PRIVATE", str(mc.EXPR4.parents[1] / "expr4_private")))


def boot(stat, data, n=1000, rng=None):
    rng = rng or np.random.default_rng(SEED)
    idx = rng.integers(0, len(data), size=(n, len(data)))
    vals = np.array([stat(data[i]) for i in idx])
    vals = vals[np.isfinite(vals)]
    return [float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))] if len(vals) else [None, None]


def kappa_from(R, kw=0.0):
    su2 = R.var(1, ddof=1)
    m, V = su2.mean(), su2.var(ddof=1)
    q = 2 / (G - 1) + kw / G
    var_sig2 = (V - q * m * m) / (1 + q)
    kappa = np.inf if var_sig2 <= 0 else 2 + 2 * m * m / var_sig2
    return float(var_sig2), float(kappa)


def kw_moment(R):
    """Solve E[e^4]/E[s_u^4] = (C4 k + 3 C2^2)/(1 + 2/(G-1) + k/G) for the within-prompt excess kurtosis k."""
    e = (R - R.mean(1, keepdims=True)).ravel()
    su2 = R.var(1, ddof=1)
    rho = np.mean(e ** 4) / np.mean(su2 ** 2)
    a = 1 + 2 / (G - 1)
    return float((rho * a - 3 * C2 ** 2) / (C4 - rho / G))


def section_variance(R, rng):
    s2p, su2 = R.var(1), R.var(1, ddof=1)
    means = R.mean(1)
    msb, msw = G * means.var(ddof=1), su2.mean()
    sig_b2 = (msb - msw) / G
    var_sig2_n, kap_n = kappa_from(R, 0.0)
    out = {"n_rounds": len(R), "pooled_pop_var_mean": s2p.mean(), "pooled_unbiased_var_mean": su2.mean(),
           "pooled_sd_unbiased": float(np.sqrt(su2.mean())), "total_var": R.var(),
           "between_prompt_var_anova": sig_b2, "icc": sig_b2 / (sig_b2 + msw),
           "s_u2": {"mean": su2.mean(), "var": su2.var(ddof=1), "cv": su2.std(ddof=1) / su2.mean(),
                    "quantiles_0_10_50_90_100": np.quantile(su2, [0, .1, .5, .9, 1]).tolist()},
           "normal_theory": {"var_sigma_p2": var_sig2_n, "cv_sigma_p2": (np.sqrt(var_sig2_n) / su2.mean()) if var_sig2_n > 0 else 0.0,
                             "kappa_hat": kap_n, "weight_on_own_s2u": (G - 1) / (kap_n + G - 1),
                             "kappa_ci95": boot(lambda x: min(kappa_from(x, 0.0)[1], 1e6), R, rng=rng)},
           "kurtosis_sensitivity": {}}
    for kw in (0.5, 1.0, 2.0, 3.0):
        v, k = kappa_from(R, kw)
        out["kurtosis_sensitivity"][f"kw={kw}"] = {"var_sigma_p2": v, "kappa_hat": k,
                                                    "weight_on_own_s2u": (G - 1) / (k + G - 1)}
    kw = kw_moment(R)
    out["kw_moment_estimate"] = {"kw": kw, "ci95": boot(kw_moment, R, rng=rng),
                                 "note": "4th-moment solve; weakly identified (ratio moves only 1.0125 -> 1.3125 as kw 0 -> inf)"}
    out["prereg_kappa4_weight_on_own"] = (G - 1) / (4 + G - 1)
    return out


def section_shape(R):
    e = ((R - R.mean(1, keepdims=True)) * np.sqrt(G / (G - 1))).ravel()
    z = e / e.std()
    sk, ku = mc.skew_kurt(z)
    return z, {"n": len(z), "sd_raw_M3": float(e.std()), "skew_residual": sk, "exkurt_residual": ku,
               "skew_deblurred_approx": sk / SKEW_BLUR, "exkurt_deblurred_approx": ku / KURT_BLUR,
               "blur_factors": {"skew": SKEW_BLUR, "exkurt": KURT_BLUR},
               "quantiles_z": dict(zip(["q01", "q05", "q25", "q50", "q75", "q95", "q99"],
                                       np.quantile(z, [.01, .05, .25, .5, .75, .95, .99]).tolist())),
               "note": "pooled within-round residuals x sqrt(G/(G-1)); mixes prompt scales (inflates tails) and is "
                       "blurred toward normal by the 4-sample mean (deflates); deblurred values assume one shape"}


def section_orderstats(R, rng):
    """Within real groups: E[max of a random N-subset] - group mean, vs normal prediction E[sigma_p] e_N."""
    from itertools import combinations
    res = {}
    spop = R.std(1)
    cg = mc.c_G(G)
    for N in (2, 3, 4):
        subs = [list(s) for s in combinations(range(G), N)]
        eN = mc.e_N(N)
        # per-round statistic so the bootstrap only resamples rows of two precomputed vectors
        D = np.mean([R[:, s].max(1) for s in subs], axis=0) - R.mean(1)
        pred = spop.mean() / cg * eN
        pair = np.c_[D, spop]
        res[f"N={N}"] = {"observed_mean": D.mean(), "normal_pred": pred, "ratio_obs_over_normal": D.mean() / pred,
                         "ratio_ci95": boot(lambda x: x[:, 0].mean() / (x[:, 1].mean() / cg * eN), pair, rng=rng)}
    return res


def section_estimators(R):
    out, As = {}, {}
    for k, fn in mc.ESTIMATORS.items():
        A = fn(R)
        As[k] = A
        ss = (A ** 2).sum(1)
        out[k] = {"absA_max": float(np.abs(A).max()), "frac_entries_clipped_at_5": float(np.mean(np.abs(A) >= 5 - 1e-9)),
                  "sum_A2_per_round_mean": ss.mean(), "sum_A2_per_round_cv": ss.std() / ss.mean(),
                  "nft_r_range": [float(0.5 + A.min() / 10), float(0.5 + A.max() / 10)]}
    names = list(As)
    corr = np.corrcoef(np.array([As[k].ravel() for k in names]))
    out["corr_with_group_std"] = {k: float(corr[0, i]) for i, k in enumerate(names)}
    return out


def section_nft_dynamics(d):
    od, dec, rd, gn = d["nft_old_deviation"], d["nft_old_decay"], d["reference_deviation"], d["grad_norm"]
    r = d["round"]
    # old_dev at round r would be ~ d_{r-1}^2 ||dv_{r-1}||^2 in exact arithmetic (theta_old lags theta by d of one
    # step). At round 2, d_1 = 0.001, so old_dev should be ~1e-6 x refdev; the log shows old_dev ~ refdev ~1.4e-4:
    # a numerical floor (bf16 forward sensitivity / state swap; origin not verified). Estimate the floor and the late
    # excess over it.
    floor = float(np.median(od[20:150]))
    blocks = {}
    for a, b in [(2, 20), (21, 50), (51, 100), (101, 150), (151, 175), (176, 200)]:
        sel = (r >= a) & (r <= b)
        blocks[f"{a}-{b}"] = {"old_dev_median": float(np.nanmedian(od[sel])), "decay_mean": float(np.mean(dec[sel])),
                              "refdev_mean": float(np.nanmean(rd[sel])), "refdev_median": float(np.nanmedian(rd[sel])),
                              "gradnorm_median": float(np.median(gn[sel])), "gradnorm_max": float(np.max(gn[sel]))}
    late = (r >= 176)
    dprev = np.r_[np.nan, dec[:-1]]
    excess = np.clip(od[late] - floor, 0, None)
    step_dv2_late = float(np.median(excess / dprev[late] ** 2))
    i0, i1 = 162, 187
    coherent_rate = float((np.sqrt(np.mean(rd[i1 - 2:i1 + 3])) - np.sqrt(np.mean(rd[i0 - 2:i0 + 3]))) / (i1 - i0))
    late_info = {"floor_old_dev_median_r21_150": floor,
                 "old_dev_vs_d2_scaling": "old_dev median is flat (~floor) while d^2 grows ~77x from r21 to r175",
                 "late_step_rms_dv_from_excess": float(np.sqrt(step_dv2_late)),
                 "coherent_rms_dv_per_round_r163_r188": coherent_rate,
                 "ratio_step_over_coherent": float(np.sqrt(step_dv2_late) / coherent_rate) if coherent_rate > 0 else None,
                 "note": "late step size from (old_dev - floor)/d^2, linearised; coherent rate from d sqrt(refdev)/dt. "
                         "Ratio >> 1 means the late steps are mostly non-accumulating (oscillating / random)."}
    ma = np.convolve(rd, np.ones(20) / 20, mode="full")[:len(rd)]
    ma[:19] = np.cumsum(rd)[:19] / np.arange(1, 20)
    cross = int(r[np.argmax(ma >= 0.05)]) if np.any(ma >= 0.05) else None
    # open-loop counterfactual of the T33 dual update driven by the formal D (c never acts back here)
    c, cs = 1e-4, []
    for D in ma:
        c = float(np.clip(c * np.exp(0.1 * (D - 0.05) / 0.05), 1e-4, 10))
        cs.append(c)
    return {"A_abs_max_logged": float(np.nanmax(np.abs(d["A"]))), "sqrt_G_minus_1": float(np.sqrt(G - 1)),
            "r_range_logged": [float(np.nanmin(d["loss_input"])), float(np.nanmax(d["loss_input"]))],
            "r_saturated_fraction": float(np.mean((d["loss_input"] <= 0) | (d["loss_input"] >= 1))),
            "decay_first_last": [float(dec[0]), float(dec[-1])],
            "blocks": blocks, "late_phase": late_info,
            "refdev_20ma_first_round_ge_0.05": cross, "refdev_20ma_at": {str(t): float(ma[t - 1]) for t in (100, 150, 175, 190, 200)},
            "dual_open_loop_c_at": {str(t): cs[t - 1] for t in (150, 180, 190, 195, 200)},
            }


def section_ddpo_kl(d):
    kl, r = d["ddpo_kl"], d["round"].astype(float)
    m10 = np.array([kl[i:i + 10].mean() for i in range(0, 200, 10)])
    t10 = np.arange(5.5, 200, 10)
    f_ou = lambda t, a, tau: a * (1 - np.exp(-t / tau))
    (a, tau), _ = optimize.curve_fit(f_ou, t10, m10, p0=(0.002, 20), maxfev=20000)
    sse_ou = float(np.sum((f_ou(t10, a, tau) - m10) ** 2))
    b = float(np.sum(t10 * m10) / np.sum(t10 * t10))
    sse_lin = float(np.sum((b * t10 - m10) ** 2))
    early = float(np.sum(t10[:3] * m10[:3]) / np.sum(t10[:3] ** 2))
    ma = np.convolve(kl, np.ones(20) / 20, mode="full")[:200]
    ma[:19] = np.cumsum(kl)[:19] / np.arange(1, 20)
    beta, bs = 0.04, []
    for D in ma:
        beta = float(np.clip(beta * np.exp(0.1 * (D - 0.01) / 0.01), 1e-3, 10))
        bs.append(beta)
    return {"kl_10round_means": m10.tolist(), "ou_fit": {"plateau": a, "tau_rounds": tau, "sse": sse_ou},
            "linear_fit": {"slope_per_round": b, "sse": sse_lin}, "early_slope_rounds_1_30": early,
            "linear_extrapolation_r188_from_early_slope": early * 188,
            "kl_max": float(np.nanmax(kl)), "kl_20ma_max": float(ma.max()),
            "dual_open_loop_beta_at": {str(t): bs[t - 1] for t in (20, 50, 100, 200)},
            "gradnorm_median": float(np.median(d["grad_norm"]))}


def section_trend(d, upto=200):
    y = d["R"].mean(1)[:upto]
    x = np.arange(1, upto + 1, dtype=float)
    X = np.c_[np.ones_like(x), x]
    beta, res, *_ = np.linalg.lstsq(X, y, rcond=None)
    s2 = res[0] / (len(y) - 2)
    se = float(np.sqrt(s2 * np.linalg.inv(X.T @ X)[1, 1]))
    return {"slope_per_round": float(beta[1]), "se": se, "change_over_window": float(beta[1] * upto),
            "change_ci95": [float((beta[1] - 1.96 * se) * upto), float((beta[1] + 1.96 * se) * upto)]}


def section_val(method, rng):
    p = PRIV / "results_cluster" / "runs" / method / "val_m3.csv"
    if not p.exists():
        return {"available": False}
    rows = list(csv.DictReader(open(p, encoding="utf-8")))
    by = {}
    for r in rows:
        by.setdefault(int(r["round"]), {})[r["sample_id"]] = float(r["m3"])
    base = by[0]
    out = {"available": True}
    for rr in sorted(by):
        if rr == 0:
            continue
        ids = sorted(set(base) & set(by[rr]))
        dlt = np.array([by[rr][i] - base[i] for i in ids])
        out[f"r{rr:03d}_minus_r000"] = {"n": len(dlt), "mean": dlt.mean(), "sd": dlt.std(ddof=1),
                                        "se": dlt.std(ddof=1) / np.sqrt(len(dlt)), "ci95": boot(np.mean, dlt, rng=rng)}
    return out


def section_cost(d):
    return {"s_per_round": float(np.mean(d["seconds"])), "rollout_s_per_clip": float(np.mean(d["seconds_rollout"]) / G),
            "reward_s_per_clip": float(np.mean(d["seconds_reward"]) / G), "update_s_per_round": float(np.mean(d["seconds_update"])),
            "train_s_total_200_rounds_excl_validation": float(np.sum(d["seconds"]))}


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    L = mc.load_logs()
    res, pools, plot = {}, {}, {}
    subsets = {"ddpo": ("ddpo", slice(0, 200)), "nft_all": ("diffusion_nft", slice(0, 200)),
               "nft_r1_150": ("diffusion_nft", slice(0, 150)), "nft_r151_200": ("diffusion_nft", slice(150, 200))}
    for name, (m, sl) in subsets.items():
        R = L[m]["R"][sl]
        z, shape = section_shape(R)
        res[name] = {"variance": section_variance(R, rng), "shape": shape, "order_stats_within_group": section_orderstats(R, rng),
                     "estimators_on_real_groups": section_estimators(R)}
        pools[name] = {"z": z.tolist(), "groups": R.tolist()}
        plot[name] = (R, z)
    res["nft_dynamics"] = section_nft_dynamics(L["diffusion_nft"])
    res["ddpo_kl_dynamics"] = section_ddpo_kl(L["ddpo"])
    res["train_reward_trend"] = {"ddpo_r1_200": section_trend(L["ddpo"]), "nft_r1_150": section_trend(L["diffusion_nft"], 150)}
    res["val_m3_paired"] = {m: section_val(m, rng) for m in ("ddpo", "diffusion_nft")}
    res["cost"] = {m: section_cost(L[m]) for m in ("ddpo", "diffusion_nft")}
    res["gradnorm_blocks"] = {m: {f"{a+1}-{a+25}": float(np.median(L[m]["grad_norm"][a:a + 25])) for a in range(0, 200, 25)}
                              for m in ("ddpo", "diffusion_nft")}
    mc.write_json("real_logs", res, SEED, mc.REAL, t0)
    mc.write_json("real_logs_empirical_pool", {"pools": pools, "note": "z = standardised pooled within-round residuals; "
                                               "groups = raw M3 rewards per round (public training_logs.csv)"}, SEED, mc.REAL, t0)
    # ---- figures ----
    p = mc.plt()
    fig, ax = p.subplots(1, 3, figsize=(13, 3.6))
    for name, c in (("ddpo", "C0"), ("nft_all", "C3")):
        R = plot[name][0]
        su2 = R.var(1, ddof=1)
        ax[0].plot(np.arange(1, 201), su2, ".", ms=3, color=c, alpha=.6, label=f"{name} $s_u^2$")
        ax[0].plot(np.arange(1, 201), np.cumsum(su2) / np.arange(1, 201), "-", color=c, label=f"{name} running mean")
    ax[0].set_yscale("log"); ax[0].set_xlabel("round"); ax[0].set_title("within-group variance (real M3)"); ax[0].legend(fontsize=7)
    xs = np.linspace(-4, 4, 200)
    for name, c in (("ddpo", "C0"), ("nft_r1_150", "C3")):
        ax[1].hist(plot[name][1], bins=40, density=True, histtype="step", color=c, label=name)
    ax[1].plot(xs, np.exp(-xs ** 2 / 2) / np.sqrt(2 * np.pi), "k--", lw=.8, label="N(0,1)")
    ax[1].set_title("standardised within-round residuals"); ax[1].legend(fontsize=7)
    d = L["diffusion_nft"]; dk = L["ddpo"]
    ax[2].semilogy(d["round"], d["reference_deviation"] + 1e-6, color="C3", lw=.8, label="NFT ||v-v_ref||^2")
    ax[2].semilogy(dk["round"], dk["ddpo_kl"] + 1e-6, color="C0", lw=.8, label="DDPO KL (different units)")
    a, tau = res["ddpo_kl_dynamics"]["ou_fit"]["plateau"], res["ddpo_kl_dynamics"]["ou_fit"]["tau_rounds"]
    tt = np.arange(1, 201)
    ax[2].semilogy(tt, a * (1 - np.exp(-tt / tau)), "C0--", label=f"OU fit tau={tau:.0f}")
    ax[2].axhline(0.05, color="C3", ls=":", lw=.8); ax[2].axhline(0.01, color="C0", ls=":", lw=.8)
    ax[2].set_xlabel("round"); ax[2].set_title("reference deviation (real logs)"); ax[2].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(mc.OUT / "real_logs_overview.png"); p.close(fig)
    print(f"real_logs done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
