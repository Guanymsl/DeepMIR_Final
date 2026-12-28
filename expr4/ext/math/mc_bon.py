"""MATH §5 (Study 3, Best-of-N). SYNTHETIC MONTE CARLO + real-log calibration, not training evidence.

1. Order statistics: E[max of N] from P(max <= r) = F(r)^N for normal F (integration vs MC) and for the empirical
   M3 residual distribution (real logs); bias of the plug-in empirical-CDF estimate versus the unbiased U-statistic
   from a finite pool of K = 32 clips per prompt (the X06 design).
2. A skew-normal fitted to the real within-group order-statistic ratio at N = 4 (real logs), extrapolated to N = 32.
3. Winner's curse: M3 = Q + e (reliability lambda). Selected M3, selected Q, and an independent metric Y with
   corr(Y, M3) = rho_YM: E[Y_sel] - E[Y] = rho_YM sigma_Y e_N. Triad reliability estimate and its bias when the
   proxies' errors are correlated (shared encoders / shared bandwidth sensitivity).
4. Cost model RL vs BoN with the real per-clip timings of the formal runs.
"""
from __future__ import annotations

import json
import math
import time

import numpy as np
from scipy import integrate, special, stats

import mc_common as mc

SEED = 4242
NS = (1, 2, 4, 8, 16, 32)


def emax_from_sorted(x, N):
    """E[max of N iid draws from the empirical distribution of x] (plug-in F^N)."""
    x = np.sort(x)
    n = len(x)
    k = np.arange(1, n + 1)
    return float(np.sum(x * ((k / n) ** N - ((k - 1) / n) ** N)))


def emax_ustat(x, N):
    """Unbiased U-statistic for E[max of N] from K >= N iid values: sum_k x_(k) C(k-1, N-1) / C(K, N)."""
    x = np.sort(x)
    K = len(x)
    k = np.arange(1, K + 1)
    w = np.exp(special.gammaln(k) - special.gammaln(N) - special.gammaln(k - N + 1) - (special.gammaln(K + 1) - special.gammaln(N + 1) - special.gammaln(K - N + 1)))
    w[k < N] = 0
    return float(np.sum(x * w))


def part1(rng, pools):
    out = {"normal": {}}
    for N in NS:
        sim = rng.standard_normal((200000, N)).max(1).mean()
        out["normal"][f"N={N}"] = {"e_N_integral": mc.e_N(N), "e_N_mc": float(sim)}
    for name, z in pools.items():
        z = (z - z.mean()) / z.std()
        out[f"empirical_{name}"] = {f"N={N}": {"E_max_plugin_full_pool": emax_from_sorted(z, N), "ratio_to_e_N": (emax_from_sorted(z, N) / mc.e_N(N)) if N > 1 else None} for N in NS}
    # finite pool K = 32: plug-in vs U-statistic (normal truth)
    K, reps = 32, 20000
    X = rng.standard_normal((reps, K))
    fin = {}
    for N in NS:
        pl = np.mean([emax_from_sorted(x, N) for x in X[:3000]])
        us = np.mean([emax_ustat(x, N) for x in X[:3000]])
        fin[f"N={N}"] = {"truth_e_N": mc.e_N(N), "plugin_mean": float(pl), "ustat_mean": float(us),
                         "plugin_bias": float(pl - mc.e_N(N)), "ustat_bias": float(us - mc.e_N(N))}
    out["finite_pool_K32_normal"] = fin
    return out


def part2(rng, real):
    """Fit skew-normal shape a so that the real within-group ratio at N = 4 is reproduced; extrapolate."""
    target = real["ddpo"]["order_stats_within_group"]["N=4"]["ratio_obs_over_normal"]
    target_ci = real["ddpo"]["order_stats_within_group"]["N=4"]["ratio_ci95"]
    cg = mc.c_G(4)

    def ratio4(a, n=60000, seed=0):
        r = np.random.default_rng(seed)
        R = stats.skewnorm.rvs(a, size=(n, 4), random_state=r)
        D = R.max(1) - R.mean(1)
        return D.mean() / (R.std(1).mean() / cg * mc.e_N(4))

    grid = np.array([-8, -5, -3, -2, -1.5, -1, -0.5, 0])
    vals = np.array([ratio4(a) for a in grid])
    # monotone interpolation in a
    order = np.argsort(vals)
    a_hat = float(np.interp(target, vals[order], grid[order]))
    a_lo = float(np.interp(target_ci[0], vals[order], grid[order]))
    a_hi = float(np.interp(target_ci[1], vals[order], grid[order]))
    pred = {}
    for a, tag in ((a_hat, "fit"), (a_lo, "ci_lo"), (a_hi, "ci_hi")):
        d = stats.skewnorm(a)
        mu, sd = d.mean(), d.std()
        row = {}
        for N in NS[1:]:
            f = lambda x: x * N * d.pdf(x) * d.cdf(x) ** (N - 1)
            emax = integrate.quad(f, -15, 15, limit=200)[0]
            row[f"N={N}"] = (emax - mu) / sd / mc.e_N(N)
        pred[tag] = {"a": a, "skewness": float(d.stats(moments="s")), "ratio_to_normal_by_N": row}
    return {"target_ratio_N4_real_ddpo": target, "target_ci": target_ci, "grid": dict(zip(map(str, grid), vals.tolist())),
            "skewnormal": pred,
            "prior_evidence_S5_A0_pool_ratio": {"N=2": 0.56 / 0.5642, "N=4": 0.97 / 1.0294, "N=8": 1.28 / 1.4236, "N=16": 1.54 / 1.7660}}


def part3(rng):
    out = {}
    n = 40000
    for lam in (0.3, 0.5, 0.8):
        for rho_ym in (-0.3, 0.0, 0.21):
            res = {}
            # M = sqrt(lam) Q + sqrt(1-lam) e ; Y correlated with M through Q (Y = b Q + noise) such that corr(Y,M) = rho_ym
            b = rho_ym / math.sqrt(lam)
            if abs(b) > 1:
                continue
            for N in NS:
                Q = rng.standard_normal((n, N)); e = rng.standard_normal((n, N))
                M = math.sqrt(lam) * Q + math.sqrt(1 - lam) * e
                Y = b * Q + math.sqrt(1 - b * b) * rng.standard_normal((n, N))
                j = M.argmax(1); ii = np.arange(n)
                res[f"N={N}"] = {"M_sel": float(M[ii, j].mean()), "Q_sel_in_M_units": float(math.sqrt(lam) * Q[ii, j].mean()),
                                 "Y_sel": float(Y[ii, j].mean()),
                                 "theory_M": mc.e_N(N), "theory_Q_in_M_units": lam * mc.e_N(N), "theory_Y": rho_ym * mc.e_N(N),
                                 "winners_curse_M_minus_Q": float(M[ii, j].mean() - math.sqrt(lam) * Q[ii, j].mean())}
            out[f"lam={lam},rhoYM={rho_ym}"] = res
    # triad reliability and its bias under correlated proxy errors
    tri = {}
    lam = 0.5
    for rY1, rY2 in ((0.6, 0.6),):
        for err_corr_y1y2 in (0.0, 0.3, 0.6):
            for err_corr_my1 in (0.0, 0.3):
                Q = rng.standard_normal(200000)
                cov = np.array([[1, err_corr_my1, 0], [err_corr_my1, 1, err_corr_y1y2], [0, err_corr_y1y2, 1]])
                E = rng.multivariate_normal(np.zeros(3), cov, 200000)
                M = math.sqrt(lam) * Q + math.sqrt(1 - lam) * E[:, 0]
                Y1 = rY1 * Q + math.sqrt(1 - rY1 ** 2) * E[:, 1]
                Y2 = rY2 * Q + math.sqrt(1 - rY2 ** 2) * E[:, 2]
                c = np.corrcoef([M, Y1, Y2])
                lam_hat = c[0, 1] * c[0, 2] / c[1, 2]
                tri[f"errcorr(Y1,Y2)={err_corr_y1y2},errcorr(M,Y1)={err_corr_my1}"] = {"lambda_true": lam, "lambda_triad": float(lam_hat)}
    out["triad"] = tri
    return out


def part4(real):
    c = real["cost"]
    out = {}
    for m in ("ddpo", "diffusion_nft"):
        gen, rm, upd = c[m]["rollout_s_per_clip"], c[m]["reward_s_per_clip"], c[m]["update_s_per_round"]
        C_rl = c[m]["train_s_total_200_rounds_excl_validation"]
        row = {"C_RL_s": C_rl, "gen_s_per_clip_5070ti": gen, "rm_s_per_clip": rm}
        for N in NS[1:]:
            denom = N * (gen + rm) - gen
            row[f"breakeven_prompts_N={N}"] = C_rl / denom
        out[m] = row
    out["note"] = ("same GPU type (RTX 5070 Ti) for training and the per-clip generation cost; NFT trains from ODE "
                   "rollouts, so its per-clip cost is the closest to BoN with the formal ODE sampler")
    return out


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    pj = json.load(open(mc.OUT / "real_logs_empirical_pool.json", encoding="utf-8"))["pools"]
    real = json.load(open(mc.OUT / "real_logs.json", encoding="utf-8"))
    pools = {"ddpo": np.array(pj["ddpo"]["z"]), "nft_r1_150": np.array(pj["nft_r1_150"]["z"])}
    res = {"order_statistics": part1(rng, pools), "skewnormal_extrapolation": part2(rng, real),
           "winners_curse": part3(rng), "cost_model": part4(real)}
    mc.write_json("mc_bon", res, SEED, mc.SYN + " / cost model uses REAL timings", t0)
    p = mc.plt()
    fig, ax = p.subplots(1, 2, figsize=(10, 3.6))
    ax[0].plot(NS, [mc.e_N(N) for N in NS], "k-", label="normal $e_N$")
    for k in ("empirical_ddpo", "empirical_nft_r1_150"):
        ax[0].plot(NS, [res["order_statistics"][k][f"N={N}"]["E_max_plugin_full_pool"] for N in NS], "o--", label=k + " (pooled residuals)")
    sk = res["skewnormal_extrapolation"]["skewnormal"]["fit"]["ratio_to_normal_by_N"]
    ax[0].plot(NS[1:], [sk[f"N={N}"] * mc.e_N(N) for N in NS[1:]], "s:", label="skew-normal fit to real N=4")
    ax[0].set_xscale("log", base=2); ax[0].set_xlabel("N"); ax[0].set_ylabel("E[max] (sd units)"); ax[0].legend(fontsize=7)
    wc = res["winners_curse"]["lam=0.5,rhoYM=0.21"]
    ax[1].plot(NS, [wc[f"N={N}"]["M_sel"] for N in NS], "o-", label="selected M3")
    ax[1].plot(NS, [wc[f"N={N}"]["Q_sel_in_M_units"] for N in NS], "s-", label="selected truth Q (lambda=0.5)")
    ax[1].plot(NS, [wc[f"N={N}"]["Y_sel"] for N in NS], "^-", label="independent Y, rho=0.21")
    ax[1].set_xscale("log", base=2); ax[1].set_xlabel("N"); ax[1].legend(fontsize=7); ax[1].set_title("winner's curse (synthetic)")
    fig.tight_layout(); fig.savefig(mc.OUT / "mc_bon.png"); p.close(fig)
    print(f"mc_bon done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
