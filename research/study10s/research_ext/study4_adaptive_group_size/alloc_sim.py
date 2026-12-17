"""Study 4 simulation: fixed total budget N = 32 rollouts for K = 8 prompts per update (mean G = 4), adaptive allocation.

Strategies (pilot n0 = 2 per prompt where a pilot is used; every prompt keeps n_p >= 2):
  fixed          n_p = 4
  random         n_p = 2 + Multinomial(16, 1/K)                       (variable G without information)
  var_prop       extra samples proportional to the pilot variance s_p^2  ("high variance => more samples")
  eb_neyman      'uncertainty-based': greedy Neyman on the limma-moderated pilot variance (prior known)
  gradvar        'gradient-variance-based' (GVM-style plug-in): greedy on the estimator's own estimated per-prompt
                 gradient variance: pilot s^2 for LOO, a constant for the SD-normalised estimator
  sequential     after the pilot, one sample at a time to the largest estimated marginal gain, re-estimated after
                 every draw (data-dependent stopping time per prompt)
  neyman_oracle  greedy Neyman on the TRUE sigma_p^2 (non-adaptive, infeasible benchmark)
  split_eb       unbiased variant of eb_neyman: every prompt gets >= 1 stage-2 sample; gradient =
                 1/2 LOO(pilot) + 1/2 (1/m_p) sum_stage2 (r_i - mean_pilot) S_i   (LOO estimator only)
Estimators: LOO (raw, = rescaled mean-centring) and current (popSD + 1e-4).  Weightings: W1 per-prompt mean
(omega_p = 1/K), W2 per-sample mean (omega_p = n_p/N).
Metrics: exact weak-limit gradient efficiency (alloclib; parallel/orthogonal geometry x gamma in {0,1}, raw objective)
relative to fixed/W1 of the same estimator; bias factor E[u_p]/E_fixed[u_p]; orthogonal-geometry direction cosine.
Data: synthetic Gaussian prompts (d0 = 16.4 old-RM-calibrated; d0 = 5 strongly heteroscedastic) and REAL resampled
groups (10-s pool, old RM; each prompt's 16 clips resampled with replacement; mu_p, sigma_p = its empirical moments).
Also: per-prompt learning-value estimation (Spearman of pilot estimates with sigma_p^2) and theory checks.
Output: results/alloc_sim.json.   Run: python alloc_sim.py   (about 4 min)
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats

import alloclib as A
from alloclib import L

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "study2_shrinkage_advantage"))
import real_pool as RP  # noqa: E402

OUT = HERE / "results"
K, N, N0 = 8, 32, 2
EXTRA = N - K * N0
NMAX = N0 + EXTRA
S0SQ = 0.123
STRATS = ["fixed", "random", "var_prop", "eb_neyman", "gradvar", "sequential", "neyman_oracle", "split_eb"]


def allocate(strat, est, Rall, sig, d0, s0sq, rng):
    R = Rall.shape[0]
    start = np.full((R, K), N0)
    pilot_s2 = Rall[:, :, :N0].var(2, ddof=1)
    if strat == "fixed":
        return np.full((R, K), N // K)
    if strat == "random":
        return start + rng.multinomial(EXTRA, np.full(K, 1.0 / K), size=R)
    if strat == "var_prop":
        return A.proportional_alloc(pilot_s2, start, EXTRA)
    if strat == "eb_neyman":
        return A.greedy_alloc(A.eb_post_var(pilot_s2, N0 - 1, d0, s0sq), start, EXTRA)
    if strat == "gradvar":
        sc = pilot_s2 if est == "loo" else np.ones_like(pilot_s2)
        return A.greedy_alloc(sc, start, EXTRA)
    if strat == "sequential":
        return A.sequential_alloc(Rall, N0, EXTRA, d0, s0sq, use_eb=True)
    if strat == "neyman_oracle":
        return A.greedy_alloc(np.tile(sig ** 2, (R, 1)), start, EXTRA)
    if strat == "split_eb":
        return A.greedy_alloc(A.eb_post_var(pilot_s2, N0 - 1, d0, s0sq), start + 1, EXTRA - K)
    raise ValueError(strat)


def split_stats(Rall, nmat, mu):
    """u, a2 for the split estimator (per prompt, before omega): 1/2 LOO(pilot) + 1/2 stage-2 with pilot-mean baseline."""
    pil = Rall[:, :, :N0]
    pm = pil.mean(2)
    A_p = (pil - pm[..., None]) * N0 / (N0 - 1)
    u_p = (A_p * (pil - mu[..., None])).mean(2)
    a2_p = (A_p ** 2).sum(2) / N0 ** 2
    m = nmat - N0
    mask = np.arange(NMAX)[None, None, :] < (N0 + m)[..., None]
    mask[:, :, :N0] = False
    st = Rall - pm[..., None]
    u_s = ((st * (Rall - mu[..., None])) * mask).sum(2) / m
    a2_s = ((st ** 2) * mask).sum(2) / m ** 2
    return 0.5 * u_p + 0.5 * u_s, 0.25 * a2_p + 0.25 * a2_s


def run_set(Rall, mu, sig, d0, s0sq, rng):
    res = {}
    ref_u = {}
    for est in ("loo", "current"):
        for strat in STRATS:
            if strat == "split_eb" and est != "loo":
                continue
            nmat = allocate(strat, est, Rall, sig, d0, s0sq, rng)
            assert (nmat >= 2).all() and (nmat.sum(1) == N).all()
            u, a2 = split_stats(Rall, nmat, mu) if strat == "split_eb" else A.group_stats(Rall, nmat, mu, est)
            if strat == "fixed":
                ref_u[est] = u.mean(0)
            for wn in ("W1", "W2"):
                om = np.full_like(u, 1.0 / K) if wn == "W1" else nmat / N
                ub = (om * u).mean(0)
                qb = (om ** 2 * a2).sum(1).mean()
                row = {}
                for gam in (0, 1):
                    m = A.weak_metrics(ub, qb, sig, gam)
                    row[f"par_g{gam}"] = m["parallel"]
                    row[f"orth_g{gam}"] = m["orthogonal"]
                    row[f"cos_orth_g{gam}"] = m["cos_orthogonal"]
                bf = u.mean(0) / ref_u[est]
                row["bias_factor_mean"] = float(bf.mean())
                row["bias_factor_sd_across_prompts"] = float(bf.std())
                row["corr_bias_factor_sigma"] = float(np.corrcoef(bf, sig)[0, 1]) if bf.std() > 1e-12 else 0.0
                row["mean_n_sd"] = float(nmat.std(1).mean())
                row["corr_n_sigma"] = float(np.mean([np.corrcoef(nmat[r], sig)[0, 1] if nmat[r].std() > 0 else 0.0
                                                     for r in range(0, nmat.shape[0], 50)]))
                res[(est, strat, wn)] = row
    return res


def aggregate(sets):
    keys = sets[0].keys()
    out = {}
    for key in keys:
        est, strat, wn = key
        ref = [s[(est, "fixed", "W1")] for s in sets]
        row = {}
        for m in sets[0][key]:
            vals = np.array([s[key][m] for s in sets])
            row[m] = float(vals.mean())
            if m.startswith(("par_", "orth_")) and not m.startswith("cos"):
                rel = vals / np.array([r[m] for r in ref])
                row[m + "_rel_fixedW1"] = float(rel.mean())
                row[m + "_rel_fixedW1_se"] = float(rel.std(ddof=1) / math.sqrt(len(rel)))
                # cross-estimator comparison: relative to LOO fixed W1
                ref2 = np.array([s[("loo", "fixed", "W1")][m] for s in sets])
                row[m + "_rel_looFixedW1"] = float((vals / ref2).mean())
        out[f"{est}|{strat}|{wn}"] = row
    return out


def synthetic(d0, n_sets, R, seed):
    rng = np.random.default_rng(seed)
    sets = []
    for _ in range(n_sets):
        sig = np.sqrt(L.sample_sigma2(K, d0, S0SQ, rng))
        mu = rng.normal(0, 0.2, K)
        Rall = mu[None, :, None] + sig[None, :, None] * rng.standard_normal((R, K, NMAX))
        sets.append(run_set(Rall, np.tile(mu, (R, 1)), sig, d0, S0SQ, rng))
    return aggregate(sets)


def real_resampled(M, n_sets, R, seed):
    rng = np.random.default_rng(seed)
    P = M.shape[0]
    d0, s0sq = L.limma_fit(M.var(1, ddof=1), M.shape[1] - 1)
    d0 = d0 if np.isfinite(d0) else 1e6
    sets = []
    for _ in range(n_sets):
        pick = rng.choice(P, size=K, replace=False)
        pool = M[pick]
        mu = pool.mean(1)
        sig = pool.std(1)                         # population SD of the empirical distribution
        idx = rng.integers(0, pool.shape[1], size=(R, K, NMAX))
        Rall = pool[np.arange(K)[None, :, None], idx]
        sets.append(run_set(Rall, np.tile(mu, (R, 1)), sig, d0, s0sq, rng))
    return {"prior_fit_d0": d0, "prior_fit_s0sq": s0sq, "results": aggregate(sets)}


def value_estimation(seed=11, n_sets=4000):
    """How well can a pilot rank prompts by learning value (raw LOO value ~ sigma_p^2)?"""
    rng = np.random.default_rng(seed)
    out = {}
    M = RP.pool_groups(RP.MAIN_METRIC, True)
    for lab, d0 in (("synthetic_d16.4", 16.4), ("synthetic_d5", 5.0), ("real_pool10", None)):
        for n0 in (2, 4, 8):
            rho_raw, rho_eb, top = [], [], []
            for _ in range(n_sets // 4):
                if d0 is None:
                    pick = rng.choice(M.shape[0], size=K, replace=False)
                    pool = M[pick]
                    sig = pool.std(1)
                    X = pool[np.arange(K)[:, None], rng.integers(0, 16, size=(K, n0))]
                    dd, ss = L.limma_fit(M.var(1, ddof=1), 15)
                else:
                    sig = np.sqrt(L.sample_sigma2(K, d0, S0SQ, rng))
                    X = sig[:, None] * rng.standard_normal((K, n0))
                    dd, ss = d0, S0SQ
                s2 = X.var(1, ddof=1)
                eb = A.eb_post_var(s2, n0 - 1, dd if np.isfinite(dd) else 1e6, ss)
                rho_raw.append(stats.spearmanr(s2, sig).correlation)
                rho_eb.append(stats.spearmanr(eb, sig).correlation)
                top.append(float(np.argmax(s2) == np.argmax(sig)))
            out[f"{lab}_n0={n0}"] = {"spearman_raw": float(np.nanmean(rho_raw)), "spearman_eb": float(np.nanmean(rho_eb)),
                                     "p_top_identified_raw": float(np.mean(top)), "chance_top": 1.0 / K}
    return out


def theory_checks(seed=5):
    """(a) adaptive-bias theorem with simulated scores (joint Gaussian, and a non-Gaussian link);
       (b) integer-Neyman noise ratio prediction vs the exact weak-limit metric."""
    rng = np.random.default_rng(seed)
    out = {}
    D, R, q = 4, 400_000, 0.5
    for link in ("linear", "lognormal"):
        hf, dh = L.h_fun(link)
        S = rng.standard_normal((R, 4, D))
        # sigma = 1, w = e_1, half of the reward variance independent of the score (so r is not a function of S)
        r = math.sqrt(q) * hf(S[:, :, 0]) + math.sqrt(1 - q) * rng.standard_normal((R, 4))
        piv = r[:, :2].var(1, ddof=1)
        cont = piv > np.median(piv)              # two-stage rule: continue to 4 clips iff pilot variance is high
        n = np.where(cont, 4, 2)
        g = np.zeros((R, D))
        s2n = np.zeros(R)
        for m in (2, 4):
            ix = n == m
            X = r[ix, :m]
            Aloo = (X - X.mean(1, keepdims=True)) * m / (m - 1)
            g[ix] = np.einsum("ri,rid->rd", Aloo, S[ix, :m]) / m
            s2n[ix] = X.var(1, ddof=1)
        gradJ = math.sqrt(q) * dh                 # E[r S_1] = sqrt(q) E h'(u)
        out[f"adaptive_bias_{link}"] = {"E_ghat_e1_over_gradJ": float(g[:, 0].mean() / gradJ),
                                        "se": float(g[:, 0].std() / math.sqrt(R) / gradJ),
                                        "E_s2_N_over_sigma2": float(s2n.mean()),
                                        "E_s2_fixed4": float(r.var(1, ddof=1).mean()),
                                        "theorem_applies": link == "linear"}
    sig = np.sqrt(L.sample_sigma2(K, 5.0, 1.0, rng))
    n = A.greedy_alloc((sig ** 2)[None, :], np.full((1, K), N0), EXTRA)[0]
    pred = ((sig ** 2) / 3).sum() / ((sig ** 2) / (n - 1)).sum()
    Rall = sig[None, :, None] * rng.standard_normal((20000, K, NMAX))
    mu = np.zeros((20000, K))
    u4, a4 = A.group_stats(Rall, np.full((20000, K), 4), mu, "loo")
    un, an = A.group_stats(Rall, np.tile(n, (20000, 1)), mu, "loo")
    e4 = A.weak_metrics((u4 / K).mean(0), (a4 / K ** 2).sum(1).mean(), sig, 0)["parallel"]
    en = A.weak_metrics((un / K).mean(0), (an / K ** 2).sum(1).mean(), sig, 0)["parallel"]
    H = sig.mean() ** 2 / (sig ** 2).mean()
    out["neyman_integer_check"] = {"n": n.tolist(), "pred_ratio": float(pred), "mc_ratio": float(en / e4),
                                   "continuous_bound_1_over_H": float(1 / H)}
    return out


def main():
    t0 = time.time()
    OUT.mkdir(exist_ok=True)
    rep = {"script": "alloc_sim.py", "K": K, "N": N, "n0": N0}
    rep["theory_checks"] = theory_checks()
    print("theory", round(time.time() - t0, 1), flush=True)
    rep["synthetic_d16.4"] = synthetic(16.4, 60, 2000, 101)
    print("syn16", round(time.time() - t0, 1), flush=True)
    rep["synthetic_d5"] = synthetic(5.0, 60, 2000, 202)
    print("syn5", round(time.time() - t0, 1), flush=True)
    rep["real_pool10_resampled"] = real_resampled(RP.pool_groups(RP.MAIN_METRIC, True), 60, 2000, 303)
    rep["real_pool20_resampled"] = real_resampled(RP.pool_groups(RP.MAIN_METRIC, False), 40, 2000, 404)
    print("real", round(time.time() - t0, 1), flush=True)
    rep["value_estimation"] = value_estimation()
    rep["seconds"] = time.time() - t0
    with open(OUT / "alloc_sim.json", "w", encoding="utf8") as f:
        json.dump(rep, f, indent=1, default=L.json_default)
    print("total", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
