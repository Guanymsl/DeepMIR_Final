"""Real-data (old-RM, 30-s) analysis of clip-level group advantages: reconstruction, hierarchical fit, semi-synthetic study.

Inputs  ../data/trainlog_noids.csv, ../data/group_rewards_real_oldRM.csv  (no prompt ids)
Outputs real_results.json, REAL_DATA_tables.md (auto-generated numbers quoted by REAL_DATA_ESTIMATORS.md)

Usage:  python real_estimators_analysis.py [--boot 200] [--nsyn 50000] [--npoint 400000]
All randomness uses fixed seeds.  Everything here is descriptive / semi-synthetic; label: old-RM, 30-s.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time

import numpy as np
import pandas as pd
from scipy import special, stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import estimators as E  # noqa: E402

DATA = os.path.join(HERE, "..", "data")
G4 = 4
RCOLS = [f"r{i}" for i in range(32)]
LABEL = "old-RM (frozen MERT-based Track B), 30-s clips"


# ============================================================================================ run metadata
def arm_of(run: str) -> str:
    n = run
    if re.search(r"smoke|parity", n, re.I):
        return "smoke"
    if "R0A3" in n:
        return "A3_R0body"
    if "R0A6" in n:
        return "A6_R0body"
    if "DMA6" in n:
        return "A6_lowlr_driftmatch"
    if re.search(r"PDA6|PD3A6|M23A6", n):
        return "A6_refcontroller"
    if "ddpo" in n or re.search(r"(^|_)A1(_|$)|_a1_", n):
        return "A1_DDPO"
    if re.search(r"(^|_)A2(_|$)", n):
        return "A2_localDDPO"
    if "A6_perm" in n:
        return "A6_perm"
    if n.startswith("codex_phase2"):
        return "A6_lambda_schedule"
    if n.startswith("codex_s50_r0_a6_to_a3"):
        return "A6_to_A3_switch"
    for a in ("A3", "A4", "A5", "A6", "A7", "A8", "B1"):
        if re.search(rf"(^|_){a}(_|$)", n):
            return a
    if re.search(r"_standard_", n):
        return "A3"
    if re.search(r"clip_centered", n):
        return "A5"
    if re.search(r"double_centered", n):
        return "A6"
    if re.search(r"global_preserving", n):
        return "A7"
    if re.search(r"direct", n):
        return "A4_direct"
    if n.startswith("screen_"):
        return "screen_variant"
    return "other"


def family_of(arm: str) -> str:
    if arm == "smoke":
        return "smoke"
    if arm.startswith("A1") or arm.startswith("A2"):
        return "DDPO"
    if arm.startswith("A3"):
        return "NFT_standard"
    return "NFT_temporal_or_variant"


def lr_of(run: str):
    """(learning rate, provenance).  Provenance: manifest = cluster_development_snapshot.json config;
    doc = launcher docstring / plan; config = configs/rubric_*.json; name = run-name convention; default = assumed 1e-5."""
    n = run
    rules = [
        (r"fair_lr_nft_high", 4e-5, "doc"), (r"fair_lr_nft_low", 2.5e-6, "doc"),
        (r"weekend_lr0\.25_", 2.5e-6, "name"), (r"weekend_lr0\.5_", 5e-6, "name"), (r"weekend_lr2_", 2e-5, "name"),
        (r"dm_lr_", 4.9e-6, "doc"), (r"fair_ddpo_lr1e4", 1e-4, "name"), (r"fair_ddpo_lr6e4", 6e-4, "name"),
        (r"fair_a1_lr3e4", 3e-4, "name"), (r"fair_ddpo_s46", 3e-4, "doc"),
        (r"monday_ddpo_lr1e-4", 1e-4, "manifest"), (r"monday_ddpo_lr3e-4", 3e-4, "manifest"),
        (r"codex_rubric_.*_r1_", 1e-4, "config"), (r"rubricR2|_r2lr_", 3e-4, "config"),
        (r"^formal_|^monday_budget2560|^monday_confirm640|^monday_decay2|^weekend_budget2560", 1e-5, "manifest"),
    ]
    for pat, lr, src in rules:
        if re.search(pat, n):
            return lr, src
    return 1e-5, "default"


def budget_of(run: str):
    m = re.search(r"budget(\d+)|confirm(\d+)|_(\d{3,4})(_|$)", run)
    return None if not m else int(next(g for g in m.groups()[:3] if g))


def run_table(t: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for run, s in t.groupby("run", sort=True):
        arm = arm_of(run)
        lr, src = lr_of(run)
        rows.append({"run": run, "arm": arm, "family": family_of(arm), "lr": lr, "lr_source": src,
                     "G": int(s.G.iloc[0]), "updates": int(s["update"].max()), "rows": len(s),
                     "guidance7_early": run.startswith("synthetic_"),
                     "r0body_reward": arm.endswith("R0body"),
                     "reward_noise_arm": "noise" in run})
    return pd.DataFrame(rows)


# ============================================================================================ loading
def load():
    t = pd.read_csv(os.path.join(DATA, "trainlog_noids.csv"))
    g = pd.read_csv(os.path.join(DATA, "group_rewards_real_oldRM.csv"))
    m = t.merge(g, on=["run", "update"], how="left", indicator=True)
    return t, g, m


# ============================================================================================ reconstruction
def reconstruct(m: pd.DataFrame, meta: pd.DataFrame):
    out = {"rows_trainlog": int(len(m)), "rows_without_wide_rewards": int((m._merge != "both").sum())}
    m = m[m._merge == "both"].copy()
    errs = np.full(len(m), np.nan)
    alt = {"ddof1_eps1e-4": np.full(len(m), np.nan), "ddof0_eps0": np.full(len(m), np.nan)}
    sum_a = np.full(len(m), np.nan)
    sumsq_expected_gap = np.full(len(m), np.nan)
    formula = np.empty(len(m), dtype=object)
    for G, idx in m.groupby("G").indices.items():
        sub = m.iloc[idx]
        R = sub[RCOLS[:G]].to_numpy(float)
        A = np.array([json.loads(x) for x in sub.global_advantage])
        if G == 32:   # B = 8 prompts x 4 (scripts/train.py:228-241, batch_std 'raw')
            Rb = R.reshape(len(R), 8, 4)
            sig = R.std(1, keepdims=True)
            rec = (Rb - Rb.mean(2, keepdims=True)).reshape(len(R), 32) / (sig + 1e-4)
            formula[idx] = "batch_raw_B8xG4"
        else:
            rec = E.current(R, clip=None)
            alt["ddof1_eps1e-4"][idx] = np.abs(E.grpo(R) - A).max(1)
            alt["ddof0_eps0"][idx] = np.abs(E.current(R, eps=0, clip=None) - A).max(1)
            s0 = R.std(1)
            sumsq_expected_gap[idx] = np.abs((A ** 2).sum(1) - G * s0 ** 2 / (s0 + 1e-4) ** 2)
            formula[idx] = f"per_group_G{G}"
        errs[idx] = np.abs(rec - A).max(1)
        sum_a[idx] = np.abs(A.sum(1))
    m["recon_err"], m["formula"], m["abs_sum_a"] = errs, formula, sum_a
    m["sumsq_gap"] = sumsq_expected_gap
    r0 = m.run.isin(meta.run[meta.r0body_reward])
    smoke = m.run.str.contains("smoke|parity", case=False)
    ok = ~r0
    out["max_abs_err_all_except_R0body"] = float(m.recon_err[ok].max())
    out["p99_abs_err_all_except_R0body"] = float(np.percentile(m.recon_err[ok], 99))
    out["rows_verified_lt_1e-4"] = int((m.recon_err < 1e-4).sum())
    out["by_formula"] = {f: {"rows": int((m.formula == f).sum()), "max_abs_err": float(m.recon_err[(m.formula == f) & ok].max())}
                         for f in sorted(m.formula.dropna().unique())}
    out["smoke_rows_max_err"] = float(m.recon_err[smoke].max())
    out["alternatives_max_err_G4_nonR0"] = {k: float(np.nanmax(v[(m.G == 4).to_numpy() & ok.to_numpy()]))
                                            for k, v in alt.items()}
    out["alternatives_median_rowmax_err_G4_nonR0"] = {k: float(np.nanmedian(v[(m.G == 4).to_numpy() & ok.to_numpy()]))
                                                      for k, v in alt.items()}
    rr = m[r0]
    out["R0body_runs"] = {
        "runs": sorted(rr.run.unique().tolist()), "rows": int(len(rr)),
        "max_abs_err": float(rr.recon_err.max()), "max_abs_sum_a": float(rr.abs_sum_a.max()),
        "sum_a2_range": [float(np.array([np.square(json.loads(x)).sum() for x in rr.global_advantage]).min()),
                         float(np.array([np.square(json.loads(x)).sum() for x in rr.global_advantage]).max())],
        "R_mean_minus_mean_r_mean": float((rr.R_mean - rr[RCOLS[:4]].mean(1)).mean()),
        "note": "training reward = R0-body reward (fairness_r0body_factorial launchers); logged per-second r is the "
                "full old-RM output, so the centred/scaled form holds (sum a = 0, sum a^2 ~ G) but R differs."}
    nonr0_g4 = m[(m.G == 4) & ok]
    out["max_abs_sum_a_G4_nonR0"] = float(nonr0_g4.abs_sum_a.max())
    out["max_sumsq_gap_G4_nonR0"] = float(nonr0_g4.sumsq_gap.max())
    return m, out


# ============================================================================================ hierarchical fit
def local_mean(x, run_ids, K):
    """Mean of x over the K previous and K next groups of the same run, excluding the group itself."""
    out = np.full(len(x), np.nan)
    for _, idx in pd.Series(np.arange(len(x))).groupby(run_ids).indices.items():
        v = x[idx]
        n = len(v)
        c = np.concatenate([[0.0], np.cumsum(v)])
        i = np.arange(n)
        lo, hi = np.maximum(i - K, 0), np.minimum(i + K + 1, n)
        cnt = hi - lo - 1
        tot = c[hi] - c[lo] - v
        out[idx] = np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)
    return out


def limma_local(x_ratio, d, extra_trigamma):
    """limma moment fit on log(s2 / local mean) with the local-mean log-variance removed."""
    z = np.log(x_ratio[x_ratio > 0])
    e = z - special.digamma(d / 2) + math.log(d / 2)
    target = e.var(ddof=1) - special.polygamma(1, d / 2) - extra_trigamma
    if target <= 0:
        return math.inf
    y = 0.5 + 1 / target
    for _ in range(60):
        tri = special.polygamma(1, y)
        dif = tri * (1 - tri / target) / special.polygamma(2, y)
        y += dif
        if abs(dif / y) < 1e-10:
            break
    return float(2 * y)


def H_of_prior(d0):
    """H = (E sigma)^2 / E sigma^2 for sigma^2 ~ scaled-inv-chi2(d0, .)."""
    if np.isinf(d0):
        return 1.0
    return float((d0 - 2) / 2 * math.exp(2 * (special.gammaln((d0 - 1) / 2) - special.gammaln(d0 / 2))))


def a3_statistic(R):
    s = R.std(1, keepdims=True)
    keep = s[:, 0] > 0
    a = (R[keep] - R[keep].mean(1, keepdims=True)) / s[keep]
    return float((a ** 3).mean())


def std_skewnorm(alpha, size, rng):
    if alpha == 0:
        return rng.standard_normal(size)
    dist = stats.skewnorm(alpha)
    mu, var = dist.stats(moments="mv")
    return (dist.rvs(size=size, random_state=rng) - mu) / math.sqrt(var)


SKEW_GRID = [-6, -4, -3, -2.5, -2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2, 3, 4, 6]


def skew_table(n=300_000, seed=21):
    rng = np.random.default_rng(seed)
    return [(al, a3_statistic(std_skewnorm(al, (n, 4), rng))) for al in SKEW_GRID]


def invert_monotone(table, y):
    xs = np.array([a for a, _ in table], float)
    ys = np.array([b for _, b in table], float)
    order = np.argsort(ys)
    return float(np.interp(y, ys[order], xs[order]))


def t_table(n=300_000, seed=22):
    grid = [2.5, 3, 3.5, 4, 5, 6, 8, 10, 15, 20, 30, 50, 100, 1e6]
    return [(nu, E.a4_of_t(nu if nu < 1e6 else np.inf, 4, n, seed)) for nu in grid]


def fit_structure(df, ttab, stab, K_local=20):
    """Hierarchical fit on G = 4 groups (df rows with r0..r3, run, update)."""
    R = df[RCOLS[:4]].to_numpy(float)
    s2 = R.var(1, ddof=1)
    s0 = R.std(1)
    rid = df.run.to_numpy()
    res = {"groups": int(len(R)), "runs": int(df.run.nunique())}
    res["within_var_Es1sq"] = float(s2.mean())
    res["within_sd_sqrt_Es1sq"] = float(math.sqrt(s2.mean()))
    gm = R.mean(1)
    res["var_group_means"] = float(gm.var(ddof=1))
    res["between_var_raw"] = float(gm.var(ddof=1) - s2.mean() / 4)
    loc = local_mean(gm, rid, 10)          # 20 neighbours
    dev = gm - loc
    kk = 20
    res["between_var_detrended"] = float(dev[~np.isnan(dev)].var(ddof=1) / (1 + 1 / kk) - s2.mean() / 4)
    res["icc_raw"] = res["between_var_raw"] / (res["between_var_raw"] + res["within_var_Es1sq"])
    res["icc_detrended"] = res["between_var_detrended"] / (res["between_var_detrended"] + res["within_var_Es1sq"])
    d0g, s0g = E.limma_fit(s2, 3)
    res["limma_global"] = {"d0": d0g, "s0sq": s0g, "H": H_of_prior(d0g), "eb_weight_own": E.eb_weight(d0g, 4)}
    vloc = local_mean(s2, rid, K_local)
    ratio = s2 / vloc
    ok = np.isfinite(ratio) & (ratio > 0)
    d0l = limma_local(ratio[ok], 3, special.polygamma(1, 3 * K_local))
    res["limma_local"] = {"d0": d0l, "H": H_of_prior(d0l), "eb_weight_own": E.eb_weight(d0l, 4), "K_neighbours_each_side": K_local}
    a4 = E.a4_statistic(R)
    a3 = a3_statistic(R)
    nu = invert_monotone([(1 / n, v) for n, v in ttab], a4)   # interpolate in 1/nu
    nu = math.inf if nu <= 1e-6 else 1 / nu
    res["shape"] = {"E_a4": a4, "E_a4_gauss": 1.8, "E_a3": a3, "t_nu_from_a4": nu,
                    "t_excess_kurtosis": E.t_excess_kurtosis(nu) if np.isfinite(nu) else 0.0,
                    "skewnorm_alpha_from_a3": invert_monotone(stab, a3)}
    g2 = res["shape"]["t_excess_kurtosis"] if np.isfinite(res["shape"]["t_excess_kurtosis"]) else 0.0
    dm, sm, cv2 = E.mom_fit(s2, 4, g2)
    res["mom_global_kurtosis_corrected"] = {"d0": dm, "s0sq": sm, "cv2_sigma2": cv2, "H": H_of_prior(dm)}
    # residual-based shape (pooled residuals normalised by the local scale; includes prompt heterogeneity)
    e = (R - R.mean(1, keepdims=True)) * math.sqrt(4 / 3)
    scale = np.sqrt(vloc)
    z = (e / scale[:, None])[ok]
    z = z.ravel()
    z = (z - z.mean()) / z.std()
    res["residual_pool"] = {"skew": float(stats.skew(z)), "excess_kurtosis": float(stats.kurtosis(z)),
                            "deconvolved_noise_excess_kurtosis_if_homosc": float(stats.kurtosis(z)) * 12 / 7}
    # near-zero SD and the eps
    med_loc = local_mean(s0, rid, 10)
    rel = s0 / med_loc
    res["near_zero_sd"] = {
        "min_s0": float(s0.min()), "median_s0": float(np.median(s0)),
        "count_s0_lt_1e-4": int((s0 < 1e-4).sum()), "count_s0_lt_1e-3": int((s0 < 1e-3).sum()),
        "count_s0_lt_1e-2": int((s0 < 1e-2).sum()),
        "frac_s0_lt_0.1x_local_mean": float(np.nanmean(rel < 0.1)), "frac_s0_lt_0.2x_local_mean": float(np.nanmean(rel < 0.2)),
        "max_eps_effect_on_a": float(np.abs(E.current(R, clip=None) - E.current(R, eps=0, clip=None)).max())}
    a = E.current(R, clip=None)
    res["uniform_law_check"] = {
        "ks_D_vs_U(-sqrt3,sqrt3)": float(stats.kstest(a[:, 0], stats.uniform(loc=-math.sqrt(3), scale=2 * math.sqrt(3)).cdf).statistic),
        "frac_abs_a_gt_1.6": float((np.abs(a) > 1.6).mean()), "uniform_expectation": float(1 - 1.6 / math.sqrt(3)),
        "max_abs_a": float(np.abs(a).max()), "bound_sqrt3": math.sqrt(3)}
    # sign disagreement mean-family vs median-family (upper bound on any sign-accuracy difference)
    res["sign_mean_vs_median_disagree"] = float((np.sign(R - R.mean(1, keepdims=True)) != np.sign(R - np.median(R, 1, keepdims=True))).mean())
    # cross-group reweighting implied by (a) relative to (b): CV of s0 (and locally normalised)
    res["reweighting_cv_s0_global"] = float(s0.std() / s0.mean())
    res["reweighting_cv_s0_local"] = float(np.nanstd(rel) / np.nanmean(rel))
    res["H_observed_s0"] = float(s0.mean() ** 2 / (s0 ** 2).mean())
    return res, {"z_pool_ok_mask": ok, "z": z}


# ============================================================================================ real-sequence check of running estimators
def running_check(df, d0, decays=(0.9, 0.95, 0.975, 0.99)):
    """Apply lagged EMA pooled-SD estimators (RunningRewardStd semantics, credit.py:427-466) to the real sequences."""
    out = {}
    for decay in decays:
        A_all, A_eb, wn = [], [], []
        for run, s in df.groupby("run", sort=False):
            R = s.sort_values("update")[RCOLS[:4]].to_numpy(float)
            v = None
            for r in R:
                e = r - r.mean()
                own = float((e ** 2).mean())            # batch_centered variance, ddof 0
                vv = own if v is None else v
                s_pool = math.sqrt(vv)
                s_eb = math.sqrt((d0 * vv + 3 * own) / (d0 + 3)) if np.isfinite(d0) else s_pool
                A_all.append(e / (s_pool + 1e-4))
                A_eb.append(e / (s_eb + 1e-4))
                v = own if v is None else decay * v + (1 - decay) * own
        A_all, A_eb = np.array(A_all), np.array(A_eb)
        out[str(decay)] = {
            "pooled": {"rms": float(np.sqrt((A_all ** 2).mean())), "max_abs": float(np.abs(A_all).max()),
                       "clip5_rate": float((np.abs(A_all) >= 5).mean()), "frac_abs_gt_sqrt3": float((np.abs(A_all) > math.sqrt(3)).mean()),
                       "group_norm_cv": float(np.linalg.norm(A_all, axis=1).std() / np.linalg.norm(A_all, axis=1).mean())},
            "eb": {"rms": float(np.sqrt((A_eb ** 2).mean())), "max_abs": float(np.abs(A_eb).max()),
                   "clip5_rate": float((np.abs(A_eb) >= 5).mean()),
                   "group_norm_cv": float(np.linalg.norm(A_eb, axis=1).std() / np.linalg.norm(A_eb, axis=1).mean())}}
    R = df[RCOLS[:4]].to_numpy(float)
    a = E.current(R)
    out["current_reference"] = {"rms": float(np.sqrt((a ** 2).mean())), "max_abs": float(np.abs(a).max()),
                                "group_norm_cv": float(np.linalg.norm(a, axis=1).std() / np.linalg.norm(a, axis=1).mean())}
    rms = {k: float(np.sqrt((v ** 2).mean())) for k, v in
           {"b_mean": E.mean_centred(R), "c_grpo_ddof1": E.grpo(R), "d1_loo": E.loo(R), "d2_loo_loosd": E.loo_loosd(R),
            "f1_median": E.median_centred(R), "g_rank": E.rank_adv(R), "a_current": a}.items()}
    out["rms_on_real_groups"] = rms
    out["kappa_fair_to_match_current_rms"] = {k: rms["a_current"] / v for k, v in rms.items()}
    out["d2_clip5_rate_real"] = float((np.abs(E.loo_loosd(R, clip=None)) >= 5).mean())
    return out


# ============================================================================================ semi-synthetic study
EST_ORDER = ["a_current", "b_mean", "c_grpo_ddof1", "d1_loo", "d2_loo_loosd", "d3_loo_groupsd", "e0_pooled_sd",
             "e_eb_shrunk", "e_eb_frozen", "f1_median", "f2_median_sd", "f3_loo_median", "g_rank", "o_oracle_sigma"]
CLIPPED = {"a_current", "d2_loo_loosd", "d3_loo_groupsd", "e0_pooled_sd", "e_eb_shrunk", "e_eb_frozen", "f2_median_sd"}
D0_BOUNDARY = 5.0   # scaled-inv-chi2 d0 at which H = (4/3)(2/pi): the Gaussian decision boundary (see main())


def simulate(scn, P, n, rng):
    """Return R, A* (= eps), Z* (= eps/sigma), sigma for scenario scn with parameters P."""
    if scn == "S1_resampled_local":
        sig2 = E.sample_sigma2(n, P["d0_local"], P["ms2"] * (P["d0_local"] - 2) / P["d0_local"] if np.isfinite(P["d0_local"]) else P["ms2"], rng)
        z = rng.choice(P["zpool"], size=(n, 4))
    elif scn == "S2_skewnormal_local":
        sig2 = E.sample_sigma2(n, P["d0_local"], P["ms2"] * (P["d0_local"] - 2) / P["d0_local"] if np.isfinite(P["d0_local"]) else P["ms2"], rng)
        z = std_skewnorm(P["alpha"], (n, 4), rng)
    elif scn == "S3_resampled_global":
        sig2 = E.sample_sigma2(n, P["d0_global"], P["s0sq_global"], rng)
        z = rng.choice(P["zpool"], size=(n, 4))
    elif scn == "S5_resampled_boundary_d0":
        d0 = D0_BOUNDARY
        sig2 = E.sample_sigma2(n, d0, P["ms2"] * (d0 - 2) / d0, rng)
        z = rng.choice(P["zpool"], size=(n, 4))
    elif scn == "S4_gauss_homosc":
        sig2 = np.full(n, P["ms2"])
        z = rng.standard_normal((n, 4))
    else:
        raise ValueError(scn)
    sigma = np.sqrt(sig2)
    eps = sigma[:, None] * z
    mu = rng.normal(0.0, math.sqrt(max(P["tau2"], 0.0)), size=(n, 1))
    return mu + eps, eps, eps / sigma[:, None], sigma


def estimator_set(R, P, sigma, scn):
    d0 = P["d0_local"] if "local" in scn else (D0_BOUNDARY if scn.startswith("S5") else P["d0_global"])
    s2_prior = P["ms2"] if "local" in scn or scn.startswith("S4") else P["ms2"]
    if scn.startswith("S4"):
        d0 = math.inf
    out = E.all_estimators(R, s2_prior=s2_prior, d0=d0, sigma=sigma)
    # put e0 / e on the current scale (pop-SD convention, RMS ~ 1 like (a)): x sqrt(G/(G-1)), then clip at 5
    out["e0_pooled_sd"] = np.clip(E.pooled(R, s2_prior, clip=None) * math.sqrt(4 / 3), -5, 5)
    out["e_eb_shrunk"] = np.clip(E.eb_shrunk(R, s2_prior, d0, clip=None) * math.sqrt(4 / 3), -5, 5)
    # EB with d0 frozen at the full-data local fit (what a preregistration would fix), whatever the scenario
    out["e_eb_frozen"] = np.clip(E.eb_shrunk(R, s2_prior, P["d0_frozen"], clip=None) * math.sqrt(4 / 3), -5, 5)
    return out


def metrics_for(ests, Astar, Zstar, sigma):
    res = {}
    qs = np.quantile(sigma, np.linspace(0, 1, 11))
    bins = np.clip(np.searchsorted(qs, sigma, side="right") - 1, 0, 9)
    for k in EST_ORDER:
        A = ests[k]
        mA = E.oracle_metrics(A, Astar)
        mZ = E.oracle_metrics(A, Zstar)
        norms = np.linalg.norm(A, axis=1)
        # weighting exponent: slope of log k_p on log sigma_p over sigma deciles, k_p = E[A A*|p] / E[A*^2|p]
        kp, sp = [], []
        for b in range(10):
            sel = bins == b
            if sel.sum() < 50:
                continue
            kp.append((A[sel] * Astar[sel]).mean() / (Astar[sel] ** 2).mean())
            sp.append(np.sqrt((sigma[sel] ** 2).mean()))
        slope = float(np.polyfit(np.log(sp), np.log(np.maximum(kp, 1e-12)), 1)[0]) if np.ptp(np.log(sp)) > 1e-3 else float("nan")
        res[k] = {"sign_acc": mA["sign_acc"], "rho2_A": mA["rho2"], "rho2_Z": mZ["rho2"],
                  "noise_matched_A": mA["noise_at_matched_signal"], "c_fair_A": mA["c_fair"],
                  "raw_mse_A": mA["raw_mse"], "raw_mse_Z": mZ["raw_mse"], "rms": float(np.sqrt(mA["second_moment"])),
                  "clip_rate": float((np.abs(A) >= 5 - 1e-9).mean()) if k in CLIPPED else 0.0,
                  "group_norm_cv": float(norms.std() / norms.mean()), "weight_exponent": slope}
    return res


SCENARIOS = ["S1_resampled_local", "S2_skewnormal_local", "S3_resampled_global", "S5_resampled_boundary_d0", "S4_gauss_homosc"]


def params_from(df_rows, zrows, ttab, stab):
    """Generator parameters from (possibly bootstrap-resampled) real rows."""
    R = df_rows[RCOLS[:4]].to_numpy(float)
    s2 = R.var(1, ddof=1)
    d0g, s0g = E.limma_fit(s2, 3)
    a3 = a3_statistic(R)
    P = {"ms2": float(s2.mean()), "d0_global": d0g, "s0sq_global": s0g, "alpha": invert_monotone(stab, a3),
         "tau2": float(R.mean(1).var(ddof=1) - s2.mean() / 4), "zpool": zrows}
    return P


def run_semisynthetic(df, struct, zinfo, ttab, stab, nsyn, npoint, boot, seed=2026):
    # per-row local-normalised residuals (z) and local d0 come from the full-data structure
    ok = zinfo["z_pool_ok_mask"]
    zfull = zinfo["z"]
    rows_ok = df[ok].reset_index(drop=True)
    zrow = zfull.reshape(-1, 4)
    P = params_from(rows_ok, zfull, ttab, stab)
    P["d0_local"] = struct["limma_local"]["d0"]
    P["d0_frozen"] = struct["limma_local"]["d0"]
    point = {}
    rng = np.random.default_rng(seed)
    for scn in SCENARIOS:
        R, A, Z, sig = simulate(scn, P, npoint, rng)
        point[scn] = metrics_for(estimator_set(R, P, sig, scn), A, Z, sig)
    # run-cluster bootstrap: resample runs, refit generator (d0 global/local, shape, pool), re-simulate
    runs = rows_ok.run.to_numpy()
    uniq = np.unique(runs)
    idx_by_run = {u: np.flatnonzero(runs == u) for u in uniq}
    # local d0 per bootstrap: recompute from the per-row local ratio (already neighbour-based within run)
    s2 = rows_ok[RCOLS[:4]].to_numpy(float).var(1, ddof=1)
    vloc = local_mean(s2, runs, 20)
    ratio = s2 / vloc
    boots = {scn: [] for scn in SCENARIOS}
    brng = np.random.default_rng(seed + 1)
    for b in range(boot):
        pick = brng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_by_run[u] for u in pick])
        sub = rows_ok.iloc[idx]
        Pb = params_from(sub, zrow[idx].ravel(), ttab, stab)
        rb = ratio[idx]
        rb = rb[np.isfinite(rb) & (rb > 0)]
        Pb["d0_local"] = limma_local(rb, 3, special.polygamma(1, 3 * 20))
        Pb["d0_frozen"] = P["d0_frozen"]
        zb = Pb["zpool"]
        Pb["zpool"] = (zb - zb.mean()) / zb.std()
        for scn in SCENARIOS:
            R, A, Z, sig = simulate(scn, Pb, nsyn, brng)
            boots[scn].append(metrics_for(estimator_set(R, Pb, sig, scn), A, Z, sig))
    return point, boots, {k: (v if k != "zpool" else f"{len(v)} residuals") for k, v in P.items()}


def summarise_boot(point, boots):
    out = {}
    for scn in SCENARIOS:
        out[scn] = {}
        B = boots[scn]
        for k in EST_ORDER:
            row = {}
            for met in ("sign_acc", "rho2_A", "rho2_Z", "noise_matched_A", "c_fair_A", "raw_mse_A", "clip_rate",
                        "group_norm_cv", "weight_exponent", "rms"):
                vals = np.array([bb[k][met] for bb in B]) if B else np.array([np.nan])
                row[met] = {"point": point[scn][k][met], "ci95": [float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))]}
            for met in ("rho2_A", "rho2_Z", "sign_acc"):
                d = np.array([bb[k][met] - bb["a_current"][met] for bb in B]) if B else np.array([np.nan])
                row["delta_vs_a_" + met] = {"point": point[scn][k][met] - point[scn]["a_current"][met],
                                             "ci95": [float(np.nanpercentile(d, 2.5)), float(np.nanpercentile(d, 97.5))]}
            ratio = np.array([bb[k]["rho2_A"] / bb["a_current"]["rho2_A"] for bb in B]) if B else np.array([np.nan])
            row["ess_gain_vs_a_A"] = {"point": point[scn][k]["rho2_A"] / point[scn]["a_current"]["rho2_A"] - 1,
                                      "ci95": [float(np.nanpercentile(ratio, 2.5) - 1), float(np.nanpercentile(ratio, 97.5) - 1)]}
            ratioZ = np.array([bb[k]["rho2_Z"] / bb["a_current"]["rho2_Z"] for bb in B]) if B else np.array([np.nan])
            row["ess_gain_vs_a_Z"] = {"point": point[scn][k]["rho2_Z"] / point[scn]["a_current"]["rho2_Z"] - 1,
                                      "ci95": [float(np.nanpercentile(ratioZ, 2.5) - 1), float(np.nanpercentile(ratioZ, 97.5) - 1)]}
            out[scn][k] = row
        # rank stability of the top estimator (feasible estimators only)
        feas = [k for k in EST_ORDER if k != "o_oracle_sigma"]
        for met in ("rho2_A", "rho2_Z"):
            tops = [max(feas, key=lambda k: bb[k][met]) for bb in B]
            out[scn]["top_" + met] = {k: tops.count(k) / max(len(tops), 1) for k in set(tops)}
    return out


# ============================================================================================ drift by stage
STAGES = [(1, 40), (41, 160), (161, 320), (321, 640)]


def drift(df, ttab, stab):
    out = {}
    for fam, sf in [("all", df), *[(f, df[df.family == f]) for f in ("NFT_standard", "NFT_temporal_or_variant", "DDPO")]]:
        out[fam] = {}
        for lo, hi in STAGES:
            s = sf[(sf["update"] >= lo) & (sf["update"] <= hi)]
            if len(s) < 200:
                continue
            R = s[RCOLS[:4]].to_numpy(float)
            s2 = R.var(1, ddof=1)
            d0, s0 = E.limma_fit(s2, 3)
            gm = R.mean(1)
            loc = local_mean(gm, s.run.to_numpy(), 10)
            dev = gm - loc
            out[fam][f"{lo}-{hi}"] = {"groups": int(len(s)), "runs": int(s.run.nunique()),
                                      "mean_reward": float(gm.mean()), "within_var": float(s2.mean()),
                                      "between_var_raw": float(gm.var(ddof=1) - s2.mean() / 4),
                                      "between_var_detrended": float(np.nanvar(dev, ddof=1) / 1.05 - s2.mean() / 4),
                                      "limma_d0": d0, "H": H_of_prior(d0), "E_a4": E.a4_statistic(R), "E_a3": a3_statistic(R)}
    # within-run drift of log within-variance in runs with >= 640 updates: slope per 100 updates, run-bootstrap CI
    long = df[df.groupby("run")["update"].transform("max") >= 640]
    slopes = []
    for run, s in long.groupby("run"):
        R = s[RCOLS[:4]].to_numpy(float)
        s2 = R.var(1, ddof=1)
        u = s["update"].to_numpy()
        ub, lv = [], []
        for lo in range(1, 641, 40):
            sel = (u >= lo) & (u < lo + 40)
            if sel.sum() > 10:
                ub.append(lo + 20)
                lv.append(math.log(s2[sel].mean()))
        slopes.append(np.polyfit(ub, lv, 1)[0] * 100)
    slopes = np.array(slopes)
    rng = np.random.default_rng(7)
    bs = [rng.choice(slopes, len(slopes)).mean() for _ in range(2000)]
    out["log_within_var_slope_per100_long_runs"] = {"runs": int(len(slopes)), "mean": float(slopes.mean()),
                                                     "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
    return out


# ============================================================================================ tables
def fmt(x, nd=3):
    if isinstance(x, dict) and "point" in x:
        return f"{x['point']:.{nd}f} [{x['ci95'][0]:.{nd}f}, {x['ci95'][1]:.{nd}f}]"
    if isinstance(x, float):
        return "inf" if math.isinf(x) else f"{x:.{nd}g}" if abs(x) < 1e-2 and x != 0 else f"{x:.{nd}f}"
    return str(x)


def write_tables(res, path):
    L = [f"# REAL_DATA tables (auto-generated by real_estimators_analysis.py; {LABEL})", ""]
    rc = res["reconstruction"]
    L += ["## Reconstruction of the logged global_advantage", "",
          f"- rows in trainlog: {rc['rows_trainlog']}; rows without wide rewards: {rc['rows_without_wide_rewards']}",
          f"- max |reconstructed - logged| over all rows except the 2 R0-body runs: {rc['max_abs_err_all_except_R0body']:.3g} "
          f"(p99 {rc['p99_abs_err_all_except_R0body']:.3g}); rows verified (< 1e-4): {rc['rows_verified_lt_1e-4']}",
          "", "| formula | rows | max abs err (non-R0) |", "|---|---|---|"]
    for f, v in rc["by_formula"].items():
        L.append(f"| {f} | {v['rows']} | {v['max_abs_err']:.3g} |")
    L += ["", f"- alternatives on G=4 non-R0 rows, max row error: {json.dumps(rc['alternatives_max_err_G4_nonR0'])}; "
              f"median row error: {json.dumps(rc['alternatives_median_rowmax_err_G4_nonR0'])}",
          f"- R0-body runs: {json.dumps(rc['R0body_runs'])}", ""]
    ex = res["exclusions"]
    L += ["## Analysis set", "", "```", json.dumps(ex, indent=1), "```", ""]
    st = res["structure"]
    L += ["## Hierarchical fit (all verified G=4 groups)", "", "```", json.dumps(st, indent=1, default=str), "```", ""]
    L += ["## Drift by training stage", "", "| family | updates | groups | runs | mean R | within var | between raw | between detrended | limma d0 | H | E a4 | E a3 |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for fam, d in res["drift"].items():
        if not isinstance(d, dict) or "runs" in d:
            continue
        for stg, v in d.items():
            L.append(f"| {fam} | {stg} | {v['groups']} | {v['runs']} | {v['mean_reward']:.3f} | {v['within_var']:.4f} | "
                     f"{v['between_var_raw']:.4f} | {v['between_var_detrended']:.4f} | {fmt(v['limma_d0'], 1)} | {v['H']:.3f} | {v['E_a4']:.3f} | {v['E_a3']:.3f} |")
    L += ["", f"- log within-variance slope per 100 updates (runs >= 640 updates): {json.dumps(res['drift']['log_within_var_slope_per100_long_runs'])}", ""]
    L += ["## Running pooled / EB SD applied to the real sequences (lagged EMA, RunningRewardStd semantics)", "",
          "```", json.dumps(res["running_check"], indent=1), "```", ""]
    L += ["## Semi-synthetic study (point estimate from the full-data generator; 95% run-cluster bootstrap CI)", ""]
    for scn, tab in res["semisynthetic"].items():
        L += [f"### {scn}", "", "| estimator | sign acc | rho2 vs A* | rho2 vs Z* | d rho2_A vs (a) | ESS gain vs (a), A* | ESS gain vs (a), Z* | noise @ matched signal (A*) | c_fair (A*) | weight exponent | clip rate | group-norm CV |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for k in EST_ORDER:
            r = tab[k]
            L.append(f"| {k} | {fmt(r['sign_acc'])} | {fmt(r['rho2_A'])} | {fmt(r['rho2_Z'])} | {fmt(r['delta_vs_a_rho2_A'])} | "
                     f"{fmt(r['ess_gain_vs_a_A'])} | {fmt(r['ess_gain_vs_a_Z'])} | {fmt(r['noise_matched_A'])} | {fmt(r['c_fair_A'])} | "
                     f"{fmt(r['weight_exponent'], 2)} | {fmt(r['clip_rate'], 4)} | {fmt(r['group_norm_cv'])} |")
        L += ["", f"- top feasible estimator frequency over bootstrap (rho2 vs A*): {json.dumps(tab['top_rho2_A'])}",
              f"- top feasible estimator frequency over bootstrap (rho2 vs Z*): {json.dumps(tab['top_rho2_Z'])}", ""]
    L += ["## Generator parameters (full data)", "", "```", json.dumps(res["generator_params"], indent=1, default=str), "```"]
    with open(path, "w", encoding="utf8") as f:
        f.write("\n".join(L) + "\n")


# ============================================================================================ main
def _jsonable(o):
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return str(o)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=200)
    ap.add_argument("--nsyn", type=int, default=50_000)
    ap.add_argument("--npoint", type=int, default=400_000)
    args = ap.parse_args()
    t0 = time.time()
    t, g, m = load()
    meta = run_table(t)
    m, rec = reconstruct(m, meta)
    m = m.merge(meta[["run", "arm", "family", "lr", "lr_source"]], on="run", how="left")
    ex = {"runs_total": int(meta.run.nunique()), "rows_total": int(len(t)),
          "smoke_or_parity_runs_excluded": int((meta.arm == "smoke").sum()),
          "smoke_or_parity_rows_excluded": int(meta.rows[meta.arm == "smoke"].sum()),
          "non_G4_runs_excluded": meta.run[(meta.G != 4)].tolist(),
          "R0body_runs_excluded_from_estimator_fit": meta.run[meta.r0body_reward].tolist(),
          "rows_missing_wide_rewards": rec["rows_without_wide_rewards"]}
    df = m[(m.G == 4) & (m.arm != "smoke") & (m.recon_err < 1e-4)].copy()
    df = df.sort_values(["run", "update"]).reset_index(drop=True)
    ex["analysis_rows"] = int(len(df))
    ex["analysis_runs"] = int(df.run.nunique())
    ex["analysis_rows_guidance7_synthetic_named_runs"] = int(df.run.str.startswith("synthetic_").sum())
    ttab, stab = t_table(), skew_table()
    struct, zinfo = fit_structure(df, ttab, stab)
    struct["t_table_a4"] = ttab
    struct["skewnorm_table_a3"] = stab
    gauss_c = E.c_sd(4, 0)
    struct["decision_boundary_H_for_a_to_beat_pooled_vs_Zstar_gauss"] = 4 / 3 * gauss_c ** 2
    from scipy.optimize import brentq
    struct["decision_boundary_d0_gauss"] = brentq(lambda d: H_of_prior(d) - 4 / 3 * gauss_c ** 2, 2.05, 200)
    struct["eb_bound_sqrt_d0_plus_3_at_local_fit"] = math.sqrt(struct["limma_local"]["d0"] + 3)
    dr = drift(df, ttab, stab)
    rc = running_check(df, struct["limma_local"]["d0"])
    point, boots, P = run_semisynthetic(df, struct, zinfo, ttab, stab, args.nsyn, args.npoint, args.boot)
    semi = summarise_boot(point, boots)
    res = {"label": LABEL, "reconstruction": rec, "exclusions": ex, "structure": struct, "drift": dr,
           "running_check": rc, "semisynthetic": semi, "generator_params": P,
           "settings": {"boot": args.boot, "nsyn": args.nsyn, "npoint": args.npoint, "seconds": time.time() - t0},
           "run_metadata": meta.to_dict(orient="records")}
    with open(os.path.join(HERE, "real_results.json"), "w", encoding="utf8") as f:
        json.dump(res, f, indent=1, default=_jsonable)
    write_tables(res, os.path.join(HERE, "REAL_DATA_tables.md"))
    print(json.dumps({"seconds": time.time() - t0, "recon_max_err": rec["max_abs_err_all_except_R0body"],
                      "analysis_rows": ex["analysis_rows"]}))


if __name__ == "__main__":
    main()
