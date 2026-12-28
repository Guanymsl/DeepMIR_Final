"""Real-data analysis for REAL_DATA_BON.md.

Inputs (read-only): ../data/group_rewards_real_oldRM.csv, ../data/perclip_noids.csv
Outputs: real_bon_results.json (every number quoted in REAL_DATA_BON.md), real_bon_tables.md
Run:  python real_bon_analysis.py          (seed fixed below; ~1-2 min on a laptop CPU)

Part A uses the training groups: each row = G iid draws of the OLD RM reward for one prompt from the
current policy (30-s clips).  Part B uses per-clip metrics of 30-s generations from different trained
arms; those clips are NOT iid candidates (except the A0 seed pair, see B4).
"""
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bon_theory as bt  # noqa: E402  (re-exports bon10.expected_bon / bon_weights)

DATA = HERE.parent / "data"
SEED = 20261215
B_RUN = 2000      # run-cluster bootstrap replicates (Part A)
B_PROMPT = 10000  # prompt-cluster bootstrap replicates (Part B)
WIN = 20          # updates per window for local (within-run) scale estimates
R = {}            # results


def q(x, ps=(2.5, 97.5)):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if x.size == 0:  # e.g. a metric that is constant within every unit (correlation undefined)
        return [float("nan")] * len(ps)
    return [float(np.percentile(x, p)) for p in ps]


# =================================================================================================
# Part A: within-prompt distribution of the old-RM reward (training groups)
# =================================================================================================
def kstats(X):
    """Unbiased k-statistics k2, k3, k4 per row of X (n = X.shape[1] >= 4); rows centred first."""
    n = X.shape[1]
    Xc = X - X.mean(1, keepdims=True)
    S2, S3, S4 = (Xc ** 2).sum(1), (Xc ** 3).sum(1), (Xc ** 4).sum(1)  # S1 = 0 after centring
    k2 = S2 / (n - 1)
    k3 = n * S3 / ((n - 1) * (n - 2))
    k4 = (n * (n + 1) * S4 - 3 * (n - 1) * S2 ** 2) * n / ((n - 1) * (n - 2) * (n - 3) * n)
    return k2, k3, k4


def _check_kstats():
    rng = np.random.default_rng(0)
    x = rng.standard_t(5, (3, 7))
    k2, k3, k4 = kstats(x)
    for i in range(3):
        assert np.allclose([k2[i], k3[i], k4[i]], [stats.kstat(x[i], j) for j in (2, 3, 4)])


def cluster_boot_ratio(num, den, clusters, B, rng):
    """Bootstrap (resample clusters with replacement) of sum(num)/sum(den); returns point, CI."""
    cl = pd.factorize(clusters)[0]
    C = cl.max() + 1
    ns = np.bincount(cl, weights=num, minlength=C)
    ds = np.bincount(cl, weights=den, minlength=C)
    W = rng.multinomial(C, np.full(C, 1.0 / C), size=B)
    reps = (W @ ns) / (W @ ds)
    return float(ns.sum() / ds.sum()), q(reps)


def part_a():
    rng = np.random.default_rng(SEED)
    g = pd.read_csv(DATA / "group_rewards_real_oldRM.csv")
    rc = [c for c in g.columns if re.fullmatch(r"r\d+", c)]
    g["G"] = g[rc].notna().sum(1)
    excl = g.run.str.contains("smoke|parity")
    R["A_exclusion"] = {"runs_total": int(g.run.nunique()), "rows_total": int(len(g)),
                        "runs_excluded": int(g[excl].run.nunique()), "rows_excluded": int(excl.sum()),
                        "excluded_runs": sorted(g[excl].run.unique().tolist())}
    g = g[~excl].copy()
    R["A_groupsize_rows"] = {int(k): int(v) for k, v in g.G.value_counts().sort_index().items()}
    R["A_groupsize_runs"] = {int(k): int(v) for k, v in g.groupby("run").G.median().value_counts().sort_index().items()}

    g4 = g[g.G == 4].copy()
    X = g4[rc[:4]].to_numpy(float)
    run = g4.run.to_numpy()
    k2, k3, k4 = kstats(X)
    s = np.sqrt(k2)
    g4["s"], g4["k2"], g4["mean"] = s, k2, X.mean(1)
    n4 = len(g4)

    # ---- A1: within-prompt SD distribution and between-prompt spread
    sd = {"n_groups": n4, "n_runs": int(pd.Series(run).nunique()),
          "s_quantiles_5_25_50_75_95": [float(np.percentile(s, p)) for p in (5, 25, 50, 75, 95)],
          "mean_s": float(s.mean()), "c4_4": bt.c4(4), "E_sigma_gauss_unbiased": float(s.mean() / bt.c4(4)),
          "rms_sigma_sqrt_mean_k2": float(math.sqrt(k2.mean())), "frac_s_zero": float((s == 0).mean())}
    sd["E_sigma_boot_CI"] = cluster_boot_ratio(s / bt.c4(4), np.ones(n4), run, B_RUN, rng)[1]
    # heterogeneity of sigma_p^2 (method of moments; Gaussian 4th-moment correction)
    Esig4 = float((k2 ** 2).mean() / (1 + 2 / 3))
    sd["E_sigma4_over_E_sigma2_sq"] = Esig4 / float(k2.mean()) ** 2
    sd["CV_sigma2_mom"] = float(math.sqrt(max(sd["E_sigma4_over_E_sigma2_sq"] - 1, 0)))
    # stages
    bins = [(1, 1), (1, 10), (11, 80), (81, 320), (321, 10 ** 6)]
    sd["by_stage"] = {}
    for lo, hi in bins:
        m = (g4["update"] >= lo) & (g4["update"] <= hi)
        sd["by_stage"][f"{lo}-{hi if hi < 10**6 else 'end'}"] = {
            "n": int(m.sum()), "mean_s_over_c4": float(s[m].mean() / bt.c4(4)),
            "median_s": float(np.median(s[m])), "rms_sigma": float(math.sqrt(k2[m].mean()))}
    # between-prompt spread within run-windows of WIN updates
    g4["win"] = (g4["update"] - 1) // WIN
    w = g4.groupby(["run", "win"]).agg(vm=("mean", "var"), k2=("k2", "mean"), n=("mean", "size"))
    w = w[w.n >= 5]
    tau2 = (w.vm - w.k2 / 4)
    sd["between_prompt_tau2_mean"] = float((tau2 * w.n).sum() / w.n.sum())
    sd["within_sigma2_mean_in_windows"] = float((w.k2 * w.n).sum() / w.n.sum())
    sd["ICC_prompt"] = sd["between_prompt_tau2_mean"] / (sd["between_prompt_tau2_mean"] + sd["within_sigma2_mean_in_windows"])
    wr = w.reset_index()
    num = (tau2.to_numpy() * w.n.to_numpy())
    den = w.n.to_numpy().astype(float)
    sd["between_prompt_tau2_CI"] = cluster_boot_ratio(num, den, wr.run.to_numpy(), B_RUN, rng)[1]
    R["A1_within_sd"] = sd

    # ---- A2: shape (skewness, kurtosis) via pooled k-statistics; scale-free normality tests
    sh = {}
    g1 = float(k3.mean() / k2.mean() ** 1.5)
    g2 = float(k4.mean() / k2.mean() ** 2)
    cl = pd.factorize(run)[0]
    C = cl.max() + 1
    S2, S3, S4 = (np.bincount(cl, weights=x, minlength=C) for x in (k2, k3, k4))
    Wm = rng.multinomial(C, np.full(C, 1 / C), size=B_RUN)
    b2, b3, b4 = Wm @ S2, Wm @ S3, Wm @ S4
    cnt = Wm @ np.bincount(cl, minlength=C)
    sh["pooled_skew_g1"], sh["pooled_skew_CI"] = g1, q((b3 / cnt) / (b2 / cnt) ** 1.5)
    sh["pooled_excess_kurt_g2"], sh["pooled_excess_kurt_CI"] = g2, q((b4 / cnt) / (b2 / cnt) ** 2)
    sh["kurtosis_nonexcess"] = g2 + 3
    sh["note"] = ("g2 = E[k4]/E[k2]^2 equals the common standardised excess kurtosis times "
                  "E[sigma^4]/E[sigma^2]^2 if the shape is common; it is 0 for Gaussian groups regardless "
                  "of scale heterogeneity, so its sign and its departure from 0 are interpretable.")
    # studentised max / min (ancillary under within-group Gaussianity => exact MC null)
    ok = s > 0
    u = (X.max(1) - X.mean(1))[ok] / s[ok]
    l = (X.mean(1) - X.min(1))[ok] / s[ok]
    rngn = np.random.default_rng(SEED + 1)
    Z = rngn.standard_normal((2_000_000, 4))
    zs = Z.std(1, ddof=1)
    u0 = (Z.max(1) - Z.mean(1)) / zs
    sh["studentised_max_mean_emp"] = float(u.mean())
    sh["studentised_max_mean_null"] = float(u0.mean())
    sh["studentised_max_z"] = float((u.mean() - u0.mean()) / math.sqrt(u.var() / len(u) + u0.var() / len(u0)))
    sh["studentised_min_mean_emp"] = float(l.mean())
    sh["studentised_max_minus_min_emp"] = float((u - l).mean())
    sh["studentised_max_KS_vs_null"] = [float(x) for x in stats.ks_2samp(u, u0)]
    sh["n_groups_s_positive"] = int(ok.sum())
    sh["studentised_max_mean_emp_runCI"] = cluster_boot_ratio(u, np.ones(len(u)), run[ok], B_RUN, rng)[1]
    # G >= 16 groups: per-group Shapiro-Wilk + per-group standardised shape
    big = {}
    for G in (8, 16, 32):
        gg = g[g.G == G]
        if len(gg) == 0:
            continue
        Xg = gg[rc[:G]].to_numpy(float)
        a2, a3, a4 = kstats(Xg)
        sw = np.array([stats.shapiro(x).pvalue for x in Xg])
        big[G] = {"n_groups": len(gg), "runs": sorted(gg.run.unique().tolist()),
                  "mean_s": float(np.sqrt(a2).mean()), "pooled_skew": float(a3.mean() / a2.mean() ** 1.5),
                  "pooled_excess_kurt": float(a4.mean() / a2.mean() ** 2),
                  "mean_pergroup_skew": float((a3 / a2 ** 1.5).mean()),
                  "shapiro_reject_frac_0.05": float((sw < 0.05).mean()),
                  "binom_p_vs_5pct": float(stats.binomtest(int((sw < 0.05).sum()), len(sw), 0.05).pvalue)}
    sh["large_groups"] = big
    # tail index: GPD on locally standardised residuals vs Gaussian nulls
    g4["k2win"] = g4.groupby(["run", "win"]).k2.transform("mean")
    good = g4.k2win > 0
    Xr = (X - X.mean(1, keepdims=True))[good.to_numpy()] / np.sqrt(g4.k2win[good].to_numpy())[:, None] * math.sqrt(4 / 3)
    zres = Xr.ravel()
    het = sd["E_sigma4_over_E_sigma2_sq"]

    def gpd_xi(z, qu=0.975):
        thr = np.quantile(z, qu)
        exc = z[z > thr] - thr
        c, _, scale = stats.genpareto.fit(exc, floc=0)
        return float(c)

    def null_res(hetero):
        rr = np.random.default_rng(SEED + 2)
        n = Xr.shape[0]
        sig = np.ones((n, 1))
        if hetero and het > 1:
            a = 1.0 / (het - 1.0)
            sig = np.sqrt(rr.gamma(a, 1.0 / a, (n, 1)))
        Zn = sig * rr.standard_normal((n, 4))
        Zn = Zn - Zn.mean(1, keepdims=True)
        # local-window standardisation mimicked by the global scale (null has unit average variance)
        return (Zn / math.sqrt((sig ** 2).mean()) * math.sqrt(4 / 3)).ravel()

    tail = {"n_residuals": int(zres.size), "threshold_quantile": 0.975}
    for name, z in (("real", zres), ("null_gauss_homog", null_res(False)), ("null_gauss_hetero", null_res(True))):
        tail[name] = {"xi_upper": gpd_xi(z), "xi_lower": gpd_xi(-z),
                      "skew": float(stats.skew(z)), "excess_kurt": float(stats.kurtosis(z)),
                      "q99.9": float(np.quantile(z, 0.999)), "q0.1": float(np.quantile(z, 0.001))}
    tail["note"] = "xi>0: heavy (Pareto) tail with index 1/xi; xi<0: bounded/short tail. Compare with the Gaussian nulls."
    sh["tail_gpd"] = tail
    R["A2_shape"] = sh

    # ---- A3: empirical E[max of N] (exact within groups) vs Gaussian and fitted models
    em = {}
    T = {N: bt.expected_bon(X, X, N) for N in (1, 2, 3, 4)}
    Es = s.mean() / bt.c4(4)
    for N in (2, 3, 4):
        d = T[N] - T[1]
        pt, ci = cluster_boot_ratio(d, np.ones(n4), run, B_RUN, rng)
        rat, rci = cluster_boot_ratio(d, s / bt.c4(4) * bt.gauss_e(N), run, B_RUN, rng)
        em[N] = {"emp_gain": pt, "emp_gain_CI": ci, "gauss_pred": float(bt.gauss_e(N) * Es),
                 "ratio_emp_over_gauss": rat, "ratio_CI": rci,
                 "cf_pred": float(bt.cornish_fisher_cN(N, g1, g2) * Es)}
    em["update1_only"] = {}
    m1 = (g4["update"] == 1).to_numpy()
    for N in (2, 4):
        d = (T[N] - T[1])[m1]
        em["update1_only"][N] = {"n": int(m1.sum()), "emp_gain": float(d.mean()),
                                 "gauss_pred": float(bt.gauss_e(N) * s[m1].mean() / bt.c4(4))}
    em["by_stage_ratio_N4"] = {}
    for lo, hi in bins[1:]:
        m = ((g4["update"] >= lo) & (g4["update"] <= hi)).to_numpy()
        em["by_stage_ratio_N4"][f"{lo}-{hi if hi < 10**6 else 'end'}"] = float(
            (T[4] - T[1])[m].mean() / (bt.gauss_e(4) * s[m].mean() / bt.c4(4)))
    # extrapolation to N = 8, 16 from G=4 data (MODEL-BASED, labelled)
    d4 = float((T[4] - T[1]).mean())
    em["extrapolated_from_G4"] = {N: {"M1_gauss": float(bt.gauss_e(N) * Es),
                                      "M2_gauss_calibrated_at_N4": float(bt.gauss_e(N) * d4 / bt.gauss_e(4)),
                                      "M3_cornish_fisher": float(bt.cornish_fisher_cN(N, g1, g2) * Es)}
                                  for N in (8, 16)}
    # exact large-N gains in the few G >= 8 groups (real data, but specific runs only)
    em["large_groups_exact"] = {}
    for G in (8, 16, 32):
        gg = g[g.G == G]
        if len(gg) == 0:
            continue
        Xg = gg[rc[:G]].to_numpy(float)
        sg = Xg.std(1, ddof=1)
        Esg = sg.mean() / bt.c4(G)
        t1 = bt.expected_bon(Xg, Xg, 1)
        rows = {}
        d4g = (bt.expected_bon(Xg, Xg, 4) - t1).mean()
        for N in [n for n in (2, 4, 8, 16, 32) if n <= G]:
            dg = bt.expected_bon(Xg, Xg, N) - t1
            rows[N] = {"emp_gain": float(dg.mean()), "emp_gain_SE": float(dg.std(ddof=1) / math.sqrt(len(dg))),
                       "gauss_pred": float(bt.gauss_e(N) * Esg),
                       "gauss_calibrated_at_N4": float(bt.gauss_e(N) * d4g / bt.gauss_e(4)),
                       "cf_pred_shape_from_G4": float(bt.cornish_fisher_cN(N, g1, g2) * Esg)}
        em["large_groups_exact"][G] = {"n_groups": int(len(gg)), "rows": rows}
    R["A3_expected_max"] = em


# =================================================================================================
# Part B: cross-metric relationships (per-clip, 30 s, across trained arms)
# =================================================================================================
METRICS = ["PQ", "CE", "CU", "PC", "CLAP_center10s_music", "CLAP_windows3_music", "MuQ_text_sim",
           "fade_cancel", "trailing_silence_s", "last1_rel_db"]


def dedupe(p):
    """Collapse (set, arm) pairs whose 24 oldRM values are identical into one model; average metrics."""
    p = p.sort_values(["set", "arm", "prompt_idx"])
    key = {}
    for (st, a), gg in p.groupby(["set", "arm"]):
        key[(st, a)] = tuple(np.round(gg.oldRM_mean.to_numpy(), 8))
    ids = {v: i for i, v in enumerate(dict.fromkeys(key.values()))}
    p = p.copy()
    p["model"] = [ids[key[(st, a)]] for st, a in zip(p.set, p.arm)]
    p["seed"] = p.set.str.extract(r"_s(\d\d)")[0].astype(int)
    cols = ["oldRM_mean"] + METRICS
    disc = p.groupby(["model", "prompt_idx"])[cols].agg(lambda x: x.max() - x.min()).max()
    u = p.groupby(["model", "prompt_idx"]).agg({**{c: "mean" for c in cols}, "seed": "first", "arm": "first"}).reset_index()
    return u, {c: float(disc[c]) for c in cols}, len(key)


def boot_corr(xr, yr, prompts, B, rng, spearman=False):
    """Pearson (or Spearman) correlation of residual pairs with a prompt-cluster bootstrap."""
    def corr(a, b):
        if spearman:
            a, b = stats.rankdata(a), stats.rankdata(b)
        a = a - a.mean()
        b = b - b.mean()
        den = math.sqrt((a * a).sum() * (b * b).sum())
        return float((a * b).sum() / den) if den > 0 else float("nan")

    pt = corr(xr, yr)
    up = np.unique(prompts)
    idx = {pp: np.where(prompts == pp)[0] for pp in up}
    reps = []
    for _ in range(B):
        sel = np.concatenate([idx[pp] for pp in rng.choice(up, len(up), replace=True)])
        reps.append(corr(xr[sel], yr[sel]))
    reps = np.array(reps)
    reps = reps[np.isfinite(reps)]
    return pt, q(reps)


def part_b():
    rng = np.random.default_rng(SEED + 10)
    p = pd.read_csv(DATA / "perclip_noids.csv")
    u, disc, n_pairs = dedupe(p)
    R["B_dedupe"] = {"rows": int(len(p)), "set_arm_pairs": n_pairs, "unique_models": int(u.model.nunique()),
                     "unique_clips": int(len(u)), "max_abs_discrepancy_between_duplicates": disc,
                     "models_per_seed": {int(k): int(v) for k, v in u.groupby("seed").model.nunique().items()}}
    pr = u.prompt_idx.to_numpy()
    out = {}
    B = B_PROMPT // 4  # Spearman bootstrap is slower; Pearson uses the full B
    for variant in ("C1_prompt_demeaned", "C2_prompt_x_seed_demeaned", "C3_across_seed_cells"):
        if variant == "C1_prompt_demeaned":
            d = u.copy()
            grp = ["prompt_idx"]
        elif variant == "C2_prompt_x_seed_demeaned":
            d = u.copy()
            grp = ["prompt_idx", "seed"]
        else:
            d = u.groupby(["prompt_idx", "seed"])[["oldRM_mean"] + METRICS].mean().reset_index()
            grp = ["prompt_idx"]
        res = d[["oldRM_mean"] + METRICS] - d.groupby(grp)[["oldRM_mean"] + METRICS].transform("mean")
        prm = d.prompt_idx.to_numpy()
        out[variant] = {"n_units": int(len(d))}
        for mtr in METRICS:
            pe, pci = boot_corr(res.oldRM_mean.to_numpy(), res[mtr].to_numpy(), prm, B_PROMPT, rng)
            spv, sci = boot_corr(res.oldRM_mean.to_numpy(), res[mtr].to_numpy(), prm, B, rng, spearman=True)
            out[variant][mtr] = {"pearson": pe, "pearson_CI": pci, "spearman": spv, "spearman_CI": sci}
    # C4: genuine iid pair -- A0 (same model) generated with two different seed sets
    a0 = u[u.arm == "A0"].pivot(index="prompt_idx", columns="seed", values=["oldRM_mean"] + METRICS)
    seeds = sorted(u[u.arm == "A0"].seed.unique())
    D = pd.DataFrame({c: a0[(c, seeds[0])] - a0[(c, seeds[1])] for c in ["oldRM_mean"] + METRICS})
    c4o = {"n_prompts": int(len(D)), "seeds": [int(x) for x in seeds],
           "within_prompt_sd_iid_A0": {c: float(D[c].std(ddof=1) / math.sqrt(2)) for c in ["oldRM_mean"] + METRICS}}
    prD = D.index.to_numpy()
    for mtr in METRICS:
        # correlation of within-prompt differences (no intercept: E[diff] = 0 under exchangeability)
        x, y = D.oldRM_mean.to_numpy(), D[mtr].to_numpy()

        def c0(a, b):
            den = math.sqrt((a * a).sum() * (b * b).sum())
            return float((a * b).sum() / den) if den > 0 else float("nan")

        reps = []
        for _ in range(B_PROMPT):
            i = rng.integers(0, len(x), len(x))
            reps.append(c0(x[i], y[i]))
        reps = np.array(reps)
        c4o[mtr] = {"corr_of_differences": c0(x, y), "CI": q(reps[np.isfinite(reps)])}
    out["C4_A0_iid_seed_pair"] = c4o
    # within-prompt SDs under C1 (across arms) for scale reference
    res1 = u[["oldRM_mean"] + METRICS] - u.groupby("prompt_idx")[["oldRM_mean"] + METRICS].transform("mean")
    out["C1_within_prompt_sd"] = {c: float(res1[c].std(ddof=1)) for c in ["oldRM_mean"] + METRICS}
    # linearity of E[q | r] in the top tail (C1 residuals, standardised): quadratic coefficient
    lin = {}
    zr = (res1.oldRM_mean / res1.oldRM_mean.std()).to_numpy()
    for mtr in ("PQ", "CE", "CU", "CLAP_center10s_music", "MuQ_text_sim"):
        zq = (res1[mtr] / res1[mtr].std()).to_numpy()

        def quad(ix):
            A = np.c_[np.ones(len(ix)), zr[ix], zr[ix] ** 2]
            return np.linalg.lstsq(A, zq[ix], rcond=None)[0]

        allix = np.arange(len(zr))
        coef = quad(allix)
        up = np.unique(pr)
        idx = {pp: np.where(pr == pp)[0] for pp in up}
        reps = np.array([quad(np.concatenate([idx[pp] for pp in rng.choice(up, len(up))])) for _ in range(2000)])
        top = zr >= np.quantile(zr, 0.9)

        def shortfall(ix):
            a, b = zr[ix], zq[ix]
            t = a >= np.quantile(a, 0.9)
            sl = np.polyfit(a, b, 1)
            return float(b[t].mean() - np.polyval(sl, a[t]).mean())

        sf = np.array([shortfall(np.concatenate([idx[pp] for pp in rng.choice(up, len(up))])) for _ in range(2000)])
        lin[mtr] = {"linear_slope": float(coef[1]), "quad_coef": float(coef[2]), "quad_CI": q(reps[:, 2]),
                    "top_decile_mean_zq": float(zq[top].mean()),
                    "top_decile_linear_pred": float(np.polyval(np.polyfit(zr, zq, 1), zr[top]).mean()),
                    "top_decile_shortfall": shortfall(allix), "top_decile_shortfall_CI": q(sf)}
    out["C1_top_tail_linearity"] = lin
    # RL analogue (30 s, old RM): trained arms vs A0 on the same prompts and seeds
    rl = {}
    meas = p[p.set.str.startswith("meas_a0")]
    sdA0 = c4o["within_prompt_sd_iid_A0"]
    for arm in ("A3", "A6"):
        a = meas[meas.arm == arm].set_index(["set", "prompt_idx"])
        b0 = meas[meas.arm == "A0"].set_index(["set", "prompt_idx"])
        dd = (a[["oldRM_mean"] + METRICS] - b0[["oldRM_mean"] + METRICS]).reset_index()
        z = dd.oldRM_mean.mean() / sdA0["oldRM_mean"]
        # bootstrap over prompts (both seeds of a prompt resampled together; A0 SD re-estimated)
        reps = []
        up = np.arange(24)
        for _ in range(2000):
            sel = rng.choice(up, 24)
            dsel = pd.concat([dd[dd.prompt_idx == k] for k in sel])
            sdsel = D.oldRM_mean.to_numpy()[sel].std(ddof=1) / math.sqrt(2)
            reps.append(dsel.oldRM_mean.mean() / sdsel)
        reps = np.array(reps)
        rl[arm] = {"delta_oldRM": float(dd.oldRM_mean.mean()), "delta_over_sd_A0": float(z),
                   "delta_over_sd_CI": q(reps), "N_equivalent_gauss": bt.e_inverse(z) if z > 0 else 1.0,
                   "N_equivalent_CI": [bt.e_inverse(x) if x > 0 else 1.0 for x in q(reps)],
                   "std_metric_gain": {m: float(dd[m].mean() / sdA0[m]) if sdA0[m] > 0 else None
                                       for m in ("PQ", "CE", "CU", "CLAP_center10s_music", "MuQ_text_sim")}}
    out["RL_analogue_30s_oldRM"] = rl
    # prompt-identity check (deterministic, after all random draws): if prompt_idx k is the same prompt
    # in every set, per-prompt profiles of text-similarity metrics correlate across seed groups.
    prof = {}
    for col in ("CLAP_center10s_music", "MuQ_text_sim", "PQ", "oldRM_mean"):
        piv = u.groupby(["seed", "prompt_idx"])[col].mean().unstack(0)
        cm = piv.corr().to_numpy()
        iu = np.triu_indices(cm.shape[0], 1)
        prof[col] = {"mean": float(cm[iu].mean()), "min": float(cm[iu].min()), "max": float(cm[iu].max()),
                     "n_seed_groups": int(cm.shape[0])}
    out["prompt_profile_corr_across_seed_groups"] = prof
    R["B_correlations"] = out


# =================================================================================================
def write_tables():
    L = ["# real_bon_tables.md (generated by real_bon_analysis.py, seed %d; do not edit by hand)" % SEED, ""]
    a1, a2, a3 = R["A1_within_sd"], R["A2_shape"], R["A3_expected_max"]
    L += ["## A1 within-prompt SD (G=4 training groups, old RM, 30 s)", "",
          "| quantity | value |", "|---|---|"]
    for k in ("n_groups", "n_runs", "mean_s", "E_sigma_gauss_unbiased", "rms_sigma_sqrt_mean_k2",
              "between_prompt_tau2_mean", "within_sigma2_mean_in_windows", "ICC_prompt", "CV_sigma2_mom"):
        L.append(f"| {k} | {a1[k]:.4f} |" if isinstance(a1[k], float) else f"| {k} | {a1[k]} |")
    L.append(f"| s quantiles 5/25/50/75/95 | {', '.join(f'{x:.4f}' for x in a1['s_quantiles_5_25_50_75_95'])} |")
    L.append(f"| E_sigma 95% run-bootstrap CI | {a1['E_sigma_boot_CI'][0]:.4f} to {a1['E_sigma_boot_CI'][1]:.4f} |")
    L += ["", "| stage (updates) | n | mean s/c4 | median s | RMS sigma |", "|---|---|---|---|---|"]
    for k, v in a1["by_stage"].items():
        L.append(f"| {k} | {v['n']} | {v['mean_s_over_c4']:.4f} | {v['median_s']:.4f} | {v['rms_sigma']:.4f} |")
    L += ["", "## A2 shape", "", "| quantity | value | 95% CI |", "|---|---|---|",
          f"| pooled skewness g1 | {a2['pooled_skew_g1']:.3f} | {a2['pooled_skew_CI'][0]:.3f} to {a2['pooled_skew_CI'][1]:.3f} |",
          f"| pooled excess kurtosis g2 | {a2['pooled_excess_kurt_g2']:.3f} | {a2['pooled_excess_kurt_CI'][0]:.3f} to {a2['pooled_excess_kurt_CI'][1]:.3f} |",
          f"| E[(max-mean)/s], G=4, real | {a2['studentised_max_mean_emp']:.4f} | {a2['studentised_max_mean_emp_runCI'][0]:.4f} to {a2['studentised_max_mean_emp_runCI'][1]:.4f} |",
          f"| E[(max-mean)/s], Gaussian null (MC 2e6) | {a2['studentised_max_mean_null']:.4f} | |",
          f"| E[(mean-min)/s], real | {a2['studentised_min_mean_emp']:.4f} | |",
          f"| z (max stat vs null) | {a2['studentised_max_z']:.1f} | |",
          f"| KS (stat, p) studentised max vs null | {a2['studentised_max_KS_vs_null'][0]:.4f}, {a2['studentised_max_KS_vs_null'][1]:.2e} | |", ""]
    L += ["| G | groups | mean s | pooled skew | pooled ex.kurt | Shapiro reject frac (5%) | binom p |", "|---|---|---|---|---|---|---|"]
    for G, v in a2["large_groups"].items():
        L.append(f"| {G} | {v['n_groups']} | {v['mean_s']:.4f} | {v['pooled_skew']:.3f} | {v['pooled_excess_kurt']:.3f} | {v['shapiro_reject_frac_0.05']:.3f} | {v['binom_p_vs_5pct']:.2e} |")
    t = a2["tail_gpd"]
    L += ["", "| residuals | xi upper | xi lower | skew | ex.kurt | q99.9 | q0.1 |", "|---|---|---|---|---|---|---|"]
    for k in ("real", "null_gauss_homog", "null_gauss_hetero"):
        v = t[k]
        L.append(f"| {k} | {v['xi_upper']:.3f} | {v['xi_lower']:.3f} | {v['skew']:.3f} | {v['excess_kurt']:.3f} | {v['q99.9']:.3f} | {v['q0.1']:.3f} |")
    L += ["", "## A3 expected max gain E[max_N] - E[X] (exact within G=4 groups)", "",
          "| N | empirical | 95% CI | Gaussian pred | ratio emp/Gauss | ratio CI | Cornish-Fisher pred |", "|---|---|---|---|---|---|---|"]
    for N in (2, 3, 4):
        v = a3[N]
        L.append(f"| {N} | {v['emp_gain']:.4f} | {v['emp_gain_CI'][0]:.4f} to {v['emp_gain_CI'][1]:.4f} | {v['gauss_pred']:.4f} | {v['ratio_emp_over_gauss']:.4f} | {v['ratio_CI'][0]:.4f} to {v['ratio_CI'][1]:.4f} | {v['cf_pred']:.4f} |")
    L += ["", "MODEL-BASED extrapolation from G=4 data (not observed):", "", "| N | M1 Gauss | M2 Gauss calibrated at N=4 | M3 Cornish-Fisher |", "|---|---|---|---|"]
    for N, v in a3["extrapolated_from_G4"].items():
        L.append(f"| {N} | {v['M1_gauss']:.4f} | {v['M2_gauss_calibrated_at_N4']:.4f} | {v['M3_cornish_fisher']:.4f} |")
    L += ["", "Exact gains in the few large groups (specific runs only):", "", "| G | groups | N | empirical (SE) | Gauss pred | Gauss calibrated at N=4 | CF pred |", "|---|---|---|---|---|---|---|"]
    for G, v in a3["large_groups_exact"].items():
        for N, w in v["rows"].items():
            L.append(f"| {G} | {v['n_groups']} | {N} | {w['emp_gain']:.4f} ({w['emp_gain_SE']:.4f}) | {w['gauss_pred']:.4f} | {w['gauss_calibrated_at_N4']:.4f} | {w['cf_pred_shape_from_G4']:.4f} |")
    b = R["B_correlations"]
    L += ["", "## B within-prompt correlations of oldRM_mean with each metric (30 s, across TRAINED ARMS unless C4)", ""]
    for variant in ("C1_prompt_demeaned", "C2_prompt_x_seed_demeaned", "C3_across_seed_cells"):
        L += [f"### {variant} (n units = {b[variant]['n_units']}; prompt-cluster bootstrap, 24 prompts)", "",
              "| metric | Pearson | 95% CI | Spearman | 95% CI |", "|---|---|---|---|---|"]
        for m in METRICS:
            v = b[variant][m]
            L.append(f"| {m} | {v['pearson']:.3f} | {v['pearson_CI'][0]:.3f} to {v['pearson_CI'][1]:.3f} | {v['spearman']:.3f} | {v['spearman_CI'][0]:.3f} to {v['spearman_CI'][1]:.3f} |")
        L.append("")
    c4o = b["C4_A0_iid_seed_pair"]
    L += [f"### C4 A0 iid seed pair (seeds {c4o['seeds']}, n = {c4o['n_prompts']} prompts): corr of within-prompt differences", "",
          "| metric | corr | 95% CI | iid within-prompt SD (A0) |", "|---|---|---|---|"]
    L.append(f"| oldRM_mean | | | {c4o['within_prompt_sd_iid_A0']['oldRM_mean']:.4f} |")
    for m in METRICS:
        L.append(f"| {m} | {c4o[m]['corr_of_differences']:.3f} | {c4o[m]['CI'][0]:.3f} to {c4o[m]['CI'][1]:.3f} | {c4o['within_prompt_sd_iid_A0'][m]:.4f} |")
    L += ["", "### Top-tail linearity of E[metric | oldRM] (C1 residuals, standardised)", "",
          "| metric | slope | quad coef | quad 95% CI | top-decile mean z_q | linear pred | shortfall | shortfall 95% CI |", "|---|---|---|---|---|---|---|---|"]
    for m, v in b["C1_top_tail_linearity"].items():
        L.append(f"| {m} | {v['linear_slope']:.3f} | {v['quad_coef']:.3f} | {v['quad_CI'][0]:.3f} to {v['quad_CI'][1]:.3f} | {v['top_decile_mean_zq']:.3f} | {v['top_decile_linear_pred']:.3f} | {v['top_decile_shortfall']:.3f} | {v['top_decile_shortfall_CI'][0]:.3f} to {v['top_decile_shortfall_CI'][1]:.3f} |")
    L += ["", "### RL analogue: standardised metric gains (trained arm minus A0, in A0 iid within-prompt SD units)", "",
          "| arm | " + " | ".join(("PQ", "CE", "CU", "CLAP_center10s_music", "MuQ_text_sim")) + " |", "|---|---|---|---|---|---|"]
    for arm, v in b["RL_analogue_30s_oldRM"].items():
        L.append(f"| {arm} | " + " | ".join(f"{v['std_metric_gain'][m]:.3f}" for m in ("PQ", "CE", "CU", "CLAP_center10s_music", "MuQ_text_sim")) + " |")
    L += ["", "### RL analogue (30 s, old RM): trained arm minus A0, same prompts and seeds", "",
          "| arm | delta oldRM | delta / sd_A0 | 95% CI | N-equivalent (Gauss) | N-eq CI |", "|---|---|---|---|---|---|"]
    for arm, v in b["RL_analogue_30s_oldRM"].items():
        L.append(f"| {arm} | {v['delta_oldRM']:.4f} | {v['delta_over_sd_A0']:.3f} | {v['delta_over_sd_CI'][0]:.3f} to {v['delta_over_sd_CI'][1]:.3f} | {v['N_equivalent_gauss']:.2f} | {v['N_equivalent_CI'][0]:.2f} to {v['N_equivalent_CI'][1]:.3g} |")
    (HERE / "real_bon_tables.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    _check_kstats()
    part_a()
    part_b()

    def conv(o):
        if isinstance(o, dict):
            return {str(k): conv(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [conv(v) for v in o]
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        return o

    (HERE / "real_bon_results.json").write_text(json.dumps(conv(R), indent=1), encoding="utf-8")
    write_tables()
    print("wrote real_bon_results.json and real_bon_tables.md")
