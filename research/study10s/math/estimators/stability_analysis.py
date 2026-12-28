"""Descriptive learning-stability analysis from the real training logs (old-RM, 30-s).

Inputs  ../data/trainlog_noids.csv, ../data/group_rewards_real_oldRM.csv,
        (read-only) TemporalDiffusionNFT/results/remote/snapshot/results/preflight/nft/result.json (one-step AdamW check)
Outputs stability_results.json, STABILITY_tables.md

Everything is descriptive.  Cross-run comparisons mix seeds, GPUs, budgets and code snapshots: they are not rankings.
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import real_estimators_analysis as RA  # noqa: E402  (run metadata only)

ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
PREFLIGHT = os.path.join(ROOT, "TemporalDiffusionNFT", "results", "remote", "snapshot", "results", "preflight", "nft", "result.json")
LABEL = RA.LABEL
MAX_GRAD_NORM = 1.0     # configs/standard_nft.json
ADAM_EPS = 1e-8         # torch AdamW default (scripts/train.py:421 sets only lr and weight_decay)


def hac_slope(x, y, lag=10):
    """OLS slope with Newey-West (Bartlett) standard error."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    X = np.column_stack([np.ones_like(x), x])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    u = y - X @ beta
    XtXi = np.linalg.inv(X.T @ X)
    S = (X * u[:, None]).T @ (X * u[:, None])
    for L in range(1, min(lag, len(x) - 1) + 1):
        w = 1 - L / (lag + 1)
        G = (X[L:] * u[L:, None]).T @ (X[:-L] * u[:-L, None])
        S += w * (G + G.T)
    V = XtXi @ S @ XtXi
    return float(beta[1]), float(math.sqrt(max(V[1, 1], 0)))


def window_median(s, u, end, width=20):
    sel = (u > end - width) & (u <= end)
    return float(np.nanmedian(s[sel])) if sel.sum() >= width // 2 else float("nan")


def per_run(m: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for run, s in m.groupby("run", sort=True):
        s = s.sort_values("update")
        info = meta.set_index("run").loc[run]
        u = s["update"].to_numpy()
        gn = s.gradient_norm.to_numpy()
        dev = s.reference_deviation.to_numpy(float)
        R = s.R_full.to_numpy()
        n = len(s)
        row = {"run": run, "arm": info.arm, "family": info.family, "lr": info.lr, "lr_source": info.lr_source,
               "G": int(info.G), "updates": int(u.max()), "rows": n}
        row["gn_median"] = float(np.median(gn))
        for lo, hi in [(1, 40), (41, 160), (161, 640)]:
            sel = (u >= lo) & (u <= hi)
            row[f"gn_median_{lo}_{hi}"] = float(np.median(gn[sel])) if sel.sum() else float("nan")
        row["gn_p99"] = float(np.percentile(gn, 99))
        row["gn_max"] = float(gn.max())
        row["gn_frac_clipped"] = float((gn > MAX_GRAD_NORM).mean())
        roll = pd.Series(gn).rolling(20, min_periods=5).median().shift(1).to_numpy()
        row["gn_spikes_10x"] = int(np.nansum(gn > 10 * roll))
        row["gn_spikes_10x_frac"] = float(np.nansum(gn > 10 * roll) / n)
        rm20 = pd.Series(gn).rolling(20, min_periods=20).median().to_numpy()
        on = np.flatnonzero(rm20 > MAX_GRAD_NORM)
        row["onset_update_rolling20_median_gn_gt_1"] = int(u[on[0]]) if len(on) else None
        first = np.flatnonzero(gn > MAX_GRAD_NORM)
        row["first_update_gn_gt_1"] = int(u[first[0]]) if len(first) else None
        # reference deviation (NFT only; DDPO logs none)
        if np.isfinite(dev).sum() > 10:
            for end in (40, 160, 320, 640):
                row[f"dev_at_{end}"] = window_median(dev, u, end) if u.max() >= end else float("nan")
            row["dev_final20"] = window_median(dev, u, u.max())
            ok = (u >= 20) & np.isfinite(dev) & (dev > 0)
            if ok.sum() > 10:
                row["dev_growth_exponent"] = float(np.polyfit(np.log(u[ok] - 1), np.log(dev[ok]), 1)[0])
            # measurement floor: dev is exactly 0 at update 1 and ~1.4e-4 from update 2 on, nearly lr-independent
            fl = (u >= 2) & (u <= 20) & np.isfinite(dev)
            row["dev_floor_2_20"] = float(np.median(dev[fl])) if fl.sum() >= 5 else float("nan")
            for end in (160, 640):
                row[f"excess_dev_at_{end}"] = row.get(f"dev_at_{end}", float("nan")) - row["dev_floor_2_20"]
            ex = dev - row["dev_floor_2_20"]
            ok3 = (u >= 160) & np.isfinite(ex) & (ex > 0)
            if u.max() >= 640 and ok3.sum() > 50:
                row["excess_dev_growth_exponent_160plus"] = float(np.polyfit(np.log(u[ok3] - 1), np.log(ex[ok3]), 1)[0])
            ok2 = np.isfinite(dev) & (u >= 2)
            if ok2.sum() > 20:
                row["spearman_gn_vs_dev_increment"] = float(stats.spearmanr(gn[ok2][1:], np.diff(dev[ok2])).correlation)
        # reward (old-RM full-clip mean of the group)
        if n >= 20:
            b, se = hac_slope(u, R)
            row["R_slope_per100"], row["R_slope_per100_se"] = 100 * b, 100 * se
            k = max(n // 5, 4)
            row["R_gain_last20pct_minus_first20pct"] = float(R[-k:].mean() - R[:k].mean())
            row["R_first20pct"] = float(R[:k].mean())
        # within-run association of group spread with gradient norm (current estimator equalises group weight)
        s0 = s.s0.to_numpy()
        if n >= 20:
            row["spearman_s0_vs_gn"] = float(stats.spearmanr(s0, gn).correlation)
        rows.append(row)
    return pd.DataFrame(rows)


def spearman_ci(x, y, B=2000, seed=0):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 5:
        return {"n": int(len(x)), "rho": float("nan"), "ci95": [float("nan"), float("nan")]}
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(B):
        i = rng.integers(0, len(x), len(x))
        bs.append(stats.spearmanr(x[i], y[i]).correlation)
    return {"n": int(len(x)), "rho": float(stats.spearmanr(x, y).correlation),
            "ci95": [float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))]}


def loglog_slope(x, y, B=2000, seed=0):
    x, y = np.log(np.asarray(x, float)), np.log(np.asarray(y, float))
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 3 or np.ptp(x) == 0:
        return {"n": int(len(x)), "slope": float("nan"), "ci95": [float("nan"), float("nan")]}
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(B):
        i = rng.integers(0, len(x), len(x))
        if np.ptp(x[i]) > 0:
            bs.append(np.polyfit(x[i], y[i], 1)[0])
    return {"n": int(len(x)), "slope": float(np.polyfit(x, y, 1)[0]),
            "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}


def main():
    t, g, m = RA.load()
    meta = RA.run_table(t)
    m = m[m._merge == "both"].copy()
    m = m.merge(meta[["run", "arm", "family", "lr", "G"]].rename(columns={"G": "G_meta"}), on="run")
    m = m[m.arm != "smoke"].copy()
    Rw = m[RA.RCOLS].to_numpy(float)
    Gs = m.G.to_numpy()
    m["R_full"] = np.array([np.nanmean(Rw[i, :Gs[i]]) for i in range(len(m))])
    m["s0"] = np.array([np.nanstd(Rw[i, :Gs[i]]) for i in range(len(m))])
    pr = per_run(m, meta)
    res = {"label": LABEL, "runs": int(len(pr)), "rows": int(len(m)),
           "excluded_smoke_runs": int((meta.arm == "smoke").sum())}

    # ---- 1. gradient-norm trajectories by family x lr
    traj = []
    for (fam, lr), s in m.groupby(["family", "lr"]):
        for lo, hi in [(1, 40), (41, 160), (161, 320), (321, 640)]:
            ss = s[(s["update"] >= lo) & (s["update"] <= hi)]
            if len(ss) < 20:
                continue
            traj.append({"family": fam, "lr": lr, "updates": f"{lo}-{hi}", "runs": int(ss.run.nunique()), "rows": int(len(ss)),
                         "gn_median": float(ss.gradient_norm.median()), "gn_p90": float(ss.gradient_norm.quantile(.9)),
                         "gn_frac_gt_1": float((ss.gradient_norm > 1).mean()),
                         "dev_median": float(ss.reference_deviation.median()) if ss.reference_deviation.notna().any() else None})
    res["grad_norm_trajectories"] = traj
    res["clipping_overall_frac"] = float((m.gradient_norm > MAX_GRAD_NORM).mean())
    res["clipping_by_run_top"] = pr.sort_values("gn_frac_clipped", ascending=False)[["run", "arm", "lr", "gn_frac_clipped", "gn_max"]].head(12).to_dict(orient="records")

    # ---- 2. reference deviation vs lr and arm (NFT, dev logged)
    nft = pr[pr.family != "DDPO"].copy()
    std_cfg = nft[nft.arm.isin(["A3"]) & ~nft.run.str.contains("rubric|t8|t16|decay2|pilot|synthetic|screen")]
    lr_tab = []
    for end in (40, 160):
        col = f"dev_at_{end}"
        s = std_cfg[np.isfinite(std_cfg[col])]
        grp = s.groupby("lr")[col].agg(["median", "count"]).reset_index()
        lr_tab.append({"update": end, "by_lr": grp.to_dict(orient="records"),
                       "loglog_slope_dev_vs_lr": loglog_slope(s.lr, s[col]),
                       "loglog_slope_gn_vs_lr": loglog_slope(s.lr, s[f"gn_median_1_40" if end == 40 else "gn_median_41_160"])})
    res["A3_dev_vs_lr"] = lr_tab
    a6 = nft[nft.arm.isin(["A6", "A6_lowlr_driftmatch"]) & ~nft.run.str.contains("rubric|t8|t16|decay2|pilot|synthetic|screen")]
    res["A6_dev_vs_lr_at_160"] = {"by_lr": a6.groupby("lr")["dev_at_160"].agg(["median", "count"]).reset_index().to_dict(orient="records"),
                                  "loglog_slope": loglog_slope(a6.lr, a6.dev_at_160)}
    arm_tab = []
    base = nft[(nft.lr == 1e-5) & ~nft.run.str.contains("rubric|t8|t16|decay2|pilot|synthetic|screen|noise|coarse")]
    for arm, s in base.groupby("arm"):
        arm_tab.append({"arm": arm, "runs": int(len(s)), "dev_at_160_median": float(np.nanmedian(s.dev_at_160)),
                        "dev_at_640_median": float(np.nanmedian(s.dev_at_640)) if s.dev_at_640.notna().any() else None,
                        "gn_median_41_160": float(np.nanmedian(s.gn_median_41_160)),
                        "growth_exponent_median": float(np.nanmedian(s.dev_growth_exponent)),
                        "R_slope_per100_median": float(np.nanmedian(s.R_slope_per100)),
                        "R_gain_median": float(np.nanmedian(s.R_gain_last20pct_minus_first20pct))})
    res["by_arm_lr1e-5"] = arm_tab

    # ---- 3. reward slope vs reference deviation (across runs; descriptive)
    long = base[base.updates >= 640]
    res["reward_vs_dev_640"] = {
        "spearman_Rslope_vs_dev640": spearman_ci(long.dev_at_640, long.R_slope_per100),
        "spearman_Rgain_vs_dev640": spearman_ci(long.dev_at_640, long.R_gain_last20pct_minus_first20pct),
        "by_arm": long.groupby("arm").agg(runs=("run", "count"), dev640=("dev_at_640", "median"),
                                          R_slope=("R_slope_per100", "median"),
                                          R_gain=("R_gain_last20pct_minus_first20pct", "median")).reset_index().to_dict(orient="records")}
    within = {}
    for arm in ("A3", "A6", "A6_perm", "A7", "B1"):
        s = long[long.arm == arm]
        if len(s) >= 5:
            within[arm] = {"spearman_Rgain_vs_dev640": spearman_ci(s.dev_at_640, s.R_gain_last20pct_minus_first20pct)}
    res["reward_vs_dev_640_within_arm"] = within
    # floor-subtracted (excess) deviation
    res["dev_floor"] = {"median_over_NFT_runs": float(np.nanmedian(nft.dev_floor_2_20)),
                        "iqr": [float(np.nanpercentile(nft.dev_floor_2_20, 25)), float(np.nanpercentile(nft.dev_floor_2_20, 75))],
                        "by_lr": nft.groupby("lr").dev_floor_2_20.median().to_dict()}
    res["excess_dev_640_by_arm"] = long.groupby("arm").agg(runs=("run", "count"), excess640=("excess_dev_at_640", "median"),
                                                          exponent_160plus=("excess_dev_growth_exponent_160plus", "median")).reset_index().to_dict(orient="records")
    within_ex = {}
    for arm in ("A3", "A6", "A6_perm", "B1"):
        s_ = long[long.arm == arm]
        if len(s_) >= 3:
            within_ex[arm] = {"spearman_gn161_640_vs_excess640": spearman_ci(s_.gn_median_161_640, s_.excess_dev_at_640),
                              "spearman_Rgain_vs_excess640": spearman_ci(s_.excess_dev_at_640, s_.R_gain_last20pct_minus_first20pct)}
    res["within_arm_excess_640"] = within_ex
    # matched cumulative lr x t (Adam: step size ~ lr, so drift should depend on lr*t, not on the gradient scale)
    mt = {}
    for arm in ("A3", "A6"):
        hi = nft[(nft.arm == arm) & (nft.lr == 4e-5)]
        lo = long[long.arm == arm]
        if len(hi) and len(lo):
            mt[arm] = {"lr4e-5_t160_excess": float(np.nanmedian(hi.excess_dev_at_160)), "lr4e-5_runs": int(len(hi)),
                       "lr1e-5_t640_excess_median": float(np.nanmedian(lo.excess_dev_at_640)),
                       "lr1e-5_t640_excess_iqr": [float(np.nanpercentile(lo.excess_dev_at_640, 25)), float(np.nanpercentile(lo.excess_dev_at_640, 75))],
                       "lr1e-5_runs": int(len(lo)),
                       "lr1e-5_t160_excess_median": float(np.nanmedian(base[base.arm == arm].excess_dev_at_160)),
                       "gn_median_lr4e-5_41_160": float(np.nanmedian(hi.gn_median_41_160)),
                       "gn_median_lr1e-5_161_640": float(np.nanmedian(lo.gn_median_161_640))}
    res["matched_cumulative_lr_t"] = mt
    res["diverged_runs"] = pr[pr.gn_frac_clipped > 0.05][["run", "arm", "lr", "updates", "gn_frac_clipped", "gn_max",
                                                          "onset_update_rolling20_median_gn_gt_1", "first_update_gn_gt_1",
                                                          "dev_final20", "R_gain_last20pct_minus_first20pct"]].to_dict(orient="records")
    mid = base[(base.updates >= 160)]
    res["reward_vs_dev_160"] = {"spearman_Rslope_vs_dev160": spearman_ci(mid.dev_at_160, mid.R_slope_per100)}
    res["reward_slope_by_arm_all_budgets"] = pr.groupby("arm").agg(
        runs=("run", "count"), R_slope=("R_slope_per100", "median"), R_slope_se_median=("R_slope_per100_se", "median")).reset_index().to_dict(orient="records")
    # pooled A6-vs-A3 paired seeds at 640 (same seed id): reward slope and deviation ratio, descriptive
    pairs = []
    for _, r in long[long.arm == "A6"].iterrows():
        sd = r.run.split("_s")[-1].split("_")[0]
        mate = long[(long.arm == "A3") & long.run.str.contains(f"_s{sd}_") & (long.run.str.split("_").str[0] == r.run.split("_")[0])]
        if len(mate) == 1:
            q = mate.iloc[0]
            pairs.append({"seed": sd, "dev_ratio_A6_over_A3": r.dev_at_640 / q.dev_at_640,
                          "R_slope_diff_A6_minus_A3": r.R_slope_per100 - q.R_slope_per100})
    if pairs:
        P = pd.DataFrame(pairs)
        lr_ = np.log(P.dev_ratio_A6_over_A3)
        rng = np.random.default_rng(3)
        bs = [np.exp(rng.choice(lr_, len(lr_)).mean()) for _ in range(2000)]
        bd = [rng.choice(P.R_slope_diff_A6_minus_A3, len(P)).mean() for _ in range(2000)]
        res["A6_vs_A3_same_seed_640"] = {"pairs": int(len(P)), "geo_mean_dev_ratio": float(np.exp(lr_.mean())),
                                         "dev_ratio_ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                                         "mean_R_slope_diff_per100": float(P.R_slope_diff_A6_minus_A3.mean()),
                                         "R_slope_diff_ci95": [float(np.percentile(bd, 2.5)), float(np.percentile(bd, 97.5))]}

    # ---- 4. AdamW checks
    N = None
    pre = {}
    if os.path.exists(PREFLIGHT):
        with open(PREFLIGHT, encoding="utf8") as f:
            d = json.load(f)
        N = int(d["trainable_parameters"])
        pre = {"trainable_parameters": N, "lora_update_l2_one_step": d.get("lora_update_l2"),
               "lr": 1e-5, "sqrt_N_times_lr": math.sqrt(N) * 1e-5,
               "effective_coords_at_full_lr": (d.get("lora_update_l2") / 1e-5) ** 2,
               "effective_fraction": (d.get("lora_update_l2") / 1e-5) ** 2 / N}
    res["adam_preflight_step1"] = pre
    if N:
        rms = m.gradient_norm.to_numpy() / math.sqrt(N)
        res["adam_eps_regime"] = {"per_coord_rms_grad_median": float(np.median(rms)), "p01": float(np.percentile(rms, 1)),
                                  "ratio_median_to_eps": float(np.median(rms) / ADAM_EPS),
                                  "ratio_p01_to_eps": float(np.percentile(rms, 1) / ADAM_EPS),
                                  "by_family_median": {f: float(np.median(s.gradient_norm) / math.sqrt(N))
                                                       for f, s in m.groupby("family")}}
    # at fixed lr 1e-5, does gradient norm predict deviation? (Adam predicts weak; SGD predicts slope ~2)
    adam = {}
    for name, s in [("all_lr1e-5_NFT", base), ("A3_only", base[base.arm == "A3"]), ("A6_only", base[base.arm == "A6"]),
                    ("A7_only", base[base.arm == "A7"])]:
        adam[name] = {"spearman_gn_vs_dev160": spearman_ci(s.gn_median_41_160, s.dev_at_160),
                      "loglog_slope_dev160_vs_gn": loglog_slope(s.gn_median_41_160, s.dev_at_160)}
    res["adam_gn_vs_dev_fixed_lr"] = adam
    res["within_run_spearman_gn_vs_dev_increment_median"] = float(np.nanmedian(pr.spearman_gn_vs_dev_increment))
    res["within_run_spearman_s0_vs_gn"] = {"median": float(np.nanmedian(pr.spearman_s0_vs_gn)),
                                           "iqr": [float(np.nanpercentile(pr.spearman_s0_vs_gn, 25)), float(np.nanpercentile(pr.spearman_s0_vs_gn, 75))],
                                           "runs": int(pr.spearman_s0_vs_gn.notna().sum())}
    res["dev_growth_exponent"] = {"median_all_NFT": float(np.nanmedian(nft.dev_growth_exponent)),
                                  "by_arm": nft.groupby("arm").dev_growth_exponent.median().dropna().to_dict()}
    res["per_run"] = pr.to_dict(orient="records")
    with open(os.path.join(HERE, "stability_results.json"), "w", encoding="utf8") as f:
        json.dump(res, f, indent=1, default=RA._jsonable)
    write_tables(res, pr, os.path.join(HERE, "STABILITY_tables.md"))
    print(json.dumps({"runs": res["runs"], "clip_frac": res["clipping_overall_frac"]}))


def write_tables(res, pr, path):
    L = [f"# STABILITY tables (auto-generated by stability_analysis.py; {LABEL}; descriptive only)", ""]
    L += [f"- runs analysed: {res['runs']} (smoke/parity runs excluded: {res['excluded_smoke_runs']}); rows: {res['rows']}",
          f"- fraction of updates with gradient_norm > max_grad_norm = 1 (clipping active): {res['clipping_overall_frac']:.4f}", ""]
    L += ["## Gradient-norm trajectories (median by family x lr x update bin)", "",
          "| family | lr | updates | runs | rows | gn median | gn p90 | frac gn > 1 | ref-dev median |", "|---|---|---|---|---|---|---|---|---|"]
    for r in res["grad_norm_trajectories"]:
        dv = "NA" if r["dev_median"] is None or (isinstance(r["dev_median"], float) and math.isnan(r["dev_median"])) else f"{r['dev_median']:.3g}"
        L.append(f"| {r['family']} | {r['lr']:g} | {r['updates']} | {r['runs']} | {r['rows']} | {r['gn_median']:.4g} | {r['gn_p90']:.4g} | {r['gn_frac_gt_1']:.4f} | {dv} |")
    L += ["", "## Runs with most gradient clipping", "", "```", json.dumps(res["clipping_by_run_top"], indent=1), "```", ""]
    L += ["## Reference deviation vs lr (A3, standard config) and by arm at lr 1e-5", "", "```",
          json.dumps({"A3_dev_vs_lr": res["A3_dev_vs_lr"], "A6_dev_vs_lr_at_160": res["A6_dev_vs_lr_at_160"]}, indent=1, default=str), "```", "",
          "| arm (lr 1e-5) | runs | dev@160 median | dev@640 median | gn median 41-160 | growth exponent | R slope /100 upd | R gain |", "|---|---|---|---|---|---|---|---|"]
    for r in res["by_arm_lr1e-5"]:
        d640 = "NA" if r["dev_at_640_median"] is None or math.isnan(r["dev_at_640_median"]) else f"{r['dev_at_640_median']:.3g}"
        L.append(f"| {r['arm']} | {r['runs']} | {r['dev_at_160_median']:.3g} | {d640} | {r['gn_median_41_160']:.4g} | "
                 f"{r['growth_exponent_median']:.2f} | {r['R_slope_per100_median']:.4f} | {r['R_gain_median']:.4f} |")
    L += ["", "## Reward vs deviation (descriptive)", "", "```",
          json.dumps({k: res[k] for k in ("reward_vs_dev_640", "reward_vs_dev_640_within_arm", "reward_vs_dev_160", "A6_vs_A3_same_seed_640",
                                          "dev_floor", "excess_dev_640_by_arm", "within_arm_excess_640", "matched_cumulative_lr_t", "diverged_runs")
                      if k in res}, indent=1, default=str), "```", ""]
    L += ["## AdamW checks", "", "```",
          json.dumps({k: res[k] for k in ("adam_preflight_step1", "adam_eps_regime", "adam_gn_vs_dev_fixed_lr",
                                          "within_run_spearman_gn_vs_dev_increment_median", "within_run_spearman_s0_vs_gn",
                                          "dev_growth_exponent") if k in res}, indent=1, default=str), "```", ""]
    L += ["## Reward slope by arm (all budgets; HAC s.e.)", "", "```", json.dumps(res["reward_slope_by_arm_all_budgets"], indent=1, default=str), "```"]
    with open(path, "w", encoding="utf8") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
