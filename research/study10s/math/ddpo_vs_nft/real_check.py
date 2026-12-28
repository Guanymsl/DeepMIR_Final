"""DDPO (A1) vs DiffusionNFT (A3): descriptive real-data checks on the exported 30-s training logs (old RM).

Inputs (read-only)
  ../data/trainlog_noids.csv                       per-update logs, no prompt ids
  ../estimators/real_estimators_analysis.py        run -> arm / lr metadata (imported, not modified)
Outputs (this folder)
  real_check_results.json, REAL_CHECK_tables.md

Everything here is descriptive. Different runs differ in seed, campaign, code snapshot and GPU node: the numbers
are scale / cost ratios and mechanism checks, not rankings of the methods.

Sections
  A  gradient-norm scale DDPO vs NFT (run-level geometric means, bootstrap over runs; matched formal pairs)
  B  update_seconds and peak VRAM ratios on the same GPU type (lane0 = RTX 5090; lane1/lane2 = RTX 5070 Ti)
  C  a per-update cost model from the NFT timestep (t) scan
  D  reference deviation vs lr (NFT; DDPO logs none) and the screen_H reference-coefficient runs
  E  Flow-SDE constants used in DDPO_VS_NFT.md (KL <-> velocity-MSE conversion, policy-gradient weights)
  F  screen_rules.py flags applied to the real NFT runs (rule audit; A1 cannot be audited: no KL / clip columns)

Seeds: numpy default_rng(20261215) for every bootstrap; B = 10000 resamples.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sys

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True  # do not create __pycache__ in the read-only sibling folders imported below
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data", "trainlog_noids.csv")
EST = os.path.join(HERE, "..", "estimators")
TRAIN = os.path.join(HERE, "..", "..", "train")
sys.path.insert(0, EST)
sys.path.insert(0, TRAIN)
import real_estimators_analysis as RA  # noqa: E402  (arm_of / lr_of only)
import screen_rules as SR  # noqa: E402  (flags() only, read-only)

SEED = 20261215
NBOOT = 10000
LABEL = "old RM, 30-s clips, exported per-update logs (trainlog_noids.csv)"


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


# ------------------------------------------------------------------------------------------------ metadata
def gpu_of(run: str) -> str:
    """GPU type from the run NAME only. lane 0 = RTX 5090, lanes 1-2 = RTX 5070 Ti
    (TemporalDiffusionNFT/docs/report_parts/COMMON_RULES.md:32; CONTROLLER_MAINTENANCE_2026-12-14.md:6).
    Runs without lane/5090 in the name are 'unlabelled' and never enter a same-GPU ratio."""
    if re.search(r"lane0", run) or re.search(r"_5090_", run):
        return "RTX5090"
    if re.search(r"lane[12]", run):
        return "RTX5070Ti"
    return "unlabelled"


def lane_of(run: str):
    m = re.search(r"lane(\d)", run)
    if m:
        return int(m.group(1))
    return 0 if "_5090_" in run else None


EXCLUDE_COMPUTE = re.compile(r"smoke|parity|synthetic|rubric|r2lr|_t8_|_t16_|pilot|R0A|decay2|_G_\d|screen_[B-H]")


def meta_table(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for run, s in d.groupby("run", sort=True):
        arm = RA.arm_of(run)
        lr, src = RA.lr_of(run)
        rows.append({"run": run, "arm": arm, "family": RA.family_of(arm), "lr": lr, "lr_source": src,
                     "gpu": gpu_of(run), "lane": lane_of(run), "G": int(s.G.iloc[0]), "updates": int(s["update"].max()),
                     "rows": len(s),
                     # standard compute config (G = 4, t = 4, B = 1, 50 steps, LoRA r8): eligible for timing ratios
                     "std_compute": bool(int(s.G.iloc[0]) == 4 and not EXCLUDE_COMPUTE.search(run))})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ fork / rerun dedup
def trajectory_groups(d: pd.DataFrame) -> dict:
    """run -> group id. Runs whose first 10 gradient norms are identical belong to one optimisation trajectory:
    --fork-from copies the parent's train_log.jsonl (train.py:452) and training is deterministic for a fixed seed,
    so forks and same-seed reruns repeat the parent's rows. They are not independent samples."""
    fp, gid = {}, {}
    for run, s in d.groupby("run", sort=True):
        g = s.sort_values("update").gradient_norm.to_numpy()
        key = tuple(np.round(g[:10], 12)) if len(g) >= 10 else ("short", run)
        gid[run] = fp.setdefault(key, len(fp))
    return gid


def representatives(runs, gid, meta) -> list:
    """One run per trajectory group: the one with the most updates (it contains the shared prefix)."""
    best = {}
    upd = meta.set_index("run")["updates"]
    for r in runs:
        g = gid[r]
        if g not in best or upd[r] > upd[best[g]]:
            best[g] = r
    return sorted(best.values())


def own_rows(d: pd.DataFrame, gid: dict) -> dict:
    """run -> its rows minus any prefix copied verbatim (same gradient_norm AND update_seconds) from a shorter run of
    the same group. Timing statistics use only these rows, so a copied log is never counted twice."""
    by = {r: s.sort_values("update").reset_index(drop=True) for r, s in d.groupby("run", sort=True)}
    groups = {}
    for r, g in gid.items():
        groups.setdefault(g, []).append(r)
    own = {}
    for g, runs in groups.items():
        runs = sorted(runs, key=lambda r: len(by[r]))
        for i, r in enumerate(runs):
            s = by[r]
            cut = 0
            for q in runs[:i]:
                p = by[q]
                n = len(p)
                if n <= len(s) and np.allclose(p.gradient_norm.to_numpy(), s.gradient_norm.to_numpy()[:n]) and \
                        np.allclose(p.update_seconds.to_numpy(), s.update_seconds.to_numpy()[:n]):
                    cut = max(cut, n)
            own[r] = s.iloc[cut:]
    return own


# ------------------------------------------------------------------------------------------------ bootstrap helpers
def boot_ratio_runs(x, y, stat="gmean", rng=None, B=NBOOT):
    """Ratio stat(x)/stat(y) with an independent bootstrap over runs in each group. x, y: run-level values."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    f = (lambda v: np.exp(np.mean(np.log(v), axis=-1))) if stat == "gmean" else (lambda v: np.mean(v, axis=-1))
    point = float(f(x) / f(y))
    if len(x) < 2 and len(y) < 2:
        return {"ratio": point, "ci95": None, "n_x": len(x), "n_y": len(y), "note": "single run per group: no CI"}
    xb = x[rng.integers(0, len(x), (B, len(x)))]
    yb = y[rng.integers(0, len(y), (B, len(y)))]
    r = f(xb) / f(yb)
    return {"ratio": point, "ci95": [float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))],
            "n_x": len(x), "n_y": len(y)}


def block_boot_median(v, rng, B=NBOOT, block=20):
    """Moving-block bootstrap of the median of one update series (autocorrelated)."""
    v = np.asarray(v, float)
    n = len(v)
    k = int(math.ceil(n / block))
    starts = rng.integers(0, max(n - block + 1, 1), (B, k))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(B, -1)[:, :n]
    idx = np.minimum(idx, n - 1)
    return np.median(v[idx], axis=1)


def paired_run_ratio(vx, vy, rng):
    bx, by = block_boot_median(vx, rng), block_boot_median(vy, rng)
    r = bx / by
    return {"ratio": float(np.median(vx) / np.median(vy)),
            "ci95": [float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))]}


# ------------------------------------------------------------------------------------------------ A gradient norms
def section_a(d, meta, rng, gid):
    out = {"definition": ("gradient_norm = total LoRA gradient norm before clipping. NFT: the single step of the update "
                          "(train.py:708). DDPO: the LAST of ddpo_passes=2 steps only (ddpo.py:155, returned at :173)."),
           "window": "updates 1-160 of each run (runs with >= 160 updates); a 1-40 window for 40-update runs"}
    cand = meta[meta.arm.isin(["A1_DDPO", "A3"]) & meta.std_compute & (meta.updates >= 160)]
    keep = representatives(cand.run.tolist(), gid, meta)
    out["dedup"] = {"candidates": int(len(cand)), "independent_trajectories": len(keep)}
    per = {}
    for _, m in cand[cand.run.isin(keep)].iterrows():
        s = d[(d.run == m.run) & (d["update"] <= 160)].sort_values("update")
        g = s.gradient_norm.to_numpy()
        per[m.run] = {"arm": m.arm, "lr": m.lr, "gpu": m.gpu, "median": float(np.median(g)),
                      "p90_over_p50": float(np.percentile(g, 90) / np.median(g)),
                      "max": float(g.max()), "frac_gt_1": float((g > 1).mean()),
                      "sd_log10": float(np.std(np.log10(g)))}
    out["per_run"] = per
    pr = pd.DataFrame(per).T
    pr["lr"] = pr["lr"].astype(float)
    for c in ("median", "p90_over_p50", "max", "frac_gt_1", "sd_log10"):
        pr[c] = pr[c].astype(float)
    groups = {}
    for (arm, lr), s in pr.groupby(["arm", "lr"]):
        groups[f"{arm}@{lr:g}"] = {"runs": int(len(s)), "gmean_median_gn": float(np.exp(np.log(s["median"]).mean())),
                                   "median_p90_over_p50": float(s.p90_over_p50.median()),
                                   "median_sd_log10": float(s.sd_log10.median()),
                                   "max_gn": float(s["max"].max()), "frac_gt_1_max": float(s.frac_gt_1.max())}
    P = 5505024  # LoRA parameters (preflight result.json, quoted in ../estimators/STABILITY.md section 5)
    for k, v in groups.items():
        v["per_coord_rms"] = v["gmean_median_gn"] / math.sqrt(P)
        v["per_coord_rms_over_adam_eps"] = v["per_coord_rms"] / 1e-8
    out["groups"] = groups
    nft_ref = pr[(pr.arm == "A3") & (pr.lr == 1e-5)]["median"].to_numpy()
    ratios = {}
    for lr in sorted(pr[pr.arm == "A1_DDPO"].lr.unique()):
        x = pr[(pr.arm == "A1_DDPO") & (pr.lr == lr)]["median"].to_numpy()
        ratios[f"NFT_A3_lr1e-5 / DDPO_lr{lr:g}"] = boot_ratio_runs(nft_ref, x, "gmean", rng)
    xall = pr[pr.arm == "A1_DDPO"]["median"].to_numpy()
    ratios["NFT_A3_lr1e-5 / DDPO_all_lr"] = boot_ratio_runs(nft_ref, xall, "gmean", rng)
    for lr in sorted(pr[pr.arm == "A3"].lr.unique()):
        if lr == 1e-5:
            continue
        x = pr[(pr.arm == "A3") & (pr.lr == lr)]["median"].to_numpy()
        ratios[f"NFT_A3_lr{lr:g} / DDPO_all_lr"] = boot_ratio_runs(x, xall, "gmean", rng)
    out["ratios_gmean"] = ratios
    # tail shape: p90/p50 and sd(log10 gn) DDPO vs NFT A3 lr 1e-5
    tail = {}
    for c in ("p90_over_p50", "sd_log10"):
        a = pr[pr.arm == "A1_DDPO"][c].to_numpy()
        b = pr[(pr.arm == "A3") & (pr.lr == 1e-5)][c].to_numpy()
        tail[c] = {"DDPO_mean": float(a.mean()), "NFT_A3_mean": float(b.mean()),
                   "DDPO_over_NFT": boot_ratio_runs(a, b, "mean", rng)}
    out["tail_shape"] = tail
    # matched formal pairs: same campaign, seed and lane, lr 1e-5 for both
    pairs = {}
    for seed, lane in ((42, 0), (43, 1), (44, 2)):
        a1, a3 = f"formal_A1_s{seed}_lane{lane}", f"formal_A3_s{seed}_lane{lane}"
        ga = d[d.run == a1].sort_values("update").gradient_norm.to_numpy()
        gb = d[d.run == a3].sort_values("update").gradient_norm.to_numpy()
        pairs[f"s{seed}_lane{lane}"] = {"NFT_over_DDPO": paired_run_ratio(gb, ga, rng), "updates": [len(gb), len(ga)]}
    out["formal_pairs_lr1e-5"] = pairs
    return out


# ------------------------------------------------------------------------------------------------ B timing / VRAM
OWN = {}  # filled in main(): run -> own (non-copied) rows


def run_time_stats(d, run):
    s = OWN[run] if run in OWN else d[d.run == run].sort_values("update")
    s = s[s["update"] >= 2]  # update 1 carries warm-up (kernel selection, first RM call)
    return s.update_seconds.to_numpy(), float(s.peak_vram_gib.max()) if len(s) else float("nan")


def section_b(d, meta, rng):
    out = {"definition": ("update_seconds = wall time of one update (rollout of G = 4 samples, reward, credit, training "
                          "passes, optimizer), measured before the checkpoint write (train.py:617/724, row built before "
                          "finish_round). peak_vram_gib = torch.cuda.max_memory_allocated over the process so far "
                          "(never reset). Update 1 is excluded from timing (warm-up)."),
           "gpu_source": "lane0 = RTX 5090, lane1/lane2 = RTX 5070 Ti (docs/report_parts/COMMON_RULES.md:32)"}
    sel = meta[meta.std_compute & (meta.updates >= 20) & meta.arm.isin(["A1_DDPO", "A2_localDDPO", "A3"])]
    per = {}
    dropped = []
    for _, m in sel.iterrows():
        t, v = run_time_stats(d, m.run)
        if len(t) < 19:  # fewer than 20 own updates after removing a copied prefix
            dropped.append(m.run)
            continue
        per[m.run] = {"arm": m.arm, "gpu": m.gpu, "lane": m.lane, "lr": m.lr, "median_s": float(np.median(t)),
                      "vram_max_gib": v, "updates": int(m.updates)}
    out["per_run"] = per
    out["dropped_copied_or_short"] = dropped
    pr = pd.DataFrame(per).T
    for c in ("median_s", "vram_max_gib"):
        pr[c] = pr[c].astype(float)
    summ = {}
    for (arm, gpu), s in pr.groupby(["arm", "gpu"]):
        summ[f"{arm}|{gpu}"] = {"runs": int(len(s)), "mean_of_run_median_s": float(s.median_s.mean()),
                                "min": float(s.median_s.min()), "max": float(s.median_s.max()),
                                "vram_mean_gib": float(s.vram_max_gib.mean()), "vram_max_gib": float(s.vram_max_gib.max())}
    out["by_arm_gpu"] = summ
    ratios = {}
    for gpu in ("RTX5090", "RTX5070Ti"):
        a = pr[(pr.arm == "A1_DDPO") & (pr.gpu == gpu)]
        b = pr[(pr.arm == "A3") & (pr.gpu == gpu)]
        if len(a) and len(b):
            ratios[f"DDPO/NFT seconds|{gpu}"] = boot_ratio_runs(a.median_s, b.median_s, "mean", rng)
            ratios[f"DDPO/NFT VRAM|{gpu}"] = boot_ratio_runs(a.vram_max_gib, b.vram_max_gib, "mean", rng)
            ratios[f"DDPO-NFT seconds difference|{gpu}"] = float(a.median_s.mean() - b.median_s.mean())
    a, b = pr[(pr.arm == "A3") & (pr.gpu == "RTX5070Ti")], pr[(pr.arm == "A3") & (pr.gpu == "RTX5090")]
    ratios["NFT 5070Ti/5090 seconds"] = boot_ratio_runs(a.median_s, b.median_s, "mean", rng)
    a, b = pr[(pr.arm == "A1_DDPO") & (pr.gpu == "RTX5070Ti")], pr[(pr.arm == "A1_DDPO") & (pr.gpu == "RTX5090")]
    ratios["DDPO 5070Ti/5090 seconds"] = boot_ratio_runs(a.median_s, b.median_s, "mean", rng)
    out["ratios"] = ratios
    # budget arithmetic at 30 s: training-loop seconds for 160 / 640 updates (= 640 / 2560 rollouts), per GPU type
    bud = {}
    for gpu in ("RTX5090", "RTX5070Ti"):
        for arm in ("A3", "A1_DDPO"):
            x = pr[(pr.arm == arm) & (pr.gpu == gpu)].median_s
            if len(x):
                bud[f"{arm}|{gpu}"] = {"s_per_update": float(x.mean()), "min_160_updates": float(x.mean() * 160 / 60),
                                       "min_640_updates": float(x.mean() * 640 / 60)}
        a, b = pr[(pr.arm == "A1_DDPO") & (pr.gpu == gpu)].median_s, pr[(pr.arm == "A3") & (pr.gpu == gpu)].median_s
        if len(a) and len(b):
            bud[f"NFT_rollouts_in_DDPO_time_per_640|{gpu}"] = float(640 * a.mean() / b.mean())
    out["budget_30s"] = bud
    # matched formal triplets: same campaign / seed / lane
    pairs = {}
    for seed, lane in ((42, 0), (43, 1), (44, 2)):
        ta, va = run_time_stats(d, f"formal_A1_s{seed}_lane{lane}")
        tb, vb = run_time_stats(d, f"formal_A3_s{seed}_lane{lane}")
        pairs[f"s{seed}_lane{lane}"] = {"gpu": gpu_of(f"lane{lane}"),
                                        "DDPO_over_NFT_seconds": paired_run_ratio(ta, tb, rng),
                                        "DDPO_s": float(np.median(ta)), "NFT_s": float(np.median(tb)),
                                        "DDPO_over_NFT_vram": va / vb}
    out["formal_triplets"] = pairs
    unl = pr[pr.gpu == "unlabelled"]
    out["unlabelled_runs"] = {r: {"arm": x.arm, "median_s": float(x.median_s), "vram_max_gib": float(x.vram_max_gib)}
                              for r, x in unl.iterrows()}
    out["unlabelled_note"] = ("excluded from every same-GPU ratio; their per-update seconds sit in the RTX 5090 DDPO "
                              "cluster (inference from speed only, not from the name)")
    return out


# ------------------------------------------------------------------------------------------------ C cost model
def section_c(d, rng):
    """NFT seconds vs train_timesteps_per_sample t (same campaign/seed/lane), then DDPO's extra cost."""
    scan = {"RTX5090|lane0|s42": {4: ["weekend_budget2560_A3_s42_lane0", "weekend_budget2560_A7_s42_lane0"],
                                  8: ["weekend_t8_A3_s42_lane0", "weekend_t8_A7_s42_lane0"],
                                  16: ["weekend_t16_A3_s42_lane0", "weekend_t16_A7_s42_lane0"]},
            "RTX5070Ti|lane2|s44": {4: ["weekend_budget2560_A3_s44_lane2", "weekend_budget2560_A7_s44_lane2"],
                                    16: ["weekend_t16_A3_s44_lane2", "weekend_t16_A7_s44_lane2"]}}
    ddpo_ref = {"RTX5090|lane0|s42": ["formal_A1_s42_lane0", "monday_ddpo_lr1e-4_A1_s42_lane0",
                                      "monday_ddpo_lr3e-4_A1_s42_lane0"],
                "RTX5070Ti|lane2|s44": ["formal_A1_s44_lane2"]}
    nft_ref = {"RTX5090|lane0|s42": ["formal_A3_s42_lane0", "weekend_budget2560_A3_s42_lane0"],
               "RTX5070Ti|lane2|s44": ["formal_A3_s44_lane2", "weekend_budget2560_A3_s44_lane2"]}
    G, J = 4, 4
    out = {"model": ("NFT seconds = c0 + G*t*c_nft (c_nft = one NFT training evaluation per sample-timestep: old fwd + "
                     "ref fwd + current fwd+bwd, plus 2 LoRA state swaps, train.py:691-705); DDPO adds, per "
                     "sample-timestep, 1 ref fwd (cached, ddpo.py:89-91) + 1 old recompute fwd (:95-107) + 2x(fwd+bwd) "
                     "(:110-145) instead of NFT's 3 fwd + 1 bwd. Under 'swaps negligible' (HYPOTHESIS): "
                     "c_nft = 3F + B and DDPO - NFT = G*J*(F + B).")}
    for key, tmap in scan.items():
        xs, ys = [], []
        for t, runs in tmap.items():
            for r in runs:
                v, _ = run_time_stats(d, r)
                xs.append(t)
                ys.append(float(np.median(v)))
        xs, ys = np.array(xs, float), np.array(ys, float)
        slope, icpt = np.polyfit(xs, ys, 1)
        resid = ys - (icpt + slope * xs)
        dd = float(np.mean([np.median(run_time_stats(d, r)[0]) for r in ddpo_ref[key]]))
        nn = float(np.mean([np.median(run_time_stats(d, r)[0]) for r in nft_ref[key]]))
        c_nft = slope / G
        fb = (dd - nn) / (G * J)       # F + B
        F = (c_nft - fb) / 2.0         # from 3F + B = c_nft
        Bk = fb - F
        out[key] = {"points": [[int(a), float(b)] for a, b in zip(xs, ys)], "slope_s_per_t": float(slope),
                    "intercept_s": float(icpt), "max_abs_resid_s": float(np.abs(resid).max()),
                    "c_nft_s_per_sample_timestep": float(c_nft),
                    "training_share_at_t4": float(slope * 4 / (icpt + slope * 4)),
                    "DDPO_s": dd, "NFT_s": nn, "DDPO_minus_NFT_s": dd - nn,
                    "implied_F_s": float(F), "implied_B_s": float(Bk),
                    "implied_B_over_F": float(Bk / F) if F > 0 else None,
                    "fwd_equiv_ratio_training_if_B_eq_2F": (4 + 2 * 2) / (3 + 2),
                    "predicted_DDPO_s_if_B_eq_2F": float(icpt + G * J * (c_nft * (4 + 2 * 2) / (3 + 2)))}
    # G scan (seconds per generated sample)
    gscan = {}
    for g, run, ref in ((2, "screen_G_2_s42_lane0", "screen_A3_s42_lane0"), (8, "screen_G_8_s42_lane1", "screen_A3_s42_lane1"),
                        (16, "screen_G_16_s42_lane2", "screen_A3_s42_lane2")):
        a, _ = run_time_stats(d, run)
        b, _ = run_time_stats(d, ref)
        gscan[f"G{g}_vs_G4|{gpu_of(run)}"] = {"seconds_ratio": float(np.median(a) / np.median(b)), "G_ratio": g / 4,
                                              "updates": [len(a) + 1, len(b) + 1]}
    out["G_scan"] = gscan
    return out


# ------------------------------------------------------------------------------------------------ D reference deviation vs lr
LR_EXCLUDE = re.compile(r"smoke|synthetic|rubric|r2lr|_t8_|_t16_|pilot|R0A|decay2|screen_[B-H]|_G_\d")


def section_d(d, meta, rng, gid):
    out = {"definition": ("reference_deviation = mean over the update's (sample, timestep) pairs of mean((v_theta - "
                          "v_ref)^2) at forward-noised states (objective.py:35; train.py:704,720). DDPO rows: None "
                          "(train.py:677,720). floor = median of updates 2-20; excess = value - floor.")}
    sel = meta[(meta.arm == "A3") & (meta.G == 4) & ~meta.run.str.contains(LR_EXCLUDE)]
    sel = sel[sel.run.isin(representatives(sel.run.tolist(), gid, meta))]
    rows = []
    for _, m in sel.iterrows():
        s = d[d.run == m.run].sort_values("update")
        u, v = s["update"].to_numpy(), s.reference_deviation.to_numpy(float)
        rec = {"run": m.run, "lr": m.lr, "lr_source": m.lr_source, "updates": int(u.max())}
        rec["dev_u1"] = float(v[u == 1][0]) if (u == 1).any() else None
        floor = float(np.median(v[(u >= 2) & (u <= 20)]))
        rec["floor"] = floor
        for T in (20, 40, 80, 160):
            w = (u > T - 10) & (u <= T)  # 10-update window ending at T
            rec[f"dev_{T}"] = float(np.median(v[w])) if w.sum() >= 5 else None
            rec[f"excess_{T}"] = (rec[f"dev_{T}"] - floor) if rec[f"dev_{T}"] is not None else None
        rows.append(rec)
    pr = pd.DataFrame(rows)
    tab = {}
    for lr, s in pr.groupby("lr"):
        e = {"runs": int(len(s)), "max_updates": int(s.updates.max()), "lr_sources": sorted(set(s.lr_source)),
             "dev_u1_max": float(np.nanmax(s.dev_u1.astype(float)))}
        for T in (20, 40, 80, 160):
            col = s[f"dev_{T}"].dropna().astype(float)
            ex = s[f"excess_{T}"].dropna().astype(float)
            e[f"dev_{T}_median"] = float(col.median()) if len(col) else None
            e[f"excess_{T}_median"] = float(ex.median()) if len(ex) else None
            e[f"n_{T}"] = int(len(col))
        e["floor_median"] = float(s.floor.median())
        tab[f"{lr:g}"] = e
    out["A3_by_lr"] = tab
    # bootstrap CI of the excess at 160 for lr 1e-5 (many runs) and point values elsewhere
    x = pr[(pr.lr == 1e-5)]["excess_160"].dropna().astype(float).to_numpy()
    if len(x) > 1:
        b = x[rng.integers(0, len(x), (NBOOT, len(x)))].mean(1)
        out["A3_lr1e-5_excess160_mean_ci"] = [float(x.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
    # screen_H: reference_coefficient 0 / 1e-3 / 1e-2 (default 1e-4) at lr 1e-5, 40 updates
    hs = {}
    for r in ("screen_A3_s42_lane0", "screen_H_ref_0_s42_lane0", "screen_H_ref_0.001_s42_lane0", "screen_H_ref_0.01_s42_lane1"):
        s = d[d.run == r].sort_values("update")
        v = s.reference_deviation.to_numpy(float)
        hs[r] = {"dev_mean_21_40": float(np.mean(v[20:40])), "dev_mean_2_20": float(np.mean(v[1:20])),
                 "gpu": gpu_of(r)}
    out["screen_H_reference_coefficient"] = hs
    # DDPO: no deviation column. Descriptive only: mean logged loss = mean over records of (PPO term + 0.04*KL),
    # ddpo.py:142,165. Not the KL (the PPO term is mixed in); reported only as a monotonicity check vs lr.
    dd = {}
    dsel = meta[(meta.arm == "A1_DDPO") & (meta.updates >= 160)]
    for _, m in dsel[dsel.run.isin(representatives(dsel.run.tolist(), gid, meta))].iterrows():
        s = d[(d.run == m.run) & (d["update"] <= 160)]
        dd[m.run] = {"lr": m.lr, "mean_loss_1_160": float(s.loss.mean()), "median_loss_1_160": float(s.loss.median()),
                     "mean_loss_over_0.04": float(s.loss.mean() / 0.04)}
    out["DDPO_loss_proxy"] = dd
    out["DDPO_note"] = ("NEGATIVE: the CSV has no DDPO KL or clip-fraction column, so DDPO deviation growth vs lr cannot "
                        "be computed here. mean_loss/0.04 is NOT the KL: the PPO term is ~0 at pass 1 (ratio = 1, sum of "
                        "advantages = 0) and typically negative at pass 2, so it is at best a lower-bound proxy "
                        "(HYPOTHESIS).")
    return out


# ------------------------------------------------------------------------------------------------ E Flow-SDE constants
def section_e():
    """policy.py:79-83 (time grid), :324-331 (flow_sde transition), rollout.yaml noise_level 0.7, ddpo.py:119,141."""
    K, a = 50, 0.7
    ts = [1.0 - k / K for k in range(K + 1)]   # shift 1.0
    rows = []
    for k in range(K):
        t, tn = ts[k], ts[k + 1]
        dt = tn - t
        s = a * math.sqrt(t / (1.0 - (ts[1] if t >= 1.0 else t)))
        c = 1 + s ** 2 * (1 - t) / (2 * t)            # velocity coefficient in the mean (times dt)
        std = s * math.sqrt(-dt)
        w = c * (-dt) / std                             # |d log pi / d v| per unit noise xi  (= c sqrt|dt| / s)
        kappa = (c * dt) ** 2 / (2 * std ** 2)          # per-element KL = kappa * (v_theta - v_ref)^2
        rows.append({"k": k, "t": t, "s": s, "c": c, "std": std, "pg_weight": w, "kappa": kappa})
    kap = np.array([r["kappa"] for r in rows])
    w = np.array([r["pg_weight"] for r in rows])
    t = np.array([r["t"] for r in rows])
    out = {"grid": "K = 50, shift 1.0, t_k = 1 - k/50, noise_level a = 0.7",
           "kappa_mean_uniform_k": float(kap.mean()), "kappa_min": float(kap.min()), "kappa_max": float(kap.max()),
           "kappa_median": float(np.median(kap)),
           "kappa_at_t": {f"{r['t']:.2f}": r["kappa"] for r in rows if r["k"] in (0, 1, 10, 25, 40, 45, 48, 49)},
           "pg_weight_min": float(w.min()), "pg_weight_max": float(w.max()), "pg_weight_mean": float(w.mean()),
           "pg_weight_rms": float(np.sqrt((w ** 2).mean())), "pg_weight_max_over_min": float(w.max() / w.min()),
           "c_const_for_t_lt_1": float(1 + a ** 2 / 2),
           "nft_signal_weight": "2 t / m per element (bounded by 2/m; t in [0.02, 1])",
           "nft_weight_mean_t": float(t.mean()), "nft_weight_rms_t": float(np.sqrt((t ** 2).mean())),
           "share_of_kappa_mass_last5_steps": float(kap[-5:].sum() / kap.sum()),
           "share_of_pg_weight_sq_last5_steps": float((w[-5:] ** 2).sum() / (w ** 2).sum())}
    # thresholds: KL value -> velocity-MSE equivalent if the deviation D_k were the same at every step
    out["kl_threshold_in_velocity_mse_units_uniform_D"] = {
        name: float(v / kap.mean()) for name, v in (("abort_0.05", 0.05), ("unstable_0.02", 0.02),
                                                     ("not_moving_2e-4", 2e-4), ("logged_lr3e-4_7.1e-4", 7.1e-4),
                                                     ("logged_lr1e-5_1.7e-4", 1.7e-4))}
    out["ddpo_vs_nft_reference_coefficient_on_velocity_mse"] = {
        "nft_reference_coefficient": 1e-4, "ddpo_kl_beta": 0.04,
        "ddpo_effective_mean": float(0.04 * kap.mean()), "ddpo_effective_min": float(0.04 * kap.min()),
        "ddpo_effective_max": float(0.04 * kap.max()), "ratio_mean": float(0.04 * kap.mean() / 1e-4)}
    # PPO clip in joint log-ratio units (ratio = exp(mean over N = frames*64 elements), ddpo.py:119)
    out["ppo_clip_joint_logratio_nats"] = {f"{dur}s": {"N": int(25 * dur * 64), "N_times_clip": 25 * dur * 64 * 1e-4,
                                                        "first_pass_guard_N_times_clip_over_2": 25 * dur * 64 * 5e-5}
                                           for dur in (10, 30)}
    out["identity_pg_weight_sq_equals_2kappa_max_abs_err"] = float(np.max(np.abs(w ** 2 - 2 * kap)))
    out["p_any_of_last5_steps_in_J4_draw"] = float(1 - math.comb(45, 4) / math.comb(50, 4))
    out["srswor_variance_factor_(K-J)/(J(K-1))"] = (50 - 4) / (4 * 49)
    # analytic pass counts per update (G = 4 samples, J = 4 timesteps): rollout 50 fwd per sample (guidance 1)
    G_, J_ = 4, 4
    nft = {"rollout_fwd": G_ * 50, "train_fwd": G_ * J_ * 3, "train_bwd": G_ * J_, "optimizer_steps": 1}
    ddp = {"rollout_fwd": G_ * 50, "train_fwd": G_ * J_ * 4, "train_bwd": G_ * J_ * 2, "optimizer_steps": 2}
    for x in (nft, ddp):
        x["fwd_equiv_if_bwd_eq_2fwd"] = x["rollout_fwd"] + x["train_fwd"] + 2 * x["train_bwd"]
        x["training_fwd_equiv_if_bwd_eq_2fwd"] = x["train_fwd"] + 2 * x["train_bwd"]
    out["pass_counts_per_update"] = {"NFT": nft, "DDPO": ddp,
                                     "total_ratio": ddp["fwd_equiv_if_bwd_eq_2fwd"] / nft["fwd_equiv_if_bwd_eq_2fwd"],
                                     "training_ratio": ddp["training_fwd_equiv_if_bwd_eq_2fwd"] / nft["training_fwd_equiv_if_bwd_eq_2fwd"]}
    out["table"] = rows
    return out


# ------------------------------------------------------------------------------------------------ G NFT proximal scale
def section_g(d, meta, gid):
    """Order-of-magnitude estimate of the NFT per-element residual scale m = mean|u - v| from the logged loss.
    At v_theta = v_old: policy = (C/beta) * t * mean(r^2) / m with r = u - v (objective.py:24-34, dp = t*m). If r is
    Gaussian with s.d. s_r independent of t: loss ~= C * sqrt(pi/2) * s_r * mean(t), m = s_r * sqrt(2/pi).
    HYPOTHESIS-level (Gaussian residual, t-independent s_r, old ~= current)."""
    C, beta = 5.0, 1.0
    tbar = float(np.mean([1 - k / 50 for k in range(50)]))
    sel = meta[(meta.arm == "A3") & (meta.lr == 1e-5) & meta.std_compute & (meta.updates >= 160)]
    reps = representatives(sel.run.tolist(), gid, meta)
    L = [float(d[(d.run == r) & (d["update"] <= 20)].loss.median()) for r in reps]
    loss = float(np.median(L))
    s_r = loss / (C * math.sqrt(math.pi / 2) * tbar)
    m = s_r * math.sqrt(2 / math.pi)
    prox = C * beta * tbar / m
    return {"runs": len(reps), "median_loss_updates_1_20": loss, "mean_t": tbar, "s_r_est": s_r, "m_est": m,
            "nft_proximal_coef_at_mean_t": prox, "reference_coef": 1e-4,
            "reference_over_proximal": 1e-4 / prox}


# ------------------------------------------------------------------------------------------------ F screen_rules audit
def section_f(d, meta, gid):
    """Apply train/screen_rules.flags() (unchanged) to real 30-s NFT runs truncated to 160 updates."""
    out = {"note": ("screen_rules.flags(rows[:160], 'A3'); 30-s old-RM logs, so only the rule logic is audited, not the "
                    "10-s thresholds. A1 cannot be audited: the CSV lacks ddpo_reference_transition_kl and "
                    "ddpo_clip_fraction.")}
    sel = meta[(meta.arm == "A3") & (meta.G == 4) & ~meta.run.str.contains(LR_EXCLUDE) & (meta.updates >= 40)]
    sel = sel[sel.run.isin(representatives(sel.run.tolist(), gid, meta))]
    res = {}
    for _, m in sel.iterrows():
        s = d[(d.run == m.run) & (d["update"] <= 160)].sort_values("update")
        rows = s[["update", "R_mean", "gradient_norm", "reference_deviation"]].to_dict("records")
        for r in rows:
            r["saturation_ratio"] = 0.0  # not exported; at G = 4 |a| <= sqrt(3) so standard credit never saturates
        f = SR.flags(rows, "A3")
        res[m.run] = {"lr": m.lr, "rows": len(rows), "flags": f["flags"], "refdev_first20": f.get("refdev_first20"),
                      "refdev_last20": f.get("refdev_last20")}
    tab = {}
    for lr in sorted({v["lr"] for v in res.values()}):
        rr = [v for v in res.values() if v["lr"] == lr]
        tab[f"{lr:g}"] = {"runs": len(rr), "NOT_MOVING": sum("NOT_MOVING" in v["flags"] for v in rr),
                          "UNSTABLE": sum("UNSTABLE" in v["flags"] for v in rr),
                          "rows_used": sorted({v["rows"] for v in rr})}
    out["A3_flags_by_lr"] = tab
    out["per_run"] = res
    # high-lr NFT runs that are not standard config (rubric r1: steps 40, t 8, LoRA r16) - logic illustration only
    ill = {}
    for r in ("codex_rubric_p0_320_r1_A3_s42",):
        s = d[d.run == r].sort_values("update")
        rows = s[["update", "R_mean", "gradient_norm", "reference_deviation"]].to_dict("records")
        for x in rows:
            x["saturation_ratio"] = 0.0
        f = SR.flags(rows, "A3")
        ill[r] = {"config": "configs/rubric_r1.json: lr 1e-4, steps 40, t 8, LoRA r16/a32 (NOT the 10-s config)",
                  "rows": len(rows), "flags": f["flags"], "refdev_first20": f.get("refdev_first20"),
                  "refdev_last20": f.get("refdev_last20")}
    out["illustration_nonstandard_high_lr"] = ill
    return out


# ------------------------------------------------------------------------------------------------ tables
def fmt(x, p=3):
    if x is None:
        return "—"
    if isinstance(x, (list, tuple)):
        return "[" + ", ".join(fmt(v, p) for v in x) + "]"
    if isinstance(x, float):
        return f"{x:.{p}g}"
    return str(x)


def tables(res):
    L = [f"# REAL_CHECK tables (auto-generated by real_check.py; {LABEL})", "",
         "Descriptive only; different runs are not rankings. CIs: percentile bootstrap, seed 20261215, B = 10000.", ""]
    A = res["A"]
    L += [f"Trajectory groups in the CSV: {res['n_trajectory_groups']} (forks / same-seed reruns collapsed; see dedup_note).", ""]
    L += ["## A. Gradient norm (updates 1-160)", "",
          f"Candidates {A['dedup']['candidates']} runs -> {A['dedup']['independent_trajectories']} independent trajectories.", "", "| group | runs | geo-mean of run-median gn | median p90/p50 | median sd(log10 gn) | max gn | max frac gn>1 |",
          "|---|---|---|---|---|---|---|"]
    for k, v in A["groups"].items():
        L.append(f"| {k} | {v['runs']} | {fmt(v['gmean_median_gn'])} | {fmt(v['median_p90_over_p50'])} | "
                 f"{fmt(v['median_sd_log10'])} | {fmt(v['max_gn'])} | {fmt(v['frac_gt_1_max'])} |")
    L += ["", "| ratio (geo-mean) | value | 95% CI | n runs |", "|---|---|---|---|"]
    for k, v in A["ratios_gmean"].items():
        L.append(f"| {k} | {fmt(v['ratio'])} | {fmt(v['ci95'])} | {v['n_x']} / {v['n_y']} |")
    L += ["", "| tail shape | DDPO mean | NFT A3 1e-5 mean | DDPO/NFT [95% CI] |", "|---|---|---|---|"]
    for k, v in A["tail_shape"].items():
        L.append(f"| {k} | {fmt(v['DDPO_mean'])} | {fmt(v['NFT_A3_mean'])} | {fmt(v['DDPO_over_NFT']['ratio'])} {fmt(v['DDPO_over_NFT']['ci95'])} |")
    L += ["", "| formal pair (lr 1e-5, same seed/lane) | NFT/DDPO median gn | 95% CI (block bootstrap) |", "|---|---|---|"]
    for k, v in A["formal_pairs_lr1e-5"].items():
        L.append(f"| {k} | {fmt(v['NFT_over_DDPO']['ratio'])} | {fmt(v['NFT_over_DDPO']['ci95'])} |")
    B = res["B"]
    L += ["", "## B. Update seconds and peak VRAM by GPU type", "", "| arm / GPU | runs | mean of run-median s | min-max | VRAM mean / max GiB |",
          "|---|---|---|---|---|"]
    for k, v in B["by_arm_gpu"].items():
        L.append(f"| {k} | {v['runs']} | {fmt(v['mean_of_run_median_s'], 4)} | {fmt(v['min'], 4)}-{fmt(v['max'], 4)} | "
                 f"{fmt(v['vram_mean_gib'], 4)} / {fmt(v['vram_max_gib'], 4)} |")
    L += ["", "| ratio | value | 95% CI |", "|---|---|---|"]
    for k, v in B["ratios"].items():
        if isinstance(v, dict):
            L.append(f"| {k} | {fmt(v['ratio'], 4)} | {fmt(v['ci95'], 4)} |")
        else:
            L.append(f"| {k} | {fmt(v, 4)} s | — |")
    L += ["", "| 30-s budget arithmetic | s/update | min per 160 upd | min per 640 upd |", "|---|---|---|---|"]
    for k, v in B["budget_30s"].items():
        if isinstance(v, dict):
            L.append(f"| {k} | {fmt(v['s_per_update'], 4)} | {fmt(v['min_160_updates'], 4)} | {fmt(v['min_640_updates'], 4)} |")
        else:
            L.append(f"| {k} | {fmt(v, 4)} rollouts | — | — |")
    L += ["", "| formal triplet | GPU | DDPO s | NFT s | DDPO/NFT s [95% CI] | DDPO/NFT VRAM |", "|---|---|---|---|---|---|"]
    for k, v in B["formal_triplets"].items():
        L.append(f"| {k} | {v['gpu']} | {fmt(v['DDPO_s'], 4)} | {fmt(v['NFT_s'], 4)} | "
                 f"{fmt(v['DDPO_over_NFT_seconds']['ratio'], 4)} {fmt(v['DDPO_over_NFT_seconds']['ci95'], 4)} | {fmt(v['DDPO_over_NFT_vram'], 4)} |")
    L += ["", "Runs dropped from timing (fewer than 20 own rows after removing a copied prefix): " +
          ", ".join(B["dropped_copied_or_short"])]
    L += ["", "Unlabelled runs (excluded from same-GPU ratios): " +
          "; ".join(f"{k} {fmt(v['median_s'], 4)} s" for k, v in B["unlabelled_runs"].items())]
    C = res["C"]
    L += ["", "## C. Cost model from the NFT t-scan", "", "| GPU | points (t, s) | slope s/t | intercept s | training share at t=4 | "
          "DDPO-NFT s | implied F | implied B | B/F | predicted DDPO s (B=2F) | observed DDPO s |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, v in C.items():
        if not isinstance(v, dict) or "slope_s_per_t" not in v:
            continue
        L.append(f"| {k} | {fmt(v['points'], 4)} | {fmt(v['slope_s_per_t'])} | {fmt(v['intercept_s'], 4)} | {fmt(v['training_share_at_t4'])} | "
                 f"{fmt(v['DDPO_minus_NFT_s'])} | {fmt(v['implied_F_s'])} | {fmt(v['implied_B_s'])} | {fmt(v['implied_B_over_F'])} | "
                 f"{fmt(v['predicted_DDPO_s_if_B_eq_2F'], 4)} | {fmt(v['DDPO_s'], 4)} |")
    L += ["", "| G scan | seconds ratio | G ratio |", "|---|---|---|"]
    for k, v in C["G_scan"].items():
        L.append(f"| {k} | {fmt(v['seconds_ratio'])} | {fmt(v['G_ratio'])} |")
    D = res["D"]
    L += ["", "## D. Reference deviation vs lr (A3, standard config)", "",
          "| lr | runs | max upd | floor | dev@20 | dev@40 | dev@80 | dev@160 | excess@160 | n@160 |", "|---|---|---|---|---|---|---|---|---|---|"]
    for k, v in D["A3_by_lr"].items():
        L.append(f"| {k} | {v['runs']} | {v['max_updates']} | {fmt(v['floor_median'])} | {fmt(v['dev_20_median'])} | {fmt(v['dev_40_median'])} | "
                 f"{fmt(v['dev_80_median'])} | {fmt(v['dev_160_median'])} | {fmt(v['excess_160_median'])} | {v['n_160']} |")
    if "A3_lr1e-5_excess160_mean_ci" in D:
        L.append("")
        L.append(f"A3 lr 1e-5 excess@160 mean [95% CI over runs]: {fmt(D['A3_lr1e-5_excess160_mean_ci'])}")
    L += ["", "| screen_H run | GPU | mean dev 2-20 | mean dev 21-40 |", "|---|---|---|---|"]
    for k, v in D["screen_H_reference_coefficient"].items():
        L.append(f"| {k} | {v['gpu']} | {fmt(v['dev_mean_2_20'])} | {fmt(v['dev_mean_21_40'])} |")
    L += ["", "| DDPO run | lr | mean loss 1-160 | mean loss / 0.04 (NOT KL) |", "|---|---|---|---|"]
    for k, v in D["DDPO_loss_proxy"].items():
        L.append(f"| {k} | {v['lr']:g} | {fmt(v['mean_loss_1_160'])} | {fmt(v['mean_loss_over_0.04'])} |")
    E = res["E"]
    L += ["", "## E. Flow-SDE constants (K = 50, a = 0.7)", "",
          f"- kappa (per-element KL per unit velocity MSE): mean over k {fmt(E['kappa_mean_uniform_k'])}, median {fmt(E['kappa_median'])}, "
          f"min {fmt(E['kappa_min'])}, max {fmt(E['kappa_max'])}; last 5 steps carry {fmt(E['share_of_kappa_mass_last5_steps'])} of the kappa mass.",
          f"- DDPO policy-gradient weight |dlog pi/dv| per unit noise: min {fmt(E['pg_weight_min'])}, max {fmt(E['pg_weight_max'])} "
          f"(max/min {fmt(E['pg_weight_max_over_min'])}), rms {fmt(E['pg_weight_rms'])}; last 5 steps carry "
          f"{fmt(E['share_of_pg_weight_sq_last5_steps'])} of the squared weight.",
          f"- NFT signal weight 2t/m: mean t {fmt(E['nft_weight_mean_t'])}, rms t {fmt(E['nft_weight_rms_t'])} (bounded).",
          "- KL thresholds in velocity-MSE units (uniform-D assumption): " +
          ", ".join(f"{k} -> {fmt(v)}" for k, v in E["kl_threshold_in_velocity_mse_units_uniform_D"].items()),
          "- Reference coefficient on velocity MSE: NFT 1e-4; DDPO 0.04*kappa = " +
          f"{fmt(E['ddpo_vs_nft_reference_coefficient_on_velocity_mse']['ddpo_effective_mean'])} on average "
          f"({fmt(E['ddpo_vs_nft_reference_coefficient_on_velocity_mse']['ddpo_effective_min'])}-"
          f"{fmt(E['ddpo_vs_nft_reference_coefficient_on_velocity_mse']['ddpo_effective_max'])}), ratio {fmt(E['ddpo_vs_nft_reference_coefficient_on_velocity_mse']['ratio_mean'])}x",
          "- PPO clip 1e-4 on the per-element mean log-ratio = joint log-ratio bound N*1e-4: " +
          ", ".join(f"{k}: N={v['N']}, {fmt(v['N_times_clip'])} nats" for k, v in E["ppo_clip_joint_logratio_nats"].items())]
    L += [f"- |dlog pi/dv|^2 = 2*kappa identity, max abs error {fmt(E['identity_pg_weight_sq_equals_2kappa_max_abs_err'])}; "
          f"P(a J = 4 draw contains one of the last 5 steps) = {fmt(E['p_any_of_last5_steps_in_J4_draw'])}"]
    pc = E["pass_counts_per_update"]
    L += [f"- SRSWOR variance factor (K-J)/(J(K-1)) = {fmt(E['srswor_variance_factor_(K-J)/(J(K-1))'])}",
          f"- pass counts per update: NFT {pc['NFT']}; DDPO {pc['DDPO']}; fwd-equivalent ratio (bwd = 2 fwd) total "
          f"{fmt(pc['total_ratio'], 4)}, training only {fmt(pc['training_ratio'], 4)}"]
    Gs = res["G"]
    L += ["", "## G. NFT proximal scale (order of magnitude, HYPOTHESIS-level)", "",
          f"- median loss (A3 lr 1e-5, updates 1-20, {Gs['runs']} trajectories) {fmt(Gs['median_loss_updates_1_20'])}; mean t {fmt(Gs['mean_t'])}; "
          f"s_r ~ {fmt(Gs['s_r_est'])}, m ~ {fmt(Gs['m_est'])}; proximal coefficient C*beta*t/m ~ {fmt(Gs['nft_proximal_coef_at_mean_t'])}; "
          f"reference 1e-4 / proximal ~ {fmt(Gs['reference_over_proximal'])}"]
    L += ["", "| group | per-coordinate RMS gradient | / Adam eps |", "|---|---|---|"]
    for k, v in res["A"]["groups"].items():
        L.append(f"| {k} | {fmt(v['per_coord_rms'])} | {fmt(v['per_coord_rms_over_adam_eps'])} |")
    F = res["F"]
    L += ["", "## F. screen_rules.flags on real A3 runs (first 160 updates)", "", "| lr | runs | NOT_MOVING | UNSTABLE | rows used |", "|---|---|---|---|---|"]
    for k, v in F["A3_flags_by_lr"].items():
        L.append(f"| {k} | {v['runs']} | {v['NOT_MOVING']} | {v['UNSTABLE']} | {v['rows_used']} |")
    for k, v in F["illustration_nonstandard_high_lr"].items():
        L.append(f"\nIllustration (non-standard config) {k}: rows {v['rows']}, flags {v['flags']}, "
                 f"refdev first20 {fmt(v['refdev_first20'])}, last20 {fmt(v['refdev_last20'])}")
    return "\n".join(L) + "\n"


def main():
    rng = np.random.default_rng(SEED)
    d = pd.read_csv(DATA)
    meta = meta_table(d)
    gid = trajectory_groups(d)
    OWN.update(own_rows(d, gid))
    res = {"label": LABEL, "seed": SEED, "n_boot": NBOOT,
           "inputs": {"trainlog_noids.csv": sha256(DATA),
                      "real_estimators_analysis.py": sha256(os.path.join(EST, "real_estimators_analysis.py")),
                      "screen_rules.py": sha256(os.path.join(TRAIN, "screen_rules.py"))},
           "rows": int(len(d)), "runs": int(d.run.nunique())}
    res["dedup_note"] = ("forks copy the parent's log and same-seed reruns repeat it; gradient / deviation statistics use "
                         "one run per trajectory group, timing uses only each run's own (non-copied) rows")
    res["n_trajectory_groups"] = len(set(gid.values()))
    res["A"] = section_a(d, meta, rng, gid)
    res["B"] = section_b(d, meta, rng)
    res["C"] = section_c(d, rng)
    res["D"] = section_d(d, meta, rng, gid)
    res["E"] = section_e()
    res["F"] = section_f(d, meta, gid)
    res["G"] = section_g(d, meta, gid)
    with open(os.path.join(HERE, "real_check_results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, default=float)
    with open(os.path.join(HERE, "REAL_CHECK_tables.md"), "w", encoding="utf-8") as f:
        f.write(tables(res))
    print("wrote real_check_results.json and REAL_CHECK_tables.md")


if __name__ == "__main__":
    main()
