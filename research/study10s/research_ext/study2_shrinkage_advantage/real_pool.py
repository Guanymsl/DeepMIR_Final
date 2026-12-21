"""Study 2 (and Study 1 / 4 via pool_groups): real 10-s base-model pools, 20 prompts x 16 clips (RTX 5070 Ti).

PRIVATE input: ../../results_private/A0_pool_eval/per_clip.csv (has example ids).  Ids are used only to group
clips and to apply the instrumental filter (../../data_private/instrumental/study10s_instrumental_splits_v1.json,
field kept_from_v1_panel); every output uses anonymous prompt indices.  No ids or captions are written.

Analysis (exact: every size-G subset of each prompt's 16 clips is enumerated, so there is no subsampling noise):
  * descriptive hierarchy: within / between variance, ICC, observed H, limma prior (d = 15), shape (E a^4 at G = 16);
  * advantage error of every estimator vs (i) the inclusive 16-clip oracle (as requested; optimistic because the
    group is part of the oracle) and (ii) the held-out oracle built from the other 16 - G clips (G <= 8; unbiased
    but noisy).  Closed-form predictions for mean-centring are printed next to the data (RECORD section 8);
  * pooled / EB hyper-parameters: leave-one-prompt-out (LOPO) from the other prompts' 16-clip variances;
  * prompt-cluster bootstrap (2,000 resamples) for 95 % intervals.
Main table: instrumental prompts, reward = old-RM mean on 10-s clips.  Sensitivity: all 20 prompts; other metrics.
Output: results/real_pool.json.   Run: python real_pool.py   (about 1 min)
"""
import itertools
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

import advlib as L

HERE = Path(__file__).resolve().parent
B10 = HERE.parents[1]
PER_CLIP = B10 / "results_private" / "A0_pool_eval" / "per_clip.csv"
SPLITS = B10 / "data_private" / "instrumental" / "study10s_instrumental_splits_v1.json"
OUT = HERE / "results"
MAIN_METRIC = "gen10_oldRM_mean"
SENS_METRICS = ["ab_PQ", "ab_CE", "clap_hw3_music_audioset", "muq_mulan"]
D0_30S = 16.4    # REAL_DATA_ESTIMATORS.md section 3 (old RM, 30-s, local limma fit)


def pool_groups(metric=MAIN_METRIC, instrumental_only=True):
    """[P, 16] reward matrix (rows = anonymous prompts in a fixed order), ids discarded before returning."""
    d = pd.read_csv(PER_CLIP)
    keep = set(json.load(open(SPLITS, encoding="utf8"))["kept_from_v1_panel"])
    ids = sorted(d["example_id"].unique())                    # fixed order; never exported
    rows = []
    for pid in ids:
        if instrumental_only and pid not in keep:
            continue
        g = d[d["example_id"] == pid].sort_values("k")
        rows.append(g[metric].to_numpy(float))
    M = np.vstack(rows)
    assert M.shape[1] == 16 and np.isfinite(M).all()
    return M


def describe(M):
    P, n = M.shape
    s2 = M.var(1, ddof=1)
    within = float(s2.mean())
    between = float(M.mean(1).var(ddof=1) - within / n)
    d0, s0sq = L.limma_fit(s2, n - 1)
    sd = np.sqrt(s2)
    a = (M - M.mean(1, keepdims=True)) / M.std(1, keepdims=True)
    return {"P": P, "within_var": within, "between_var": between, "icc": between / (between + within),
            "H_observed_from_s": float(sd.mean() ** 2 / s2.mean()), "limma_d0": d0, "limma_s0sq": s0sq,
            "H_limma": L.H_of_d0(d0), "cv_sigma_obs": float(sd.std(ddof=1) / sd.mean()),
            "E_a4_G16": float((a ** 4).mean()), "E_a4_gauss_beta_law": L.current_E_a4(n),
            "skew_pooled_std_resid": float((a ** 3).mean()), "min_sd": float(sd.min()), "max_sd": float(sd.max())}


def subsets(n, G):
    return np.array(list(itertools.combinations(range(n), G)), dtype=int)


def predictions_mean(G, n=16):
    """Closed forms for mean-centring (any i.i.d. noise): rho2 vs held-out and vs inclusive oracle."""
    out = {"heldout": (G - 1) / G / (1 + 1 / (n - G)) if G < n else None, "inclusive": (G - 1) / G * n / (n - 1)}
    return out


def prompt_sums(A, O):
    """Sufficient statistics of adv_metrics for one prompt (so prompts can be bootstrapped)."""
    x, y = A.ravel(), O.ravel()
    d = x - y
    return np.array([(x * y).sum(), (x * x).sum(), (y * y).sum(), (np.sign(x) == np.sign(y)).sum(), d.sum(),
                     (d * d).sum(), x.size])


def metrics_from_sums(S):
    xy, xx, yy, sg, dsum, d2, n = S
    return {"rho2": xy * xy / (xx * yy), "raw_mse": d2 / yy, "sign_acc": sg / n, "bias": dsum / n,
            "second_moment": xx / n}


def analyse(M, Gs=(2, 4, 8, 16), n_boot=2000, seed=0):
    P, n = M.shape
    s2_all = M.var(1, ddof=1)
    out = {}
    rng = np.random.default_rng(seed)
    boot_idx = rng.integers(0, P, size=(n_boot, P))
    for G in Gs:
        idx = subsets(n, G)
        sums = {}      # (oracle, target, estimator) -> [P, 7]
        for p in range(P):
            others = np.delete(np.arange(P), p)
            s2p = float(s2_all[others].mean())
            d0p, s0p = L.limma_fit(s2_all[others], n - 1)
            R = M[p][idx]                                      # [nsub, G]
            est = L.estimator_suite(R, s2_prior=s2p)
            est["eb_limma_lopo"] = L.eb_shrunk(R, s0p, d0p) if np.isfinite(d0p) else L.pooled(R, s0p)
            est["eb_d0_30s"] = L.eb_shrunk(R, s2p, D0_30S)
            oracles = {"inclusive": (np.full((len(idx), 1), M[p].mean()), np.full((len(idx), 1), M[p].std(ddof=1)))}
            if G <= n // 2:
                comp = np.array([np.setdiff1d(np.arange(n), row) for row in idx])
                Mc = M[p][comp]
                oracles["heldout"] = (Mc.mean(1, keepdims=True), Mc.std(1, ddof=1, keepdims=True))
            for on, (mu, sd) in oracles.items():
                Aor = R - mu
                for tn, O in (("A", Aor), ("Z", Aor / sd)):
                    for k, Ah in est.items():
                        sums.setdefault((on, tn, k), np.zeros((P, 7)))[p] = prompt_sums(Ah, O)
        res = {}
        for (on, tn, k), S in sums.items():
            point = metrics_from_sums(S.sum(0))
            bs = np.array([[metrics_from_sums(S[b].sum(0))[m] for m in ("rho2", "sign_acc")] for b in boot_idx])
            point["rho2_ci95"] = [float(np.quantile(bs[:, 0], 0.025)), float(np.quantile(bs[:, 0], 0.975))]
            point["sign_acc_ci95"] = [float(np.quantile(bs[:, 1], 0.025)), float(np.quantile(bs[:, 1], 0.975))]
            # paired ratio to mean-centring (same subsets, same oracle): efficiency proxy
            Sm = sums[(on, tn, "mean")]
            ratio = point["rho2"] / metrics_from_sums(Sm.sum(0))["rho2"]
            rb = np.array([metrics_from_sums(S[b].sum(0))["rho2"] / metrics_from_sums(Sm[b].sum(0))["rho2"] for b in boot_idx])
            point["rho2_ratio_vs_mean"] = float(ratio)
            point["rho2_ratio_vs_mean_ci95"] = [float(np.quantile(rb, 0.025)), float(np.quantile(rb, 0.975))]
            res.setdefault(on, {}).setdefault(tn, {})[k] = {m: float(v) if not isinstance(v, list) else v for m, v in point.items()}
        out[G] = {"n_subsets_per_prompt": int(len(idx)), "prediction_mean_rho2_A": predictions_mean(G, n), "results": res}
    return out


def main():
    t0 = time.time()
    OUT.mkdir(exist_ok=True)
    report = {"script": "real_pool.py", "label": "REAL-DATA, old RM on 10-s clips, base model (A0) pools, RTX 5070 Ti",
              "main": {}, "sensitivity_all20": {}, "sensitivity_metrics": {}}
    M = pool_groups(MAIN_METRIC, True)
    report["main"] = {"metric": MAIN_METRIC, "describe": describe(M), "subsample": analyse(M)}
    print("main done", round(time.time() - t0, 1), flush=True)
    M20 = pool_groups(MAIN_METRIC, False)
    report["sensitivity_all20"] = {"metric": MAIN_METRIC, "describe": describe(M20), "subsample": analyse(M20, Gs=(2, 4, 8))}
    print("all20 done", round(time.time() - t0, 1), flush=True)
    for met in SENS_METRICS:
        Mm = pool_groups(met, True)
        report["sensitivity_metrics"][met] = {"describe": describe(Mm), "subsample": analyse(Mm, Gs=(4, 8), n_boot=500)}
        print(met, "done", round(time.time() - t0, 1), flush=True)
    report["seconds"] = time.time() - t0
    with open(OUT / "real_pool.json", "w", encoding="utf8") as f:
        json.dump(report, f, indent=1, default=L.json_default)


if __name__ == "__main__":
    main()
