"""Phase 2 Q1 step 0: how well is the measured DDPO / NFT velocity-drift gap known?

Data: real/data/b3_items.csv (fixed Base bank, identical in every cell: 4 prompts x 4 clips x 4 timesteps = 64 values
per checkpoint; same cohort hash). The bank metric Y = mean of the 64 values. All runs are scored on the same items,
so every bootstrap below is paired across runs.
Bootstraps (B = 20000, seed 0):
  items    resample the 16 (prompt, clip) items, each carrying its 4 timestep values
  cluster  two-stage: resample the 4 prompts, then the 4 clips inside each drawn prompt
  seeds    additionally resample runs (NFT seeds and DDPO seeds) with replacement -- run-to-run variation
Gap definitions:
  same-seed pairs   NFT_s / DDPO_s for s = 42 (NFT R03 vs DDPO formal), 43, 44
  brief convention  NFT_s / mean(DDPO s42 formal, DDPO s43)  (the .00315 denominator)
  +R04              NFT_s / mean(DDPO s42 formal, s43, s42 R04)
  all beta .04      NFT_s / mean(5 DDPO seeds s42 formal, s43-s46);  and with R04 added (6 runs)
  run level         mean(3 NFT seeds) / mean(5 DDPO seeds), and the geometric mean of same-seed ratios
"""
from __future__ import annotations

import csv
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from math_analysis.common import save  # noqa: E402

DATA = Path(__file__).resolve().parent / "real" / "data"
CEILING = 4.457
CELLS = {"nft42": "P2_B3_BANK_nft_s42_R03", "nft43": "P2_B3_BANK_nft_s43", "nft44": "P2_B3_BANK_nft_s44",
         "ddpo42": "P2_B3_DDPO_s42_formal", "ddpo42R04": "P2_B3_DDPO_s42_R04", "ddpo43": "P2_B3_DDPO_s43_u600",
         "ddpo44": "P2_B3_DDPO_s44_u600", "ddpo45": "P2_B3_DDPO_s45_b04", "ddpo46": "P2_B3_DDPO_s46_b04"}


def load(round_=200):
    vals = defaultdict(dict)
    for r in csv.DictReader(open(DATA / "b3_items.csv", encoding="utf-8")):
        if r["inputs"] != "bank" or int(r["round"]) != round_:
            continue
        vals[r["cell"]][(r["prompt"], int(r["clip"]), int(r["j"]))] = float(r["mse_sde"])
    keys = sorted(next(iter(vals.values())).keys())
    prompts = sorted({k[0] for k in keys}); clips = sorted({k[1] for k in keys}); js = sorted({k[2] for k in keys})
    X = {}
    for name, cell in CELLS.items():
        arr = np.array([[[vals[cell][(p, c, j)] for j in js] for c in clips] for p in prompts])  # P x C x J
        X[name] = arr
    return X, prompts, clips, js


def stats(name_fn, X, idx_fn, B, rng):
    """Bootstrap distribution of a statistic; idx_fn(rng) returns (prompt_idx, clip_idx) arrays of shape P x C."""
    out = []
    for _ in range(B):
        pi, ci = idx_fn(rng)
        Y = {k: float(v[pi[:, :, None], ci[:, :, None], np.arange(v.shape[2])[None, None, :]].mean()) for k, v in X.items()}
        out.append(name_fn(Y))
    return np.array(out)


def gaps(Y):
    d2 = (Y["ddpo42"] + Y["ddpo43"]) / 2
    d3 = (Y["ddpo42"] + Y["ddpo43"] + Y["ddpo42R04"]) / 3
    d5 = np.mean([Y[k] for k in ("ddpo42", "ddpo43", "ddpo44", "ddpo45", "ddpo46")])
    d6 = np.mean([Y[k] for k in ("ddpo42", "ddpo43", "ddpo44", "ddpo45", "ddpo46", "ddpo42R04")])
    n3 = np.mean([Y["nft42"], Y["nft43"], Y["nft44"]])
    g = {}
    for s in ("42", "43", "44"):
        g[f"same_seed_s{s}"] = Y[f"nft{s}"] / Y[f"ddpo{s}"]
        g[f"brief_s{s}"] = Y[f"nft{s}"] / d2
        g[f"withR04_s{s}"] = Y[f"nft{s}"] / d3
        g[f"all5_s{s}"] = Y[f"nft{s}"] / d5
        g[f"all6_s{s}"] = Y[f"nft{s}"] / d6
    g["run_level_mean3_over_mean5"] = n3 / d5
    g["run_level_mean3_over_mean6"] = n3 / d6
    g["geo_mean_same_seed"] = math.exp(np.mean([math.log(Y[f"nft{s}"] / Y[f"ddpo{s}"]) for s in ("42", "43", "44")]))
    g["R04_over_formal_s42"] = Y["ddpo42R04"] / Y["ddpo42"]
    return g


def welch_log_t(nft_vals, ddpo_vals, level=0.95):
    """Ratio of geometric means NFT / DDPO with a Welch t interval on the log scale (seeds as the unit)."""
    from scipy import stats as st
    a, b = np.log(nft_vals), np.log(ddpo_vals)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    diff = a.mean() - b.mean()
    q = st.t.ppf(0.5 + level / 2, df)
    return {"ratio_geo_means": math.exp(diff), "ci95": [math.exp(diff - q * se), math.exp(diff + q * se)],
            "df": float(df), "log_sd_nft": float(a.std(ddof=1)), "log_sd_ddpo": float(b.std(ddof=1)),
            "p_one_sided_below_ceiling": float(st.t.cdf((math.log(CEILING) - diff) / se, df)),
            "n_nft": len(a), "n_ddpo": len(b)}


def main(quick=False):
    t0 = time.time()
    B = 2000 if quick else 20000
    X, prompts, clips, js = load()
    P, C = len(prompts), len(clips)
    rng = np.random.default_rng(0)
    point = gaps({k: float(v.mean()) for k, v in X.items()})

    def items_idx(r):
        flat = r.integers(0, P * C, size=P * C)
        return (flat // C).reshape(P, C), (flat % C).reshape(P, C)

    def cluster_idx(r):
        pi = r.integers(0, P, size=P)
        ci = r.integers(0, C, size=(P, C))
        return np.repeat(pi[:, None], C, 1), ci

    res = {"bank": {"prompts": P, "clips": C, "timesteps": len(js), "values_per_checkpoint": P * C * len(js),
                    "paired": "identical bank (same cohort hash) in all 9 cells"},
           "point": point, "per_run_Y": {}, "items": {}, "cluster": {}}
    for scheme, fn in (("items", items_idx), ("cluster", cluster_idx)):
        keys = list(point)
        draws = {k: [] for k in keys}
        yd = {k: [] for k in X}
        for _ in range(B):
            pi, ci = fn(rng)
            Y = {k: float(v[pi[:, :, None], ci[:, :, None], np.arange(v.shape[2])[None, None, :]].mean()) for k, v in X.items()}
            g = gaps(Y)
            for k in keys:
                draws[k].append(g[k])
            for k in X:
                yd[k].append(Y[k])
        res[scheme] = {k: {"ci95": [float(np.quantile(v, .025)), float(np.quantile(v, .975))],
                           "p_below_ceiling": float(np.mean(np.array(v) < CEILING))} for k, v in draws.items()}
        res["per_run_Y"][scheme] = {k: {"Y": float(X[k].mean()), "ci95": [float(np.quantile(v, .025)), float(np.quantile(v, .975))],
                                        "rel_halfwidth": float((np.quantile(v, .975) - np.quantile(v, .025)) / 2 / X[k].mean())}
                                    for k, v in yd.items()}
    # run-level (seed) bootstrap: resample NFT seeds (3) and DDPO seeds (5) + cluster items
    nft = ["nft42", "nft43", "nft44"]; dd = ["ddpo42", "ddpo43", "ddpo44", "ddpo45", "ddpo46"]
    out = []
    out6 = []
    for _ in range(B):
        pi, ci = cluster_idx(rng)
        Y = {k: float(v[pi[:, :, None], ci[:, :, None], np.arange(v.shape[2])[None, None, :]].mean()) for k, v in X.items()}
        ns = rng.choice(nft, 3); ds = rng.choice(dd, 5); ds6 = rng.choice(dd + ["ddpo42R04"], 6)
        out.append(np.mean([Y[k] for k in ns]) / np.mean([Y[k] for k in ds]))
        out6.append(np.mean([Y[k] for k in ns]) / np.mean([Y[k] for k in ds6]))
    res["seeds_plus_cluster"] = {
        "mean3_over_mean5": {"point": point["run_level_mean3_over_mean5"], "ci95": [float(np.quantile(out, .025)), float(np.quantile(out, .975))],
                             "p_below_ceiling": float(np.mean(np.array(out) < CEILING))},
        "SENSITIVITY_ONLY_mean3_over_mean6_withR04": {
            "point": point["run_level_mean3_over_mean6"], "ci95": [float(np.quantile(out6, .025)), float(np.quantile(out6, .975))],
            "note": "R04 is a same-seed replicate of DDPO s42 with a B3 linearity FAIL (.107); excluded by the "
                    "NUMERICAL_AUDIT rule, not an independent seed; sensitivity row only"},
        "note": "3 NFT seeds give only 10 distinct resamples; this percentile interval understates between-seed "
                "variance. The primary run-level interval is welch_log_t."}
    res["welch_log_t"] = welch_log_t([float(X[k].mean()) for k in nft], [float(X[k].mean()) for k in dd])
    # robustness: item-level heavy tails (R04 is dominated by a few items)
    rob = {}
    for k, v in X.items():
        item = v.mean(axis=2).reshape(-1)          # 16 item means
        flat = v.reshape(-1)
        srt = np.sort(flat)
        rob[k] = {"mean": float(flat.mean()), "median_items": float(np.median(item)),
                  "trimmed_mean_10pct": float(srt[int(.1 * len(srt)):int(.9 * len(srt))].mean()),
                  "top_value_share": float(srt[-1] / flat.sum())}
    res["robust_Y"] = rob
    res["robust_gaps"] = {stat: {"same_seed_s42": rob["nft42"][stat] / rob["ddpo42"][stat],
                                 "same_seed_s43": rob["nft43"][stat] / rob["ddpo43"][stat],
                                 "same_seed_s44": rob["nft44"][stat] / rob["ddpo44"][stat],
                                 "R04_over_formal": rob["ddpo42R04"][stat] / rob["ddpo42"][stat]}
                          for stat in ("median_items", "trimmed_mean_10pct")}
    # NFT s42 replicate sensitivity (no bank value exists for the formal s42 run): bound from the checkpoint geometry
    res["nft_s42_replicate_note"] = ("Only R03 has a bank value. The formal s42 run and R03 share seed and data order; "
                                     "their r200 displacements have cosine .906 and distances 8.466 vs 8.364 "
                                     "(drift_geometry_slim.json). Scaling Y with the coherent part d^2 - d_n^2 (Q1 L4) "
                                     "gives Y_formal / Y_R03 = 1.03; the log values of 4 same-seed replicates spread +-14%.")
    res["label"] = ("REAL (paired bootstrap over the fixed bank; descriptive). Seed-level resampling with 3 NFT seeds "
                    "understates between-seed variance; the primary run-level interval is the log-scale Welch t interval. "
                    "R04 is excluded by the NUMERICAL_AUDIT rule (same-seed replicate, B3 linearity FAIL) and appears only "
                    "as a sensitivity row. Prompt-level resampling with P = 4 is coarse.")
    save("q1_gap_uncertainty", res, t0)
    return res


if __name__ == "__main__":
    import sys, json
    r = main(quick="--quick" in sys.argv)
    for k in ("same_seed_s42", "same_seed_s43", "same_seed_s44", "brief_s42", "brief_s43", "brief_s44", "withR04_s42",
              "withR04_s44", "all5_s42", "all5_s43", "all5_s44", "run_level_mean3_over_mean5", "geo_mean_same_seed",
              "R04_over_formal_s42"):
        print(f"{k:28s} {r['point'][k]:7.2f}  items {r['items'][k]['ci95'][0]:6.2f}-{r['items'][k]['ci95'][1]:6.2f}"
              f"  cluster {r['cluster'][k]['ci95'][0]:6.2f}-{r['cluster'][k]['ci95'][1]:6.2f}  P(<4.46) {r['cluster'][k]['p_below_ceiling']:.3f}")
    print(json.dumps(r["seeds_plus_cluster"], indent=1))
    for k, v in r["per_run_Y"]["cluster"].items():
        print(k, round(v["Y"], 5), [round(x, 5) for x in v["ci95"]], round(v["rel_halfwidth"], 2))
