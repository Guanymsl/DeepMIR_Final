"""Minimum detectable effect (MDE) on the training-reward slope for a paired-seed estimator comparison.
Inputs: stability_results.json (per-run R slopes, old-RM 30-s).  Output: power_check.json.  Descriptive."""
import json, os
import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(HERE, "stability_results.json"), encoding="utf8"))
pr = pd.DataFrame(d["per_run"])
long = pr[(pr.updates >= 640) & (pr.lr == 1e-5)]
res = {"label": d["label"]}
a3 = long[long.arm == "A3"]
res["A3_long_runs"] = int(len(a3))
res["A3_R_slope_mean"] = float(a3.R_slope_per100.mean())
res["A3_R_slope_between_run_sd"] = float(a3.R_slope_per100.std(ddof=1))
res["A3_R_slope_within_run_hac_se_median"] = float(a3.R_slope_per100_se.median())
# paired same-seed differences between two NFT arms that share seed + campaign (A6 - A3): the closest available
# proxy for the seed-pairing noise of a two-arm comparison
diffs = []
for _, r in long[long.arm == "A6"].iterrows():
    sd = r.run.split("_s")[-1].split("_")[0]
    mate = long[(long.arm == "A3") & long.run.str.contains(f"_s{sd}_") & (long.run.str.split("_").str[0] == r.run.split("_")[0])]
    if len(mate) == 1:
        diffs.append(r.R_slope_per100 - mate.iloc[0].R_slope_per100)
diffs = np.array(diffs)
res["paired_pairs"] = int(len(diffs))
res["paired_diff_sd"] = float(diffs.std(ddof=1))
# lower bound on the noise of a pair of runs with identical arms: 2 x within-run HAC variance
res["noise_floor_sd_from_hac"] = float(np.sqrt(2) * res["A3_R_slope_within_run_hac_se_median"])
mde = {}
for n in (4, 8, 12, 20, 40):
    q = stats.t.ppf(0.975, n - 1) + stats.t.ppf(0.80, n - 1)
    mde[n] = {"mde_abs_paired_sd": float(q * res["paired_diff_sd"] / np.sqrt(n)),
              "mde_rel_to_A3_slope_paired_sd": float(q * res["paired_diff_sd"] / np.sqrt(n) / res["A3_R_slope_mean"]),
              "mde_abs_hac_floor": float(q * res["noise_floor_sd_from_hac"] / np.sqrt(n)),
              "mde_rel_hac_floor": float(q * res["noise_floor_sd_from_hac"] / np.sqrt(n) / res["A3_R_slope_mean"])}
res["mde_two_sided_alpha05_power80"] = mde
json.dump(res, open(os.path.join(HERE, "power_check.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
