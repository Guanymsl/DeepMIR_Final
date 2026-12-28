"""V2 of T3_TEMPORAL_PREREG §3 (REAL; CPU): 30-second Spearman between the output-level proxy profile difference
d_A6(t) - d_A3(t) (output_dev_proxy.py on the measurement-job panels) and the fixed-state profile difference
D_t(A6) - D_t(A3) of the same-seed controls; also the Spearman of the two A6 profiles.  Pass rule (registered in §3 before
the run): >= 0.5 in both seeds.  This file reproduces the 21:07 computation that wrote results/proxy_valid_V2.json
(saved and hashed afterwards, per independent review m10).
usage: python proxy_validity_v2.py RESULTS_DIR FIXED_STATE_DEVIATION.json"""
import json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import temporal_profile as tp  # noqa: E402
from quality_vs_deviation import spearman  # noqa: E402

CONTROLS = {46: ("monday_budget2560_A3_s46_lane1", "monday_budget2560_A6_s46_lane1"),
            42: ("weekend_budget2560_A3_s42_lane0", "monday_budget2560_A6_s42_lane0")}


def main(rdir, src):
    raw = {tp.public(c["label"]): np.asarray(c["D_fixed_by_second"]) for c in json.loads(Path(src).read_text())["checkpoints"]}
    out = {}
    for s, (a3, a6) in CONTROLS.items():
        p = json.loads(Path(rdir, f"proxy_valid_s{s}.json").read_text())
        for f in ("primary", "sensitivity"):
            dp = np.array(p["arms"]["A6"][f]["profile"]) - np.array(p["arms"]["A3"][f]["profile"])
            out[f"s{s}_{f}"] = {"V2_spearman_diff": spearman(dp, raw[a6] - raw[a3]),
                                "spearman_A6_profiles": spearman(np.array(p["arms"]["A6"][f]["profile"]), raw[a6])}
    out["V2_pass"] = all(out[f"s{s}_primary"]["V2_spearman_diff"] >= 0.5 for s in CONTROLS)
    Path(rdir, "proxy_valid_V2.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
