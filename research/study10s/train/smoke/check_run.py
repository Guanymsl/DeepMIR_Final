"""Check one train10.py run folder (TemporalDiffusionNFT/results/<tag>) against the 10-s / credit-off contract.

usage: python check_run.py <results/<tag>> --arm A3|A1 [--expect-updates N]
Prints a JSON verdict (SMOKE PASS / SMOKE FAIL). Used after the real-model GPU smoke (gpu_smoke_real.sh).
"""
import argparse
import json
import sys
from pathlib import Path


def check(run, arm, expect=None):
    run = Path(run)
    rows = [json.loads(s) for s in (run / "train_log.jsonl").read_text().splitlines() if s.strip()]
    rec = json.loads((run / "manifest.json").read_text())
    side = json.loads((run / "study10s_reward.json").read_text())
    c = {"updates": len(rows), "latent_shape": rows[0]["latent_shape"] if rows else None,
         "temporal_weight_sd_max": max(r["temporal_weight_sd"] for r in rows),
         "local_advantage_rms_max": max(r["local_advantage_rms"] for r in rows),
         "bins": sorted({len(x) for r in rows for x in r["r"]}),
         "bins_constant": all(len(set(x)) == 1 for r in rows for x in r["r"]),
         "duration": rec["config"]["duration"], "method": rec["config"]["method"],
         "rm_label": side["adapter"]["label"], "rm_sha256": side["adapter"]["weights_sha256"],
         "peak_vram_gib_max": max(r["peak_vram_gib"] for r in rows),
         "update_seconds_median": sorted(r["update_seconds"] for r in rows)[len(rows) // 2]}
    ok = (c["latent_shape"] == [1, 250, 64] and c["temporal_weight_sd_max"] == 0 and c["local_advantage_rms_max"] == 0
          and c["bins"] == [10] and c["bins_constant"] and c["duration"] == 10.0
          and c["method"] == {"A3": "standard", "A1": "ddpo"}[arm] and (expect is None or c["updates"] == expect))
    if arm == "A1":
        c["parity_max"] = max(r["ddpo_rollout_parity_max"] for r in rows)
        c["effective_lambda"] = sorted({r["ddpo_effective_lambda"] for r in rows})
        c["kl_in_reference_deviation"] = all(r["reference_deviation"] == r["ddpo_reference_transition_kl"] for r in rows)
        ok = ok and c["parity_max"] <= 1e-2 and c["effective_lambda"] == [0.0] and c["kl_in_reference_deviation"]
    return {"label": "SMOKE - not a result", "verdict": "SMOKE PASS" if ok else "SMOKE FAIL", "checks": c}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--arm", required=True, choices=["A3", "A1"])
    ap.add_argument("--expect-updates", type=int)
    a = ap.parse_args()
    r = check(a.run, a.arm, a.expect_updates)
    print(json.dumps(r, indent=1))
    sys.exit(0 if r["verdict"] == "SMOKE PASS" else 1)
