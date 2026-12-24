"""REAL: reference_deviation summaries of the s42 runs and LR-screen runs quoted in UPDATE_SCALE.md (not covered by
update_scale_logs.py, which reads only the monday_budget2560_* runs). Labels and numbers only.
usage: python3 update_scale_extra.py <results dir> <out.json>"""
import json, os, sys
R, OUT = sys.argv[1], sys.argv[2]
RUNS = ["weekend_budget2560_A3_s42_lane0", "monday_budget2560_A6_s42_lane0", "fair_lr_nft_low_s42_A3", "fair_lr_nft_low_s42_A6",
        "fair_lr_nft_high_s42_retry1_A3", "fair_lr_nft_high_s42_retry1_A6"]
def mean(x): return sum(x) / len(x)
out = {}
for d in RUNS:
    p = os.path.join(R, d, "train_log.jsonl")
    if not os.path.exists(p): out[d] = None; continue
    ref = [float(json.loads(l)["reference_deviation"]) for l in open(p) if l.strip() and json.loads(l).get("reference_deviation") is not None]
    out[d] = {"updates": len(ref), "final20": mean(ref[-20:]), "worst20": max(mean(ref[i:i + 20]) for i in range(len(ref) - 19)),
              "updates_141_160": mean(ref[140:160]) if len(ref) >= 160 else None}
json.dump({"scope": "REAL training logs; labels only", "runs": out}, open(OUT, "w"), indent=1)
print(json.dumps(out, indent=1))
