import os
# read-only: per-update drift / gradient norm / saturation of finished budget2560 runs
import json, glob, os, sys
R = os.environ["TNFT_REMOTE_RESULTS"].rstrip("/") + "/"  # cluster results dir; set locally, never committed
out = {}
for f in sorted(glob.glob(R + "*_budget2560_*_s*_lane*/train_log.jsonl")):
    run = f.split("/")[-2]
    if not os.path.exists(os.path.dirname(f) + "/summary.json"):
        continue
    rows = []
    for line in open(f):
        j = json.loads(line)
        rows.append([j["update"], j.get("reference_deviation"), j.get("gradient_norm"), j.get("saturation_ratio")])
    out[run] = rows
json.dump(out, sys.stdout)
