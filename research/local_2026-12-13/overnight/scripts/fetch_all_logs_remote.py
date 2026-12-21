import os
# read-only: compact dump of finished budget2560 training logs (rewards only)
import json, glob, os, sys
R = os.environ["TNFT_REMOTE_RESULTS"].rstrip("/") + "/"  # cluster results dir; set locally, never committed
out = {}
for f in sorted(glob.glob(R + "*_budget2560_*_s*_lane*/train_log.jsonl")):
    run = f.split("/")[-2]
    if not (run.startswith("monday_") or run.startswith("weekend_")):
        continue
    rows = []
    for line in open(f):
        try:
            j = json.loads(line)
        except Exception:
            break
        rows.append([[round(v, 4) for v in row] for row in j["r"]])
    out[run] = {"n": len(rows), "done": os.path.exists(os.path.dirname(f) + "/summary.json"), "r": rows}
json.dump(out, sys.stdout)
