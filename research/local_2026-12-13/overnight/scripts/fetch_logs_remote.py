import os
import json,sys
R = os.environ["TNFT_REMOTE_RESULTS"].rstrip("/") + "/"  # cluster results dir; set locally, never committed
out={}
for run in sys.argv[1:]:
    rows=[]
    for line in open(R+run+"/train_log.jsonl"):
        j=json.loads(line)
        rows.append({"u":j["update"],"r":[[round(v,4) for v in row] for row in j["r"]],"R":j.get("R_mean"),
                     "dev":j.get("reference_deviation"),"gn":j.get("gradient_norm"),"sat":j.get("saturation_ratio")})
    out[run]=rows
json.dump(out,sys.stdout)
