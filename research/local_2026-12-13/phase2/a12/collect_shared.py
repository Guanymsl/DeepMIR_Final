"""Collect shared-parameter A12 outputs -> JSON keyed K<k>|<opt>|<lambda> with ratio to lambda=1."""
import glob, json, math, sys
rows = [json.load(open(f)) for f in sorted(glob.glob(sys.argv[1] + "/task_*.json"))]
out = {}
for K in sorted({r["K"] for r in rows}):
    for opt in ("adam", "sgd"):
        sel = [r for r in rows if r["K"] == K and r["opt"] == opt]
        ref = [r["mean_err"] for r in sel if r["lambda"] == 1.0]
        for lam in sorted({r["lambda"] for r in sel}):
            v = [r["mean_err"] for r in sel if r["lambda"] == lam]
            if v and ref:
                out[f"K{K}|{opt}|{lam}"] = {"n_seeds": len(v), "mean_err": sum(v) / len(v),
                                            "ratio_to_lambda1": (sum(v) / len(v)) / (sum(ref) / len(ref)), "seed_values": v}
json.dump(out, open(sys.argv[2], "w"), indent=1)
for k, v in out.items():
    print(k, round(v["ratio_to_lambda1"], 3), "seeds", v["n_seeds"])
