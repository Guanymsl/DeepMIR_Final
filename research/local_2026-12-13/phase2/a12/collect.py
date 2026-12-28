"""Collect A12 task outputs -> one JSON with mean error per (opt, lambda) and ratio to lambda=1."""
import glob, json, math, sys
rows = [json.load(open(f)) for f in sorted(glob.glob(sys.argv[1] + "/task_*.json"))]
out = {}
for clip in sorted({r.get("clipA", 5.0) for r in rows}):
  for opt in ("adam", "sgd"):
    sel = [r for r in rows if r["opt"] == opt and r.get("clipA", 5.0) == clip]
    ref = [r["mean_err"] for r in sel if r["lambda"] == 1.0]
    for lam in sorted({r["lambda"] for r in sel}):
        v = [r["mean_err"] for r in sel if r["lambda"] == lam]
        if v and ref:
            T = 30
            rho = math.sqrt(T) * ((1 - lam) / T + lam) / math.sqrt(1 + lam ** 2 * (T - 1))
            out[f"clip{clip:g}|{opt}|{lam}"] = {"n_seeds": len(v), "mean_err": sum(v) / len(v), "ratio_to_lambda1": (sum(v) / len(v)) / (sum(ref) / len(ref)),
                                   "pred_1_over_rho": 1 / rho,
                                   "pred_sgd_var_over_cov": ((1 - lam) ** 2 + 2 * lam * (1 - lam) + lam ** 2 * T) / ((1 - lam) + lam * T),
                                   "seed_values": v}
json.dump(out, open(sys.argv[2], "w"), indent=1)
for k, v in out.items():
    pred = v["pred_sgd_var_over_cov"] if "|sgd|" in k else v["pred_1_over_rho"]
    print(k, round(v["ratio_to_lambda1"], 3), "pred", round(pred, 3), "seeds", v["n_seeds"])
