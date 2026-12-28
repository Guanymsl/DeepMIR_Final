"""REAL: per-update training-log statistics of the archived 2560-sample runs (A3, A6, A6_perm; all seeds present),
to check whether A6 simply moves further from the reference than A3 (over-updating) and whether the temporally
permuted placebo A6_perm - same local-credit RMS, same lr, same optimizer - moves as far.
Reads only train_log.jsonl and summary.json; writes one JSON with labels and numbers (no prompt ids).
usage: python3 update_scale_logs.py <results dir> <out.json>"""
import json, math, os, re, sys
from statistics import mean, median

R, OUT = sys.argv[1], sys.argv[2]
PAT = re.compile(r"^monday_budget2560_(A3|A6|A6_perm)_s(\d+)_lane(\d)$")
FIELDS = ("gradient_norm", "reference_deviation", "local_advantage_rms", "temporal_weight_sd", "saturation_ratio", "loss")
runs = {}
for d in sorted(os.listdir(R)):
    m = PAT.match(d)
    if not m:
        continue
    p = os.path.join(R, d, "train_log.jsonl")
    if not os.path.exists(p):
        continue
    rows = [json.loads(l) for l in open(p) if l.strip()]
    if len(rows) != 640:
        continue
    arm, seed, lane = m.group(1), int(m.group(2)), int(m.group(3))
    v = {f: [float(r[f]) for r in rows if r.get(f) is not None] for f in FIELDS}
    ref = v["reference_deviation"]
    win = [mean(ref[i:i + 20]) for i in range(len(ref) - 19)]
    seg = lambda x, a, b: mean(x[a:b]) if len(x) >= b else float("nan")
    runs[d] = {"arm": arm, "seed": seed, "lane": lane,
               "ref_dev_worst20": max(win), "ref_dev_final20": mean(ref[-20:]), "ref_dev_at_320": seg(ref, 300, 320),
               "grad_norm_mean": mean(v["gradient_norm"]), "grad_norm_median": median(v["gradient_norm"]),
               "grad_norm_q1": seg(v["gradient_norm"], 0, 160), "grad_norm_q4": seg(v["gradient_norm"], 480, 640),
               "local_adv_rms_mean": mean(v["local_advantage_rms"]) if v["local_advantage_rms"] else None,
               "temporal_weight_sd_mean": mean(v["temporal_weight_sd"]) if v["temporal_weight_sd"] else None,
               "saturation_mean": mean(v["saturation_ratio"]) if v["saturation_ratio"] else None,
               "ref_dev_curve_every40": [round(mean(ref[i:i + 40]), 6) for i in range(0, 640, 40)]}
by = {}
for d, x in runs.items():
    by.setdefault(x["arm"], []).append(x)
summary = {}
for arm, xs in by.items():
    summary[arm] = {"n_runs": len(xs), "seeds": sorted(x["seed"] for x in xs)}
    for k in ("ref_dev_worst20", "ref_dev_final20", "ref_dev_at_320", "grad_norm_mean", "grad_norm_q1", "grad_norm_q4",
              "local_adv_rms_mean", "temporal_weight_sd_mean", "saturation_mean"):
        vals = [x[k] for x in xs if x[k] is not None and not math.isnan(x[k])]
        if vals:
            mu = mean(vals); sd = (sum((a - mu) ** 2 for a in vals) / max(1, len(vals) - 1)) ** .5
            summary[arm][k] = {"mean": mu, "sd": sd, "min": min(vals), "max": max(vals)}
# same-seed paired ratios
pairs = {}
for a, b in (("A6", "A3"), ("A6", "A6_perm"), ("A6_perm", "A3")):
    sa = {x["seed"]: x for x in by.get(a, [])}; sb = {x["seed"]: x for x in by.get(b, [])}
    common = sorted(set(sa) & set(sb))
    out = {"n": len(common), "seeds": common}
    for k in ("ref_dev_final20", "ref_dev_worst20", "grad_norm_mean"):
        rat = [sa[s][k] / sb[s][k] for s in common if sb[s][k] > 0]
        if rat:
            lg = [math.log(r) for r in rat]; mu = mean(lg)
            sd = (sum((t - mu) ** 2 for t in lg) / max(1, len(lg) - 1)) ** .5
            out[k + "_ratio_geomean"] = math.exp(mu)
            out[k + "_ratio_ci95"] = [math.exp(mu - 2.0 * sd / len(lg) ** .5), math.exp(mu + 2.0 * sd / len(lg) ** .5)]
            out[k + "_ratio_min_max"] = [min(rat), max(rat)]
    pairs[f"{a}/{b}"] = out
json.dump({"scope": "REAL training logs of archived 2560-sample runs (lr 1e-5, AdamW, same config); labels only",
           "summary": summary, "paired_same_seed": pairs, "runs": runs}, open(OUT, "w"), indent=1)
print(json.dumps({"summary": {a: {k: (v if not isinstance(v, dict) else round(v["mean"], 5)) for k, v in s.items() if k != "seeds"} for a, s in summary.items()}, "pairs": {k: {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in v.items() if "geomean" in kk or kk == "n"} for k, v in pairs.items()}}, indent=1))
