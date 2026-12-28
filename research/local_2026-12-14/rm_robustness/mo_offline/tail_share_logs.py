"""REAL rollouts (training logs of archived 2560-sample runs): how much of the within-group ranking signal of the clip
reward R = mean_t r_t comes from the last 6 seconds. For each logged group (G = 4 samples, 30 per-second raw rewards):
share = sum_groups Cov_i(R_i, (6/30) T_i) / sum_groups Var_i(R_i), T = mean of seconds 24-29 (6/30 = the tail's mass).
Also the within-group correlation of tail vs body (seconds 0-23) means, and the tail/body deviation SD ratio.
Uniform-mass expectation if the tail behaved like the body: share = 0.2. Pure-python (no numpy).
usage: python3 tail_share_logs.py <results dir> <out.json>"""
import json, math, os, re, sys
R, OUT = sys.argv[1], sys.argv[2]
PAT = re.compile(r"^monday_budget2560_(A3|A6|A6_perm)_s(\d+)_lane(\d)$")
def mean(x): return sum(x) / len(x)
def stats(rows):
    cov = var = 0.; cors = []; sdr = []
    for r in rows:
        G = r["r"]
        Rc = [mean(s) for s in G]; T = [mean(s[24:]) for s in G]; Bd = [mean(s[:24]) for s in G]
        mR, mT, mB = mean(Rc), mean(T), mean(Bd)
        cov += sum((a - mR) * (0.2 * (t - mT)) for a, t in zip(Rc, T)); var += sum((a - mR) ** 2 for a in Rc)
        st = math.sqrt(sum((t - mT) ** 2 for t in T)); sb = math.sqrt(sum((b - mB) ** 2 for b in Bd))
        if st > 0 and sb > 0:
            cors.append(sum((t - mT) * (b - mB) for t, b in zip(T, Bd)) / (st * sb)); sdr.append(st / sb)
    return {"tail_share": cov / var if var > 0 else None, "corr_tail_body": mean(cors) if cors else None,
            "sd_ratio_tail_body": mean(sdr) if sdr else None, "groups": len(rows)}
runs = {}
for d in sorted(os.listdir(R)):
    m = PAT.match(d)
    p = os.path.join(R, d, "train_log.jsonl")
    if not m or not os.path.exists(p): continue
    rows = [json.loads(l) for l in open(p) if l.strip()]
    rows = [r for r in rows if isinstance(r.get("r"), list) and len(r["r"]) == 4 and all(len(s) == 30 for s in r["r"])]
    if len(rows) != 640: continue
    runs[d] = {"arm": m.group(1), "seed": int(m.group(2)), "first160": stats(rows[:160]), "last160": stats(rows[480:]),
               "all": stats(rows)}
summ = {}
for arm in ("A3", "A6", "A6_perm"):
    xs = [v for v in runs.values() if v["arm"] == arm]
    if not xs: continue
    summ[arm] = {"n_runs": len(xs)}
    for ph in ("first160", "last160", "all"):
        for k in ("tail_share", "corr_tail_body", "sd_ratio_tail_body"):
            vals = [x[ph][k] for x in xs if x[ph][k] is not None]
            mu = mean(vals); sd = math.sqrt(sum((v - mu) ** 2 for v in vals) / max(1, len(vals) - 1))
            summ[arm][f"{ph}_{k}"] = {"mean": mu, "sd": sd, "min": min(vals), "max": max(vals)}
json.dump({"scope": "REAL training-log rollouts, 2560-sample runs, raw per-second rewards; labels only",
           "summary": summ, "runs": runs}, open(OUT, "w"), indent=1)
for arm, s in summ.items():
    print(arm, s["n_runs"], {k: round(v["mean"], 3) for k, v in s.items() if isinstance(v, dict)})
