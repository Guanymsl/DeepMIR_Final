"""R2 (REAL rollouts, offline): what the KL-robust soft-min aggregation R_rob = -tau log sum_t q_t exp(-r_t / tau)
(q uniform over 30 s) would do on the archived training rollouts, against the mean (current) and R0-body.
tau is given in units of each run's pooled within-sample SD of per-second rewards.
Per tau: mean effective tail weight (last 6 s; uniform = 0.2), and mean within-group Pearson correlation of the
group-centred aggregate with the mean aggregate and with the R0-body aggregate (body mean, 24 s).
Pure python. usage: python3 r2_softmin_logs.py <results dir> <out.json>"""
import json, math, os, re, sys
R, OUT = sys.argv[1], sys.argv[2]
PAT = re.compile(r"^monday_budget2560_(A3|A6|A6_perm)_s(\d+)_lane(\d)$")
TAUS = [0.25, 0.5, 1.0, 2.0, 4.0]
def mean(x): return sum(x) / len(x)
def corr(a, b):
    ma, mb = mean(a), mean(b); sa = math.sqrt(sum((x - ma) ** 2 for x in a)); sb = math.sqrt(sum((y - mb) ** 2 for y in b))
    return None if sa == 0 or sb == 0 else sum((x - ma) * (y - mb) for x, y in zip(a, b)) / (sa * sb)
def softmin(s, tau):
    m = min(s); z = [math.exp(-(x - m) / tau) for x in s]; Z = sum(z)
    return m - tau * math.log(Z / len(s)), sum(z[24:]) / Z
out = {}
for d in sorted(os.listdir(R)):
    m = PAT.match(d); p = os.path.join(R, d, "train_log.jsonl")
    if not m or not os.path.exists(p): continue
    rows = [json.loads(l) for l in open(p) if l.strip()]
    rows = [r["r"] for r in rows if isinstance(r.get("r"), list) and len(r["r"]) == 4 and all(len(s) == 30 for s in r["r"])]
    if len(rows) != 640: continue
    sd = math.sqrt(mean([mean([(x - mean(s)) ** 2 for x in s]) for G in rows for s in G]))
    res = {"arm": m.group(1), "seed": int(m.group(2)), "within_sample_sd": sd}
    for ph, sub in (("first160", rows[:160]), ("last160", rows[480:])):
        for tau in TAUS:
            tw, cm, cb = [], [], []
            for G in sub:
                agg = [softmin(s, tau * sd) for s in G]
                tw.append(mean([a[1] for a in agg]))
                rr = [a[0] for a in agg]; mm = [mean(s) for s in G]; bb = [mean(s[:24]) for s in G]
                c1, c2 = corr(rr, mm), corr(rr, bb)
                if c1 is not None: cm.append(c1)
                if c2 is not None: cb.append(c2)
            res[f"{ph}_tau{tau}"] = {"tail_weight": mean(tw), "corr_with_mean": mean(cm), "corr_with_r0body": mean(cb)}
        mm_b = [corr([mean(s) for s in G], [mean(s[:24]) for s in G]) for G in sub]
        res[f"{ph}_corr_mean_vs_r0body"] = mean([c for c in mm_b if c is not None])
    out[d] = res
summ = {}
for arm in ("A3", "A6", "A6_perm"):
    xs = [v for v in out.values() if v["arm"] == arm]
    if not xs: continue
    s = {"n_runs": len(xs)}
    for ph in ("first160", "last160"):
        s[f"{ph}_corr_mean_vs_r0body"] = mean([x[f"{ph}_corr_mean_vs_r0body"] for x in xs])
        for tau in TAUS:
            for k in ("tail_weight", "corr_with_mean", "corr_with_r0body"):
                s[f"{ph}_tau{tau}_{k}"] = mean([x[f"{ph}_tau{tau}"][k] for x in xs])
    summ[arm] = s
json.dump({"scope": "REAL training-log rollouts; offline aggregation counterfactual; labels only", "taus_in_sd_units": TAUS,
           "summary": summ, "runs": out}, open(OUT, "w"), indent=1)
for arm, s in summ.items():
    print(arm, s["n_runs"], "first160 mean~R0body %.3f" % s["first160_corr_mean_vs_r0body"],
          " ".join("tau%.2g:tw%.3f,cM%.2f,cB%.2f" % (t, s[f"first160_tau{t}_tail_weight"], s[f"first160_tau{t}_corr_with_mean"],
                                                      s[f"first160_tau{t}_corr_with_r0body"]) for t in TAUS))
