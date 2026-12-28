"""Pre-registered F8/F9 and transform checks for the R0-body factorial (FACTORIAL_PREREG sections 7.6-7.8, v3). REAL logs.
For each named run: final-20 mean of reference_deviation (the controller's gate statistic; not KL, not parameter
displacement), and, for R0 runs, the share of log rows whose R_mean equals the mean of the R0-body-transformed raw
rewards r ([4][30]; seconds 24-29 replaced by the sample's 0-23 s mean), versus equal to the raw mean.
usage: python3 factorial_drift.py <results dir> <out.json> NAME=RUNDIR [NAME=RUNDIR ...]
       (e.g. A3_s42=weekend_budget2560_A3_s42_lane0 R0A6_s42=<new run dir>)"""
import json, os, sys
R, OUT, pairs = sys.argv[1], sys.argv[2], [a.split("=", 1) for a in sys.argv[3:]]
def mean(x): return sum(x) / len(x)
res = {}
for name, d in pairs:
    rows = [json.loads(l) for l in open(os.path.join(R, d, "train_log.jsonl")) if l.strip()]
    ref = [float(r["reference_deviation"]) for r in rows if r.get("reference_deviation") is not None]
    e = {"updates": len(rows), "final20_reference_deviation": mean(ref[-20:]) if len(ref) >= 20 else None}
    if name.startswith("R0"):
        # v3: R_mean and global_advantage are computed inside credit_weights from the rewards it receives, i.e. after the
        # R0-body wrapper (tnft/credit.py: R = (q*r).sum(-1), ag = (R - mean) / (population std + 1e-4)); the logged r is
        # the raw reward.  A row matches "transformed" or "raw" if both R_mean (1e-4) and every global_advantage (1e-3)
        # agree; rows matching both (tail mean = body mean in every sample) are ambiguous and not counted.
        def adv(R):
            m = mean(R); sd = (sum((x - m) ** 2 for x in R) / len(R)) ** 0.5
            return m, [(x - m) / (sd + 1e-4) for x in R]
        tr = raw = amb = 0
        for r in rows:
            G, Rm, ga = r.get("r"), r.get("R_mean"), r.get("global_advantage")
            if not (isinstance(G, list) and Rm is not None and isinstance(ga, list) and len(ga) == len(G)): continue
            mt, at = adv([mean(s[:24]) for s in G]); mw, aw = adv([mean(s) for s in G])
            ok_t = abs(Rm - mt) <= 1e-4 and max(abs(a - b) for a, b in zip(ga, at)) <= 1e-3
            ok_w = abs(Rm - mw) <= 1e-4 and max(abs(a - b) for a, b in zip(ga, aw)) <= 1e-3
            if ok_t and ok_w: amb += 1
            else: tr += ok_t; raw += ok_w
        n = sum(1 for r in rows if isinstance(r.get("r"), list) and r.get("R_mean") is not None
                and isinstance(r.get("global_advantage"), list)) - amb
        rec = None
        mp = os.path.join(R, d, "manifest.json")
        if os.path.exists(mp):
            rec = json.load(open(mp)).get("config", {}).get("reward_transform")
        e.update(rows_checked=n, rows_ambiguous=amb, recorded_reward_transform=rec,
                 matches_transformed=tr / n if n else None, matches_raw=raw / n if n else None)
        # FACTORIAL_PREREG 7.8: applied / not applied / not checkable (then the run record decides) / invalid
        if n and tr / n >= 0.99:
            e["transform_check"] = "applied (log)" + ("" if rec == "r0_body_v1" else "; record does not confirm")
        elif n and raw / n >= 0.99:
            e["transform_check"] = "not applied (log matches raw rewards): invalid R0 run"
        elif not n:
            e["transform_check"] = "not checkable by log; record " + ("confirms r0_body_v1" if rec == "r0_body_v1"
                                                                      else "does not confirm: invalid R0 run")
        else:
            e["transform_check"] = "invalid (log matches neither aggregation)"
    res[name] = e
seeds = sorted({n.split("_")[-1] for n in res})
ratios = {}
for s in seeds:
    g = lambda a: (res.get(f"{a}_{s}") or {}).get("final20_reference_deviation")
    if g("R0A6") and g("A6"): ratios[f"F8_R0A6_over_A6_{s}"] = g("R0A6") / g("A6")
    if g("R0A3") and g("A3"): ratios[f"F9_R0A3_over_A3_{s}"] = g("R0A3") / g("A3")
    if g("R0A6") and g("A3"): ratios[f"R0A6_over_A3_{s}"] = g("R0A6") / g("A3")
json.dump({"scope": "REAL training logs; labels only", "runs": res, "ratios": ratios}, open(OUT, "w"), indent=1)
print(json.dumps(ratios, indent=1)); print({k: v.get("transform_check") for k, v in res.items() if k.startswith("R0")})
