"""How much darkening and FAD does each recipe pay per unit of M3 gain?   DESCRIPTIVE, post hoc, no label.  No new evaluation.
Reads seed_intervals.json (per-seed differences against the same model's Base) and the finished LoRA dose lines (g2_result.json).
 price = d centroid / d M3 and d FAD / d M3 for each training seed.  Printed only when all three seeds gain M3 with a prompt CI above 0;
 otherwise the ratio is not printed ('gain not shown in all three seeds').  Interval over seeds: mean +- 4.303 sd / sqrt 3.
python price_per_gain.py SEED_INTERVALS.json G2_RESULT.json OUT.json"""
import json, sys
import numpy as np
S, G = (json.load(open(p, encoding="utf-8")) for p in sys.argv[1:3]); out = {"recipes": {}, "dose": {}}
ci = lambda x: [round(float(v), 2) for v in (np.mean(x), np.mean(x) - 4.302653 * np.std(x, ddof=1) / 3 ** .5, np.mean(x) + 4.302653 * np.std(x, ddof=1) / 3 ** .5)]
for g, r in S.items():
    if "minus" in g and "minus Base" not in g: continue
    m = np.array(r["m3"]["seeds"]); ok = bool((m > 0).all() and r["m3"]["n_seeds_prompt_ci_excl0"] == 3)
    out["recipes"][g] = {"dM3": ci(m), "dM3_seeds": m.round(3).tolist(), "gain": ok, "n": int(r["m3"]["n_seeds_prompt_ci_excl0"])}
    if ok:
        for k in ("centroid_hz", "fad"):
            if k in r: q = np.array(r[k]["seeds"]) / m; out["recipes"][g][k + "_per_M3"] = ci(q); out["recipes"][g][k + "_per_M3_seeds"] = q.round(2).tolist()
for c, v in G["checkpoints"].items():
    d = v["dose_line"]; out["dose"][c] = [[l, round(m, 3), round(x / m), round(f / m, 2)] for l, m, x, f in zip(d["lambda"], d["dM3"], d["dC"], d["dF"]) if l]
json.dump(out, open(sys.argv[3], "w"), indent=1)
for g, r in out["recipes"].items(): print(f"{g:44s} dM3 {r['dM3_seeds']}", ("Hz/M3 %s | FAD/M3 %s" % (r.get("centroid_hz_per_M3"), r.get("fad_per_M3"))) if r["gain"] else "gain not shown in all three seeds, prompt CIs above 0: %d" % r["n"])
for c, r in out["dose"].items(): print(c, "[lambda, dM3, Hz/M3, FAD/M3]", *r)
