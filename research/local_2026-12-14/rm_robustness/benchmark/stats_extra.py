"""Extra REAL analyses for the 12/15 report (CPU, existing panels only, descriptive):
(1) per-second RM profile (mean and 95% prompt-bootstrap band) per arm, seed-46 and seed-42 families;
(2) MuQ text similarity by 10-s window (win0/1/2) per arm;
(3) random-effects meta-analysis (DerSimonian-Laird) of A6 - A3 across the four seed families that have a same-panel
    A3/A6 pair (s42, s43, s44, s46) for PQ, CU, MuQ text, fade-cancel;
(4) sign-flip randomisation p-values (20000 flips) and Holm adjustment for the 'method - A0' table, per family.
Inputs: ~/claude_eval/results/perclip/*.json and panel sidecars under OUTPUTS/<set>/<arm>/*.json (field r).
No example ids in the output.  usage: python stats_extra.py PERCLIP_DIR OUTPUTS_DIR OUT.json"""
import glob, hashlib, json, sys
import numpy as np
D, O, OUT = sys.argv[1:4]
def rng(name): return np.random.default_rng(int(hashlib.sha256(name.encode()).hexdigest()[:12], 16))
def perclip(setglob, arm):
    f = sorted(glob.glob(f"{D}/{setglob}.perclip.json"))[0]
    return {(r["example_id"], str(r["generation_seed"])): r for r in json.load(open(f))["rows"] if r["arm"] == arm}
def sidecar_r(setglob, arm):
    d = sorted(glob.glob(f"{O}/{setglob}"))[0]
    out = {}
    for f in sorted(glob.glob(f"{d}/{arm}/*.json")):
        j = json.load(open(f)); out[(j["example_id"], str(j["generation_seed"]))] = np.array(j["r"], float)
    return out
FAM = {"s46": {"A0": ("meas_a0_fixdev_lane1_s46", "A0"), "A3": ("meas_a0_fixdev_lane1_s46", "A3"),
               "A6": ("meas_a0_fixdev_lane1_s46", "A6"), "R0A3": ("fact_r0_a3_lane1_s46", "R0A3"),
               "R0A6": ("fact_r0_a6_*_s46", "R0A6"), "PDA6": ("dm_pd_lane1_s46", "PDA6"), "DMA6": ("dm_lr_lane1_s46", "DMA6")},
       "s42": {"A0": ("meas_a0_fixdev_lane1_s42", "A0"), "A3": ("meas_a0_fixdev_lane1_s42", "A3"),
               "A6": ("meas_a0_fixdev_lane1_s42", "A6"), "DDPO3e-4": ("fair_a1_lr3e4_s42_2560", "A6"),
               "DDPO6e-4_1280": ("fair_ddpo_lr6e4_1280_s42_eval", "A6"), "DDPO1e-4_1280": ("fair_ddpo_lr1e4_1280_s42_eval", "A6")}}
res = {"label": __doc__.splitlines()[0], "profiles": {}, "muq_windows": {}, "meta_A6_minus_A3": {}, "holm_vs_A0": {}}
for fam, spec in FAM.items():
    res["profiles"][fam], res["muq_windows"][fam] = {}, {}
    for arm, (st, a) in spec.items():
        R = sidecar_r(st, a); M = np.stack(list(R.values()))
        idx = rng(f"prof:{fam}:{arm}").integers(0, len(M), (4000, len(M))); bs = M[idx].mean(1)
        res["profiles"][fam][arm] = {"n": len(M), "mean": M.mean(0).tolist(),
                                     "lo": np.percentile(bs, 2.5, 0).tolist(), "hi": np.percentile(bs, 97.5, 0).tolist()}
        P = perclip(st, a)
        res["muq_windows"][fam][arm] = [float(np.mean([r[f"MuQ_text_sim_win{w}"] for r in P.values()])) for w in range(3)]
# (3) meta-analysis
PAIRS = {"s42": "meas_a0_fixdev_lane1_s42", "s43": "fair_long_pair_5090_s43", "s44": "fair_long_pair_5090_s44",
         "s46": "meas_a0_fixdev_lane1_s46"}
for m in ("PQ", "CU", "CE", "MuQ_text_sim", "fade_cancel"):
    est = {}
    for fam, st in PAIRS.items():
        a6, a3 = perclip(st, "A6"), perclip(st, "A3"); ks = sorted(set(a6) & set(a3))
        d = np.array([float(a6[k][m]) - float(a3[k][m]) for k in ks])
        bs = d[rng(f"meta:{fam}:{m}").integers(0, len(d), (10000, len(d)))].mean(1)
        est[fam] = {"n": len(d), "mean": float(d.mean()), "se": float(bs.std(ddof=1))}
    y = np.array([e["mean"] for e in est.values()]); v = np.array([e["se"] ** 2 for e in est.values()])
    w = 1 / v; yf = (w * y).sum() / w.sum(); Q = float((w * (y - yf) ** 2).sum()); k = len(y)
    tau2 = max(0.0, (Q - (k - 1)) / (w.sum() - (w ** 2).sum() / w.sum()))
    ws = 1 / (v + tau2); yr = float((ws * y).sum() / ws.sum()); se = float(np.sqrt(1 / ws.sum()))
    res["meta_A6_minus_A3"][m] = {"per_family": est, "random_effects": {"mean": yr, "ci95": [yr - 1.96 * se, yr + 1.96 * se],
                                  "se": se, "tau2": tau2, "tau": float(np.sqrt(tau2)), "Q": Q, "df": k - 1,
                                  "I2": float(max(0.0, (Q - (k - 1)) / Q)) if Q > 0 else 0.0}}
# (4) sign-flip p and Holm per family
for fam, spec in FAM.items():
    base = perclip(*spec["A0"]); tests = []
    for arm, (st, a) in spec.items():
        if arm == "A0":
            continue
        X = perclip(st, a); ks = sorted(set(X) & set(base))
        for m in ("PQ", "CE", "CU", "MuQ_text_sim", "sidecar_CLAP_center10s", "sidecar_R"):
            d = np.array([float(X[k][m]) - float(base[k][m]) for k in ks])
            s = rng(f"flip:{fam}:{arm}:{m}").choice([-1.0, 1.0], (20000, len(d)))
            p = float((1 + (np.abs((s * d).mean(1)) >= abs(d.mean()) - 1e-12).sum()) / 20001)
            tests.append({"arm": arm, "metric": m, "mean": float(d.mean()), "p": p})
    order = sorted(range(len(tests)), key=lambda i: tests[i]["p"]); n = len(tests); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (n - rank) * tests[i]["p"])); tests[i]["p_holm"] = run
    res["holm_vs_A0"][fam] = {"n_tests": n, "tests": tests}
json.dump(res, open(OUT, "w"), indent=1)
for m, e in res["meta_A6_minus_A3"].items():
    r = e["random_effects"]
    print(f"meta A6-A3 {m}: {r['mean']:+.3f} [{r['ci95'][0]:+.3f},{r['ci95'][1]:+.3f}] tau={r['tau']:.3f} I2={r['I2']:.2f}",
          {f: round(x["mean"], 3) for f, x in e["per_family"].items()})
for fam, h in res["holm_vs_A0"].items():
    print(fam, [(t["arm"], t["metric"][:6], round(t["mean"], 3), round(t["p_holm"], 4)) for t in h["tests"] if t["p_holm"] < 0.05])
for fam, pr in res["profiles"].items():
    print(fam, {a: (round(np.mean(v["mean"][:24]), 3), round(np.mean(v["mean"][24:]), 3)) for a, v in pr.items()})
