"""Does a credit method amplify the frozen RM's known biases?  (REAL audio, existing caches; CPU only; no new audio)

Data: local evaluation caches (per-second training RM r[30], Audiobox CE/CU/PC/PQ, MuQ text-audio similarity per
10 s window, signal features) for the regenerated 2560-sample panels (s42: A0/A3/A6/B1; s45: A0/A3/A6/A6_perm;
40 development prompts each, paired by prompt and generation seed) and for 13 counterfactual edits of the 80 A0 clips.
Outputs contain no clip ids or captions.

1. Counterfactual bias map: for each edit, paired deltas of RM (mean/body 0-24 s/tail 24-30 s) and independent
   metrics.  "RM-favoured degradation" = RM mean rises (CI > 0) while Audiobox PQ falls (CI < 0).
2. Arm effects vs A0 and the credit decomposition at s45:
      A3 - A0      : global NFT credit (RM optimisation without temporal credit)
      A6_perm - A3 : extra local-credit energy without temporal alignment (estimator variance channel)
      A6 - A6_perm : temporal alignment of the local credit (alignment / estimator-bias channel)
   and at s42: B1 (A7 + time shuffle) - A3, A6 - A3.
3. Proxy-independent divergence DI = z(dRM) - z(dPQ), z = delta / SD of the A0 clip values (pooled over seeds).
4. Direction test: cosine between an arm's standardized shift of independent features and the shift caused by each
   RM-favoured degradation (paired bootstrap over prompts).
"""
import csv, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

EVAL = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2] / "local_eval_2026-12-14"
OUT = Path(__file__).resolve().parents[1] / "results"
OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(20261214)
NB = 10000
SIG = ["flatness_end", "hf_ratio_end", "trailing_silence_s", "last1_rel_db", "fade_db", "crest_db", "rms"]
FEAT = ["PQ", "CE", "CU", "PC", "muq_full", "muq_w1", "muq_w2", "muq_w3",
        "trailing_silence_s", "last1_rel_db", "crest_db"]   # always-defined features for the direction test
EXTRA = ["flatness_end", "hf_ratio_end"]
OUTC = ["R_mean", "R_body24", "R_tail6"] + FEAT + EXTRA + ["fade_db", "rms"]


def load(uid):
    c = EVAL / "cache"
    r = np.load(c / "aime" / f"{uid}.npz")["r"].astype(float)
    ab = np.load(c / "audiobox" / f"{uid}.npz")["scores"].astype(float)
    mq = np.load(c / "muq" / f"{uid}.npz")
    sg = np.load(c / "signal" / f"{uid}.npz")
    d = {"R_mean": r.mean(), "R_body24": r[:24].mean(), "R_tail6": r[24:].mean(),
         "CE": ab[0], "CU": ab[1], "PC": ab[2], "PQ": ab[3],
         "muq_full": float(mq["sim_full"]), **{f"muq_w{i+1}": float(mq["sim_win"][i]) for i in range(3)}}
    d.update({k: float(sg[k]) for k in SIG})
    return d


def boot(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]   # spectral end features are undefined for a digitally silent ending
    if len(x) < 5:
        return {"mean": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": int(len(x))}
    idx = rng.integers(0, len(x), (NB, len(x)))
    m = x[idx].mean(1)
    return {"mean": float(x.mean()), "lo": float(np.quantile(m, .025)), "hi": float(np.quantile(m, .975)), "n": len(x)}


def main():
    rows = list(csv.DictReader(open(EVAL / "results/manifest.csv", encoding="utf-8")))
    cache = {}
    def get(uid):
        if uid not in cache:
            cache[uid] = load(uid)
        return cache[uid]
    # ---- panels
    panel = defaultdict(dict)   # (seed, prompt-key) -> arm -> features
    gseed = defaultdict(dict)
    for r in rows:
        if r["set"] == "regen2560":
            k = (r["training_seed"], r["example_id"])
            panel[k][r["arm"]] = get(r["uid"])
            gseed[k][r["arm"]] = r["generation_seed"]
    assert all(len(set(v.values())) == 1 for v in gseed.values()), "generation seeds differ across arms"
    a0 = [v["A0"] for v in panel.values()]
    sd = {o: float(np.nanstd([d[o] for d in a0], ddof=1)) for o in OUTC}
    # ---- counterfactual map
    cf = defaultdict(dict)
    for r in rows:
        if r["set"] == "cf":
            cf[(r["training_seed"], r["example_id"])][r["transform"]] = get(r["uid"])
    trans = sorted({t for v in cf.values() for t in v} - {"orig"})
    cfmap, favoured = {}, []
    for t in trans:
        pairs = [(v["orig"], v[t]) for v in cf.values() if t in v and "orig" in v]
        cfmap[t] = {o: boot([b[o] - a[o] for a, b in pairs]) for o in OUTC}
        if cfmap[t]["R_mean"]["lo"] > 0 and cfmap[t]["PQ"]["hi"] < 0:
            favoured.append(t)
    # ---- arm contrasts
    contrasts = {"s42": [("A3", "A0"), ("A6", "A0"), ("B1", "A0"), ("A6", "A3"), ("B1", "A3"), ("A6", "B1")],
                 "s45": [("A3", "A0"), ("A6", "A0"), ("A6_perm", "A0"), ("A6_perm", "A3"), ("A6", "A6_perm"), ("A6", "A3")]}
    arm = {}
    for s, lst in contrasts.items():
        keys = [k for k in panel if k[0] == s[1:]]
        for x, y in lst:
            ks = [k for k in keys if x in panel[k] and y in panel[k]]
            res = {o: boot([panel[k][x][o] - panel[k][y][o] for k in ks]) for o in OUTC}
            dz = np.array([(panel[k][x]["R_mean"] - panel[k][y]["R_mean"]) / sd["R_mean"]
                           - (panel[k][x]["PQ"] - panel[k][y]["PQ"]) / sd["PQ"] for k in ks])
            res["DI_z"] = boot(dz)
            # direction test vs each RM-favoured degradation
            cos = {}
            for t in favoured:
                tv = np.array([cfmap[t][f]["mean"] / sd[f] for f in FEAT])
                D = np.array([[(panel[k][x][f] - panel[k][y][f]) / sd[f] for f in FEAT] for k in ks])
                idx = rng.integers(0, len(ks), (2000, len(ks)))
                mv = np.nanmean(D[idx], axis=1)
                cs = mv @ tv / (np.linalg.norm(mv, axis=1) * np.linalg.norm(tv))
                m0 = np.nanmean(D, axis=0)
                cos[t] = {"cos": float(m0 @ tv / (np.linalg.norm(m0) * np.linalg.norm(tv))),
                          "lo": float(np.quantile(cs, .025)), "hi": float(np.quantile(cs, .975))}
            res["cos_to_RM_favoured"] = cos
            arm[f"{s}:{x}-{y}"] = res
    json.dump({"note": "REAL audio caches; paired bootstrap over prompts (10k; cos 2k); no ids stored",
               "sd_A0": sd, "rm_favoured_degradations": favoured, "counterfactual": cfmap, "arms": arm,
               "features_for_direction": FEAT}, open(OUT / "rm_amplification.json", "w"), indent=1)
    # ---- markdown
    f = lambda c: f"{c['mean']:+.3f} [{c['lo']:+.3f}, {c['hi']:+.3f}]"
    L = ["# RM-bias amplification on existing audio (REAL; 2026-12-14)", "",
         "Paired over prompts within seed (40 per contrast); 95% percentile bootstrap. RM = frozen training RM "
         "(per-second, 0-30 s). Audiobox and MuQ are independent evaluators but not human ratings.", "",
         "## 1. Counterfactual bias map (80 A0 clips; edit - original)", "",
         "| edit | RM mean | RM body24 | RM tail6 | PQ | CE | MuQ full | flatness_end |", "|---|---|---|---|---|---|---|---|"]
    for t in trans:
        c = cfmap[t]
        L.append(f"| {t}{' **(RM-favoured)**' if t in favoured else ''} | {f(c['R_mean'])} | {f(c['R_body24'])} | "
                 f"{f(c['R_tail6'])} | {f(c['PQ'])} | {f(c['CE'])} | {f(c['muq_full'])} | {f(c['flatness_end'])} |")
    L += ["", "## 2. Arm contrasts", "",
          "| contrast | RM mean | RM tail6 | PQ | CE | CU | MuQ full | MuQ 20-30 s | DI_z = z(dRM)-z(dPQ) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for k, c in arm.items():
        L.append(f"| {k} | {f(c['R_mean'])} | {f(c['R_tail6'])} | {f(c['PQ'])} | {f(c['CE'])} | {f(c['CU'])} | "
                 f"{f(c['muq_full'])} | {f(c['muq_w3'])} | {f(c['DI_z'])} |")
    L += ["", "## 3. Signal-level tail features", "",
          "| contrast | flatness_end | hf_ratio_end | trailing_silence_s | last1_rel_db | fade_db | crest_db |",
          "|---|---|---|---|---|---|---|"]
    for k, c in arm.items():
        L.append(f"| {k} | " + " | ".join(f(c[o]) for o in
                 ["flatness_end", "hf_ratio_end", "trailing_silence_s", "last1_rel_db", "fade_db", "crest_db"]) + " |")
    L += ["", "## 4. Direction test (cosine of standardized independent-feature shift with RM-favoured edits)", "",
          "| contrast | " + " | ".join(favoured) + " |", "|---|" + "---|" * len(favoured)]
    for k, c in arm.items():
        L.append(f"| {k} | " + " | ".join(f"{c['cos_to_RM_favoured'][t]['cos']:+.2f} [{c['cos_to_RM_favoured'][t]['lo']:+.2f}, "
                                          f"{c['cos_to_RM_favoured'][t]['hi']:+.2f}]" for t in favoured) + " |")
    (OUT / "RM_AMPLIFICATION_TABLES.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("favoured:", favoured)
    for k, c in arm.items():
        print(k, "RM", f(c["R_mean"]), "PQ", f(c["PQ"]), "DI", f(c["DI_z"]))


if __name__ == "__main__":
    main()
