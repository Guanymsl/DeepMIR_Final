"""Follow-ups requested by the independent math review (F6/F7): REAL caches, CPU.
1. Fade-out removal as a proportion: share of clips whose last second is within 10 dB of the body level
   (last1_rel_db > -10), per arm and seed, with paired bootstrap CIs of the differences.
2. Direction test restricted to independent evaluators (Audiobox CE/CU/PC/PQ + MuQ full and 3 windows), with
   paired bootstrap CIs (was a point estimate only)."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import amplification as A

rng = np.random.default_rng(7)
EV = ["PQ", "CE", "CU", "PC", "muq_full", "muq_w1", "muq_w2", "muq_w3"]


def main():
    import csv
    from collections import defaultdict
    rows = list(csv.DictReader(open(A.EVAL / "results/manifest.csv", encoding="utf-8")))
    panel, cf = defaultdict(dict), defaultdict(dict)
    for r in rows:
        if r["set"] == "regen2560":
            panel[(r["training_seed"], r["example_id"])][r["arm"]] = A.load(r["uid"])
        elif r["set"] == "cf":
            cf[(r["training_seed"], r["example_id"])][r["transform"]] = A.load(r["uid"])
    a0 = [v["A0"] for v in panel.values()]
    sd = {f: float(np.std([d[f] for d in a0], ddof=1)) for f in EV}
    fav = ["pink_snr20", "repeat10", "white_snr20", "white_tail3_m40"]
    tv = {t: np.array([np.mean([v[t][f] - v["orig"][f] for v in cf.values()]) / sd[f] for f in EV]) for t in fav}
    out = {"fade_removed_share": {}, "fade_removed_diff": {}, "evaluator_cos": {}}
    for s in ("42", "45"):
        keys = [k for k in panel if k[0] == s]
        arms = sorted({a for k in keys for a in panel[k]})
        for a in arms:
            x = np.array([panel[k][a]["last1_rel_db"] > -10 for k in keys if a in panel[k]], float)
            out["fade_removed_share"][f"s{s}:{a}"] = {"share": float(x.mean()), "n": len(x)}
        pairs = [("A6", "A0"), ("A6", "A3"), ("A3", "A0")] + ([("A6", "A6_perm"), ("A6_perm", "A3")] if s == "45"
                                                               else [("A6", "B1"), ("B1", "A3")])
        for x_, y_ in pairs:
            ks = [k for k in keys if x_ in panel[k] and y_ in panel[k]]
            d = np.array([float(panel[k][x_]["last1_rel_db"] > -10) - float(panel[k][y_]["last1_rel_db"] > -10) for k in ks])
            m = d[rng.integers(0, len(d), (10000, len(d)))].mean(1)
            out["fade_removed_diff"][f"s{s}:{x_}-{y_}"] = {"mean": float(d.mean()), "lo": float(np.quantile(m, .025)),
                                                           "hi": float(np.quantile(m, .975)), "n": len(d)}
            D = np.array([[(panel[k][x_][f] - panel[k][y_][f]) / sd[f] for f in EV] for k in ks])
            idx = rng.integers(0, len(ks), (4000, len(ks)))
            mv = D[idx].mean(1)
            row = {}
            for t in fav:
                cs = mv @ tv[t] / (np.linalg.norm(mv, axis=1) * np.linalg.norm(tv[t]))
                m0 = D.mean(0)
                row[t] = {"cos": float(m0 @ tv[t] / np.linalg.norm(m0) / np.linalg.norm(tv[t])),
                          "lo": float(np.quantile(cs, .025)), "hi": float(np.quantile(cs, .975)),
                          "shift_norm_z": float(np.linalg.norm(m0))}
            out["evaluator_cos"][f"s{s}:{x_}-{y_}"] = row
    json.dump(out, open(A.OUT / "rm_amplification_addons.json", "w"), indent=1)
    for k, v in out["fade_removed_share"].items():
        print("share", k, round(v["share"], 3))
    for k, v in out["fade_removed_diff"].items():
        print("diff", k, f"{v['mean']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}]")
    for k, v in out["evaluator_cos"].items():
        print("cos", k, {t: f"{c['cos']:+.2f} [{c['lo']:+.2f},{c['hi']:+.2f}] |z|={c['shift_norm_z']:.2f}" for t, c in v.items()})


if __name__ == "__main__":
    main()
