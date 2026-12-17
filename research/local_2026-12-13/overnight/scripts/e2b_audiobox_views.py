"""E2b: independent quality model (Audiobox Aesthetics, scored earlier on the cluster, read-only)
on the same regen clips, split into full / 0-24 s / 24-30 s views. Paired by prompt within seed."""
import json
import numpy as np
from common import RES, write

rng = np.random.default_rng(13)
A = json.loads((RES / "audiobox_existing.json").read_text(encoding="utf-8"))
out = {}
for view in ("full", "crop0_24", "crop24_30"):
    for seed in ("s42", "s45"):
        tab = {k.split("_", 1)[1]: {x["example_id"]: x for x in v} for k, v in A[view].items() if k.startswith(seed + "_")}
        for a, b in (("budget2560_A6", "budget2560_A3"), ("budget2560_A6", "base"), ("budget2560_A3", "base"),
                     ("budget2560_A6", "budget2560_A6_perm"), ("budget2560_B1", "budget2560_A3")):
            if a not in tab or b not in tab:
                continue
            ids = sorted(set(tab[a]) & set(tab[b]))
            for ax in ("PQ", "CE", "CU", "PC"):
                d = np.array([tab[a][i][ax] - tab[b][i][ax] for i in ids])
                bs = [rng.choice(d, len(d)).mean() for _ in range(4000)]
                out[f"{view}|{seed}|{a.replace('budget2560_','')}-{b.replace('budget2560_','')}|{ax}"] = {
                    "mean": float(d.mean()), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                    "pos": int((d > 0).sum()), "n": len(d)}
write(RES / "e2b_audiobox_views.json", out)
for k, v in out.items():
    if "A6-A3" in k or "A6-A6_perm" in k:
        print(f"{k:38s} {v['mean']:+.3f} [{v['ci95'][0]:+.3f},{v['ci95'][1]:+.3f}] {v['pos']}/{v['n']}")
