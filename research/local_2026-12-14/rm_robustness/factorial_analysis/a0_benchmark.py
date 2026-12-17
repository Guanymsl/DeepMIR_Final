"""True-A0 common benchmark on the 24 development prompts (REAL; descriptive, not a pre-registered test; no threshold).
Arms per training seed: A0 (all LoRA B = 0, i.e. the untrained ACE-Step), A3, A6 and, where available, R0A6 / R0A3 /
other factorial arms.  Seed 46: A0 from set fact_ref_s46 (measurement job), A3 / A6 / R0A6 from set fact_s46 (the
measurement job's A3 / A6 WAVs are byte-identical to these).  Seed 42: set meas_s42 (A0 / A3 / A6, RTX 5070 Ti).
Features and statistics are those of factorial_analysis.py v3 (imported unchanged): Audiobox CE / CU / PC / PQ,
RM mean / body 0-24 s / tail 24-30 s, fade-cancel, trailing silence, MuQ across-prompt diversity; paired prompt
bootstrap (B = 10000, per-contrast RNG) and diversity bootstrap / label-swap permutation (2000).  Contrasts: every arm
minus A0 per seed, A6 - A3 per seed, and the seed-pooled X - A0 (prompts resampled jointly; per-prompt differences
averaged over the two seeds).  Every paired contrast must have identical generation seeds for all prompts.
No clip or example identifiers in the output.
usage: python a0_benchmark.py OUT.json MANIFEST [MANIFEST ...]"""
import csv, json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import factorial_analysis as fa  # noqa: E402

SEEDS = {46: {"A0": "fact_ref_s46", "*": "fact_s46"}, 42: {"*": "meas_s42"}}


def main(out, manifests):
    rows = [r for m in manifests for r in csv.DictReader(open(m, encoding="utf-8")) if r.get("transform", "orig") == "orig"]
    F, E, G = {}, {}, {}
    for s, sets in SEEDS.items():
        for r in rows:
            arm = r["arm"]
            if r["set"] != sets.get(arm, sets["*"]):
                continue
            k = (s, arm)
            F.setdefault(k, {})[r["example_id"]] = fa.feats(r)
            E.setdefault(k, {})[r["example_id"]] = fa.emb(r["uid"])
            G.setdefault(k, {})[r["example_id"]] = r.get("generation_seed")
    for k, v in F.items():
        if len(v) != 24:
            raise SystemExit(f"{k}: {len(v)} rows (expected 24)")
    res = {"label": "REAL; 24 development prompts; true A0 common benchmark (descriptive)", "B": fa.B, "B_div": fa.BD,
           "arms": {}, "paired": {}, "pooled": {}, "diversity": {}}
    for (s, a), d in sorted(F.items()):
        res["arms"][f"{a}_s{s}"] = {k: float(np.mean([v[k] for v in d.values()])) for k in fa.REQUIRED}
        Y = np.stack(list(E[(s, a)].values()))
        res["diversity"][f"{a}_s{s}"] = fa.div(Y, np.arange(len(Y)))
    for s in SEEDS:
        arms = sorted(a for (t, a) in F if t == s)
        pairs = [(a, "A0") for a in arms if a != "A0"] + ([("A6", "A3")] if {"A3", "A6"} <= set(arms) else [])
        for x, y in pairs:
            name = f"{x} - {y} (s{s})"
            e = fa.paired(F[(s, x)], F[(s, y)], "a0bench:" + name, G[(s, x)], G[(s, y)])
            if e["same_generation_seed_frac"] != 1.0:
                raise SystemExit(f"{name}: generation seeds differ")
            res["paired"][name] = e
            res["paired"][name]["diversity"] = fa.div_contrast(E[(s, x)], E[(s, y)], "a0bench:" + name)
    for x, y in (("A3", "A0"), ("A6", "A0"), ("A6", "A3")):
        ids = sorted(set.intersection(*[set(F[(s, a)]) for s in SEEDS for a in (x, y)]))
        rng = fa.rng_for(f"a0bench:pooled:{x}-{y}")
        boot = rng.integers(0, len(ids), size=(fa.B, len(ids)))
        e = {"n_prompts": len(ids)}
        for k in fa.REQUIRED:
            d = np.mean([[F[(s, x)][i][k] - F[(s, y)][i][k] for i in ids] for s in SEEDS], 0)
            bs = d[boot].mean(1)
            e[k] = {"mean": float(d.mean()), "ci95": [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))]}
        res["pooled"][f"{x} - {y} (s46+s42)"] = e
    Path(out).write_text(json.dumps(res, indent=1))
    for k, v in res["pooled"].items():
        print(k, {m: (round(v[m]["mean"], 3), [round(c, 3) for c in v[m]["ci95"]]) for m in ("PQ", "CE", "CU", "PC", "RM_tail6")})


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
