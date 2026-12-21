"""T3 (update scale vs harmful direction) analysis for seed 46, per T3_PREREG sections 2, 3, 7, 9 and 10. REAL; CPU;
cached features only.
DISCLOSURE: T3_PREREG section 4 promised this script (t3_analysis.py) before any T3 data; it was NOT written in time.
It was written 2026-12-15 ~12:50 Taiwan time, AFTER the cluster CPU evaluation summary (which already showed
DMA6 - A3 PQ for seed 46) had been read. To limit researcher freedom it only (a) imports the frozen
factorial_analysis.py v3 functions (feats, emb, paired, div_contrast; sha256 checked at start), (b) applies the
section 2/7/9/10 thresholds verbatim (constants below), and (c) pairs each new cell only with the A3 / A6 that were
regenerated in the same job's panel (section 10 analysis correction).
Drift inputs: final-20 mean of `reference_deviation` from the training logs (A3 control = monday_budget2560_A3_s46).
Manifests: set dm_s46_pd (arms A3, A6, PDA6) and dm_s46_lr (arms A3, A6, DMA6). No clip / example ids in the output.
usage: python t3_analysis.py OUT.json LOGDIR MANIFEST [MANIFEST ...]"""
import csv, hashlib, json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
FA = HERE.parent / "factorial_analysis" / "factorial_analysis.py"
FA_SHA = "9d53c660c2944f24e188a813c98ebfde4cd786558d5b81709448567e9807f862"
if hashlib.sha256(FA.read_bytes()).hexdigest() != FA_SHA:
    raise SystemExit("factorial_analysis.py is not the frozen v3")
sys.path.insert(0, str(FA.parent))
import factorial_analysis as fa  # noqa: E402

EPS46 = 7.7e-4                       # section 10: target = seed-46 A3 control final-20 (7.7068e-4), two digits
BAND = (0.5 * EPS46, 2 * EPS46)      # section 10: [3.85e-4, 1.54e-3]
RATIO = (0.5, 2.0)                   # section 7 M2 / section 9 n3: X / A3 deviation ratio
H_OVER = (-0.05, -0.15)              # section 3: delta >= -0.05 and CI low > -0.15
H_DIR = (-0.10, 0.0)                 # section 3: delta < -0.10 and CI high < 0
JOBS = {"dm_s46_pd": ("PDA6", "dm_pd_lane1_s46_PDA6"), "dm_s46_lr": ("DMA6", "dm_lr_lane1_s46_DMA6")}
A3_LOG = "monday_budget2560_A3_s46_lane1"


def final20(logdir, name):
    rows = [json.loads(x) for x in open(Path(logdir) / name / "train_log.jsonl")]
    if len(rows) != 640:
        raise SystemExit(f"{name}: expected 640 updates, got {len(rows)}")
    return float(np.mean([r["reference_deviation"] for r in rows[-20:]]))


def reading(e):
    m, (lo, hi) = e["PQ"]["mean"], e["PQ"]["ci95"]
    if m >= H_OVER[0] and lo > H_OVER[1]:
        return "supports H-over"
    if m < H_DIR[0] and hi < H_DIR[1]:
        return "supports H-dir"
    return "uncertain"


def main(out, logdir, manifests):
    rows = [r for m in manifests for r in csv.DictReader(open(m, encoding="utf-8")) if r["set"] in JOBS]
    seen = set()
    for r in rows:
        k = (r["set"], r["arm"], r["example_id"])
        if k in seen:
            raise SystemExit("duplicate (set, arm, example) row")
        seen.add(k)
    F, E, G = {}, {}, {}
    for r in rows:
        key = (r["set"], r["arm"])
        F.setdefault(key, {})[r["example_id"]] = fa.feats(r)      # raises if any required cache is missing
        E.setdefault(key, {})[r["example_id"]] = fa.emb(r["uid"])
        G.setdefault(key, {})[r["example_id"]] = r.get("generation_seed")
    have_muq = all("MuQ_text_sim" in v for d in F.values() for v in d.values())
    if have_muq and "MuQ_text_sim" not in fa.REQUIRED:
        fa.REQUIRED.append("MuQ_text_sim")
    a3 = final20(logdir, A3_LOG)
    res = {"label": __doc__.splitlines()[0], "eps46": EPS46, "band": BAND, "A3_final20": a3, "cells": {},
           "per_arm_means": {}, "bootstrap": fa.B, "diversity_draws": fa.BD, "MuQ_included": have_muq}
    for st, (x, logname) in JOBS.items():
        if (st, x) not in F:
            continue
        d = final20(logdir, logname)
        ratio = d / a3
        matched = BAND[0] <= d <= BAND[1] and RATIO[0] <= ratio <= RATIO[1]
        cell = {"final20_deviation": d, "relative_to_eps46": d / EPS46, "ratio_to_A3": ratio, "drift_matched": matched}
        for ref in ("A3", "A6"):
            name = f"s46:{x}-{ref}"
            cell[f"{x}-{ref}"] = fa.paired(F[(st, x)], F[(st, ref)], name, G[(st, x)], G[(st, ref)])
            cell[f"div {x}-{ref}"] = fa.div_contrast(E[(st, x)], E[(st, ref)], name)
        e = cell[f"{x}-A3"]
        if e.get("same_generation_seed_frac") != 1.0:
            cell["reading"] = "not usable (generation seeds not all matched)"
        elif not matched:
            cell["reading"] = "drift match failed: reported, not used for H-over / H-dir"
        else:
            cell["reading"] = reading(e)
        res["cells"][x] = cell
        for arm in ("A3", "A6", x):
            res["per_arm_means"][f"{st}:{arm}"] = {k: float(np.mean([v[k] for v in F[(st, arm)].values()]))
                                                   for k in fa.REQUIRED} | {"n": len(F[(st, arm)])}
    usable = {x: c["reading"] for x, c in res["cells"].items() if c["drift_matched"]
              and not c["reading"].startswith("not usable")}
    if not usable:
        res["seed46_reading"] = "no matched cell"
    elif len(usable) == 1:
        (x, rd), = usable.items()
        res["seed46_reading"] = f"{rd} (only {x} matched; single seed)"
    else:
        rds = set(usable.values())
        res["seed46_reading"] = (rds.pop() if len(rds) == 1 else "uncertain (the two matched cells disagree)")
    Path(out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    for x, c in res["cells"].items():
        e = c[f"{x}-A3"]
        print(f"{x}: dev {c['final20_deviation']:.3e} ({c['relative_to_eps46']:.2f} eps46, ratio {c['ratio_to_A3']:.2f}) "
              f"matched={c['drift_matched']} PQ-A3 {e['PQ']['mean']:+.3f} {e['PQ']['ci95']} -> {c['reading']}")
    print("seed 46:", res["seed46_reading"])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
