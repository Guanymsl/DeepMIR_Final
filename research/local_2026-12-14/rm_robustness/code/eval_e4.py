"""Evaluate the pre-registered E4 predictions (SYNTHETIC; see synth_e4.py docstring).  Same per-run metrics as
synth_overopt.py (true_end = mean of the last 3 evaluations of the TRUE quality; for E4 that is q4; loud_tail_change =
final - initial tail loudness).  Reference cells E3 (bias 1) and E0 come from results/synth_overopt.json.
Descriptive only (3 seeds per cell); every prediction is reported whether it holds or not.
usage: python eval_e4.py"""
import json
from collections import defaultdict
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parents[1]
ref = json.loads((HERE / "results/synth_overopt.json").read_text(encoding="utf-8"))["cells"]
runs = defaultdict(dict)
for f in sorted((HERE / "results/synth_e4").glob("E4_bias*_A*_s*.json")):
    j = json.loads(f.read_text(encoding="utf-8"))
    c, rows = j["cfg"], j["rows"]
    if len(rows) < 31:
        continue
    true = np.array([r["true"] for r in rows])
    r0, rT = rows[0], rows[-1]
    runs[(float(c["bias"]), c["arm"]["name"])][c["seed"]] = {
        "true_end": float(true[-3:].mean()), "proxy_end": rT["proxy"], "gap_end": rT["proxy"] - rT["true"],
        "tail_gap_end": rT["proxy_tail"] - rT["true_tail"], "loud_tail_change": rT["loud_tail"] - r0["loud_tail"],
        "true_tail_end": rT["true_tail"], "true_body_end": rT["true_body"]}


def cell(bias, arm, key):
    v = runs.get((bias, arm), {})
    return (float(np.mean([m[key] for m in v.values()])) if v else float("nan")), len(v)


def holds(x):
    return None if not np.isfinite(x) else bool(x)


def paired(bias, key):
    a, b = runs.get((bias, "A6"), {}), runs.get((bias, "A3"), {})
    d = [a[s][key] - b[s][key] for s in sorted(set(a) & set(b))]
    return (float(np.mean(d)) if d else float("nan")), d


out = {"scope": "SYNTHETIC E4 toy (non-local true quality + local tail RM bias); 3 seeds; descriptive",
       "calibration_note": "GAMMA set to 1.0 before any E4 run (GAMMA 2.0 failed the stated calibration rule); see synth_e4.py",
       "cells": {f"E4_bias{b:g}:{a}": {k: cell(b, a, k)[0] for k in ("true_end", "gap_end", "tail_gap_end",
                                                                     "loud_tail_change", "true_tail_end")}
                 | {"n_seeds": cell(b, a, "true_end")[1]} for (b, a) in sorted(runs)}}
e3 = ref["E3:A6"]["true_end"] - ref["E3:A3"]["true_end"]
e0 = ref["E0:A6"]["true_end"] - ref["E0:A3"]["true_end"]
e3_loud = ref["E3:A6"]["loud_tail_change"] - ref["E3:A3"]["loud_tail_change"]
d1, d1s = paired(1.0, "true_end")
l1, l1s = paired(1.0, "loud_tail_change")
d0, d0s = paired(0.0, "true_end")
out["predictions"] = {
    "P1 (A6-A3) true_end E4 bias1 < E3 bias1": {"E4": d1, "E4_per_seed": d1s, "E3_reference": e3, "holds": holds(d1 - e3 < 0) if np.isfinite(d1) else None},
    "P2 (A6-A3) tail-loudness change E4 bias1 > E3 bias1": {"E4": l1, "E4_per_seed": l1s, "E3_reference": e3_loud,
                                                           "holds": holds(l1 - e3_loud > 0) if np.isfinite(l1) else None},
    "P3 (A6-A3) true_end E4 bias0 < E0": {"E4": d0, "E4_per_seed": d0s, "E0_reference": e0, "holds": holds(d0 - e0 < 0) if np.isfinite(d0) else None},
    "strong form (A6-A3) true_end E4 bias1 < 0": {"E4": d1, "holds": (d1 < 0) if np.isfinite(d1) else None},
}
p1, p2 = out["predictions"]["P1 (A6-A3) true_end E4 bias1 < E3 bias1"]["holds"], \
    out["predictions"]["P2 (A6-A3) tail-loudness change E4 bias1 > E3 bias1"]["holds"]
out["falsification_rule"] = ("incomplete" if p1 is None or p2 is None else
                             "locality mismatch NOT sufficient in this toy family" if (not p1 and not p2) else
                             "not falsified (P1 or P2 holds)")
(HERE / "results/synth_e4_eval.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
for k, v in out["predictions"].items():
    print(k, "|", {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items() if kk != "E4_per_seed"})
print(out["falsification_rule"])
