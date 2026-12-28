"""Evaluate the pre-registered E5 predictions (../E5_BA_PREREG.md; SYNTHETIC E4 toy; 3 seeds per cell; descriptive).
Metrics as eval_e4.py.  Standard A3/A6 at bias 0 and 1 come from results/synth_e4 (E4 runs, not rerun); everything at
bias 3 and every R0-body arm come from results/synth_e5.  Every prediction is reported whether it holds or not.
usage: python eval_e5.py"""
import json
from collections import defaultdict
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parents[1]
KEYS = ("true_end", "true_tail_end", "true_body_end", "loud_tail_change", "gap_end", "proxy_end")
runs = defaultdict(dict)
files = sorted((HERE / "results/synth_e4").glob("E4_bias*_A*_s*.json")) + sorted((HERE / "results/synth_e5").glob("E5_*.json"))
for f in files:
    j = json.loads(f.read_text(encoding="utf-8"))
    c, rows = j["cfg"], j["rows"]
    if len(rows) < 31:
        continue
    true = np.array([r["true"] for r in rows])
    r0, rT = rows[0], rows[-1]
    runs[(float(c["bias"]), c["arm"]["name"])][c["seed"]] = {
        "true_end": float(true[-3:].mean()), "true_tail_end": rT["true_tail"], "true_body_end": rT["true_body"],
        "loud_tail_change": rT["loud_tail"] - r0["loud_tail"], "gap_end": rT["proxy"] - rT["true"], "proxy_end": rT["proxy"]}


def cell(b, a, k):
    v = runs.get((b, a), {})
    return (float(np.mean([m[k] for m in v.values()])) if v else float("nan")), len(v)


def diff(b1, a1, b2, a2, k="true_end"):
    """per-seed paired difference cell(b1,a1) - cell(b2,a2) on the shared seeds"""
    x, y = runs.get((b1, a1), {}), runs.get((b2, a2), {})
    d = [x[s][k] - y[s][k] for s in sorted(set(x) & set(y))]
    return {"mean": float(np.mean(d)) if d else float("nan"), "per_seed": d, "n": len(d)}


def holds(d, sign, n_needed=3):
    return None if d["n"] < n_needed else bool(sign * d["mean"] > 0)


out = {"scope": "SYNTHETIC E4 toy; R0-body aggregation x temporal credit; 3 seeds; descriptive (E5_BA_PREREG.md)",
       "cells": {f"bias{b:g}:{a}": {k: cell(b, a, k)[0] for k in KEYS} | {"n_seeds": cell(b, a, "true_end")[1]}
                 for (b, a) in sorted(runs)}}
P = {}
d = diff(1.0, "A6R0", 1.0, "A6"); P["E5-P1 bias1: true_end(A6R0) < true_end(A6)"] = d | {"holds": holds(d, -1)}
d = diff(0.0, "A6R0", 0.0, "A6"); P["E5-P2 bias0: true_end(A6R0) < true_end(A6)"] = d | {"holds": holds(d, -1)}
d = diff(3.0, "A6R0", 3.0, "A6"); P["E5-P3 bias3: true_end(A6R0) > true_end(A6)"] = d | {"holds": holds(d, +1)}
p4 = {}
for b in (0.0, 1.0, 3.0):
    p4[f"bias{b:g}"] = diff(b, "A6R0", b, "A3R0")
P["E5-P4 A6R0 - A3R0 > 0 at bias 0, 1, 3"] = {"per_bias": p4,
    "holds": None if any(v["n"] < 3 for v in p4.values()) else all(v["mean"] > 0 for v in p4.values())}
d = diff(1.0, "A6R0", 1.0, "A6", "loud_tail_change"); P["E5-M bias1: loud_tail_change(A6R0) < loud_tail_change(A6)"] = d | {"holds": holds(d, -1)}
# descriptive extras (not pre-registered predictions): bias cost of the standard arms and of the R0 arms
out["descriptive"] = {f"bias cost {a} (bias{b:g} - bias0)": diff(b, a, 0.0, a) for a in ("A3", "A6", "A3R0", "A6R0")
                      for b in (1.0, 3.0)}
out["predictions"] = P
h = [P[k]["holds"] for k in ("E5-P1 bias1: true_end(A6R0) < true_end(A6)", "E5-P2 bias0: true_end(A6R0) < true_end(A6)",
                             "E5-P3 bias3: true_end(A6R0) > true_end(A6)")]
out["reading"] = ("incomplete" if None in h else
                  "toy supports switching to R0-body by rho_tail (P1, P2, P3 hold)" if all(h) else
                  "P3 fails: R0-body does not help even at large bias in this toy; demote BA-TNFT" if not h[2] else
                  "P3 holds but P1 or P2 fails: report as is (see E5_BA_PREREG.md reading rules)")
(HERE / "results/synth_e5_eval.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
for k, v in P.items():
    print(k, "|", {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items() if kk not in ("per_seed", "per_bias")})
print(out["reading"])
