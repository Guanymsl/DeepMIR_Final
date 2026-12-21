"""Expr4 Phase 3 Extension: matched-effective-update ANALYSIS (type `p3e_matched`; CPU only; ANALYSIS ONLY, no training, no
generation, no model, no GPU, no selection of any checkpoint). See phase3/docs/P3E_PREREG.md section 8.

Question: do the arms (and Phase 2 NFT runs) differ at matched OPTIMISATION PROGRESS rather than at matched update COUNT?
Updates are not comparable across recipes (LR 4e-5 vs 1e-4, 4 vs 1 prompts, EMA, c_ref): the same number of updates can
move the LoRA very differently. Per saved checkpoint (read-only) of every series this item computes four progress axes:
  updates     the round number (the usual axis);
  drift       ||theta_t - theta_0||_2 over the LoRA parameters (fp32 differences, fp64 norm; theta_0 = the run's round-0 LoRA);
  dw_fro      sum over LoRA modules of ||(alpha / r) B A||_F (the effective weight change, p3_math.delta_w_fro);
  path        cumulative AdamW path length: sum of ||theta_t - theta_{t-1}||. Exact when the run logged `p3_update_norm`
              per update (Phase 3), otherwise the sum of checkpoint-to-checkpoint distances (a LOWER bound; labelled);
and, from the optimizer state saved in the checkpoint, the AdamW effective step
  adam_eff    ||lr * m_hat / (sqrt(v_hat) + eps)||_2 (bias-corrected first / second moments at that checkpoint; the step
              AdamW would take if the next gradient equalled the running mean direction: a state-based magnitude, not a
              logged update).
Outcome curves come from records that already exist (never recomputed here): the Phase 3 p3_val_summary.json (validation
M3 of the raw / EMA weights, the unified fixed-bank drift D_mean) and, for Phase 2 runs, val_m3.csv (mean M3 of the raw
weights). A comparison of series A and B on one axis is reported ONLY inside the axis range both series cover (linear
interpolation of the outcome on that axis, no extrapolation; outside = NA). Each series is one training seed: differences
are descriptions of single runs, never evidence of a recipe effect, and the matched-drift comparison does not control the
direction of the displacement.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

import common as C
import train as T
from ext import p3_math as M
from ext import result

KEYS = {"id", "type", "question", "series", "grid_points", "minutes_estimate", "controller", "expected", "notes"}
AXES = ("updates", "drift", "dw_fro", "path", "adam_eff")
OUTCOMES = ("m3_raw", "m3_ema", "d_mean_raw", "d_mean_ema")


def adam_effective_step(opt_sd: dict, lr: float | None = None) -> float | None:
    """||lr m_hat / (sqrt(v_hat) + eps)||_2 over every parameter with Adam moments; None when the state has none."""
    groups = opt_sd.get("param_groups") or []
    st = opt_sd.get("state") or {}
    if not groups or not st:
        return None
    g = groups[0]
    b1, b2 = (float(x) for x in g["betas"])
    eps, lr = float(g["eps"]), float(g["lr"] if lr is None else lr)
    tot = 0.0
    for s in st.values():
        if "exp_avg" not in s:
            continue
        t = float(s["step"]) if hasattr(s["step"], "item") else float(s["step"])
        if t <= 0:
            continue
        mh = s["exp_avg"].double() / (1.0 - b1 ** t)
        vh = s["exp_avg_sq"].double() / (1.0 - b2 ** t)
        tot += float((lr * mh / (vh.sqrt() + eps)).square().sum())
    return math.sqrt(tot)


def interp(xs, ys, x: float):
    """Linear interpolation inside [min xs, max xs]; None outside / on a degenerate series. xs must be increasing
    after sorting (ties keep the later point)."""
    pts = sorted((float(a), float(b)) for a, b in zip(xs, ys) if a is not None and b is not None
                 and math.isfinite(float(a)) and math.isfinite(float(b)))
    if len(pts) < 2:
        return None
    ax = np.array([p[0] for p in pts])
    ay = np.array([p[1] for p in pts])
    if x < ax[0] or x > ax[-1]:
        return None
    return float(np.interp(x, ax, ay))


def matched_table(a: dict, b: dict, axis: str, outcome: str, points: int = 8) -> dict:
    """Compare series a and b on one axis at `points` equally spaced axis values inside the common range. Each series is
    {"x": {axis: [..]}, "y": {outcome: [..]}} with the lists aligned per checkpoint."""
    xa, xb = a["x"].get(axis, []), b["x"].get(axis, [])
    ya, yb = a["y"].get(outcome, []), b["y"].get(outcome, [])
    pa = [(x, y) for x, y in zip(xa, ya) if x is not None and y is not None]
    pb = [(x, y) for x, y in zip(xb, yb) if x is not None and y is not None]
    if len(pa) < 2 or len(pb) < 2:
        return {"status": "NA", "reason": "fewer than two checkpoints with this axis and outcome", "rows": []}
    lo = max(min(p[0] for p in pa), min(p[0] for p in pb))
    hi = min(max(p[0] for p in pa), max(p[0] for p in pb))
    if not hi > lo:
        return {"status": "NA", "reason": "no common range on this axis", "range_a": [min(p[0] for p in pa), max(p[0] for p in pa)],
                "range_b": [min(p[0] for p in pb), max(p[0] for p in pb)], "rows": []}
    rows = []
    for x in np.linspace(lo, hi, int(points)):
        va = interp([p[0] for p in pa], [p[1] for p in pa], float(x))
        vb = interp([p[0] for p in pb], [p[1] for p in pb], float(x))
        rows.append({"x": float(x), "a": va, "b": vb, "b_minus_a": None if va is None or vb is None else vb - va})
    return {"status": "OK", "range": [float(lo), float(hi)], "rows": rows}


def inverse_updates(series: dict, axis: str, level: float):
    """Updates at which the series first reaches axis value `level` (linear interpolation; None when never)."""
    xs, us = series["x"].get(axis, []), series["x"]["updates"]
    pts = sorted((float(u), float(x)) for u, x in zip(us, xs) if x is not None)
    for (u0, x0), (u1, x1) in zip(pts, pts[1:]):
        if x0 <= level <= x1 and x1 > x0:
            return u0 + (level - x0) / (x1 - x0) * (u1 - u0)
    return None


# ---------------------------------------------------------------------------------------------------- series IO
def _ckpt_rounds(run: Path) -> dict[int, Path]:
    out = {}
    for d in sorted((run / "checkpoints").glob("round_*")) if (run / "checkpoints").is_dir() else []:
        meta = T.complete_checkpoint(d)
        if meta:
            out[int(meta["round"])] = d
    return out


def load_series(root: Path, spec: dict, log=print) -> dict:
    """One series: checkpoints of `run` (plus `earlier_runs`, e.g. the original u<=50 folder of a forked extension, for
    rounds the fork does not hold) read-only. Returns {"name", "rounds", "x": {axis: [...]}, "y": {outcome: [...]}, ...}."""
    runs = [root / r for r in ([spec["run"]] + list(spec.get("earlier_runs") or []))]
    cks = {}
    for rd in reversed(runs):                       # the first listed run wins when a round is in several
        for r, d in _ckpt_rounds(rd).items():
            cks[r] = d
    if not cks:
        raise FileNotFoundError(f"{spec['name']}: no complete checkpoint under {spec['run']}")
    ref_round = 0 if 0 in cks else min(cks)
    theta0 = torch.load(cks[ref_round] / "state.pt", map_location="cpu", weights_only=False)["lora"]
    rounds = sorted(r for r in cks if r >= ref_round)
    scale = float(spec.get("lora_scale", 1.0))
    rows, prev, path_lb = [], theta0, 0.0
    for r in rounds:
        sd = torch.load(cks[r] / "state.pt", map_location="cpu", weights_only=False)
        th = sd["lora"]
        step = M.l2_diff(th, prev) if r != ref_round else 0.0
        path_lb += step
        rows.append({"round": r, "drift": M.l2_diff(th, theta0), "dw_fro": M.delta_w_fro(th, scale)["delta_w_fro"],
                     "path_lb": path_lb, "adam_eff": adam_effective_step(sd.get("optimizer") or {}),
                     "lr": float(sd.get("lr") or 0.0)})
        prev = th
    # exact path from the per-update norms of Phase 3 logs (every listed run, rounds 1..)
    norms = {}
    for rd in reversed(runs):
        f = rd / "training_log.csv"
        if f.is_file():
            for x in C.read_csv(f):
                v = x.get("p3_update_norm")
                if v not in (None, ""):
                    norms[int(x["round"])] = float(v)
    for row in rows:
        have = [norms.get(i) for i in range(1, row["round"] + 1)]
        row["path_exact"] = float(sum(v for v in have if v is not None and math.isfinite(v))) \
            if row["round"] > 0 and all(v is not None for v in have) else (0.0 if row["round"] == 0 else None)
    y = {k: {} for k in OUTCOMES}
    for rd in reversed(runs):
        j = C.read_json(rd / "p3_val_summary.json")
        for r, v in ((j or {}).get("rounds") or {}).items():
            for tag in ("raw", "ema"):
                if tag in v:
                    y[f"m3_{tag}"][int(r)] = v[tag]["means"].get("m3")
                    y[f"d_mean_{tag}"][int(r)] = v[tag].get("drift")
        f = rd / "val_m3.csv"
        if j is None and f.is_file():                           # Phase 2 run: mean M3 of the raw weights per round
            by = {}
            for x in C.read_csv(f):
                if x.get("m3") not in (None, ""):
                    by.setdefault(int(x["round"]), []).append(float(x["m3"]))
            for r, v in by.items():
                y["m3_raw"][r] = float(np.mean(v))
    use_path = "path_exact" if all(r["path_exact"] is not None for r in rows) else "path_lb"
    ser = {"name": spec["name"], "label": spec.get("label", spec["name"]), "rounds": rounds,
           "path_kind": "exact (logged p3_update_norm)" if use_path == "path_exact" else "lower bound (checkpoint distances)",
           "x": {"updates": [float(r["round"]) for r in rows], "drift": [r["drift"] for r in rows],
                 "dw_fro": [r["dw_fro"] for r in rows], "path": [r[use_path] for r in rows],
                 "adam_eff": [r["adam_eff"] for r in rows]},
           "y": {k: [y[k].get(r) for r in rounds] for k in OUTCOMES}, "rows": rows}
    log(f"series {ser['name']}: {len(rounds)} checkpoints, drift {rows[-1]['drift']:.4g} at update {rounds[-1]}")
    return ser


def run(cfg: dict, exp: dict, out, log=None) -> dict:
    """p3e_matched. exp: series = [{name, label, run, earlier_runs?, lora_scale?}], pairs = [[a, b], ...] optional."""
    import json
    bad = sorted(set(exp) - KEYS)
    if bad:
        raise ValueError(f"{exp.get('id')}: unknown keys {bad}")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    log = log or C.Log(out / "p3e_matched.log")
    root = C.root(cfg)
    series = {}
    notes, failed = [], []
    for spec in exp["series"]:
        try:
            series[spec["name"]] = load_series(root, spec, log)
        except FileNotFoundError as e:
            notes.append(f"{spec['name']}: not available ({e}); omitted (NA)")
    names = sorted(series)
    pts = int(exp.get("grid_points", 8))
    comps = {}
    for i, na in enumerate(names):
        for nb in names[i + 1:]:
            for axis in AXES:
                for oc in OUTCOMES:
                    t = matched_table(series[na], series[nb], axis, oc, pts)
                    if t["status"] == "OK":
                        comps[f"{na}__vs__{nb}__{axis}__{oc}"] = t
    speed = {}
    for na in names:
        # updates needed to reach each drift level that the first series (the reference run) reaches at its checkpoints
        speed[na] = {f"drift_{lv:.3g}": inverse_updates(series[na], "drift", lv)
                     for lv in sorted({x for s in series.values() for x in s["x"]["drift"][1:]})[:12]}
    rep = {"status": "analysis only: no training, generation, model or GPU; selects no checkpoint",
           "series": {n: {k: v for k, v in s.items() if k != "rows"} for n, s in series.items()},
           "rows": {n: s["rows"] for n, s in series.items()}, "comparisons": comps, "updates_to_reach_drift": speed,
           "labels": ["each series is one training run (one seed): descriptions, not recipe effects",
                      "outside the common axis range a comparison is NA (no extrapolation)",
                      "matched drift does not control the direction of the displacement"], "notes": notes}
    (out / "p3e_matched.json").write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    flat = [{"series": n, **{k: r.get(k) for k in ("round", "drift", "dw_fro", "path_lb", "path_exact", "adam_eff")}}
            for n, s in series.items() for r in s["rows"]]
    C.write_csv(out / "p3e_matched_rows.csv", flat, ["series", "round", "drift", "dw_fro", "path_lb", "path_exact",
                                                     "adam_eff"])
    if not series:
        failed.append("no_series")
    return result({"series": len(series)}, {"series": len(exp["series"]) - len(notes)}, failed, notes,
                  [out / "p3e_matched.json", out / "p3e_matched_rows.csv"])
