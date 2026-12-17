"""Learning-rate screening v2: per-run training-log flags and the pre-declared selection rule (dev_screen_instr only).

v2 (2026-12-15, written before any screening data exist; fixes the 8 points of math/ddpo_vs_nft/FAIR_COMPARISON_SPEC.md §7):
  * a missing guard result makes a run INELIGIBLE (v1 treated it as passing);
  * NOT_MOVING runs are never selected; if every eligible run is NOT_MOVING no lr is selected and the report says
    "no lr moved the policy" (v1 docstring contradicted itself; the code already did this);
  * the tie rule compares the best run with EVERY other moving run: all runs whose paired 95% CI against the best
    includes 0 are "tied", and the smallest lr among the best and its ties is selected (v1 looked only at the runner-up);
  * the A3 first window is updates 2-21 (update 1 has deviation 0 because LoRA B = 0 at init);
  * TOO_SHORT (< 40 logged updates -> ineligible) is listed here;
  * split name dev_screen_instr (78 instrumental prompts under instrumental_filter_v2, all of them, k = 0).
v2.1 (2026-12-15 23:40, after the independent batch review, still before any screening data): fail-closed on
  non-finite deltas (NAN_DELTA), unequal delta lengths (UNPAIRED), runs shorter than the planned updates (INCOMPLETE),
  missing deviation / KL columns (MISSING_METRIC); windows are chosen by update number, not by row position
  (duplicate rows keep the last copy); guard_ok may be any bool type (numpy bools included).
Units: the A3 thresholds are reference velocity-MSE, the A1 thresholds are DDPO reference transition KL. These are
different quantities and NO conversion between them is valid (DDPO_VS_NFT.md §6.1), so the flags are per method and not
symmetric; a common-scale deviation report (FAIR_COMPARISON_SPEC §4.5) is required next to them. The A1 branch has not
been checked on real logs (the 30-s exports lack KL / clip columns).

Training-log flags (train_log.jsonl of one screening run, 160 updates by default):
  ABORTED       abort.json exists (20-update mean reference deviation > 0.05; for A1 the wrapper logs the DDPO
                reference transition KL in that field) or a non-finite loss/gradient stopped the run
  TOO_SHORT     fewer than 40 logged updates
  INCOMPLETE    last logged update < the planned number of updates (default 160)
  MISSING_METRIC  the deviation (A3) or KL (A1) column is absent in either window
  NOT_MOVING    A3: mean reference_deviation over the last 20 updates < 1.2 x its mean over updates 2-21.
                A1: mean transition KL over the last 20 updates < 2e-4 AND clip fraction == 0.
  UNSTABLE      A3: last-20 mean reference_deviation > 0.02 or saturation_ratio > 0.5;
                A1: last-20 mean KL > 0.02 or clip fraction > 0.5.
Selection (dev_screen_instr scores of the team RM, paired by prompt and gen seed against A0):
  eligible = guard_ok is True (explicit) and none of ABORTED / UNSTABLE / TOO_SHORT / INCOMPLETE / MISSING_METRIC,
             deltas finite and all of the same length;
  moving = eligible and not NOT_MOVING; best = largest mean paired delta-RM among moving runs;
  tied = moving runs whose paired 95% CI of (best - run) includes 0; selected = smallest lr among {best} + tied.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

NFT_FLOOR_RATIO = 1.2
DDPO_KL_MOVING = 2e-4
UNSTABLE_REFDEV = 0.02
UNSTABLE_KL = 0.02
UNSTABLE_CLIP = 0.5
UNSTABLE_SAT = 0.5
BLOCKING = ("ABORTED", "UNSTABLE", "TOO_SHORT", "INCOMPLETE", "MISSING_METRIC")


def read_log(run_dir) -> list[dict]:
    rows = []
    p = Path(run_dir) / "train_log.jsonl"
    for line in p.read_text().splitlines() if p.exists() else []:
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    by = {}
    for r in rows:
        if isinstance(r, dict) and isinstance(r.get("update"), (int, float)):
            by[int(r["update"])] = r          # duplicate rows: the last copy wins
    return [by[u] for u in sorted(by)]


def _mean(rows, key):
    v = [r[key] for r in rows if r.get(key) is not None and math.isfinite(r[key])]
    return float(np.mean(v)) if v else None


def flags(rows: list[dict], arm: str, aborted: bool = False, planned_updates: int = 160) -> dict:
    by = {int(r["update"]): r for r in rows if isinstance(r.get("update"), (int, float))}   # last copy wins
    rows = [by[u] for u in sorted(by)]
    out = {"updates": len(rows), "flags": []}
    if aborted:
        out["flags"].append("ABORTED")
    if len(rows) < 40:
        out["flags"].append("TOO_SHORT")
        return out
    if rows[-1]["update"] < planned_updates:
        out["flags"].append("INCOMPLETE")
    u_last = rows[-1]["update"]
    first = [r for r in rows if 1 <= r["update"] <= 20]
    first_a3 = [r for r in rows if 2 <= r["update"] <= 21]   # update 1 has zero deviation (LoRA B = 0)
    last = [r for r in rows if r["update"] > u_last - 20]
    out["R_mean_first20"], out["R_mean_last20"] = _mean(first, "R_mean"), _mean(last, "R_mean")
    out["gradient_norm_last20"] = _mean(last, "gradient_norm")
    if arm == "A3":
        a, b = _mean(first_a3, "reference_deviation"), _mean(last, "reference_deviation")
        out.update(refdev_first20=a, refdev_last20=b, saturation_last20=_mean(last, "saturation_ratio"))
        if a is None or b is None:
            out["flags"].append("MISSING_METRIC")
        if a and b is not None and b < NFT_FLOOR_RATIO * a:
            out["flags"].append("NOT_MOVING")
        if (b or 0) > UNSTABLE_REFDEV or (out["saturation_last20"] or 0) > UNSTABLE_SAT:
            out["flags"].append("UNSTABLE")
    elif arm == "A1":
        kl, clip = _mean(last, "ddpo_reference_transition_kl"), _mean(last, "ddpo_clip_fraction")
        out.update(kl_last20=kl, clip_fraction_last20=clip,
                   ratio_outside_last20=_mean(last, "ddpo_ratio_outside_fraction"))
        if kl is None or clip is None:
            out["flags"].append("MISSING_METRIC")
        if kl is not None and kl < DDPO_KL_MOVING and (clip or 0) == 0:
            out["flags"].append("NOT_MOVING")
        if (kl or 0) > UNSTABLE_KL or (clip or 0) > UNSTABLE_CLIP:
            out["flags"].append("UNSTABLE")
    else:
        raise ValueError(arm)
    return out


def summarize_run(run_dir, arm, planned_updates: int = 160) -> dict:
    run_dir = Path(run_dir)
    return flags(read_log(run_dir), arm, aborted=(run_dir / "abort.json").exists(), planned_updates=planned_updates)


def paired_ci(delta, B=10000, seed=20261215):
    d = np.asarray(delta, float)
    rng = np.random.default_rng(seed)
    m = d[rng.integers(0, len(d), (B, len(d)))].mean(1)
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def select_lr(runs: dict, B=10000) -> dict:
    """runs: {lr: {"flags": [...], "delta": per-prompt paired team-RM deltas vs A0 (same prompt order),
    "guard_ok": bool (required)}}. Implements the v2 selection rule in the module docstring."""
    def gbool(v):
        return isinstance(v, (bool, np.bool_))
    missing = sorted(lr for lr, r in runs.items() if not gbool(r.get("guard_ok")))
    lens = {lr: len(r.get("delta", [])) for lr, r in runs.items()}
    unpaired = len(set(lens.values())) > 1
    bad = set(BLOCKING)
    def finite(r):
        d = np.asarray(r.get("delta", []), float)
        return d.size > 0 and bool(np.all(np.isfinite(d)))
    nan_runs = sorted(lr for lr, r in runs.items() if not finite(r))
    elig = {lr: r for lr, r in runs.items() if gbool(r.get("guard_ok")) and bool(r["guard_ok"])
            and not bad & set(r["flags"]) and finite(r)}
    base = {k: v for k, v in (("guard_missing", missing), ("non_finite_delta", nan_runs)) if v}
    if unpaired:
        return {**base, "selected": None, "reason": f"UNPAIRED: delta lengths differ {lens}"}
    if not elig:
        return {**base, "selected": None, "reason": "no eligible run"}
    moving = {lr: r for lr, r in elig.items() if "NOT_MOVING" not in r["flags"]}
    if not moving:
        return {**base, "selected": None, "reason": "no lr moved the policy (all NOT_MOVING)"}
    ranked = sorted(moving, key=lambda lr: -float(np.mean(moving[lr]["delta"])))
    best = ranked[0]
    out = {**base, "ranked": ranked, "means": {lr: float(np.mean(moving[lr]["delta"])) for lr in ranked}, "vs_best": {}}
    tied = []
    for lr in ranked[1:]:
        diff = np.asarray(moving[best]["delta"]) - np.asarray(moving[lr]["delta"])
        m, lo, hi = paired_ci(diff, B)
        out["vs_best"][lr] = [m, lo, hi]
        if lo <= 0:
            tied.append(lr)
    out["tied_with_best"] = tied
    sel = min([best] + tied, key=float)
    if sel != best:
        out["reason"] = "runs tied with the best (CI includes 0) -> smallest lr among them"
    out["selected"] = sel
    return out
