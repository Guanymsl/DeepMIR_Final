"""Adaptive Reference V2 mechanical gate (PHASE2X_AR2_PREREG.md section 5). Reads only training_log.csv and val_m3.csv
of finished runs (the file layout of ext/<ID>/run/). Decides whether an s42 V2 arm earns the s43 / s44 replicates.
No thresholds are read from results; the constants below are the pre-registered ones.

Usage: python ext/analysis/p2x_ar2_gate.py ARM_RUN_DIR PI_CONTROL_RUN_DIR C1_CONTROL_RUN_DIR [OUT.json]
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

HI_FRAC_MAX = 0.05          # G1: fraction of rounds with c on the upper rail
LATE_SIGN_CHANGES_MAX = 15  # G1: sign changes of delta log c in rounds 101-200
LATE_RANGE_RATIO_MAX = 4.0  # G1: max c / min c in rounds 101-200
DRIFT_CEILING = 5.0         # G2: max window drift / delta in rounds 51-200
DRIFT_WINDOW = 10           # G2: trailing box window of the logged reference_deviation (prereg sections 2 and 4)
HI_RAIL_FRAC = 0.999        # G1: "on the upper rail" means c >= 0.999 * hi (prereg section 5)
M3_MARGIN = -0.05           # G3: arm - fixed c=1 mean val M3 at round 200 (paired by sample_id) must be >= this
RTOL = 1e-9


def _rows(p: Path) -> list[dict]:
    with open(p, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def c_and_drift(run: Path, delta: float, window: int = DRIFT_WINDOW) -> tuple[list[float], list[float]]:
    """c per round and the window drift / delta per round. Amendment A1 (before any V2 result): the drift is the
    trailing `window`-round box mean of the LOGGED reference_deviation (this round included; fewer rounds at the
    start), computed identically for every run. It is NOT the controller's own signal dual_D, which for pi_ema_db
    is the EMA and for the legacy PI control the box mean, so G2 compares like with like."""
    rows = _rows(run / "training_log.csv")
    d = [float(r["reference_deviation"]) for r in rows]
    box = [sum(d[max(0, i + 1 - window):i + 1]) / len(d[max(0, i + 1 - window):i + 1]) for i in range(len(d))]
    return ([float(r["reference_coefficient_used"]) for r in rows], [x / delta for x in box])


def sign_changes(c: list[float]) -> int:
    d = [math.log(y / x) for x, y in zip(c, c[1:])]
    d = [x for x in d if abs(x) > 1e-12]
    return sum(1 for x, y in zip(d, d[1:]) if x * y < 0)


def val_m3(run: Path, rnd: int) -> dict[str, float]:
    return {r["sample_id"]: float(r["m3"]) for r in _rows(run / "val_m3.csv") if int(r["round"]) == rnd}


def gate(arm: Path, pi_ctl: Path, c1_ctl: Path, *, delta: float, lo: float, hi: float, step_max: float,
         rounds: int = 200) -> dict:
    c, dr = c_and_drift(arm, delta)
    cp, dp = c_and_drift(pi_ctl, delta)
    late = c[100:rounds]
    g1 = {"rows": len(c), "c_min": min(c), "c_max": max(c), "in_bounds": all(lo - RTOL <= x <= hi + RTOL for x in c),
          "frac_on_hi": sum(1 for x in c if x >= HI_RAIL_FRAC * hi) / len(c),
          "max_abs_dlogc": max(abs(math.log(y / x)) for x, y in zip(c, c[1:])),
          "late_sign_changes": sign_changes(late), "late_range_ratio": max(late) / min(late)}
    g1["pass"] = bool(len(c) == rounds and g1["in_bounds"] and g1["frac_on_hi"] <= HI_FRAC_MAX
                      and g1["max_abs_dlogc"] <= step_max + 1e-9 and g1["late_sign_changes"] <= LATE_SIGN_CHANGES_MAX
                      and g1["late_range_ratio"] <= LATE_RANGE_RATIO_MAX)
    g2 = {"arm_max_drift_ratio": max(dr[50:rounds]), "pi_control_max_drift_ratio": max(dp[50:rounds]),
          "ceiling": DRIFT_CEILING}
    g2["pass"] = bool(g2["arm_max_drift_ratio"] <= DRIFT_CEILING and g2["arm_max_drift_ratio"] < g2["pi_control_max_drift_ratio"])
    a, b = val_m3(arm, rounds), val_m3(c1_ctl, rounds)
    ids = sorted(set(a) & set(b))
    g3 = {"n_paired": len(ids), "margin": M3_MARGIN,
          "mean_diff_vs_c1": (sum(a[i] - b[i] for i in ids) / len(ids)) if ids else None}
    g3["pass"] = bool(ids and len(ids) == len(a) == len(b) and g3["mean_diff_vs_c1"] >= M3_MARGIN)
    return {"G1_c_stability": g1, "G2_drift_tracking": g2, "G3_m3_non_inferior_to_c1": g3,
            "deploy_s43_s44": bool(g1["pass"] and g2["pass"] and g3["pass"])}


if __name__ == "__main__":
    arm = Path(sys.argv[1])
    import yaml
    a = yaml.safe_load((arm / "resolved_config.yaml").read_text(encoding="utf-8"))["train"]["ext"]["adaptive_reference"]
    out = gate(arm, Path(sys.argv[2]), Path(sys.argv[3]), delta=a["delta"], lo=a["lo"], hi=a["hi"],
               step_max=a["step_max"])
    text = json.dumps(out, indent=1)
    if len(sys.argv) > 4:
        Path(sys.argv[4]).write_text(text, encoding="utf-8")
    print(text)
