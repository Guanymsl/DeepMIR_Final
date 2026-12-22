"""P1-B: EMA dynamics (analysis only; the preregistered EMA result stays primary).

Phase 3 EMA: ema <- .99 ema + .01 theta per optimizer step, constant, no warm-up, init = theta_0 (expr4/ext/p3_math.py:15,
p3_train.py:58). train_variant has an optional warm-up decay_s = min((1 + s)/(10 + s), beta) (train_variant.py:370-410).

  A THEOREM  init residual beta^n; memory 1/(1 - beta); ramp theta_s = s v: EMA_n / raw_n = 1 - beta(1 - beta^n)/(n(1 - beta));
             steady-state lag beta/(1 - beta) steps; general trajectory: EMA_n - theta_0 = sum_s (1-beta) beta^(n-s) (theta_s - theta_0)
  B THEOREM  warm-up variant: residual prod_s decay_s and the ramp ratio (numeric)
  C SIM vs REAL  Adam trajectories (signal rho + random walk, per-coordinate) -> ||EMA - theta_0|| / ||raw - theta_0|| at u50
             vs the logged drift_ema / drift_raw (training_stability.csv); predictions at u100 / u200
  D REAL + APPROX  P3E VAL20 s42 u100: linear prediction EMA dM3 ~ (weighted raw dM3 history) vs measured; convexity test
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from math_analysis import common as C  # noqa: E402

B = 0.99


def ramp_ratio(n, beta=B):
    return 1 - beta * (1 - beta ** n) / (n * (1 - beta))


def ema_weights(n, beta=B, warm=False):
    """weights w_s on theta_s (s = 1..n) and on theta_0 of EMA_n."""
    w = np.zeros(n + 1)
    w[0] = 1.0
    for s in range(1, n + 1):
        d = min(s / (9 + s), beta) if warm else beta          # train_variant.py:376: s - 1 = 0, 1, ...
        w *= d
        w[s] += 1 - d
    return w


def part_a():
    out = {"label": "THEOREM (closed forms; numeric check against the weight recursion)", "memory_steps": 1 / (1 - B),
           "lag_steps": B / (1 - B)}
    for n in (50, 100, 200):
        w = ema_weights(n)
        s = np.arange(n + 1)
        out[f"u{n}"] = {"init_residual": B ** n, "ramp_ratio_closed": ramp_ratio(n),
                        "ramp_ratio_recursion": float(w @ s / n), "sqrt_ratio": float(w @ np.sqrt(s) / math.sqrt(n)),
                        "ema_equiv_raw_step_ramp": float(w @ s)}
    out["check_099_50"] = 0.99 ** 50
    out["check_099_200"] = 0.99 ** 200
    out["max_abs_err"] = max(abs(out[f"u{n}"]["ramp_ratio_closed"] - out[f"u{n}"]["ramp_ratio_recursion"]) for n in (50, 100, 200))
    return out


def part_b():
    out = {"label": "THEOREM (numeric recursion; warm-up min((1+s)/(10+s), .99))"}
    for n in (50, 100, 200):
        w = ema_weights(n, warm=True)
        s = np.arange(n + 1)
        out[f"u{n}"] = {"init_residual": float(w[0]), "ramp_ratio": float(w @ s / n)}
    return out


def adam_traj(rho, n_steps=200, n=20000, seed=0):
    r = np.random.default_rng(seed)
    x = np.zeros(n)
    ema = np.zeros(n)
    opt = C.Adam(n, lr=1.0)
    rec = {}
    for t in range(1, n_steps + 1):
        opt.step(x, -(rho + r.normal(size=n)))
        ema = B * ema + (1 - B) * x
        if t in (30, 50, 100, 200):
            rec[t] = float(np.linalg.norm(ema) / np.linalg.norm(x))
    return rec


def part_c():
    rows = C.read_csv("expr4/phase3/tables/training_stability.csv")
    real = {}
    for q in rows:
        if int(q["update"]) in (30, 50):
            real.setdefault(f'{q["arm"]}_s{q["seed"]}', {})[int(q["update"])] = float(q["drift_ema"]) / float(q["drift_raw"])
    r50 = [v[50] for v in real.values()]
    sims = {rho: adam_traj(rho) for rho in (0.0, 0.1, 0.15, 0.2, 0.5, 5.0)}
    return {"label": "SIM (per-coordinate Adam, n = 2e4, no restoring force) vs REAL (drift_ema / drift_raw, 9 runs)",
            "real_ratio_u50_range": [min(r50), max(r50)], "real": real, "sim": sims}


def part_d():
    # P3E VAL20 s42 (COMPLETE_RESEARCH_REPORT §5): raw dM3 at u75 / u100, EMA dM3 at u100
    raw = {"R0": {75: 0.040, 100: 0.121}, "R1": {100: 0.098}, "R2": {100: 0.086}}
    ema = {"R0": -0.010, "R1": -0.007, "R2": -0.014}
    w = ema_weights(100)
    lin = {a: ramp_ratio(100) * raw[a][100] for a in raw}
    # history-weighted: raw dM3(s) ~ 0 up to u50, .040 at u75, .121 at u100 (R0; linear interpolation)
    s_ = np.arange(101)
    hist = np.interp(s_, [0, 50, 75, 100], [0.0, 0.0, 0.040, 0.121])
    pred_hist = float(w @ hist)
    offset = -0.01                        # EMA offset at u5-u25 with ~95% weight on theta_0 (REPORT:258-264)
    return {"label": "REAL (P3E VAL20, single seed s42) + APPROX (linear response in displacement)",
            "ema_measured": ema, "linear_ramp_prediction": lin,
            "history_weighted_prediction_R0": pred_hist, "history_weighted_minus_offset_R0": pred_hist + offset, "ema_weight_on_last_25": float(w[76:].sum()),
            "ema_weight_on_theta0_and_first_50": float(w[:51].sum()),
            "reading": "history-weighted linear response gives about +.02 (+.01 after the -.01 offset) vs measured CI "
                       "upper ~.002: the gap is small; convex response and super-linear raw growth cannot be told apart"}


def main(quick=False):
    t0 = time.time()
    res = {"A_closed": part_a(), "B_warmup": part_b(), "C_traj": part_c(), "D_p3e": part_d()}
    C.save("p1b_ema", res, t0)
    return res


if __name__ == "__main__":
    main()
