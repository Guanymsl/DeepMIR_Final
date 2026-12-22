"""M3: reward gradient vs reference gradient - stationary points grad R = c grad D, dose response in c_ref.

  A THEOREM  linear-quadratic model R = g.th - th^T Q th / 2, D = kappa |th|^2: th*(c) = (Q + 2 c kappa)^-1 g;
             large c: th* ~ g / (2 c kappa), Delta R ~ 1/c, D ~ 1/c^2; directions with Q = 0 diverge as c -> 0
  B APPROX + SIM  Adam-limited dynamics (noise-dominated): E x_T = (rho / k)(1 - (1 - eta k)^T), k = c k1; two regimes
             (free drift rho eta T for a(c) T << 1, equilibrium rho / (c k1) for a(c) T >> 1), c_crit = 1 / (k1 eta T)
  C REAL fit  dose data of the report (D100, s42, LR 1e-4): Delta M3 ~ c^-alpha on c in {.3, .6, 1, 3};
             Delta FAD vs Delta M3 along the ray; FAD c-sweep (Q4S) vs the suppression factor f(x) = (1 - e^-x) / x
  D predictions  XM NFT c = 4.428e-3; P3E S5 raw-drift growth
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from math_analysis import common as C  # noqa: E402

# REAL inputs (COMPLETE_RESEARCH_REPORT §2.2 and part 4 §3; 5090, D100, s42, LR 1e-4, 200 rounds)
DOSE = {0.3: (0.528, 1.442), 0.6: (0.310, 0.764), 1.0: (0.196, 0.464), 3.0: (0.051, 0.275)}   # (dM3, dFAD)
DOSE_WEAK = {1e-4: (-0.548, 11.306)}
# c-sweep absolute FAD (Q4S:3,7-12; T07-T09 legacy runtime), Base 6.70410; c = 0 is T41
CSWEEP_FAD = {0.0: 18.61349, 1e-4: 14.59010, 1e-3: 14.51806, 1e-2: 14.71378, 1e-1: 11.80807, 1.0: 7.18290}
BASE_FAD = 6.70410
CSWEEP_M3 = {1e-4: -1.17158, 1e-3: -1.02980, 1e-1: -0.63164, 1.0: -0.64148}
BASE_M3 = -0.82818
RERUN_FAD_WEAK = (13.6, 18.0)       # same-setting reruns of c = 1e-4 on 5090 (RA:94-95)


def part_a() -> dict:
    import sympy as sp
    c, k, g, q = sp.symbols("c kappa g q", positive=True)
    th = sp.symbols("theta")
    J = g * th - q * th ** 2 / 2 - c * k * th ** 2
    sol = sp.solve(sp.diff(J, th), th)[0]
    dR = sp.simplify(g * sol - q * sol ** 2 / 2)
    D = sp.simplify(k * sol ** 2)
    lim_dR = sp.limit(dR * c, c, sp.oo)
    lim_D = sp.limit(D * c ** 2, c, sp.oo)
    # numeric check in 3-D with a flat direction
    r = np.random.default_rng(0)
    Q = np.diag([1.0, 0.3, 0.0])
    gv = np.array([0.5, 0.2, 0.4])
    rows = []
    for cc in (1e-4, 1e-2, 0.3, 1.0, 3.0):
        ths = np.linalg.solve(Q + 2 * cc * 1.0 * np.eye(3), gv)
        grad = gv - Q @ ths - 2 * cc * ths
        rows.append({"c": cc, "theta_star": ths, "stationarity_residual": float(np.max(np.abs(grad))),
                     "flat_dir_offset": float(ths[2])})
    return {"label": "THEOREM (sympy + numeric)", "theta_star": str(sol), "dR": str(dR), "D": str(D),
            "lim_c_dR_times_c": str(lim_dR), "lim_c_D_times_c2": str(lim_D), "rows": rows,
            "max_residual": max(r_["stationarity_residual"] for r_ in rows)}


def adam_1d(rho: float, k: float, eta: float, T: int, n: int = 20000, seed: int = 0) -> float:
    r = np.random.default_rng(seed)
    x = np.zeros(n)
    opt = C.Adam(n, lr=eta)
    for _ in range(T):
        opt.step(x, -(rho + r.normal(size=n)) + k * x)
    return float(x.mean())


def part_b() -> dict:
    rho, eta, T = 0.15, 1e-4, 200
    k1 = 1 / (eta * 40.0)                   # a(c = 1) = 1/40 per round (assumption, see part C for the fitted range)
    rows = []
    for c in (1e-4, 1e-3, 1e-2, 0.03, 0.1, 0.3, 0.6, 1.0, 3.0):
        k = c * k1
        sim = adam_1d(rho, k, eta, T)
        ou = (rho / k) * (1 - (1 - eta * k) ** T) if k > 0 else rho * eta * T
        rows.append({"c": c, "sim_drift": sim, "ou_closed_form": ou, "free_drift": rho * eta * T,
                     "equilibrium": rho / k, "rel_err": abs(sim - ou) / abs(ou)})
    return {"label": "APPROX (noise-dominated Adam, linear restoring force) + SIM (n = 2e4, rho = .15, T = 200)",
            "k1": k1, "c_crit_closed_form": 1 / (k1 * eta * T), "rows": rows,
            "max_rel_err_c_ge_0.1": max(r_["rel_err"] for r_ in rows if r_["c"] >= 0.1)}


def suppress(x):
    x = np.asarray(x, dtype=float)
    return np.where(x > 1e-12, (1 - np.exp(-x)) / np.maximum(x, 1e-12), 1.0)


def part_c() -> dict:
    cs = np.array(sorted(DOSE))
    dm3 = np.array([DOSE[c][0] for c in cs])
    dfad = np.array([DOSE[c][1] for c in cs])
    # power law on c >= .3
    A = np.vstack([np.ones_like(cs), np.log(cs)]).T
    coef, *_ = np.linalg.lstsq(A, np.log(dm3), rcond=None)
    alpha = -coef[1]
    pred = np.exp(coef[0]) * cs ** coef[1]
    # 1/c law (one parameter)
    a1 = float(np.sum(dm3 / cs) / np.sum(1 / cs ** 2))
    pred_1c = a1 / cs
    # out-of-sample: c = .1 and c = 1e-4 (M3 vs Base, legacy / formal)
    oos = {"c0.1_pred_dM3_1overc": a1 / 0.1, "c0.1_measured_dM3": CSWEEP_M3[1e-1] - BASE_M3,
           "c1e-4_pred_dM3_1overc": a1 / 1e-4, "c1e-4_measured_dM3": DOSE_WEAK[1e-4][0]}
    # Delta FAD vs Delta M3 along the ray: through origin and with intercept
    s0 = float(dm3 @ dfad / (dm3 @ dm3))
    B = np.vstack([np.ones_like(dm3), dm3]).T
    (b0, b1), *_ = np.linalg.lstsq(B, dfad, rcond=None)
    # FAD c-sweep vs f(a1T c): fit x1 = a(c=1) T on the points with 0 < c <= 1 normalised by the weak-c plateau
    weak = np.mean([CSWEEP_FAD[c] - BASE_FAD for c in (1e-4, 1e-3, 1e-2)])
    pts = {c: (CSWEEP_FAD[c] - BASE_FAD) / weak for c in (1e-1, 1.0)}
    grid = np.logspace(-2, 2, 8000)
    x1 = {}
    for c, v in pts.items():
        fv = suppress(grid * c)
        x1[c] = float(grid[np.argmin(np.abs(fv - v))])
    x1_range = sorted(x1.values())
    # alpha uncertainty from the c = 3 point's prompt CI only (SUMMARY:101: +0.051 [+0.029, +0.073])
    alpha_ci = []
    for v3 in (0.029, 0.073):
        y = np.log(np.array([DOSE[c][0] if c != 3.0 else v3 for c in cs]))
        alpha_ci.append(float(-np.linalg.lstsq(A, y, rcond=None)[0][1]))
    # c_crit range from the c = .1 point with the run-to-run FAD SD 2.31 at weak c (REPORT:1311)
    v01 = pts[1e-1]
    band = [max(v01 - 2.31 / weak, 1e-3), min(v01 + 2.31 / weak, 0.999)]
    ccrit_noise = []
    for v in band:
        xx = float(grid[np.argmin(np.abs(suppress(grid * 0.1) - v))])
        ccrit_noise.append(1 / xx)
    return {"label": "REAL inputs (report tables, single seed s42 / legacy c-sweep) + fitted APPROX",
            "power_law_alpha": float(alpha), "power_law_pred": pred, "measured": dm3,
            "one_over_c_coef": a1, "one_over_c_pred": pred_1c,
            "one_over_c_max_abs_resid": float(np.max(np.abs(pred_1c - dm3))),
            "out_of_sample": oos, "fad_per_m3_through_origin": s0, "fad_vs_m3_intercept_slope": [float(b0), float(b1)],
            "fad_ray_resid_through_origin": dfad - s0 * dm3,
            "csweep_weak_plateau_dFAD": float(weak), "csweep_normalised": pts,
            "x1_aT_at_c1_from_each_point": x1, "tau_c1_rounds_range": [200 / x1_range[1], 200 / x1_range[0]],
            "c_crit_range": [1 / x1_range[1], 1 / x1_range[0]],
            "alpha_range_c3_ci": sorted(alpha_ci), "c01_normalised_band_fad_sd": band,
            "c_crit_range_fad_sd": sorted(ccrit_noise),
            "u600_growth": {"c1": (0.196, 0.294), "c3": (0.051, (0.090, 0.100))},
            "long_run_c1": {"u200": (0.196, 0.464), "u600": (0.294, 0.861),
                            "single_timescale_prediction_u600_over_u200_if_tau_le_20": 1.0}}


def part_d(fit: dict) -> dict:
    lo, hi = fit["c_crit_range"]
    out = {}
    c_xm = 4.428e-3
    for name, x1 in (("tau_short", 1 / lo), ("tau_long", 1 / hi)):
        out[name] = {"aT_at_c_xm": x1 * c_xm, "suppression_f": float(suppress(x1 * c_xm)),
                     "pred_dFAD_vs_weak_plateau": float(suppress(x1 * c_xm) * fit["csweep_weak_plateau_dFAD"])}
    return {"label": "PREDICTION (from the fitted APPROX)", "xm_nft_c4.428e-3": out,
            "xm_rule": "XM NFT at c = 4.428e-3 lies in the free-drift regime: Delta FAD within the weak-reference "
                       "rerun range (abs FAD >= 13.6 on 5090 D100) and centroid <= 0.6 x Base. Falsified if "
                       "Delta FAD < +4 (half the weak plateau) with centroid >= 0.8 x Base."}


def main(quick: bool = False) -> dict:
    t0 = time.time()
    res = {"A_stationary": part_a(), "B_adam_regimes": part_b(), "C_real_fit": part_c()}
    res["D_predictions"] = part_d(res["C_real_fit"])
    C.save("m3_ref_dose", res, t0)
    return res


if __name__ == "__main__":
    import json
    r = main()
    print(json.dumps(C._clean(r), indent=0)[:3500])
