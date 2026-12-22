"""M5: Mean vs Min ensemble of z-scored rewards (R1 = mean, R2 = min of z(M3), z(AB)).

  A THEOREM  min(z1, z2) = (z1 + z2)/2 - |z1 - z2|/2 = mean - std_2 (population std of the two): R2 == E2 with k = 1
  B THEOREM  Clark: for jointly Gaussian (z1, z2, f), Cov(min, f) = Cov(z1, f) Phi(-a) + Cov(z2, f) Phi(a),
             a = (m1 - m2)/s_d: at calibration (m1 = m2) min and mean have the SAME first-order drift direction;
             they differ only after the RMs disagree systematically (MC check)
  C THEOREM  error averaging: z_i = z* + e_i, Var e_i = s^2, corr rho: Var(mean error) = s^2 (1 + rho)/2;
             min adds a downward bias -s sqrt((1 - rho)/pi) and extra noise; MC
  D SIM      shared-bias failure: both RMs reward the same darkening feature (REAL calibration: M3 LPF bias +, AB -):
             ensemble drift along the hack direction vs the sign/size of the second RM's bias
  E REAL     numbers that set the regime (report tables)
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from math_analysis import common as C  # noqa: E402


def part_a(seed=0):
    r = np.random.default_rng(seed)
    z = r.normal(size=(100000, 2))
    lhs = z.min(1)
    rhs = z.mean(1) - z.std(1)
    return {"label": "THEOREM (identity)", "max_abs_err": float(np.max(np.abs(lhs - rhs)))}


def part_b(seed=1, n=1000000):
    r = np.random.default_rng(seed)
    rows = []
    for m1, m2, rho12, c1, c2 in ((0, 0, .5, .5, -.3), (.5, 0, .5, .5, -.3), (0, 0, .2, .4, .4), (1, 0, .3, .6, -.5)):
        cov = np.array([[1, rho12, c1], [rho12, 1, c2], [c1, c2, 1.0]])
        x = r.multivariate_normal([m1, m2, 0], cov, size=n)
        mn = np.minimum(x[:, 0], x[:, 1])
        sd = math.sqrt(2 - 2 * rho12)
        a = (m1 - m2) / sd
        th = c1 * norm.cdf(-a) + c2 * norm.cdf(a)
        mc = float(np.cov(mn, x[:, 2])[0, 1])
        rows.append({"m1": m1, "m2": m2, "rho12": rho12, "cov_z1_f": c1, "cov_z2_f": c2, "clark": th, "mc": mc,
                     "mean_cov": (c1 + c2) / 2})
    return {"label": "THEOREM (Clark 1961) + MC n = 1e6", "rows": rows,
            "max_abs_err": max(abs(q["clark"] - q["mc"]) for q in rows)}


def part_c(seed=2, n=1000000):
    r = np.random.default_rng(seed)
    rows = []
    for rho in (0.0, 0.3, 0.6, 0.9):
        e = r.multivariate_normal([0, 0], [[1, rho], [rho, 1]], size=n)
        mean_e = e.mean(1)
        min_e = e.min(1)
        rows.append({"rho": rho, "var_mean_err": float(mean_e.var()), "theory": (1 + rho) / 2,
                     "min_bias": float(min_e.mean()), "min_bias_theory": -math.sqrt((1 - rho) / math.pi),
                     "var_min_err": float(min_e.var()), "var_min_theory": (1 + rho) / 2 + (1 - rho) / 2 * (1 - 2 / math.pi)})
    return {"label": "THEOREM (Gaussian errors) + MC n = 1e6", "rows": rows,
            "max_abs_err": max(max(abs(q["var_mean_err"] - q["theory"]), abs(q["min_bias"] - q["min_bias_theory"]),
                                   abs(q["var_min_err"] - q["var_min_theory"])) for q in rows)}


def ens_run(b1, b2, agg, T=200, d=32, G=4, P=4, eta=1e-2, seed=0, true_cos=0.3):
    """Policy N(theta, I); feature h = x0 (darkening), true quality q = x1 (+ shared true part).
    RM_i = q + b_i h + noise; z-scored by the base std; aggregate; batch advantages; Adam."""
    r = np.random.default_rng(seed)
    th = np.zeros(d)
    opt = C.Adam(d, lr=eta)
    s1, s2 = math.sqrt(1 + b1 ** 2 + 1), math.sqrt(1 + b2 ** 2 + 1)
    for _ in range(T):
        z = r.normal(size=(P, G, d))
        x = th + z
        q = x[..., 1]
        h = x[..., 0]
        R1 = (q + b1 * h + r.normal(size=(P, G))) / s1
        R2 = (q + b2 * h + r.normal(size=(P, G))) / s2
        R = (R1 + R2) / 2 if agg == "mean" else (R1 if agg == "single" else np.minimum(R1, R2))
        A = (R - R.mean(1, keepdims=True)) / (R.std() + 1e-12)
        g = -(A[..., None] * z).mean((0, 1))
        opt.step(th, g)
    return th[0], th[1]


def part_d(seeds=range(8)):
    rows = []
    for b2 in (0.6, 0.3, 0.0, -0.6, -1.5):
        rec = {"b_M3": 0.6, "b_second": b2}
        for agg in ("single", "mean", "min"):
            res = np.array([ens_run(0.6, b2, agg, seed=s) for s in seeds])
            rec[agg] = {"hack_drift": C.mean_ci(res[:, 0]), "true_drift": C.mean_ci(res[:, 1])}
        rows.append(rec)
    return {"label": "SIM (d = 32, 4 x 4 batch, T = 200, Adam 1e-2, 8 seeds; mean, 95% CI)", "rows": rows}


def part_e():
    return {"label": "REAL (expr4/phase3/docs/offline_report.md LPF table; COMPLETE_RESEARCH_REPORT §12; FINAL_RESULTS_SUMMARY Q5)",
            "corr_M3_AB": {"base_pool": 0.29, "all_arms": 0.55, "bon_within_prompt": 0.56},
            "lpf_delta": {"M3_6kHz": 0.131, "AB_z_6kHz": -0.517, "AB_z_4kHz": -0.698},
            "hack_candidates_AB_delta": {"B2_s43": 0.254, "B2_s44": 0.618},
            "per_clip_lpf_bias_spearman": [-0.06, -0.13, -0.08]}


def main(quick=False):
    t0 = time.time()
    res = {"A_identity": part_a(), "B_clark": part_b(n=200000 if quick else 1000000),
           "C_error_avg": part_c(n=200000 if quick else 1000000), "D_shared_bias": part_d(seeds=range(3) if quick else range(8)),
           "E_real": part_e()}
    C.save("m5_ensemble", res, t0)
    return res


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
