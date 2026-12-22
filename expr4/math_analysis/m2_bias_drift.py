"""M2: how reward hacking forms with a biased RM r = r* + b(x).

  A THEOREM  Stein: x ~ N(theta, S) => grad_theta E[R] = S^-1 Cov(x, R); the group-normalised policy-gradient
             direction is grad E[R] / sd(R) (MC check with a nonlinear R)
  B THEOREM  Gaussian mean-shift family, linear R: a step along the Stein direction changes a feature f by
             Delta f / sd_f = (corr(R, f) / kappa^2) Delta R / sd_R, kappa^2 = policy-controllable share of Var R
             (kappa = 1 for a deterministic R of the features); darkening share of the step = corr / kappa
  C THEOREM + SIM  scale invariance: with group-normalised advantages + Adam the drift rate along the bias direction
             depends on corr(R, e.x), not on the bias magnitude (saturates as the bias dominates the within-group
             variance); toy Adam simulation over bias magnitudes
  D THEOREM + SIM  prompt-shared bias vs prompt-specific true directions: shared share of |displacement|^2 =
             T c^2 / (T c^2 + s^2)
  E THEOREM  KL-regularised optimum with quadratic r*: theta* = (Q + lam I)^-1 (Q (x* - mu0) + kappa e);
             hacking offset h = kappa (Q + lam I)^-1 e; true-reward loss 0.5 h^T Q h (checked by numerical optimisation)
  F REAL + APPROX  observed Delta centroid / Delta M3 ratios of the real arms vs the within-prompt correlation
             corr(M3, centroid) = -0.45 (P1A:47): implied upper bound on the within-prompt sd of centroid
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from math_analysis import common as C  # noqa: E402


def part_a(seed: int = 0, n: int = 400000) -> dict:
    r = np.random.default_rng(seed)
    d = 3
    S = np.array([[1.0, 0.3, 0.0], [0.3, 1.5, 0.2], [0.0, 0.2, 0.7]])
    L = np.linalg.cholesky(S)
    theta = np.array([0.2, -0.1, 0.4])

    def R(x):                                      # nonlinear reward: true part + saturating bias along x0
        return -0.5 * np.sum((x - 1.0) ** 2, axis=-1) + 0.8 * np.tanh(x[..., 0])

    x = theta + r.normal(size=(n, d)) @ L.T
    Rx = R(x)
    stein = np.linalg.solve(S, ((x - x.mean(0)) * (Rx - Rx.mean())[:, None]).mean(0))
    h = 1e-4
    fd = np.zeros(d)
    z = r.normal(size=(n, d)) @ L.T                 # common random numbers for the finite difference
    for i in range(d):
        e = np.zeros(d)
        e[i] = h
        fd[i] = (R(theta + e + z).mean() - R(theta - e + z).mean()) / (2 * h)
    return {"label": "THEOREM (Stein's lemma); MC n = 4e5, finite differences with common random numbers",
            "stein_estimate": stein, "finite_difference": fd, "max_abs_err": float(np.max(np.abs(stein - fd)))}


def part_b(seed: int = 1, n: int = 400000) -> dict:
    """Linear R = a.x + noise (noise = non-controllable share); feature f = e.x. Step along the Stein direction."""
    r = np.random.default_rng(seed)
    d = 6
    out = []
    for kappa2 in (1.0, 0.7, 0.4):
        a = r.normal(size=d)
        e = r.normal(size=d)
        var_a = a @ a
        sig_n = math.sqrt(var_a * (1 - kappa2) / kappa2)
        x = r.normal(size=(n, d))
        Rx = x @ a + sig_n * r.normal(size=n)
        f = x @ e
        corr = np.corrcoef(Rx, f)[0, 1]
        step = 0.05 * a / np.linalg.norm(a)        # mean shift along the Stein direction (whitened coordinates)
        dR = step @ a / Rx.std()
        df = step @ e / f.std()
        out.append({"kappa2": kappa2, "corr_mc": corr, "slope_df_over_dR": df / dR,
                    "theory_corr_over_kappa2": corr / kappa2, "abs_err": abs(df / dR - corr / kappa2),
                    "share_of_step_cos": float(a @ e / np.linalg.norm(a) / np.linalg.norm(e)),
                    "theory_corr_over_kappa": corr / math.sqrt(kappa2)})
    return {"label": "THEOREM (Gaussian mean shift, linear R); MC n = 4e5", "cases": out,
            "max_abs_err": max(o["abs_err"] for o in out),
            "max_abs_err_share": max(abs(o["share_of_step_cos"] - o["theory_corr_over_kappa"]) for o in out)}


def nft_like_run(kappa_bias: float, T: int = 200, d: int = 64, G: int = 4, eta: float = 1e-2, seed: int = 0,
                 sigma_true: float = 1.0) -> dict:
    """Policy N(theta, I_d); R = u.x (true, unit) + kappa e.x (bias); group-std advantages over G samples;
    score-function gradient sum_i A_i (x_i - theta) / G (= Stein estimator); Adam. Returns drift along e and u."""
    r = np.random.default_rng(seed)
    u = np.zeros(d)
    u[0] = 1.0
    e = np.zeros(d)
    e[1] = 1.0
    th = np.zeros(d)
    opt = C.Adam(d, lr=eta)
    for _ in range(T):
        z = r.normal(size=(G, d))
        x = th + z
        R = sigma_true * x @ u + kappa_bias * x @ e
        A = (R - R.mean()) / (R.std() + 1e-12)
        g = -(A[:, None] * z).mean(0)
        opt.step(th, g)
    return {"drift_e": th @ e, "drift_u": th @ u, "norm": float(np.linalg.norm(th))}


def part_c(seeds=range(16)) -> dict:
    """Scale invariance (THEOREM: A is invariant to R -> aR + b, Adam to g -> lambda g) and drift vs bias size."""
    R = np.array([0.3, -1.2, 2.0, 0.1])
    A1 = (R - R.mean()) / R.std()
    A2 = ((7 * R + 3) - (7 * R + 3).mean()) / (7 * R + 3).std()
    out = {"affine_invariance_max_abs": float(np.max(np.abs(A1 - A2)))}
    rows = []
    for kb in (0.0, 0.1, 0.3, 1.0, 3.0, 10.0):
        res = [nft_like_run(kb, seed=s) for s in seeds]
        de = np.array([q["drift_e"] for q in res])
        du = np.array([q["drift_u"] for q in res])
        corr_e = kb / math.sqrt(1 + kb * kb)
        rows.append({"bias_kappa": kb, "corr_R_e": corr_e, "drift_e": C.mean_ci(de), "drift_u": C.mean_ci(du),
                     "share_e": float(np.mean(de) / (abs(np.mean(de)) + abs(np.mean(du)) + 1e-12))})
    out["rows"] = rows
    out["label"] = "THEOREM (invariances) + SIM (d = 64, G = 4, T = 200, Adam lr 1e-2, 16 seeds; mean, 95% CI)"
    return out


def part_d(seeds=range(200)) -> dict:
    """Shared bias direction e with cos c, prompt-specific true directions (fresh random unit vector per round)."""
    d, T = 256, 200
    rows = []
    for c in (0.2, 0.45, 0.6):
        s = math.sqrt(1 - c * c)
        sh = []
        r = np.random.default_rng(3)
        for _ in seeds:
            e = np.zeros(d)
            e[0] = 1.0
            tot = np.zeros(d)
            for _t in range(T):
                v = r.normal(size=d)
                v[0] = 0.0
                v /= np.linalg.norm(v)
                tot += c * e + s * v
            sh.append(tot[0] ** 2 / (tot @ tot))
        rows.append({"cos": c, "mc_share": float(np.mean(sh)), "theory": T * c * c / (T * c * c + s * s)})
    return {"label": "THEOREM (E|sum|^2 = T^2 c^2 + T s^2) + SIM (d = 256, T = 200, 200 reps)", "rows": rows,
            "max_abs_err": max(abs(q["mc_share"] - q["theory"]) for q in rows)}


def part_e(seed: int = 4) -> dict:
    from scipy.optimize import minimize
    r = np.random.default_rng(seed)
    d = 4
    M = r.normal(size=(d, d))
    Q = M @ M.T / d
    Q[:, 1] *= 0.05
    Q[1, :] *= 0.05                                    # true reward almost flat along e = x1 (the "cheap" direction)
    Q = (Q + Q.T) / 2 + 1e-3 * np.eye(d)
    e = np.zeros(d)
    e[1] = 1.0
    xs = r.normal(size=d)
    mu0 = np.zeros(d)
    out = []
    for kap in (0.0, 0.2, 0.5):
        for lam in (0.1, 0.3, 1.0, 3.0):
            def J(th):                                  # E[r* + b] - lam KL for p = N(mu0 + th, I)
                m = mu0 + th
                return -(-0.5 * (m - xs) @ Q @ (m - xs) - 0.5 * np.trace(Q) + kap * e @ m - lam * 0.5 * th @ th)
            num = minimize(J, np.zeros(d), method="BFGS", options={"gtol": 1e-12}).x
            cf = np.linalg.solve(Q + lam * np.eye(d), Q @ (xs - mu0) + kap * e)
            h = kap * np.linalg.solve(Q + lam * np.eye(d), e)
            th0 = np.linalg.solve(Q + lam * np.eye(d), Q @ (xs - mu0))
            loss_true = (-0.5 * (th0 - xs) @ Q @ (th0 - xs)) - (-0.5 * (th0 + h - xs) @ Q @ (th0 + h - xs))
            out.append({"kappa": kap, "lambda": lam, "max_abs_err_closed_form": float(np.max(np.abs(num - cf))),
                        "hack_offset_along_e": float(h @ e), "true_reward_loss_from_bias": float(loss_true),
                        "half_hQh": float(0.5 * h @ Q @ h - h @ Q @ (xs - th0))})
    return {"label": "THEOREM (closed form; numerical optimisation check)", "rows": out,
            "max_abs_err": max(o["max_abs_err_closed_form"] for o in out)}


# real arms: (Delta centroid Hz, Delta M3) vs own Base on D100 (FINAL_RESULTS_SUMMARY G3 / COMPLETE_RESEARCH_REPORT
# part 4 §3, §5, §9); c = .3 / .6 / 3 are the reported contrasts vs c = 1 added to c = 1 s42.
REAL_ARMS = {
    "1.5": {"c1_s42": (-171, .196), "c1_s43": (-263, .297), "c1_s44": (-85, .139),
            "formal_s43": (-876, 1.170), "formal_s44": (-648, 1.094),
            "dose_c0.3_s42": (-463, .528), "dose_c0.6_s42": (-270, .310), "dose_c3_s42": (-45, .051),
            "lr4e-5_weak_s42": (-187, .182), "lr4e-5_weak_s43": (-313, .351), "lr4e-5_weak_s44": (-140, .154),
            "u600_c1_s42": (-176, .294), "u600_c3_s42": (-62, .090)},
    "v1": {"formal_s42": (-937, .748), "formal_s43": (-883, .880), "formal_s44": (-1108, 1.059),
           "c1_s42": (-594, .447), "c1_s43": (-536, .520), "c1_s44": (-786, .699)},
    "1.5_p3e_val20": {"R0_raw_u100": (-80, .121), "R1_raw_u100": (-57, .098), "R2_raw_u100": (-42, .086)},
}


def part_f() -> dict:
    corr_c = -0.45                       # within-prompt corr(M3, centroid), P1A:47 (training samples)
    sd_m3 = (0.621, 0.638)               # pooled within-group sd of M3 (EXPR4_EXTENSION_MATH §0.2, REAL)
    out = {}
    for g, arms in REAL_ARMS.items():
        ratios = {k: v[0] / v[1] for k, v in arms.items()}
        med = float(np.median(list(ratios.values())))
        out[g] = {"ratios_hz_per_m3": ratios, "median": med,
                  "implied_sd_centroid_upper_hz": [abs(med) * sd_m3[0] / abs(corr_c), abs(med) * sd_m3[1] / abs(corr_c)]}
    # slope of Delta centroid on Delta M3 through the origin for the s42 dose ray (c = .3, .6, 1, 3)
    dose = [REAL_ARMS["1.5"][k] for k in ("dose_c0.3_s42", "dose_c0.6_s42", "c1_s42", "dose_c3_s42")]
    x = np.array([q[1] for q in dose])
    y = np.array([q[0] for q in dose])
    slope = float(x @ y / (x @ x))
    resid = y - slope * x
    out["dose_ray_s42"] = {"slope_hz_per_m3": slope, "r2_through_origin": float(1 - resid @ resid / (y @ y)),
                           "max_abs_resid_hz": float(np.max(np.abs(resid))), "ratios": (y / x).tolist(),
                           "caveat": "4 points, one seed (s42); 3 of 4 are c1_s42 + a paired contrast (shared error)"}
    others = {k: v[0] / v[1] for k, v in REAL_ARMS["1.5"].items() if not k.startswith("dose_") and k != "c1_s42"}
    out["cross_run_1.5"] = {"ratios": others, "min": min(others.values()), "max": max(others.values())}
    corr_ci = (-0.67, -0.20)            # P1A:47 CI of the within-prompt corr(M3, centroid)
    out["implied_sd_centroid_upper_hz_corr_ci"] = [abs(slope) * 0.63 / abs(corr_ci[0]), abs(slope) * 0.63 / abs(corr_ci[1])]
    return {"label": "REAL (numbers from the report tables, file/line in MATH_RESULTS.md) + APPROX (part B, "
                     "first order)", **out}


def main(quick: bool = False) -> dict:
    t0 = time.time()
    res = {"A_stein": part_a(n=100000 if quick else 400000), "B_feature_slope": part_b(n=100000 if quick else 400000),
           "C_scale_invariance": part_c(seeds=range(4) if quick else range(16)),
           "D_shared_vs_specific": part_d(seeds=range(40) if quick else range(200)),
           "E_kl_optimum": part_e(), "F_real_ratios": part_f()}
    C.save("m2_bias_drift", res, t0)
    return res


if __name__ == "__main__":
    r = main(quick="--quick" in sys.argv)
    import json
    print(json.dumps(C._clean(r), indent=0)[:4000])
