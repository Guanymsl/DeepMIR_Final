"""Numerical checks for notes/hack_theory_20261223/THEORY.md (toy models only; NOT evidence about ACE-Step).

Run:  python -X utf8 verify_theory.py      (numpy only, about 20 s, fixed seed)
Writes verify_results.json next to this file.
"""
import json
from pathlib import Path

import numpy as np

rng = np.random.default_rng(20261223)
GRID_T = (0.14, 0.38, 0.66, 0.92)          # the four fixed-bank timesteps of the real measurement
out = {}


def npdf(x, m, s):
    return np.exp(-0.5 * ((x - m) / s) ** 2) / (s * np.sqrt(2 * np.pi))


def post_var(s2, t):
    """Posterior variance of a N(.,s2) mode given x_t=(1-t)x0+t*eps."""
    return s2 * t * t / (t * t + (1 - t) ** 2 * s2)


# ---------------------------------------------------------------- V1: tilt identity (T1)
# Non-Gaussian base (2-component mixture), nonlinear reward (inverted U). Exact on a grid, no MC.
def v1():
    x0 = np.linspace(-9, 9, 6001)
    p0 = 0.6 * npdf(x0, -1.0, 0.7) + 0.4 * npdf(x0, 1.5, 1.0)
    R = x0 - 0.3 * x0 ** 2
    worst = 0.0
    for t in GRID_T:
        for xt in (-1.0, 0.0, 0.8):
            lik = npdf(xt, (1 - t) * x0, t)

            def pm(eps):
                w = p0 * np.exp(eps * R) * lik
                return (w * x0).sum() / w.sum()
            h = 1e-4
            fd = (pm(h) - pm(-h)) / (2 * h)                 # d E_tau[x0|x_t] / d(1/tau) at 1/tau = 0
            w = p0 * lik
            w /= w.sum()
            cov = (w * x0 * R).sum() - (w * x0).sum() * (w * R).sum()
            worst = max(worst, abs(fd - cov) / max(abs(cov), 1e-12))
    return {"max_rel_err_fd_vs_cov": worst}


out["V1_tilt_identity"] = v1()


# ---------------------------------------------------------------- V2: mode kernel (T3)
def v2():
    res = {"post_var_mc_rel_err": 0.0, "peak_t_abs_err": 0.0}
    n = 400_000
    for s2 in (0.1, 1.0, 10.0):
        for t in GRID_T:
            x0 = rng.normal(0, np.sqrt(s2), n)
            xt = (1 - t) * x0 + t * rng.normal(0, 1, n)
            b = (x0 * xt).mean() / (xt * xt).mean()
            mc = ((x0 - b * xt) ** 2).mean()
            res["post_var_mc_rel_err"] = max(res["post_var_mc_rel_err"], abs(mc - post_var(s2, t)) / post_var(s2, t))
        tt = np.linspace(1e-4, 1 - 1e-4, 200_001)
        m = post_var(s2, tt) / tt                           # tilt kernel v_i(t)/t
        res["peak_t_abs_err"] = max(res["peak_t_abs_err"], abs(tt[m.argmax()] - np.sqrt(s2 / (1 + s2))))
    return res


out["V2_mode_kernel"] = v2()


# ---------------------------------------------------------------- V3: NFT steady state with the real loss form (T2)
# D-dimensional Gaussian base, linear reward, exact reference velocity, per-sample detached L1 normalisers,
# reference term c*|v - v_ref|^2.  Steady state (old = current) solved by fixed-point iteration on base data.
def v3(D=128, n=60_000, lam=5.0, beta=1.0):
    s2 = np.ones(D)
    s2[0], s2[1] = 6.0, 0.2                                  # one high-variance and one low-variance mode
    r = np.zeros(D)
    r[0], r[1], r[2] = 0.5, 0.5, 0.5                         # reward sensitive to three modes equally
    res = {}
    for c in (10.0, 30.0):
        for t in GRID_T:
            x0 = rng.normal(0, 1, (n, D)) * np.sqrt(s2)
            eps = rng.normal(0, 1, (n, D))
            xt = (1 - t) * x0 + t * eps
            u = eps - x0                                     # per-sample velocity target
            vref = (xt - s2 * (1 - t) / ((1 - t) ** 2 * s2 + t * t) * xt) / t
            Rw = x0 @ r
            A = np.clip((Rw - Rw.mean()) / Rw.std(), -5, 5)
            w = np.clip(0.5 + A / 10, 0, 1)
            e = np.zeros(D)
            for _ in range(60):                              # steady state: c e = lam*beta*t*E[(2w-1)(xhat0-x0)/dp]*(-1)
                err = t * (u - vref - e)                     # x0-space residual  (x_t - t v) - x0  with v = vref + e, sign flipped
                dp = np.abs(err).mean(1, keepdims=True)
                e_new = lam * beta * t / c * ((2 * w - 1)[:, None] * err / dp).mean(0)
                if np.abs(e_new - e).max() < 1e-12:
                    break
                e = e_new
            a_t = np.abs(u - vref).mean()                    # mean absolute velocity residual
            pred = -(2 * lam * beta / (c * a_t)) * post_var(s2, t) * r / (10 * Rw.std())
            rel = np.abs(e[:3] - pred[:3]) / np.abs(pred[:3])
            res[f"c{c:g}_t{t}"] = {"e_fp": e[:3].round(6).tolist(), "e_pred": pred[:3].round(6).tolist(),
                                   "max_rel_err_3modes": float(rel.max()),
                                   "noise_floor_other_modes": float(np.abs(e[3:]).max())}
    # 1/c scaling of the steady state
    k = [key for key in res if key.startswith("c10")]
    ratio = [np.array(res[q]["e_fp"]) * 10 / (np.array(res[q.replace("c10", "c30")]["e_fp"]) * 30) for q in k]
    res["c_times_e_ratio_c10_over_c30"] = [x.round(3).tolist() for x in ratio]
    return res


out["V3_nft_steady_state"] = v3()


# ---------------------------------------------------------------- V4: truncated update under ODE sampling (T4)
# Gaussian mode N(0,s2), tilt moves the target mean to delta.  Use the tilted velocity only for t <= t_c.
def v4():
    res = {}

    def vel(x, t, m, s2):
        x0hat = m + s2 * (1 - t) / ((1 - t) ** 2 * s2 + t * t) * (x - (1 - t) * m)
        return (x - x0hat) / t

    for s2 in (0.1, 1.0, 10.0):
        for tc in (0.4, 0.6, 0.8, 1.0):
            delta = 1.0                                     # tilted mean (base mean 0); linear ODE -> track the mean only
            x, ts = 0.0, np.linspace(1.0, 1e-6, 400_001)     # mean of x_1 is 0
            for i in range(len(ts) - 1):                     # RK4 on the mean
                t0, t1 = ts[i], ts[i + 1]
                h = t1 - t0
                f = lambda xx, tq: vel(xx, tq, delta if tq <= tc else 0.0, s2)
                k1 = f(x, t0); k2 = f(x + h * k1 / 2, t0 + h / 2); k3 = f(x + h * k2 / 2, t0 + h / 2); k4 = f(x + h * k3, t1)
                x += h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
            q = (1 - tc) * np.sqrt(s2) / tc if tc < 1 else 0.0
            phi = 1 - q / np.sqrt(1 + q * q)
            res[f"s2_{s2:g}_tc{tc:g}"] = {"ode_shift": round(x, 5), "phi_pred": round(phi, 5),
                                           "cond_tilt_factor": round(tc * tc / (tc * tc + (1 - tc) ** 2 * s2), 5)}
    res["max_abs_err"] = max(abs(v["ode_shift"] - v["phi_pred"]) for v in res.values())
    return res


out["V4_truncation"] = v4()


# ---------------------------------------------------------------- Table: share of squared drift at t = .92
# (a) real-loss profile  [v_i(t)/a_t]^2 with a_t from a unit-variance background;  (b) pure tilt  [v_i(t)/t]^2
def table():
    t = np.array(GRID_T)
    a_t = np.sqrt(2 / np.pi) / np.sqrt(t * t + (1 - t) ** 2)
    rows = {}
    for s2 in (0.3, 1, 2, 3, 4, 5, 7, 10, 20):
        v = post_var(s2, t)
        pa, pb = (v / a_t) ** 2, (v / t) ** 2
        rows[f"s2_{s2:g}"] = {"share_t92_real_loss": round(float(pa[-1] / pa.sum()), 3),
                              "share_t92_pure_tilt": round(float(pb[-1] / pb.sum()), 3)}
    return rows


out["TABLE_share_at_t92"] = table()

Path(__file__).with_name("verify_results.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print(json.dumps(out, indent=1))
