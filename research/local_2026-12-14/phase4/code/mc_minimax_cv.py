"""SYNTHETIC (Gaussian / multivariate-t toy, not ACE-Step). Minimax and estimated control-variate temporal credit on the
U1 line (MATH_PHASE4 U1, U1'), T = 2, bandwidth B = 0.

Z = (r1, r2, s1, s2); locality: Cov(r1, s2) = Cov(r2, s1) = 0; estimand mu = (S_r1s1 + S_r2s2) / 2.
Unbiased quadratic class: delta_c = mean(q0) + c1 mean(r1 s2) + c2 mean(r2 s1), q0 = (r1 s1 + r2 s2) / 2.
  band credit      c = (0, 0)
  A3 (whole) credit c = (1/2, 1/2)
  lambda-mixture   lambda * band + (1 - lambda) * A3  ->  c = ((1 - lambda) / 2) * (1, 1)
  oracle           c*(Sigma) = -Var(q)^-1 Cov(q, q0)       (not available in practice)
  minimax          c_mm = argmin_c max_{Sigma in S} n Var_Sigma(delta_c)   (convex in c; grid search)
  estimated CV     c_hat from the other half of the batch (2-fold cross-fit, averaged), unbiased by construction
All Gaussian variances are exact (Isserlis: Cov(Z'AZ, Z'BZ) = 2 tr(A S B S)); the estimated CV and the heavy-tailed
case use Monte Carlo.  usage: python code/mc_minimax_cv.py  -> results/mc_minimax_cv.json, results/MC_MINIMAX_CV.md
"""
import itertools
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R1, R2, S1, S2 = range(4)


def E(a, b):
    m = np.zeros((4, 4))
    m[a, b] += .5
    m[b, a] += .5
    return m


A0 = .5 * (E(R1, S1) + E(R2, S2))
U = [E(R1, S2), E(R2, S1)]


def sigma(mu, rho_s, rho_r):
    s = np.eye(4)
    s[R1, S1] = s[S1, R1] = s[R2, S2] = s[S2, R2] = mu
    s[S1, S2] = s[S2, S1] = rho_s
    s[R1, R2] = s[R2, R1] = rho_r
    return s


def quad_moments(s):
    """Per-observation Var(q0), Cov(q, q0), Var(q) under N(0, s)."""
    c = lambda a, b: 2 * np.trace(a @ s @ b @ s)
    v0 = c(A0, A0)
    g = np.array([c(u, A0) for u in U])
    h = np.array([[c(u, w) for w in U] for u in U])
    return v0, g, h


def var_c(mom, c):
    v0, g, h = mom
    c = np.atleast_2d(c)
    return v0 + 2 * c @ g + np.einsum("ij,jk,ik->i", c, h, c)


def sample(rng, s, n, nu=None):
    z = rng.multivariate_normal(np.zeros(4), s, size=n)
    if nu:  # multivariate t with the same scatter, rescaled to the same covariance
        z = z / np.sqrt(rng.chisquare(nu, size=(n, 1)) / nu) * np.sqrt((nu - 2) / nu)
    return z


def products(z):
    q0 = .5 * (z[:, R1] * z[:, S1] + z[:, R2] * z[:, S2])
    q = np.stack([z[:, R1] * z[:, S2], z[:, R2] * z[:, S1]], 1)
    return q0, q


def c_hat(q0, q):
    qc = q - q.mean(0)
    h = qc.T @ qc / max(len(q) - 1, 1)
    g = qc.T @ (q0 - q0.mean()) / max(len(q) - 1, 1)
    return -np.linalg.solve(h + 1e-9 * np.eye(2), g)


def est_cv(q0, q):
    """2-fold cross-fit control-variate estimate of mu (each half uses c from the other half)."""
    n = len(q0) // 2
    a, b = slice(0, n), slice(n, 2 * n)
    ca, cb = c_hat(q0[b], q[b]), c_hat(q0[a], q[a])
    return .5 * ((q0[a] + q[a] @ ca).mean() + (q0[b] + q[b] @ cb).mean())


def main():
    rng = np.random.default_rng(20261214)
    mu = .3
    grid_s = [sigma(mu, rs, rr) for rs in np.linspace(-.8, .8, 17) for rr in (0., .5)]
    grid_s = [s for s in grid_s if np.linalg.eigvalsh(s).min() > 1e-6]
    moms = [quad_moments(s) for s in grid_s]
    # minimax over the uncertainty set (grid search on c, step 0.005)
    ax = np.arange(-1, 1.0001, .005)
    cs = np.array(list(itertools.product(ax, ax)))
    worst = np.max(np.stack([var_c(m, cs) for m in moms]), 0)
    c_mm = cs[np.argmin(worst)]
    lam_grid = [0., .25, .5, .75, 1.]
    est = {"band(c=0)": np.zeros(2), "A3(c=1/2)": np.full(2, .5), "minimax": c_mm}
    for lam in lam_grid[1:-1]:
        est[f"lambda={lam}"] = np.full(2, (1 - lam) / 2)
    rows = []
    for s, m in zip(grid_s, moms):
        v0, g, h = m
        cstar = -np.linalg.solve(h, g)
        orc = float(var_c(m, cstar)[0])
        row = dict(rho_s=round(float(s[S1, S2]), 3), rho_r=float(s[R1, R2]), oracle=orc, c_star=cstar.round(4).tolist())
        for k, c in est.items():
            row[k] = float(var_c(m, c)[0])
        rows.append(row)
    keys = list(est)
    summary = {k: dict(worst=max(r[k] for r in rows), worst_regret=max(r[k] / r["oracle"] for r in rows),
                       mean_regret=float(np.mean([r[k] / r["oracle"] for r in rows]))) for k in keys}
    # Monte Carlo: estimated CV (finite n) vs fixed rules, Gaussian and t3, at three Sigma points
    mc = []
    reps = 4000
    for (rs, rr), n, nu in itertools.product([(0., 0.), (.8, 0.), (-.8, .5)], (16, 64, 256), (None, 6)):
        s = sigma(mu, rs, rr)
        out = {k: [] for k in keys + ["estCV"]}
        for _ in range(reps):
            q0, q = products(sample(rng, s, n, nu))
            for k, c in est.items():
                out[k].append(q0.mean() + q.mean(0) @ c)
            out["estCV"].append(est_cv(q0, q))
        mc.append(dict(rho_s=rs, rho_r=rr, n=n, dist="t6" if nu else "gauss",
                       **{k: dict(bias=float(np.mean(v) - mu), nvar=float(n * np.var(v))) for k, v in out.items()}))
    res = dict(label="SYNTHETIC toy (Gaussian / t6), not ACE-Step", mu=mu, c_minimax=c_mm.tolist(),
               uncertainty_set="rho_s in [-0.8, 0.8] (17 pts) x rho_r in {0, 0.5}, unit variances, mu = 0.3",
               exact_rows=rows, exact_summary=summary, mc=mc, mc_reps=reps)
    (ROOT / "results" / "mc_minimax_cv.json").write_text(json.dumps(res, indent=1))
    lines = ["# MC_MINIMAX_CV(SYNTHETIC 高斯 / t6 玩具模型,不是 ACE-Step)", "",
             f"不確定集合:{res['uncertainty_set']}。minimax c = {np.round(c_mm, 3).tolist()}。數值為每觀測變異 n·Var(越小越好);"
             "regret = 變異 / oracle 變異。所有估計量都無偏(高斯精確式)。", "",
             "## 1. 精確式(高斯)", "", "| 估計量 | 最差變異 | 最差 regret | 平均 regret |", "|---|---|---|---|"]
    for k in keys:
        v = summary[k]
        lines.append(f"| {k} | {v['worst']:.3f} | {v['worst_regret']:.2f} | {v['mean_regret']:.2f} |")
    lines += ["", f"## 2. Monte Carlo({reps} 次;estCV = 2-fold 交叉擬合估計 c)", "",
              "| ρ_s | ρ_r | n | 分佈 | band | A3 | λ=0.5 | minimax | estCV | estCV 偏差 |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in mc:
        lines.append(f"| {r['rho_s']} | {r['rho_r']} | {r['n']} | {r['dist']} | {r['band(c=0)']['nvar']:.3f} | "
                     f"{r['A3(c=1/2)']['nvar']:.3f} | {r['lambda=0.5']['nvar']:.3f} | {r['minimax']['nvar']:.3f} | "
                     f"{r['estCV']['nvar']:.3f} | {r['estCV']['bias']:+.4f} |")
    (ROOT / "results" / "MC_MINIMAX_CV.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
