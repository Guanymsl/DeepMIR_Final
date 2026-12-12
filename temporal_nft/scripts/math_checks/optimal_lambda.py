"""CPU check of the optimal temporal-credit strength (report: docs/report_parts/math_lambda.md).

Model: per draw, g0 = Eg0 + e0, h = mu_h + e_h with Cov(e_h, e0) = C (same rollout), target g*.
MSE(lam) = E||g0 + lam h - g*||^2 is quadratic; lam* = E[h.(g* - g0)] / E||h||^2
         = (-mu_h.b0 - tr C) / (||mu_h||^2 + tr Sigma_h),   b0 = Eg0 - g*.
Checks: (1) closed form vs Monte Carlo grid minimum; (2) gain = (E[h.(g*-g0)])^2 / E||h||^2;
(3) mean-zero perturbation independent of g0 gives lam* = 0; (4) preconditioned metric D;
(5) clipping makes g(lam) piecewise affine: exact below lam_sat, kinked above; (6) per-second RM noise lowers lam*.
Writes results/math_checks/optimal_lambda.json when run from the repository root.
"""
import json
import os

import numpy as np

rng = np.random.default_rng(20261212)
out = {}

# (1)-(2) generic correlated case
d, n = 40, 400_000
g_star = rng.normal(size=d)
b0 = 0.6 * rng.normal(size=d)                      # bias of the standard gradient
mu_h = -0.5 * b0 + 0.2 * rng.normal(size=d)        # temporal direction partly corrects the bias
A = rng.normal(size=(d, d)) / np.sqrt(d)
Bm = rng.normal(size=(d, d)) / np.sqrt(d)
z1, z2 = rng.normal(size=(n, d)), rng.normal(size=(n, d))
e0 = z1 @ A.T
eh = (0.5 * z1 + z2) @ Bm.T                        # correlated with e0 through z1
g0 = g_star + b0 + e0
h = mu_h + eh
num_mc = np.mean(np.sum(h * (g_star - g0), 1))
den_mc = np.mean(np.sum(h * h, 1))
C = 0.5 * Bm @ A.T                                 # Cov(eh, e0)
Sig_h = Bm @ (1.25 * np.eye(d)) @ Bm.T
lam_closed = (-mu_h @ b0 - np.trace(C)) / (mu_h @ mu_h + np.trace(Sig_h))
grid = np.linspace(-1, 2, 3001)
mse = [np.mean(np.sum((g0 + l * h - g_star) ** 2, 1)) for l in grid[::50]]
lam_grid = grid[::50][int(np.argmin(mse))]
gain_mc = np.mean(np.sum((g0 - g_star) ** 2, 1)) - np.mean(np.sum((g0 + lam_closed * h - g_star) ** 2, 1))
out["generic"] = dict(lam_closed=float(lam_closed), lam_mc_ratio=float(num_mc / den_mc), lam_grid_coarse=float(lam_grid),
                      gain_mc=float(gain_mc), gain_formula=float(num_mc ** 2 / den_mc))

# (3) mean-zero perturbation independent of g0 (permutation-like local credit)
eh3 = z2 @ Bm.T
lam_perm = np.mean(np.sum(eh3 * (g_star - g0), 1)) / np.mean(np.sum(eh3 * eh3, 1))
out["mean_zero_independent"] = dict(lam_star=float(lam_perm),
                                    mse_increase_at_lam1=float(np.mean(np.sum(eh3 ** 2, 1))))

# (4) preconditioned metric: lam*_D = E[h' D^-1 (g*-g0)] / E[h' D^-1 h]
Dinv = 1 / (0.1 + rng.random(d))
lamD = np.mean(np.sum(h * Dinv * (g_star - g0), 1)) / np.mean(np.sum(h * Dinv * h, 1))
gridD = np.linspace(lamD - 0.5, lamD + 0.5, 201)
mseD = [np.mean(np.sum(Dinv * (g0[:50_000] + l * h[:50_000] - g_star) ** 2, 1)) for l in gridD]
out["preconditioned"] = dict(lam_D=float(lamD), lam_D_grid=float(gridD[int(np.argmin(mseD))]), lam_euclid=float(num_mc / den_mc))

# (5) clipping: w = clip(G + lam L, 0, 1) on a 4x30 group, g = K w; affine up to lam_sat
G4 = 0.5 + rng.uniform(-0.3, 0.3, size=(4, 1)) * np.ones((1, 30))
L = rng.normal(scale=0.15, size=(4, 30)); L -= L.mean(1, keepdims=True); L -= L.mean(0, keepdims=True)
K = rng.normal(size=(8, 120))
gap = np.where(L > 0, (1 - G4) / np.maximum(L, 1e-12), G4 / np.maximum(-L, 1e-12))
lam_sat = float(gap.min())
g = lambda lam: K @ np.clip(G4 + lam * L, 0, 1).ravel()
lin = lambda lam: K @ G4.ravel() + lam * (K @ L.ravel())
out["clipping"] = dict(lam_sat=lam_sat,
                       affine_err_below=float(np.abs(g(0.99 * lam_sat) - lin(0.99 * lam_sat)).max()),
                       affine_err_at_3x=float(np.abs(g(3 * lam_sat) - lin(3 * lam_sat)).max()),
                       row_mean_shift_at_3x=float(np.abs(np.clip(G4 + 3 * lam_sat * L, 0, 1).mean(1) - G4.mean(1)).max()))

# (6) noisy per-second credit: h = h_true + noise, lam* shrinks with noise variance
res = []
for s in (0.0, 0.5, 1.0, 2.0):
    hn = h + s * rng.normal(size=h.shape)
    res.append(dict(noise_sd=s, lam_star=float(np.mean(np.sum(hn * (g_star - g0), 1)) / np.mean(np.sum(hn * hn, 1)))))
out["noisy_local_credit"] = res

print(json.dumps(out, indent=1))
if os.path.isdir("results"):
    os.makedirs("results/math_checks", exist_ok=True)
    json.dump(out, open("results/math_checks/optimal_lambda.json", "w"), indent=1)
