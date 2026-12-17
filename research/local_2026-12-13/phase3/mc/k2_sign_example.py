"""K2 sign condition: a numeric example with a e - b d < 0 (stationary max = descent direction).

rho(lam) = (a + lam b)^2 / (c + 2 lam d + lam^2 e). The ascent-constrained objective (eta >= 0) is
rho+(lam) = max(a + lam b, 0)^2 / (...). Moments are PSD (det > 0); values chosen by hand.
Also an MC realisation: Gaussian (gG, gL) with these first/second moments, one-step improvement
on J(theta) = g*.theta - ||theta||^2/2 with the optimal eta >= 0.
"""
import numpy as np
from common import save_json

a, b, c, d, e = 0.1, 1.0, 1.0, 0.5, 1.0
lam_star = (b * c - a * d) / (a * e - b * d)
grid = np.linspace(-20, 20, 400001)
rho = (a + grid * b) ** 2 / (c + 2 * grid * d + grid ** 2 * e)
rho_plus = np.maximum(a + grid * b, 0) ** 2 / (c + 2 * grid * d + grid ** 2 * e)
lam01 = np.linspace(0, 1, 1001)
rp01 = np.maximum(a + lam01 * b, 0) ** 2 / (c + 2 * lam01 * d + lam01 ** 2 * e)
# MC realisation in 2-D: g* = (1, 0); gG = (a, *), gL = (b, *) with the given second moments
rng = np.random.default_rng(0)
mu = np.array([a, 0.0, b, 0.0])                    # [gG_x, gG_y, gL_x, gL_y]
# covariance S (c, d, e split over x, y); the sampled second moments are S + mu mu^T
S = np.array([[c / 2, 0, d / 2, 0], [0, c / 2, 0, d / 2], [d / 2, 0, e / 2, 0], [0, d / 2, 0, e / 2]])
v = rng.multivariate_normal(mu, S, size=2_000_000)
gG, gL = v[:, :2], v[:, 2:]
res = []
for lam in (lam_star, 0.0, 0.5, 1.0, 5.0, 50.0):
    g = gG + lam * gL
    A = g[:, 0].mean(); C = (g ** 2).sum(1).mean()
    res.append({"lam": float(lam), "A=g*.E g": float(A), "E||g||^2": float(C),
                "best_improvement_eta>=0": float(max(A, 0) ** 2 / (2 * C)),
                "best_improvement_any_eta": float(A ** 2 / (2 * C))})
out = {"a": a, "b": b, "c": c, "d": d, "e": e, "det": c * e - d * d, "ae_minus_bd": a * e - b * d,
       "lam_star": lam_star, "grid_argmax_rho": float(grid[np.argmax(rho)]), "rho_at_lam_star": float((a + lam_star * b) ** 2 / (c + 2 * lam_star * d + lam_star ** 2 * e)),
       "a_plus_lamstar_b": a + lam_star * b, "sup_rho_plus_grid": float(rho_plus.max()), "argmax_rho_plus_grid": float(grid[np.argmax(rho_plus)]),
       "b2_over_e": b * b / e, "best_lam_in_[0,1]_eta>=0": float(lam01[np.argmax(rp01)]), "mc": res,
       "note_mc": "MC moments are those of the sampled Gaussian (second moments = S + mu mu^T), so A and E||g||^2 differ slightly from (a,b,c,d,e); signs are what matters"}
save_json("k2_sign_example.json", out)
for k, v_ in out.items():
    print(k, v_)
