"""K2: one-step optimal lambda, lambda* = (b c - a d)/(a e - b d), for g_lam = gG + lam gL.

Model: K1 linear-Gaussian policy (cos basis, K=6, AR(1)); true quality Q = the k1 "nonlocal"
quadratic rewards; proxy reward r_t = q_t(x) + beta x_t 1{t >= 25} + noise (tail-only RM bias).
E[Q](theta) and E[R](theta) are exactly quadratic in theta, so one-step improvements are exact.
Per-group moments of (gG, gL) (fixed sigma, as in the claim; random group s as a variant) give
batch moments for B groups: E[g g^T] = mu mu^T + (S - mu mu^T)/B.

Checks
 1. formula vs fine grid argmax of rho(lam) = (g*.mu_lam)^2 / E||g_lam||^2 (targets: proxy g_R, true g_Q)
 2. maximum/minimum: second stationary point is -a/b (rho = 0); lambda* is the global max of rho on
    R u {inf}; sign(a + lambda* b) = sign(a e - b d) decides whether the mean step at lambda* is
    ascent (eta > 0) -- scanned over targets g_Q - alpha g_bias.
 3. independent check with simulated SGD steps on the EXACT quadratic E[Q]: for each lam on a grid,
    fresh batches, eta on a grid, mean improvement, best eta; argmax lam vs lambda* (identity metric,
    the claim) and vs lambda*_H (same formula with the curvature metric -H_Q instead of the identity).
"""
import math
import sys
import time

import numpy as np

from common import save_json, credit_np, EPS
from k1_kernel import make

T, G, BATCH = 30, 4, 8


def build(beta=1.0):
    M = make("nonlocal")
    Mq = make("nonlocal")                     # quality only (for exact targets)
    # weaker cross-time quadratic coupling (0.5 -> 0.2) so that E[Q] is strictly concave in theta
    # (with 0.5 the tridiagonal Hessian is indefinite and one-step improvements are unbounded)
    for Mod in (M, Mq):
        Mod.Hd = [(u, a, b, coef if a == b else 0.2) for (u, a, b, coef) in Mod.Hd]
    for t in range(25, T):
        M.g[t, t] += beta
    Mb = make("null")                          # bias only (linear, gradient direction of the bias)
    for t in range(25, T):
        Mb.g[t, t] = beta
    Mb.theta = M.theta.copy()
    return M, Mq, Mb


def hessian(Mod):
    """theta-Hessian of E[R] = B^T (sum_u q_u (H_u + H_u^T)) B (exact for quadratic f)."""
    Hm = np.zeros((T, T))
    for (u, a, b, coef) in Mod.Hd:
        Hm[a, b] += coef / T
        Hm[b, a] += coef / T
    return Mod.Bm.T @ Hm @ Mod.Bm


def moments(M, N, seed, scale_mode, chunk=20000):
    rng = np.random.default_rng(seed)
    _, _, fp = M.sample(rng, (200000,))
    sigma = float(M.rewards(rng, fp).mean(-1).std())
    K = M.K
    S1 = np.zeros(2 * K); S2 = np.zeros((2 * K, 2 * K)); n = 0
    while n < N:
        m = min(chunk, N - n)
        _, eta, f = M.sample(rng, (m, G))
        r = M.rewards(rng, f)
        sc = None if scale_mode == "rand" else sigma - EPS
        _, ag, loc, _, _ = credit_np(r, 1.0, scale=sc, clip=False)
        gG = (ag[..., None] * eta).sum(1) @ M.Bm / G
        gL = (loc * eta).sum(1) @ M.Bm / G
        v = np.concatenate([gG, gL], 1)
        S1 += v.sum(0); S2 += v.T @ v; n += m
    return S1 / n, S2 / n, sigma


def coefs(mu, S, gstar, Bsz, metric=None):
    K = len(mu) // 2
    E2 = np.outer(mu, mu) + (S - np.outer(mu, mu)) / Bsz
    W = np.eye(K) if metric is None else metric
    a, b = gstar @ mu[:K], gstar @ mu[K:]
    c = np.trace(W @ E2[:K, :K]); d = np.trace(W @ E2[:K, K:]); e = np.trace(W @ E2[K:, K:])
    return a, b, c, d, e


def lam_star(a, b, c, d, e):
    return (b * c - a * d) / (a * e - b * d)


def rho(lam, a, b, c, d, e):
    return (a + lam * b) ** 2 / (c + 2 * lam * d + lam ** 2 * e)


def main(N=400000, n_steps=4000):
    t0 = time.time()
    M, Mq, Mb = build()
    gQ, gR, gB = Mq.grad_ER(), M.grad_ER(), Mb.grad_ER()
    HQ = hessian(Mq)
    assert np.linalg.eigvalsh(HQ).max() < 0, "E[Q] must be concave for the one-step check"
    out = {"gQ": gQ, "gR": gR, "g_bias": gB, "HQ_eigs": np.linalg.eigvalsh(HQ),
           "cos_gR_gQ": float(gR @ gQ / np.linalg.norm(gR) / np.linalg.norm(gQ))}
    grid = np.linspace(-3, 30, 330001)
    for scale_mode in ("fixed", "rand"):
        mu, S, sigma = moments(M, N, 5 + (scale_mode == "rand"), scale_mode)
        res = {"sigma_fixed": sigma}
        for tname, gstar in (("proxy_R", gR), ("true_Q", gQ)):
            for Bsz in (1, 8, 32):
                for mname, W in (("identity", None), ("curvature_-HQ", -HQ)):
                    a, b, c, d, e = coefs(mu, S, gstar, Bsz, W)
                    ls = lam_star(a, b, c, d, e)
                    vals = rho(grid, a, b, c, d, e)
                    lg = float(grid[np.argmax(vals)])
                    res[f"{tname}_B{Bsz}_{mname}"] = {
                        "a": a, "b": b, "c": c, "d": d, "e": e, "lam_star": float(ls), "grid_argmax": lg,
                        "second_stationary_-a/b": float(-a / b), "rho_at_lam_star": float(rho(ls, a, b, c, d, e)),
                        "rho_inf_b2/e": float(b * b / e), "ae_minus_bd": float(a * e - b * d),
                        "a_plus_lamstar_b": float(a + ls * b)}
        # (2) sign scan over targets g_Q - alpha g_bias (B=8, identity metric)
        scan = []
        for alpha in np.linspace(-2, 6, 33):
            gstar = gQ - alpha * gB
            a, b, c, d, e = coefs(mu, S, gstar, BATCH)
            ls = lam_star(a, b, c, d, e)
            vals = rho(grid, a, b, c, d, e)
            # constrained optimum: eta >= 0 and lam in [0, 1]
            lam01 = np.linspace(0, 1, 1001)
            imp = np.maximum(a + lam01 * b, 0) ** 2 / (c + 2 * lam01 * d + lam01 ** 2 * e)
            scan.append({"alpha": float(alpha), "lam_star": float(ls), "grid_argmax": float(grid[np.argmax(vals)]),
                         "ae_minus_bd": float(a * e - b * d), "a_plus_lamstar_b": float(a + ls * b),
                         "best_lam_in_[0,1]_eta>=0": float(lam01[np.argmax(imp)])})
        res["sign_scan"] = scan
        out[scale_mode] = res
        print(scale_mode, "moments done", f"{time.time()-t0:.0f}s", flush=True)
        for k, v in res.items():
            if isinstance(v, dict):
                print(f"  {k}: lam*={v['lam_star']:.4f} grid={v['grid_argmax']:.4f} ae-bd={v['ae_minus_bd']:.3g} a+l*b={v['a_plus_lamstar_b']:.3g}")
    # (3) simulated SGD steps on exact E[Q], fixed sigma, batch 8. For every lam the exact one-step
    # change is DeltaE[Q](eta) = eta*lin + eta^2/2*quad (E[Q] quadratic); averaging over fresh batches
    # gives A(lam) = E[lin], C(lam) = -E[quad], best step eta = A/C and best improvement A^2/(2C).
    rng = np.random.default_rng(99)
    sigma = out["fixed"]["sigma_fixed"]
    lams = np.round(np.arange(0, 0.6001, 0.005), 4)
    nblk = 20
    A = np.zeros((nblk, len(lams))); C = np.zeros((nblk, len(lams))); nb = np.zeros(nblk)
    for rep in range(n_steps // 200):
        m = 200
        _, eta_s, f = M.sample(rng, (m, BATCH, G))
        r = M.rewards(rng, f)
        _, ag, loc, _, _ = credit_np(r, 1.0, scale=sigma - EPS, clip=False)
        gG = ((ag[..., None] * eta_s).sum(2) @ M.Bm / G).mean(1)      # [m, K] batch of 8 groups
        gL = ((loc * eta_s).sum(2) @ M.Bm / G).mean(1)
        j = rep % nblk
        for i, lam in enumerate(lams):
            g = gG + lam * gL
            A[j, i] += (g @ gQ).sum()
            C[j, i] += -np.einsum("mk,kl,ml->m", g, HQ, g).sum()
        nb[j] += m
    def best_lam(sel):
        a_ = A[sel].sum(0) / nb[sel].sum(); c_ = C[sel].sum(0) / nb[sel].sum()
        return a_ ** 2 / (2 * c_), a_, c_
    imp, a_, c_ = best_lam(np.ones(nblk, bool))
    i_best = int(np.argmax(imp))
    jk = np.array([lams[np.argmax(best_lam(np.arange(nblk) != j)[0])] for j in range(nblk)])
    se = float(np.sqrt((nblk - 1) / nblk * ((jk - jk.mean()) ** 2).sum()))
    ref = out["fixed"]
    out["sgd_steps"] = {"lams": lams, "best_improvement": imp, "best_eta": a_ / c_, "n_batches": int(nb.sum()),
                        "argmax_lam": float(lams[i_best]), "argmax_lam_se_jk": se,
                        "lam_star_identity": ref["true_Q_B8_identity"]["lam_star"],
                        "lam_star_curvature": ref["true_Q_B8_curvature_-HQ"]["lam_star"],
                        "improvement_at_lam_star_identity_over_max": float(np.interp(ref["true_Q_B8_identity"]["lam_star"], lams, imp) / imp.max()),
                        "improvement_lam0_over_max": float(imp[0] / imp.max()),
                        "improvement_lam1_note": "lam grid ends at 0.6"}
    print("SGD steps: argmax lam", lams[i_best], "+-", se, "lam*_id", ref["true_Q_B8_identity"]["lam_star"],
          "lam*_H", ref["true_Q_B8_curvature_-HQ"]["lam_star"], flush=True)
    save_json("k2_rayleigh.json", out)


if __name__ == "__main__":
    main(*(int(a) for a in sys.argv[1:]))
