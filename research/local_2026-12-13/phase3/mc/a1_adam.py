"""A1: does Adam amplify a localized (tail-only) reward bias as lambda grows, unlike SGD?

Part A  scalar check of the stationary Adam step: g = m + sg*xi, Adam(b1=.9, b2=.999, eps=1e-8);
        long-run mean step / lr vs m / sqrt(m^2 + sg^2).
Part B  K1 shared-basis policy, K=10 localized RBF basis (width 3 bins), T=30, AR(1) .7,
        true quality f_t = a_t x_t - b_t x_t^2 (local, distributed over all bins),
        proxy reward r_t = f_t + beta x_t 1{t>=25} + noise(sd 1)   (tail-only bias, beta = 1).
        Each step: B=8 groups x G=4 at the current theta, A6 credit, gradient
        g = (1/(BG)) sum clip(c) h  (vendored: group s + eps, clip L=5) -- and a clean variant
        (fixed sigma, no clip) where SGD is exactly lambda-invariant in expectation under locality.
        Optimisers: Adam(lr) for all lambda; SGD with lr(lambda) = eta0 * ||E g_0|| / ||E g_lambda||
        (matched expected step at theta0, eta0 matched to Adam's early step length at lambda=0).
        Tracked (exact, analytic): Delta Q = E[Q](theta)-E[Q](theta0) and Delta Bias = (1/T) sum_{t>=25}
        beta (m_t - m0_t), plus displacement along u_bias and u_Q (unit gradients at theta0).
        Null control: beta = 0 (tail drift caused by quality learning alone).
Runs are vectorised: seeds x lambda x optimiser.
"""
import math
import sys
import time

import numpy as np

from common import save_json, EPS
from k1_model import Model

T, G, BB, K, Lc = 30, 4, 8, 10, 5.0
LAMS = (0.0, 0.25, 0.5, 1.0)


def part_a(rng, steps=60000, burn=5000):
    out = []
    lr, b1, b2, eps = 1.0, 0.9, 0.999, 1e-8
    snrs = np.array([0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0])
    R = 64                                          # independent replicas
    m = snrs[:, None] * np.ones((1, R)); sg = 1.0
    mom = np.zeros_like(m); v = np.zeros_like(m)
    acc = np.zeros_like(m); n = 0
    for k in range(1, steps + 1):
        g = m + sg * rng.standard_normal(m.shape)
        mom = b1 * mom + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        step = lr * (mom / (1 - b1 ** k)) / (np.sqrt(v / (1 - b2 ** k)) + eps)
        if k > burn:
            acc += step; n += 1
    mean = acc / n
    for i, s in enumerate(snrs):
        out.append({"snr": float(s), "mean_step_over_lr": float(mean[i].mean()),
                    "se": float(mean[i].std(ddof=1) / math.sqrt(R)),
                    "pred_m_over_sqrt_m2_s2": float(s / math.sqrt(s * s + 1))})
    return out


def model(beta, variant):
    """variant 'local': quality f_t = a_t x_t - b_t x_t^2 only (every component localized; the claim's
    premise 'distributed components less amplified' does not hold -> null for differential effects).
    variant 'distributed': small local quality + a distributed coherence term
    Qglob = -gamma (mean_t x_t - c0)^2 added identically to every bin (K1: not amplified by lambda)."""
    rng = np.random.default_rng(3)
    M = Model(T=T, K=K, rho=0.7, kind="rbf")
    M.Bm = M.Bm / M.Bm.sum(1, keepdims=True).mean()          # O(1) column scale
    if variant == "local":
        a = 1.0 + 0.5 * rng.standard_normal(T); b = 0.5 * np.ones(T); M.gamma = 0.0; M.noise_sd = 1.0
    else:
        a = 0.3 + 0.15 * rng.standard_normal(T); b = 0.15 * np.ones(T); M.gamma = 2.0; M.noise_sd = 2.0
    M.c0 = 1.0
    for t in range(T):
        M.g[t, t] = a[t] + (beta if t >= 25 else 0.0)
        M.Hd.append((t, t, t, -b[t]))
    return M, a, b


def sample_r(M, m, rng, shape):
    """m [R,T] -> rewards r and eta = Sx^{-1} xi with shape [R, *shape, T]."""
    z = rng.standard_normal((m.shape[0],) + shape + (T,))
    xi = z @ M.L.T
    x = m.reshape((m.shape[0],) + (1,) * len(shape) + (T,)) + xi
    eta = xi @ M.P
    f = x * np.diag(M.g)
    for (u, aa, bb, coef) in M.Hd:
        f[..., u] += coef * x[..., aa] * x[..., bb]
    if M.gamma > 0:
        f = f - M.gamma * ((x.mean(-1, keepdims=True) - M.c0) ** 2)
    return f + M.noise_sd * rng.standard_normal(f.shape), eta


def grad_batch(M, theta, lam, rng, mode):
    """theta [R,K] -> gradients [R,K] for one batch per run."""
    r, eta = sample_r(M, theta @ M.Bm.T, rng, (BB, G))
    R = r.mean(-1)
    Rc = R - R.mean(-1, keepdims=True)
    if mode == "vendored":
        d = R.std(-1) + EPS
    else:                                                    # clean: fixed sigma, no clip
        d = np.full(R.shape[:-1], M.sigma_fixed)
    loc = (r - r.mean(-2, keepdims=True)) - Rc[..., None]
    c = Rc[..., None] / d[..., None, None] + lam[:, None, None, None] * loc / d[..., None, None]
    if mode == "vendored":
        c = np.clip(c, -Lc, Lc)
    return (c * eta).sum((1, 2)) @ M.Bm / (BB * G)


def objectives(theta, M, a, b, beta):
    """exact E[true quality] (local + distributed) and the tail-mean functional."""
    m = theta @ M.Bm.T
    Q = ((a * m - b * (m ** 2 + np.diag(M.Sx))) / T).sum(-1)
    if M.gamma > 0:
        Q = Q - M.gamma * ((m.mean(-1) - M.c0) ** 2 + M.Sx.sum() / T ** 2)
    return Q, m[..., 25:].sum(-1) / T


def grad_Q(theta, M, a, b):
    m = theta @ M.Bm.T
    gm = (a - 2 * b * m) / T
    if M.gamma > 0:
        gm = gm - 2 * M.gamma * (m.mean() - M.c0) / T
    return M.Bm.T @ gm


def part_b(beta, mode, variant, seeds=24, steps=2000, lr=0.01, seed=0):
    rng = np.random.default_rng(seed)
    M, a, b = model(beta, variant)
    rp, _ = sample_r(M, np.zeros((1, T)), rng, (200000,))
    M.sigma_fixed = float(rp.mean(-1).std())
    theta0 = np.zeros(K)
    # expected gradient norms at theta0 per lambda (for SGD step matching)
    lam_arr = np.repeat(np.array(LAMS), 500)
    gs = grad_batch(M, np.zeros((len(lam_arr), K)), lam_arr, rng, mode)
    Eg = np.array([gs[lam_arr == l].mean(0) for l in LAMS])
    norms = np.linalg.norm(Eg, axis=1)
    # Adam pilot: early step length at lambda = 0
    nL = len(LAMS)
    lam_runs = np.tile(np.repeat(np.array(LAMS), seeds), 2)          # Adam block, SGD block
    is_adam = np.repeat([True, False], nL * seeds)
    Rn = len(lam_runs)
    theta = np.zeros((Rn, K))
    mom = np.zeros((Rn, K)); v = np.zeros((Rn, K))
    b1, b2, eps = 0.9, 0.999, 1e-8
    # eta0: SGD step at lambda=0 equal to Adam's mean early step length (first 200 steps, pilot below)
    pil = np.zeros((seeds, K)); pm = np.zeros_like(pil); pv = np.zeros_like(pil); L0 = []
    for k in range(1, 201):
        g = grad_batch(M, pil, np.zeros(seeds), rng, mode)
        pm = b1 * pm + (1 - b1) * g; pv = b2 * pv + (1 - b2) * g * g
        st = lr * (pm / (1 - b1 ** k)) / (np.sqrt(pv / (1 - b2 ** k)) + eps)
        pil = pil + st
        L0.append(np.linalg.norm(st, axis=1).mean())
    eta0 = float(np.mean(L0) / norms[0])
    lr_sgd = {l: eta0 * norms[0] / norms[i] for i, l in enumerate(LAMS)}
    lr_vec = np.array([lr_sgd[l] for l in lam_runs])
    Q0, B0 = objectives(theta0, M, a, b, max(beta, 1e-12))
    gQ = grad_Q(theta0, M, a, b)
    gB = M.Bm.T @ (np.r_[np.zeros(25), np.ones(5)] / T)
    uQ, uB = gQ / np.linalg.norm(gQ), gB / np.linalg.norm(gB)
    ckpts = sorted(set([c for c in (100, 250, 500, 1000, 2000, 4000) if c <= steps] + [steps]))
    traj = {}
    for k in range(1, steps + 1):
        g = grad_batch(M, theta, lam_runs, rng, mode)
        mom = b1 * mom + (1 - b1) * g; v = b2 * v + (1 - b2) * g * g
        adam_step = lr * (mom / (1 - b1 ** k)) / (np.sqrt(v / (1 - b2 ** k)) + eps)
        sgd_step = lr_vec[:, None] * g
        theta = theta + np.where(is_adam[:, None], adam_step, sgd_step)
        if k in ckpts:
            Q, Bi = objectives(theta, M, a, b, max(beta, 1e-12))
            Bi_unit = (theta @ M.Bm.T)[:, 25:].sum(-1) / T          # tail-mean functional (beta-free)
            rows = []
            for opt_i, opt in enumerate(("adam", "sgd")):
                for l in LAMS:
                    sel = (is_adam == (opt == "adam")) & (lam_runs == l)
                    dQ = Q[sel] - Q0; dB = Bi_unit[sel]
                    pb = theta[sel] @ uB; pq = theta[sel] @ uQ
                    rows.append({"opt": opt, "lam": l,
                                 "dQ": float(dQ.mean()), "dQ_se": float(dQ.std(ddof=1) / math.sqrt(seeds)),
                                 "dTail": float(dB.mean()), "dTail_se": float(dB.std(ddof=1) / math.sqrt(seeds)),
                                 "proj_bias": float(pb.mean()), "proj_bias_se": float(pb.std(ddof=1) / math.sqrt(seeds)),
                                 "proj_Q": float(pq.mean()), "proj_Q_se": float(pq.std(ddof=1) / math.sqrt(seeds)),
                                 "theta_norm": float(np.linalg.norm(theta[sel], axis=1).mean())})
            traj[k] = rows
    return {"beta": beta, "mode": mode, "variant": variant, "lr_adam": lr, "eta0": eta0, "lr_sgd": lr_sgd,
            "Eg_norm_theta0": dict(zip(map(str, LAMS), norms.tolist())),
            "cos_Eg_lam_vs_lam0": [float(Eg[i] @ Eg[0] / norms[i] / norms[0]) for i in range(nL)],
            "cos_uQ_uB": float(uQ @ uB), "sigma_fixed": M.sigma_fixed, "traj": traj, "seeds": seeds}


def main(seeds=24, steps=2000):
    t0 = time.time()
    rng = np.random.default_rng(1)
    out = {"part_a": part_a(rng)}
    for row in out["part_a"]:
        print("A", row, flush=True)
    out["part_b"] = {}
    for variant, lr in (("distributed", 0.003), ("local", 0.003)):
        for beta in (1.0, 0.0):
            for mode in ("vendored", "clean"):
                res = part_b(beta, mode, variant, seeds=seeds, steps=steps, lr=lr,
                             seed=int(beta * 10) + (mode == "clean") + 100 * (variant == "local"))
                out["part_b"][f"{variant}_beta{beta}_{mode}"] = res
                print(f"{variant} beta={beta} {mode} done {time.time()-t0:.0f}s  "
                      f"lr_sgd={ {k: round(float(v), 5) for k, v in res['lr_sgd'].items()} } "
                      f"cos(Eg_lam,Eg_0)={[round(c, 4) for c in res['cos_Eg_lam_vs_lam0']]}", flush=True)
                for kk in sorted(res["traj"]):
                    if kk not in (250, steps):
                        continue
                    for row in res["traj"][kk]:
                        print(f"   step {kk} {row['opt']:4s} lam={row['lam']:.2f} dQ={row['dQ']:.4f}±{row['dQ_se']:.4f} "
                              f"dTail={row['dTail']:.4f}±{row['dTail_se']:.4f} projB={row['proj_bias']:.3f} "
                              f"projQ={row['proj_Q']:.3f}", flush=True)
                save_json("a1_adam.json", out)


if __name__ == "__main__":
    main(*(int(a) for a in sys.argv[1:]))
