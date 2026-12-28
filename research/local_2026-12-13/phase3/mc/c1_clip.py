"""C1: clipping attenuation (Stein) and its failure modes.

Part A  bivariate check of E[clip(X,-L,L) Y] = P(|X|<L) Cov(X,Y) for jointly Gaussian (X,Y), and
        what happens for non-Gaussian X (t3) and for X with nonzero mean (E[Y] != 0).
Part B  A6 credit in the linear-Gaussian shared-basis policy (G=4, T=30, K=10 localized RBF
        basis, circulant AR(1)), clipped credit clip(c,-L,L) (= the clip mapping, w = 1/2 + clip/2L)
        vs unclipped:  g_clip = (1/G) sum_it clip(c_it) h_it,  g_raw = (1/G) sum_it c_it h_it.
        Reported per scenario and lambda:
          kappa_hat      projection of E g_clip on E g_raw (scalar attenuation)
          kappa_stein    2 Phi(L / sd(c)) - 1   (claim, sd(c) = sd of the credit entries)
          P_inside       empirical P(|c| < L)
          angle_deg      angle(E g_clip, E g_raw) with jackknife SE (20 blocks)
          chi2_par       Mahalanobis test that E g_clip is parallel to E g_raw (df K-1)
          chi2_pert      test of the per-bin Stein prediction E g_clip = sum_t P_t E[c_t h_t]
                         (P_t from an independent pilot) -- exact for Gaussian c at fixed scale.
Scenarios: gaussian/t3 noise x fixed sigma/random group s x stationary/heteroscedastic tail
           (last 5 bins noise sd x3) x linear/nonlinear signal; null control: L = 1e6.
"""
import math
import sys
import time

import numpy as np
from scipy import stats

from common import credit_np, save_json, EPS
from k1_model import Model

T, G, L = 30, 4, 5.0


def part_a(rng, N=4_000_000):
    out = []
    for sdx in (2.0, 3.5, 5.0, 8.0):
        for rho in (0.3, 0.8):
            for kind in ("gauss", "t3", "gauss_mean1"):
                if kind == "t3":
                    X = rng.standard_t(3, N) / math.sqrt(3) * sdx
                    Y = rho * X / sdx + math.sqrt(1 - rho ** 2) * rng.standard_normal(N)
                else:
                    Z1, Z2 = rng.standard_normal(N), rng.standard_normal(N)
                    X = sdx * Z1 + (sdx if kind == "gauss_mean1" else 0.0)
                    Y = rho * Z1 + math.sqrt(1 - rho ** 2) * Z2 + (1.0 if kind == "gauss_mean1" else 0.0)
                lhs = np.clip(X, -L, L) * Y
                cov = np.mean((X - X.mean()) * (Y - Y.mean()))
                p_in = np.mean(np.abs(X) < L)
                rhs = p_in * cov
                out.append({"sd_x": sdx, "rho": rho, "kind": kind, "lhs": float(lhs.mean()),
                            "lhs_se": float(lhs.std(ddof=1) / math.sqrt(N)), "rhs_Pinside_cov": float(rhs),
                            "rhs_2Phi_cov": float((2 * stats.norm.cdf(L / X.std()) - 1) * cov),
                            "z": float((lhs.mean() - rhs) / (lhs.std(ddof=1) / math.sqrt(N))),
                            "lhs_centeredY": float(np.mean(np.clip(X, -L, L) * (Y - Y.mean())))})
    return out


def make_model(nonlinear, hetero, noise, seed=11, split=False):
    rng = np.random.default_rng(seed)
    M = Model(T=T, K=10, rho=0.7, kind="rbf", circulant=True)
    for t in range(T):
        # split: first half local (f_t = x_t), second half non-local (f_t = x_{t-10}); Var(r_t) equal
        M.g[t, t if (not split or t < 15) else t - 10] = 1.0
    if nonlinear:
        M.theta = 0.5 * rng.standard_normal(M.K)
        for t in range(T):
            M.Hd.append((t, t, t, -0.3))
            M.Hd.append((t, (t - 1) % T, t, 0.4))
    M.noise = noise
    M.noise_sd = 2.0
    M.hetero = hetero
    return M


def draw(M, rng, m):
    x, eta, f = M.sample(rng, (m, G))
    r = M.rewards(rng, f)
    if M.hetero:   # extra noise in the last 5 bins (total sd x3 there)
        extra = M.rewards(rng, np.zeros_like(f[..., -5:])) * math.sqrt(8.0)
        r[..., -5:] += extra
    return r, eta


def run_scenario(M, lam, scale_mode, rng, N, Lc=L, chunk=25000):
    # fixed sigma from a pilot
    r, _ = draw(M, rng, 100000)
    sigma = float(r.mean(-1).std())
    scale = None if scale_mode == "rand" else sigma - EPS

    def credit(r):
        c, _, _, _, _ = credit_np(r, lam, scale=scale, clip=False)
        return c
    # pilot: per-bin P(|c_t|<L) and sd(c)
    n_pilot = 200000
    r, _ = draw(M, rng, n_pilot)
    c = credit(r)
    inside_g = (np.abs(c) < Lc).mean(1)                 # [n_pilot, T] per-group fraction
    P_t = inside_g.mean(0)
    covP = np.cov(inside_g.T) / n_pilot if Lc < 1e5 else np.zeros((T, T))   # pilot uncertainty of P_t
    sd_c = float(c.std())
    del r, c, inside_g
    Mt = np.zeros(T)                                     # per-bin E[(1/G) sum_i c_it eta_it]
    K = M.K
    blocks = 20
    per_block = max(1, N // blocks)
    S1 = np.zeros(3 * K); S2 = np.zeros((3 * K, 3 * K)); n = 0
    blk_means = []
    p_in = 0.0
    for b in range(blocks):
        bsum = np.zeros(2 * K); bn = 0
        while bn < per_block:
            m = min(chunk, per_block - bn)
            r, eta = draw(M, rng, m)
            c = credit(r)
            cc = np.clip(c, -Lc, Lc)
            gclip = (cc * eta).sum(1) @ M.Bm / G
            graw = (c * eta).sum(1) @ M.Bm / G
            gpert = ((P_t * c) * eta).sum(1) @ M.Bm / G      # per-bin Stein prediction
            Mt += ((c * eta).sum(1) / G).sum(0)
            v = np.concatenate([gclip, graw, gpert], 1)
            S1 += v.sum(0); S2 += v.T @ v
            bsum += v[:, :2 * K].sum(0)
            p_in += (np.abs(c) < Lc).sum()
            bn += m
        n += bn
        blk_means.append(bsum / bn)
    mu = S1 / n
    cov = (S2 / n - np.outer(mu, mu)) / n
    gc, gr, gp = mu[:K], mu[K:2 * K], mu[2 * K:]
    kap = float(gc @ gr / (gr @ gr))
    ang = lambda a, b: math.degrees(math.acos(max(-1.0, min(1.0, a @ b / np.linalg.norm(a) / np.linalg.norm(b)))))
    angle = ang(gc, gr)
    # jackknife over blocks
    bm = np.array(blk_means)
    jk = []
    for b in range(blocks):
        mb = (bm.sum(0) - bm[b]) / (blocks - 1)
        jk.append(ang(mb[:K], mb[K:]))
    jk = np.array(jk)
    angle_se = float(math.sqrt((blocks - 1) / blocks * ((jk - jk.mean()) ** 2).sum()))
    # parallel test: d = gc - kap * gr, covariance via delta (kap treated fixed), df K-1
    A = np.concatenate([np.eye(K), -kap * np.eye(K), np.zeros((K, K))], 1)
    d = A @ mu; C = A @ cov @ A.T
    chi2_par = float(d @ np.linalg.lstsq(C, d, rcond=None)[0])
    A2 = np.concatenate([np.eye(K), np.zeros((K, K)), -np.eye(K)], 1)
    d2 = A2 @ mu; C2 = A2 @ cov @ A2.T
    m_t = (Mt / n)[:, None] * M.Bm                       # [T, K] per-bin contribution vectors
    C2 = C2 + m_t.T @ covP @ m_t                         # + propagated pilot error of P_t
    chi2_pert = float(d2 @ np.linalg.lstsq(C2, d2, rcond=None)[0]) if np.abs(d2).max() > 0 else 0.0
    # per-coordinate attenuation (tail coordinate vs middle coordinate of the RBF basis)
    coord_ratio = (gc / gr).tolist()
    angle_clip_vs_perbin = ang(gc, gp)
    return {"lam": lam, "scale": scale_mode, "sigma_fixed": sigma, "sd_c": sd_c,
            "kappa_hat": kap, "kappa_stein_2Phi": float(2 * stats.norm.cdf(Lc / sd_c) - 1),
            "P_inside": float(p_in / (n * G * T)), "P_t_min": float(P_t.min()), "P_t_max": float(P_t.max()),
            "angle_deg": angle, "angle_se_jk": angle_se, "angle_clip_vs_perbin_stein_deg": angle_clip_vs_perbin,
            "chi2_parallel": chi2_par, "df_parallel": K - 1, "p_parallel": float(stats.chi2.sf(chi2_par, K - 1)),
            "chi2_perbin_stein": chi2_pert, "df_perbin": K, "p_perbin": float(stats.chi2.sf(chi2_pert, K)),
            "coord_ratio": coord_ratio, "n_groups": n}


def main(N=600000):
    t0 = time.time()
    rng = np.random.default_rng(777)
    out = {"part_a": part_a(rng)}
    for row in out["part_a"]:
        if row["kind"] == "gauss" and abs(row["z"]) > 4:
            print("PART A deviation", row)
    print(f"part A done {time.time()-t0:.0f}s", flush=True)
    scen = [("gauss", False, False, False), ("gauss", True, False, False), ("t3", False, False, False),
            ("t3", True, False, False), ("gauss", False, True, False), ("gauss", False, False, True),
            ("t3", False, False, True)]
    out["part_b"] = []
    for noise, hetero, nonlin, split in scen:
        M = make_model(nonlin, hetero, noise, split=split)
        for scale_mode in ("fixed", "rand"):
            for lam in (0.5, 1.0, 1.5):
                res = run_scenario(M, lam, scale_mode, rng, N)
                res.update(noise=noise, hetero=hetero, nonlinear=nonlin, split=split)
                out["part_b"].append(res)
                print(f"{noise:5s} het={hetero:d} nl={nonlin:d} split={split:d} {scale_mode:5s} lam={lam}: "
                      f"kap={res['kappa_hat']:.4f} stein={res['kappa_stein_2Phi']:.4f} Pin={res['P_inside']:.4f} "
                      f"angle={res['angle_deg']:.3f}±{res['angle_se_jk']:.3f} p_par={res['p_parallel']:.3g} "
                      f"p_perbin={res['p_perbin']:.3g} ang_vs_perbin={res['angle_clip_vs_perbin_stein_deg']:.3f} [{time.time()-t0:.0f}s]", flush=True)
                save_json("c1_clip.json", out)
    # null control: no effective clipping
    M = make_model(False, False, "t3")
    res = run_scenario(M, 1.0, "rand", rng, N // 2, Lc=1e6)
    out["null_no_clip"] = res
    print("null", res["kappa_hat"], res["angle_deg"], flush=True)
    save_json("c1_clip.json", out)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 600000)
