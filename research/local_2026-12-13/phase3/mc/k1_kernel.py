"""K1: E[(1/G) sum_i sum_t c_it h_it] = ((G-1)/G)(1/sigma) sum_t[(1-lam) sum_u q_u Gamma_ut + lam Gamma_tt].

Linear-Gaussian shared-basis policy (k1_model.Model), exact Gamma via Stein.
Per group we accumulate the K-vectors gG (credit a_i only) and gL (credit (r_it-rbar_t)/sigma - a_i)
for a FIXED sigma (claim setting) and for the vendored random group s (+eps, departure check);
g_lam = gG + lam gL exactly (K0), so every lam is evaluated on common random numbers.
Test: Mahalanobis chi^2 (df=K) of MC mean minus prediction, using the across-group covariance.

Scenarios
  local      f_t = a_t x_t - b_t x_t^2 (locality: Gamma_ut = 0 for u != t)
  nonlocal   f_t = a_t x_t + 0.8 x_{t-1} - 0.6 x_{t+1} + 0.5 x_{t-1} x_t - b_t x_t^2
  null       rewards = pure noise (E g = 0 for all lam)
  shift_id   B = I, circulant AR(1): f_t = x_t   vs   f_t = x_{t-1 mod T}; identical reward law,
             different Gamma (rewards alone cannot identify the A6 bias)
Also: heavy-tailed t3 reward noise (K1 needs no Gaussian noise).
"""
import sys
import time

import numpy as np
from scipy import stats

from common import save_json, credit_np, EPS
from k1_model import Model

T = 30


def make(scn, seed=7, noise="gauss"):
    rng = np.random.default_rng(seed)
    if scn == "shift_local" or scn == "shift_shift":
        M = Model(T=T, kind="eye", rho=0.6, circulant=True)
        M.theta = 0.3 * rng.standard_normal(T)
        for t in range(T):
            M.g[t, t if scn == "shift_local" else (t - 1) % T] = 1.0
        M.noise_sd = 0.5
        return M
    M = Model(T=T, K=6, rho=0.7, kind="cos")
    M.theta = 0.4 * rng.standard_normal(M.K)
    a = 1.0 + 0.5 * rng.standard_normal(T)
    b = 0.3 + 0.1 * rng.random(T)
    if scn in ("local", "nonlocal"):
        for t in range(T):
            M.g[t, t] = a[t]
            M.Hd.append((t, t, t, -b[t]))
    if scn == "nonlocal":
        for t in range(T):
            if t > 0:
                M.g[t, t - 1] += 0.8
                M.Hd.append((t, t - 1, t, 0.5))
            if t < T - 1:
                M.g[t, t + 1] += -0.6
    M.noise_sd = 1.0
    M.noise = noise
    return M


def run(M, G, n_groups, seed, chunk=20000):
    rng = np.random.default_rng(seed)
    # pilot for the fixed sigma (any constant is valid for the identity)
    _, _, fp = M.sample(rng, (200000,))
    sigma = float(M.rewards(rng, fp).mean(-1).std())
    K = M.K
    S1 = {k: np.zeros(2 * K) for k in ("fix", "rnd")}
    S2 = {k: np.zeros((2 * K, 2 * K)) for k in ("fix", "rnd")}
    n = 0
    while n < n_groups:
        m = min(chunk, n_groups - n)
        x, eta, f = M.sample(rng, (m, G))
        r = M.rewards(rng, f)
        for key, scale in (("fix", sigma), ("rnd", None)):
            # lam = 0 credit and the local part, exact via credit_np (no clipping in K1)
            if scale is None:      # vendored: group population std + eps
                _, ag, loc, _, _ = credit_np(r, 1.0, clip=False)
            else:                  # fixed sigma: denom = sigma exactly
                _, ag, loc, _, _ = credit_np(r, 1.0, scale=scale - EPS, clip=False)
            # gG: c = a_i ; gL: c = local (= (r-rbar)/s - a_i by K0)
            gG = (ag[..., None] * eta).sum(1) @ M.Bm / G          # [m, K]
            gL = (loc * eta).sum(1) @ M.Bm / G
            v = np.concatenate([gG, gL], 1)
            S1[key] += v.sum(0)
            S2[key] += v.T @ v
        n += m
    res = {"sigma_fixed": sigma, "n_groups": n_groups, "G": G}
    for key in ("fix", "rnd"):
        mu = S1[key] / n
        cov = (S2[key] / n - np.outer(mu, mu)) / n      # covariance of the mean
        res[key] = {"mu": mu, "cov_mean": cov, "raw_S2_over_n": S2[key] / n}
    return res


def evaluate(M, res, lams=(0.0, 0.25, 0.5, 1.0)):
    K, G, sigma = M.K, res["G"], res["sigma_fixed"]
    out = []
    for lam in lams:
        A = np.concatenate([np.eye(K), lam * np.eye(K)], 1)     # g_lam = gG + lam gL
        pred, glob, diag = M.k1_prediction(lam, G, sigma)
        row = {"lam": lam, "pred": pred, "pred_norm": float(np.linalg.norm(pred))}
        for key in ("fix", "rnd"):
            mu = A @ res[key]["mu"]
            C = A @ res[key]["cov_mean"] @ A.T
            d = mu - pred
            if np.linalg.norm(pred) < 1e-12:
                chi2 = float(d @ np.linalg.solve(C, d))
                row[key] = {"mc": mu, "chi2": chi2, "df": K, "p": float(stats.chi2.sf(chi2, K)),
                            "max_abs_z": float(np.max(np.abs(d) / np.sqrt(np.diag(C))))}
                continue
            chi2 = float(d @ np.linalg.solve(C, d))
            cos = float(mu @ pred / np.linalg.norm(mu) / np.linalg.norm(pred))
            ratio = float(mu @ pred / (pred @ pred))
            row[key] = {"mc": mu, "chi2": chi2, "df": K, "p": float(stats.chi2.sf(chi2, K)),
                        "max_abs_z": float(np.max(np.abs(d) / np.sqrt(np.diag(C)))),
                        "rel_err": float(np.linalg.norm(d) / np.linalg.norm(pred)),
                        "cos_to_pred": cos, "proj_ratio_to_pred": ratio}
        out.append(row)
    return out


def main(n_groups=400000):
    t0 = time.time()
    results = {}
    for scn, noise in (("local", "gauss"), ("nonlocal", "gauss"), ("nonlocal", "t3"), ("null", "gauss"),
                       ("shift_local", "gauss"), ("shift_shift", "gauss")):
        for G in (4, 8):
            if scn.startswith("shift") and G == 8:
                continue
            M = make(scn, noise=noise)
            res = run(M, G, n_groups, seed=1000 + G + len(scn))
            ev = evaluate(M, res)
            key = f"{scn}_{noise}_G{G}"
            gER = M.grad_ER()
            pred0, glob, diag = M.k1_prediction(0.0, G, res["sigma_fixed"])
            info = {"K": M.K, "sigma_fixed": res["sigma_fixed"], "grad_ER": gER,
                    "glob_equals_gradER_maxabs": float(np.abs(glob - gER).max()),
                    "eval": ev}
            # locality: E g_lam / E g_0 = 1 + lam (T-1), direction unchanged
            if scn in ("local", "nonlocal"):
                p0 = ev[0]["pred"]
                info["formula_ratio_lam1_over_lam0"] = float(ev[-1]["pred"] @ p0 / (p0 @ p0))
                info["formula_cos_lam1_lam0"] = float(ev[-1]["pred"] @ p0 / np.linalg.norm(ev[-1]["pred"]) / np.linalg.norm(p0))
                m0, m1 = ev[0]["fix"]["mc"], ev[-1]["fix"]["mc"]
                info["mc_ratio_lam1_over_lam0"] = float(m1 @ m0 / (m0 @ m0))
                info["mc_cos_lam1_lam0"] = float(m1 @ m0 / np.linalg.norm(m1) / np.linalg.norm(m0))
                info["predicted_ratio_if_local"] = 1 + 1.0 * (T - 1)
            results[key] = info
            print(key, "done", f"{time.time()-t0:.0f}s", flush=True)
            for row in ev:
                f, r = row["fix"], row["rnd"]
                print(f"  lam={row['lam']:.2f} fix chi2={f['chi2']:.1f} p={f['p']:.3f} "
                      f"maxz={f['max_abs_z']:.2f} rel={f.get('rel_err', float('nan')):.4f} | "
                      f"rnd cos={r.get('cos_to_pred', float('nan')):.4f} ratio={r.get('proj_ratio_to_pred', float('nan')):.4f}",
                      flush=True)
    save_json("k1_kernel.json", results)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 400000)
