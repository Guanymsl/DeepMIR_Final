"""Numerical checks of RB5 (RM error correlation across windows; rm_robustness/RB5_NOISE_CORRELATION.md).
Linearised model: g_C = sum_m (C^T eps)_m s_m with RM error eps (mean 0, Cov Sigma, independent of the window scores s,
E<s_m, s_m'> = K_mm').  Claims:
  (1) E||g_C||^2 = tr(C^T Sigma C K)                                          (Monte Carlo)
  (2) equicorrelated Sigma = s2[(1-rho) I + rho 11^T], C_lam = a P + lam (I - P), P = 11^T / T:
      V(lam) = s2 [a^2 (1 + (T-1) rho) tr(P K) + lam^2 (1 - rho) tr((I-P) K)]   (exact, any K)
  (3) AR(1) Sigma (phi): the cross term 2 a lam tr(P Sigma (I-P) K) is generally nonzero; reported, not claimed 0.
  (4) Student-t errors (nu > 2, scaled to the same covariance) give the same E||g||^2 (finite second moments).
usage: python rb5_check.py OUT.json"""
import json, sys
import numpy as np

rng = np.random.default_rng(20261214)
fails, rep = [], {}


def V(C, Sig, K):
    return float(np.trace(C.T @ Sig @ C @ K))


# (2) closed form, many random cases
worst = 0.0
for _ in range(5000):
    T = int(rng.integers(2, 12))
    A = rng.normal(size=(T, T)); K = A @ A.T
    rho = rng.uniform(-1 / (T - 1), 1); s2 = rng.uniform(.1, 3)
    a, lam = rng.uniform(.1, 10), rng.uniform(-2, 3)
    P = np.ones((T, T)) / T; I = np.eye(T)
    Sig = s2 * ((1 - rho) * I + rho * np.ones((T, T)))
    C = a * P + lam * (I - P)
    lhs = V(C, Sig, K)
    rhs = s2 * (a ** 2 * (1 + (T - 1) * rho) * np.trace(P @ K) + lam ** 2 * (1 - rho) * np.trace((I - P) @ K))
    worst = max(worst, abs(lhs - rhs) / max(1, abs(lhs)))
rep["closed_form_max_rel_err"] = worst
if worst > 1e-10:
    fails.append("closed_form")

# (1) + (4) Monte Carlo
T, Pdim, N = 6, 40, 200_000
A = rng.normal(size=(T, T)); K = A @ A.T
root = np.linalg.cholesky(K)
P = np.ones((T, T)) / T; I = np.eye(T)
C = 6 * P + .7 * (I - P)
for name, Sig in (("equicorrelated_rho0.6", 1.3 * (.4 * I + .6 * np.ones((T, T)))),
                  ("ar1_phi0.8", 1.3 * .8 ** np.abs(np.subtract.outer(np.arange(T), np.arange(T))))):
    L = np.linalg.cholesky(Sig)
    for dist in ("gauss", "t5"):
        z = rng.normal(size=(N, T))
        if dist == "t5":
            z = z / np.sqrt(rng.chisquare(5, size=(N, 1)) / 5) * np.sqrt(3 / 5)   # unit variance t5
        eps = z @ L.T
        s = np.einsum("tu,nup->ntp", root, rng.normal(size=(N, T, Pdim)) / np.sqrt(Pdim))
        g = np.einsum("nm,nmp->np", eps @ C, s)
        mc, ex = float((g ** 2).sum(1).mean()), V(C, Sig, K)
        rep[f"mc_{name}_{dist}"] = {"monte_carlo": mc, "formula": ex, "rel_err": abs(mc - ex) / ex}
        if abs(mc - ex) / ex > .03:
            fails.append(f"mc_{name}_{dist}")
    rep[f"cross_term_{name}"] = float(2 * 6 * .7 * np.trace(P @ Sig @ (I - P) @ K))
rep["fails"] = fails
json.dump(rep, open(sys.argv[1] if len(sys.argv) > 1 else "rb5_check.json", "w"), indent=1)
print(json.dumps(rep, indent=1))
print("ALL PASS" if not fails else f"FAIL {fails}")
