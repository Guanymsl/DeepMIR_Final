"""SYNTHETIC check of Proposition U1 (MATH_PHASE4 section U1): in the band-restricted Gaussian credit model (T=2, B=0)
the unbiased quadratic estimators of mu = (G11 + G22)/2 form the line delta_c = delta_0 + c1*mean(r1 s2) + c2*mean(r2 s1);
band credit is c = 0, whole-clip (A3-type) credit is c = (1/2, 1/2), and the variance-minimising c*(Sigma) depends on
Sigma, so no member is uniformly best (no UMVQUE). Prints closed-form vs Monte Carlo per-observation variances.
Z = (r1, r2, s1, s2) ~ N(0, Sigma), Sigma[r1,s2] = Sigma[r2,s1] = 0 (the locality restriction)."""
import json
import numpy as np
from pathlib import Path

rng = np.random.default_rng(0)
R1, R2, S1, S2 = range(4)


def sigma(rho_s=0.0, rho_r=0.0, g=0.0):
    S = np.eye(4)
    S[S1, S2] = S[S2, S1] = rho_s          # correlation of the per-second score components (shared parameters)
    S[R1, R2] = S[R2, R1] = rho_r          # correlation of per-second rewards
    S[R1, S1] = S[S1, R1] = S[R2, S2] = S[S2, R2] = g   # in-band signal Gamma_kk (mu = g)
    assert np.all(np.linalg.eigvalsh(S) > 0)
    return S


def quad(a, b):
    M = np.zeros((4, 4)); M[a, b] += .5; M[b, a] += .5
    return M


A0 = .5 * (quad(R1, S1) + quad(R2, S2))
U = [quad(R1, S2), quad(R2, S1)]


def var(A, S):                    # Var(z' A z) = 2 tr(A S A S) for z ~ N(0, S)
    return 2 * np.trace(A @ S @ A @ S)


def cov(A, B, S):
    return 2 * np.trace(A @ S @ B @ S)


def cstar(S):
    H = np.array([[cov(U[i], U[j], S) for j in range(2)] for i in range(2)])
    g = np.array([cov(A0, U[i], S) for i in range(2)])
    return -np.linalg.solve(H, g)


def mc(S, c, n=400_000):
    Z = rng.multivariate_normal(np.zeros(4), S, n)
    d = .5 * (Z[:, R1] * Z[:, S1] + Z[:, R2] * Z[:, S2]) + c[0] * Z[:, R1] * Z[:, S2] + c[1] * Z[:, R2] * Z[:, S1]
    return float(d.mean()), float(d.var())


out = []
for name, S in [("independent positions", sigma()), ("score corr +0.8", sigma(rho_s=.8)),
                ("score corr -0.8", sigma(rho_s=-.8)), ("score +0.8, reward +0.5, mu=0.3", sigma(.8, .5, .3))]:
    cs = cstar(S)
    row = {"case": name, "mu": float(S[R1, S1]), "c_star": cs.round(4).tolist()}
    for lab, c in [("band c=0", np.zeros(2)), ("A3-type c=1/2", np.full(2, .5)), ("c*", cs)]:
        A = A0 + c[0] * U[0] + c[1] * U[1]
        m, v = mc(S, c)
        row[lab] = {"var_closed": round(var(A, S), 4), "var_mc": round(v, 4), "mean_mc": round(m, 4)}
    out.append(row)
    print(row)
Path(__file__).resolve().parents[1].joinpath("results", "mc_umvque.json").write_text(json.dumps(out, indent=1))
