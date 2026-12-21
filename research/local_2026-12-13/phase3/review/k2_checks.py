"""Numerical checks of K2 / K2-c / M1 / K4-L / S1-DSL / Sec.7 claims in math/MATH_PHASE3.md."""
import math

import numpy as np

rng = np.random.default_rng(7)


def lam_star(a, b, c, d, e):
    return (b * c - a * d) / (a * e - b * d)


def rho(l, a, b, c, d, e):
    return (a + l * b) ** 2 / (c + 2 * d * l + e * l * l)


# 1. Is "rho(lam*) < b^2/e" (step 4) ever possible?  Closed form: rho(lam*) - b^2/e = (ae-bd)^2 / (e (ce-d^2)) >= 0
n_bad, n_neg_align = 0, 0
for _ in range(200000):
    a, b = rng.standard_normal(2)
    X = rng.standard_normal((2, 2)); M = X @ X.T + 1e-3 * np.eye(2)
    c, d, e = M[0, 0], M[0, 1], M[1, 1]
    if abs(a * e - b * d) < 1e-9:
        continue
    ls = lam_star(a, b, c, d, e)
    if rho(ls, a, b, c, d, e) < b * b / e - 1e-12:
        n_bad += 1
    if a + ls * b < 0:
        n_neg_align += 1
print(f"[K2 step4] cases with rho(lam*) < b^2/e: {n_bad} / 200000 (vacuous condition)")
print(f"[K2] cases where the rho-maximiser has negative alignment a+lam*b<0 (=> ascent direction): {n_neg_align} / 200000")

# explicit example of negative alignment
a, b, c, d, e = 1.0, 2.0, 1.0, 0.9, 1.0          # ae - bd = 1 - 1.8 < 0
ls = lam_star(a, b, c, d, e)
print(f"[K2 ex] a,b,c,d,e={a,b,c,d,e}: lam*={ls:.3f}, a+lam*b={a+ls*b:.3f}, rho(lam*)={rho(ls,a,b,c,d,e):.3f}, b^2/e={b*b/e:.3f}")
grid = np.linspace(0, 1, 101)
print(f"        best lam in [0,1] for signed improvement (a+lam b)/sqrt(M): {grid[np.argmax([(a+l*b)/math.sqrt(c+2*d*l+e*l*l) for l in grid])]:.2f}")

# 2. "take the lam=1 upper limit" counterexample: b = 0, d > 0 -> lam* = -d/e < 0, best on [0,1] is 0
a, b, c, d, e = 1.0, 0.0, 1.0, 0.3, 1.0
vals = [rho(l, a, b, c, d, e) for l in grid]
print(f"[K2 step4] b=0,d=0.3: lam*={lam_star(a,b,c,d,e):.2f}, argmax on [0,1]={grid[int(np.argmax(vals))]:.2f}")

# 3. K2-c: lam*(beta) = (beta c - d)/(e - beta d) has a pole at beta = e/d; monotone only on each branch
c, d, e = 1.0, 0.5, 1.0                           # ce - d^2 = 0.75 > 0, pole at beta = 2
aQ, bQ = 1.0, 1.8                                 # beta_Q = 1.8 < 2
ad, bd_ = 0.2, 0.8                                # b_delta/a_delta = 4 > beta_Q (localized bias)
bR = (bQ + bd_) / (aQ + ad)
lQ = (bQ * c - d) / (e - bQ * d); lR = (bR * c - d) / (e - bR * d)
print(f"[K2-c] beta_Q={bQ:.3f}, beta_R={bR:.3f} (pole e/d={e/d}); lam*_Q={lQ:.2f}, lam*_R={lR:.2f}  -> lam*_R < lam*_Q despite beta_R > beta_Q")

# 4. M1: B~ increasing but B~'(0)=0, A'(0)>0  -> lam_rob(eps) > 0 for all eps
for eps in (1, 10, 100, 1000):
    J = grid - eps * grid ** 2
    print(f"[M1] A=lam, B~=lam^2, eps={eps}: lam_rob={grid[int(np.argmax(J))]:.3f}")

# 5. K4 locality ratio L = <D, mu0>/||mu0||^2 claimed in [1, T]
T = 30
Gam = np.zeros((T, T))                             # K1-c permutation model, scalar parameter per second
perm = np.roll(np.arange(T), 1)
for u in range(T):
    Gam[u, perm[u]] = 1.0                           # Gamma_ut != 0 only for t = pi(u) != u
D = np.array([Gam[t, t] for t in range(T)])         # vector over parameter coordinates: Gamma_tt e_t
# with one parameter per second (h_t = e_t), D = sum_t Gamma_tt e_t, mu0 = (1/T) sum_t sum_u Gamma_ut e_t
Dv = np.diag(Gam).copy()
mu0 = Gam.sum(0) / T
print(f"[K4] permutation model: L = {Dv @ mu0 / (mu0 @ mu0):.3f} (claimed range [1, {T}])")
Gam2 = np.eye(T) - (1 - 0.5 / T) / (T - 1) * (np.ones((T, T)) - np.eye(T)) * 1.0
Dv2 = np.diag(Gam2).copy(); mu02 = Gam2.sum(0) / T
print(f"[K4] negative cross-coupling: L = {Dv2 @ mu02 / (mu02 @ mu02):.1f} (> T={T})")

# 6. S1 DSL: global uses the group's own s, local an independent scale ~ sigma
G = 4
Es = math.sqrt(2 / G) * math.gamma(G / 2) / math.gamma((G - 1) / 2)
print(f"[S1 DSL] global slope vs fixed scale = E[s/sigma] G/(G-1) = {Es*G/(G-1):.4f} -> kappa_DSL = {1/(Es*G/(G-1)):.3f} (doc: 1)")

# 7. Sec.7 omega
for L_, lf in ((6, 0.25), (6, 0.1)):
    w_doc = lf * L_ / (1 - lf + lf * L_)
    w_k2 = lf * (L_ - 1) / (1 + lf * (L_ - 1))      # share of the K2 local channel lam*E g_L along mu0
    print(f"[Sec7] L={L_}, lam={lf}: omega_doc={w_doc:.3f}, share of K2 local channel={w_k2:.3f}")
T = 30
r = lambda l: (1 + l * (T - 1)) ** 2 / (1 + l * l * (T - 1))
print(f"[Sec7] white-noise local model SNR^2(0.25)/SNR^2(1) = {r(0.25)/r(1):.3f}")
