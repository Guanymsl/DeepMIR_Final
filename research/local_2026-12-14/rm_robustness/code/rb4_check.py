"""Numerical check of RB4 (bias-aware minimax control-variate coefficient), THEORY verification only.
Worst-case MSE over bias vectors with ||beta|| <= a (bias shared with A3) and ||delta|| <= b (mean of the local term):
  f(lam) = (a + |lam| b)^2 + V0 + 2 lam C + lam^2 V.
Claim: lam* = -sign(C) max(0, |C| - a b) / (V + b^2) is the unique minimiser (V > 0).
Also checks (i) the worst case over the two bias balls is attained at aligned vectors, (ii) the block version
(lam in R^K, per-block budgets b_k) is convex and its solution reduces to the scalar one for K = 1."""
import json, sys
import numpy as np
rng = np.random.default_rng(20261214)
fails = []

def f(lam, a, b, V0, C, V):
    return (a + abs(lam) * b) ** 2 + V0 + 2 * lam * C + lam ** 2 * V

def star(a, b, C, V):
    return -np.sign(C) * max(0., abs(C) - a * b) / (V + b ** 2)

worst = 0.
for _ in range(20000):
    a, b = rng.exponential(), rng.exponential() * rng.integers(0, 2)
    V = rng.exponential() + 1e-3
    C = rng.normal() * np.sqrt(V) * rng.uniform(0, 1.5)
    V0 = C ** 2 / V + rng.exponential()          # Cauchy-Schwarz-compatible variance
    grid = np.linspace(-6, 6, 24001)
    vals = (a + np.abs(grid) * b) ** 2 + V0 + 2 * grid * C + grid ** 2 * V
    g = grid[vals.argmin()]
    s = star(a, b, C, V)
    worst = max(worst, f(s, a, b, V0, C, V) - vals.min())
    if f(s, a, b, V0, C, V) > vals.min() + 1e-6 or (abs(s) < 5.9 and abs(g - s) > 1e-3):
        fails.append((a, b, C, V, s, g))
print("scalar closed form vs grid:", "PASS" if not fails else f"FAIL {len(fails)}", "max excess %.2e" % worst)

# (i) worst case over the balls is attained at aligned vectors
P, ok = 20, True
for _ in range(200):
    a, b, lam = rng.exponential(), rng.exponential(), rng.normal()
    best = 0.
    for _ in range(4000):
        u, v = rng.normal(size=P), rng.normal(size=P)
        beta, delta = a * u / np.linalg.norm(u), b * v / np.linalg.norm(v)
        best = max(best, np.linalg.norm(beta + lam * delta) ** 2)
    ok &= best <= (a + abs(lam) * b) ** 2 + 1e-9
    e = rng.normal(size=P); e /= np.linalg.norm(e)
    ok &= abs(np.linalg.norm(a * e + lam * b * np.sign(lam) * e) ** 2 - (a + abs(lam) * b) ** 2) < 1e-9
print("worst case attained at aligned bias vectors:", "PASS" if ok else "FAIL")
fails += [] if ok else ["align"]

# (ii) block version: minimise (a + sum_k |lam_k| b_k)^2 + lam^T H lam + 2 h^T lam by proximal gradient; K=1 check
def block_solve(a, bvec, H, h, iters=200000, tol=1e-13):
    """lam = p - n, p, n >= 0: objective (a + b^T (p + n))^2 + (p - n)^T H (p - n) + 2 h^T (p - n) is smooth and convex
    on the nonnegative orthant; projected gradient with step 1/L."""
    K = len(h)
    p = np.zeros(K); n = np.zeros(K)
    L = 2 * (2 * bvec @ bvec + 2 * np.linalg.eigvalsh(H).max()) + 1e-12
    for _ in range(iters):
        s = a + bvec @ (p + n)
        gl = 2 * H @ (p - n) + 2 * h
        gp, gn = 2 * s * bvec + gl, 2 * s * bvec - gl
        p2, n2 = np.maximum(p - gp / L, 0), np.maximum(n - gn / L, 0)
        if np.abs(p2 - p).max() + np.abs(n2 - n).max() < tol:
            p, n = p2, n2
            break
        p, n = p2, n2
    return p - n
ok1 = True
for _ in range(50):
    a, b = rng.exponential(), rng.exponential()
    V = rng.exponential() + .1; C = rng.normal() * np.sqrt(V)
    l = block_solve(a, np.array([b]), np.array([[V]]), np.array([C]))
    ok1 &= abs(l[0] - star(a, b, C, V)) < 1e-3
print("block solver reduces to the scalar closed form (K=1):", "PASS" if ok1 else "FAIL")
fails += [] if ok1 else ["block"]
print("ALL PASS" if not fails else "FAIL")


# ---------------------------------------------------------------------------------------------- RB4' (scale-free)
# Identity: (S + lam L)/(1 + lam kappa) = S + t (L - kappa S), t = lam/(1 + lam kappa); and the normalised worst-case
# risk equals RB4 applied to L_perp = L - kappa S with coefficient t (C' = C - kappa V0, V' = V - 2 kappa C + kappa^2 V0).
okA = True
for _ in range(300):
    n, P = 400, 15
    th = rng.normal(size=P); beta = rng.normal(size=P) * .3
    kappa = rng.uniform(-3, 30)
    dperp = rng.normal(size=P); dperp -= dperp @ (th + beta) / ((th + beta) @ (th + beta)) * (th + beta); dperp *= rng.uniform(0, 2)
    eS = rng.normal(size=(n, P)); eL = .5 * eS + rng.normal(size=(n, P)) * rng.uniform(.2, 3)
    Sx = th + beta + eS; Lx = kappa * (th + beta) + dperp + eL
    lam = rng.uniform(0, 2)
    if 1 + lam * kappa <= 0:
        continue
    t = lam / (1 + lam * kappa)
    lhs = (Sx + lam * Lx) / (1 + lam * kappa); rhs = Sx + t * (Lx - kappa * Sx)
    okA &= np.abs(lhs - rhs).max() < 1e-9
    # moments (population form with the sample as the distribution)
    cS, cL = Sx - Sx.mean(0), Lx - Lx.mean(0)
    V0 = (cS ** 2).sum(1).mean(); C = (cS * cL).sum(1).mean(); V = (cL ** 2).sum(1).mean()
    Cp, Vp = C - kappa * V0, V - 2 * kappa * C + kappa ** 2 * V0
    var_direct = ((lhs - lhs.mean(0)) ** 2).sum(1).mean()
    okA &= abs(var_direct - (V0 + 2 * t * Cp + t ** 2 * Vp)) < 1e-8 * max(1, var_direct)
print("RB4' scale-free reduction identities:", "PASS" if okA else "FAIL")
if not okA:
    fails.append("rb4prime")


# ---------------------------------------------------------------------------------------------- RB4'-SNR lemma
# SNR(t) = (m + t^2 d) / (V0 + 2 t C' + t^2 V').  Claim: d = 0 -> argmax = t0 = -C'/V'; d > 0, C' != 0, V0 V' > C'^2 ->
# argmax over R is the root of g(t) = d C' t^2 + (d V0 - m V') t - m C' with the sign of t0, and |t_s| > |t0|.
okS, worstS = True, 0.0
for _ in range(3000):
    m, d = rng.uniform(.01, 2), rng.choice([0.0, rng.uniform(.001, 3)])
    V0, Vp = rng.uniform(.1, 5), rng.uniform(.1, 5)
    Cp = rng.uniform(-.99, .99) * (V0 * Vp) ** .5
    t = np.linspace(-60, 60, 1_200_001)
    snr = (m + t ** 2 * d) / (V0 + 2 * t * Cp + t ** 2 * Vp)
    tg = t[np.argmax(snr)]
    t0 = -Cp / Vp
    if d == 0:
        ts = t0
    else:
        roots = np.roots([d * Cp, d * V0 - m * Vp, -m * Cp]).real
        ts = roots[np.sign(roots) == np.sign(t0)][0]
        okS &= abs(ts) > abs(t0) - 1e-12
    if abs(ts) < 50:            # grid covers it
        worstS = max(worstS, abs(tg - ts))
        okS &= abs(tg - ts) < 2e-4 + 1e-3 * abs(ts)
print("RB4'-SNR lemma (3000 cases): max |grid - analytic| = %.2e" % worstS, "PASS" if okS else "FAIL")
if not okS:
    fails.append("rb4prime_snr")
print("ALL PASS (incl. RB4')" if not fails else "FAIL")
json.dump({"scalar_cases": 20000, "max_excess_over_grid": worst, "aligned_worst_case": bool(ok),
           "block_solver_K1": bool(ok1), "rb4prime_identities_300_cases": bool(okA), "rb4prime_snr_lemma_3000_cases": bool(okS),
           "fails": len(fails)},
          open(sys.argv[1] if len(sys.argv) > 1 else "rb4_check.json", "w"), indent=1)
