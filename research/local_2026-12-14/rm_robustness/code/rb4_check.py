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
json.dump({"scalar_cases": 20000, "max_excess_over_grid": worst, "fails": len(fails)},
          open(sys.argv[1] if len(sys.argv) > 1 else "rb4_check.json", "w"), indent=1)
print("ALL PASS" if not fails else "FAIL")
