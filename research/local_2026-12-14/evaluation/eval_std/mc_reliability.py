"""Gaussian Monte Carlo for METRIC_RELIABILITY.md (SYNTHETIC; no audio).
R1: E[FD-hat] - FD for two samples of N(0, Sigma) versus the first-order formula
    B1(n) = tr S (1/n_x + 1/n_y) + [1/2 tr S + 1/2 sum_{i!=j} l_i l_j/(l_i+l_j)] (1/(n_x-1) + 1/(n_y-1)).
R2: diversity bias - reference N(0,S); model A = N(0,S) (exact), model B = N(0, c S) (collapsed, c < 1).
    Report E[FD-hat(B)] - E[FD-hat(A)] at finite n against the true FD(B) - FD(A) = tr S (1-sqrt c)^2.
R4: KID (unbiased) on the same R2 design.
R5: percentile-bootstrap coverage of the FD of two equal distributions (true FD = 0 cannot be covered when the
    bootstrap is biased upward) and of the paired difference FD(B)-FD(A)."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import metrics as M

rng = np.random.default_rng(1)
out = {}


def draw(n, lam, c=1.0):
    return rng.standard_normal((n, len(lam))) * np.sqrt(c * lam)


def b1(lam, nx, ny):
    L = lam[:, None] * lam[None] / (lam[:, None] + lam[None])
    off = (L.sum() - np.trace(L))
    return lam.sum() * (1 / nx + 1 / ny) + (0.5 * lam.sum() + 0.5 * off) * (1 / (nx - 1) + 1 / (ny - 1))


r1 = []
for d in (8, 32):
    lam = 1 / np.arange(1, d + 1)
    for mult in (2, 4, 8, 16, 32):
        n = mult * d
        v = [M.fd(draw(n, lam), draw(n, lam)) for _ in range(400)]
        r1.append(dict(d=d, n=n, mean_fd=float(np.mean(v)), se=float(np.std(v) / 20), formula=float(b1(lam, n, n))))
out["R1_bias_equal_dists"] = r1

r2 = []
d = 32
lam = 1 / np.arange(1, d + 1)
for n in (40, 100, 300, 1000):
    for c in (0.9, 0.7, 0.5):
        fa = [M.fd(draw(n, lam), draw(n, lam)) for _ in range(200)]
        fb = [M.fd(draw(n, lam, c), draw(n, lam)) for _ in range(200)]
        ka = [M.kid(draw(n, lam), draw(n, lam)) for _ in range(200)]
        kb = [M.kid(draw(n, lam, c), draw(n, lam)) for _ in range(200)]
        r2.append(dict(d=d, n=n, c=c, true_gap=float(lam.sum() * (1 - np.sqrt(c)) ** 2),
                       fd_gap=float(np.mean(fb) - np.mean(fa)), p_fdB_below_fdA=float(np.mean(np.array(fb) < np.array(fa))),
                       kid_gap=float(np.mean(kb) - np.mean(ka)), p_kidB_below_kidA=float(np.mean(np.array(kb) < np.array(ka)))))
out["R2_diversity_bias_d32"] = r2

r5 = []
for n in (40, 100, 300):
    cover = 0
    for rep in range(100):
        X, Y = draw(n, lam), draw(n, lam)
        bs = [M.fd(X[rng.integers(0, n, n)], Y[rng.integers(0, n, n)]) for _ in range(200)]
        lo, hi = np.quantile(bs, [.025, .975])
        cover += lo <= 0 <= hi
    r5.append(dict(d=d, n=n, coverage_of_true_fd0=cover / 100, point_bias=float(b1(lam, n, n))))
out["R5_bootstrap_coverage"] = r5
Path(__file__).resolve().parents[1].joinpath("results/mc_reliability.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=0)[:3000])
