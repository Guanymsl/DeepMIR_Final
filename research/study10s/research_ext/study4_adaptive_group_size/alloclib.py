"""Study 4 helpers: allocation rules under a fixed rollout budget, variable-G estimators and weightings, and the
exact weak-limit gradient metrics that include the bias created by adaptive (reward-dependent) allocation.

Gradient model (weak-signal projection model, Study 2 RECORD.md S2.1): E[S_i | r_i] = b_p (r_i - mu_p) v_p,
b_p = sigma_p^-gamma, residual score noise isotropic with trace T, independent of all rewards and decisions.
Because every allocation rule here looks at rewards only, conditional on all rewards and decisions
    E[g_hat | rewards] = sum_p omega_p b_p u_p v_p,   u_p = (1/n_p) sum_i A_pi (r_pi - mu_p),
    E[||noise||^2 | rewards] = T sum_p omega_p^2 (1/n_p^2) sum_i A_pi^2        (exact, weak limit),
so the adaptive bias is captured exactly by averaging u_p over reward draws (no scores need to be simulated).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

_S2 = Path(__file__).resolve().parents[1] / "study2_shrinkage_advantage"
if str(_S2) not in sys.path:
    sys.path.insert(0, str(_S2))
import advlib as L  # noqa: E402

EPS = L.EPS_CODE


# ------------------------------------------------------------------------------------------ estimators on prefixes
def adv_prefix(Rp, n, kind):
    """Advantages of the first n columns of Rp [m, nmax] -> [m, n]."""
    X = Rp[:, :n]
    e = X - X.mean(1, keepdims=True)
    if kind == "loo":
        return e * n / (n - 1)
    if kind == "current":
        return e / (X.std(1, keepdims=True) + EPS)
    raise ValueError(kind)


def group_stats(Rall, nmat, mu, kind):
    """Rall [R, K, nmax] pre-drawn rewards, nmat [R, K] realised sizes (>= 2), mu [R, K] true means.

    Returns u [R, K] = (1/n) sum_i A_i (r_i - mu) and a2 [R, K] = (1/n^2) sum_i A_i^2."""
    R, K, nmax = Rall.shape
    u = np.zeros((R, K))
    a2 = np.zeros((R, K))
    flatR = Rall.reshape(R * K, nmax)
    flatn = nmat.reshape(-1)
    flatmu = mu.reshape(-1)
    uf, af = u.reshape(-1), a2.reshape(-1)
    for n in np.unique(flatn):
        idx = np.where(flatn == n)[0]
        A = adv_prefix(flatR[idx], int(n), kind)
        uf[idx] = (A * (flatR[idx, :n] - flatmu[idx, None])).sum(1) / n
        af[idx] = (A * A).sum(1) / n ** 2
    return u, a2


# ------------------------------------------------------------------------------------------ allocation rules
def greedy_alloc(score, n_start, extra):
    """Give `extra` samples one at a time to argmax_p score_p [1/(n_p-1) - 1/n_p] (continuous Neyman, integer greedy).

    score [R, K] >= 0 (e.g. sigma^2); n_start [R, K]; returns n [R, K]."""
    n = n_start.astype(float).copy()
    rows = np.arange(n.shape[0])
    for _ in range(extra):
        gain = score * (1.0 / (n - 1) - 1.0 / n)
        j = np.argmax(gain, axis=1)
        n[rows, j] += 1
    return n.astype(int)


def proportional_alloc(weight, n_start, extra):
    """Largest-remainder rounding of extra * weight / sum(weight) on top of n_start."""
    w = np.maximum(weight, 1e-12)
    w = w / w.sum(1, keepdims=True)
    raw = extra * w
    base = np.floor(raw).astype(int)
    rem = extra - base.sum(1)
    frac = raw - base
    order = np.argsort(-frac, axis=1)
    add = np.zeros_like(base)
    for r in range(base.shape[0]):
        add[r, order[r, :rem[r]]] = 1
    return n_start + base + add


def eb_post_var(s2, d, d0, s0sq):
    """limma moderated variance (posterior scale) for a group variance s2 with d df."""
    return (d0 * s0sq + d * s2) / (d0 + d)


def sequential_alloc(Rall, n0, extra, d0, s0sq, use_eb=True):
    """Fully sequential: after the pilot, each next sample goes to the prompt with the largest estimated marginal
    noise reduction, re-estimated after every draw from ALL samples so far (a data-dependent stopping time per prompt)."""
    R, K, nmax = Rall.shape
    n = np.full((R, K), n0)
    rows = np.arange(R)
    for _ in range(extra):
        s2 = np.empty((R, K))
        for k in range(K):
            # variance of the first n[r,k] samples of prompt k
            for m in np.unique(n[:, k]):
                ix = np.where(n[:, k] == m)[0]
                s2[ix, k] = Rall[ix, k, :m].var(1, ddof=1)
        sc = eb_post_var(s2, n - 1, d0, s0sq) if use_eb else s2
        gain = sc * (1.0 / (n - 1) - 1.0 / n)
        j = np.argmax(gain, axis=1)
        n[rows, j] += 1
    return n


# ------------------------------------------------------------------------------------------ metrics
def weak_metrics(ubar, qbar, sig, gamma):
    """Weak-limit gradient efficiency indices (up to the common factor 1/T) for one prompt set.

    ubar [K] = E[omega_p u_p], qbar = E[sum_p omega_p^2 a2_p]; raw objective target g = (1/K) sum_p b_p sigma_p^2 v_p."""
    b = sig ** (-gamma)
    out = {}
    out["parallel"] = float((b * ubar).sum() ** 2 / qbar)
    tw = b * sig ** 2
    num = (b * ubar * tw).sum()
    out["orthogonal"] = float(num ** 2 / (qbar * (tw * tw).sum()))
    out["cos_orthogonal"] = float(num / math.sqrt(((b * ubar) ** 2).sum() * (tw * tw).sum()))
    return out
