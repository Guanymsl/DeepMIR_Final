"""Study 5 library: uncertainty-aware reward transforms, exact best-of-n over a pool, KL tilting,
random-feature proxy reward models (single / bootstrap / seed-ensemble / MC-dropout analogue).

Pure numpy. Notation: rhat = proxy reward (ensemble mean or single model), sig = uncertainty estimate (SD).
"""
from __future__ import annotations

import math
from typing import Dict, Optional

import numpy as np


# ------------------------------------------------------------------------------------------- transforms
def group_advantage(R: np.ndarray, eps: float = 1e-4, clamp: float = 5.0) -> np.ndarray:
    """Trainer's group advantage a = (R - mean)/(popSD + eps), clamped at +-5 (credit.py:56-59). R: [..., G]."""
    R = np.asarray(R, float)
    a = (R - R.mean(-1, keepdims=True)) / (R.std(-1, keepdims=True) + eps)
    return np.clip(a, -clamp, clamp)


def lcb(rhat, sig, k):
    """Lower-confidence-bound reward rhat - k*sig."""
    return np.asarray(rhat, float) - k * np.asarray(sig, float)


def uwo(rhat, var, lam):
    """Coste et al. 2023 uncertainty-weighted optimisation: mean - lam * variance across members."""
    return np.asarray(rhat, float) - lam * np.asarray(var, float)


def wco(members: np.ndarray) -> np.ndarray:
    """Worst-case optimisation: min over ensemble members (members: [M, N])."""
    return np.asarray(members, float).min(0)


def posterior_shrink(rhat, sig2, mu0: float, tau2: float):
    """Gaussian posterior mean of the true reward: r ~ N(mu0, tau2), rhat | r ~ N(r, sig2):
    E[r | rhat, sig2] = mu0 + tau2/(tau2 + sig2) * (rhat - mu0)."""
    w = tau2 / (tau2 + np.asarray(sig2, float))
    return mu0 + w * (np.asarray(rhat, float) - mu0)


def shrink_weight(sig2, tau2: float):
    return tau2 / (tau2 + np.asarray(sig2, float))


# ----------------------------------------------------------------------------------- best-of-n / tilting
def kl_bon(n) -> float:
    """KL(BoN || base) for a continuous score: log n - (n-1)/n (Gao et al. 2023)."""
    return math.log(n) - (n - 1) / n


def bon_curve(score: np.ndarray, truth: np.ndarray, ns) -> list:
    """bon_exact for several n with one sort."""
    score, truth = np.asarray(score, float), np.asarray(truth, float)
    N = len(score)
    t = truth[np.argsort(score, kind="stable")]
    lj = np.log(np.arange(1, N + 1, dtype=float) / N)
    ljm = np.concatenate([[-np.inf], lj[:-1]])
    out = []
    for n in ns:
        w = np.exp(n * lj) - np.exp(n * ljm)
        out.append(float((w * t).sum()))
    return out


def bon_exact(score: np.ndarray, truth: np.ndarray, n: int) -> float:
    """Exact E[truth of argmax_{i<=n} score_i] for n i.i.d. draws WITH replacement from the empirical pool.
    Sort by score ascending; P(rank j is the max of n draws) = (j/N)^n - ((j-1)/N)^n. Ties broken by order."""
    score, truth = np.asarray(score, float), np.asarray(truth, float)
    N = len(score)
    o = np.argsort(score, kind="stable")
    j = np.arange(1, N + 1, dtype=float)
    # log-space for stability at large n
    hi = np.exp(n * np.log(j / N))
    lo = np.exp(n * np.log(np.maximum(j - 1, 0) / N)) if n > 0 else np.zeros(N)
    lo[0] = 0.0
    w = hi - lo
    return float((w * truth[o]).sum())


def bon_exact_without_replacement(score, truth, n: int) -> float:
    """Exact E over all n-subsets (without replacement) of a small pool: P(rank j max) = C(j-1,n-1)/C(N,n)."""
    score, truth = np.asarray(score, float), np.asarray(truth, float)
    N = len(score)
    if not 1 <= n <= N:
        raise ValueError("1 <= n <= N")
    o = np.argsort(score, kind="stable")
    w = np.array([math.comb(j - 1, n - 1) for j in range(1, N + 1)], float) / math.comb(N, n)
    return float((w * truth[o]).sum())


def tilt(score: np.ndarray, truth: np.ndarray, beta: float) -> Dict[str, float]:
    """KL-regularised optimum over an equally weighted pool: pi(x) ∝ exp(score/beta).
    Returns E_pi[truth], E_pi[score], KL(pi || uniform pool), ESS."""
    s = np.asarray(score, float) / beta
    s = s - s.max()
    w = np.exp(s)
    w /= w.sum()
    N = len(w)
    nz = w > 0
    klv = float((w[nz] * np.log(w[nz] * N)).sum())
    return {"truth": float((w * truth).sum()), "score": float((w * score).sum()), "kl": klv,
            "ess": float(1.0 / (w ** 2).sum())}


def dE_dk_tilt(truth, sig, score0, k, beta) -> float:
    """d/dk E_{pi_k}[truth] for pi_k ∝ exp((score0 - k sig)/beta) = -Cov_{pi_k}(truth, sig)/beta."""
    s = (np.asarray(score0, float) - k * np.asarray(sig, float)) / beta
    w = np.exp(s - s.max())
    w /= w.sum()
    et, es = (w * truth).sum(), (w * sig).sum()
    return float(-((w * (truth - et) * (sig - es)).sum()) / beta)


# ------------------------------------------------------------------------------ random-feature proxy RMs
class RFProxy:
    """Random ReLU features + ridge read-out. dropout_p > 0: read-out trained with the dropout-equivalent
    (marginalised) penalty p/(1-p) * diag(Phi^T Phi) (linear-model result, Wager et al. 2013 [UNVERIFIED]);
    predict_mc() samples inverted-dropout masks on the features (MC-dropout analogue)."""

    def __init__(self, d: int, D: int = 300, seed: int = 0, ridge: float = 1e-2, dropout_p: float = 0.0,
                 w_scale: float = 1.0, b_range: float = 2.0):
        g = np.random.default_rng(seed)
        self.W = g.normal(0, w_scale, (d, D))
        self.b = g.uniform(-b_range, b_range, D)
        self.D, self.ridge, self.p = D, ridge, dropout_p
        self.beta = None

    def feats(self, X):
        return np.maximum(X @ self.W + self.b, 0.0) / math.sqrt(self.D)

    def fit(self, X, y):
        F = self.feats(X)
        A = F.T @ F
        reg = self.ridge * np.eye(self.D)
        if self.p > 0:
            reg = reg + (self.p / (1 - self.p)) * np.diag(np.diag(A))
        self.ym = float(np.mean(y))
        self.beta = np.linalg.solve(A + reg, F.T @ (np.asarray(y) - self.ym))
        return self

    def predict(self, X):
        return self.feats(X) @ self.beta + self.ym

    def predict_mc(self, X, T: int = 32, seed: int = 0, chunk: int = 50_000):
        g = np.random.default_rng(seed)
        masks = (g.random((T, self.D)) > self.p) / (1 - self.p)
        Bm = (masks * self.beta[None, :]).T                                  # [D, T]
        mean = np.empty(len(X))
        sd = np.empty(len(X))
        for i in range(0, len(X), chunk):
            P = self.feats(X[i:i + chunk]) @ Bm + self.ym                    # [n, T]
            mean[i:i + chunk], sd[i:i + chunk] = P.mean(1), P.std(1, ddof=1)
        return mean, sd


def ensemble_predict(models, X, chunk: int = 50_000):
    out = np.empty((len(models), len(X)))
    for i in range(0, len(X), chunk):
        for m, mod in enumerate(models):
            out[m, i:i + chunk] = mod.predict(X[i:i + chunk])
    return out


def spearman(a, b) -> float:
    from scipy.stats import spearmanr
    return float(spearmanr(a, b).statistic)
