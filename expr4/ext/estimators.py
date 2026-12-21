"""Group advantage estimators of the Expr4 extension (PREREG section 2, "Estimator and rule definitions").

Pure functions of one group's rewards (numpy, float64; no torch, no global state), importable by the trainer and by
offline analysis (gradient-bank SNR, Study 2). Notation as in PREREG: G rewards per group, R_bar the group mean,
s^2 the population variance, s_u^2 the unbiased variance, eps = 1e-4, and every result clipped to +-5.

  group_std (formal)  (R - R_bar) / (s + eps)
  pooled              (R - R_bar) / (sigma_pool + eps); sigma_pool^2 = running mean of the per-round population
                      variances over every round so far, the current one included (PoolState)
  shrink              (R - R_bar) / (sigma_hat + eps), sigma_hat^2 = (kappa sigma_pool^2 + (G-1) s_u^2) / (kappa + G - 1),
                      kappa = 4 (conjugate-prior posterior mean)
  rank                (rank - (G+1)/2) / sqrt((G^2 - 1) / 12), ties get average ranks
  loo   (offline)     (R_i - mean_{j != i} R_j) / (sigma_pool + eps)
  robust (offline)    (R - median) / (1.4826 MAD + eps)

The trainer uses the formal float32 path (algorithms.group_advantages) for group_std, so the formal update is unchanged;
`group_std` here equals it to float32 rounding (tests/test_ext_train_estimators.py).
NFT maps any estimator through the same r = clamp(0.5 + clip(A, -5, 5) / 10, 0, 1) (algorithms.diffusion_nft.nft_weights).
"""
from __future__ import annotations

import math

import numpy as np

EPS = 1e-4
CLIP = 5.0
KAPPA = 4.0
TRAINER_ESTIMATORS = ("group_std", "pooled", "shrink", "rank")     # PREREG: loo and robust are offline only
OFFLINE_ESTIMATORS = ("loo", "robust")
ALL_ESTIMATORS = TRAINER_ESTIMATORS + OFFLINE_ESTIMATORS
NEEDS_POOL = ("pooled", "shrink", "loo")
BATCH_STD_MODES = ("raw", "prompt_centered")


def batch_std(rewards_2d, *, mode: str = "raw", eps: float = EPS, clip: float = CLIP,
              floor: float | None = None) -> tuple[np.ndarray, float]:
    """Multi-prompt batch-wide advantage normalisation (ported from the teammate branch 9954a3b, estimators.py:36-50;
    Rubric arXiv:2610.03589 A.5 / A.10, official PerPromptStatTracker(global_std=True)).
    rewards_2d: [B, G] finite rewards (B >= 1 prompts, G >= 2 clips per prompt). Each prompt group is centred by its
    own mean and scaled by ONE batch-wide population std (ddof = 0):
      mode 'raw'              sigma = std(R.reshape(-1))            (includes the between-prompt variance)
      mode 'prompt_centered'  sigma = std((R - mean_b).reshape(-1))
    Denominator: sigma + eps (teammate / Phase 2 form) or, with `floor`, max(sigma, floor) (Phase 3 spec form, under
    which any fixed positive affine map of R cancels exactly). Returns (advantages clipped to +-clip [B, G], sigma)."""
    R = np.asarray(rewards_2d, dtype=np.float64)
    if R.ndim != 2 or R.shape[0] < 1 or R.shape[1] < 2 or not np.isfinite(R).all():
        raise ValueError(f"batch_std needs a finite [B >= 1, G >= 2] array, got shape {R.shape}")
    if mode not in BATCH_STD_MODES:
        raise ValueError(f"batch_std mode must be one of {BATCH_STD_MODES}, got {mode!r}")
    centered = R - R.mean(axis=1, keepdims=True)
    sigma = float(np.std(R.reshape(-1), ddof=0)) if mode == "raw" else float(np.std(centered.reshape(-1), ddof=0))
    den = (sigma + eps) if floor is None else max(sigma, float(floor))
    return _clip(centered / den, clip), sigma


def _r(rewards) -> np.ndarray:
    R = np.asarray(rewards, dtype=np.float64).reshape(-1)
    if R.size < 2 or not np.isfinite(R).all():
        raise ValueError(f"need >= 2 finite rewards, got {R.tolist()}")
    return R


def _clip(a: np.ndarray, clip: float) -> np.ndarray:
    return np.clip(a, -clip, clip)


def pop_var(rewards) -> float:
    R = _r(rewards)
    return float(np.mean((R - R.mean()) ** 2))


def group_std(rewards, eps: float = EPS, clip: float = CLIP) -> np.ndarray:
    R = _r(rewards)
    return _clip((R - R.mean()) / (math.sqrt(pop_var(R)) + eps), clip)


def pooled(rewards, sigma_pool2: float, eps: float = EPS, clip: float = CLIP) -> np.ndarray:
    R = _r(rewards)
    return _clip((R - R.mean()) / (math.sqrt(max(float(sigma_pool2), 0.0)) + eps), clip)


def shrink_variance(rewards, sigma_pool2: float, kappa: float = KAPPA) -> float:
    R = _r(rewards)
    G = R.size
    su2 = float(np.var(R, ddof=1))
    return (kappa * float(sigma_pool2) + (G - 1) * su2) / (kappa + G - 1)


def shrink(rewards, sigma_pool2: float, kappa: float = KAPPA, eps: float = EPS, clip: float = CLIP) -> np.ndarray:
    R = _r(rewards)
    return _clip((R - R.mean()) / (math.sqrt(max(shrink_variance(R, sigma_pool2, kappa), 0.0)) + eps), clip)


def average_ranks(rewards) -> np.ndarray:
    """1-based ranks, ties get the average of the ranks they span (scipy.stats.rankdata 'average')."""
    R = _r(rewards)
    order = np.argsort(R, kind="mergesort")
    ranks = np.empty(R.size, dtype=np.float64)
    sr = R[order]
    i = 0
    while i < R.size:
        j = i
        while j + 1 < R.size and sr[j + 1] == sr[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def rank(rewards, clip: float = CLIP) -> np.ndarray:
    R = _r(rewards)
    G = R.size
    return _clip((average_ranks(R) - (G + 1) / 2.0) / math.sqrt((G * G - 1) / 12.0), clip)


def loo(rewards, sigma_pool2: float, eps: float = EPS, clip: float = CLIP) -> np.ndarray:
    R = _r(rewards)
    G = R.size
    others = (R.sum() - R) / (G - 1)
    return _clip((R - others) / (math.sqrt(max(float(sigma_pool2), 0.0)) + eps), clip)


def robust(rewards, eps: float = EPS, clip: float = CLIP) -> np.ndarray:
    R = _r(rewards)
    med = float(np.median(R))
    mad = float(np.median(np.abs(R - med)))
    return _clip((R - med) / (1.4826 * mad + eps), clip)


def advantage(name: str, rewards, *, sigma_pool2: float | None = None, kappa: float = KAPPA, eps: float = EPS,
              clip: float = CLIP) -> np.ndarray:
    """Dispatch by PREREG name. Estimators in NEEDS_POOL need sigma_pool2 (PoolState.after(rewards).sigma_pool2)."""
    if name not in ALL_ESTIMATORS:
        raise ValueError(f"unknown advantage estimator {name!r}; known: {ALL_ESTIMATORS}")
    if name in NEEDS_POOL and sigma_pool2 is None:
        raise ValueError(f"{name} needs sigma_pool2 (running mean of per-round population variances)")
    if name == "group_std":
        return group_std(rewards, eps, clip)
    if name == "pooled":
        return pooled(rewards, sigma_pool2, eps, clip)
    if name == "shrink":
        return shrink(rewards, sigma_pool2, kappa, eps, clip)
    if name == "rank":
        return rank(rewards, clip)
    if name == "loo":
        return loo(rewards, sigma_pool2, eps, clip)
    return robust(rewards, eps, clip)


class PoolState:
    """Running mean of the per-round population variances (every round so far, the current one included).
    Immutable-style: after(rewards) returns the state that includes this round; to_dict / from_dict for checkpoints."""

    def __init__(self, n: int = 0, sum_var: float = 0.0):
        self.n, self.sum_var = int(n), float(sum_var)

    @property
    def sigma_pool2(self) -> float | None:
        return self.sum_var / self.n if self.n else None

    def after(self, rewards) -> "PoolState":
        return PoolState(self.n + 1, self.sum_var + pop_var(rewards))

    def to_dict(self) -> dict:
        return {"n": self.n, "sum_var": self.sum_var}

    @classmethod
    def from_dict(cls, d: dict | None) -> "PoolState":
        return cls(**(d or {}))


def pooled_sequence(name: str, groups, *, kappa: float = KAPPA, eps: float = EPS, clip: float = CLIP) -> list:
    """Offline helper: advantages of a sequence of groups (one per round, in round order) with the running pool."""
    st, out = PoolState(), []
    for R in groups:
        st = st.after(R)
        out.append(advantage(name, R, sigma_pool2=st.sigma_pool2, kappa=kappa, eps=eps, clip=clip))
    return out
