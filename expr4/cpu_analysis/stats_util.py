"""Statistics helpers (numpy only): prompt-paired deltas, bootstrap CIs, Spearman with bootstrap CI, BH-FDR.

Conventions (ANALYSIS_PREREG.md section 5): the resampling unit is the prompt (clips of the same prompt are averaged
first); 95 % percentile bootstrap; fixed seeds; CIs over prompts do NOT include training-seed variance.
"""
from __future__ import annotations

import math

import numpy as np

N_BOOT = 4000
SEED = 20261222


def prompt_means(rows: dict) -> dict:
    """{prompt: [values]} -> {prompt: mean of finite values} (prompts without a finite value dropped)."""
    out = {}
    for p, v in rows.items():
        a = np.asarray([x for x in v if x is not None and np.isfinite(x)], np.float64)
        if a.size:
            out[p] = float(a.mean())
    return out


def paired_prompt_deltas(arm: dict, base: dict) -> dict:
    """{prompt: [arm values]}, {prompt: [base values]} -> {prompt: mean(arm) - mean(base)} on shared prompts."""
    a, b = prompt_means(arm), prompt_means(base)
    return {p: a[p] - b[p] for p in sorted(set(a) & set(b))}


def boot_mean_ci(d, n_boot: int = N_BOOT, seed: int = SEED, alpha: float = 0.05):
    d = np.asarray([x for x in d if np.isfinite(x)], np.float64)
    if d.size == 0:
        return (math.nan, math.nan, math.nan)
    if d.size == 1:
        return (float(d[0]), math.nan, math.nan)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, d.size, (n_boot, d.size))
    bm = d[idx].mean(axis=1)
    return (float(d.mean()), float(np.quantile(bm, alpha / 2)), float(np.quantile(bm, 1 - alpha / 2)))


def rankdata(a):
    """1-based ranks, ties averaged (same as scipy.stats.rankdata(method='average')), vectorized."""
    a = np.asarray(a, np.float64)
    n = len(a)
    if n == 0:
        return np.empty(0)
    sorter = np.argsort(a, kind="mergesort")
    inv = np.empty(n, np.intp)
    inv[sorter] = np.arange(n)
    sa = a[sorter]
    obs = np.r_[True, sa[1:] != sa[:-1]]
    dense = obs.cumsum()[inv]
    count = np.r_[np.nonzero(obs)[0], n]
    return 0.5 * (count[dense] + count[dense - 1] + 1)


def spearman(x, y) -> float:
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 3:
        return math.nan
    rx, ry = rankdata(x), rankdata(y)
    if rx.std() == 0 or ry.std() == 0:
        return math.nan
    return float(np.corrcoef(rx, ry)[0, 1])


def _rank_rows(M):
    """Average ranks along axis 1 of a 2-D array (vectorized; ties averaged)."""
    n_rows, n = M.shape
    sorter = np.argsort(M, axis=1, kind="mergesort")
    sm = np.take_along_axis(M, sorter, axis=1)
    obs = np.ones_like(sm, dtype=bool)
    obs[:, 1:] = sm[:, 1:] != sm[:, :-1]
    dense = np.cumsum(obs, axis=1) - 1                                  # 0-based tie-group id in sorted order
    # first sorted position of every tie group, then average position = (first + last) / 2
    pos = np.broadcast_to(np.arange(n), (n_rows, n))
    first = np.where(obs, pos, 0)
    first = np.maximum.accumulate(first, axis=1)
    last_obs = np.ones_like(obs)
    last_obs[:, :-1] = obs[:, 1:]
    last = np.where(last_obs, pos, n)
    last = np.flip(np.minimum.accumulate(np.flip(last, axis=1), axis=1), axis=1)
    avg_sorted = (first + last) / 2.0 + 1.0
    out = np.empty_like(avg_sorted)
    np.put_along_axis(out, sorter, avg_sorted, axis=1)
    del dense
    return out


def spearman_ci(x, y, n_boot: int = N_BOOT, seed: int = SEED, alpha: float = 0.05):
    """Spearman rho with a percentile bootstrap CI over the paired units (cells).  Resamples are ranked in batch."""
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    rho = spearman(x, y)
    if len(x) < 4 or not np.isfinite(rho):
        return (rho, math.nan, math.nan)
    rng = np.random.default_rng(seed)
    bs = []
    chunk = max(1, min(n_boot, 2_000_000 // max(len(x), 1)))
    done = 0
    while done < n_boot:
        m = min(chunk, n_boot - done)
        idx = rng.integers(0, len(x), (m, len(x)))
        rx, ry = _rank_rows(x[idx]), _rank_rows(y[idx])
        rx -= rx.mean(axis=1, keepdims=True)
        ry -= ry.mean(axis=1, keepdims=True)
        den = np.sqrt((rx * rx).sum(1) * (ry * ry).sum(1))
        r = np.where(den > 0, (rx * ry).sum(1) / np.where(den > 0, den, 1), np.nan)
        bs.extend(r[np.isfinite(r)].tolist())
        done += m
    if len(bs) < n_boot // 2:
        return (rho, math.nan, math.nan)
    return (rho, float(np.quantile(bs, alpha / 2)), float(np.quantile(bs, 1 - alpha / 2)))


def bh_fdr(pvals) -> list:
    p = np.asarray(pvals, np.float64)
    n = len(p)
    order = np.argsort(p)
    q = np.empty(n)
    prev = 1.0
    for rank, i in reversed(list(enumerate(order, start=1))):
        prev = min(prev, p[i] * n / rank)
        q[i] = prev
    return q.tolist()


def boot_p_two_sided(d, n_boot: int = N_BOOT, seed: int = SEED) -> float:
    """Two-sided bootstrap p for mean(d) = 0 (shift method). Descriptive only."""
    d = np.asarray([x for x in d if np.isfinite(x)], np.float64)
    if d.size < 3:
        return math.nan
    rng = np.random.default_rng(seed)
    c = d - d.mean()
    bm = c[rng.integers(0, d.size, (n_boot, d.size))].mean(axis=1)
    return float((np.sum(np.abs(bm) >= abs(d.mean())) + 1) / (n_boot + 1))


def fmt_ci(m, lo, hi, nd=3) -> str:
    if not np.isfinite(m):
        return "NA"
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return f"{m:+.{nd}f}"
    return f"{m:+.{nd}f} [{lo:+.{nd}f},{hi:+.{nd}f}]"
