"""Shared numpy helpers for the Phase III Monte Carlo verification.

Numpy port of the double_centered credit of vendor/credit_codex_worktree.py (full mask, uniform
mass), vectorised over a leading batch axis. Verified elementwise against the vendored torch code
in verify_port.py.
"""
import json
import math
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RES = ROOT / "results" / "mc"
RES.mkdir(parents=True, exist_ok=True)
EPS = 1e-4


def credit_np(r, lam, adv_clip=5.0, eps=EPS, scale=None, clip=True):
    """Double-centered A6 credit for rewards r [..., G, T] (uniform q, full mask).

    scale: None -> group population std (vendored default); else an array broadcastable to
    r[..., 0, 0] used as sigma in (sigma + eps).
    Returns (c, a_g, local, denom) where c is the pre-clip combined credit, w = clip(.5+c/2L,0,1).
    """
    T = r.shape[-1]
    R = r.mean(-1)                                   # [..., G]
    s = R.std(-1) if scale is None else np.broadcast_to(scale, R.shape[:-1])
    denom = (s + eps)[..., None]                     # [..., 1]
    ag = (R - R.mean(-1, keepdims=True)) / denom     # [..., G]
    local = (r - R[..., None]) / denom[..., None]
    local = local - local.mean(-2, keepdims=True)
    local = local - local.mean(-1, keepdims=True)
    c = ag[..., None] + lam * local
    if clip:
        w = np.clip(0.5 + c / (2 * adv_clip), 0, 1)
        return c, ag, local, denom[..., 0], w
    return c, ag, local, denom[..., 0], None


def gamma_ratio_moment(G, p):
    """E[(sigma/s)^p] for s^2 = sigma^2 chi2_{G-1}/G (p may be negative). inf if not finite."""
    k = G - 1
    # E[(chi2_k)^{-p/2}] = 2^{-p/2} Gamma(k/2 - p/2)/Gamma(k/2), finite iff k/2 - p/2 > 0
    if k / 2 - p / 2 <= 0:
        return math.inf
    return G ** (p / 2) * 2 ** (-p / 2) * math.exp(math.lgamma(k / 2 - p / 2) - math.lgamma(k / 2))


def mean_se(x, axis=0):
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[axis]
    return x.mean(axis), x.std(axis, ddof=1) / math.sqrt(n)


def save_json(name, obj):
    def conv(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, float) and (math.isinf(o) or math.isnan(o)):
            return str(o)
        raise TypeError(type(o))
    path = RES / name
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, default=conv, ensure_ascii=False)
    return path


def set_threads(n=2):
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(k, str(n))
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
