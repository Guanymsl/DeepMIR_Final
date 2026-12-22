"""Shared helpers of the math / numerical-verification track (expr4/math_analysis, 2026-12-22).

CPU only, numpy / scipy / sympy / torch-cpu, fixed seeds. Every script writes one small JSON to
expr4/math_analysis/results/<name>.json. Labels used in every record (MATH_RESULTS.md uses the same words):
  THEOREM      exact statement with a proof in MATH_RESULTS.md, checked numerically here (max error reported)
  APPROX       approximation; the regime is stated next to it
  SIM          toy simulation (seeds, n, CI given); never evidence about ACE-Step
  REAL         a number read from a committed log / table of the real runs (file named), not new training
No captions, prompt ids, account names or paths outside the repository are written.
"""
from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "4")

import json
import math
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXPR4 = HERE.parent
REPO = EXPR4.parent
RESULTS = HERE / "results"

# ---------------------------------------------------------------- real-run constants (sources in MATH_RESULTS.md)
K_GRID = 50                 # sampler steps, shift 1 (METHODS.md §2)
FLOW_SDE_A = 0.7            # Flow-SDE noise level (METHODS.md §4)
ADAM_B1, ADAM_B2, ADAM_EPS = 0.9, 0.999, 1e-8


def grid(K: int = K_GRID, shift: float = 1.0) -> np.ndarray:
    t = np.linspace(1.0, 0.0, K + 1)
    if shift != 1.0:
        t = shift * t / (1.0 + (shift - 1.0) * t)
    return t


def flow_sde_coeffs(K: int = K_GRID, a: float = FLOW_SDE_A, shift: float = 1.0) -> dict:
    """Per grid step k (t_k -> t_k+1, dt < 0) the Flow-SDE transition of METHODS.md §4:
    s = a sqrt(t / (1 - t)) (t = 1 uses 1 - t_1); mu = x (1 + s^2 dt / (2t)) + v (1 + s^2 (1 - t) / (2t)) dt;
    sigma = s sqrt(-dt). Returns x-coefficient cx, v-coefficient b, sigma, t, dt (arrays of length K)."""
    tg = grid(K, shift)
    t, tn = tg[:-1], tg[1:]
    dt = tn - t
    one_m = np.where(t >= 1.0, 1.0 - tg[1], 1.0 - t)
    s2 = a * a * t / one_m
    cx = 1.0 + s2 * dt / (2.0 * t)
    b = (1.0 + s2 * (1.0 - t) / (2.0 * t)) * dt
    sig = np.sqrt(s2) * np.sqrt(-dt)
    return {"t": t, "dt": dt, "cx": cx, "b": b, "sigma": sig}


# ---------------------------------------------------------------- Adam (numpy, vectorised over leading axes)
class Adam:
    """torch.optim.AdamW update rule (bias-corrected), decoupled weight decay wd (applied as p -= lr*wd*p)."""

    def __init__(self, shape, lr: float, b1: float = ADAM_B1, b2: float = ADAM_B2, eps: float = ADAM_EPS,
                 wd: float = 0.0):
        self.m = np.zeros(shape)
        self.v = np.zeros(shape)
        self.t = 0
        self.lr, self.b1, self.b2, self.eps, self.wd = lr, b1, b2, eps, wd

    def step(self, p: np.ndarray, g: np.ndarray) -> np.ndarray:
        """Returns the update Delta p (p is modified in place); lr may be a scalar or broadcastable array."""
        self.t += 1
        self.m = self.b1 * self.m + (1 - self.b1) * g
        self.v = self.b2 * self.v + (1 - self.b2) * g * g
        mh = self.m / (1 - self.b1 ** self.t)
        vh = self.v / (1 - self.b2 ** self.t)
        d = -self.lr * mh / (np.sqrt(vh) + self.eps) - self.lr * self.wd * p
        p += d
        return d

    def consistency(self) -> np.ndarray:
        """|m_hat| / sqrt(v_hat) per coordinate (1 = perfectly consistent sign, ~0.23 = white noise)."""
        mh = self.m / (1 - self.b1 ** max(self.t, 1))
        vh = self.v / (1 - self.b2 ** max(self.t, 1))
        return np.abs(mh) / (np.sqrt(vh) + self.eps)


# ---------------------------------------------------------------- statistics
def mean_ci(x, axis=0) -> dict:
    """Mean with a normal-theory 95 % CI over replicates (used for MC; n reported)."""
    a = np.asarray(x, dtype=float)
    n = a.shape[axis]
    m = a.mean(axis=axis)
    se = a.std(axis=axis, ddof=1) / math.sqrt(n) if n > 1 else np.zeros_like(m)
    return {"mean": m, "lo": m - 1.96 * se, "hi": m + 1.96 * se, "n": n}


def boot_ci(x, n_boot: int = 2000, seed: int = 0) -> dict:
    a = np.asarray(x, dtype=float).reshape(-1)
    r = np.random.default_rng(seed)
    idx = r.integers(0, a.size, size=(n_boot, a.size))
    bs = a[idx].mean(axis=1)
    return {"mean": float(a.mean()), "lo": float(np.percentile(bs, 2.5)), "hi": float(np.percentile(bs, 97.5)),
            "n": int(a.size)}


def c_G(G: int) -> float:
    """E[s]/sigma for G normal samples, population sd (signal attenuation of group-std advantages)."""
    return math.sqrt(2.0 / G) * math.exp(math.lgamma(G / 2.0) - math.lgamma((G - 1) / 2.0))


# ---------------------------------------------------------------- output
def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        f = float(o)
        if math.isnan(f):
            return None
        if math.isinf(f):
            return "inf" if f > 0 else "-inf"
        return float(f"{f:.6g}")
    return o


def save(name: str, obj: dict, t0: float | None = None) -> Path:
    RESULTS.mkdir(parents=True, exist_ok=True)
    if t0 is not None:
        obj = dict(obj, seconds=round(time.time() - t0, 2))
    p = RESULTS / f"{name}.json"
    p.write_text(json.dumps(_clean(obj), indent=1, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    return p


def read_csv(rel: str) -> list[dict]:
    import csv
    with open(REPO / rel, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))
