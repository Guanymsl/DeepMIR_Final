"""Shared helpers for the Expr4-extension theory / Monte Carlo scripts (numpy, CPU only).

Every script writes JSON (and PNG) to expr4/ext/results/math_mc/. JSON records carry a `label` field:
  - "SYNTHETIC MONTE CARLO" for simulations (never training evidence);
  - "REAL M3 reward data (Expr4 formal logs), not new training" for analyses of results/training_logs.csv.
No YouTube ids or captions are read or written: only rewards, round numbers and logged scalars.
"""
from __future__ import annotations

import csv
import json
import math
import os
import time
from pathlib import Path

import numpy as np
from scipy import integrate, special, stats

EXPR4 = Path(__file__).resolve().parents[2]
LOGS = EXPR4 / "results" / "training_logs.csv"
OUT = EXPR4 / "ext" / "results" / "math_mc"
OUT.mkdir(parents=True, exist_ok=True)
SYN = "SYNTHETIC MONTE CARLO (numpy, CPU) - not training evidence"
REAL = "REAL M3 reward data (Expr4 formal logs), not new training"
EPS = 1e-4
CLIP = 5.0


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, (np.floating, float)):
        f = float(o)
        if math.isinf(f):
            return "inf" if f > 0 else "-inf"
        return None if not math.isfinite(f) else round(f, 6) if abs(f) >= 1e-3 or f == 0 else float(f"{f:.4g}")
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def write_json(name: str, obj: dict, seed: int | None, label: str, t0: float) -> Path:
    rec = {"label": label, "script": name, "seed": seed, "numpy": np.__version__,
           "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "elapsed_s": round(time.time() - t0, 2)}
    rec.update(obj)
    p = OUT / f"{name}.json"
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(_clean(rec), indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, p)
    return p


def load_logs(path: Path = LOGS) -> dict:
    """Per method: arrays over the 200 rounds (no ids are kept)."""
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    out = {}

    def f(r, k):
        v = r.get(k, "")
        return float(v) if v not in ("", None) else np.nan

    for m in ("ddpo", "diffusion_nft"):
        rr = sorted([r for r in rows if r["method"] == m], key=lambda r: int(r["round"]))
        d = {"round": np.array([int(r["round"]) for r in rr]),
             "R": np.array([[f(r, f"raw_reward_{k}") for k in range(4)] for r in rr]),
             "A": np.array([[f(r, f"advantage_{k}") for k in range(4)] for r in rr]),
             "loss_input": np.array([[f(r, f"loss_input_{k}") for k in range(4)] for r in rr])}
        for k in ("grad_norm", "reference_deviation", "ddpo_kl", "nft_old_deviation", "nft_old_decay", "loss",
                  "nft_policy_loss", "seconds", "seconds_rollout", "seconds_reward", "seconds_update", "reward_std"):
            d[k] = np.array([f(r, k) for r in rr])
        out[m] = d
    return out


# ---------- normal-theory constants ----------
def c_G(G: int) -> float:
    """E[s_pop]/sigma for G iid normals (s_pop = population sd). Equals E[A_i z_i] for group_std (eps -> 0)."""
    return math.sqrt(2.0 / G) * math.exp(special.gammaln(G / 2) - special.gammaln((G - 1) / 2))


def e_N(N: int) -> float:
    """Expected maximum of N iid standard normals (numerical integration)."""
    if N == 1:
        return 0.0
    f = lambda x: x * N * stats.norm.pdf(x) * stats.norm.cdf(x) ** (N - 1)
    return integrate.quad(f, -12, 12, limit=200)[0]


def E_inv_s_pop(G: int) -> float:
    """sigma * E[1/s_pop] for normal samples (inf for G = 2)."""
    k = G - 1
    if k <= 1:
        return math.inf
    return math.sqrt(G) * math.exp(special.gammaln((k - 1) / 2) - special.gammaln(k / 2)) / math.sqrt(2)


# ---------- advantage estimators (rows = groups) ----------
def adv_group_std(R):
    m = R.mean(1, keepdims=True)
    s = R.std(1, keepdims=True)
    return np.clip((R - m) / (s + EPS), -CLIP, CLIP)


def running_pool(R):
    """sigma^2_pool at each round: running mean of per-round population variances, current round included."""
    v = R.var(1)
    return np.cumsum(v) / np.arange(1, len(v) + 1)


def adv_pooled(R, pool=None):
    pool = running_pool(R) if pool is None else pool
    return np.clip((R - R.mean(1, keepdims=True)) / (np.sqrt(pool)[:, None] + EPS), -CLIP, CLIP)


def adv_shrink(R, kappa=4.0, pool=None):
    G = R.shape[1]
    pool = running_pool(R) if pool is None else pool
    su2 = R.var(1, ddof=1)
    sig2 = (kappa * pool + (G - 1) * su2) / (kappa + G - 1)
    return np.clip((R - R.mean(1, keepdims=True)) / (np.sqrt(sig2)[:, None] + EPS), -CLIP, CLIP)


def adv_rank(R):
    G = R.shape[1]
    rk = stats.rankdata(R, axis=1)
    return np.clip((rk - (G + 1) / 2) / math.sqrt((G * G - 1) / 12), -CLIP, CLIP)


def adv_loo(R, pool=None):
    G = R.shape[1]
    pool = running_pool(R) if pool is None else pool
    others = (R.sum(1, keepdims=True) - R) / (G - 1)
    return np.clip((R - others) / (np.sqrt(pool)[:, None] + EPS), -CLIP, CLIP)


def adv_robust(R):
    med = np.median(R, 1, keepdims=True)
    mad = np.median(np.abs(R - med), 1, keepdims=True)
    return np.clip((R - med) / (1.4826 * mad + EPS), -CLIP, CLIP)


ESTIMATORS = {"group_std": adv_group_std, "pooled": adv_pooled, "shrink": adv_shrink, "rank": adv_rank,
              "loo": adv_loo, "robust": adv_robust}


def skew_kurt(x):
    x = np.asarray(x, float)
    return float(stats.skew(x)), float(stats.kurtosis(x))


def plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as p
    p.rcParams.update({"figure.dpi": 110, "font.size": 9})
    return p
