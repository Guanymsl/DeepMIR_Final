"""Shared helpers for the math checks (docs/MATH_V3_2026-12-12.md). CPU only, no GPU, no data."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "math_checks"          # gitignored
FIG = ROOT / "docs" / "report_parts" / "fig"    # figures named math_*.png

G, T, L = 4, 30, 5.0                              # group size, 1 Hz bins, adv_clip


def H(n):
    """Centering matrix I - 11^T/n."""
    return np.eye(n) - np.ones((n, n)) / n


def dc(X):
    """Double centering H_G X H_T (uniform mass, all valid)."""
    return H(X.shape[0]) @ X @ H(X.shape[1])


def save(name, result):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}.json"
    path.write_text(json.dumps(result, indent=1, default=_default))
    return path


def _default(x):
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.bool_):
        return bool(x)
    raise TypeError(type(x))


def check(results, name, ok, detail=None):
    """Record a named pass/fail check; the test suite asserts every one is True."""
    results.setdefault("checks", {})[name] = {"ok": bool(ok), "detail": detail}
    return ok
