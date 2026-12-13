"""Quick-mode run of every math check in scripts/math_checks (docs/MATH_V3_2026-12-12.md).

Each module returns {"checks": {name: {"ok": bool, ...}}}; every recorded check must pass. Checks that need
the pulled training rewards (results/math_checks/train_rewards.json, gitignored) are skipped when it is absent.
Runs under pytest or directly: python tests/test_math_checks.py
"""
import importlib
import sys
from pathlib import Path

try:
    import pytest
    parametrize = pytest.mark.parametrize
except ImportError:                      # allow a plain run without pytest
    def parametrize(*_a, **_k):
        return lambda f: f

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "math_checks"))

MODULES = ["prop9_dynamics", "dc_projection", "a8_theory", "nft_gradient", "temporal_decomposition",
           "batch_norm", "permutation", "ending_model"]


def failures(name):
    res = importlib.import_module(name).run(quick=True)
    return {k: v["detail"] for k, v in res["checks"].items() if not v["ok"]}, len(res["checks"])


@parametrize("name", MODULES)
def test_math_checks(name):
    failed, n = failures(name)
    assert n > 0
    assert not failed, failed


def test_ending_logs_stats():
    from ending_logs import group_stats
    import numpy as np
    r = np.zeros((4, 30))
    r[:, -5:] = -1.0                      # shared ending deficit only: no heterogeneity
    s = group_stats(r)
    assert abs(s["common_end"] - (-1 + 5 / 30)) < 1e-12      # end - R = -1 - (-5/30)
    assert s["het_end"] < 1e-12 and s["var_dc_end"] < 1e-12


if __name__ == "__main__":
    bad = 0
    for m in MODULES:
        f, n = failures(m)
        print(m, f"{n - len(f)}/{n}", f or "")
        bad += bool(f)
    test_ending_logs_stats()
    sys.exit(bad)
