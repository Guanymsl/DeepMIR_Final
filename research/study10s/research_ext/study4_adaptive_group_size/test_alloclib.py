"""Tests for Study 4 (allocation rules, Neyman optimum, adaptive-stopping bias theorem, split-estimator unbiasedness,
variable-G weighting identities).

Run: python test_alloclib.py     (pytest-compatible; about 30 s)
"""
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np

import alloclib as A
from alloclib import L

HERE = Path(__file__).resolve().parent


def test_greedy_is_integer_neyman_optimum():
    """Greedy on sigma^2 [1/(n-1) - 1/n] minimises sum sigma_p^2/(n_p - 1) s.t. sum n_p = N, n_p >= 2 (brute force)."""
    rng = np.random.default_rng(0)
    K, N = 4, 16
    for _ in range(20):
        s2 = rng.gamma(2.0, 1.0, size=K)
        n = A.greedy_alloc(s2[None, :], np.full((1, K), 2), N - 2 * K)[0]
        best = min((c for c in itertools.product(range(2, N), repeat=K) if sum(c) == N),
                   key=lambda c: sum(s2[i] / (c[i] - 1) for i in range(K)))
        assert abs(sum(s2 / (n - 1)) - sum(s2[i] / (best[i] - 1) for i in range(K))) < 1e-12


def test_proportional_alloc_budget():
    rng = np.random.default_rng(1)
    w = rng.gamma(1.0, 1.0, size=(50, 8))
    n = A.proportional_alloc(w, np.full((50, 8), 2), 16)
    assert (n.sum(1) == 32).all() and (n >= 2).all()


def test_loo_u_equals_sample_variance():
    """(1/n) sum_i A_loo,i (r_i - mu) = s_n^2 for any mu (identity behind Theorem S4.3)."""
    rng = np.random.default_rng(2)
    R = rng.normal(size=(10, 3, 9))
    n = rng.integers(2, 10, size=(10, 3))
    mu = rng.normal(size=(10, 3))
    u, a2 = A.group_stats(R, n, mu, "loo")
    for r in range(10):
        for k in range(3):
            m = n[r, k]
            assert abs(u[r, k] - R[r, k, :m].var(ddof=1)) < 1e-12
            assert abs(a2[r, k] - R[r, k, :m].var(ddof=1) / (m - 1)) < 1e-12      # (1/n^2) sum A^2 = s^2/(n-1)


def test_adaptive_bias_theorem_results():
    """alloc_sim theory check: E[g_hat]/grad J = E[s^2_N]/sigma^2 under joint Gaussian (within 3 se)."""
    d = json.load(open(HERE / "results" / "alloc_sim.json", encoding="utf8"))["theory_checks"]
    lin = d["adaptive_bias_linear"]
    assert abs(lin["E_ghat_e1_over_gradJ"] - lin["E_s2_N_over_sigma2"]) < 3 * lin["se"] + 1e-3
    assert lin["E_s2_N_over_sigma2"] < 0.8          # the 'continue if pilot variance high' rule biases downward
    ny = d["neyman_integer_check"]
    assert abs(ny["mc_ratio"] - ny["pred_ratio"]) < 0.01
    assert ny["pred_ratio"] <= ny["continuous_bound_1_over_H"] + 1e-9


def test_adaptive_bias_small_mc():
    """Direct check: two-stage rule on Gaussian groups; LOO u-factor = E[s^2_N]/sigma^2 by the identity, and the valid
    split estimator (fixed pilot weight + IPW stage 2) is unbiased."""
    rng = np.random.default_rng(4)
    R = 400_000
    X = rng.standard_normal((R, 4))
    piv = X[:, :2].var(1, ddof=1)
    cont = piv > np.median(piv)
    uN = np.where(cont, X.var(1, ddof=1), piv)
    assert uN.mean() < 0.75
    pm = X[:, :2].mean(1)
    us = ((X[:, 2:] - pm[:, None]) * X[:, 2:]).mean(1)
    u_ipw = 0.5 * piv + 0.5 * cont * us / 0.5
    se = u_ipw.std() / math.sqrt(R)
    assert abs(u_ipw.mean() - 1.0) < 4 * se, (u_ipw.mean(), se)


def test_split_stats_unbiased_under_allocation():
    """alloc_sim split estimator: per-prompt E[u] = sigma^2 whatever the pilot-driven stage-2 sizes."""
    import alloc_sim as S
    rng = np.random.default_rng(5)
    R = 100_000
    sig = np.array([0.5, 1.0, 1.5, 0.8, 1.2, 0.7, 0.9, 1.1])
    Rall = sig[None, :, None] * rng.standard_normal((R, S.K, S.NMAX))
    mu = np.zeros((R, S.K))
    n = S.allocate("split_eb", "loo", Rall, sig, 5.0, 1.0, rng)
    u, _ = S.split_stats(Rall, n, mu)
    ratio = u.mean(0) / sig ** 2
    assert np.all(np.abs(ratio - 1) < 0.02), ratio


def test_weak_metrics_equal_allocation_closed_form():
    """Fixed n = 4, W1, LOO, parallel gamma = 0: index = (sum sigma^2)^2 / (sum sigma^2/3) * (1/K^2)/(1/K^2)."""
    sig = np.array([0.5, 1.0, 2.0])
    K = 3
    ub = sig ** 2 / K
    qb = (sig ** 2 / 3).sum() / K ** 2
    v = A.weak_metrics(ub, qb, sig, 0)["parallel"]
    assert abs(v - (sig ** 2).sum() ** 2 / (sig ** 2 / 3).sum()) < 1e-9


def test_current_equal_allocation_wins_in_sim():
    """Prediction S4-P2: for the SD-normalised estimator, sigma-driven Neyman allocation does not beat fixed G (W1)."""
    d = json.load(open(HERE / "results" / "alloc_sim.json", encoding="utf8"))
    for ds in ("synthetic_d16.4", "synthetic_d5"):
        r = d[ds]["current|neyman_oracle|W1"]
        assert r["par_g0_rel_fixedW1"] < 1.0 and r["par_g1_rel_fixedW1"] < 1.0


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    n_fail = 0
    for t in tests:
        try:
            t()
            print("PASS", t.__name__)
        except Exception as e:  # noqa: BLE001
            n_fail += 1
            print("FAIL", t.__name__, repr(e)[:300])
    print(f"{len(tests) - n_fail}/{len(tests)} passed")
    sys.exit(1 if n_fail else 0)
