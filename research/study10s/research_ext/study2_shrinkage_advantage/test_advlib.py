"""Tests for Study 2 (general-G advantage library, optimal-scale theorem, geometry generalisation, privacy of outputs).

Run: python test_advlib.py      (pytest-compatible as well; about 40 s)
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

import advlib as L

HERE = Path(__file__).resolve().parent
EXT = HERE.parents[0]
B10 = EXT.parents[0]


def test_suite_invariants():
    rng = np.random.default_rng(0)
    for G in (2, 4, 8, 16, 32):
        R = rng.normal(size=(500, G)) * rng.uniform(0.2, 2, size=(500, 1)) + rng.normal(size=(500, 1))
        S = L.estimator_suite(R, 0.3, 16.0, np.ones(500))
        assert np.allclose(S["mean"].sum(1), 0, atol=1e-10)
        assert np.allclose(S["loo"], S["mean"] * G / (G - 1))
        # current: shift invariant, scale invariant up to the eps = 1e-4 term (checked where the group SD > 0.05)
        S2 = L.estimator_suite(7.0 + 3.0 * R, 0.3 * 9, 16.0, 3 * np.ones(500))
        ok = R.std(1) > 0.05
        assert np.allclose(S["current"][ok], S2["current"][ok], atol=5e-3)
        assert np.abs(S["current"]).max() <= L.samuelson_bound(G) + 1e-9
        if G < 3:
            assert "loo_loosd" not in S


def test_beta_law_and_moments():
    rng = np.random.default_rng(1)
    for G in (3, 8, 32):
        A = L.current(rng.normal(size=(200_000, G)))
        a4 = float((A[:, 0] ** 4).mean())
        assert abs(a4 - L.current_E_a4(G)) < 0.03 * L.current_E_a4(G), (G, a4)
    assert L.current_tail_prob(5.0, 16) == 0.0          # |a| <= sqrt(15) < 5
    assert 0 < L.current_tail_prob(5.0, 32) < 1e-10


def test_kappa_and_rho2():
    # kappa_G^2 = rho2(current, Z*) under homoscedastic Gaussian
    rng = np.random.default_rng(2)
    for G in (2, 4, 16):
        Z = rng.normal(size=(200_000, G))
        A = L.current(Z)
        r2 = np.corrcoef(A.ravel(), Z.ravel())[0, 1] ** 2
        assert abs(r2 - L.kappa(G) ** 2) < 0.006, (G, r2, L.kappa(G) ** 2)
        assert abs(L.rho2_mean_A(G) - (G - 1) / G) < 1e-12
    k = [L.kappa(g) for g in range(2, 33)]
    assert all(np.diff(k) > 0) and all(np.diff(k, 2) < 0)  # increasing, concave


def test_boundary_d0_equals_G_plus_1():
    for G in (2, 3, 4, 8, 16, 32):
        assert abs(L.H_of_d0(G + 1) - L.boundary_H(G)) < 1e-9, G
        d = L.boundary_d0(G)
        assert abs(d - (G + 1)) < 1e-6, (G, d)


def test_optimal_scale_theorem_grid():
    """Quadrature: (w, beta) = (d/(d0+d), alpha) maximises the scale-class efficiency (S2.1)."""
    d0, s0 = 16.0, 1.0
    for G in (4, 8):
        sig2, wp = L.prior_nodes("sichi2", 120, d0, s0)
        d = G - 1
        for alpha in (0.5, 1.0):
            best = L.scale_rho2(L.family_c(s0, d / (d0 + d), alpha), G, sig2, wp, alpha)
            for w in (0.0, 0.25, 0.5, 0.75, 1.0):
                for beta in (0.0, 0.5, 1.0, 1.5):
                    v = L.scale_rho2(L.family_c(s0, w, beta), G, sig2, wp, alpha)
                    assert v <= best + 1e-6, (G, alpha, w, beta, v, best)
            opt = L.optimal_scale_rho2(G, sig2, wp, alpha)
            assert abs(opt - best) < 2e-3, (opt, best)


def test_alpha_eff():
    assert L.alpha_eff(0, "parallel") == 0 and L.alpha_eff(1, "parallel") == 1
    assert L.alpha_eff(0, "orthogonal") == -2 and L.alpha_eff(1, "orthogonal") == 0
    assert L.alpha_eff(1, "orthogonal", alpha=1) == 1


def test_geometry_results_file():
    p = HERE / "results" / "weak_limit_geometry.json"
    d = json.load(open(p, encoding="utf8"))
    rows = [r for r in d["B_vector_mc"] if r.get("d0") == 16.0]
    assert len(rows) == 8
    for r in rows:
        assert r["argmax_power_mc"] == r["alpha_eff_theory"] == r["argmax_power_formula"], r


def _private_strings():
    import pandas as pd
    d = pd.read_csv(B10 / "results_private" / "A0_pool_eval" / "per_clip.csv", usecols=["example_id", "wav", "ref_ytid"])
    vals = set()
    for c in d.columns:
        for v in d[c].dropna().astype(str).unique():
            if len(v) >= 6:
                vals.add(v)
                vals.add(Path(v).stem)
    return {v for v in vals if len(v) >= 6}


def test_privacy_of_outputs():
    """No example id, wav path or reference id from the private table appears in any study 1/2/4 file."""
    if not (B10 / "results_private" / "A0_pool_eval" / "per_clip.csv").exists():
        return  # 公開 repo 沒有私有表;此測試只在本機有私有資料時執行
    secrets = _private_strings()
    assert len(secrets) > 10
    bad = []
    for folder in ("study1_group_size", "study2_shrinkage_advantage", "study4_adaptive_group_size"):
        for f in (EXT / folder).rglob("*"):
            if f.is_file() and f.suffix in (".json", ".csv", ".md", ".txt", ".log", ".py"):
                txt = f.read_text(encoding="utf8", errors="ignore")
                hits = [s for s in secrets if s in txt]
                if hits:
                    bad.append((f.name, len(hits)))
    assert not bad, bad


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
