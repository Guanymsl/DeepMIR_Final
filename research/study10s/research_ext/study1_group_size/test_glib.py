"""Tests for Study 1 (fixed-budget G* formulas, cost model, held-out correction, result-file consistency).

Run: python test_glib.py     (pytest-compatible; about 20 s)
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

import glib
from glib import L

HERE = Path(__file__).resolve().parent


def test_gstar_loo_minimises_mse():
    for ratio in (0.5, 3.0, 20.0, 155.0):
        Gs = np.linspace(1.05, 200, 400_000)
        f = glib.mse_fixed_N_loo(Gs, 64, 1.0, ratio)
        assert abs(Gs[np.argmin(f)] - glib.gstar_loo(ratio)) < 1e-2 * glib.gstar_loo(ratio)
        gi = glib.gstar_integer_loo(ratio)
        Gint = np.arange(2, 400)
        assert gi == int(Gint[np.argmin(glib.mse_fixed_N_loo(Gint, 64, 1.0, ratio))])


def test_gstar_current_minimises():
    for VbZ, T in ((1.0, 5.0), (1e-3, 1.0), (2.0, 0.1)):
        g = glib.gstar_current(VbZ, T)
        Gs = np.arange(2, 300)
        f = glib.mse_fixed_N_current(Gs, 64, VbZ, T)
        assert g == int(Gs[np.nanargmin(f)])


def test_loo_mse_formula_by_mc():
    """Projection model S_i = (gJ_p / sigma^2)(r_i - mu_p) + xi_i, xi ~ N(0, tau^2) independent of rewards.
    Exact: MSE(B = 1, vs population gradient 0) = Vb (1 + 2/(G-1)) + sigma^2 tau^2/(G-1); the weak-signal formula used
    in glib drops the 2 Vb/(G-1) term (it is O(signal^2))."""
    rng = np.random.default_rng(3)
    Vb, sig2, tau2, n = 0.05, 4.0, 1.0, 400_000
    for G in (2, 4, 8):
        gJ = rng.normal(0, math.sqrt(Vb), size=n)
        e = math.sqrt(sig2) * rng.standard_normal((n, G))            # r - mu
        S = gJ[:, None] / sig2 * e + math.sqrt(tau2) * rng.standard_normal((n, G))
        A = (e - e.mean(1, keepdims=True)) * G / (G - 1)
        g = (A * S).mean(1)
        mse = float(np.mean(g ** 2))
        exact = Vb * (1 + 2 / (G - 1)) + sig2 * tau2 / (G - 1)
        weak = float(glib.mse_fixed_N_loo(G, G, Vb, sig2 * tau2))
        assert abs(mse - exact) / exact < 0.02, (G, mse, exact)
        assert abs(weak - exact) <= 2 * Vb / (G - 1) + 1e-12


def test_cost_model_linear():
    a = glib.update_seconds(2, 1, 1.5, 1.0, 0.5)
    b = glib.update_seconds(4, 1, 1.5, 1.0, 0.5)
    c = glib.update_seconds(8, 1, 1.5, 1.0, 0.5)
    assert abs((c - b) - 2 * (b - a)) < 1e-12
    rows = glib.budget_table([2, 4, 8], 640, 1.5, 1.0, 0.5)
    for r in rows:
        assert abs(r["fixed_rollouts"]["updates"] * r["G"] - 640) < 1e-9
    assert abs(rows[1]["fixed_gpu_min"]["rollouts"] - 640) < 1e-9


def test_real_logs_timing_linear_in_G():
    d = json.load(open(HERE / "results" / "real_logs_G.json", encoding="utf8"))
    for G, r in d["timing_30s"].items():
        if G.isdigit():
            assert abs(r["ratio_TG_T4"] / r["ratio_G_over_4"] - 1) < 0.1, (G, r["ratio_TG_T4"])


def test_heldout_correction_reproduces_mean_identity():
    d = json.load(open(HERE / "results" / "real_G_curve.json", encoding="utf8"))
    for r in d["panels"]["instrumental10"]:
        if r["estimator"] == "mean":
            G = r["G"]
            assert abs(r["rho2_A_corrected"] - (G - 1) / G) < 1e-9


def test_closed_forms_file():
    d = json.load(open(HERE / "results" / "closed_forms_G.json", encoding="utf8"))
    txt = json.dumps(d)
    assert "kappa" in txt
    assert abs(L.kappa(4) ** 2 - 2 / math.pi * 1.0) < 1e-12 or abs(L.kappa(4) ** 2 - 0.6366) < 1e-3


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
