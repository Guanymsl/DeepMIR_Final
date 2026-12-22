"""Fast checks of the math-analysis derivations (CPU, < 1 min). Run: python -m pytest expr4/math_analysis/tests -q"""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from math_analysis import common as C  # noqa: E402
from math_analysis import m1_ddpo_nft as M1, m2_bias_drift as M2, m5_ensemble as M5, m6_prior_bias as M6  # noqa: E402
from math_analysis import p1b_ema as PB, m3_ref_dose as M3  # noqa: E402


def test_nft_gradient_matches_real_loss():
    r = M1.part_a1()
    for k in ("generic", "at_old"):
        assert r[k]["max_abs_err_closed_form"] < 1e-12 and r[k]["max_abs_err_fd"] < 1e-7
    assert r["at_old"]["max_abs_err_at_old_form"] < 1e-12


def test_ddpo_gradient_single_epoch():
    r = M1.part_a2()
    assert r["max_abs_err_closed_form"] < 1e-12 and r["max_abs_err_fd"] < 1e-6


def test_kl_weights_reproduce_report():
    r = M1.part_a3()
    assert abs(r["beta_w0"] - 1.633e-5) < 1e-8 and abs(r["beta_w49"] - 0.0620) < 1e-4
    assert abs(r["beta_w_mean"] - 4.428e-3) < 1e-6 and abs(r["matched_beta_for_c1e-4"] - 9.03e-4) < 1e-6
    assert r["closed_form_rel_err"] < 1e-12 and r["identity_rel_err"] < 1e-12


def test_adam_scale_invariance():
    r = M1.part_a4()
    assert max(r["rel_diff"]["mag_1"].values()) < 1e-3


def test_adv_bound():
    r = M1.part_a5()
    for k, v in r.items():
        if isinstance(v, dict) and "bound" in v:
            assert v["mc_max_abs_A"] <= v["bound"] + 1e-9


def test_linear_gaussian_correlations():
    r = M1.part_b(n_mc=40000)
    assert r["sum_corr2_ddpo"] <= 1 + 1e-12
    assert r["mc_max_abs_err_ddpo_corr"] < 0.03 and r["mc_max_abs_err_nft_corr"] < 0.03


def test_stein_and_shared_share():
    assert M2.part_a(n=100000)["max_abs_err"] < 0.03
    assert M2.part_d(seeds=range(30))["max_abs_err"] < 0.01
    assert M2.part_e()["max_abs_err"] < 1e-5


def test_min_identity_and_clark():
    assert M5.part_a()["max_abs_err"] < 1e-12
    assert M5.part_b(n=200000)["max_abs_err"] < 0.01


def test_tilt_and_frechet():
    a = M6.part_a()
    assert a["abs_err_shift"] < 1e-8 and a["abs_err_tilt"] < 1e-6
    assert M6.part_b()["all_rule_ok"]
    assert M6.part_c()["max_abs_err"] < 1e-8


def test_ema_closed_forms():
    a = PB.part_a()
    assert abs(a["check_099_50"] - 0.605) < 1e-3 and abs(a["check_099_200"] - 0.134) < 1e-3
    assert abs(a["u50"]["ramp_ratio_closed"] - 0.218) < 1e-3 and abs(a["u200"]["ramp_ratio_closed"] - 0.571) < 1e-3
    assert a["max_abs_err"] < 1e-12


def test_dose_stationary():
    assert M3.part_a()["max_residual"] < 1e-12
