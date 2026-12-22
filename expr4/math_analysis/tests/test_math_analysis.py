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


# ---------------------------------------------------------------- Phase 2
def test_adam_noise_floor_mc():
    """AdamW on zero-mean noise: E||dtheta||^2 = c_n lr^2 T N with c_n(200) ~ 1, consistency ~ .18, step rms ~ .23."""
    from math_analysis import q1_ladder as Q
    r = Q.adam_noise_mc(n=5000, seeds=1)
    assert 0.95 < r["c_n"][200] < 1.12
    assert 0.17 < r["consistency"] < 0.195
    assert 0.21 < r["step_rms"] < 0.245


def test_advantage_bound():
    """Population-std group normalisation: |A_i| <= sqrt(G - 1), attained by a single outlier."""
    rng = np.random.default_rng(0)
    G = 4
    worst = 0.0
    for _ in range(20000):
        R = rng.standard_cauchy(G)
        A = (R - R.mean()) / (R.std() + 1e-12)
        worst = max(worst, np.abs(A).max())
    assert worst <= math.sqrt(G - 1) + 1e-9
    R = np.array([1.0, 0.0, 0.0, 0.0])
    A = (R - R.mean()) / R.std()
    assert abs(np.abs(A).max() - math.sqrt(G - 1)) < 1e-12


def test_gram_inner_matches_explicit():
    import torch
    from math_analysis.real import drift_geometry as DG
    g = torch.Generator().manual_seed(0)
    U1, V1 = torch.randn(30, 16, generator=g, dtype=torch.float64), torch.randn(16, 20, generator=g, dtype=torch.float64)
    U2, V2 = torch.randn(30, 16, generator=g, dtype=torch.float64), torch.randn(16, 20, generator=g, dtype=torch.float64)
    explicit = float(((U1 @ V1) * (U2 @ V2)).sum())
    assert abs(DG.gram_inner(U1, V1, U2, V2) - explicit) < 1e-9 * max(1.0, abs(explicit))


def test_b3_tables_consistent():
    """Per-item bank values average to the per-(prompt, timestep) table, cell by cell."""
    import csv
    from collections import defaultdict
    d = Path(__file__).resolve().parents[1] / "real" / "data"
    items = defaultdict(list)
    for r in csv.DictReader(open(d / "b3_items.csv", encoding="utf-8")):
        if r["inputs"] == "bank":
            items[(r["cell"], r["round"])].append(float(r["mse_sde"]))
    agg = defaultdict(list)
    for r in csv.DictReader(open(d / "b3_velocity.csv", encoding="utf-8")):
        if r["inputs"] == "bank" and r["mse_sde"]:
            agg[(r["cell"], r["round"])].append(float(r["mse_sde"]))
    for k in agg:
        assert abs(np.mean(items[k]) - np.mean(agg[k])) < 1e-9


def test_welch_log_t_and_eps_shrink():
    """Run-level Welch t interval on the log scale (Phase 2 review H2) and the AdamW eps shrink used by L3b."""
    import torch
    from math_analysis.q1_gap_uncertainty import welch_log_t
    r = welch_log_t([1.0, 2.0, 4.0], [1.0, 1.0, 1.0, 1.0, 1.1])
    a, b = np.log([1.0, 2.0, 4.0]), np.log([1.0, 1.0, 1.0, 1.0, 1.1])
    assert abs(r["ratio_geo_means"] - math.exp(a.mean() - b.mean())) < 1e-12
    assert r["ci95"][0] < r["ratio_geo_means"] < r["ci95"][1] and 2.0 < r["df"] < 3.0
    # pure-noise AdamW walk on coordinates whose gradient scale is ~eps: displacement^2 shrinks by (s / (s + eps))^2
    eps, T, n = 1e-8, 400, 20000
    out = {}
    for scale in (1e-3, eps):
        p = torch.zeros(n, requires_grad=True)
        opt = torch.optim.Adam([p], lr=1e-3, betas=(0.9, 0.999), eps=eps)
        g = torch.Generator().manual_seed(0)
        for _ in range(T):
            p.grad = torch.randn(n, generator=g) * scale
            opt.step()
        out[scale] = float((p.detach() ** 2).mean())
    ratio = out[eps] / out[1e-3]
    assert abs(ratio - 0.25) < 0.05, ratio      # (eps / (eps + eps))^2 = .25, up to v_hat fluctuations
