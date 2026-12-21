"""Phase 3 pure math (ext/p3_math.py, ext/estimators.batch_std): calibration, aggregation before normalisation,
per-prompt centring with one batch std, |A| <= sqrt(12), R0 invariance, R1 / R2 calibration dependence, EMA, the
selection and stop rules. CPU, no model. NOT results."""
import math

import numpy as np
import pytest
import torch

import trainer_fakes as F

from ext import estimators as E
from ext import p3_math as M

READY = F.setup()


def _stats(rng, n=200):
    m3, ce, pq = rng.normal(0.4, 0.2, n), rng.normal(5.5, 1.0, n), rng.normal(6.5, 0.8, n)
    return m3, ce, pq, M.calibration_stats(m3, ce, pq)


def test_calibration_stats_and_abort():
    rng = np.random.default_rng(0)
    m3, ce, pq, cal = _stats(rng)
    st = cal["stats"]
    assert cal["problems"] == [] and cal["n"] == 200 and cal["ddof"] == 0
    assert st["m3"]["std"] == pytest.approx(np.std(m3, ddof=0)) and st["ce"]["mean"] == pytest.approx(ce.mean())
    ab = ((ce - ce.mean()) / ce.std() + (pq - pq.mean()) / pq.std()) / 2
    assert st["ab_raw"]["mean"] == pytest.approx(0, abs=1e-12) and st["ab_raw"]["std"] == pytest.approx(ab.std())
    c = M.components(m3, ce, pq, st)
    assert np.std(c["z_ab"]) == pytest.approx(1.0) and np.mean(c["z_ab"]) == pytest.approx(0, abs=1e-12)
    assert np.allclose(c["R0"], c["z_m3"]) and np.allclose(c["R1"], (c["z_m3"] + c["z_ab"]) / 2)
    assert np.allclose(c["R2"], np.minimum(c["z_m3"], c["z_ab"]))
    bad = M.calibration_stats(m3, np.full(200, 5.0) + 1e-5 * rng.normal(size=200), pq)
    assert any("ce: std" in p for p in bad["problems"])
    nf = M.calibration_stats(np.r_[m3[:-1], np.nan], ce, pq)
    assert any("nonfinite" in p for p in nf["problems"])


def test_per_prompt_centring_single_batch_std_max_floor():
    rng = np.random.default_rng(1)
    R = rng.normal(size=(4, 4)) + np.arange(4)[:, None]           # strong between-prompt differences
    A, sigma, zero = M.batch_advantages(R)
    want = (R - R.mean(1, keepdims=True)) / max(R.reshape(-1).std(ddof=0), 1e-6)
    assert np.allclose(A, want, atol=1e-15) and sigma == pytest.approx(R.reshape(-1).std()) and not zero
    assert not np.allclose(A, (R - R.mean(1, keepdims=True)) / R.std(1, keepdims=True))   # not 4 group stds
    A0, _, z0 = M.batch_advantages(np.repeat(rng.normal(size=(4, 1)), 4, axis=1))
    assert z0 and not np.any(A0)                                     # zero-signal batch
    a_eps, _ = E.batch_std(R, mode="raw", eps=1e-4, clip=5.0)
    assert np.allclose(a_eps, want * R.std() / (R.std() + 1e-4))     # teammate eps form is the other option


def test_advantage_bound_sqrt12_clip_never_binds():
    rng = np.random.default_rng(2)
    worst = 0.0
    for i in range(20000):
        R = rng.standard_t(1.5, size=(4, 4)) * rng.uniform(0.01, 100)
        if i % 3 == 0:
            R[rng.integers(4), rng.integers(4)] += 1e3
        A, _, _ = M.batch_advantages(R)
        worst = max(worst, float(np.abs(A).max()))
        assert M.advantage_stats(A)["adv_bound_ok"] and not M.advantage_stats(A)["adv_clip_binds"]
    assert worst <= math.sqrt(12) + 1e-9 and worst > 3.0


def test_r0_invariance_offline():
    rng = np.random.default_rng(3)
    _, _, _, cal = _stats(rng)
    for _ in range(500):
        m = rng.normal(0.4, rng.uniform(1e-3, 0.5), size=(4, 4))
        inv = M.r0_invariance(m, cal["stats"])
        assert inv["inv_applicable"] and inv["inv_pass"]
        assert inv["inv_max_abs_dA"] <= 1e-5 and inv["inv_max_abs_dr"] <= 1e-6
        Araw, _, _ = M.batch_advantages(m)
        Az, _, _ = M.batch_advantages(M.zscore(m, cal["stats"]["m3"]))
        assert np.abs(Araw - Az).max() < 1e-10                       # exact up to float64 rounding


@pytest.mark.skipif(not READY, reason="GCCA project not found")
def test_nft_map_mirror_equals_original():
    from algorithms.diffusion_nft import nft_weights
    a = np.linspace(-6, 6, 97)
    assert torch.equal(M.nft_r(a), nft_weights(a, 5.0))


def test_aggregation_before_normalisation_and_calibration_dependence():
    rng = np.random.default_rng(4)
    _, _, _, cal = _stats(rng)
    st = cal["stats"]
    m3, ce, pq = rng.normal(0.4, .2, 16), rng.normal(5.5, 1, 16), rng.normal(6.5, .8, 16)
    c = M.components(m3, ce, pq, st)
    A1, _, _ = M.batch_advantages(c["R1"].reshape(4, 4))
    Am, _, _ = M.batch_advantages(c["z_m3"].reshape(4, 4))
    Aa, _, _ = M.batch_advantages(c["z_ab"].reshape(4, 4))
    assert not np.allclose(A1, (Am + Aa) / 2)                        # ensemble of advantages != advantage of ensemble
    # R1: calibration means cancel, only the std ratio matters; R2 depends on the means (not affine invariant)
    st2 = {k: dict(v) for k, v in st.items()}
    st2["m3"]["mean"] += 0.3
    st2["ab_raw"]["mean"] -= 0.7
    c2 = M.components(m3, ce, pq, st2)
    A1b, _, _ = M.batch_advantages(c2["R1"].reshape(4, 4))
    A2a, _, _ = M.batch_advantages(c["R2"].reshape(4, 4))
    A2b, _, _ = M.batch_advantages(c2["R2"].reshape(4, 4))
    assert np.allclose(A1, A1b, atol=1e-12) and not np.allclose(A2a, A2b)
    st3 = {k: dict(v) for k, v in st.items()}
    st3["m3"]["std"] *= 3
    A1c, _, _ = M.batch_advantages(M.components(m3, ce, pq, st3)["R1"].reshape(4, 4))
    assert not np.allclose(A1, A1c)


def test_ema_constant_decay_and_warmup_option():
    from ext import train_variant as TV
    assert all(TV.ema_decay_at(s, 0.99, warmup=False) == 0.99 for s in range(60))
    assert TV.ema_decay_at(0, 0.99) == pytest.approx(0.1) and TV.ema_decay_at(1000, 0.99) == 0.99
    th0 = {"a": torch.zeros(3)}
    ema = {"a": th0["a"].clone()}
    for _ in range(50):
        M.ema_update(ema, {"a": torch.ones(3)}, 0.99)
    assert torch.allclose(ema["a"], torch.full((3,), 1 - 0.99 ** 50))  # 0.605 of the weight still on the init


def test_geometry_helpers():
    st = {"m.lora_A": torch.ones(2, 3), "m.lora_B": torch.full((4, 2), 0.5)}
    assert M.delta_w_fro(st, 1.0)["delta_w_fro"] == pytest.approx(float(torch.ones(4, 3).norm()))
    assert M.delta_w_fro(st, 2.0)["delta_w_fro"] == pytest.approx(2 * float(torch.ones(4, 3).norm()))
    z = {k: torch.zeros_like(v) for k, v in st.items()}
    assert M.l2_diff(st, z) == pytest.approx(math.sqrt(6 + 8 * 0.25))


def test_selection_rule():
    v = {10: {"dclap": 0.0, "dkl": 0.0, "score": 0.2}, 20: {"dclap": -0.02, "dkl": 0.0, "score": 0.9},
         25: {"dclap": 0.0, "dkl": 0.06, "score": 0.9}, 30: {"dclap": -0.01, "dkl": 0.05, "score": 0.4},
         40: {"dclap": 0.01, "dkl": -0.1, "score": 0.4}, 50: {"dclap": 0.0, "dkl": 0.0, "score": 0.1}}
    s = M.select_checkpoint(v)
    assert s["round"] == 30 and s["candidates"] == [10, 30, 40, 50]             # tie 30 / 40 -> earlier
    assert M.select_checkpoint({20: v[20], 25: v[25]})["label"] == "NA"


def test_stop_rules():
    assert M.collapse_reasons(-0.051, 0.0, 0, 20) and not M.collapse_reasons(-0.05, 0.5, 2, 20)
    assert M.collapse_reasons(0.0, 0.51, 0, 20) and M.collapse_reasons(0.0, 0.0, 3, 20)
    assert M.bookkeeping_problems(4, 4, 16, 64, 1, 1, False) == []
    assert M.bookkeeping_problems(4, 4, 16, 0, 0, 0, True) == []
    assert M.bookkeeping_problems(4, 3, 16, 64, 1, 1, False)
    assert M.bookkeeping_problems(4, 4, 16, 64, 1, 0, False)
    assert M.bookkeeping_problems(4, 4, 15, 60, 1, 1, False)


def test_bootstrap_and_gq():
    b = M.paired_bootstrap([0.1] * 10 + [0.3] * 10, n_boot=4000, seed=42)
    assert b["mean"] == pytest.approx(0.2) and b["ci95"][0] < 0.2 < b["ci95"][1]
    assert M.gq_gate([0.0, 0.02], [-0.3, 0.4], [-0.1, 0.04])["gq"] == "NONINF"
    assert M.gq_gate([0.001, 0.02], [-0.3, 0.4], [-0.1, 0.04])["gq"] == "PASS"
    assert M.gq_gate([-0.02, 0.02], [-0.3, 0.4], [-0.1, 0.04])["gq"] == "FAIL"
    assert M.gq_gate([-0.005, 0.02], [0.1, 0.51], [-0.1, 0.04])["gq"] == "FAIL"
