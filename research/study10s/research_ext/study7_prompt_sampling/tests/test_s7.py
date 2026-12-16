"""Study 7 tests (plain python; pytest-compatible names). Run: python tests/test_s7.py"""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import s7_lib as L  # noqa: E402


def test_iw_unbiased_exact():
    """E_p[(q_i/p_i) g_i] = sum_i q_i g_i whenever p_i > 0 wherever q_i g_i != 0."""
    rng = np.random.default_rng(0)
    for _ in range(100):
        N, d = 50, 7
        q = rng.dirichlet(np.ones(N))
        p = rng.dirichlet(np.ones(N) * 0.3)
        p = np.maximum(p, 1e-12)
        p /= p.sum()
        g = rng.normal(size=(N, d))
        w = L.iw_weights(q, p)
        assert np.allclose((p * w) @ g, q @ g, atol=1e-10)


def test_iw_unbiased_monte_carlo():
    rng = np.random.default_rng(1)
    N = 20
    q = np.full(N, 1 / N)
    p = L.softmax(rng.normal(size=N), 0.7)
    g = rng.normal(size=N) + 2
    w = L.iw_weights(q, p)
    idx = rng.choice(N, size=1_000_000, p=p)
    est = w[idx] * g[idx]
    se = est.std() / math.sqrt(len(est))
    assert abs(est.mean() - q @ g) < 4 * se
    # the second moment formula
    assert abs(np.mean(est ** 2) - L.iw_second_moment(q, p, g ** 2)) < 0.02 * L.iw_second_moment(q, p, g ** 2)


def test_iw_biased_without_support():
    q = np.array([0.5, 0.5])
    p = np.array([1.0, 0.0])
    try:
        L.iw_weights(q, p)
    except ValueError:
        return
    raise AssertionError("zero support must raise")


def test_unweighted_bias_formula():
    """Without weights the estimator targets sum p_i g_i: bias = sum (p_i - q_i) g_i."""
    rng = np.random.default_rng(2)
    q = np.full(10, 0.1)
    p = rng.dirichlet(np.ones(10))
    g = rng.normal(size=10)
    idx = rng.choice(10, size=500_000, p=p)
    assert abs(g[idx].mean() - q @ g - (p - q) @ g) < 0.01


def test_optimal_sampler_minimises_second_moment():
    rng = np.random.default_rng(3)
    N = 30
    q = rng.dirichlet(np.ones(N))
    m2 = rng.gamma(1.0, 2.0, N)
    p_opt = L.optimal_sampler(q, m2)
    v_opt = L.iw_second_moment(q, p_opt, m2)
    assert abs(v_opt - (q @ np.sqrt(m2)) ** 2) < 1e-10           # Cauchy-Schwarz value
    for _ in range(2000):
        p = rng.dirichlet(np.ones(N) * rng.uniform(0.2, 5))
        assert L.iw_second_moment(q, p, m2) >= v_opt - 1e-12


def test_chi2_symmetry_identity():
    """For q uniform and p_pm = softmax(+-z/T): 1 + chi2 = mean(e^{z/T}) mean(e^{-z/T}) for both signs."""
    rng = np.random.default_rng(4)
    z = rng.normal(size=200)
    q = np.full(200, 1 / 200)
    for T in (0.25, 0.5, 1, 2):
        ident = np.mean(np.exp(z / T)) * np.mean(np.exp(-z / T))
        assert abs(L.chi2_plus_one(q, L.softmax(z, T)) / ident - 1) < 1e-9
        assert abs(L.chi2_plus_one(q, L.softmax(-z, T)) / ident - 1) < 1e-9


def test_mix_uniform_bounds_weights():
    p = L.softmax(np.linspace(-20, 20, 100), 0.5)
    pm = L.mix_uniform(p, 0.2)
    w = L.iw_weights(np.full(100, 0.01), pm)
    assert w.max() <= 100 * 0.01 / 0.2 + 1e-9
    assert abs(pm.sum() - 1) < 1e-12


def test_stratified_variance_identity():
    rng = np.random.default_rng(5)
    mu = np.array([0.0, 1.0, 3.0])
    sd = np.array([1.0, 0.5, 2.0])
    w = np.array([0.5, 0.3, 0.2])
    n = 10
    out = L.stratified_variance(mu, sd ** 2, w, n)
    reps = 200_000
    c = rng.choice(3, size=(reps, n), p=w)
    x = rng.normal(mu[c], sd[c])
    assert abs(x.mean(1).var() / out["srs"] - 1) < 0.02
    assert out["stratified_prop"] <= out["srs"]


def test_taxonomy_edge_cases():
    h = L.taxonomy_hits("A punchy bass drum and snare groove")
    assert not h["instrument"]["bass"]
    assert h["instrument"]["drums"] if "drums" in h["instrument"] else True
    assert L.taxonomy_hits("warm bass guitar line")["instrument"]["bass"]
    assert L.taxonomy_hits("bass drum with a deep bass line")["instrument"]["bass"]
    # whole word: 'classical' must not be triggered by 'class'
    assert not L.taxonomy_hits("a class of sounds")["genre"].get("classical", False)
    # negated mentions still count as a voice word (documented: the classifier upstream decides instrumental)
    assert L.taxonomy_hits("no vocals, instrumental piano")["voice_words"]["voice_word_present"]


def test_adam_iw_targets_q_minimiser():
    """MC-3 check at small scale: with IW the Adam iterate centres on the q-minimiser, without IW on the p-minimiser."""
    a = np.array([0.0, 1.0, 3.0, -2.0])
    q = np.full(4, 0.25)
    p = np.array([0.55, 0.25, 0.15, 0.05])
    no = np.mean([L.adam_iw_quadratic(a, q, p, False, lr=0.003, T=8000, seed=s) for s in range(6)])
    yes = np.mean([L.adam_iw_quadratic(a, q, p, True, lr=0.003, T=8000, seed=s) for s in range(6)])
    assert abs(no - p @ a) < 0.05 and abs(yes - q @ a) < 0.06


def test_feedback_sign():
    up, dn = L.feedback_two_arm(+1), L.feedback_two_arm(-1)
    assert up[-1] > 0.99 and dn[-1] < 0.4


def test_iw_zero_support_and_clipping_bias():
    """Bias formulas of P1 (sign convention: bias = E - target): zero support -sum_Z q_i g_i; clipping at w_max
    -sum_i q_i (1 - min(1, w_max / w_i)) g_i."""
    rng = np.random.default_rng(6)
    N = 12
    q = rng.dirichlet(np.ones(N))
    g = rng.normal(size=N)
    p = rng.dirichlet(np.ones(N))
    p[:3] = 0.0
    p /= p.sum()
    m = p > 0
    w = np.zeros(N)
    w[m] = q[m] / p[m]
    assert abs((p * w * g).sum() - q @ g - (-(q[~m] * g[~m]).sum())) < 1e-12
    p2 = L.softmax(rng.normal(size=N) * 2, 1.0)
    w2 = q / p2
    wmax = np.quantile(w2, 0.7)
    wc = np.minimum(w2, wmax)
    bias = (p2 * wc * g).sum() - q @ g
    assert abs(bias - (-(q * (1 - np.minimum(1, wmax / w2)) * g).sum())) < 1e-12


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("PASS", name)
            except Exception as e:  # noqa: BLE001
                fails += 1
                print("FAIL", name, repr(e))
    print("ALL PASS" if not fails else f"{fails} FAILED")
    sys.exit(1 if fails else 0)
