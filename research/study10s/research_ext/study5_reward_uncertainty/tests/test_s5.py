"""Study 5 tests (plain python; pytest-compatible names). Run: python tests/test_s5.py"""
import itertools
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import s5_lib as L  # noqa: E402


def test_group_invariance_constant_sigma():
    """T1: an LCB penalty that is constant within a group leaves the group advantage unchanged (exactly)."""
    rng = np.random.default_rng(0)
    R = rng.normal(size=(1000, 4))
    sig = rng.uniform(0, 2, size=(1000, 1)) * np.ones((1, 4))
    for k in (0.5, 1, 4):
        assert np.allclose(L.group_advantage(L.lcb(R, sig, k)), L.group_advantage(R), atol=1e-12)


def test_group_advantage_heterogeneous_sigma_changes_ranking():
    """Within-group variation of sigma is the only channel through which a penalty acts."""
    R = np.array([[1.0, 0.9, 0.0, -1.0]])
    sig = np.array([[0.5, 0.0, 0.0, 0.0]])
    a = L.group_advantage(L.lcb(R, sig, 1.0))
    assert a[0, 1] > a[0, 0]


def test_adam_scale_invariance():
    """Multiplying every gradient by a constant leaves the AdamW trajectory unchanged up to eps (why uniform
    down-weighting of advantages has no effect)."""
    def run(scale, eps=1e-12):
        th, m, v = 1.0, 0.0, 0.0
        out = []
        rng = np.random.default_rng(1)
        for t in range(1, 300):
            g = scale * (th - 0.3 + rng.normal(0, 0.5))
            m = 0.9 * m + 0.1 * g
            v = 0.999 * v + 0.001 * g * g
            th -= 0.01 * (m / (1 - 0.9 ** t)) / (math.sqrt(v / (1 - 0.999 ** t)) + eps)
            out.append(th)
        return np.array(out)
    assert np.allclose(run(1.0), run(0.2), atol=1e-8)


def test_posterior_shrink_matches_regression():
    rng = np.random.default_rng(2)
    mu0, tau2, sig2 = 0.3, 1.0, 0.5
    r = rng.normal(mu0, math.sqrt(tau2), 400_000)
    rhat = r + rng.normal(0, math.sqrt(sig2), r.size)
    slope = np.cov(r, rhat)[0, 1] / rhat.var()
    assert abs(slope - L.shrink_weight(sig2, tau2)) < 0.01
    post = L.posterior_shrink(rhat, sig2, mu0, tau2)
    assert np.mean((post - r) ** 2) < np.mean((rhat - r) ** 2)
    assert abs(np.mean((post - r) ** 2) - tau2 * sig2 / (tau2 + sig2)) < 0.01


def test_winners_curse_bias_and_matched_k():
    """T3: E[rhat - r | rhat] = (rhat - mu0) sig2/(tau2+sig2); the LCB with k = (rhat-mu0) sig/(tau2+sig2) removes it."""
    rng = np.random.default_rng(3)
    mu0, tau2 = 0.0, 1.0
    for sig in (0.5, 1.0):
        r = rng.normal(mu0, 1.0, 2_000_000)
        rhat = r + rng.normal(0, sig, r.size)
        for x in (1.5, 2.5):
            m = np.abs(rhat - x) < 0.05
            bias = np.mean(rhat[m] - r[m])
            pred = (x - mu0) * sig ** 2 / (tau2 + sig ** 2)
            assert abs(bias - pred) < 0.03, (sig, x, bias, pred)
            k = (x - mu0) * sig / (tau2 + sig ** 2)
            assert abs(np.mean(L.lcb(rhat[m], sig, k) - r[m])) < 0.03


def test_bayes_selection_beats_lcb():
    """Selecting argmax of the posterior mean maximises E[r_selected] (pointwise in the data), so no LCB k beats it."""
    rng = np.random.default_rng(4)
    reps, n, tau2 = 20000, 8, 1.0
    r = rng.normal(0, 1, (reps, n))
    sig = rng.uniform(0.1, 1.5, (reps, n))
    rhat = r + sig * rng.normal(size=(reps, n))
    post = L.posterior_shrink(rhat, sig ** 2, 0.0, tau2)
    best = r[np.arange(reps), post.argmax(1)].mean()
    se = r.std() / math.sqrt(reps)
    for k in (0, 0.25, 0.5, 1, 2):
        val = r[np.arange(reps), L.lcb(rhat, sig, k).argmax(1)].mean()
        assert val <= best + 2 * se, (k, val, best)


def test_bon_exact_vs_bruteforce():
    rng = np.random.default_rng(5)
    s, t = rng.normal(size=30), rng.normal(size=30)
    for n in (1, 2, 5):
        idx = rng.integers(0, 30, size=(400_000, n))
        mc = t[idx[np.arange(len(idx)), s[idx].argmax(1)]].mean()
        assert abs(L.bon_exact(s, t, n) - mc) < 0.01
        assert abs(L.bon_curve(s, t, [n])[0] - L.bon_exact(s, t, n)) < 1e-12


def test_bon_without_replacement_enumeration():
    rng = np.random.default_rng(6)
    s, t = rng.normal(size=9), rng.normal(size=9)
    for n in (1, 3, 9):
        vals = [t[list(c)][np.argmax(s[list(c)])] for c in itertools.combinations(range(9), n)]
        assert abs(np.mean(vals) - L.bon_exact_without_replacement(s, t, n)) < 1e-12


def test_kl_bon_numeric():
    """KL(BoN || base) = log n - (n-1)/n for a continuous score: density n F^(n-1) f, KL = E[log(n F^(n-1))]."""
    u = (np.arange(200_000) + 0.5) / 200_000
    for n in (2, 4, 16):
        kl = np.mean(n * u ** (n - 1) * np.log(n * u ** (n - 1)))
        assert abs(kl - L.kl_bon(n)) < 1e-3


def test_dE_dk_tilt_finite_difference():
    """T5: d/dk E_{pi_k}[r] = -Cov_{pi_k}(r, sigma)/beta."""
    rng = np.random.default_rng(7)
    N = 5000
    r = rng.normal(size=N)
    sig = np.abs(rng.normal(size=N))
    score0 = r + sig * rng.normal(size=N)
    for k, beta in ((0.0, 0.5), (1.0, 0.25)):
        h = 1e-5
        fd = (L.tilt(score0 - (k + h) * sig, r, beta)["truth"] - L.tilt(score0 - (k - h) * sig, r, beta)["truth"]) / (2 * h)
        assert abs(fd - L.dE_dk_tilt(r, sig, score0, k, beta)) < 1e-5 * max(1, abs(fd))


def test_tilt_kl_zero_at_infinite_beta():
    t = L.tilt(np.arange(10.0), np.arange(10.0), 1e9)
    assert abs(t["kl"]) < 1e-6 and abs(t["ess"] - 10) < 1e-6


def test_rank_matched_k_is_twice_bias_matched_k():
    """T3b: iso-curves of the posterior mean m(rhat, sigma) have slope d rhat / d sigma = 2 sigma (rhat-mu0)/(tau2+sigma^2),
    i.e. the LCB k that reproduces the Bayes ranking locally is twice the k that removes the conditional bias."""
    mu0, tau2 = 0.2, 1.3
    for rhat, sig in ((1.5, 0.4), (3.0, 0.9), (2.2, 1.5)):
        h = 1e-6
        dm_dr = (L.posterior_shrink(rhat + h, sig ** 2, mu0, tau2) - L.posterior_shrink(rhat - h, sig ** 2, mu0, tau2)) / (2 * h)
        dm_ds = (L.posterior_shrink(rhat, (sig + h) ** 2, mu0, tau2) - L.posterior_shrink(rhat, (sig - h) ** 2, mu0, tau2)) / (2 * h)
        slope = -dm_ds / dm_dr
        k_bias = sig * (rhat - mu0) / (tau2 + sig ** 2)
        assert abs(slope - 2 * k_bias) < 1e-6, (slope, k_bias)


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
