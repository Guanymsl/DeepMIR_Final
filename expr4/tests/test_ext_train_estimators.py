"""ext/estimators.py (PREREG section 2 advantage estimators) and the dual reference update in the trainer log. CPU."""
import math

import numpy as np
import pytest
import torch

from ext import estimators as E


def test_group_std_matches_the_formal_float32_path():
    from algorithms import group_advantages
    rng = np.random.default_rng(0)
    for G in (2, 4, 8, 16, 32):
        for _ in range(20):
            R = rng.normal(size=G) * rng.uniform(1e-3, 3)
            a, _, _ = group_advantages(R, E.EPS)
            assert np.allclose(E.group_std(R), np.asarray(a, dtype=np.float64), rtol=1e-5, atol=1e-5)
    assert np.array_equal(E.group_std([1.0, 1.0, 1.0]), np.zeros(3))


def test_formulas_by_hand():
    R = np.array([0.1, 0.4, 0.4, 0.9])
    m, s2, su2 = R.mean(), R.var(), R.var(ddof=1)
    sp2 = 0.05
    assert np.allclose(E.group_std(R), (R - m) / (math.sqrt(s2) + 1e-4))
    assert np.allclose(E.pooled(R, sp2), (R - m) / (math.sqrt(sp2) + 1e-4))
    sh = (4 * sp2 + 3 * su2) / (4 + 3)
    assert E.shrink_variance(R, sp2) == pytest.approx(sh)
    assert np.allclose(E.shrink(R, sp2), (R - m) / (math.sqrt(sh) + 1e-4))
    assert np.allclose(E.average_ranks(R), [1, 2.5, 2.5, 4])
    assert np.allclose(E.rank(R), (np.array([1, 2.5, 2.5, 4]) - 2.5) / math.sqrt(15 / 12))
    others = np.array([(R.sum() - x) / 3 for x in R])
    assert np.allclose(E.loo(R, sp2), (R - others) / (math.sqrt(sp2) + 1e-4))
    med = np.median(R)
    mad = np.median(np.abs(R - med))
    assert np.allclose(E.robust(R), np.clip((R - med) / (1.4826 * mad + 1e-4), -5, 5))
    # clipping at +-5 and degenerate groups
    assert np.abs(E.pooled([0.0, 1.0], 1e-6)).max() == 5.0
    assert np.array_equal(E.rank([2.0, 2.0]), np.zeros(2))
    with pytest.raises(ValueError):
        E.group_std([1.0])
    with pytest.raises(ValueError):
        E.group_std([1.0, float("nan")])
    with pytest.raises(ValueError, match="sigma_pool2"):
        E.advantage("pooled", R)


def test_pool_state_running_mean_includes_current_round():
    groups = [[0.0, 1.0], [0.0, 0.5, 1.0, 1.5], [2.0, 2.0]]
    st, seen = E.PoolState(), []
    for g in groups:
        st = st.after(g)
        seen.append(np.var(g))
        assert st.sigma_pool2 == pytest.approx(np.mean(seen))
        assert E.PoolState.from_dict(st.to_dict()).sigma_pool2 == st.sigma_pool2
    seq = E.pooled_sequence("shrink", groups)
    assert np.allclose(seq[1], E.shrink(groups[1], np.mean(seen[:2])))


def test_ranks_match_scipy_when_available():
    stats = pytest.importorskip("scipy.stats")
    rng = np.random.default_rng(1)
    for _ in range(50):
        R = rng.integers(0, 4, size=8).astype(float)
        assert np.allclose(E.average_ranks(R), stats.rankdata(R, method="average"))


def test_nft_weights_of_any_estimator_in_range():
    from algorithms.diffusion_nft import nft_weights
    R = np.array([0.0, 0.2, 0.9, 0.1])
    for name in E.ALL_ESTIMATORS:
        a = E.advantage(name, R, sigma_pool2=0.1)
        r = nft_weights(torch.as_tensor(a, dtype=torch.float32), 5.0)
        assert torch.all((r >= 0) & (r <= 1))


def test_dual_update_rule_in_the_trainer_log(tmp_path, monkeypatch):
    """c_{r+1} = clip(c_r exp(0.1 (D - delta) / delta), lo, hi), D = mean of the logged guard window (this round in)."""
    import test_ext_train_helpers as H
    if not H.READY:
        pytest.skip("GCCA project (gcca_experiment) not found")
    import common as C
    import reward as RW
    from ext import train_variant as TV
    (tmp_path / "cache").mkdir()
    cfg, pol = H.formal_tree(tmp_path / "cache", monkeypatch, tmp_path / "t")
    for method, (c0, lo, hi, delta) in {"diffusion_nft": (1e-4, 1e-4, 10.0, 0.05), "ddpo": (0.04, 1e-3, 10.0, 0.01)}.items():
        out = C.root(cfg) / "ext" / f"T_dual_{method}"
        st = TV.run(cfg, H.exp("T_dual", method, {"adaptive_reference": {}}), out, policy=pol, reward=RW.MockReward(),
                    evd_fn=H.EvdStub())
        assert st["state"] == "PASS"
        rows = C.read_csv(out / "run" / "training_log.csv")
        used_key = "reference_coefficient_used" if method == "diffusion_nft" else "kl_beta_used"
        c, window = c0, []
        for r in rows:
            assert float(r[used_key]) == pytest.approx(c, rel=1e-12)
            window = (window + [float(r["reference_deviation"])])[-20:]
            D = sum(window) / len(window)
            assert float(r["dual_D"]) == pytest.approx(D, rel=1e-12)
            c = min(max(c * math.exp(0.1 * (D - delta) / delta), lo), hi)
            assert float(r["dual_next"]) == pytest.approx(c, rel=1e-12)
