"""MC / exact checks for every closed form in bon_theory.py (claim ids refer to THEORY_BON.md).

Run:  python -m pytest -q        (from this folder)
All randomness uses fixed seeds; tolerances are stated per test (default: 5 Monte-Carlo SE).
"""
import itertools
import math
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bon_theory as bt  # noqa: E402

NS = (1, 2, 4, 8, 16)
K_SE = 5.0  # tolerance in Monte-Carlo standard errors


def _close(est, se, target, k=K_SE):
    assert abs(est - target) <= k * se + 1e-12, (est, se, target)


# ---------------- T1-T4: Gaussian order statistics ----------------
def test_T3_e2_exact():
    assert abs(bt.gauss_e(2) - 1 / math.sqrt(math.pi)) < 1e-10


def test_T4_e_matches_published_tables():
    # Harter (1961) / David & Nagaraja (2003) tables of expected normal maxima, 4 decimals.
    table = {2: 0.5642, 3: 0.8463, 4: 1.0294, 5: 1.1630, 6: 1.2672, 7: 1.3522, 8: 1.4236,
             9: 1.4850, 10: 1.5388, 16: 1.7660, 20: 1.8675}
    for N, v in table.items():
        assert abs(bt.gauss_e(N) - v) < 6e-5, N


def test_T1_T4_mc_max_cdf_and_mean():
    rng = np.random.default_rng(20261215)
    n = 400_000
    Z = rng.standard_normal((n, 16))
    for N in NS:
        m = Z[:, :N].max(1)
        _close(m.mean(), m.std(ddof=1) / math.sqrt(n), bt.gauss_e(N))
        for x in (-0.5, 0.5, 1.5):  # T1: P(max <= x) = Phi(x)^N
            p = stats.norm.cdf(x) ** N
            _close((m <= x).mean(), math.sqrt(p * (1 - p) / n) + 1e-9, p)
        if N > 1:  # variance of the max, tol 5 SE of a sample variance
            v = m.var(ddof=1)
            se_v = math.sqrt((((m - m.mean()) ** 4).mean() - v ** 2) / n)
            _close(v, se_v, bt.gauss_max_var(N))


def test_T5_increments_nonnegative_nonincreasing_any_F():
    dists = {"normal": (stats.norm(), -np.inf, np.inf), "t3": (stats.t(3), -np.inf, np.inf),
             "expon": (stats.expon(), 0, np.inf), "uniform": (stats.uniform(), 0, 1),
             "lognorm": (stats.lognorm(0.8), 0, np.inf)}
    for name, (d, lo, hi) in dists.items():
        inc = [bt.dist_increment(d, N, lo, hi) for N in range(1, 16)]
        direct = [bt.dist_max_moment(d, N + 1) - bt.dist_max_moment(d, N) for N in range(1, 16)]
        assert np.allclose(inc, direct, atol=2e-6), name           # identity of T5
        assert all(x >= -1e-12 for x in inc), name                 # nonnegative
        assert all(a >= b - 1e-9 for a, b in zip(inc, inc[1:])), name  # nonincreasing (concave in N)


def test_T6_T8_bounds_hold_and_T8_is_attained():
    cases = [stats.norm(), stats.uniform(), stats.t(5), stats.expon(), stats.lognorm(0.8)]
    for d in cases:
        mu, sd = float(d.mean()), float(d.std())
        for N in range(2, 17):
            assert bt.dist_max_moment(d, N) - mu <= bt.hartley_david_bound(N, sd) + 1e-7
    for N in range(2, 17):  # sub-Gaussian bound for N(0,1) (variance proxy 1)
        assert bt.gauss_e(N) <= bt.subgauss_bound(N) + 1e-12
    rng = np.random.default_rng(7)  # extremal law attains the T8 bound (MC, 5 SE)
    for N in (4, 16):
        Q = bt.hartley_david_extremal_quantile(N)
        x = Q(rng.random((300_000, N)))
        assert abs(x.mean()) < 5 * x.std() / math.sqrt(x.size) and abs(x.var() - 1) < 0.02
        m = x.max(1)
        _close(m.mean(), m.std(ddof=1) / math.sqrt(len(m)), bt.hartley_david_bound(N))


def test_T7_asymptotics_are_slow_at_small_N():
    r = [bt.gauss_e(N) / bt.asym_sqrt2lnN(N) for N in (2, 4, 8, 16)]
    assert all(a < b for a, b in zip(r, r[1:])) and r[-1] < 0.76 and r[0] < 0.48
    assert 0.92 < bt.gauss_e(1e6) / bt.asym_sqrt2lnN(1e6) < 0.93
    assert abs(bt.asym_gumbel(1e6) - bt.gauss_e(1e6)) < 0.02          # second-order term converges
    for N in (2, 4, 8, 16):                                             # Blom within 0.03 at N<=16
        assert abs(bt.blom(N) - bt.gauss_e(N)) < 0.03


def test_e_inverse_roundtrip():
    for N in (1.5, 2, 3.7, 16, 100):
        assert abs(bt.e_inverse(bt.gauss_e(N)) - N) < 1e-6 * N


# ---------------- T2b, T9-T13: empirical F and the nested estimator ----------------
def test_T2b_empirical_F_with_and_without_replacement():
    rng = np.random.default_rng(3)
    vals = rng.standard_t(4, 10)
    for N in (1, 2, 3, 5, 10):
        exact = np.mean([max(c) for c in itertools.combinations(vals, N)])  # exhaustive
        assert abs(bt.emp_max_without_replacement(vals, N) - exact) < 1e-12
        draws = rng.choice(vals, (400_000, N), replace=True).max(1)          # with replacement, MC
        _close(draws.mean(), draws.std(ddof=1) / math.sqrt(len(draws)), bt.emp_max_with_replacement(vals, N))


def test_T9_weights_equal_subset_average_when_metric_differs_from_selector():
    rng = np.random.default_rng(10)
    M = 9
    V = rng.standard_normal((40, M))
    S = rng.standard_t(3, (40, M))
    for N in range(1, M + 1):
        brute = np.array([np.mean([V[p, max(c, key=lambda j: S[p, j])] for c in itertools.combinations(range(M), N)])
                          for p in range(40)])
        assert np.allclose(bt.expected_bon(V, S, N), brute, atol=1e-12)


def test_T9_nested_estimator_unbiased_gaussian_and_proxy():
    rng = np.random.default_rng(11)
    P, M, rho = 40_000, 16, 0.4
    S = rng.standard_normal((P, M))
    V = rho * S + math.sqrt(1 - rho ** 2) * rng.standard_normal((P, M))
    for N in NS:
        t_s = bt.expected_bon(S, S, N)       # selector's own value: target e(N)
        t_v = bt.expected_bon(V, S, N)       # correlated metric: target rho e(N)
        _close(t_s.mean(), t_s.std(ddof=1) / math.sqrt(P), bt.gauss_e(N))
        _close(t_v.mean(), t_v.std(ddof=1) / math.sqrt(P), rho * bt.gauss_e(N))


def test_T9_estimator_unbiased_for_skewed_F():
    rng = np.random.default_rng(12)
    P, M = 40_000, 16
    S = rng.lognormal(0, 0.7, (P, M))
    for N in (2, 4, 8, 16):
        t = bt.expected_bon(S, S, N)
        _close(t.mean(), t.std(ddof=1) / math.sqrt(P), bt.dist_max_moment(stats.lognorm(0.7), N))


def test_T11_hoeffding_variance():
    rng = np.random.default_rng(13)
    rho = 0.5

    def sampler(r, shape):
        s = r.standard_normal(shape)
        return s, rho * s + math.sqrt(1 - rho ** 2) * r.standard_normal(shape)

    M, P = 16, 40_000
    S, V = sampler(rng, (P, M))
    for N in (2, 4, 8):
        zeta = [0.0] + [bt.zeta_mc(N, c, sampler, 400_000, rng) for c in range(1, N + 1)]
        pred = bt.hoeffding_var(M, N, zeta)
        t = bt.expected_bon(V, S, N)
        emp = t.var(ddof=1)
        assert abs(emp / pred - 1) < 0.05, (N, emp, pred)  # 5% relative (MC SE ~1-2%)
    t16 = bt.expected_bon(S, S, 16)                         # N = M: Var = Var(Z_(16)) exactly
    assert abs(t16.var(ddof=1) / bt.gauss_max_var(16) - 1) < 0.04


def test_T13_selected_rank_stochastically_improves_and_in_sample_gain_monotone():
    M = 16
    for N in range(1, M):
        for r in range(M):
            assert bt.rank_tail_prob(M, N + 1, r) <= bt.rank_tail_prob(M, N, r) + 1e-15
    rng = np.random.default_rng(14)
    S = rng.standard_t(2, (500, M))
    curves = np.stack([bt.expected_bon(S, S, N) for N in range(1, M + 1)], 1)
    assert (np.diff(curves, axis=1) >= -1e-12).all()      # every pool, not just on average


def test_T12_prompt_effect_cancels_exactly():
    rng = np.random.default_rng(15)
    S = rng.standard_normal((50, 16))
    shift = rng.normal(0, 10, (50, 1))
    for N in NS:
        g0 = bt.expected_bon(S, S, N) - bt.expected_bon(S, S, 1)
        g1 = bt.expected_bon(S + shift, S + shift, N) - bt.expected_bon(S + shift, S + shift, 1)
        assert np.allclose(g0, g1, atol=1e-9)


# ---------------- T14-T17: proxy vs true quality ----------------
def test_T15_gaussian_proxy_transfer_and_winners_curse():
    rng = np.random.default_rng(21)
    n = 300_000
    for sq, se in ((1.0, 1.0), (2.0, 0.5), (0.5, 2.0)):
        q = sq * rng.standard_normal((n, 16))
        r = q + se * rng.standard_normal((n, 16))
        rho = sq / math.hypot(sq, se)
        sel_q = bt.mc_bon_selected(r, q, NS)
        sel_r = bt.mc_bon_selected(r, r, NS)
        for N in NS:
            _close(sel_q[N].mean(), sel_q[N].std(ddof=1) / math.sqrt(n), bt.proxy_gauss_gain(N, rho, sq))
            d = sel_r[N] - sel_q[N]
            _close(d.mean(), d.std(ddof=1) / math.sqrt(n), bt.winners_curse_additive(N, sq, se))
            sr = math.hypot(sq, se)
            zd = sel_r[N] / sr - sel_q[N] / sq
            _close(zd.mean(), zd.std(ddof=1) / math.sqrt(n), bt.winners_curse_std(N, rho))


def test_T14_regression_identity_and_nonmonotone_example():
    # r ~ N(0,1), q = m(r) + eps with m(r) = r - 0.5 r^2  =>  E[q_sel] = e(N) - 0.5 E[Z_(N)^2]
    rng = np.random.default_rng(22)
    n = 400_000
    r = rng.standard_normal((n, 16))
    q = r - 0.5 * r ** 2 + rng.standard_normal((n, 16))
    sel = bt.mc_bon_selected(r, q, NS)
    pred = {N: (bt.gauss_e(N) - 0.5 * (bt.gauss_max_moment(N, 2) if N > 1 else 1.0)) for N in NS}
    for N in NS:
        _close(sel[N].mean(), sel[N].std(ddof=1) / math.sqrt(n), pred[N])
    assert pred[4] > pred[2] and pred[4] > pred[16]        # rises then falls: m is non-monotone


def test_T16_t_noise_regression_redescends_and_matches_mc():
    t3 = stats.t(3)
    m = bt.regression_fn_additive(np.array([0.0, 1.0, 3.0, 10.0, 100.0]), t3)
    assert abs(m[0]) < 1e-12 and m[2] > m[1] > 0 and m[2] > m[3] > m[4] > 0 and m[4] < 0.05
    # MC conditional mean in a bin |r - r0| < h, compared with the exact bin average
    # E[q | bin] = int_bin g(r) dr / int_bin f_R(r) dr  (g = m f_R), so a wide bin causes no bias.
    rng = np.random.default_rng(23)
    q = rng.standard_normal(20_000_000)
    r = q + rng.standard_t(3, q.size)
    x, w = np.polynomial.hermite_e.hermegauss(120)
    w = w / math.sqrt(2 * math.pi)
    for r0 in (1.0, 3.0, 8.0):
        h = 0.25
        grid = np.linspace(r0 - h, r0 + h, 2001)
        dens = t3.pdf(grid[:, None] - x[None, :]) * w[None, :]
        target = float((dens * x).sum(1).sum() / dens.sum(1).sum())
        qq = q[np.abs(r - r0) < h]
        _close(qq.mean(), qq.std(ddof=1) / math.sqrt(qq.size), target)
    assert np.isfinite(bt.regression_fn_additive(np.array([40.0, 400.0]), stats.norm(0, 0.5))).all()


def test_T16_quadrature_matches_mc_and_peak_then_decline():
    rng = np.random.default_rng(24)
    noise = stats.t(2)
    Ns = (1, 2, 4, 8, 16, 64, 256)
    exact = bt.true_gain_additive(Ns, noise)
    n = 40_000
    q = rng.standard_normal((n, 256))
    r = q + rng.standard_t(2, (n, 256))
    sel = bt.mc_bon_selected(r, q, Ns)
    for N, ex in zip(Ns, exact):
        _close(sel[N].mean(), sel[N].std(ddof=1) / math.sqrt(n), ex)
    assert exact[1] > 0 and exact.argmax() not in (0, len(Ns) - 1) and exact[-1] < exact.max()
    assert (exact[1:] > 0).all()   # G(N) > 0 for every N >= 2 (association argument, THEORY T16)


def test_T16_gaussian_noise_never_declines():
    g = bt.true_gain_additive(range(1, 513), stats.norm(0, 2.0))
    assert (np.diff(g) > 0).all()
    assert np.allclose(g[[0, 1, 3, 7, 15]], [bt.proxy_gauss_gain(N, 1 / math.hypot(1, 2)) for N in NS], atol=1e-6)


def test_T17_gain_depends_only_on_within_prompt_sd():
    rng = np.random.default_rng(25)
    P, M = 60_000, 16
    sig = rng.lognormal(-1.0, 0.5, (P, 1))
    W = sig * rng.standard_normal((P, M))
    for tau in (0.0, 5.0):
        X = rng.normal(0, tau, (P, 1)) + W if tau else W
        for N in (2, 4, 16):
            gain = bt.expected_bon(X, X, N) - bt.expected_bon(X, X, 1)
            _close(gain.mean(), gain.std(ddof=1) / math.sqrt(P), bt.gauss_e(N) * float(np.exp(-1.0 + 0.125)))


def test_T18_c4():
    rng = np.random.default_rng(26)
    for n in (4, 16, 32):
        s = rng.standard_normal((200_000, n)).std(1, ddof=1)
        _close(s.mean(), s.std(ddof=1) / math.sqrt(len(s)), bt.c4(n))


def test_T19_cornish_fisher_accuracy_in_stated_range():
    # Claim T19 (numerical, on these test laws only): |CF approx - exact standardised E[max]| <= 0.02
    # for N <= 16 on skewed laws with |g1| <= 1, g2 <= 1.5 and on t20 (g2 = 0.375) ...
    for d in (stats.skewnorm(-2.0), stats.skewnorm(2.0), stats.skewnorm(-4.0), stats.gamma(16),
              stats.gamma(4), stats.t(20)):
        mu, sd = float(d.mean()), float(d.std())
        g1, g2 = (float(x) for x in d.stats(moments="sk"))
        assert abs(g1) <= 1.0 + 1e-9 and g2 <= 1.5 + 1e-9
        for N in (2, 4, 8, 16):
            exact = (bt.dist_max_moment(d, N) - mu) / sd
            assert abs(bt.cornish_fisher_cN(N, g1, g2) - exact) <= 0.02, (d.dist.name, N)
    # ... but it over-corrects symmetric heavy tails: error > 0.1 at N = 16 for t6 (g2 = 3).
    d = stats.t(6)
    exact = (bt.dist_max_moment(d, 16) - 0.0) / float(d.std())
    assert bt.cornish_fisher_cN(16, 0.0, 3.0) - exact > 0.1


def test_T20_bon_kl():
    rng = np.random.default_rng(27)
    n = 1_000_000
    for N in (2, 4, 8, 16):
        u = stats.norm.cdf(rng.standard_normal((n, N)).max(1))
        lr = math.log(N) + (N - 1) * np.log(u)   # log density ratio of BoN vs base at the winner
        _close(lr.mean(), lr.std(ddof=1) / math.sqrt(n), bt.bon_kl(N))


def test_T21_breakeven():
    C, g, crm = 10_000.0, 2.0, 0.3
    for N in (2, 4, 16):
        K = bt.breakeven_K(C, N, g, crm)
        assert abs(bt.bon_cost_per_output(N, g, crm) - bt.rl_cost_per_output(C, K, g)) < 1e-9
        assert bt.rl_cost_per_output(C, 2 * K, g) < bt.bon_cost_per_output(N, g, crm)
        assert bt.rl_cost_per_output(C, 0.5 * K, g) > bt.bon_cost_per_output(N, g, crm)
    assert bt.breakeven_K(C, 1, g, 0.0) == math.inf     # BoN-1 = base policy: never beaten on cost


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("PASS", name)
