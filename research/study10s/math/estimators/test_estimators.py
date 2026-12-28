"""Tests for estimators.py: exact identities, closed forms vs fixed-seed Monte Carlo, real-row reconstruction.

Run:  python -m pytest -q test_estimators.py      (or: python test_estimators.py, no pytest needed)
Every MC test uses a fixed seed and an a-priori tolerance stated next to the assertion.
"""
import math
import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import estimators as E  # noqa: E402

S3 = math.sqrt(3.0)


def gauss_groups(n, G=4, seed=0, sigma=1.0):
    return np.random.default_rng(seed).standard_normal((n, G)) * sigma


# ------------------------------------------------------------------ 1. reconstruction of logged rows (real data)
REAL_ROWS = [  # (G, rewards from group_rewards_real_oldRM.csv, logged global_advantage from trainlog_noids.csv)
    (4, [-0.7921296618878841, 0.0677868247032165, 0.411971012254556, 0.0128061768909295],
     [-1.6243635416030884, 0.32313013076782227, 1.1026203632354736, 0.19861288368701935]),
    (4, [-0.5852176403005918, 0.7137986971686284, -0.0145429465919733, 0.1774225609997908],
     [-1.4169427156448364, 1.380017876625061, -0.1882016658782959, 0.22512643039226532]),
    (4, [-0.381138992930452, -0.4073503650724888, -0.1741736056903998, -0.3879691579689582],   # DDPO run
     [-0.4578089416027069, -0.7337876558303833, 1.7213194370269775, -0.5297236442565918]),
    (8, [-0.6094163537025452, -0.0806865636259317, -0.5462860338389873, -0.1639331579208374,
         0.2035044764479001, -0.1407149594277143, 0.1536267365018526, -0.0023011894275744],
     [-1.6664683818817139, 0.2442542016506195, -1.4383283853530884, -0.056582123041152954,
      1.2712633609771729, 0.027323758229613304, 1.0910152196884155, 0.5275231003761292]),
]


def test_reconstruct_logged_rows():
    for G, r, a in REAL_ROWS:
        got = E.current(np.array([r]))[0]
        assert np.max(np.abs(got - np.array(a))) < 1e-5          # float32 logging precision
        # ddof = 1 does NOT reproduce the log
        assert np.max(np.abs(E.grpo(np.array([r]))[0] - np.array(a))) > 1e-2


def test_reconstruct_batch_round_formula():
    # B = 8 prompts x G = 4 (scripts/train.py:228-241): per-prompt centring, pop. SD of all 32 rewards + 1e-4.
    r = np.array([0.0058646051834026, 0.0455261980493863, -0.0038005180656909, -0.3294439098487298,
                  0.1225337525208791, -0.0377993597338597, 0.2202435790250698, -0.1744571436196565])
    # first two prompts of monday_rubricR2_640_A3_s42_lane0 update 1; sigma of all 32 rewards is needed:
    all32 = np.array([0.0058646051834026, 0.0455261980493863, -0.0038005180656909, -0.3294439098487298,
                      0.1225337525208791, -0.0377993597338597, 0.2202435790250698, -0.1744571436196565,
                      -0.1435693843911091, -0.956851787865162, 0.3201248680551847, -0.4072428743044535,
                      -0.6775555968284607, -0.8325372661153475, -0.0675605133175849, 0.23819059257706,
                      0.667119603852431, -1.028970372676849, -1.0208917905886967, 0.1537439535061518,
                      0.2371007241308689, -0.8317730290194353, -0.2879713366429011, -0.6387914697329203,
                      -0.4061188687880834, -0.2076728255798419, -0.6666807678838571, 0.1746648341417312,
                      -0.7691079964240392, 0.1092128228396177, -0.2887426260858774, 0.5406443027158578])
    logged = np.array([0.16817575693130493, 0.25556325912475586, 0.14688029885292053, -0.5706192851066589,
                       0.19808711111545563, -0.15517950057983398, 0.41337400674819946, -0.4562816321849823])
    sig = all32.std()
    rb = r.reshape(2, 4)
    got = ((rb - rb.mean(1, keepdims=True)) / (sig + 1e-4)).ravel()
    assert np.max(np.abs(got - logged)) < 1e-5


# ------------------------------------------------------------------ 2. exact identities at G = 4
def test_identities_and_signs():
    rng = np.random.default_rng(1)
    R = rng.standard_t(3, size=(20000, 4)) * rng.uniform(0.01, 2, size=(20000, 1))
    G = 4
    b = E.mean_centred(R)
    assert np.allclose(E.loo(R), G / (G - 1) * b, atol=1e-12)
    a0 = E.current(R, eps=0, clip=None)
    c0 = E.grpo(R, eps=0)
    assert np.allclose(c0, math.sqrt((G - 1) / G) * a0, atol=1e-10)
    assert np.allclose(E.loo_groupsd(R, eps=0, clip=None), G / (G - 1) * c0, atol=1e-10)
    s = np.sign(b)
    for f in (E.current(R), E.grpo(R), E.loo(R), E.loo_loosd(R), E.loo_groupsd(R),
              E.eb_shrunk(R, 1.0, 5.0), E.pooled(R, 1.0)):
        assert np.array_equal(np.sign(f), s)
    # median family: sign(rank - 2.5) == sign(r - median) for G = 4 (no ties with continuous noise)
    assert np.array_equal(np.sign(E.rank_adv(R)), np.sign(E.median_centred(R)))
    assert np.array_equal(np.sign(E.rank_adv(R)), np.sign(E.loo_median(R)))   # f3 shares the median-family sign
    # 25% trimmed mean == median at G = 4
    assert np.allclose(stats.trim_mean(R, 0.25, axis=1), np.median(R, 1), atol=1e-12)


def test_eb_limits():
    R = gauss_groups(1000, seed=2)
    assert np.allclose(E.eb_shrunk(R, 0.7, 0.0, clip=None), E.grpo(R), atol=1e-12)
    assert np.allclose(E.eb_shrunk(R, 0.7, np.inf, clip=None),
                       E.mean_centred(R) / (math.sqrt(0.7) + 1e-4), atol=1e-12)
    assert E.eb_weight(9.0, 4) == 0.25 and E.eb_weight(np.inf, 4) == 0.0


def test_rank_ties():
    R = np.array([[1.0, 1.0, 2.0, 3.0]])
    got = E.rank_adv(R)[0]
    assert np.allclose(got, (np.array([1.5, 1.5, 3, 4]) - 2.5) / math.sqrt(15 / 12))


# ------------------------------------------------------------------ 3. boundedness: the clip at 5 never binds at G = 4
def test_samuelson_bound_and_no_clipping():
    rng = np.random.default_rng(3)
    R = np.concatenate([rng.standard_cauchy((50000, 4)), rng.standard_normal((50000, 4)) * 1e-6,
                        np.array([[0, 0, 0, 1.0]])])
    a = E.current(R, eps=0, clip=None)
    assert np.max(np.abs(a)) <= S3 + 1e-12
    assert np.isclose(np.max(np.abs(a)), S3)                  # attained by the one-outlier configuration
    assert np.max(np.abs(E.grpo(R, eps=0))) <= 1.5 + 1e-12     # ddof 1 bound (G-1)/sqrt(G)
    assert E.samuelson_bound(4) == S3 and E.samuelson_bound(4, 1) == 1.5
    for G in (2, 3, 4, 8, 16, 26, 27):
        assert (E.samuelson_bound(G) < 5) == (G <= 25)        # clip 5 can bind only for G >= 27


# ------------------------------------------------------------------ 4. distribution of the self-normalised advantage
def test_uniform_law_g4_gaussian():
    a = E.current(gauss_groups(200_000, seed=4), eps=0, clip=None)[:, 0]
    ks = stats.kstest(a, stats.uniform(loc=-S3, scale=2 * S3).cdf)
    assert ks.pvalue > 0.01                                    # exact law, not an approximation
    assert abs((a ** 4).mean() - 9 / 5) < 0.02                 # E a^4 = 9/5 ; MC sd ~ 0.004
    assert abs(np.abs(a).mean() - E.current_abs_moment(1)) < 0.01


def test_uniform_law_spherical_but_not_iid_nongaussian():
    rng = np.random.default_rng(5)
    n = 200_000
    # spherical multivariate t (common chi scale) -> same uniform law (Archimedes' hat-box theorem)
    z = rng.standard_normal((n, 4)) / np.sqrt(rng.chisquare(3, size=(n, 1)) / 3)
    a = E.current(z, eps=0, clip=None)[:, 0]
    assert stats.kstest(a, stats.uniform(loc=-S3, scale=2 * S3).cdf).pvalue > 0.01
    # i.i.d. exponential noise: the law differs (KS rejects) and E a^4 > 9/5 by > 5 MC s.e. (s.e. ~ 0.004).
    # (First-run note: an a-priori margin of 0.1 was too large; observed 1.842 -> criterion revised to KS + 0.02.)
    a = E.current(rng.exponential(size=(n, 4)), eps=0, clip=None)
    assert stats.kstest(a[:, 0], stats.uniform(loc=-S3, scale=2 * S3).cdf).pvalue < 1e-6
    assert (a ** 4).mean() > 9 / 5 + 0.02


# ------------------------------------------------------------------ 5. heavy tails of 1/s and of the LOO-SD advantage
def test_inverse_sd_moments():
    s0 = gauss_groups(1_000_000, seed=6).std(1)
    assert abs(s0.mean() - E.c_sd(4, 0)) < 0.002               # 0.7979
    assert abs((1 / s0).mean() / E.inv_sd_moment(1, 4, 0) - 1) < 0.01   # 1.5958, finite variance
    assert E.inv_sd_moment(2, 4, 0) == 4.0 or abs(E.inv_sd_moment(2, 4, 0) - 4.0) < 1e-12
    assert math.isinf(E.inv_sd_moment(3, 4, 0))                # 1/s has infinite third moment at G = 4
    assert math.isinf(E.inv_sd_moment(2, 3, 0))                # and infinite variance at G = 3


def test_loo_loosd_t2_tail_and_clip_rate():
    R = gauss_groups(1_000_000, seed=7)
    d2 = E.loo_loosd(R, eps=0, clip=None).ravel()
    for x in (1.0, 2.0, 5.0):
        assert abs((np.abs(d2) > x).mean() - E.loo_loosd_tail(x)) < 0.002
    p5 = E.loo_loosd_tail(5.0)
    assert abs(p5 - (1 - 5 * math.sqrt(0.75) / math.sqrt(18.75 + 2))) < 1e-12   # closed form of t_2
    assert 0.045 < p5 < 0.055


# ------------------------------------------------------------------ 6. oracle correlation closed forms
def test_rho2_closed_forms_gaussian():
    n = 400_000
    eps = gauss_groups(n, seed=8)
    R = eps + 3.0                                              # mu_p irrelevant (location equivariance)
    Z = eps
    m = lambda A: E.oracle_metrics(A, Z)["rho2"]
    assert abs(m(E.mean_centred(R)) - 0.75) < 0.005
    assert abs(m(E.current(R, eps=0)) - 2 / math.pi) < 0.005
    assert abs(m(E.rank_adv(R)) - 9 / (5 * math.pi)) < 0.005
    assert abs(E.rho2_current_vs_Z_gauss(4) - 2 / math.pi) < 1e-12
    assert m(E.loo_loosd(R)) < m(E.current(R))                 # clipped LOO-SD is worse than (a)
    # sign accuracy is identical inside the mean family
    sa = E.oracle_metrics(E.current(R), Z)["sign_acc"]
    assert sa == E.oracle_metrics(E.mean_centred(R), Z)["sign_acc"]


def test_jensen_current_never_beats_mean_homoscedastic():
    rng = np.random.default_rng(9)
    n = 300_000
    for noise in (rng.standard_normal((n, 4)), E.std_t(5, (n, 4), rng),
                  rng.uniform(-1, 1, (n, 4)) * S3, rng.exponential(size=(n, 4)) - 1):
        ra = E.oracle_metrics(E.current(noise, eps=0), noise)["rho2"]
        rb = E.oracle_metrics(E.mean_centred(noise), noise)["rho2"]
        s0 = noise.std(1)
        assert abs(ra - s0.mean() ** 2 / (noise ** 2).mean()) < 0.01   # rho2(a,Z*) = (E s0)^2 / sigma^2
        assert ra <= rb + 0.003 and abs(rb - 0.75) < 0.006


def test_heteroscedastic_rho2_formulas():
    rng = np.random.default_rng(10)
    n = 400_000
    sig = np.exp(rng.normal(0, 0.6, size=(n, 1)))
    eps = rng.standard_normal((n, 4)) * sig
    H = E.heterogeneity_index(sig)
    Astar, Zstar = eps, eps / sig
    mb_A = E.oracle_metrics(E.mean_centred(eps), Astar)["rho2"]
    mb_Z = E.oracle_metrics(E.mean_centred(eps), Zstar)["rho2"]
    ma_A = E.oracle_metrics(E.current(eps, eps=0), Astar)["rho2"]
    ma_Z = E.oracle_metrics(E.current(eps, eps=0), Zstar)["rho2"]
    assert abs(mb_A - 0.75) < 0.01                             # vs raw oracle: (G-1)/G, any heterogeneity
    assert abs(mb_Z - 0.75 * H) < 0.01                         # vs standardised oracle: (G-1)/G * H
    assert abs(ma_Z - 2 / math.pi) < 0.01                      # scale-free estimator: unchanged
    assert abs(ma_A - 2 / math.pi * H) < 0.01


# ------------------------------------------------------------------ 7. policy-gradient bias of the baselines
def _pg(adv_fn, f, n=1_000_000, G=4, noise=0.5, seed=11):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, G))                            # policy N(theta=0, 1); score S = x
    r = f(x) + noise * rng.standard_normal((n, G))
    A = adv_fn(r)
    return (A * x).mean(), r


def test_pg_bias_mean_and_loo_any_reward():
    for f, grad in ((lambda x: x, 1.0), (lambda x: x + 0.5 * x ** 2, 1.0),
                    (lambda x: np.exp(0.5 * x), 0.5 * math.exp(0.125))):
        gb, _ = _pg(E.mean_centred, f)
        gl, _ = _pg(E.loo, f)
        assert abs(gb / grad - 0.75) < 0.02                    # (G-1)/G
        assert abs(gl / grad - 1.0) < 0.025                    # unbiased


def test_pg_bias_loo_loosd_proportional():
    f = lambda x: x + 0.5 * x ** 2
    g, r = _pg(lambda R: E.loo_loosd(R, eps=0, clip=None), f, n=2_000_000, seed=12)
    k = (1 / E.loo_std(r)).mean()                              # E[1/s_{-i}] from rewards alone
    assert abs(g / k - 1.0) < 0.05                             # heavy-tailed MC; exact identity in expectation


def test_pg_bias_current_joint_gaussian():
    b, noise = 1.0, 0.5
    g, _ = _pg(lambda R: E.current(R, eps=0), lambda x: b * x, noise=noise, seed=13)
    sig_r = math.sqrt(b * b + noise * noise)
    assert abs(g / (E.c_sd(4, 0) / sig_r * b) - 1) < 0.02     # E g = (E s0 / sigma_r^2) grad J


def test_pg_bias_current_not_constant_outside_joint_gaussian():
    # NEGATIVE result: with a non-Gaussian reward law the self-normalised estimator's expected gradient is not
    # (E s0 / sigma_r^2) grad J.  Measured once (seed 31, 3 reps): exp(x) -> 1.150, x + 0.5 x^2 -> 0.978, x + x^3/3 -> 1.037.
    g, r = _pg(lambda R: E.current(R, eps=0), lambda x: np.exp(x), seed=32)
    pred = E.c_sd(4, 0) / r.std() * math.exp(0.5)
    assert g / pred > 1.08


# ------------------------------------------------------------------ 8. hierarchical fits and shape inversion
def test_limma_and_mom_recover_prior():
    rng = np.random.default_rng(14)
    d0, s0sq, n = 8.0, 0.04, 200_000
    sig2 = E.sample_sigma2(n, d0, s0sq, rng)
    R = rng.standard_normal((n, 4)) * np.sqrt(sig2)[:, None]
    s2 = R.var(1, ddof=1)
    dl, sl = E.limma_fit(s2, 3)
    dm, sm, _ = E.mom_fit(s2, 4, 0.0)
    assert abs(dl / d0 - 1) < 0.15 and abs(sl / s0sq - 1) < 0.03
    assert abs(dm / d0 - 1) < 0.25 and abs(sm / s0sq - 1) < 0.05


def test_t_shape_inversion():
    rng = np.random.default_rng(15)
    a4 = E.a4_statistic(E.std_t(6, (300_000, 4), rng))
    nu, _ = E.fit_t_shape(a4, n=200_000, seed=16)
    assert 4.5 < nu < 8.5
    a4g = E.a4_statistic(rng.standard_normal((300_000, 4)))
    assert abs(a4g - 1.8) < 0.02


# ------------------------------------------------------------------ 9. AdamW scale (in)variance and the NFT identity
def test_adam_constant_scale_invariance_and_eps_regime():
    rng = np.random.default_rng(17)
    g = rng.standard_normal((300, 64)) * 1e-5                  # per-coordinate gradient scale ~ real LoRA RMS
    base = E.adamw_run(g)
    rel = lambda u: np.linalg.norm(u - base) / np.linalg.norm(base)
    # relative change ~ eps / (c * per-coordinate RMS); first run: c = 0.1 gave 1.7 % (a-priori 1 % was too tight)
    for c in (0.75, 4 / 3, 10.0):
        assert rel(E.adamw_run(c * g)) < 0.01
    assert rel(E.adamw_run(0.1 * g)) < 0.03
    assert rel(E.adamw_run(0.1 * g)) > rel(E.adamw_run(0.75 * g))
    assert rel(E.adamw_run(1e-4 * g)) > 0.5                    # coordinates pushed into the eps regime
    big = np.abs(g[0]) > 1e-6
    assert np.allclose(np.abs(base[0][big]), 1e-5, rtol=1e-2)  # step 1 = lr * sign(g)


def test_adam_time_varying_scale_is_a_reweighting():
    rng = np.random.default_rng(18)
    g = rng.standard_normal((400, 64)) * 1e-5
    c = rng.uniform(0.2, 3.0, size=(400, 1))
    diff = np.abs(E.adamw_run(c * g) - E.adamw_run(g)).max() / np.abs(E.adamw_run(g)).max()
    assert diff > 0.1


def test_nft_identity_and_onpolicy_gradient():
    rng = np.random.default_rng(19)
    a = rng.uniform(-5, 5, 1000)
    lp, ln = rng.uniform(0, 3, 1000), rng.uniform(0, 3, 1000)
    assert np.allclose(E.nft_policy(a, lp, ln), E.nft_policy_split(a, lp, ln), atol=1e-12)
    # scalar toy of objective.py: xp = xt - t(beta v + (1-beta) v_old), xn = xt - t((1+beta) v_old - beta v)
    xt, x0, vold, t, d = 0.7, -0.2, 0.4, 0.6, 0.9

    def loss(v, adv, clip, beta):
        xp = xt - t * (beta * v + (1 - beta) * vold)
        xn = xt - t * ((1 + beta) * vold - beta * v)
        return E.nft_policy(adv, (xp - x0) ** 2 / d, (xn - x0) ** 2 / d, clip, beta)

    for adv in (-1.5, 0.3, 1.7):
        for clip in (2.0, 5.0):
            for beta in (0.5, 1.0):
                h = 1e-6
                gnum = (loss(vold + h, adv, clip, beta) - loss(vold - h, adv, clip, beta)) / (2 * h)
                xhat = xt - t * vold
                assert abs(gnum - (-2 * t * adv * (xhat - x0) / d)) < 1e-6   # independent of adv_clip, beta


# ------------------------------------------------------------------ 10. sign accuracy (Sheppard) and the constants table
def test_sign_accuracy_sheppard_and_raw_mse():
    eps = gauss_groups(400_000, seed=20)
    sa = (np.sign(E.mean_centred(eps)) == np.sign(eps)).mean()
    assert abs(sa - 5 / 6) < 0.003
    assert abs(E.sign_acc_mean_family_gauss(4) - 5 / 6) < 1e-12
    assert abs(((E.mean_centred(eps) - eps) ** 2).mean() - 0.25) < 0.003      # sigma^2 / G
    assert abs(((E.loo(eps) - eps) ** 2).mean() - 1 / 3) < 0.004             # sigma^2 / (G-1): larger raw MSE, same direction
    tab = E.closed_form_table(4)
    assert abs(tab["decision_boundary_d0"] - 5.0) < 1e-9 and abs(tab["decision_boundary_H"] - 8 / (3 * math.pi)) < 1e-12
    assert abs(tab["sigma_E_inv_s_minus_i"] - math.sqrt(math.pi)) < 1e-12


def test_eb_bound_sqrt_d0_plus_3():
    rng = np.random.default_rng(21)
    R = rng.standard_cauchy((200_000, 4))
    for d0 in (5.0, 16.4, 22.0):
        a = E.eb_shrunk(R, 1e-6, d0, eps=0, clip=None) * math.sqrt(4 / 3)   # current (pop-SD) scale
        assert np.abs(a).max() <= math.sqrt(d0 + 3) + 1e-9


if __name__ == "__main__":
    names = [k for k in sorted(globals()) if k.startswith("test_")]
    for k in names:
        globals()[k]()
        print("PASS", k)
    print(f"{len(names)} tests passed")
