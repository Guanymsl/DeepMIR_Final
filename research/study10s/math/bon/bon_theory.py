"""Closed forms for the Best-of-N (BoN) theory package (THEORY_BON.md).

Every function here is referenced by a claim id in THEORY_BON.md and checked against Monte Carlo
or exact enumeration in test_bon_theory.py.  The finite-pool nested estimator itself is NOT
re-implemented: it is imported from ../../code/bon10.py (bon_weights, expected_bon, boot_ci).

Conventions
- e(N) = E[Z_(N)] = expected maximum of N iid standard normals (real N >= 1 allowed).
- "pool" = M iid candidates for one prompt; selector score s, evaluated metric v.
"""
import math
import sys
from pathlib import Path

import numpy as np
from scipy import integrate, optimize, special, stats

_CODE = Path(__file__).resolve().parents[2] / "code"
if str(_CODE) not in sys.path:
    sys.path.insert(0, str(_CODE))
from bon10 import bon_weights, expected_bon, boot_ci  # noqa: E402,F401  (re-exported, reused)

LN4PI = math.log(4 * math.pi)
EULER_GAMMA = float(np.euler_gamma)


# ----------------------------------------------------------------------------------------------
# T1-T8: order statistics of iid draws
# ----------------------------------------------------------------------------------------------
def gauss_max_moment(N, k=1):
    """E[Z_(N)^k] for the max of N iid N(0,1); N real >= 1.  Density of the max: N Phi^{N-1} phi."""
    N = float(N)

    def f(x):
        return x ** k * math.exp(math.log(N) + (N - 1.0) * special.log_ndtr(x) - 0.5 * x * x) / math.sqrt(2 * math.pi)

    mode = math.sqrt(2 * math.log(N)) if N > 1 else 0.0
    val, _ = integrate.quad(f, -14.0, 14.0, points=[mode - 1.0, mode, mode + 1.0], limit=400,
                            epsabs=1e-13, epsrel=1e-12)
    return val


def gauss_e(N):
    """e(N) = E[max of N iid N(0,1)]."""
    return 0.0 if N == 1 else gauss_max_moment(N, 1)


def gauss_max_var(N):
    return gauss_max_moment(N, 2) - gauss_e(N) ** 2


def e_inverse(target, nmax=1e9):
    """Continuous N >= 1 with e(N) = target (e is strictly increasing in real N)."""
    if target <= 0:
        return 1.0
    return optimize.brentq(lambda n: gauss_e(n) - target, 1.0, nmax, xtol=1e-10, rtol=1e-12)


def dist_max_moment(dist, N, k=1):
    """E[X_(N)^k] for N iid draws of a frozen scipy distribution, via the quantile form
    E[X_(N)^k] = int_0^1 Q(u)^k N u^{N-1} du."""
    val, _ = integrate.quad(lambda u: dist.ppf(u) ** k * N * u ** (N - 1), 0.0, 1.0, limit=400,
                            epsabs=1e-11, epsrel=1e-10)
    return val


def dist_increment(dist, N, lo=-np.inf, hi=np.inf):
    """E[X_(N+1)] - E[X_(N)] = int F(x)^N (1 - F(x)) dx  (claim T5)."""
    val, _ = integrate.quad(lambda x: dist.cdf(x) ** N * dist.sf(x), lo, hi, limit=400)
    return val


def asym_sqrt2lnN(N):
    """Leading-order asymptote sigma*sqrt(2 ln N)."""
    return math.sqrt(2 * math.log(N))


def asym_gumbel(N):
    """a_N + gamma*b_N with the classical normal-max normalising constants (claim T7)."""
    L = math.sqrt(2 * math.log(N))
    return L - (math.log(math.log(N)) + LN4PI - 2 * EULER_GAMMA) / (2 * L)


def blom(N, alpha=0.375):
    """Blom (1958) approximation E[Z_(N)] ~ Phi^{-1}((N - alpha)/(N - 2 alpha + 1))."""
    return float(stats.norm.ppf((N - alpha) / (N - 2 * alpha + 1)))


def subgauss_bound(N, sigma=1.0):
    """E[max_N] - mu <= sigma sqrt(2 ln N) for sigma-sub-Gaussian (dependence allowed) (claim T6)."""
    return sigma * math.sqrt(2 * math.log(N))


def hartley_david_bound(N, sigma=1.0):
    """Distribution-free sharp bound E[max_N] - mu <= sigma (N-1)/sqrt(2N-1) (claim T8)."""
    return sigma * (N - 1) / math.sqrt(2 * N - 1)


def hartley_david_extremal_quantile(N):
    """Quantile function of the (mean 0, var 1) distribution that attains the T8 bound."""
    D = (N - 1) / math.sqrt(2 * N - 1)
    return lambda u: (N * np.asarray(u) ** (N - 1) - 1.0) / D


def emp_max_with_replacement(values, N):
    """E[max of N iid draws from the empirical distribution of `values`] (claim T2b)."""
    v = np.sort(np.asarray(values, float))
    M = len(v)
    i = np.arange(1, M + 1)
    return float((v * ((i / M) ** N - ((i - 1) / M) ** N)).sum())


def emp_max_without_replacement(values, N):
    """E[max of a uniformly random N-subset] = sum_r w_r v_(r), w from bon10.bon_weights (T9)."""
    v = np.sort(np.asarray(values, float))[::-1]
    return float((v * bon_weights(len(v), N)).sum())


def c4(n):
    """E[s] = c4(n) sigma for the ddof=1 sample SD of n iid normals (claim T18)."""
    return math.sqrt(2.0 / (n - 1)) * math.exp(special.gammaln(n / 2) - special.gammaln((n - 1) / 2))


def cornish_fisher_cN(N, g1, g2):
    """Approximate E[standardised max of N] for skewness g1 / excess kurtosis g2 by averaging the
    3rd-order Cornish-Fisher quantile map over Z_(N) (claim T19; an approximation, not exact)."""
    e = gauss_e(N)
    m2 = gauss_max_moment(N, 2) if N > 1 else 1.0
    m3 = gauss_max_moment(N, 3) if N > 1 else 0.0
    return e + g1 / 6 * (m2 - 1) + g2 / 24 * (m3 - 3 * e) - g1 ** 2 / 36 * (2 * m3 - 5 * e)


# ----------------------------------------------------------------------------------------------
# T9-T13: finite-pool nested estimator
# ----------------------------------------------------------------------------------------------
def rank_tail_prob(M, N, r):
    """P(selected rank >= r) for a random N-subset of M (rank 0 = best) = C(M-r, N)/C(M, N)."""
    return math.comb(M - r, N) / math.comb(M, N)


def hoeffding_var(M, N, zeta):
    """Var of the degree-N U-statistic over a pool of M iid draws (Hoeffding 1948) (claim T11).
    zeta[c] = Cov(h(S1), h(S2)) for |S1 & S2| = c, c = 0..N (zeta[0] = 0 for iid)."""
    tot = 0.0
    for c in range(1, N + 1):
        if N - c <= M - N:
            tot += math.comb(N, c) * math.comb(M - N, N - c) * zeta[c]
    return tot / math.comb(M, N)


def zeta_mc(N, c, sampler, n, rng):
    """MC estimate of zeta_c: kernel h = metric of the selector-argmax of an N-set.
    sampler(rng, shape) -> (s, v) arrays of shape `shape`."""
    s, v = sampler(rng, (n, 2 * N - c))
    i1 = np.argmax(s[:, :N], 1)
    i2 = (N - c) + np.argmax(s[:, N - c:], 1)
    h1 = v[np.arange(n), i1]
    h2 = v[np.arange(n), i2]
    return float(np.cov(h1, h2)[0, 1])


# ----------------------------------------------------------------------------------------------
# T14-T17: proxy (selector) vs true quality
# ----------------------------------------------------------------------------------------------
def proxy_gauss_gain(N, rho, sigma_q=1.0):
    """E[q_sel] - mu_q = rho sigma_q e(N) for bivariate normal (q, r), selection on r (T15)."""
    return rho * sigma_q * gauss_e(N)


def winners_curse_additive(N, sigma_q, sigma_e):
    """Additive r = q + e, independent Gaussians: E[r_sel - q_sel] = sigma_e^2/sigma_r e(N) (T15)."""
    return sigma_e ** 2 / math.hypot(sigma_q, sigma_e) * gauss_e(N)


def winners_curse_std(N, rho):
    """Standardised winner's curse: E[z_r,sel] - E[z_q,sel] = (1 - rho) e(N) (T15)."""
    return (1.0 - rho) * gauss_e(N)


def bon_kl(N):
    """KL(BoN || base) when the selector score has a continuous distribution: log N - (N-1)/N (T20)."""
    return math.log(N) - (N - 1) / N


_GH_X, _GH_W = np.polynomial.hermite_e.hermegauss(120)
_GH_W = _GH_W / math.sqrt(2 * math.pi)  # weights for E over N(0,1)


def regression_fn_additive(r, noise, sigma_q=1.0):
    """m(r) = E[q | q + e = r] for q ~ N(0, sigma_q^2) independent of e ~ `noise` (frozen scipy)."""
    r = np.atleast_1d(np.asarray(r, float))[:, None]
    q = sigma_q * _GH_X[None, :]
    lw = np.log(_GH_W)[None, :] + noise.logpdf(r - q)   # log-space: no 0/0 in far Gaussian tails
    w = np.exp(lw - lw.max(1, keepdims=True))
    return (w * q).sum(1) / w.sum(1)


def true_gain_additive(Ns, noise, sigma_q=1.0, T=12.0, n_grid=200001, scale=None):
    """E[q_sel(N)] - mu_q for r = q + e, q ~ N(0, sigma_q^2), e ~ noise, selection on r (T16).
    Uses E[q_sel] = int g(r) N F_R(r)^{N-1} dr with g(r) = int q phi(q) f_e(r - q) dq, on a sinh grid."""
    if scale is None:
        scale = float(noise.std()) if np.isfinite(noise.std()) else float(noise.ppf(0.75) - noise.ppf(0.25))
        scale = max(scale, sigma_q)
    t = np.linspace(-T, T, n_grid)
    r = scale * np.sinh(t)
    dr = scale * np.cosh(t) * (t[1] - t[0])
    q = sigma_q * _GH_X
    g = np.zeros_like(r)
    FR = np.zeros_like(r)
    for x, w in zip(q, _GH_W):
        g += w * x * noise.pdf(r - x)
        FR += w * noise.cdf(r - x)
    FR = np.clip(FR, 1e-300, 1.0)
    out = []
    for N in np.atleast_1d(Ns):
        dens = N * np.exp((N - 1) * np.log(FR))
        out.append(float((g * dens * dr).sum()))
    return np.array(out)


# ----------------------------------------------------------------------------------------------
# T21: compute model
# ----------------------------------------------------------------------------------------------
def bon_cost_per_output(N, g, c_rm):
    """GPU cost of one delivered BoN output: N generations + N RM evaluations."""
    return N * (g + c_rm)


def rl_cost_per_output(C_train, K, g_rl):
    """RL: one generation at inference plus training cost amortised over K delivered outputs."""
    return g_rl + C_train / K


def breakeven_K(C_train, N, g, c_rm, g_rl=None):
    """Number of delivered outputs K* above which RL is cheaper than BoN-N per output."""
    g_rl = g if g_rl is None else g_rl
    denom = N * (g + c_rm) - g_rl
    return math.inf if denom <= 0 else C_train / denom


# ----------------------------------------------------------------------------------------------
# MC helpers used by the tests and by bon_predictions.py
# ----------------------------------------------------------------------------------------------
def mc_bon_selected(s, v, Ns):
    """For arrays s, v of shape (n, Nmax): per-replicate metric of the selector-argmax among the first N."""
    out = {}
    n = s.shape[0]
    for N in Ns:
        idx = np.argmax(s[:, :N], 1)
        out[N] = v[np.arange(n), idx]
    return out


if __name__ == "__main__":
    for N in (1, 2, 4, 8, 16):
        print(N, round(gauss_e(N), 6), round(gauss_max_var(N), 6) if N > 1 else 1.0, round(bon_kl(N), 6))
