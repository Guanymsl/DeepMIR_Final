"""General-G extension of ../../math/estimators/estimators.py (imported and re-used, never copied).

Shared by Study 1 (group size), Study 2 (shrinkage advantage) and Study 4 (adaptive group size).

What is new here (estimators.py already handles general G for current / mean / GRPO / LOO / LOO-SD / EB / pooled /
median / LOO-median / rank / limma_fit / c_sd / inv_sd_moment):
  * robust estimators valid for every G: trimmed-mean centring, median/MAD standardisation;
  * the scale family  A = e / s_tilde_w^beta  (w = weight on the group's own variance, beta = power), which
    contains current (w=1, beta=1), pooled (w=0), mean-centred (beta=0) and limma-EB (w=d/(d0+d), beta=1);
  * general-G closed forms (law of the current advantage, clamp probability, E a^4, kappa_G, decision boundaries);
  * the optimal-scale functional rho2_alpha(c) by exact quadrature (Theorem S2.1 in Study 2 RECORD.md);
  * a vector-valued policy-gradient simulator (score model) used by all three studies.

Label: maths / simulation only.  No training code is touched.  The code under study (read-only):
  TemporalDiffusionNFT tnft/credit.py:56-59 (popSD + 1e-4), tnft/ddpo.py:85 (clamp +-5).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
from scipy import special, stats

_EST = Path(__file__).resolve().parents[2] / "math" / "estimators"
if str(_EST) not in sys.path:
    sys.path.insert(0, str(_EST))
import estimators as E  # noqa: E402  (the G = 4 package; every function below that exists there is re-used)

# re-exports (one name space for the three studies)
current, mean_centred, grpo, loo, loo_loosd = E.current, E.mean_centred, E.grpo, E.loo, E.loo_loosd
eb_shrunk, pooled, median_centred, loo_median, rank_adv = E.eb_shrunk, E.pooled, E.median_centred, E.loo_median, E.rank_adv
limma_fit, sample_sigma2, c_sd, inv_sd_moment = E.limma_fit, E.sample_sigma2, E.c_sd, E.inv_sd_moment
samuelson_bound, sign_acc_mean_family_gauss, rho2_rank_vs_Z_gauss = E.samuelson_bound, E.sign_acc_mean_family_gauss, E.rho2_rank_vs_Z_gauss
heterogeneity_index, std_t, EPS_CODE, ADV_CLIP = E.heterogeneity_index, E.std_t, E.EPS_CODE, E.ADV_CLIP
_as2d, _clip = E._as2d, E._clip

MAD_K = 1.482602218505602  # 1 / Phi^{-1}(3/4): MAD -> SD under Gaussian noise


# ================================================================================================ estimators (new)
def trimmed_centred(R, prop=0.25):
    """r_i - trimmed mean (scipy trims int(prop*G) from each end): G=2 -> mean, G=4 -> median (1 each side)."""
    R = _as2d(R)
    return R - stats.trim_mean(R, prop, axis=1)[:, None]


def median_mad(R, eps=EPS_CODE, clip=ADV_CLIP):
    """Robust standardisation (r_i - median) / (1.4826 MAD + eps), clamp +-5 like the code."""
    R = _as2d(R)
    med = np.median(R, axis=1, keepdims=True)
    mad = np.median(np.abs(R - med), axis=1, keepdims=True)
    return _clip((R - med) / (MAD_K * mad + eps), clip)


def scale_family(R, s2_prior, w, beta, eps=0.0):
    """A = e / s_tilde^beta with s_tilde^2 = (1-w) s2_prior + w s1^2 (s1^2 = ddof-1 group variance).

    w = 1, beta = 1: GRPO ddof 1 (= sqrt(G/(G-1)) x current without eps/clamp); w = 0: pooled; beta = 0: mean-centred;
    w = d/(d0+d), beta = 1: limma-EB (estimators.eb_shrunk with eps = 0, no clamp)."""
    R = _as2d(R)
    e = R - R.mean(1, keepdims=True)
    if beta == 0:
        return e
    s2 = R.var(1, ddof=1, keepdims=True)
    st2 = (1 - w) * s2_prior + w * s2
    return e / (np.sqrt(st2) ** beta + eps)


def oracle_sigma(R, sigma):
    """Infeasible benchmark e / sigma_p (true within-prompt SD)."""
    R = _as2d(R)
    return (R - R.mean(1, keepdims=True)) / np.asarray(sigma, float).reshape(-1, 1)


SUITE = ["current", "grpo_ddof1", "mean", "loo", "loo_loosd", "pooled", "eb_limma", "median", "trim25",
         "loo_median", "median_mad", "rank"]


def estimator_suite(R, s2_prior=None, d0=None, sigma=None):
    """name -> advantage array.  eps / clamp as in the code where the code has them (current, GRPO, EB, pooled).

    loo_loosd needs G >= 3 (an SD of the other G-1 >= 2 rewards) and is omitted at G = 2."""
    out = {
        "current": current(R),                     # credit.py:56-59 + ddpo.py:85 clamp
        "grpo_ddof1": grpo(R, clip=ADV_CLIP),      # GRPO: sample SD (ddof 1)
        "mean": mean_centred(R),                   # Dr. GRPO-style: no SD
        "loo": loo(R),                             # RLOO baseline
        "loo_loosd": loo_loosd(R),                 # fully leave-one-out (LOO SD), clamp 5
        "median": median_centred(R),
        "trim25": trimmed_centred(R, 0.25),
        "loo_median": loo_median(R),
        "median_mad": median_mad(R),
        "rank": rank_adv(R),
    }
    if R.shape[1] < 3:
        del out["loo_loosd"]
    if s2_prior is not None:
        out["pooled"] = pooled(R, s2_prior)
        if d0 is not None:
            out["eb_limma"] = eb_shrunk(R, s2_prior, d0)
    if sigma is not None:
        out["oracle_sigma"] = oracle_sigma(R, sigma)
    return out


# ================================================================================================ closed forms, any G
def kappa(G):
    """kappa_G = E[s0]/sigma under Gaussian noise (s0 = population SD of G draws)."""
    return c_sd(G, 0)


def current_beta_params(G):
    """Spherically symmetric noise (i.i.d. Gaussian in particular), eps = 0: a_i^2/(G-1) ~ Beta(1/2, (G-2)/2).

    G = 4 gives Beta(1/2, 1), i.e. a ~ U(-sqrt3, sqrt3) (ESTIMATORS.md P5).  G = 2: a = +-1 exactly (degenerate)."""
    if G < 3:
        raise ValueError("G = 2: a_i = +-1 exactly (no density)")
    return 0.5, (G - 2) / 2.0


def current_tail_prob(x, G):
    """P(|a_i| > x) for the current estimator (eps = 0) under spherical noise; 0 for x >= sqrt(G-1)."""
    if x >= math.sqrt(G - 1):
        return 0.0
    if G == 2:
        return 1.0 if x < 1 else 0.0
    a, b = current_beta_params(G)
    return float(stats.beta.sf(x * x / (G - 1), a, b))


def current_E_a4(G):
    """E a^4 = 3(G-1)/(G+1) (Beta law; G = 4 -> 9/5, G = 2 -> 1)."""
    return 3.0 * (G - 1) / (G + 1)


def rho2_mean_A(G):
    """rho^2(mean-centred, A*) = (G-1)/G for any i.i.d. noise and any heterogeneity."""
    return (G - 1) / G


def rho2_current_Z(G):
    """rho^2(current, Z*) = kappa_G^2 (Gaussian, eps = 0, clamp inactive)."""
    return kappa(G) ** 2


def H_of_d0(d0):
    """H = (E sigma)^2 / E sigma^2 for sigma^2 ~ Scaled-Inv-chi2(d0, .)."""
    if np.isinf(d0):
        return 1.0
    return (d0 - 2) / 2 * math.exp(2 * (special.gammaln((d0 - 1) / 2) - special.gammaln(d0 / 2)))


def boundary_H(G):
    """Per-group SD (current) beats a pooled SD against Z* iff H < kappa_G^2 G/(G-1)  (ESTIMATORS.md section 4, any G)."""
    return kappa(G) ** 2 * G / (G - 1)


def boundary_d0(G):
    """d0 at which H(d0) = boundary_H(G) (Gaussian, scaled-inverse-chi2 prior). current wins iff d0 < this."""
    from scipy.optimize import brentq
    target = boundary_H(G)
    if target >= 1:
        return math.inf
    return brentq(lambda d: H_of_d0(d) - target, 2.0 + 1e-9, 1e7)


# ================================================================================================ optimal scale (Study 2)
def _chi2_nodes(k, n):
    """Nodes/weights for E f(X), X ~ chi2_k, via generalised Gauss-Laguerre (x = 2t)."""
    t, w = special.roots_genlaguerre(n, k / 2 - 1)
    return 2 * t, w / special.gamma(k / 2)


def prior_nodes(kind, n=96, d0=16.0, s0sq=1.0, cv=0.3):
    """Discrete representation (sigma^2 nodes, weights) of the prompt-variance prior.

    kind 'sichi2': Scaled-Inv-chi2(d0, s0sq) (conjugate; d0 = inf -> point mass);
    kind 'lognormal': log sigma^2 ~ N(log s0sq, ln(1+cv^2)) (non-conjugate), cv = CV of sigma^2."""
    if kind == "sichi2":
        if np.isinf(d0):
            return np.array([s0sq]), np.array([1.0])
        y, w = _chi2_nodes(d0, n)
        return d0 * s0sq / y, w
    if kind == "lognormal":
        x, w = special.roots_hermitenorm(n)
        sd = math.sqrt(math.log(1 + cv * cv))
        return s0sq * np.exp(sd * x - sd * sd / 2), w / w.sum()
    raise ValueError(kind)


def scale_rho2(c_fun, G, sig2, wp, alpha, n_s=96):
    """rho^2 between A = c(s1^2) e and the target T_i = eps_i sigma^-alpha, Gaussian noise, exact quadrature.

    rho2 = (E[c s0^2 sigma^-alpha])^2 / (E[c^2 s0^2] E[sigma^(2-2 alpha)]),  s0^2 = d s1^2 / G, d = G - 1.
    (Derivation: Study 2 RECORD.md section 5; uses only sum_i e_i eps_i = sum_i e_i^2 and exchangeability.)"""
    d = G - 1
    x, wx = _chi2_nodes(d, n_s)
    S2 = sig2[:, None] * x[None, :] / d           # s1^2 given sigma^2
    W = wp[:, None] * wx[None, :]
    c = c_fun(S2)
    s0sq = d * S2 / G
    num = (W * c * s0sq * sig2[:, None] ** (-alpha / 2)).sum()
    den = (W * c * c * s0sq).sum() * (wp * sig2 ** (1 - alpha)).sum()
    return float(num * num / den)


def posterior_m_alpha(S2, G, sig2, wp, alpha):
    """m_alpha(s) = E[sigma^-alpha | s1^2] on the prior nodes (Bayes with the chi2_d likelihood)."""
    d = G - 1
    S2 = np.asarray(S2, float)
    shp = S2.shape
    s = S2.reshape(-1)
    # log-likelihood of s1^2 given sigma^2:  (d/2) log(1/sigma^2) - d s1^2 / (2 sigma^2)  (+ const in s)
    ll = -0.5 * d * np.log(sig2)[None, :] - 0.5 * d * s[:, None] / sig2[None, :]
    ll -= ll.max(1, keepdims=True)
    post = wp[None, :] * np.exp(ll)
    post /= post.sum(1, keepdims=True)
    return (post * sig2[None, :] ** (-alpha / 2)).sum(1).reshape(shp)


def optimal_scale_rho2(G, sig2, wp, alpha, n_s=96):
    """rho^2 at the optimum c* = m_alpha(s) (Cauchy-Schwarz bound): E[s0^2 m^2] / E[sigma^(2-2alpha)]."""
    return scale_rho2(lambda S2: posterior_m_alpha(S2, G, sig2, wp, alpha), G, sig2, wp, alpha, n_s)


def family_c(s2_prior, w, beta):
    """c(s1^2) = ((1-w) s2_prior + w s1^2)^(-beta/2) (the scale family)."""
    return lambda S2: ((1 - w) * s2_prior + w * S2) ** (-beta / 2)


def eb_weight(d0, G):
    return E.eb_weight(d0, G)


# ================================================================================================ gradient simulator
def h_fun(kind):
    """Standardised (mean 0, var 1 under N(0,1)) reward links and E[h'(u)] (Stein factor)."""
    if kind == "linear":
        return (lambda u: u), 1.0
    if kind == "lognormal":   # skewed: (e^u - e^{1/2}) / sqrt(e^2 - e)
        k = math.sqrt(math.e ** 2 - math.e)
        return (lambda u: (np.exp(u) - math.exp(0.5)) / k), math.exp(0.5) / k
    if kind == "lognormal_left":   # left-skewed mirror (occasional very low rewards, like the real old-RM groups)
        k = math.sqrt(math.e ** 2 - math.e)
        return (lambda u: -(np.exp(-u) - math.exp(0.5)) / k), math.exp(0.5) / k
    if kind == "tanh2":       # saturating, symmetric
        xs, wts = special.roots_hermitenorm(120)
        wts = wts / wts.sum()
        m = (wts * np.tanh(2 * xs)).sum()
        v = (wts * (np.tanh(2 * xs) - m) ** 2).sum()
        dh = (wts * 2 / np.cosh(2 * xs) ** 2).sum() / math.sqrt(v)
        return (lambda u: (np.tanh(2 * u) - m) / math.sqrt(v)), float(dh)
    raise ValueError(kind)


def noise_draw(kind, size, rng):
    """Standardised within-prompt reward noise not explained by the score: gauss, t5 (heavy), skew (centred chi2_4)."""
    if kind == "gauss":
        return rng.standard_normal(size)
    if kind == "t5":
        return std_t(5, size, rng)
    if kind == "skew":
        return (rng.chisquare(4, size) - 4) / math.sqrt(8)
    if kind == "halfnormal_left":   # standardised -|Z| (skewness -0.995)
        return (math.sqrt(2 / math.pi) - np.abs(rng.standard_normal(size))) / math.sqrt(1 - 2 / math.pi)
    if kind == "mix_leftskew":      # (Gaussian + halfnormal_left)/sqrt2: the reward shape of scenario leftskew_d16
        return (rng.standard_normal(size) + noise_draw("halfnormal_left", size, rng)) / math.sqrt(2)
    if kind == "lognormal_left":    # standardised -(e^{-Z} - e^{1/2}): the reward shape of scenario strongskew_d16
        return -(np.exp(-rng.standard_normal(size)) - math.exp(0.5)) / math.sqrt(math.e ** 2 - math.e)
    raise ValueError(kind)


class ScoreModel:
    """Per prompt p: S ~ N(0, I_D) (score of a unit Gaussian policy), u = w_p . S,
    r = mu_p + sigma_p (sqrt(q) h(u) + sqrt(1-q) eta),  eta ~ noise law, independent of S.
    Exact per-prompt gradient (Stein): grad J_p = sigma_p sqrt(q) E[h'(u)] w_p, ||w_p|| = 1, so Var(r | p) = sigma_p^2.
    Prompt directions: w_p = normalise(sqrt(rho_w) w0 + sqrt(1 - rho_w) xi_p), xi_p ~ N(0, I/D)  (shared part rho_w)."""

    def __init__(self, D=16, q=1.0, h="linear", noise="gauss", d0=16.0, s0sq=0.123, rho_w=0.0, seed=0):
        self.D, self.q, self.hk, self.noise = D, q, h, noise
        self.h, self.dh = h_fun(h)
        self.d0, self.s0sq, self.rho_w = d0, s0sq, rho_w
        self.rng = np.random.default_rng(seed)
        self.w0 = np.zeros(D)
        self.w0[0] = 1.0

    def prompts(self, B):
        sig = np.sqrt(sample_sigma2(B, self.d0, self.s0sq, self.rng))
        xi = self.rng.standard_normal((B, self.D)) / math.sqrt(self.D)
        w = math.sqrt(self.rho_w) * self.w0[None, :] + math.sqrt(1 - self.rho_w) * xi
        w /= np.linalg.norm(w, axis=1, keepdims=True)
        return sig, w

    def grad_J(self, sig, w):
        return sig[:, None] * math.sqrt(self.q) * self.dh * w

    def rollouts(self, sig, w, G, n_rep, mu=None):
        """rewards [n_rep, B, G], scores [n_rep, B, G, D]"""
        B = len(sig)
        S = self.rng.standard_normal((n_rep, B, G, self.D))
        u = np.einsum("rbgd,bd->rbg", S, w)
        eta = noise_draw(self.noise, (n_rep, B, G), self.rng)
        mu = np.zeros(B) if mu is None else mu
        r = mu[None, :, None] + sig[None, :, None] * (math.sqrt(self.q) * self.h(u) + math.sqrt(1 - self.q) * eta)
        return r, S


def update_gradients(A, S, weights=None):
    """g_hat = sum_p omega_p (1/G) sum_i A_pi S_pi, omega_p = 1/B by default.  A [n,B,G], S [n,B,G,D] -> [n,D]."""
    n, B, G = A.shape
    om = np.full(B, 1.0 / B) if weights is None else np.asarray(weights, float)
    return np.einsum("rbg,rbgd,b->rd", A, S, om) / G


def grad_metrics(gh, target):
    """Scale-free and raw comparison of replicate gradients gh [n, D] with a fixed target gradient [D]."""
    n = gh.shape[0]
    m = gh.mean(0)
    V = float(((gh - m) ** 2).sum(1).mean())
    mm = max(float(m @ m) - V / n, 1e-300)                 # unbiased ||E g||^2
    tg = float(target @ target)
    mg = float(m @ target)
    e2 = mm + V
    ghn = np.linalg.norm(gh, axis=1)
    cos = (gh @ target) / np.maximum(ghn * math.sqrt(tg), 1e-300)
    return {
        "rho2": mg * mg / (e2 * tg),                         # 1 - fair MSE  (fair = best global rescale)
        "fair_mse": 1 - mg * mg / (e2 * tg),
        "cos_bias": mg / math.sqrt(mm * tg),                 # direction of E g_hat vs target
        "scale": mg / tg,                                    # projection of E g_hat on target
        "snr": mm / V,                                       # ||E g||^2 / tr Var
        "mean_cos": float(cos.mean()),
        "raw_mse": float(((gh - target) ** 2).sum(1).mean() / tg),
        "var": V / tg,
        "bias2_fair": (mm - mg * mg / tg) / tg,              # squared distance of E g from the target line
    }


def local_ess(rho2):
    """rho2/(1-rho2): proportional to the number of rollouts in the noise-dominated regime (used for ratios only)."""
    return rho2 / max(1 - rho2, 1e-300)


# ================================================================================================ advantage-level metrics
def adv_metrics(A, O):
    """Per-sample comparison of advantages A with an oracle O (same shape): rho2, fair/raw MSE, bias, variance, sign."""
    x = np.asarray(A, float).ravel()
    y = np.asarray(O, float).ravel()
    exy, exx, eyy = (x * y).mean(), (x * x).mean(), (y * y).mean()
    rho2 = exy * exy / (exx * eyy) if exx > 0 else 0.0
    d = x - y
    return {
        "rho2": float(rho2), "fair_mse": float(1 - rho2), "raw_mse": float((d * d).mean() / eyy),
        "bias": float(d.mean()), "var_err": float(d.var() / eyy), "second_moment": float(exx),
        "sign_acc": float((np.sign(x) == np.sign(y)).mean()), "c_fair": float(exy / exx) if exx > 0 else 0.0,
    }


def json_default(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if o == math.inf:
        return "inf"
    return str(o)


# ================================================================================================ geometry (Study 2, S2.1)
def alpha_eff(gamma, geometry, alpha=0.0):
    """Exponent such that the per-prompt signal weight is omega(sigma) = sigma^(-alpha_eff).

    Weak-signal projection model E[S_i | r_i] = b_p (r_i - mu_p) v_p with b_p = sigma_p^-gamma (so grad J_p =
    b_p sigma_p^2 v_p), objective sum_p sigma_p^-alpha J_p (alpha = 0: the raw RL objective):
      parallel   (v_p = v):            omega = b                    -> alpha_eff = gamma
      orthogonal (v_p . v_q = delta):  omega = b^2 sigma^(2-alpha)  -> alpha_eff = 2 gamma + alpha - 2
    (in the parallel geometry every objective has the same gradient direction, so alpha drops out)."""
    if geometry == "parallel":
        return float(gamma)
    if geometry == "orthogonal":
        return float(2 * gamma + alpha - 2)
    raise ValueError(geometry)


def weak_limit_index(c, m, sig, gamma, geometry, alpha=0.0):
    """Weak-signal gradient efficiency (rho2 up to a constant common to all estimators) for a finite prompt batch.

    c[p] = E[A_i A*_i | p] (per sample), m[p] = E[A_i^2 | p], sig[p] = sigma_p; residual score noise isotropic."""
    c, m, sig = (np.asarray(x, float) for x in (c, m, sig))
    b = sig ** (-gamma)
    tw = sig ** (-alpha) * b * sig ** 2              # target coefficient of v_p
    if geometry == "parallel":
        return float((b * c).sum() ** 2 / m.sum())
    if geometry == "orthogonal":
        return float((b * tw * c).sum() ** 2 / (m.sum() * (tw * tw).sum()))
    raise ValueError(geometry)
