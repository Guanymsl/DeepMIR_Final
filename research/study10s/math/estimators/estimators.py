"""Clip-level group advantage estimators for G-sample groups (DiffusionNFT / DDPO), closed forms and fits.

All estimators take R with shape [N, G] (N groups, G clip-level rewards each) and return an array of the
same shape.  They are location-equivariant within a group, so the prompt effect mu_p never matters.

Reference implementation being reconstructed (read-only, TemporalDiffusionNFT):
  tnft/credit.py:55-59   R = sum_k q_k r_k ; std = R.std(unbiased=False) ; ag = (R - R.mean()) / (std + 1e-4)
  tnft/credit.py:60      NFT global weight wg = clamp(0.5 + clamp(ag, +-adv_clip) / (2 adv_clip), 0, 1)
  tnft/ddpo.py:85        DDPO advantage = clamp(global_advantage, +-adv_clip)
  scripts/train.py:228-241  B > 1 rounds: per-prompt centring, divided by pop. std of all B*G rewards + 1e-4

Label: math only; no training code is touched.  Real-data numbers live in real_estimators_analysis.py.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import special, stats

EPS_CODE = 1e-4      # tnft/credit.py:58
ADV_CLIP = 5.0       # configs/standard_nft.json "adv_clip"


# ----------------------------------------------------------------------------------------------- helpers
def _as2d(R):
    R = np.asarray(R, dtype=float)
    if R.ndim != 2 or R.shape[1] < 2:
        raise ValueError("expected [N, G>=2]")
    return R


def _clip(a, clip):
    return a if clip is None else np.clip(a, -clip, clip)


def loo_mean(R):
    R = _as2d(R)
    G = R.shape[1]
    return (R.sum(1, keepdims=True) - R) / (G - 1)


def loo_std(R, ddof=1):
    """SD of the other G-1 rewards of each sample (ddof=1 over G-1 values)."""
    R = _as2d(R)
    G = R.shape[1]
    m = loo_mean(R)
    ss = (R ** 2).sum(1, keepdims=True) - R ** 2 - (G - 1) * m ** 2
    return np.sqrt(np.maximum(ss, 0.0) / (G - 1 - ddof))


# ----------------------------------------------------------------------------------------------- estimators
def current(R, eps=EPS_CODE, clip=ADV_CLIP):
    """(a) The code today: mean-centred, population SD (ddof 0) + 1e-4, clamp +-5 (credit.py:55-59, ddpo.py:85)."""
    R = _as2d(R)
    return _clip((R - R.mean(1, keepdims=True)) / (R.std(1, keepdims=True) + eps), clip)


def mean_centred(R):
    """(b) r_i - mean(r)."""
    R = _as2d(R)
    return R - R.mean(1, keepdims=True)


def grpo(R, eps=EPS_CODE, clip=None):
    """(c) GRPO-style: (r_i - mean) / (sample SD, ddof 1, + eps)."""
    R = _as2d(R)
    return _clip((R - R.mean(1, keepdims=True)) / (R.std(1, ddof=1, keepdims=True) + eps), clip)


def loo(R):
    """(d1) leave-one-out baseline r_i - mean_{j != i} r_j  ( = G/(G-1) * (b) exactly )."""
    R = _as2d(R)
    return R - loo_mean(R)


def loo_loosd(R, eps=EPS_CODE, clip=ADV_CLIP):
    """(d2) fully leave-one-out: (r_i - mean_{-i}) / (SD_{-i} + eps), SD over the other G-1 (ddof 1)."""
    R = _as2d(R)
    return _clip((R - loo_mean(R)) / (loo_std(R) + eps), clip)


def loo_groupsd(R, eps=EPS_CODE, clip=ADV_CLIP):
    """(d3) LOO numerator, whole-group sample SD: equals G/(G-1) * (c) exactly when eps = 0."""
    R = _as2d(R)
    return _clip((R - loo_mean(R)) / (R.std(1, ddof=1, keepdims=True) + eps), clip)


def eb_shrunk(R, s2_prior, d0, eps=EPS_CODE, clip=ADV_CLIP):
    """(e) Empirical-Bayes moderated SD (Smyth 2004): s~^2 = (d0 s2_prior + d s^2) / (d0 + d), d = G - 1.

    d0 = inf gives the pooled-SD estimator (e0); d0 = 0 gives (c)."""
    R = _as2d(R)
    G = R.shape[1]
    d = G - 1
    s2 = R.var(1, ddof=1, keepdims=True)
    if np.isinf(d0):
        s2t = np.full_like(s2, s2_prior)
    else:
        s2t = (d0 * s2_prior + d * s2) / (d0 + d)
    return _clip((R - R.mean(1, keepdims=True)) / (np.sqrt(s2t) + eps), clip)


def pooled(R, s2_prior, eps=EPS_CODE, clip=ADV_CLIP):
    """(e0) mean-centred / pooled (running) SD: a fixed positive multiple of (b) within a stationary window."""
    return eb_shrunk(R, s2_prior, np.inf, eps, clip)


def median_centred(R):
    """(f1) r_i - median(r).  For G = 4 the 25 % trimmed mean equals the median (mean of the middle two)."""
    R = _as2d(R)
    return R - np.median(R, axis=1, keepdims=True)


def median_sd(R, eps=EPS_CODE, clip=ADV_CLIP):
    """(f2) robust centre, current scale: (r_i - median) / (pop SD + eps)."""
    R = _as2d(R)
    return _clip((R - np.median(R, 1, keepdims=True)) / (R.std(1, keepdims=True) + eps), clip)


def loo_median(R):
    """(f3) r_i - median of the other G-1 rewards (baseline independent of sample i)."""
    R = _as2d(R)
    N, G = R.shape
    out = np.empty_like(R)
    for i in range(G):
        others = np.delete(R, i, axis=1)
        out[:, i] = R[:, i] - np.median(others, axis=1)
    return out


def rank_adv(R):
    """(g) centred average ranks scaled to unit variance: (rank_i - (G+1)/2) / sqrt((G^2-1)/12).  Ties -> average rank."""
    R = _as2d(R)
    G = R.shape[1]
    ranks = stats.rankdata(R, axis=1)
    return (ranks - (G + 1) / 2) / math.sqrt((G * G - 1) / 12)


def oracle_scaled(R, mu, sigma):
    """Infeasible benchmark: (r_i - mean) / sigma_p with the true sigma_p."""
    R = _as2d(R)
    return (R - R.mean(1, keepdims=True)) / np.asarray(sigma, float).reshape(-1, 1)


def all_estimators(R, s2_prior=None, d0=None, sigma=None):
    """Dict name -> advantage array for the comparison table (eps / clip as in the code where applicable)."""
    out = {
        "a_current": current(R),
        "b_mean": mean_centred(R),
        "c_grpo_ddof1": grpo(R),
        "d1_loo": loo(R),
        "d2_loo_loosd": loo_loosd(R),
        "d3_loo_groupsd": loo_groupsd(R),
        "f1_median": median_centred(R),
        "f2_median_sd": median_sd(R),
        "f3_loo_median": loo_median(R),
        "g_rank": rank_adv(R),
    }
    if s2_prior is not None:
        out["e0_pooled_sd"] = pooled(R, s2_prior)
        if d0 is not None:
            out["e_eb_shrunk"] = eb_shrunk(R, s2_prior, d0)
    if sigma is not None:
        out["o_oracle_sigma"] = oracle_scaled(R, None, sigma)
    return out


# ----------------------------------------------------------------------------------------------- closed forms
def samuelson_bound(G, ddof=0):
    """max_i |r_i - mean| / s over all non-constant groups: sqrt(G-1) for ddof 0, (G-1)/sqrt(G) for ddof 1."""
    return math.sqrt(G - 1) if ddof == 0 else (G - 1) / math.sqrt(G)


def c_sd(G, ddof=0):
    """Gaussian E[s]/sigma for an i.i.d. sample of size G (s with divisor G - ddof)."""
    nu = G - 1
    return math.sqrt(2.0 / (G - ddof)) * math.exp(special.gammaln((nu + 1) / 2) - special.gammaln(nu / 2))


def inv_sd_moment(k, G, ddof=0):
    """Gaussian sigma^k E[s^-k]; s^2 = sigma^2 chi2_{G-1} / (G - ddof).  Infinite iff k >= G - 1."""
    nu = G - 1
    if k >= nu:
        return math.inf
    # E[(chi2_nu)^(-k/2)] = 2^(-k/2) Gamma((nu-k)/2) / Gamma(nu/2)
    e = 2 ** (-k / 2) * math.exp(special.gammaln((nu - k) / 2) - special.gammaln(nu / 2))
    return (G - ddof) ** (k / 2) * e


def current_cdf_g4(x):
    """Under i.i.d. Gaussian noise and G = 4 (eps = 0), a_i ~ Uniform(-sqrt 3, sqrt 3)."""
    s3 = math.sqrt(3.0)
    return np.clip((np.asarray(x, float) + s3) / (2 * s3), 0, 1)


def current_abs_moment(p):
    """E|a|^p for a ~ U(-sqrt3, sqrt3)."""
    return 3 ** (p / 2) / (p + 1)


def loo_loosd_tail(x, G=4):
    """Gaussian P(|d2| > x) with eps = 0, no clip: d2 = sqrt(G/(G-1)) * T, T ~ t_{G-2} (externally studentised residual)."""
    return 2 * stats.t.sf(x / math.sqrt(G / (G - 1)), df=G - 2)


def rho2_mean_vs_Z(G):
    """rho^2(r_i - mean, Z*) = (G-1)/G for any i.i.d. noise with finite variance, homoscedastic prompts."""
    return (G - 1) / G


def rho2_current_vs_Z_gauss(G):
    """Gaussian rho^2(a, Z*) = (E[s0]/sigma)^2 (eps = 0, no clipping, which never binds); = 2/pi at G = 4."""
    return c_sd(G, 0) ** 2


def rho2_rank_vs_Z_gauss(G):
    """Gaussian rho^2(rank, Z*) = 3 (G-1) / (pi (G+1)); 9 / (5 pi) at G = 4."""
    return 3 * (G - 1) / (math.pi * (G + 1))


def heterogeneity_index(sigma):
    """H = (E sigma_p)^2 / E sigma_p^2 in (0, 1]; 1 iff homoscedastic prompts."""
    s = np.asarray(sigma, float)
    return float(s.mean() ** 2 / (s ** 2).mean())


def pg_factor(name, G=4, sigma=1.0):
    """Expected per-prompt gradient E[g_hat] = factor * grad J_p (unconstrained, eps = 0).

    mean: (G-1)/G (any model).  loo: 1 (any model).  loo_loosd: E[1/s_{-i}] (any noise law; Gaussian value here).
    current: E[s0]/sigma^2 under joint Gaussianity of (reward, score) only."""
    if name == "mean":
        return (G - 1) / G
    if name == "loo":
        return 1.0
    if name == "loo_loosd":
        return inv_sd_moment(1, G - 1, ddof=1) / sigma
    if name == "current_joint_gauss":
        return c_sd(G, 0) / sigma
    raise ValueError(name)


# ----------------------------------------------------------------------------------------------- hierarchical fits
def limma_fit(s2, d):
    """Smyth (2004) moment fit of s2 ~ s0^2 F(d, d0) via log s2 (Gaussian within-group noise assumed).

    Returns (d0, s0sq).  d0 = inf when the log-variance spread is no larger than sampling noise."""
    s2 = np.asarray(s2, float)
    s2 = s2[s2 > 0]
    z = np.log(s2)
    e = z - special.digamma(d / 2) + math.log(d / 2)
    emean, evar = e.mean(), e.var(ddof=1)
    target = evar - special.polygamma(1, d / 2)
    if target <= 0:
        return math.inf, float(math.exp(emean))
    # invert trigamma(x) = target (Newton on 1/x, Smyth's scheme)
    y = 0.5 + 1 / target
    for _ in range(50):
        tri = special.polygamma(1, y)
        dif = tri * (1 - tri / target) / special.polygamma(2, y)
        y += dif
        if abs(dif / y) < 1e-10:
            break
    d0 = 2 * y
    s0sq = math.exp(emean + special.digamma(d0 / 2) - math.log(d0 / 2))
    return float(d0), float(s0sq)


def mom_fit(s2, G, gamma2=0.0):
    """Kurtosis-corrected moment fit of a scaled-inverse-chi2(d0, s0^2) prior for sigma_p^2.

    E s2 = E sigma^2 ; E s2^2 = E sigma^4 (1 + 2/(G-1) + gamma2/G)  (sample variance of i.i.d. noise with excess
    kurtosis gamma2).  Scaled-inv-chi2: CV^2(sigma^2) = 2/(d0-4).  Returns (d0, s0sq, cv2)."""
    s2 = np.asarray(s2, float)
    m1 = s2.mean()
    m2 = (s2 ** 2).mean()
    esig4 = m2 / (1 + 2 / (G - 1) + gamma2 / G)
    cv2 = esig4 / m1 ** 2 - 1
    if cv2 <= 0:
        return math.inf, float(m1), float(cv2)
    d0 = 4 + 2 / cv2
    return float(d0), float(m1 * (d0 - 2) / d0), float(cv2)


def sample_sigma2(n, d0, s0sq, rng):
    """sigma^2 ~ d0 s0^2 / chi2_d0 (scaled inverse chi-square)."""
    if np.isinf(d0):
        return np.full(n, s0sq)
    return d0 * s0sq / rng.chisquare(d0, size=n)


def eb_weight(d0, G):
    """Posterior weight on the group's own sample variance: w = d / (d0 + d), d = G - 1."""
    d = G - 1
    return 0.0 if np.isinf(d0) else d / (d0 + d)


# ----------------------------------------------------------------------------------------------- shape
def a4_statistic(R):
    """Scale-free shape statistic: mean over groups and samples of a_i^4, a = (r - mean)/s0 (eps = 0).

    Depends only on the within-prompt noise law (not on sigma_p).  Gaussian G=4: 9/5."""
    R = _as2d(R)
    s = R.std(1, keepdims=True)
    keep = s[:, 0] > 0
    a = (R[keep] - R[keep].mean(1, keepdims=True)) / s[keep]
    return float((a ** 4).mean())


def std_t(nu, size, rng):
    """Student-t scaled to unit variance (nu > 2); nu = inf -> standard normal."""
    if np.isinf(nu):
        return rng.standard_normal(size)
    return rng.standard_t(nu, size=size) * math.sqrt((nu - 2) / nu)


def a4_of_t(nu, G=4, n=400_000, seed=0):
    rng = np.random.default_rng(seed)
    return a4_statistic(std_t(nu, (n, G), rng))


def fit_t_shape(a4_obs, G=4, grid=None, n=400_000, seed=0):
    """Invert a4(nu) on a grid by linear interpolation.  Returns (nu_hat, table).  nu_hat = inf if a4_obs <= Gaussian."""
    grid = grid if grid is not None else [2.5, 3, 3.5, 4, 5, 6, 8, 10, 15, 20, 30, 50, 100, np.inf]
    table = [(nu, a4_of_t(nu, G, n, seed)) for nu in grid]
    vals = np.array([v for _, v in table])
    if a4_obs <= vals[-1]:
        return math.inf, table
    if a4_obs >= vals[0]:
        return float(grid[0]), table
    # a4 decreases in nu
    for (n1, v1), (n2, v2) in zip(table[:-1], table[1:]):
        if v2 <= a4_obs <= v1:
            if np.isinf(n2):
                return float(n1), table
            w = (v1 - a4_obs) / (v1 - v2)
            return float(n1 + w * (n2 - n1)), table
    return math.inf, table


def t_excess_kurtosis(nu):
    return 0.0 if np.isinf(nu) else (6 / (nu - 4) if nu > 4 else math.inf)


# ----------------------------------------------------------------------------------------------- metrics
def oracle_metrics(A_hat, A_star):
    """Scale-aware and scale-free comparison of an advantage estimate with an oracle (both [N, G])."""
    x, y = np.asarray(A_hat, float).ravel(), np.asarray(A_star, float).ravel()
    exy, exx, eyy = (x * y).mean(), (x * x).mean(), (y * y).mean()
    rho2 = exy ** 2 / (exx * eyy)
    return {
        "sign_acc": float((np.sign(x) == np.sign(y)).mean()),
        "rho2": float(rho2),                       # gradient SNR proxy at matched signal (joint-Gaussian score model)
        "rel_mse_fair": float(1 - rho2),           # min_c E(cA - A*)^2 / E A*^2
        "noise_at_matched_signal": float(1 / rho2) if rho2 > 0 else math.inf,
        "c_fair": float(exy / exx),                # optimal rescaling (SGD-fair factor)
        "raw_mse": float(((x - y) ** 2).mean() / eyy),
        "bias": float((x - y).mean()),
        "second_moment": float(exx),
    }


# ----------------------------------------------------------------------------------------------- Adam / NFT algebra
def adamw_run(grads, lr=1e-5, betas=(0.9, 0.999), eps=1e-8, wd=0.0, theta0=None):
    """Plain numpy AdamW (torch defaults; decoupled decay) over a [T, P] gradient sequence; returns [T, P] updates."""
    g = np.asarray(grads, float)
    T, P = g.shape
    theta = np.zeros(P) if theta0 is None else np.array(theta0, float)
    m = np.zeros(P)
    v = np.zeros(P)
    out = np.empty_like(g)
    b1, b2 = betas
    for t in range(1, T + 1):
        m = b1 * m + (1 - b1) * g[t - 1]
        v = b2 * v + (1 - b2) * g[t - 1] ** 2
        mh, vh = m / (1 - b1 ** t), v / (1 - b2 ** t)
        step = -lr * (mh / (np.sqrt(vh) + eps) + wd * theta)
        theta = theta + step
        out[t - 1] = step
    return out


def nft_policy(a, lp, ln, adv_clip=ADV_CLIP, beta=1.0):
    """NFT per-sample policy loss with the 'clip' mapping (credit.py:121-126, objective.py:34)."""
    w = np.clip(0.5 + np.asarray(a, float) / (2 * adv_clip), 0, 1)
    return adv_clip / beta * (w * lp + (1 - w) * ln)


def nft_policy_split(a, lp, ln, adv_clip=ADV_CLIP, beta=1.0):
    """Unclamped identity: adv_clip/(2 beta) (lp + ln) + a/(2 beta) (lp - ln)."""
    return adv_clip / (2 * beta) * (lp + ln) + np.asarray(a, float) / (2 * beta) * (lp - ln)


# ----------------------------------------------------------------------------------------------- constants table
def sign_acc_mean_family_gauss(G):
    """Sheppard: P(sign(eps_i - mean) = sign(eps_i)) = 1/2 + arcsin(sqrt((G-1)/G)) / pi  (= 5/6 at G = 4)."""
    return 0.5 + math.asin(math.sqrt((G - 1) / G)) / math.pi


def closed_form_table(G=4):
    """Every closed-form constant quoted in ESTIMATORS.md (Gaussian noise unless stated)."""
    e1 = inv_sd_moment(1, G, 0)
    e2 = inv_sd_moment(2, G, 0)
    from scipy.optimize import brentq
    H = lambda d: (d - 2) / 2 * math.exp(2 * (special.gammaln((d - 1) / 2) - special.gammaln(d / 2)))
    return {
        "G": G,
        "samuelson_bound_ddof0": samuelson_bound(G, 0), "samuelson_bound_ddof1": samuelson_bound(G, 1),
        "E_s0_over_sigma": c_sd(G, 0), "E_s1_over_sigma": c_sd(G, 1),
        "sigma_E_inv_s0": e1, "sigma2_E_inv_s0sq": e2, "sigma3_E_inv_s0cubed": inv_sd_moment(3, G, 0),
        "cv_of_sigma_over_s0": math.sqrt(e2 - e1 ** 2) / e1,
        "current_marginal": "Uniform(-sqrt3, sqrt3)" if G == 4 else "scaled Beta",
        "current_E_a4": current_abs_moment(4) if G == 4 else None,
        "loo_loosd_law": f"sqrt({G}/{G - 1}) * t_{G - 2}",
        "loo_loosd_P_abs_gt_5": loo_loosd_tail(5.0, G),
        "loo_loosd_variance_unclipped": math.inf if G - 2 <= 2 else (G / (G - 1)) * (G - 2) / (G - 4),
        "sigma_E_inv_s_minus_i": inv_sd_moment(1, G - 1, 1),
        "rho2_mean_vs_Zstar": rho2_mean_vs_Z(G), "rho2_current_vs_Zstar": rho2_current_vs_Z_gauss(G),
        "rho2_rank_vs_Zstar": rho2_rank_vs_Z_gauss(G),
        "sign_acc_mean_family": sign_acc_mean_family_gauss(G),
        "raw_mse_mean_over_sigma2": 1 / G, "raw_mse_loo_over_sigma2": 1 / (G - 1),
        "raw_mse_current_vs_Zstar": 2 - 2 * c_sd(G, 0),
        "pg_factor_mean": (G - 1) / G, "pg_factor_loo": 1.0,
        "pg_factor_current_joint_gauss_times_sigma": c_sd(G, 0),
        "decision_boundary_H": 4 / 3 * c_sd(G, 0) ** 2 if G == 4 else (G / (G - 1)) * c_sd(G, 0) ** 2,
        "decision_boundary_d0": brentq(lambda d: H(d) - (G / (G - 1)) * c_sd(G, 0) ** 2, 2.0001, 500),
        "lr_rescale_ddof1_vs_ddof0": math.sqrt((G - 1) / G), "lr_rescale_loo_vs_mean": G / (G - 1),
    }


if __name__ == "__main__":
    import json
    import os
    tab = closed_form_table(4)
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "closed_forms_G4.json")
    with open(path, "w", encoding="utf8") as f:
        json.dump(tab, f, indent=1, default=str)
    print(json.dumps(tab, indent=1, default=str))
