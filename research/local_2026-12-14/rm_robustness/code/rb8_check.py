"""THEORY check for RB8 v1.1 (Gaussian toy; exact).  Per prompt c the policy is N(mu_c, sigma_c^2 I_d); objective
  J_c = m_q a_q E[q_c] + m_b a_b E[b] - beta * KL(N(mu, s^2 I) || N(mu0_c, s0^2 I)),
  q_c(x) = -||x - m_c||^2 / 2,  b(x) = -||x - m_star||^2 / 2.
Fixed sigma (sigma = s0): the KL is the quadratic anchor beta/(2 s0^2)||mu - mu0||^2 (we write beta for beta/s0^2).
Checks:
  (1) closed-form mean optimum vs gradient ascent;
  (2) condition (c) on BALANCED draws around the threshold (>= 50 per side), incl. m_q < 1, equal locality m_b = m_q > 1,
      spreads computed from the gradient-ascent output;
  (3) alpha_b = 0: the iff fails in the <= direction (both kappa = 1 although the inequality can hold);
  (4) free sigma: s*^2 = s0^2 * beta / (beta + m_q a_q + m_b a_b) vs numerical optimisation of the exact Gaussian KL.
usage: python rb8_check.py OUT.json"""
import json, sys
import numpy as np
from scipy.optimize import minimize


def ga(mu0, m, mstar, aq, ab, mq, mb, beta, steps=4000):
    mu = mu0.copy(); lr = 0.5 / (beta + mq * aq + mb * ab)
    for _ in range(steps):
        mu = mu + lr * (-mq * aq * (mu - m) - mb * ab * (mu - mstar) - beta * (mu - mu0))
    return mu


def spread(mu):
    return float(np.trace(np.cov(mu.T, bias=True)))


def main(out):
    rng = np.random.default_rng(1)
    K, d = 40, 8
    res = {"label": "THEORY check (exact Gaussian toy), RB8 v1.1"}
    # (1)
    err = 0.0
    for _ in range(50):
        m = rng.standard_normal((K, d)); mstar = rng.standard_normal(d); mu0 = m + 0.5 * rng.standard_normal((K, d))
        aq, ab, beta, mq, mb = rng.uniform(.1, 2), rng.uniform(.1, 2), rng.uniform(.05, 2), rng.uniform(.3, 5), rng.uniform(.3, 30)
        cf = (beta * mu0 + mq * aq * m + mb * ab * mstar) / (beta + mq * aq + mb * ab)
        err = max(err, float(np.abs(ga(mu0, m, mstar, aq, ab, mq, mb, beta) - cf).max()))
    res["closed_form_max_abs_err"] = err
    # (2) balanced draws around the threshold; aligned reference mu0 = m
    side = {"cond_true": 0, "cond_false": 0}; agree = 0; eq_loc = []; mq_lt1 = 0
    for t in range(120):
        m = rng.standard_normal((K, d)); mstar = rng.standard_normal(d)
        aq, ab, beta = rng.uniform(.1, 2), rng.uniform(.1, 2), rng.uniform(.05, 2)
        mq = rng.uniform(.3, 1.0) if t % 3 == 0 else rng.uniform(1.0, 5.0)
        mq_lt1 += mq < 1
        thr = (beta + aq * mq) / (beta + aq)
        mb = thr * (1 + rng.uniform(.01, .5)) if t % 2 == 0 else thr * (1 - rng.uniform(.01, .5))
        s3 = spread(ga(m, m, mstar, aq, ab, 1, 1, beta)); s6 = spread(ga(m, m, mstar, aq, ab, mq, mb, beta))
        cond = mb > thr; contracts = s6 < s3
        side["cond_true" if cond else "cond_false"] += 1; agree += cond == contracts
    for _ in range(20):   # equal locality m_b = m_q > 1 always compresses when beta > 0
        m = rng.standard_normal((K, d)); mstar = rng.standard_normal(d)
        aq, ab, beta, mm = rng.uniform(.1, 2), rng.uniform(.1, 2), rng.uniform(.05, 2), rng.uniform(1.2, 5)
        eq_loc.append(spread(ga(m, m, mstar, aq, ab, mm, mm, beta)) / spread(ga(m, m, mstar, aq, ab, 1, 1, beta)))
    res["condition_c"] = {"sides": side, "agreement": f"{agree}/{sum(side.values())}", "draws_with_m_q_below_1": int(mq_lt1),
                          "equal_locality_ratio_range": [float(min(eq_loc)), float(max(eq_loc))],
                          "equal_locality_all_compress": bool(max(eq_loc) < 1)}
    # (3) alpha_b = 0: kappa_A6 = kappa_A3 = 1 while m_b > thr may hold
    m = rng.standard_normal((K, d)); mstar = rng.standard_normal(d)
    r0 = spread(ga(m, m, mstar, 1.0, 0.0, 3.0, 10.0, 0.5)) / spread(m)
    res["alpha_b_zero"] = {"spread_ratio_vs_reference": r0, "inequality_holds": bool(10.0 > (0.5 + 3.0) / 1.5)}
    # (4) free sigma, exact Gaussian KL (per prompt, isotropic): maximise over (mu, log s)
    worst_s = 0.0; worst_mu = 0.0
    for _ in range(30):
        dd = 3; mc = rng.standard_normal(dd); ms = rng.standard_normal(dd); mu0 = rng.standard_normal(dd)
        aq, ab, beta, mq, mb, s0 = rng.uniform(.1, 2), rng.uniform(.0, 2), rng.uniform(.05, 2), rng.uniform(.3, 5), rng.uniform(.3, 10), rng.uniform(.3, 2)

        def negJ(z):
            mu, ls = z[:dd], z[dd]; s2 = np.exp(2 * ls)
            Eq = -0.5 * (np.sum((mu - mc) ** 2) + dd * s2); Eb = -0.5 * (np.sum((mu - ms) ** 2) + dd * s2)
            kl = 0.5 * (dd * s2 / s0 ** 2 + np.sum((mu - mu0) ** 2) / s0 ** 2 - dd + dd * np.log(s0 ** 2 / s2))
            return -(mq * aq * Eq + mb * ab * Eb - beta * kl)
        z = minimize(negJ, np.r_[mu0, np.log(s0)], method="BFGS", options={"gtol": 1e-12}).x
        b2 = beta / s0 ** 2
        mu_cf = (b2 * mu0 + mq * aq * mc + mb * ab * ms) / (b2 + mq * aq + mb * ab)
        s2_cf = s0 ** 2 * beta / (beta + (mq * aq + mb * ab) * s0 ** 2)
        worst_s = max(worst_s, abs(np.exp(2 * z[dd]) - s2_cf) / s2_cf); worst_mu = max(worst_mu, float(np.abs(z[:dd] - mu_cf).max()))
    res["free_sigma"] = {"formula": "s*^2 = s0^2 * beta_KL / (beta_KL + (m_q a_q + m_b a_b) s0^2)  (= s0^2 beta/(beta + m_q a_q + m_b a_b) with beta = beta_KL/s0^2)",
                         "max_rel_err_s2": float(worst_s), "max_abs_err_mu": worst_mu}
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps(res))


if __name__ == "__main__":
    main(sys.argv[1])
