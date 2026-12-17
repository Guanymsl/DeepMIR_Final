"""MATH §6 (Study 4, two-stage adaptive G). SYNTHETIC MONTE CARLO, not training evidence.

Rule (PREREG): draw 2; expand by 6 (G = 8) if |R1 - R2| >= running median of the previous rounds' |R1 - R2|
(first 10 rounds always expand); group_std on the realised group; stop at 800 rollouts.
1. Stopping (selection) bias of the scale: E[s_u^2 | expanded] / sigma_p^2 (theory 1.1224 for normal, known median),
   E[s_pop | G = 2 kept] / sigma_p, attenuation E[A z] per branch, P(expand | sigma_p) and the implied prompt weighting.
2. Rounds realised under the 800-rollout budget.
3. Adam drift at the same 800-rollout budget: adaptive vs fixed G = 2 / 4 / 8, for prompt signals a_p independent of
   sigma_p and a_p proportional to sigma_p.
"""
from __future__ import annotations

import time

import numpy as np
from scipy import stats

import mc_common as mc

SEED = 8080
BUDGET = 800


def prompt_scales(rng, n, cv, trend=False):
    if cv > 0:
        a = 2 + 1 / cv ** 2
        s2 = (a - 1) / rng.gamma(a, 1.0, n)
    else:
        s2 = np.ones(n)
    if trend:
        s2 = s2 * np.linspace(1, 4, n)        # NFT-like rising within-group variance
    return np.sqrt(s2)


def run_rule(rng, sig, shape="normal", pool=None):
    """Returns per-round records until the budget is spent."""
    used, hist, recs, r = 0, [], [], 0
    while used + 2 <= BUDGET and r < 400:
        s = sig[r % len(sig)]
        def draw(k):
            if shape == "normal":
                return rng.standard_normal(k)
            return (rng.choice(pool, k) - pool.mean()) / pool.std()
        z = draw(2)
        d12 = abs(z[0] - z[1]) * s
        expand = r < 10 or (len(hist) > 0 and d12 >= np.median(hist))
        if expand and used + 8 > BUDGET:
            expand = False
        hist.append(d12)
        if expand:
            z = np.r_[z, draw(6)]
        R = s * z
        A = mc.adv_group_std(R[None])[0]
        recs.append({"G": len(z), "sigma": s, "su2": R.var(ddof=1) if len(z) > 1 else np.nan, "spop": R.std(),
                     "Az": float((A * z).mean()), "z": z, "A": A})
        used += len(z)
        r += 1
    return recs


def part1(rng, pool):
    out = {}
    q = stats.chi2.ppf(0.5, 1)
    th = (1 * stats.chi2.sf(q, 3) / 0.5 + 6) / 7          # E[chi2_1 | > median] = P(chi2_3 > q)/0.5
    out["theory_normal_known_median"] = {"E_su2_expanded_over_sigma2": th, "E_spop_kept_G2_over_sigma":
                                         float(np.sqrt(2) * stats.chi.expect(lambda x: x, args=(1,), lb=0, ub=np.sqrt(q)) / 0.5 / 2)}
    for name, cv, trend, shape in (("normal_homo", 0.0, False, "normal"), ("normal_cv0.38", 0.38, False, "normal"),
                                   ("normal_cv1.0", 1.0, False, "normal"), ("empirical_cv0.38", 0.38, False, "emp"),
                                   ("normal_cv0.38_rising_var", 0.38, True, "normal")):
        rows = []
        for _ in range(300):
            sig = prompt_scales(rng, 400, cv, trend)
            rows += [dict(x, run=_) for x in run_rule(rng, sig, shape, pool)]
        exp = [x for x in rows if x["G"] == 8]
        kept = [x for x in rows if x["G"] == 2]
        n_rounds = np.bincount([x["run"] for x in rows])
        su2_ratio = np.mean([x["su2"] / x["sigma"] ** 2 for x in exp])
        # expansion probability as a function of the prompt's sigma (quartiles)
        sg = np.array([x["sigma"] for x in rows]); ex = np.array([x["G"] == 8 for x in rows])
        qs = np.quantile(sg, [0, .25, .5, .75, 1])
        pexp = [float(ex[(sg >= qs[i]) & (sg <= qs[i + 1])].mean()) for i in range(4)]
        c8, c2 = np.mean([x["Az"] for x in exp]), np.mean([x["Az"] for x in kept])
        # first-pair vs others |A| inside expanded groups
        a12 = np.mean([np.abs(x["A"][:2]).mean() for x in exp]); a38 = np.mean([np.abs(x["A"][2:]).mean() for x in exp])
        out[name] = {"frac_expanded": len(exp) / len(rows), "rounds_mean": float(n_rounds.mean()),
                     "rounds_q025_q975": np.quantile(n_rounds, [.025, .975]).tolist(),
                     "E_su2_over_sigma2_expanded": float(su2_ratio),
                     "E_spop_over_sigma_kept_G2": float(np.mean([x["spop"] / x["sigma"] for x in kept])),
                     "c_expanded_G8": float(c8), "c_kept_G2": float(c2), "c_G8_unconditional_theory": mc.c_G(8),
                     "c_G2_unconditional_theory": mc.c_G(2), "P_expand_by_sigma_quartile": pexp,
                     "meanabsA_first_pair_vs_rest_in_expanded": [float(a12), float(a38)]}
    return out


def part3(rng, D=200, reps=30):
    u = np.ones(D) / np.sqrt(D)
    out = {}
    for regime, rho4 in (("ddpo_like", 0.02), ("nft_like", 0.15)):
        a0 = rho4 * np.sqrt(D) / (2 * mc.c_G(4))
        for link in ("a_indep_sigma", "a_prop_sigma"):
            res = {}
            for plan in ("adaptive", "G2", "G4", "G8"):
                drifts, nr = [], []
                for _ in range(reps):
                    sig = prompt_scales(rng, 400, 0.38)
                    ap = a0 * (sig / sig.mean() if link == "a_prop_sigma" else np.ones_like(sig))
                    x = np.zeros(D); m = np.zeros(D); v = np.zeros(D); used = 0; hist = []; t = 0
                    while True:
                        if plan == "adaptive":
                            if used + 2 > BUDGET or t >= 400:
                                break
                            s = sig[t]; z = rng.standard_normal(2); dd = abs(z[0] - z[1]) * s
                            ex = (t < 10 or dd >= np.median(hist)) and used + 8 <= BUDGET
                            hist.append(dd)
                            if ex:
                                z = np.r_[z, rng.standard_normal(6)]
                        else:
                            Gp = int(plan[1:])
                            if used + Gp > BUDGET:
                                break
                            s = sig[t]; z = rng.standard_normal(Gp)
                        A = mc.adv_group_std((s * z)[None])[0]
                        phi = ap[t] * z[:, None] * u[None, :] + rng.standard_normal((len(z), D))
                        g = -(A[:, None] * phi).mean(0)
                        t += 1; used += len(z)
                        m = 0.9 * m + 0.1 * g; v = 0.999 * v + 0.001 * g * g
                        x -= (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
                    drifts.append(x @ u); nr.append(t)
                res[plan] = {"drift": float(np.mean(drifts)), "drift_se": float(np.std(drifts) / np.sqrt(reps)), "rounds": float(np.mean(nr))}
            for k in res:
                res[k]["ratio_vs_G4"] = res[k]["drift"] / res["G4"]["drift"]
            out[f"{regime}_{link}"] = res
    return out


def part4():
    """Optimal allocation of n samples across prompts. Mean: Neyman n_p ∝ sigma_p. Gradient (low-SNR Adam, one step
    per prompt): drift ∝ sum_p sqrt(n_p) c_{n_p} rho_p  ->  n_p ∝ rho_p^2 (large-n approximation)."""
    rng = np.random.default_rng(1)
    sig = prompt_scales(rng, 200, 1.0)
    rho = np.abs(rng.standard_normal(200))
    B = 800
    def var_mean(n):
        return float(np.sum(sig ** 2 / n) / 200 ** 2)
    def drift(n):
        return float(np.sum(np.sqrt(n) * rho))
    uni = np.full(200, B / 200)
    ney = B * sig / sig.sum()
    grad = B * rho ** 2 / np.sum(rho ** 2)
    return {"var_of_mean": {"uniform": var_mean(uni), "neyman_sigma": var_mean(ney), "rho2": var_mean(grad)},
            "drift_sum_sqrt_n_rho": {"uniform": drift(uni), "neyman_sigma": drift(ney), "rho2": drift(grad)},
            "note": "independent sigma_p (InvGamma CV 1) and rho_p (|N(0,1)|); continuous n, illustration only"}


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    import json
    pj = json.load(open(mc.OUT / "real_logs_empirical_pool.json", encoding="utf-8"))["pools"]
    pool = np.array(pj["ddpo"]["z"])
    res = {"selection_bias": part1(rng, pool), "adam_budget_drift": part3(rng), "allocation": part4()}
    mc.write_json("mc_adaptive_g", res, SEED, mc.SYN, t0)
    print(f"mc_adaptive_g done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
