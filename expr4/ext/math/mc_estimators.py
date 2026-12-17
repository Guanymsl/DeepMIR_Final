"""MATH §4 (Study 2): advantage estimators under heteroscedastic prompts. SYNTHETIC MONTE CARLO, not training evidence.

Generative model per run (200 rounds, G = 4, one prompt per round):
  sigma_p^2 ~ InvGamma(mean 1, CV c_het)   (c_het = 0, the real-log estimate 0.38, and 1.0)
  R_i = mu_p + sigma_p eps_i,   eps ~ normal | t3 | empirical M3 residual shape (real logs, DDPO pool)
  optional non-stationarity: sigma_p doubles for rounds 151-200 (NFT-like late phase).
Per estimator: c_std = E[A z_std] (z_std = eps), c_raw = E[A (R - mu_p)] / rms(sigma), E[A^2],
ESS_std = G c_std^2 / E[A^2], ESS_raw = G c_raw^2 / E[A^2], CV of sum_i A_i^2 per round (step-size variability),
and the scale-estimator error Var(log sigma_hat - log sigma_p) (Adam-relevant, offset-free) plus its MSE.
"""
from __future__ import annotations

import json
import time

import numpy as np

import mc_common as mc

SEED = 2718
G, ROUNDS, RUNS = 4, 200, 400


def scale_of(name, R, pool):
    s_pop = R.std(1)
    if name == "group_std":
        return s_pop
    if name in ("pooled",):
        return np.sqrt(pool)
    if name == "loo":
        return np.sqrt(pool) * (G - 1) / G
    if name.startswith("shrink"):
        k = float(name.split("k")[-1]) if "k" in name[6:] else 4.0
        return np.sqrt((k * pool + (G - 1) * R.var(1, ddof=1)) / (k + G - 1))
    if name == "robust":
        med = np.median(R, 1, keepdims=True)
        return 1.4826 * np.median(np.abs(R - med), 1)
    return None


def estimators(R, pool, kappa_hat):
    out = {k: f(R) if k in ("group_std", "rank", "robust") else f(R, pool=pool)
           for k, f in mc.ESTIMATORS.items()}
    out[f"shrink_k{kappa_hat:g}"] = mc.adv_shrink(R, kappa=kappa_hat, pool=pool)
    return out


def run_scenario(rng, shape, c_het, nonstat, pool_emp, kappa_hat, lam=None):
    """lam = None: the target is the reward itself (z_std = eps). lam in (0,1): eps = sqrt(lam) q + sqrt(1-lam) e,
    q ~ N(0,1) is the 'true quality' that drives the feature (target z_std = q) and e (shape) is RM noise."""
    acc = {}
    for _ in range(RUNS):
        if c_het > 0:
            a = 2 + 1 / c_het ** 2
            sig2 = (a - 1) / rng.gamma(a, 1.0, ROUNDS)
        else:
            sig2 = np.ones(ROUNDS)
        if nonstat:
            sig2[150:] *= 4.0
        sig = np.sqrt(sig2)
        if shape == "normal":
            eps = rng.standard_normal((ROUNDS, G))
        elif shape == "t3":
            eps = rng.standard_t(3, (ROUNDS, G)) / np.sqrt(3)
        else:
            eps = (rng.choice(pool_emp, (ROUNDS, G)) - pool_emp.mean()) / pool_emp.std()
        if lam is not None:
            q = rng.standard_normal((ROUNDS, G))
            eps = np.sqrt(lam) * q + np.sqrt(1 - lam) * eps
            target = q
        else:
            target = eps
        mu = 0.4 * rng.standard_normal(ROUNDS)
        R = mu[:, None] + sig[:, None] * eps
        pool = mc.running_pool(R)
        rms = np.sqrt(np.mean(sig2))
        for name, A in estimators(R, pool, kappa_hat).items():
            d = acc.setdefault(name, {"Az": [], "Araw": [], "A2": [], "ssA": [], "lerr": []})
            d["Az"].append((A * target).mean()); d["Araw"].append((A * (R - mu[:, None])).mean() / rms)
            d["A2"].append((A * A).mean()); d["ssA"].append((A * A).sum(1))
            sc = scale_of(name, R, pool)
            if sc is not None:
                d["lerr"].append(np.log(sc + 1e-12) - np.log(sig))
    res = {}
    for name, d in acc.items():
        c, craw, ea2 = np.mean(d["Az"]), np.mean(d["Araw"]), np.mean(d["A2"])
        ss = np.concatenate(d["ssA"])
        r = {"c_std": c, "c_raw": craw, "E_A2": ea2, "ESS_std": G * c * c / ea2, "ESS_raw": G * craw * craw / ea2,
             "cv_sumA2_per_round": float(ss.std() / ss.mean())}
        if d["lerr"]:
            le = np.concatenate(d["lerr"])
            r.update({"logscale_err_var": float(le.var()), "logscale_err_mse": float(np.mean(le ** 2)),
                      "logscale_err_mean": float(le.mean())})
        res[name] = r
    return res


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    pj = json.load(open(mc.OUT / "real_logs_empirical_pool.json", encoding="utf-8"))["pools"]
    real = json.load(open(mc.OUT / "real_logs.json", encoding="utf-8"))
    pool_emp = np.array(pj["ddpo"]["z"])
    c_real = real["ddpo"]["variance"]["normal_theory"]["cv_sigma_p2"]
    kappa_hat = round(real["ddpo"]["variance"]["normal_theory"]["kappa_hat"])
    scen = [("normal", 0.0, False), ("normal", c_real, False), ("normal", 1.0, False), ("t3", 0.0, False),
            ("t3", c_real, False), ("empirical", c_real, False), ("empirical", 0.0, False), ("normal", c_real, True)]
    res = {"kappa_hat_from_real_logs": kappa_hat, "cv_sigma_p2_from_real_logs": c_real,
           "theory_normal_homoscedastic": {"group_std_ESS": G * mc.c_G(G) ** 2, "oracle_known_sigma_ESS": G - 1,
                                           "rank_c": None}}
    for shape, ch, ns in scen:
        key = f"{shape}_cvhet={ch:.2f}" + ("_nonstationary" if ns else "")
        res[key] = run_scenario(rng, shape, ch, ns, pool_emp, kappa_hat)
    for shape in ("normal", "t3"):
        res[f"truth_plus_{shape}_noise_lam0.5_cvhet={c_real:.2f}"] = run_scenario(rng, shape, c_real, False, pool_emp,
                                                                              kappa_hat, lam=0.5)
    # does a better sigma estimate imply a better gradient? rank agreement per scenario
    agree = {}
    for key, r in res.items():
        if not isinstance(r, dict) or "group_std" not in r:
            continue
        names = [n for n in r if "logscale_err_var" in r[n]]
        by_err = sorted(names, key=lambda n: r[n]["logscale_err_var"])
        by_ess = sorted(names, key=lambda n: -r[n]["ESS_std"])
        agree[key] = {"best_sigma_estimator": by_err[0], "best_ESS_std": by_ess[0],
                      "best_ESS_raw": max(names, key=lambda n: r[n]["ESS_raw"]), "order_by_sigma_err": by_err,
                      "order_by_ESS_std": by_ess}
    res["sigma_quality_vs_gradient_quality"] = agree
    mc.write_json("mc_estimators", res, SEED, mc.SYN, t0)
    p = mc.plt()
    keys = [k for k in res if isinstance(res[k], dict) and "group_std" in res[k]]
    names = list(res[keys[0]].keys())
    fig, ax = p.subplots(1, 1, figsize=(10, 3.8))
    w = 0.8 / len(names)
    for j, n in enumerate(names):
        ax.bar(np.arange(len(keys)) + j * w, [res[k][n]["ESS_std"] for k in keys], width=w, label=n)
    ax.set_xticks(np.arange(len(keys)) + 0.4); ax.set_xticklabels(keys, rotation=25, ha="right", fontsize=7)
    ax.set_ylabel("ESS (std objective), G = 4"); ax.axhline(3, color="k", ls=":", lw=.8); ax.legend(fontsize=7, ncol=4)
    fig.tight_layout(); fig.savefig(mc.OUT / "mc_estimators.png"); p.close(fig)
    print(f"mc_estimators done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
