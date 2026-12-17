"""Study 2, Monte Carlo (advantage level and variance-estimation level), all G x estimators x scenarios.

For each scenario and G in {2,4,8,16,32}:
  * advantage metrics vs the raw oracle A* = r - E[r|p] and the standardised oracle Z* = A*/sigma_p
    (rho2 = 1 - fair MSE, raw MSE, bias, error variance, sign accuracy), 10 chunk-SEs;
  * variance-estimation metrics of the scale estimators behind the SD-normalised estimators
    (Var(log sigma_hat - log sigma), i.e. log-scale MSE after the best global constant), to separate
    "best variance estimator" from "best policy-gradient estimator".
EB/pooled hyper-parameters are fitted on an independent calibration draw of 20,000 groups (limma, Gaussian
assumption), mimicking a lagged running fit.  Fixed seeds.  Output: results/mc_advantage.json (+ .csv).

Run: python mc_advantage.py            (about 1-2 min on the laptop CPU)
"""
import csv
import json
import math
import time
from pathlib import Path

import numpy as np

import advlib as L

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
GS = [2, 4, 8, 16, 32]
S0SQ = 0.123            # limma s0^2 of the old-RM 30-s fit (REAL_DATA_ESTIMATORS.md section 3)

# name: (noise law, link h, q, d0)
SCENARIOS = {
    "calib_gauss_d16": ("gauss", "linear", 1.0, 16.0),     # old-RM-calibrated heterogeneity, Gaussian
    "homo_gauss": ("gauss", "linear", 1.0, math.inf),
    "hetero_gauss_d4": ("gauss", "linear", 1.0, 4.0),       # strongly heteroscedastic prompts
    "t5_d16": ("t5", "linear", 0.5, 16.0),                 # heavy tails (half the variance t5)
    "leftskew_d16": ("halfnormal_left", "linear", 0.5, 16.0),  # mild left skew (reward skewness -0.35; real pooled -0.25)
    "strongskew_d16": ("gauss", "lognormal_left", 1.0, 16.0),  # stress test: lognormal(1) mirror, skewness -6.2
}


def draw_rewards(n, G, noise, h, q, d0, rng):
    sig = np.sqrt(L.sample_sigma2(n, d0, S0SQ, rng))
    hf, _ = L.h_fun(h)
    u = rng.standard_normal((n, G))
    eta = L.noise_draw(noise, (n, G), rng)
    a_star = sig[:, None] * (math.sqrt(q) * hf(u) + math.sqrt(1 - q) * eta)
    mu = rng.normal(0, 0.2, n)                      # prompt effect (irrelevant: location equivariance)
    return mu[:, None] + a_star, a_star, sig


def scale_estimates(R, s2p, d0):
    """sigma_hat of the scale estimators (positive multiples do not matter for the log-scale loss)."""
    G = R.shape[1]
    s1 = R.std(1, ddof=1)
    med = np.median(R, 1, keepdims=True)
    mad = L.MAD_K * np.median(np.abs(R - med), 1)
    out = {"per_group_sd(current)": s1, "mad": mad,
           "eb_limma": np.sqrt((d0 * s2p + (G - 1) * s1 ** 2) / (d0 + G - 1)) if np.isfinite(d0) else np.full_like(s1, math.sqrt(s2p)),
           "pooled": np.full_like(s1, math.sqrt(s2p))}
    return out


def logscale_loss(sh, sig):
    ok = sh > 0
    d = np.log(sh[ok]) - np.log(sig[ok])
    return float(d.var()), float(1 - ok.mean())


def run_cell(name, G, seed):
    noise, h, q, d0 = SCENARIOS[name]
    rng = np.random.default_rng(seed)
    Rc, _, _ = draw_rewards(20000, G, noise, h, q, d0, rng)
    s2c = Rc.var(1, ddof=1)
    d0_hat, s0_hat = L.limma_fit(s2c, G - 1)
    s2_pool = float(s2c.mean())
    n = int(1_600_000 // G)
    R, A, sig = draw_rewards(n, G, noise, h, q, d0, rng)
    Z = A / sig[:, None]
    est = L.estimator_suite(R, s2_prior=s2_pool, d0=None, sigma=sig)
    est["pooled"] = L.pooled(R, s2_pool)
    est["eb_limma"] = L.eb_shrunk(R, s0_hat, d0_hat) if np.isfinite(d0_hat) else L.pooled(R, s0_hat)
    chunks = np.array_split(np.arange(n), 10)
    res = {}
    for k, Ah in est.items():
        row = {}
        for tname, O in (("A", A), ("Z", Z)):
            vals = [L.adv_metrics(Ah[c], O[c]) for c in chunks]
            for m in vals[0]:
                arr = np.array([v[m] for v in vals])
                row[f"{tname}_{m}"] = float(arr.mean())
                row[f"{tname}_{m}_se"] = float(arr.std(ddof=1) / math.sqrt(len(arr)))
        res[k] = row
    scl = {}
    for k, sh in scale_estimates(R, s0_hat if np.isfinite(d0_hat) else s2_pool, d0_hat).items():
        loss, frac0 = logscale_loss(sh, sig)
        scl[k] = {"logscale_mse": loss, "frac_zero": frac0}
    scl["oracle_sigma"] = {"logscale_mse": 0.0, "frac_zero": 0.0}
    return {"scenario": name, "G": G, "n_groups": n, "fit_d0": d0_hat, "fit_s0sq": s0_hat, "pooled_s2": s2_pool,
            "true_d0": d0, "H_true": L.H_of_d0(d0), "estimators": res, "scale_estimators": scl}


def main():
    t0 = time.time()
    OUT.mkdir(exist_ok=True)
    cells = []
    for si, name in enumerate(SCENARIOS):
        for G in GS:
            cells.append(run_cell(name, G, seed=1000 * si + G))
            print(f"{name:18s} G={G:2d} done {time.time() - t0:6.1f}s  fit d0={cells[-1]['fit_d0']:.2f}", flush=True)
    with open(OUT / "mc_advantage.json", "w", encoding="utf8") as f:
        json.dump({"script": "mc_advantage.py", "seconds": time.time() - t0, "s0sq": S0SQ,
                   "scenarios": {k: list(map(str, v)) for k, v in SCENARIOS.items()}, "cells": cells},
                  f, indent=1, default=L.json_default)
    with open(OUT / "mc_advantage.csv", "w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(["scenario", "G", "estimator", "rho2_A", "se", "rho2_Z", "se", "raw_mse_A", "sign_acc", "bias_A"])
        for c in cells:
            for k, r in c["estimators"].items():
                w.writerow([c["scenario"], c["G"], k, f"{r['A_rho2']:.5f}", f"{r['A_rho2_se']:.5f}", f"{r['Z_rho2']:.5f}",
                            f"{r['Z_rho2_se']:.5f}", f"{r['A_raw_mse']:.4f}", f"{r['A_sign_acc']:.4f}", f"{r['A_bias']:.2e}"])
    print("total", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
