"""Study 2, Monte Carlo at the GRADIENT level (vector score model, advlib.ScoreModel), all G x estimators.

Per update: B = 8 prompts x G rollouts; S ~ N(0, I_D); r = mu + sigma_p (sqrt(q) h(w_p.S) + sqrt(1-q) eta).
Exact targets (Stein): raw  g_A = mean_p grad J_p ;  standardised  g_Z = mean_p grad J_p / sigma_p.
For each prompt set the update gradient g_hat = (1/B) sum_p (1/G) sum_i A_pi S_pi is replicated n_rep times;
metrics (advlib.grad_metrics): rho2 = 1 - fair MSE, direction bias cos(E g_hat, target), SNR, per-update cosine,
raw MSE; mean and SE over prompt sets.  Local ESS ratio vs current = (rho2/(1-rho2)) ratio (paired: all
estimators see the same rollouts).

Regime run here: "coupled" (finite signal): D = 16, q and link as in mc_advantage.SCENARIOS, i.e. the reward is a
strong low-dimensional function of the score, per-update SNR reaches O(1) at G >= 16, prompt directions are random
unit vectors in R^16 (|cos| ~ 0.25, between the parallel and orthogonal geometries), gradient magnitude ~ sigma_p
(gamma = 1).  It is a finite-signal stress test.  The weak-signal limit and the two pure geometries are computed
exactly (no score simulation) in weak_limit_geometry.py.  (A first "weak" variant with D = 4 < B = 8 was dropped
after a diagnostic: with D < B the prompt directions overlap strongly and the result is driven by the geometry,
which is what weak_limit_geometry.py isolates; see RECORD.md section 7.)
Fixed seeds.  Output: results/mc_gradient.json (+ .csv).   Run: python mc_gradient.py   (about 2.5 min)
"""
import csv
import json
import math
import time
from pathlib import Path

import numpy as np

import advlib as L
from mc_advantage import S0SQ, SCENARIOS

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
GS = [2, 4, 8, 16, 32]
B = 8
WEAK_NOISE = {"calib_gauss_d16": "gauss", "homo_gauss": "gauss", "hetero_gauss_d4": "gauss", "t5_d16": "t5",
              "leftskew_d16": "mix_leftskew", "strongskew_d16": "lognormal_left"}
REGIMES = {"coupled": {"D": 16, "n_rep": 1000, "chunks": 1, "n_sets": 30}}


def scenario_params(name, regime):
    noise, h, q, d0 = SCENARIOS[name]
    if regime == "weak":
        return WEAK_NOISE[name], "linear", REGIMES["weak"]["q"], d0
    return noise, h, q, d0


def run_cell(name, regime, G, seed):
    noise, h, q, d0 = scenario_params(name, regime)
    cfg = REGIMES[regime]
    model = L.ScoreModel(D=cfg["D"], q=q, h=h, noise=noise, d0=d0, s0sq=S0SQ, rho_w=0.0, seed=seed)
    sigc, wc = model.prompts(4000)
    rc, _ = model.rollouts(sigc, wc, G, 5)
    s2c = rc.transpose(1, 0, 2).reshape(-1, G).var(1, ddof=1)
    d0_hat, s0_hat = L.limma_fit(s2c, G - 1)
    s2_pool = float(s2c.mean())
    acc = {}
    for _ in range(cfg["n_sets"]):
        sig, w = model.prompts(B)
        mu = model.rng.normal(0, 0.2, B)
        gJ = model.grad_J(sig, w)
        tA, tZ = gJ.mean(0), (gJ / sig[:, None]).mean(0)
        ghs = {}
        for _c in range(cfg["chunks"]):
            r, S = model.rollouts(sig, w, G, cfg["n_rep"], mu=mu)
            R2 = r.reshape(-1, G)
            est = L.estimator_suite(R2, s2_prior=s2_pool, sigma=np.tile(sig, cfg["n_rep"]))
            est["eb_limma"] = L.eb_shrunk(R2, s0_hat, d0_hat) if np.isfinite(d0_hat) else L.pooled(R2, s0_hat)
            for k, A in est.items():
                ghs.setdefault(k, []).append(L.update_gradients(A.reshape(cfg["n_rep"], B, G), S))
        for k, lst in ghs.items():
            gh = np.concatenate(lst)
            for tn, t in (("A", tA), ("Z", tZ)):
                for mk, mv in L.grad_metrics(gh, t).items():
                    acc.setdefault(k, {}).setdefault(f"{tn}_{mk}", []).append(mv)
    res = {}
    for k, d in acc.items():
        res[k] = {mk: float(np.mean(v)) for mk, v in d.items()}
        res[k].update({mk + "_se": float(np.std(v, ddof=1) / math.sqrt(len(v))) for mk, v in d.items()})
    for tn in ("A", "Z"):
        ref = L.local_ess(res["current"][f"{tn}_rho2"])
        for k in res:
            res[k][f"{tn}_ess_vs_current"] = L.local_ess(res[k][f"{tn}_rho2"]) / ref
            # paired per-set ratio (less MC noise than the ratio of means)
            num = np.array([L.local_ess(x) for x in acc[k][f"{tn}_rho2"]])
            den = np.array([L.local_ess(x) for x in acc["current"][f"{tn}_rho2"]])
            rr = num / den
            res[k][f"{tn}_ess_vs_current_paired_mean"] = float(rr.mean())
            res[k][f"{tn}_ess_vs_current_paired_se"] = float(rr.std(ddof=1) / math.sqrt(len(rr)))
    return {"scenario": name, "regime": regime, "G": G, "B": B, "D": cfg["D"], "q": q, "noise": noise, "h": h,
            "n_rep": cfg["n_rep"] * cfg["chunks"], "n_sets": cfg["n_sets"], "fit_d0": d0_hat, "fit_s0sq": s0_hat,
            "pooled_s2": s2_pool, "estimators": res}


def main():
    t0 = time.time()
    OUT.mkdir(exist_ok=True)
    cells = []
    for ri, regime in enumerate(REGIMES):
        for si, name in enumerate(SCENARIOS):
            for G in GS:
                cells.append(run_cell(name, regime, G, seed=7000 + 1000 * ri + 100 * si + G))
                c = cells[-1]["estimators"]
                print(f"{regime:7s} {name:16s} G={G:2d} {time.time() - t0:6.1f}s  rho2_A cur {c['current']['A_rho2']:.4f} "
                      f"mean {c['mean']['A_rho2']:.4f} eb {c['eb_limma']['A_rho2']:.4f} | ESS_Z eb/cur "
                      f"{c['eb_limma']['Z_ess_vs_current_paired_mean']:.3f} mean/cur {c['mean']['Z_ess_vs_current_paired_mean']:.3f}",
                      flush=True)
    with open(OUT / "mc_gradient.json", "w", encoding="utf8") as f:
        json.dump({"script": "mc_gradient.py", "seconds": time.time() - t0, "regimes": REGIMES, "cells": cells}, f,
                  indent=1, default=L.json_default)
    with open(OUT / "mc_gradient.csv", "w", newline="", encoding="utf8") as f:
        wr = csv.writer(f)
        wr.writerow(["regime", "scenario", "G", "estimator", "rho2_A", "se", "cosbias_A", "snr_A", "ess_A_vs_cur_paired",
                     "se", "rho2_Z", "se", "cosbias_Z", "ess_Z_vs_cur_paired", "se"])
        for c in cells:
            for k, r in c["estimators"].items():
                wr.writerow([c["regime"], c["scenario"], c["G"], k] + [f"{r[x]:.5f}" for x in
                            ("A_rho2", "A_rho2_se", "A_cos_bias", "A_snr", "A_ess_vs_current_paired_mean",
                             "A_ess_vs_current_paired_se", "Z_rho2", "Z_rho2_se", "Z_cos_bias",
                             "Z_ess_vs_current_paired_mean", "Z_ess_vs_current_paired_se")])
    print("total", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
