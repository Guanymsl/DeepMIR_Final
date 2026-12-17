"""MATH §9 (Study 7): prompt sampling, objective shift and importance weights. SYNTHETIC MONTE CARLO calibrated to the
REAL formal DDPO logs (between-prompt sd of mean M3, within-prompt sd); not training evidence.

Samplers (PREREG): uniform with replacement; difficulty p = 0.8 softmax(-mu_hat/tau) + 0.2/200 with importance weights
w = (1/200)/p clipped to [0.2, 5] and normalised to mean 1 within the run; progress p = 0.8 softmax(|dmu|/tau_p) + 0.2/200
(no IW). Reports: coverage, clipping, IW second moment E_q[w^2] (variance inflation), objective shift
E_q[mu] - E_u[mu], and the share of the progress statistic that is signal rather than G = 4 sampling noise.
"""
from __future__ import annotations

import json
import time

import numpy as np

import mc_common as mc

SEED = 777
P, ROUNDS, G = 200, 200, 4


def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()


def run(rng, kind, mu, sw, true_progress=0.0):
    seen_mu, last, prev, visits = np.full(P, np.nan), np.full(P, np.nan), np.full(P, np.nan), np.zeros(P, int)
    allR, ps, picks = [], [], []
    drift = np.zeros(P)
    for r in range(ROUNDS):
        gm = np.mean(allR) if allR else 0.0
        tau = np.std(allR) if len(allR) > 1 else 1.0
        if kind == "uniform":
            p = np.full(P, 1 / P)
        elif kind == "difficulty":
            m = np.where(np.isnan(seen_mu), gm, seen_mu)
            p = 0.8 * softmax(-m / tau) + 0.2 / P
        else:
            prog = np.abs(last - prev)
            ok = ~np.isnan(prog)
            fill = np.quantile(prog[ok], 0.9) if ok.sum() >= 2 else 1.0
            prog = np.where(ok, prog, fill)
            taup = np.std(prog[ok]) if ok.sum() >= 2 else 1.0
            p = 0.8 * softmax(prog / max(taup, 1e-6)) + 0.2 / P
        i = rng.choice(P, p=p)
        R = mu[i] + drift[i] + sw * rng.standard_normal(G)
        drift[i] += true_progress * rng.standard_normal()          # per-visit true change (signal of 'progress')
        allR.extend(R.tolist())
        seen_mu[i] = R.mean() if np.isnan(seen_mu[i]) else 0.5 * R.mean() + 0.5 * seen_mu[i]
        prev[i], last[i] = last[i], R.mean()
        visits[i] += 1
        ps.append(p[i]); picks.append(i)
    return np.array(ps), np.array(picks), visits


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    real = json.load(open(mc.OUT / "real_logs.json", encoding="utf-8"))["ddpo"]["variance"]
    sb = float(np.sqrt(max(real["between_prompt_var_anova"], 1e-6)))
    sw = float(np.sqrt(real["pooled_unbiased_var_mean"]))
    res = {"calibration": {"between_prompt_sd": sb, "within_prompt_sd": sw, "source": "real DDPO formal logs (ANOVA)"}}
    for kind in ("uniform", "difficulty", "progress"):
        rows = {"unique": [], "lo_clip": [], "hi_clip": [], "Ew2": [], "ess_frac": [], "pmax": [], "shift": [], "kl_qu": []}
        for _ in range(150):
            mu = sb * rng.standard_normal(P)
            ps, picks, visits = run(rng, kind, mu, sw)
            w_raw = (1 / P) / ps
            w = np.clip(w_raw, 0.2, 5)
            rows["lo_clip"].append(np.mean(w_raw < 0.2)); rows["hi_clip"].append(np.mean(w_raw > 5))
            w = w / w.mean()
            rows["Ew2"].append(np.mean(w ** 2)); rows["ess_frac"].append(w.sum() ** 2 / (len(w) * np.sum(w ** 2)))
            rows["unique"].append(len(set(picks)) / P); rows["pmax"].append(ps.max())
            rows["shift"].append(mu[picks].mean() - mu.mean())
            emp = visits / visits.sum()
            nz = emp > 0
            rows["kl_qu"].append(float(np.sum(emp[nz] * np.log(emp[nz] * P))))
        res[kind] = {k: {"mean": float(np.mean(v)), "q05": float(np.quantile(v, .05)), "q95": float(np.quantile(v, .95))}
                     for k, v in rows.items()}
        res[kind]["shift_in_units_of_between_sd"] = res[kind]["shift"]["mean"] / sb
    # objective shift with IW: E_q[w mu] vs E_u[mu] (bias left after clipping + normalisation)
    bias = []
    for _ in range(150):
        mu = sb * rng.standard_normal(P)
        ps, picks, _ = run(rng, "difficulty", mu, sw)
        w = np.clip((1 / P) / ps, 0.2, 5); w /= w.mean()
        bias.append(np.mean(w * mu[picks]) - mu.mean())
    res["difficulty_IW_residual_shift"] = {"mean": float(np.mean(bias)), "sd_across_runs": float(np.std(bias)),
                                           "unweighted_shift_mean": res["difficulty"]["shift"]["mean"]}
    # progress statistic: signal share when the true per-visit change has sd 0.02 (generous) vs noise of G = 4 means
    noise_sd = sw * np.sqrt(2 / G)
    res["progress_signal_share"] = {f"true_change_sd={tp}": tp ** 2 / (tp ** 2 + noise_sd ** 2) for tp in (0.005, 0.02, 0.05)}
    res["progress_signal_share"]["noise_sd_of_dmu"] = float(noise_sd)
    # under group-standardised advantages the per-round gradient norm is ~prompt independent (sum A^2 = G), so the
    # variance-optimal proposal for an IW estimate of the uniform objective is ~uniform: E_q[w^2] >= 1 is pure cost
    res["note"] = ("E_q[w^2] is the variance inflation of the IW estimator when per-round gradient norms are prompt-"
                   "independent; the expected (IW) direction is the uniform one up to the clip/normalisation residual")
    mc.write_json("mc_importance", res, SEED, mc.SYN + " (calibrated to REAL DDPO log moments)", t0)
    print(f"mc_importance done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
