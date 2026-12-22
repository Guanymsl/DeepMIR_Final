"""Phase 2 Q1: model ladder for the DDPO / DiffusionNFT drift gap, fitted on seed 42, validated on seeds 43 / 44.

Inputs (all committed, derived read-only from the lab checkpoints; see real/extract_b3.py):
  real/data/b3_velocity.csv         fixed Base-bank velocity MSE Y per (run, round, prompt, timestep)
  real/data/drift_geometry_slim.json  LoRA distance, A/B split, weight-space ||dW||^2, segment norms / cosines and the
                                    saved AdamW moments of every checkpoint
  real/data/train_log_stats.json    grad-norm / advantage statistics from training_log.csv
Target: Y at round 200 (bank inputs). Fit set = seed 42 (NFT R03, DDPO formal). Test set = NFT s43 / s44 and DDPO
s43-s46 at r200 (primary), and the r50 / r100 checkpoints of the test runs (secondary, time generalisation).
Keep rule (written before the rung comparison was run, after rough hand calculations of L2b and L4; not fully blind):
a rung is kept if it lowers the primary test error (mean |ln(pred / obs)|) by >= 0.02, or lowers the secondary error by
>= 0.05 without raising the primary by > 0.02.
"""
from __future__ import annotations

import csv
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from math_analysis.common import save  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA = HERE / "real" / "data"
B1, B2, EPS, WD = 0.9, 0.999, 1e-8, 0.01
N15 = 5_505_024
LR = {"nft": 1e-4, "ddpo": 6e-4}
CELL2RUN = {"P2_B3_BANK_nft_s42_R03": "nft_s42_R03", "P2_B3_BANK_nft_s43": "nft_s43", "P2_B3_BANK_nft_s44": "nft_s44",
            "P2_B3_DDPO_s42_formal": "ddpo_s42_formal", "P2_B3_DDPO_s42_R04": "ddpo_s42_R04",
            "P2_B3_DDPO_s43_u600": "ddpo_s43", "P2_B3_DDPO_s44_u600": "ddpo_s44", "P2_B3_DDPO_s45_b04": "ddpo_s45",
            "P2_B3_DDPO_s46_b04": "ddpo_s46"}
FIT = ["nft_s42_R03", "ddpo_s42_formal"]
TEST = ["nft_s43", "nft_s44", "ddpo_s43", "ddpo_s44", "ddpo_s45", "ddpo_s46"]
M1_CEILING = 4.457  # Phase 1 M4-D limit gamma -> inf (results/m4_snr_kl.json part D)


# ---------------------------------------------------------------- data
def load():
    Y = defaultdict(list)
    Yj = defaultdict(list)
    for r in csv.DictReader(open(DATA / "b3_velocity.csv", encoding="utf-8")):
        if r["inputs"] != "bank" or r["mse_sde"] in ("", None) or r["cell"] not in CELL2RUN:
            continue
        run = CELL2RUN[r["cell"]]
        Y[(run, int(r["round"]))].append(float(r["mse_sde"]))
        Yj[(run, int(r["round"]), int(r["j"]))].append(float(r["mse_sde"]))
    Y = {k: float(np.mean(v)) for k, v in Y.items()}
    Yj = {k: float(np.mean(v)) for k, v in Yj.items()}
    G = json.load(open(DATA / "drift_geometry_slim.json", encoding="utf-8"))
    L = json.load(open(DATA / "train_log_stats.json", encoding="utf-8"))
    return Y, Yj, G, L


def method(run):
    return "ddpo" if "ddpo" in run else "nft"


# ---------------------------------------------------------------- Monte Carlo: AdamW on pure noise
def adam_noise_mc(T=200, n=40_000, seeds=4, scale_kind="white", lr_real=6e-4):
    """E||theta_T - theta_0||^2 / (lr^2 T n) for AdamW driven by zero-mean noise (real betas / eps). Displacement is
    tracked in units of lr (q = theta / lr), so decoupled weight decay enters as the factor (1 - lr_real * wd) per
    step (6e-6 for DDPO: negligible over 200 steps). Also returns the checkpoint statistics of the moments."""
    lr = 1.0
    out = {t: [] for t in (50, 100, 150, 200)}
    cons, step = [], []
    for s in range(seeds):
        rng = np.random.default_rng(1000 + s)
        p = np.zeros(n); m = np.zeros(n); v = np.zeros(n)
        if scale_kind == "lognormal1":
            sc = np.exp(rng.standard_normal(T))
        elif scale_kind == "timestep_mix":
            # per-round gradient scale ~ sum over 16 sampled timesteps of b_k / sigma_k (DDPO score weights), K = 50
            from math_analysis.common import flow_sde_coeffs
            co = flow_sde_coeffs(50, 0.7, 1.0)
            w = np.abs(np.asarray(co["b"], float)) / np.maximum(np.asarray(co["sigma"], float), 1e-12)
            w = w[np.isfinite(w) & (w > 0)]
            sc = np.array([np.sqrt(np.sum(rng.choice(w, 16) ** 2)) for _ in range(T)])
        else:
            sc = np.ones(T)
        for t in range(1, T + 1):
            if scale_kind == "t3":
                g = rng.standard_t(3, n) * 1e-6
            else:
                g = rng.standard_normal(n) * sc[t - 1] * 1e-6
            m = B1 * m + (1 - B1) * g
            v = B2 * v + (1 - B2) * g * g
            mh = m / (1 - B1 ** t); vh = v / (1 - B2 ** t)
            p = p * (1 - lr_real * WD) - lr * mh / (np.sqrt(vh) + EPS)
            if t in out:
                out[t].append(float((p ** 2).mean() / (lr ** 2 * t)))
        u = mh / (np.sqrt(vh) + EPS)
        cons.append(float(np.abs(u).mean())); step.append(float(np.sqrt((u ** 2).mean())))
    return {"c_n": {t: float(np.mean(v)) for t, v in out.items()},
            "c_n_sd_over_seeds": {t: float(np.std(v)) for t, v in out.items()},
            "consistency": float(np.mean(cons)), "step_rms": float(np.mean(step))}


def consistency_curve(snrs=(0, .05, .1, .2, .3, .5, .75, 1, 1.5, 2, 3, 5), T=200, n=20_000):
    """Mean |m_hat| / sqrt(v_hat) and mean signed step along the signal for constant signal + white noise."""
    res = {}
    for s in snrs:
        rng = np.random.default_rng(7)
        m = np.zeros(n); v = np.zeros(n)
        for t in range(1, T + 1):
            g = (rng.standard_normal(n) + s) * 1e-6
            m = B1 * m + (1 - B1) * g; v = B2 * v + (1 - B2) * g * g
        mh = m / (1 - B1 ** T); vh = v / (1 - B2 ** T)
        u = mh / np.sqrt(vh)
        res[s] = {"consistency": float(np.abs(u).mean()), "signed_step": float(u.mean())}
    return res


# ---------------------------------------------------------------- rungs
def err(pred, obs):
    return math.log(pred / obs)


def evaluate(pred_fn, Y, G, label):
    rows = {}
    for run in FIT + TEST:
        for r in (50, 100, 200):
            if (run, r) in Y and Y[(run, r)] > 0:
                p = pred_fn(run, r)
                if p is not None and p > 0:
                    rows[f"{run}@{r}"] = {"pred": p, "obs": Y[(run, r)], "ln_err": err(p, Y[(run, r)])}
    prim = [abs(rows[f"{x}@200"]["ln_err"]) for x in TEST if f"{x}@200" in rows]
    sec = [abs(rows[f"{x}@{r}"]["ln_err"]) for x in TEST for r in (50, 100) if f"{x}@{r}" in rows]
    fit = [rows[f"{x}@200"]["ln_err"] for x in FIT if f"{x}@200" in rows]
    ratio = {}
    for s, (nr, dr) in {"s42": ("nft_s42_R03", "ddpo_s42_formal"), "s43": ("nft_s43", "ddpo_s43"),
                        "s44": ("nft_s44", "ddpo_s44")}.items():
        if f"{nr}@200" in rows and f"{dr}@200" in rows:
            ratio[s] = {"pred": rows[f"{nr}@200"]["pred"] / rows[f"{dr}@200"]["pred"],
                        "obs": Y[(nr, 200)] / Y[(dr, 200)]}
    return {"label": label, "rows": rows, "fit_ln_err": fit, "primary_test_mean_abs_ln_err": float(np.mean(prim)),
            "secondary_test_mean_abs_ln_err": float(np.mean(sec)) if sec else None,
            "nft_s43_ln_err": rows.get("nft_s43@200", {}).get("ln_err"),
            "nft_s44_ln_err": rows.get("nft_s44@200", {}).get("ln_err"), "ratio_same_seed": ratio}


def dist(G, run, r):
    return G["runs"][run]["rounds"][str(r)]["dist"] if str(r) in G["runs"][run]["rounds"] else None


def main(quick=False):
    t0 = time.time()
    Y, Yj, G, L = load()
    out = {"data": {}, "mc": {}, "rungs": {}, "geometry": {}, "predictions_pending": {}}
    # ---------------- MC noise floor
    n = 10_000 if quick else 40_000
    mc = {k: adam_noise_mc(n=n, scale_kind=k) for k in ("white", "lognormal1", "t3", "timestep_mix")}
    out["mc"]["adam_noise"] = mc
    out["mc"]["consistency_curve"] = consistency_curve(n=5_000 if quick else 20_000)
    cn = {int(t): v for t, v in mc["white"]["c_n"].items()}
    cn_band = {int(t): (min(m["c_n"][t] for m in mc.values()), max(m["c_n"][t] for m in mc.values())) for t in mc["white"]["c_n"]}

    def dn2(run, r, c=None):
        lr = LR[method(run)] if run in G["runs"] else None
        if run.startswith("P2_Q4_low"):
            lr = 4e-5
        elif run.startswith("P2_Q4"):
            lr = 1e-4
        return (c or cn)[r] * lr ** 2 * r * G["runs"][run]["n_params"]

    # ---------------- observed data table
    for run in G["runs"]:
        rr = G["runs"][run]["rounds"]
        last = str(max(int(k) for k in rr))
        a = rr[last]["adam"]
        row = {"last_round": int(last), "d": rr[last]["dist"], "dA": rr[last]["dist_A"], "dB": rr[last]["dist_B"],
               "dW2": rr[last]["dW2"], "PR_modules": rr[last]["dW_participation_ratio"],
               "consistency": a.get("consistency_mean"), "step_rms_over_lr": a.get("state_step_rms_over_lr"),
               "grad_rms": a.get("grad_rms"), "cos_momentum_vs_drift": a.get("cos_momentum_vs_drift"),
               "seg_cos": [s["cos"] for s in G["runs"][run]["segment_cos_param"]],
               "n_params": G["runs"][run]["n_params"], "lr": a.get("lr")}
        try:
            row["d2_over_dn2"] = row["d"] ** 2 / (cn[int(last)] * a["lr"] ** 2 * int(last) * row["n_params"])
        except (KeyError, TypeError):
            row["d2_over_dn2"] = None
        for r in (50, 100, 200):
            if (run, r) in Y:
                row[f"Y_r{r}"] = Y[(run, r)]
        out["data"][run] = row

    # ---------------- L1: 1-D analytic (Phase 1 M4-D ceiling): ratio only
    l1 = {}
    for s, (nr, dr) in {"s42": ("nft_s42_R03", "ddpo_s42_formal"), "s43": ("nft_s43", "ddpo_s43"),
                        "s44": ("nft_s44", "ddpo_s44")}.items():
        obs = Y[(nr, 200)] / Y[(dr, 200)]
        l1[s] = {"pred_ratio_max": M1_CEILING, "obs": obs, "ln_err": err(M1_CEILING, obs)}
    m1 = json.load(open(HERE / "results" / "m1_ddpo_nft.json", encoding="utf-8"))["D_adam_sim"]["arms"]
    pchk = {}
    for arm, runs in (("ddpo_formal", ["ddpo_s42_formal", "ddpo_s43", "ddpo_s44", "ddpo_s45", "ddpo_s46"]),
                      ("nft_formal", ["nft_s42_R03", "nft_s43", "nft_s44"]),
                      ("nft_c1", ["P2_Q4_high_strong_s43_u200", "P2_Q4_high_strong_s44_u200"])):
        a = m1[arm]
        pred_d = math.sqrt((a["drift_over_eta"] ** 2 + a["rw_sd_over_eta"] ** 2) * a["eta"] ** 2 * N15)
        pchk[arm] = {"M1D_pred_dist": pred_d, "measured_dist": [dist(G, x, 200) for x in runs],
                     "M1D_rw_shrink": a["rw_sd_over_eta"] ** 2 / (cn[200] * 200),
                     "measured_d2_over_dn2": [dist(G, x, 200) ** 2 / dn2(x, 200) for x in runs],
                     "inputs": {"rho": a["rho"], "k_param_units": a["k"], "eta": a["eta"]}}
    out["rungs"]["L1_1D_analytic"] = {"assumption": "one coordinate, per-update SNR + OU pull (Phase 1 M4-D), gamma -> inf",
                                      "ratio": l1, "free_params": 0, "parameter_distance_check": pchk}

    # ---------------- L2: multi-D linear, isotropic, shared sensitivity Y = a d^2 (a from s42 pair, log-LS)
    a2 = math.exp(np.mean([math.log(Y[(x, 200)] / dist(G, x, 200) ** 2) for x in FIT]))
    out["rungs"]["L2_linear_isotropic"] = evaluate(lambda run, r: a2 * dist(G, run, r) ** 2, Y, G,
                                                   "Y = a ||dtheta||^2, one a for both methods")
    # L2w: weight space isotropic
    dW2 = lambda run, r: G["runs"][run]["rounds"][str(r)]["dW2"]
    aw = math.exp(np.mean([math.log(Y[(x, 200)] / dW2(x, 200)) for x in FIT]))
    out["rungs"]["L2w_weight_space_isotropic"] = evaluate(lambda run, r: aw * dW2(run, r), Y, G,
                                                          "Y = a ||B A - B0 A0||_F^2 (LoRA product), one a")
    # L2b: method-specific sensitivity (descriptive baseline, 2 params)
    am = {method(x): Y[(x, 200)] / dist(G, x, 200) ** 2 for x in FIT}
    out["rungs"]["L2b_linear_method_specific"] = evaluate(lambda run, r: am[method(run)] * dist(G, run, r) ** 2, Y, G,
                                                          "Y = a_method ||dtheta||^2 (descriptive, no mechanism)")
    out["rungs"]["L2b_linear_method_specific"]["a_nft_over_a_ddpo"] = am["nft"] / am["ddpo"]

    # ---------------- L3: stochastic model under SGD scaling (gradient covariance sets the noise displacement)
    l3 = {}
    for run in FIT + TEST:
        st = L.get({"nft_s42_R03": "nft_s42_R03"}.get(run, run), {})
        g = [v for k, v in st.items() if k.startswith("grad_norm_median") and v is not None]
        if g:
            gmax = max(g)
            lr = LR[method(run)]
            l3[run] = {"sgd_upper_bound_dist": lr * 200 * gmax, "measured_dist": dist(G, run, 200),
                       "log10_gap": math.log10(dist(G, run, 200) / (lr * 200 * gmax))}
    out["rungs"]["L3_stochastic_sgd_scaling"] = {
        "assumption": "noise and signal displacements scale with the measured gradient (plain SGD); upper bound "
                      "lr * T * max median grad norm (all steps aligned, pre-clip norm)", "runs": l3}

    # ---------------- L3b: gradient covariance under Adam preconditioning, heterogeneous coordinates (no fit)
    # Per coordinate, the noise-driven AdamW walk is shortened by phi_i = (sqrt(v_i) / (sqrt(v_i) + eps))^2 (eps-dominated
    # or inactive coordinates barely move); with per-coordinate scales taken from the real exp_avg_sq at r50-r200,
    # the pure-noise prediction is d^2 / d_n^2 = time-average of E_i[phi_i] / phi_MC, where phi_MC = (1e-6 / (1e-6 + eps))^2
    # = .980 is the eps shrink already inside c_n (the MC uses gradients of 1e-6; review rev 2, N1). This is a within-run
    # consistency check of the pure-noise mechanism (v_hat and d come from the same run), not an out-of-sample forecast.
    # Given the gradient sequences, AdamW is coordinate-wise (global clipping never binds here: max_grad_norm 1.0 against
    # gradient norms <= .043), so cross-coordinate covariance enters ||dtheta||^2 only through the dynamics, which the
    # measured per-coordinate scales already contain. Temporal correlation within a coordinate is assumed white.
    # The pure-noise point prediction of kappa is kappa_0 * E_i[sqrt(phi_i)], kappa_0 = MC consistency / sqrt(phi_MC);
    # kappa_0 * sqrt(E_i[phi_i]) is only its Jensen envelope (not a bound on the measurement).
    PHI_MC = (1e-6 / (1e-6 + EPS)) ** 2
    kappa0 = float(mc["white"]["consistency"]) / math.sqrt(PHI_MC)
    probe_p = DATA / "adam_state_probe.json"
    if probe_p.exists():
        probe = json.load(open(probe_p, encoding="utf-8"))["runs"]
        l3b = {}
        for run, rec in probe.items():
            if run not in out["data"] or out["data"][run].get("d2_over_dn2") is None:
                continue
            last = out["data"][run]["last_round"]
            rr = [r for r in sorted(rec, key=int) if int(r) <= last]   # align with the round of the measured d
            if not rr:
                continue
            phi = [rec[r]["global"]["eps_shrink"] for r in rr]
            g_last = rec[rr[-1]]["global"]
            l3b[run] = {"rounds_averaged": [int(r) for r in rr],
                        "pred_d2_over_dn2_uncorrected": float(np.mean(phi)),
                        "pred_d2_over_dn2_pure_noise": float(np.mean(phi)) / PHI_MC,
                        "measured_d2_over_dn2": out["data"][run]["d2_over_dn2"],
                        "frac_sqrtv_lt_10eps_r200": rec[rr[-1]]["global"]["frac_sqrtv_lt_10eps"],
                        "frac_abs_u_lt_.01_r200": rec[rr[-1]]["global"]["frac_abs_u_lt_.01"],
                        "kappa_measured_r200": rec[rr[-1]]["global"]["abs_u_mean"],
                        "kappa_point_pred_r200": (float(kappa0 * g_last["E_sqrt_phi"]) if "E_sqrt_phi" in g_last else None),
                        "kappa_jensen_envelope_r200": float(kappa0 * math.sqrt(g_last["eps_shrink"])),
                        "kappa_active_only_r200": rec[rr[-1]]["global"]["abs_u_mean_active"],
                        "s2_excess_active_r200": rec[rr[-1]]["global"]["s2_mean_active"],
                        "modules_mostly_inactive_r200": rec[rr[-1]]["modules_frac_inactive_gt_.5"]}
            l3b[run]["ln_err_d2"] = math.log(l3b[run]["pred_d2_over_dn2_pure_noise"] / l3b[run]["measured_d2_over_dn2"])
            l3b[run]["ln_err_d2_uncorrected"] = math.log(l3b[run]["pred_d2_over_dn2_uncorrected"] / l3b[run]["measured_d2_over_dn2"])
            l3b[run]["residual_ratio_measured_over_pred"] = l3b[run]["measured_d2_over_dn2"] / l3b[run]["pred_d2_over_dn2_pure_noise"]
        noise_runs = [r for r in l3b if r.startswith("ddpo") or "V1D" in r]
        groups = {"ddpo_1.5_5seeds_plus_R04": [r for r in l3b if r.startswith("ddpo")], "V1D": [r for r in l3b if "V1D" in r]}
        by_group = {}
        for gname, rs in groups.items():
            if rs:
                by_group[gname] = {"runs": rs,
                                   "mean_abs_ln_err_corrected": float(np.mean([abs(l3b[r]["ln_err_d2"]) for r in rs])),
                                   "mean_abs_ln_err_uncorrected": float(np.mean([abs(l3b[r]["ln_err_d2_uncorrected"]) for r in rs])),
                                   "mean_abs_ln_err_white_floor": float(np.mean([abs(math.log(1.0 / l3b[r]["measured_d2_over_dn2"])) for r in rs])),
                                   "residual_ratio_range": [float(min(l3b[r]["residual_ratio_measured_over_pred"] for r in rs)),
                                                            float(max(l3b[r]["residual_ratio_measured_over_pred"] for r in rs))]}
        out["rungs"]["L3b_adam_preconditioned_covariance"] = {
            "assumption": "per-coordinate noise scale from the real exp_avg_sq; AdamW diagonal preconditioning with eps; "
                          "pure-noise prediction of d^2/d_n^2 (no fitted constant); targets are parameter-level",
            "phi_MC": PHI_MC, "kappa0": kappa0, "runs": l3b, "by_group": by_group,
            "mean_abs_ln_err_noise_runs": float(np.mean([abs(l3b[r]["ln_err_d2"]) for r in noise_runs])) if noise_runs else None,
            "mean_abs_ln_err_noise_runs_L4_pure_noise": float(np.mean([abs(math.log(1.0 / l3b[r]["measured_d2_over_dn2"])) for r in noise_runs])) if noise_runs else None}

    # ---------------- L4: AdamW noise floor + coherent part, shared (a_c, a_n)
    def decomp(run, r, c=None):
        d2 = dist(G, run, r) ** 2
        n2 = min(d2, dn2(run, r, c))
        return max(d2 - n2, 0.0), n2

    def fit_l4(c=None):
        dc_n, nn_n = decomp("nft_s42_R03", 200, c)
        dc_d, nn_d = decomp("ddpo_s42_formal", 200, c)
        A = np.array([[dc_n, nn_n], [dc_d, nn_d]])
        sol = np.linalg.solve(A, np.array([Y[("nft_s42_R03", 200)], Y[("ddpo_s42_formal", 200)]]))
        return float(sol[0]), float(sol[1])

    ac, an = fit_l4()
    l4 = evaluate(lambda run, r: ac * decomp(run, r)[0] + an * decomp(run, r)[1], Y, G,
                  "Y = a_c d_c^2 + a_n d_n^2, d_n^2 = c_n lr^2 T N (AdamW white-noise walk), shared a_c, a_n")
    l4.update({"a_c": ac, "a_n": an, "a_c_over_a_n": ac / an})
    out["rungs"]["L4_adam_noise_floor"] = l4
    # L4h: heavy-tailed noise variants of c_n (band)
    l4h = {}
    for k in mc:
        ck = {int(t): v for t, v in mc[k]["c_n"].items()}
        a_c, a_n = fit_l4(ck)
        ev = evaluate(lambda run, r: a_c * decomp(run, r, ck)[0] + a_n * decomp(run, r, ck)[1], Y, G, k)
        l4h[k] = {"primary": ev["primary_test_mean_abs_ln_err"], "secondary": ev["secondary_test_mean_abs_ln_err"],
                  "c_n_200": ck[200], "a_c_over_a_n": a_c / a_n}
    out["rungs"]["L4h_heavy_tail_noise"] = {"assumption": "per-round scale mixture / per-coordinate t3 noise in the MC",
                                            "variants": l4h}

    # ---------------- L5: timestep weighting (per-timestep L4, 8 constants fitted on s42)
    js = sorted({k[2] for k in Yj})
    acj, anj = {}, {}
    for j in js:
        dc_n, nn_n = decomp("nft_s42_R03", 200); dc_d, nn_d = decomp("ddpo_s42_formal", 200)
        sol = np.linalg.solve(np.array([[dc_n, nn_n], [dc_d, nn_d]]),
                              np.array([Yj[("nft_s42_R03", 200, j)], Yj[("ddpo_s42_formal", 200, j)]]))
        acj[j], anj[j] = sol
    l5 = evaluate(lambda run, r: float(np.mean([acj[j] * decomp(run, r)[0] + anj[j] * decomp(run, r)[1] for j in js])),
                  Y, G, "per-timestep L4 (j in {4,17,31,43}), averaged like the bank metric")
    prof = {}
    for run in FIT + TEST:
        tot = sum(Yj.get((run, 200, j), 0) for j in js)
        prof[run] = {str(j): Yj.get((run, 200, j), 0) / tot for j in js} if tot else None
    l5["share_by_timestep_r200"] = prof
    l5["ratio_nft_over_ddpo_by_timestep"] = {
        s: {str(j): Yj[(nr, 200, j)] / Yj[(dr, 200, j)] for j in js}
        for s, (nr, dr) in {"s42": ("nft_s42_R03", "ddpo_s42_formal"), "s43": ("nft_s43", "ddpo_s43"),
                            "s44": ("nft_s44", "ddpo_s44")}.items()}
    l5["note"] = ("a model linear in the per-timestep constants averages to exactly the aggregate L4 prediction, so the "
                  "aggregate fit cannot change; the rung's content is the per-timestep structure of the target")
    out["rungs"]["L5_timestep_weighting"] = l5

    # ---------------- L6: off-policy -- no seed-varying observable (DDPO rho = 1 by construction; NFT old-policy
    # schedule identical across seeds) -> not identifiable; record the evidence instead of a fit
    out["rungs"]["L6_off_policy"] = {
        "assumption": "stale-sample / old-policy lag effects",
        "evidence": "DDPO: one inner epoch, old log-prob recomputed with current params (ddpo.py:41,60), clip never "
                    "binds (ddpo_clip_fraction = 0 in all 200 rounds, LOGS); NFT: old-policy decay min(.5,.001 r) is "
                    "identical for every seed and arm",
        "identifiable": False}

    # ---------------- L7: nonlinear growth Y = a_c d_c^2 (d_c / d_ref)^p + a_n d_n^2; p from the s42 trajectory
    traj = [(r, *decomp("nft_s42_R03", r)) for r in (50, 100, 200)]
    best = None
    for p in np.linspace(-1.0, 4.0, 501):
        dref = math.sqrt(traj[-1][1])
        # a_c, a_n refit for each p on the r200 s42 pair, then p chosen by the s42 NFT trajectory (r50, r100)
        dcn, nnn = decomp("nft_s42_R03", 200); dcd, nnd = decomp("ddpo_s42_formal", 200)
        sol = np.linalg.solve(np.array([[dcn, nnn], [dcd, nnd]]),
                              np.array([Y[("nft_s42_R03", 200)], Y[("ddpo_s42_formal", 200)]]))
        a_c, a_n = sol
        sse = 0.0
        for r, dc2, n2 in traj[:-1]:
            pr = a_c * dc2 * (math.sqrt(dc2) / dref) ** p + a_n * n2
            sse += (math.log(pr / Y[("nft_s42_R03", r)])) ** 2
        if best is None or sse < best[0]:
            best = (sse, p, a_c, a_n, dref)
    _, p7, ac7, an7, dref7 = best
    l7 = evaluate(lambda run, r: ac7 * decomp(run, r)[0] * (math.sqrt(decomp(run, r)[0]) / dref7) ** p7 + an7 * decomp(run, r)[1],
                  Y, G, "L4 + super-quadratic growth along the coherent direction (exponent p from the s42 trajectory)")
    l7["p"] = float(p7)
    out["rungs"]["L7_nonlinear"] = l7

    # ---------------- independent (no-fit) check of the decomposition: segment cosines
    segchk = {}
    cn0 = dict(cn); cn0[0] = 0.0
    for run in G["runs"]:
        rr = G["runs"][run]["rounds"]
        a = rr[str(max(int(k) for k in rr))]["adam"]
        lr = a.get("lr")
        ks = sorted(int(k) for k in rr)
        cos_obs = {s["to"]: s["cos"] for s in G["runs"][run]["segment_cos_param"]}
        pred = {}
        for i in range(1, len(ks)):
            r_prev, r_now = ks[i - 1], ks[i]
            s1, s2 = rr[str(r_prev)].get("seg_norm"), rr[str(r_now)].get("seg_norm")
            if s1 is None or s2 is None:
                continue
            L1_ = rr[str(r_prev)]["seg_from"]; L2_ = rr[str(r_now)]["seg_from"]
            if any(x not in cn0 for x in (L1_, r_prev, L2_, r_now)):
                continue
            # white-noise increments are ~independent: Var(segment) = lr^2 N (c_n(b) b - c_n(a) a)
            n1 = lr ** 2 * G["runs"][run]["n_params"] * (cn0[r_prev] * r_prev - cn0[L1_] * L1_)
            n2 = lr ** 2 * G["runs"][run]["n_params"] * (cn0[r_now] * r_now - cn0[L2_] * L2_)
            c1, c2 = max(s1 ** 2 - n1, 0), max(s2 ** 2 - n2, 0)
            pred[r_now] = {"pred_upper": math.sqrt(c1 * c2) / (s1 * s2), "obs": cos_obs.get(r_now)}
        segchk[run] = pred
    out["geometry"]["segment_cos_check"] = segchk
    # cross-method same-seed cosines
    out["geometry"]["cross_run_cos"] = [c for c in G["cross_run"]]

    # ---------------- per-run bank CIs (q1_gap_uncertainty) -> is each r200 prediction inside the 95% CI?
    gu = HERE / "results" / "q1_gap_uncertainty.json"
    if gu.exists():
        ci = json.load(open(gu, encoding="utf-8"))["per_run_Y"]["cluster"]
        name = {"nft_s42_R03": "nft42", "nft_s43": "nft43", "nft_s44": "nft44", "ddpo_s42_formal": "ddpo42",
                "ddpo_s43": "ddpo43", "ddpo_s44": "ddpo44", "ddpo_s45": "ddpo45", "ddpo_s46": "ddpo46"}
        for k, e in out["rungs"].items():
            if "rows" not in e:
                continue
            inside = {}
            for run in TEST:
                row = e["rows"].get(f"{run}@200")
                if row and name.get(run) in ci:
                    lo, hi = ci[name[run]]["ci95"]
                    inside[run] = bool(lo <= row["pred"] <= hi)
            e["test_r200_inside_bank_ci95"] = inside
    # ---------------- per-coordinate SNR bound from the checkpoint consistency (uniform-SNR reading, descriptive)
    curve = sorted((float(k), v["consistency"]) for k, v in out["mc"]["consistency_curve"].items())
    def snr_of(c):
        for (s0, c0), (s1, c1) in zip(curve, curve[1:]):
            if c0 <= c <= c1:
                return s0 + (s1 - s0) * (c - c0) / (c1 - c0)
        return 0.0 if c < curve[0][1] else None
    out["geometry"]["snr_from_consistency_r200"] = {run: {"consistency": v["consistency"], "snr_uniform_reading": snr_of(v["consistency"])}
                                                    for run, v in out["data"].items() if v.get("consistency")}
    # ---------------- keep / drop decisions along the ladder
    order = ["L2_linear_isotropic", "L2w_weight_space_isotropic", "L2b_linear_method_specific",
             "L4_adam_noise_floor", "L7_nonlinear"]
    kept, decisions = None, {}
    for k in order:
        e = out["rungs"][k]
        if kept is None:
            decisions[k] = "reference"
            kept = k
            continue
        pk, sk = out["rungs"][kept]["primary_test_mean_abs_ln_err"], out["rungs"][kept]["secondary_test_mean_abs_ln_err"]
        pe, se = e["primary_test_mean_abs_ln_err"], e["secondary_test_mean_abs_ln_err"]
        keep = (pk - pe >= 0.02) or ((sk - se >= 0.05) and (pe - pk <= 0.02))
        decisions[k] = f"{'KEPT' if keep else 'DROPPED'} vs {kept}: primary {pk:.3f}->{pe:.3f}, secondary {sk:.3f}->{se:.3f}"
        if keep:
            kept = k
    decisions["L5_timestep_weighting"] = "IDENTICAL to L4 on the aggregate by construction (see note); kept as a target finding"
    decisions["L3_stochastic_sgd_scaling"] = ("NOT APPLICABLE: AdamW updates do not depend on gradient scale, so the "
                                               "10^4-10^5 gap holds by construction (straw man)")
    # L4 vs L2b: on which rows do they differ?
    r2b, r4 = out["rungs"]["L2b_linear_method_specific"]["rows"], out["rungs"]["L4_adam_noise_floor"]["rows"]
    diff_rows = [k for k in r4 if k in r2b and abs(r4[k]["ln_err"] - r2b[k]["ln_err"]) > 1e-9]
    same_ddpo = [k for k in r4 if k.startswith("ddpo") and k not in diff_rows]
    out["rungs"]["L4_adam_noise_floor"]["rows_differing_from_L2b"] = diff_rows
    out["rungs"]["L4_adam_noise_floor"]["n_ddpo_rows_identical_to_L2b"] = len(same_ddpo)
    if decisions.get("L4_adam_noise_floor", "").startswith("KEPT"):
        n_test_nft = len([k for k in diff_rows if not k.startswith("nft_s42") and not k.endswith("@200")])
        decisions["L4_adam_noise_floor"] = ("KEPT PROVISIONALLY (" + decisions["L4_adam_noise_floor"][5:] +
                                            f"); identical to L2b on all {len(same_ddpo)} DDPO rows, so the gain rests on "
                                            f"{n_test_nft} NFT early-round test rows")
    if "L3b_adam_preconditioned_covariance" in out["rungs"]:
        e = out["rungs"]["L3b_adam_preconditioned_covariance"]
        bg = e["by_group"]
        dd, vv = bg.get("ddpo_1.5_5seeds_plus_R04"), bg.get("V1D")
        decisions["L3b_adam_preconditioned_covariance"] = (
            "KEPT on its own target (parameter level, no fitted constant; post hoc, within-run consistency check): "
            f"mean |ln err| of d^2/d_n^2, 1.5 DDPO (5 seeds + R04) {dd['mean_abs_ln_err_white_floor']:.3f} (white floor) -> "
            f"{dd['mean_abs_ln_err_corrected']:.3f} (eps-corrected; all over-predicted, residual ratio "
            f"{dd['residual_ratio_range'][0]:.3f}-{dd['residual_ratio_range'][1]:.3f}); V1D "
            f"{vv['mean_abs_ln_err_white_floor']:.3f} -> {vv['mean_abs_ln_err_corrected']:.3f} (under-predicted); "
            "does not address Y (needs the Jacobian)")
    decisions["L4h_heavy_tail_noise"] = "DROPPED: c_n changes <= 6%, test errors unchanged"
    decisions["L6_off_policy"] = "NOT ADDED: no seed-varying observable (not identifiable)"
    out["decisions"] = decisions
    out["final_rung"] = kept
    out["cn_band"] = {str(k): v for k, v in cn_band.items()}
    save("q1_ladder", out, t0)
    return out


if __name__ == "__main__":
    import sys
    r = main(quick="--quick" in sys.argv)
    for k, v in r["decisions"].items():
        print(k, v)
