"""Numbers for BON_PREDICTIONS_PREREG.md and the synthetic sections of THEORY_BON.md.

Run AFTER real_bon_analysis.py (reads real_bon_results.json).  Writes bon_predictions.json.
All Monte-Carlo here is SYNTHETIC (simulated pools); seeds are fixed below.
Run:  python bon_predictions.py      (~2-4 min on a laptop CPU)
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bon_theory as bt  # noqa: E402

SEED = 20261216
P, M = 20, 16            # BoN pool design: 20 prompts x 16 nested candidates
NS = (1, 2, 4, 8, 16)
OUT = {}
REAL = json.loads((HERE / "real_bon_results.json").read_text(encoding="utf-8"))


def pct(x, ps=(2.5, 50, 97.5)):
    return [float(np.percentile(x, p)) for p in ps]


# --------------------------------------------------------------------------------------------
# 1. Gaussian reference table (closed forms, no randomness)
# --------------------------------------------------------------------------------------------
def gaussian_table():
    rows = {}
    for N in range(1, 17):
        e = bt.gauss_e(N)
        rows[N] = {"e_N": e, "var_max": bt.gauss_max_var(N) if N > 1 else 1.0,
                   "doubling_gain": (bt.gauss_e(2 * N) - e), "KL_bon": bt.bon_kl(N),
                   "e_over_sqrtKL": e / math.sqrt(bt.bon_kl(N)) if N > 1 else None,
                   "sqrt_2lnN": bt.asym_sqrt2lnN(N) if N > 1 else 0.0,
                   "ratio_e_over_sqrt2lnN": e / bt.asym_sqrt2lnN(N) if N > 1 else None,
                   "gumbel_asym": bt.asym_gumbel(N) if N > 2 else None, "blom": bt.blom(N),
                   "hartley_david_bound": bt.hartley_david_bound(N), "subgauss_bound": bt.subgauss_bound(N)}
    OUT["gaussian_table"] = rows
    OUT["c4"] = {n: bt.c4(n) for n in (2, 4, 8, 16, 32)}


# --------------------------------------------------------------------------------------------
# 2. Synthetic phase diagram: Gaussian quality + Student-t selector noise (claim T16)
# --------------------------------------------------------------------------------------------
def phase_diagram():
    Ngrid = np.unique(np.r_[np.arange(1, 65), np.round(np.geomspace(65, 2 ** 16, 120)).astype(int)])
    res = {}
    for nu in (1, 2, 3, 5, 10, 30):
        for s in (0.25, 0.5, 1.0, 2.0, 4.0):
            g = bt.true_gain_additive(Ngrid, stats.t(nu, scale=s), n_grid=60001)
            i = int(np.argmax(g))
            i16 = int(np.where(Ngrid == 16)[0][0])
            var_e = s ** 2 * nu / (nu - 2) if nu > 2 else math.inf
            res[f"nu={nu},s={s}"] = {"N_star": int(Ngrid[i]), "peak_gain": float(g[i]), "gain16": float(g[i16]),
                                     "gain8": float(g[int(np.where(Ngrid == 8)[0][0])]),
                                     "gain16_over_peak": float(g[i16] / g[i]),
                                     "rho_if_finite_var": (1 / math.sqrt(1 + var_e)) if np.isfinite(var_e) else None,
                                     "peak_within_16": bool(Ngrid[i] <= 16),
                                     "N_max_searched": int(Ngrid[-1])}
    OUT["phase_diagram_t_noise_SYNTHETIC"] = res


# --------------------------------------------------------------------------------------------
# 3. Sampling distribution of the pool statistics for P=20, M=16 (SYNTHETIC)
#    R_N = mean_p[T_N - T_1] / (mean_p[s_p]/c4(16))       (selector's own gain in SD units)
#    Q_N = same for a metric q when selecting on r          (transfer, in the metric's SD units)
# --------------------------------------------------------------------------------------------
def _stat(V, S, N):
    """V, S: (reps, P, M). Returns mean over prompts of T_N - T_1, per replicate."""
    reps = V.shape[0]
    Vf, Sf = V.reshape(-1, M), S.reshape(-1, M)
    d = bt.expected_bon(Vf, Sf, N) - Vf.mean(1)
    return d.reshape(reps, P).mean(1)


def _sd_scale(V):
    return V.std(2, ddof=1).mean(1) / bt.c4(M)


def pool_sampling():
    rng = np.random.default_rng(SEED)
    reps = 20000
    het = REAL["A1_within_sd"]["E_sigma4_over_E_sigma2_sq"]
    a = 1.0 / (het - 1.0) if het > 1 else None
    big = REAL["A2_shape"]["large_groups"]
    # empirical old-RM shape: residuals of the G=32 groups, standardised within group
    g = pd.read_csv(HERE.parent / "data" / "group_rewards_real_oldRM.csv")
    g = g[~g.run.str.contains("smoke|parity")]
    rc = [f"r{i}" for i in range(32)]
    X32 = g[g[rc].notna().sum(1) == 32][rc].to_numpy(float)
    Z32 = ((X32 - X32.mean(1, keepdims=True)) / X32.std(1, ddof=1, keepdims=True) * math.sqrt(32 / 31)).ravel()
    Z32 = (Z32 - Z32.mean()) / Z32.std()
    g1 = REAL["A2_shape"]["pooled_skew_g1"]
    scen = {}

    def draw(kind, shape):
        if kind == "gauss":
            return rng.standard_normal(shape)
        if kind == "gauss_hetero":
            sig = np.sqrt(rng.gamma(a, 1.0 / a, shape[:2] + (1,))) if a else 1.0
            return sig * rng.standard_normal(shape)
        if kind == "oldRM_shape_G32":
            return rng.choice(Z32, shape)
        if kind == "skewnorm_matched_G4":
            # skew-normal with the pooled G=4 skewness (clipped to the skew-normal range)
            gg = float(np.clip(g1, -0.99, 0.99))
            # invert skewness -> delta for skew-normal
            t = abs(gg) ** (2 / 3)
            dl = math.sqrt(math.pi / 2 * t / (t + ((4 - math.pi) / 2) ** (2 / 3)))
            al = math.copysign(dl / math.sqrt(1 - dl ** 2), gg)
            d = stats.skewnorm(al)
            return (d.rvs(size=shape, random_state=rng) - d.mean()) / d.std()
        raise ValueError(kind)

    for kind in ("gauss", "gauss_hetero", "oldRM_shape_G32", "skewnorm_matched_G4"):
        S = draw(kind, (reps, P, M))
        sc = _sd_scale(S)
        scen[kind] = {N: pct(_stat(S, S, N) / sc) for N in NS[1:]}
        scen[kind]["mean"] = {N: float((_stat(S, S, N) / sc).mean()) for N in NS[1:]}
        # exact c_N of the scenario's population shape (for reference): via a big MC
        if kind in ("oldRM_shape_G32",):
            scen[kind]["population_cN"] = {N: bt.emp_max_with_replacement(Z32, N) for N in NS[1:]}
    OUT["R_N_sampling_P20_M16_SYNTHETIC"] = scen
    OUT["R_N_scenarios_note"] = {"hetero_E_sig4_over_E_sig2_sq": het, "G32_pooled_residuals": int(Z32.size),
                                 "pooled_skew_used_for_skewnorm": g1}
    # per-prompt variance of T_N (Gaussian, selector's own value): Var(U_N), illustrating T11
    S = rng.standard_normal((200000, M))
    OUT["per_prompt_var_T_N_gauss"] = {N: float(bt.expected_bon(S, S, N).var()) for N in NS}

    # transfer Q_N for bivariate-normal (q, r) with correlation rho
    tr = {}
    for rho in (0.0, 0.1, 0.2, 0.3, 0.5):
        S = rng.standard_normal((reps // 2, P, M))
        V = rho * S + math.sqrt(1 - rho ** 2) * rng.standard_normal(S.shape)
        sv = _sd_scale(V)
        tr[str(rho)] = {N: pct(_stat(V, S, N) / sv) for N in NS[1:]}
    OUT["Q_N_transfer_sampling_P20_M16_SYNTHETIC"] = tr


# --------------------------------------------------------------------------------------------
# 4. Calibration and power of the overoptimisation decision rule (SYNTHETIC)
# --------------------------------------------------------------------------------------------
def _rule(Vq, S, B, rng, alpha):
    """Vq, S: (P, M) one experiment. Returns (rise8, fall16_vs_8, neg16) booleans for level alpha.
    rise8: lower CI bound of mean(T_8 - T_1) > 0; fall: upper CI bound of mean(T_16 - T_8) < 0."""
    t1 = Vq.mean(1)
    d8 = bt.expected_bon(Vq, S, 8) - t1
    d16 = bt.expected_bon(Vq, S, 16) - t1
    idx = rng.integers(0, P, (B, P))
    b8 = d8[idx].mean(1)
    bf = (d16 - d8)[idx].mean(1)
    b16 = d16[idx].mean(1)
    lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)
    return (np.percentile(b8, lo) > 0, np.percentile(bf, hi) < 0, np.percentile(b16, hi) < 0)


def rule_calibration():
    rng = np.random.default_rng(SEED + 1)
    n_exp, B = 2000, 1000
    K = 7  # number of primary metrics (prereg): PQ, CE, CU, PC, CLAP, MuQ, old RM
    out = {}
    scenarios = {"gauss_rho0": ("gauss", 0.0), "gauss_rho0.3": ("gauss", 0.3), "gauss_rho0.6": ("gauss", 0.6)}
    # overoptimisation scenarios from the phase diagram: t noise with an interior peak
    for nu, s in ((1, 0.5), (2, 1.0), (1, 0.25)):
        scenarios[f"t{nu}_s{s}"] = ("t", (nu, s))
    for name, (kind, par) in scenarios.items():
        res = {"unadj": np.zeros(3), "bonf": np.zeros(3), "flag_unadj": 0, "flag_bonf": 0}
        for _ in range(n_exp):
            if kind == "gauss":
                S = rng.standard_normal((P, M))
                V = par * S + math.sqrt(1 - par ** 2) * rng.standard_normal((P, M))
            else:
                nu, s = par
                V = rng.standard_normal((P, M))
                S = V + s * rng.standard_t(nu, (P, M))
            for lab, al in (("unadj", 0.05), ("bonf", 0.05 / K)):
                r8, f, n16 = _rule(V, S, B, rng, al)
                res[lab] += np.array([r8, f, n16], float)
                res["flag_" + lab] += int(r8 and f)
        out[name] = {"P(rise8)_unadj": res["unadj"][0] / n_exp, "P(fall16v8)_unadj": res["unadj"][1] / n_exp,
                     "P(neg16)_unadj": res["unadj"][2] / n_exp,
                     "P(flag=rise8&fall)_unadj": res["flag_unadj"] / n_exp,
                     "P(flag)_bonferroni_K7": res["flag_bonf"] / n_exp,
                     "P(fall16v8)_bonferroni_K7": res["bonf"][1] / n_exp}
        if kind == "t":
            nu, s = par
            g = bt.true_gain_additive([1, 4, 8, 16], stats.t(nu, scale=s), n_grid=60001)
            out[name]["true_gain_N4_N8_N16"] = [float(x) for x in g[1:]]
    OUT["decision_rule_calibration_SYNTHETIC"] = {"n_experiments": n_exp, "B": B, "P": P, "M": M, "K": K,
                                                  "results": out}


# --------------------------------------------------------------------------------------------
# 5. Old-RM exploratory-arm predictions from REAL correlations (30 s -> 10 s is an assumption)
# --------------------------------------------------------------------------------------------
def oldrm_arm_predictions():
    b = REAL["B_correlations"]
    c4o, c1 = b["C4_A0_iid_seed_pair"], b["C1_prompt_demeaned"]
    sd = c4o["within_prompt_sd_iid_A0"]
    pred = {}
    for m in ("PQ", "CE", "CU", "PC", "CLAP_center10s_music", "MuQ_text_sim", "fade_cancel"):
        r4, ci4 = c4o[m]["corr_of_differences"], c4o[m]["CI"]
        r1, ci1 = c1[m]["pearson"], c1[m]["pearson_CI"]
        pred[m] = {"rho_iid_A0": r4, "rho_iid_A0_CI": ci4, "rho_across_arms_C1": r1, "rho_C1_CI": ci1,
                   "std_gain": {N: {"iid": r4 * bt.gauss_e(N), "iid_CI": [x * bt.gauss_e(N) for x in ci4],
                                    "C1": r1 * bt.gauss_e(N), "C1_CI": [x * bt.gauss_e(N) for x in ci1]}
                                for N in NS[1:]},
                   "raw_gain_using_30s_A0_sd": {N: r4 * bt.gauss_e(N) * sd[m] for N in NS[1:]},
                   "A0_iid_sd_30s": sd[m]}
    a = REAL["A3_expected_max"]
    shape_ratio = [a[str(N)]["ratio_emp_over_gauss"] for N in (2, 3, 4)]
    pred["oldRM_self"] = {"R_N_gauss": {N: bt.gauss_e(N) for N in NS[1:]},
                          "empirical_shape_ratio_N2_N3_N4_30s": shape_ratio,
                          "raw_gain_using_30s_A0_sd": {N: bt.gauss_e(N) * sd["oldRM_mean"] for N in NS[1:]},
                          "raw_gain_using_training_E_sigma": {N: bt.gauss_e(N) * REAL["A1_within_sd"]["E_sigma_gauss_unbiased"] for N in NS[1:]}}
    OUT["oldRM_exploratory_arm_predictions"] = pred


# --------------------------------------------------------------------------------------------
# 6. Illustrative compute numbers (MEASURED 30-s training wall-clock; NOT a 10-s measurement)
# --------------------------------------------------------------------------------------------
def compute_illustration():
    t = pd.read_csv(HERE.parent / "data" / "trainlog_noids.csv", usecols=["run", "update", "G", "update_seconds"])
    t = t[~t.run.str.contains("smoke|parity") & (t.G == 4)]
    per_run = t.groupby("run").agg(n=("update", "size"), sec=("update_seconds", "sum"), med=("update_seconds", "median"))
    full = per_run[per_run.n == 640]
    out = {"median_update_seconds_G4_30s": float(t.update_seconds.median()),
           "update_seconds_IQR": [float(t.update_seconds.quantile(.25)), float(t.update_seconds.quantile(.75))],
           "runs_with_640_updates": int(len(full)),
           "median_total_GPUmin_640_update_run": float(full.sec.median() / 60) if len(full) else None,
           "plan_estimate_BoN_pool_GPUmin": [30, 45], "plan_pool_clips": 320}
    g_lo, g_hi = 30 * 60 / 320, 45 * 60 / 320
    out["g_per_10s_clip_GPUsec_plan"] = [g_lo, g_hi]
    C = out["median_total_GPUmin_640_update_run"] * 60
    tab = {}
    for N in (2, 4, 8, 16):
        tab[N] = {f"g={g:.3g}s,cRM={c}": bt.breakeven_K(C, N, g, c) for g in (g_lo, g_hi) for c in (0.0, 1.0)}
    out["breakeven_K_illustrative"] = tab
    out["note"] = ("C_train = one 640-update 30-s run (median measured wall-clock, unknown GPU mix); "
                   "excludes LR screening and failed runs; g from the PLAN estimate, not measured; "
                   "c_RM unknown for the new RM (0 and 1 GPU-s shown).")
    OUT["compute_illustration"] = out


if __name__ == "__main__":
    gaussian_table()
    phase_diagram()
    pool_sampling()
    rule_calibration()
    oldrm_arm_predictions()
    compute_illustration()

    def conv(o):
        if isinstance(o, dict):
            return {str(k): conv(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [conv(v) for v in o]
        if isinstance(o, (np.floating, np.integer, np.bool_)):
            return o.item()
        return o

    (HERE / "bon_predictions.json").write_text(json.dumps(conv(OUT), indent=1), encoding="utf-8")
    print("wrote bon_predictions.json")
