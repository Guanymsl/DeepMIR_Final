"""Phase 3: AdamW-eps mechanism (offline counterfactuals, unified drift model, LoRA A/B anatomy, weight-space geometry).

Inputs (committed, produced read-only on the lab CPU from the saved checkpoints; see real/eps_probe.py,
real/adam_sim_measured.py, real/gradscale_log.py, real/slim_p3.py):
  real/data/eps_probe_slim.json     per run / checkpoint: eps counterfactual of the AdamW update, eps-limited fractions,
                                    LoRA anatomy, weight-space attribution, column-profile and cross-run correlations
  real/data/adam_sim_measured.json  pure-noise AdamW replay with measured per-coordinate (nonstationary) powers
  real/data/gradscale_log.json      per-round gradient norm (training_log.csv)
  notes/cpu_analysis_20261222/results/moves_elsewhere.csv  (D100 feature shifts of every arm; CPU track, read only)
No XM / REG run is read. test100 rows are not used (D100 only). Writes results/p3_eps_mechanism.json.
Labels: THEOREM / APPROX / SIM / REAL as in common.py.
"""
from __future__ import annotations

import csv
import json
import math
import statistics as st
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from math_analysis.common import save  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA = HERE / "real" / "data"
REPO = HERE.parents[1]
C_N200, PHI_MC, T = 1.035, 0.980, 200
B2 = 0.999
EPS_REF = 1e-8
FAMILIES = {
    "ddpo15_b04": ["ddpo_s42_formal", "ddpo_s43", "ddpo_s44", "ddpo_s45", "ddpo_s46"],
    "ddpo15_b04_rep": ["ddpo_s42_R04"],
    "ddpo15_b02": ["ddpo_b02_s42", "ddpo_b02_s43", "ddpo_b02_s44", "ddpo_b02_s45", "ddpo_b02_s46"],
    "ddpo15_lr": ["ddpo_lr3e4_s42", "ddpo_lr1e4_s42", "ddpo_lr4e5_s42"],
    "nft15_c1e-4": ["nft_s42_formal", "nft_s42_R03", "nft_s43", "nft_s44"],
    "nft15_strong": ["nft_strong_s43", "nft_strong_s44"],
    "ddpo_v1": ["v1_ddpo_s42", "v1_ddpo_s43", "v1_ddpo_s44"],
    "nft_v1": ["v1_nft_s42", "v1_nft_s43", "v1_nft_s44"],
}
BETA = {**{r: 0.04 for r in FAMILIES["ddpo15_b04"] + FAMILIES["ddpo15_b04_rep"] + FAMILIES["ddpo15_lr"]},
        **{r: 0.02 for r in FAMILIES["ddpo15_b02"]}}
SEED = lambda run: int(run.split("_s")[-1][:2])  # noqa: E731


def load():
    E = json.load(open(DATA / "eps_probe_slim.json", encoding="utf-8"))
    S = json.load(open(DATA / "adam_sim_measured.json", encoding="utf-8"))
    G = json.load(open(DATA / "gradscale_log.json", encoding="utf-8"))
    return E, S, G


def fam_of(run):
    for f, rs in FAMILIES.items():
        if run in rs:
            return f
    return None


def mean_abs_ln(xs):
    xs = [x for x in xs if x is not None and x > 0]
    return float(np.mean([abs(math.log(x)) for x in xs])) if xs else None


# ---------------------------------------------------------------- T1: eps counterfactual of the update
def t1(E):
    el = E["eps_list"]
    out = {"eps_list": el, "runs": {}, "families": {}, "groups_ddpo15_b04": {}, "layers_ddpo15_b04": {}}
    for run, rec in E["runs"].items():
        R = rec["rounds"]
        row = {}
        for r in ("50", "200"):
            g = R[r]["global"]
            row[r] = {"u_norm_ratio": g["u_norm_ratio_to_ref"], "cos_to_ref": g["cos_to_ref"],
                      "frac_sqrtv_lt_e": g["frac_sqrtv_lt_e"], "drift_cf_ratio": g["drift_cf_ratio"],
                      "drift_share_lt_10eps": g["drift_share_lt_10eps"], "drift_share_lt_eps": g["drift_share_lt_eps"],
                      "frac_lt_10eps": g["frac_lt_10eps"]}
        # L3b-style counterfactual of the whole walk: d(e') / d(1e-8) = sqrt(Phi(e') / Phi(1e-8)), Phi = 4-checkpoint mean
        phis = [np.mean([R[r]["global"]["mean_phi"][k] for r in ("50", "100", "150", "200")]) for k in range(len(el))]
        row["walk_d_ratio_L3b"] = [math.sqrt(p / phis[el.index(EPS_REF)]) for p in phis]
        out["runs"][run] = row
    for f, rs in FAMILIES.items():
        rs = [r for r in rs if r in out["runs"]]
        if not rs:
            continue
        agg = {}
        for key in ("u_norm_ratio", "cos_to_ref", "frac_sqrtv_lt_e", "drift_cf_ratio"):
            agg[key] = [[min(out["runs"][r]["200"][key][k] for r in rs), max(out["runs"][r]["200"][key][k] for r in rs)]
                        for k in range(len(el))]
        agg["walk_d_ratio_L3b"] = [[min(out["runs"][r]["walk_d_ratio_L3b"][k] for r in rs),
                                    max(out["runs"][r]["walk_d_ratio_L3b"][k] for r in rs)] for k in range(len(el))]
        agg["drift_share_lt_10eps"] = [min(out["runs"][r]["200"]["drift_share_lt_10eps"] for r in rs),
                                       max(out["runs"][r]["200"]["drift_share_lt_10eps"] for r in rs)]
        agg["drift_share_lt_eps"] = [min(out["runs"][r]["200"]["drift_share_lt_eps"] for r in rs),
                                     max(out["runs"][r]["200"]["drift_share_lt_eps"] for r in rs)]
        agg["frac_lt_10eps"] = [min(out["runs"][r]["200"]["frac_lt_10eps"] for r in rs),
                                max(out["runs"][r]["200"]["frac_lt_10eps"] for r in rs)]
        out["families"][f] = agg
    # per group / per layer, 1.5 DDPO beta .04 (5 seeds), r200: mean over seeds
    rs = FAMILIES["ddpo15_b04"]
    for gk in E["runs"][rs[0]]["rounds"]["200"]["groups"]:
        vals = [E["runs"][r]["rounds"]["200"]["groups"][gk] for r in rs]
        out["groups_ddpo15_b04"][gk] = {
            "u_norm_ratio": [float(np.mean([v["u_norm_ratio_to_ref"][k] for v in vals])) for k in range(len(el))],
            "cos_to_ref": [float(np.mean([v["cos_to_ref"][k] for v in vals])) for k in range(len(el))],
            "frac_lt_10eps": float(np.mean([v["frac_lt_10eps"] for v in vals])),
            "drift_share_lt_10eps": float(np.mean([v["drift_share_lt_10eps"] for v in vals])),
            "share_of_total_d2": float(np.mean([v["d2"] / E["runs"][r]["rounds"]["200"]["global"]["d2"] for v, r in zip(vals, rs)]))}
    for lk in E["runs"][rs[0]]["rounds"]["200"]["layers"]:
        vals = [E["runs"][r]["rounds"]["200"]["layers"][lk] for r in rs]
        out["layers_ddpo15_b04"][lk] = {"u_norm_ratio_eps0": float(np.mean([v["u_norm_ratio_to_ref"][0] for v in vals])),
                                        "u_norm_ratio_eps1e-6": float(np.mean([v["u_norm_ratio_to_ref"][-1] for v in vals])),
                                        "frac_lt_10eps": float(np.mean([v["frac_lt_10eps"] for v in vals]))}
    return out


# ---------------------------------------------------------------- T2: unified drift model
def t2(E, S, G):
    el = E["eps_list"]
    k8 = el.index(EPS_REF)
    rows = {}
    for run, rec in E["runs"].items():
        R = rec["rounds"]
        lr, N = R["200"]["lr"], rec["n_params"]
        d2 = R["200"]["global"]["d2"]
        dn2 = C_N200 * lr ** 2 * T * N
        phi = float(np.mean([R[r]["global"]["mean_phi"][k8] for r in ("50", "100", "150", "200")]))
        row = {"family": fam_of(run), "beta": BETA.get(run), "lr": lr, "d": math.sqrt(d2), "R": d2 / dn2, "Phi": phi,
               "rho_U0_white": d2 / dn2, "rho_U1_L3b": (d2 / dn2) / (phi / PHI_MC),
               "f10": R["200"]["global"]["frac_lt_10eps"], "s2_meas": R["200"]["global"]["mean_s2"]}
        sm = S["runs"].get(run)
        if sm:
            meas = sm["measured"]["d2_sub"]
            row["rho_U2_sim_stationary"] = meas / sm["sim"]["stat|1e-08"]["d2_sub"]
            row["rho_U3_sim_nonstationary"] = meas / sm["sim"]["seg|1e-08"]["d2_sub"]
            row["sim_kappa_seg"] = sm["sim"]["seg|1e-08"]["kappa_r200"]
            row["meas_kappa"] = sm["measured"]["kappa_r200"]
            row["sim_s2_seg"] = sm["sim"]["seg|1e-08"]["s2_r200"]
            row["meas_s2_sub"] = sm["measured"]["s2_r200"]
            row["frac_seg_power_clipped"] = sm["frac_seg_power_clipped"]
            row["sim_walk_d_ratio_vs_eps"] = {f"{e:g}": math.sqrt(sm["sim"][f"seg|{e:g}"]["d2_sub"] / sm["sim"]["seg|1e-08"]["d2_sub"])
                                              for e in el if f"seg|{e:g}" in sm["sim"]}
            row["group_rho_U3"] = {gk: (sm["measured"]["d2_groups"][gk] / v if v > 0 else None)
                                   for gk, v in sm["sim"]["seg|1e-08"]["d2_groups"].items()}
            row["sim_share_d2_lt10eps"] = sm["sim"]["seg|1e-08"]["share_d2_lt10eps"]
            row["meas_share_d2_lt10eps"] = sm["measured"]["share_d2_lt10eps"]
        g = G.get(run)
        if g:
            gn = [x for x in g["grad_norm"] if x is not None]
            row["grad_norm_growth_last50_over_first50"] = st.median(gn[-50:]) / st.median(gn[:50])
        rows[run] = row
    rungs = {}
    for name in ("rho_U0_white", "rho_U1_L3b", "rho_U2_sim_stationary", "rho_U3_sim_nonstationary"):
        rungs[name] = {f: mean_abs_ln([rows[r].get(name) for r in rs if r in rows]) for f, rs in FAMILIES.items()}
    # KL term: rho(beta) = rho0 * exp(-k beta). Fit k on seed 42 only (beta .04 vs .02), test on seeds 43-46.
    kl = {}
    for name in ("rho_U1_L3b", "rho_U3_sim_nonstationary"):
        r04 = {SEED(r): rows[r][name] for r in FAMILIES["ddpo15_b04"]}
        r02 = {SEED(r): rows[r][name] for r in FAMILIES["ddpo15_b02"]}
        k_fit = math.log(r02[42] / r04[42]) / (0.04 - 0.02)
        test = {s: {"obs_ratio_b02_over_b04": r02[s] / r04[s], "pred_ratio": math.exp(k_fit * 0.02),
                    "ln_err": math.log(math.exp(k_fit * 0.02) / (r02[s] / r04[s]))} for s in (43, 44, 45, 46)}
        k_all = float(np.mean([math.log(r02[s] / r04[s]) for s in r04]) / 0.02)
        ratios = [r02[s] / r04[s] for s in sorted(r04)]
        # paired sign test and the spread of the 5 seed ratios
        kl[name] = {"k_fit_s42": k_fit, "k_mean_5seeds": k_all, "ratios_b02_over_b04_s42_46": ratios,
                    "n_ratio_gt_1": sum(x > 1 for x in ratios), "test_s43_46": test,
                    "mean_abs_ln_err_test": float(np.mean([abs(v["ln_err"]) for v in test.values()])),
                    "mean_abs_ln_err_test_no_kl_term": float(np.mean([abs(math.log(1.0 / v["obs_ratio_b02_over_b04"])) for v in test.values()])),
                    "rho_b04_range": [min(r04.values()), max(r04.values())], "rho_b02_range": [min(r02.values()), max(r02.values())]}
    # exploratory forecast for XM (beta 9.03e-4) of the prereg quantity rho (= rho_U1_L3b); NOT part of the prereg verdict
    k_fit = kl["rho_U1_L3b"]["k_fit_s42"]
    k_all = kl["rho_U1_L3b"]["k_mean_5seeds"]
    xm = {}
    for s in (42, 43, 44):
        r04 = rows[[r for r in FAMILIES["ddpo15_b04"] if SEED(r) == s][0]]["rho_U1_L3b"]
        xm[s] = {"exp_k_fit_s42": r04 * math.exp(k_fit * (0.04 - 9.03e-4)), "exp_k_mean5": r04 * math.exp(k_all * (0.04 - 9.03e-4)),
                 "linear_k_mean5": r04 * (1 + k_all * (0.04 - 9.03e-4))}
    kl["xm_exploratory_forecast_rho"] = xm
    # lr family: Phi spans .43-.76; does L3b track d^2/d_n^2 across lr (beta fixed .04)?
    lr_rows = {r: {"lr": rows[r]["lr"], "R": rows[r]["R"], "Phi": rows[r]["Phi"], "rho_U1": rows[r]["rho_U1_L3b"],
                   "rho_U3": rows[r].get("rho_U3_sim_nonstationary")} for r in ["ddpo_s42_formal"] + FAMILIES["ddpo15_lr"]}
    # group-level beta effect after the nonstationary replay (which groups carry the beta dependence)
    grp_beta = {}
    for gk in rows["ddpo_s42_formal"].get("group_rho_U3", {}):
        a = [rows[r]["group_rho_U3"][gk] for r in FAMILIES["ddpo15_b04"]]
        b = [rows[r]["group_rho_U3"][gk] for r in FAMILIES["ddpo15_b02"]]
        grp_beta[gk] = {"b04_mean": float(np.mean(a)), "b02_mean": float(np.mean(b)),
                        "ratio_paired_mean": float(np.mean([y / x for x, y in zip(a, b)])),
                        "n_seed_ratio_gt1": sum(y > x for x, y in zip(a, b))}
    u4 = u4_pull(E, rows)
    return {"rows": rows, "rung_mean_abs_ln_err": rungs, "kl_term": kl, "lr_family": lr_rows, "group_beta_effect": grp_beta,
            "U4_adam_normalised_pull": u4}


def F_ou(x):
    """Variance factor of an OU-damped noise walk after x = lambda T relaxation units: (1 - exp(-2x)) / (2x)."""
    return (1 - math.exp(-2 * x)) / (2 * x) if x > 1e-12 else 1.0


def F_inv(y):
    lo, hi = 1e-12, 100.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if F_ou(mid) > y:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def u4_pull(E, rows):
    """U4 (APPROX, 2 fitted constants): measured walk = U3 pure-noise replay x F(x), with an Adam-normalised restoring rate
    lambda = eta h / (s_med + eps), x = lambda T, h = h0 + h1 beta. h0, h1 are fitted on the seed-42 pair (beta .04 / .02);
    tested on the other 1.5 DDPO seeds (beta .04 and .02), on the lr family (seed 42, lr 4e-5 - 3e-4: other lr), and as a
    transfer check on v1 DDPO. s_med = median over LoRA tensors of the median sqrt(v_hat) at r200 (measured)."""
    def s_med(run):
        an = E["runs"][run]["rounds"]["200"]["anatomy"]
        return 10 ** st.median([a[ab]["median_log10_sqrtv"] for a in an.values() for ab in a])

    def h_of(run):
        x = F_inv(min(rows[run]["rho_U3_sim_nonstationary"], 0.999999))
        return x * (s_med(run) + EPS_REF) / (rows[run]["lr"] * T)
    h04, h02 = h_of("ddpo_s42_formal"), h_of("ddpo_b02_s42")
    h1 = (h04 - h02) / 0.02
    h0 = h04 - 0.04 * h1

    def pred(run, beta, eps=EPS_REF):
        x = rows[run]["lr"] * T * (h0 + h1 * beta) / (s_med(run) + eps)
        return F_ou(x)
    tests = {}
    for run in FAMILIES["ddpo15_b04"][1:] + FAMILIES["ddpo15_b02"][1:] + FAMILIES["ddpo15_lr"] + FAMILIES["ddpo_v1"]:
        beta = 0.02 if run in FAMILIES["ddpo15_b02"] else 0.04
        p_ = pred(run, beta)
        o = rows[run]["rho_U3_sim_nonstationary"]
        tests[run] = {"pred_rho_U3": p_, "obs_rho_U3": o, "ln_err": math.log(p_ / o), "ln_err_no_pull": math.log(1.0 / o),
                      "h_implied": h_of(run)}
    groups = {"1.5_seeds_43_46": FAMILIES["ddpo15_b04"][1:] + FAMILIES["ddpo15_b02"][1:], "1.5_lr_family": FAMILIES["ddpo15_lr"],
              "v1_transfer": FAMILIES["ddpo_v1"]}
    summ = {g: {"mean_abs_ln_err": float(np.mean([abs(tests[r]["ln_err"]) for r in rs])),
                "mean_abs_ln_err_no_pull": float(np.mean([abs(tests[r]["ln_err_no_pull"]) for r in rs]))} for g, rs in groups.items()}
    # exploratory XM forecast of the prereg quantity: rho_U1(XM) ~ rho_U1(formal, seed) x F(x_XM) / F(x_formal)
    xm = {}
    for s in (42, 43, 44):
        run = [r for r in FAMILIES["ddpo15_b04"] if SEED(r) == s][0]
        xm[s] = rows[run]["rho_U1_L3b"] * pred(run, 9.03e-4) / pred(run, 0.04)
    # draft eps x KL control (P3-6, not deployed): E1 = (eps 1e-10, beta .04), E2 = (eps 1e-10, beta 9.03e-4).
    # d_E1 / d_formal = replay walk ratio at eps 1e-10 x sqrt(F(x_E1) / F(x_formal)); interaction
    # Delta = ln d2(E2)/d2(E1) - ln d2(XM)/d2(formal) under U4 (replay factors cancel in Delta).
    ctrl = {}
    for s in (42, 43):
        run = [r for r in FAMILIES["ddpo15_b04"] if SEED(r) == s][0]
        walk = rows[run]["sim_walk_d_ratio_vs_eps"]["1e-10"]
        f_f, f_x = pred(run, 0.04), pred(run, 9.03e-4)
        f_e1, f_e2 = pred(run, 0.04, 1e-10), pred(run, 9.03e-4, 1e-10)
        ctrl[s] = {"d_E1_over_d_formal": walk * math.sqrt(f_e1 / f_f), "replay_walk_ratio_eps1e-10": walk,
                   "Delta_U4": math.log(f_e2 / f_e1) - math.log(f_x / f_f)}
    return {"h0": h0, "h1": h1, "share_of_h_from_beta_at_.04": 0.04 * h1 / (h0 + 0.04 * h1), "tests": tests, "summary": summ,
            "xm_exploratory_forecast_rho_U1": xm, "eps_kl_control_draft": ctrl,
            "caveat": "h0 is a beta-independent restoring term of unidentified origin; the XM forecast is exploratory (not prereg)"}


# ---------------------------------------------------------------- T3: LoRA A/B anatomy
def wavg_B2(R, mk, r):
    pts = [(0, 0.0)] + [(int(x), R[x]["anatomy"][mk]["B"]["norm2"]) for x in ("50", "100", "150", "200") if int(x) <= r]
    num = den = 0.0
    for s in range(1, r + 1):
        for (a, va), (b, vb) in zip(pts, pts[1:]):
            if a <= s <= b:
                val = va + (vb - va) * (s - a) / (b - a)
                break
        w = B2 ** (r - s)
        num += w * val
        den += w
    return num / den


def t3(E):
    out = {"bilinear_ratio": {}, "twoway": {}, "lr_scaling": {}, "module_level": {}, "column_profiles": {}}
    for run, rec in E["runs"].items():
        R = rec["rounds"]
        per_r = {}
        for r in ("50", "100", "150", "200"):
            ls = {}
            for mk, a in R[r]["anatomy"].items():
                if "A" in a and "B" in a and a["B"]["mean_v"] > 0 and a["A"]["mean_v"] > 0:
                    pred = wavg_B2(R, mk, int(r)) / a["A"]["norm2"]
                    if pred > 0:
                        ls.setdefault(mk.split(".", 1)[1], []).append(math.log10((a["A"]["mean_v"] / a["B"]["mean_v"]) / pred))
            allv = [x for v in ls.values() for x in v]
            per_r[r] = {"median_log10_obs_over_pred": st.median(allv),
                        "by_proj": {k: st.median(v) for k, v in sorted(ls.items())}}
        out["bilinear_ratio"][run] = per_r
        tw = {}
        for mk, a in R["200"]["anatomy"].items():
            for ab in ("A", "B"):
                if ab in a and a[ab]["twoway"]["row"] is not None:
                    tw.setdefault(f"{ab}/{mk.split('.', 1)[1]}", []).append((a[ab]["twoway"]["row"], a[ab]["twoway"]["col"]))
        out["twoway"][run] = {k: {"row": float(np.mean([x[0] for x in v])), "col": float(np.mean([x[1] for x in v]))}
                              for k, v in sorted(tw.items())}
        # module level: does the bilinear level predict which modules' A are eps-limited? (Spearman over modules)
        pa, fa = [], []
        for mk, a in R["200"]["anatomy"].items():
            if "A" in a and "B" in a:
                lvl = 0.5 * math.log10(max(a["B"]["mean_v"] * wavg_B2(R, mk, 200) / a["A"]["norm2"], 1e-40))
                pa.append(lvl)
                fa.append(a["A"]["frac_lt_10eps"])
        rk = lambda x: np.argsort(np.argsort(x))  # noqa: E731
        out["module_level"][run] = {"spearman_pred_level_vs_fracA_lt10eps": float(np.corrcoef(rk(pa), rk(fa))[0, 1]),
                                    "n_modules": len(pa)}
    # lr scaling (1.5 DDPO, seed 42, beta .04): mean v_hat_A and ||B||^2 vs lr
    runs = ["ddpo_lr4e5_s42", "ddpo_lr1e4_s42", "ddpo_lr3e4_s42", "ddpo_s42_formal"]
    lrs, vA, vB, B2s, fA = [], [], [], [], []
    for run in runs:
        R = E["runs"][run]["rounds"]["200"]
        lrs.append(R["lr"])
        an = R["anatomy"]
        vA.append(np.mean([a["A"]["mean_v"] for a in an.values() if "A" in a]))
        vB.append(np.mean([a["B"]["mean_v"] for a in an.values() if "B" in a]))
        B2s.append(sum(a["B"]["norm2"] for a in an.values() if "B" in a))
        gr = R["groups"]
        fA.append(sum(v["frac_lt_10eps"] * v["n"] for k, v in gr.items() if k.startswith("A")) / sum(v["n"] for k, v in gr.items() if k.startswith("A")))
    L = np.log(lrs)
    out["lr_scaling"] = {"runs": runs, "lr": lrs, "mean_vA": vA, "mean_vB": vB, "B_norm2_total": B2s, "fracA_lt10eps": fA,
                         "slope_log_vA_vs_log_lr": float(np.polyfit(L, np.log(vA), 1)[0]),
                         "slope_log_B2_vs_log_lr": float(np.polyfit(L, np.log(B2s), 1)[0]),
                         "slope_log_vB_vs_log_lr": float(np.polyfit(L, np.log(vB), 1)[0])}
    pc = E["column_profile_corr"]
    sel = {}
    for f, rs in FAMILIES.items():
        rows = [pc["within"][r] for r in rs if r in pc["within"]]
        if rows:
            sel[f] = {k: (float(np.mean([x[k]["mean"] for x in rows if x.get(k)])) if any(x.get(k) for x in rows) else None)
                      for k in rows[0]}
    across = {}
    for key, v in pc["across_runs"].items():
        a, b = key.split("|")
        fa_, fb_ = fam_of(a), fam_of(b)
        if fa_ is None or fb_ is None:
            continue
        tag = "|".join(sorted([fa_, fb_]))
        across.setdefault(tag, []).append(float(np.mean(list(v.values()))))
    out["column_profiles"] = {"within_family_mean": sel,
                              "across_runs_family_pair_mean": {k: {"mean": float(np.mean(v)), "n_pairs": len(v)} for k, v in sorted(across.items())}}
    return out


# ---------------------------------------------------------------- T4 / T6: weight space
def t4_t6(E):
    wsa = {}
    for run, rec in E["runs"].items():
        w = rec["rounds"]["200"]["weight_space_attr"]
        tot = {k: sum(v[k] for v in w.values()) for k in ("full", "epsreset", "activereset", "B_A0_part")}
        wsa[run] = {"dW2": tot["full"], "kept_if_eps_limited_reset": tot["epsreset"] / tot["full"],
                    "kept_if_active_reset": tot["activereset"] / tot["full"], "B_A0_share": tot["B_A0_part"] / tot["full"],
                    "by_proj": {g: {"kept_if_eps_limited_reset": v["epsreset"] / v["full"], "kept_if_active_reset": v["activereset"] / v["full"],
                                    "B_A0_share": v["B_A0_part"] / v["full"], "share_of_dW2": v["full"] / tot["full"]}
                                for g, v in w.items() if v["full"] > 0}}
    xr = E["cross_run_weight_cos"]
    pairs = {}
    for key, v in xr.items():
        a, b = key.split("|")
        fa_, fb_ = fam_of(a), fam_of(b)
        if fa_ is None or fb_ is None:
            continue
        same_seed = SEED(a) == SEED(b)
        tag = "|".join(sorted([fa_, fb_])) + ("|same_seed" if same_seed else "|diff_seed")
        vo = np.mean([v["cos_by_proj"][p] for p in v["cos_by_proj"] if p.endswith(".v") or p.endswith(".o")])
        qk = np.mean([v["cos_by_proj"][p] for p in v["cos_by_proj"] if p.endswith(".q") or p.endswith(".k")])
        pairs.setdefault(tag, []).append({"pair": key, "cos_total": v["cos_total"], "cos_vo": float(vo), "cos_qk": float(qk),
                                          "median_module_cos": v["per_module_cos_median"]})
    summ = {k: {"n": len(v), "cos_total_range": [min(x["cos_total"] for x in v), max(x["cos_total"] for x in v)],
                "cos_vo_mean": float(np.mean([x["cos_vo"] for x in v])), "cos_qk_mean": float(np.mean([x["cos_qk"] for x in v])),
                "pairs": v} for k, v in sorted(pairs.items())}
    return {"weight_space_attribution": wsa, "cross_run_cos": summ}


# ---------------------------------------------------------------- T6b: D100 feature co-movement (CPU-track table)
FEATS = ["lufs", "rms_dbfs", "crest_db", "env_std_db", "hf4k_ratio", "band_gt6k", "rolloff85_hz", "rolloff95_hz",
         "centroid_hz", "fade2_db", "head2_db", "env_slope_db_s", "flatness", "div_ltas"]


def t6_features():
    p = REPO / "notes" / "cpu_analysis_20261222" / "results" / "moves_elsewhere.csv"
    if not p.exists():
        return None
    rows = [r for r in csv.DictReader(open(p, encoding="utf-8")) if r["prompt_set"] == "D100" and r["family"] == "d100"]
    out = {}
    for method, gen in (("diffusion_nft", "1.5 Base"), ("ddpo", "1.5 Base")):
        rs = [r for r in rows if r["method"] == method and r["generator"] == gen]
        X = np.array([[float(r[f"d_{f}"]) for f in FEATS] for r in rs if all(r.get(f"d_{f}") not in ("", None) for f in FEATS)])
        if len(X) < 5:
            continue
        sc = np.median(np.abs(X), axis=0) + 1e-12                 # robust per-feature scale (no centring: shifts vs Base)
        Z = X / sc
        U, s, Vt = np.linalg.svd(Z, full_matrices=False)
        v1 = Vt[0] * np.sign(Vt[0][FEATS.index("centroid_hz")] or 1) * -1   # orient: darkening positive
        proj = Z @ v1
        resid = Z - np.outer(proj, v1)
        # loudness-to-darkening ratio across arms: is it constant (one mode) or variable?
        dl = X[:, FEATS.index("lufs")]
        dc = X[:, FEATS.index("centroid_hz")]
        ok = np.abs(dc) > 50
        ratio = dl[ok] / (-dc[ok] / 1000.0)                        # LU per kHz of centroid drop
        out[method] = {"n_arms": int(len(X)), "sv_share": (s ** 2 / (s ** 2).sum()).tolist(),
                       "pc1_loadings": dict(zip(FEATS, v1.tolist())),
                       "frac_var_rank1_uncentred": float(s[0] ** 2 / (s ** 2).sum()),
                       "corr_lufs_vs_centroid": float(np.corrcoef(dl, dc)[0, 1]),
                       "corr_crest_vs_centroid": float(np.corrcoef(X[:, FEATS.index("crest_db")], dc)[0, 1]),
                       "corr_fade2_vs_centroid": float(np.corrcoef(X[:, FEATS.index("fade2_db")], dc)[0, 1]),
                       "corr_divltas_vs_centroid": float(np.corrcoef(X[:, FEATS.index("div_ltas")], dc)[0, 1]),
                       "lufs_per_khz_centroid_drop": {"median": float(np.median(ratio)) if ok.any() else None,
                                                      "iqr": [float(np.percentile(ratio, 25)), float(np.percentile(ratio, 75))] if ok.any() else None,
                                                      "n": int(ok.sum())},
                       "resid_norm_share": float((resid ** 2).sum() / (Z ** 2).sum())}
    return out


def t6_dynamics():
    """REAL (task 6, parameter side): per-checkpoint weight-space direction of NFT vs DDPO (real/dir_dynamics.py output).
    cum = cos(dW_a(r), dW_b(r)); inc = cos of segment increments dW(r) - dW(r-50); within-run persistence and the share
    of ||dW(200)||^2 added in the last segment."""
    p = Path(__file__).resolve().parent / "real" / "data" / "dir_dynamics.json"
    if not p.exists():
        return None
    D = json.loads(p.read_text(encoding="utf-8"))
    R = [str(r) for r in D["rounds"]]
    fam = {"nft15_c1e-4": ["nft_s42_formal", "nft_s42_R03", "nft_s43", "nft_s44"], "nft15_strong": ["nft_strong_s43", "nft_strong_s44"],
           "nft_v1": ["v1_nft_s42", "v1_nft_s43", "v1_nft_s44"], "ddpo15": ["ddpo_s42_formal", "ddpo_s43"]}

    def pair(x, y):
        return D["pairs"].get(f"{x}|{y}") or D["pairs"].get(f"{y}|{x}")

    def rng(vals):
        vals = [v for v in vals if v is not None]
        return [min(vals), max(vals)] if vals else None
    out = {"cross_seed": {}, "same_seed_c1e-4_vs_strong": {}, "within": {}}
    for f, runs in fam.items():
        prs = [(x, y) for i, x in enumerate(runs) for y in runs[i + 1:] if SEED(x) != SEED(y)]
        out["cross_seed"][f] = {kind: {r: {"total": rng([pair(x, y)[kind][r]["total"] for x, y in prs]),
                                           "vo": rng([pair(x, y)[kind][r]["vo"] for x, y in prs]),
                                           "qk": rng([pair(x, y)[kind][r]["qk"] for x, y in prs])} for r in R}
                                for kind in ("cum", "inc")}
        for kind in ("outsub", "dasub"):
            if all(kind in pair(x, y) for x, y in prs):
                out["cross_seed"][f][kind] = {r: {c: rng([pair(x, y)[kind][r][c] for x, y in prs])
                                                  for c in ("vo", "qk", "baseline_vo", "baseline_qk")} for r in R}
        out["cross_seed"][f]["n_pairs"] = len(prs)
    for s in (43, 44):
        pp = pair(f"nft_s{s}", f"nft_strong_s{s}")
        out["same_seed_c1e-4_vs_strong"][s] = {kind: {r: pp[kind][r]["total"] for r in R} for kind in ("cum", "inc")}
    out["same_seed_replicate_nft_formal_R03"] = {kind: {r: pair("nft_s42_formal", "nft_s42_R03")[kind][r]["total"] for r in R}
                                                 for kind in ("cum", "inc")}
    for run, w in D["within"].items():
        n2 = [w["norm2"][r]["total"] for r in R]
        out["within"][run] = {"norm2": n2, "last_segment_share_of_norm2": (n2[-1] - n2[-2]) / n2[-1],
                              "cos_consecutive_inc": [w["cos_consecutive_inc"][r]["total"] for r in R[1:]],
                              "cos_to_r200": [w["cos_to_r200"][r]["total"] for r in R]}
    return out


def main(quick=False):
    E, S, G = load()
    res = {"T1_eps_counterfactual": t1(E), "T2_unified_model": t2(E, S, G), "T3_lora_anatomy": t3(E),
           "T4_T6_weight_space": t4_t6(E), "T6_feature_comovement_D100": t6_features(), "T6_direction_dynamics": t6_dynamics(),
           "notes": ["REAL: every number comes from saved AdamW state / LoRA tensors / logs (read-only); "
                     "APPROX: the one-step and walk counterfactuals hold the gradient sequence fixed (no feedback).",
                     "XM / REG checkpoints are not read; the XM forecast in T2 is exploratory and not part of the prereg."]}
    save("p3_eps_mechanism", res)
    return res


if __name__ == "__main__":
    main()
