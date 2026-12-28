"""Study 5 real-data analysis with the OLD (reference-only) RM. Aggregates only; no ids or captions.

R1  A0 10-s baseline pool (results_private/A0_pool_eval/per_clip.csv; main = 10 instrumental prompts x 16 clips,
    sensitivity = all 20 prompts). Does an uncertainty proxy (cross-evaluator disagreement, MC-dropout SD of the
    old RM head) predict the old RM's error w.r.t. an independent quality proxy (Audiobox PQ / CE, CLAP)?
    Offline best-of-n per prompt (exact over all n-subsets of the 16 clips): does an uncertainty penalty select
    better clips by the held-out proxy?
R2  Evaluator-robustness battery (16 clips x 23 perturbations): test-time-augmentation (TTA) spread of the old RM
    under mild perturbations as an uncertainty estimate; relation to clean quality and to exploit size.
R3  Trained-policy panels (math/data/perclip_noids.csv; 30-s-trained arms, 24 prompts each): arm-vs-A3 differences
    in old-RM score against differences in independent quality metrics (policy-level Goodhart signature).

"True quality" is NOT observed: Audiobox / CLAP are themselves proxies with known blind spots
(robustness/EVALUATOR_ROBUSTNESS.md). Every result here is tagged [REAL-DATA old RM].
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
B = STUDY.parents[1]
sys.path.insert(0, str(HERE))
import s5_lib as L  # noqa: E402

RES = STUDY / "results"
AB = ["ab_CE", "ab_CU", "ab_PC", "ab_PQ"]


def zwithin(x, g):
    x = np.asarray(x, float)
    z = np.empty_like(x)
    for k in np.unique(g):
        m = g == k
        z[m] = (x[m] - x[m].mean()) / x[m].std(ddof=1)
    return z


def perm_spearman_within(u, e, g, n_perm=2000, seed=0):
    rng = np.random.default_rng(seed)
    obs = spearmanr(u, e).statistic
    cnt = 0
    for _ in range(n_perm):
        up = u.copy()
        for k in np.unique(g):
            m = np.where(g == k)[0]
            up[m] = u[rng.permutation(m)]
        cnt += abs(spearmanr(up, e).statistic) >= abs(obs)
    return float(obs), float((cnt + 1) / (n_perm + 1))


def partial_spearman(u, e, c):
    """Spearman(u, e | c): correlation of rank residuals after linear regression of rank(u), rank(e) on rank(c)."""
    from scipy.stats import rankdata
    ru, re_, rc = rankdata(u), rankdata(e), rankdata(c)
    X = np.c_[np.ones_like(rc), rc]
    res_u = ru - X @ np.linalg.lstsq(X, ru, rcond=None)[0]
    res_e = re_ - X @ np.linalg.lstsq(X, re_, rcond=None)[0]
    return float(np.corrcoef(res_u, res_e)[0, 1])


def boot_prompts(vals_by_prompt, B_=4000, seed=0):
    v = np.asarray(vals_by_prompt, float)
    rng = np.random.default_rng(seed)
    b = rng.choice(v, (B_, len(v))).mean(1)
    return [float(np.quantile(b, .025)), float(np.quantile(b, .975))]


def load_pool():
    rows = list(csv.DictReader(open(B / "results_private/A0_pool_eval/per_clip.csv", encoding="utf-8")))
    instr_ids = set(r["example_id"] for r in csv.DictReader(open(B / "results_private/A0_pool_eval/per_clip_instr10.csv",
                                                                  encoding="utf-8")))
    mc = json.loads((STUDY / "_private_cache/mcdropout_oldrm_A0pool.json").read_text(encoding="utf-8"))
    mcr = mc["rows"]
    assert len(mcr) == len(rows)
    ids = sorted(set(r["example_id"] for r in rows))
    gid = np.array([ids.index(r["example_id"]) for r in rows])
    instr = np.array([r["example_id"] in instr_ids for r in rows])
    D = {c: np.array([float(r[c]) for r in rows]) for c in AB + ["clap_laion_unfused", "muq_mulan", "gen10_oldRM_mean"]}
    D["mc_sd"] = np.array([m["mc_sd"] for m in mcr])
    D["mc_mean"] = np.array([m["mc_mean"] for m in mcr])
    D["R_det"] = np.array([m["R_det"] for m in mcr])
    return D, gid, instr, mc["meta"]


def r1(D, gid, mask, tag):
    g = gid[mask]
    Z = {c: zwithin(D[c][mask], g) for c in D}
    zrm = Z["gen10_oldRM_mean"]
    out = {"n_clips": int(mask.sum()), "n_prompts": int(len(np.unique(g)))}
    out["alignment_spearman_within_prompt_z"] = {c: float(spearmanr(zrm, Z[c]).statistic)
                                                 for c in AB + ["clap_laion_unfused", "muq_mulan"]}
    zab = np.mean([Z[c] for c in AB], 0)
    truths = {"ab_PQ": Z["ab_PQ"], "ab_CE": Z["ab_CE"], "clap_laion_unfused": Z["clap_laion_unfused"]}
    res = {}
    for tname, zt in truths.items():
        other = Z["clap_laion_unfused"] if tname.startswith("ab_") else zab
        oname = "clap" if tname.startswith("ab_") else "audiobox_mean4"
        E = np.abs(zrm - zt)
        U = {f"disagree_with_{oname}": np.abs(zrm - other), "mc_dropout_sd": D["mc_sd"][mask]}
        r = {}
        for uname, u in U.items():
            rho, p = perm_spearman_within(u, E, g, seed=1)
            r[uname] = {"spearman_U_vs_abs_err": rho, "perm_p_within_prompt": p,
                        "partial_spearman_given_zRM": partial_spearman(u, E, zrm),
                        "spearman_U_vs_zRM": float(spearmanr(u, zrm).statistic)}
        # Goodhart signature: error and truth by RM within-prompt rank quartile
        qs = np.zeros_like(zrm, int)
        for k in np.unique(g):
            m = np.where(g == k)[0]
            rk = np.argsort(np.argsort(zrm[m]))
            qs[m] = (rk * 4) // len(m)
        r["abs_err_by_RM_quartile"] = [float(E[qs == q].mean()) for q in range(4)]
        r["truth_z_by_RM_quartile"] = [float(zt[qs == q].mean()) for q in range(4)]
        # offline best-of-n per prompt; penalised scores
        sel = {}
        scorers = {"RM": lambda m: zrm[m]}
        for k in (5.0, 10.0, 20.0):
            scorers[f"RM-{k}*mcsd/sd(RM)"] = (lambda kk: (lambda m: zrm[m] - kk * D["mc_sd"][mask][m]
                                                          / D["gen10_oldRM_mean"][mask][m].std(ddof=1)))(k)
        for k in (0.5, 1.0, 2.0):
            scorers[f"RM-{k}*z(disagree)"] = (lambda kk: (lambda m: zrm[m] - kk * zwithin(U[f'disagree_with_{oname}'][m],
                                                                                           np.zeros(len(m)))))(k)
            scorers[f"RM-{k}*mcsd/sd(RM)"] = (lambda kk: (lambda m: zrm[m] - kk * D["mc_sd"][mask][m]
                                                          / D["gen10_oldRM_mean"][mask][m].std(ddof=1)))(k)
        scorers["oracle_truth"] = lambda m: zt[m]
        for sname, f in scorers.items():
            row = {}
            for n in (2, 4, 8, 16):
                per = []
                for k in np.unique(g):
                    m = np.where(g == k)[0]
                    per.append(L.bon_exact_without_replacement(f(m), zt[m], n))
                row[str(n)] = {"mean_truth_z": float(np.mean(per)), "ci95_prompts": boot_prompts(per)}
            sel[sname] = row
        # paired difference vs RM-only at n = 16 and n = 4
        paired = {}
        for sname in scorers:
            if sname in ("RM", "oracle_truth"):
                continue
            for n in (4, 16):
                d = []
                for k in np.unique(g):
                    m = np.where(g == k)[0]
                    d.append(L.bon_exact_without_replacement(scorers[sname](m), zt[m], n)
                             - L.bon_exact_without_replacement(scorers["RM"](m), zt[m], n))
                paired[f"{sname}|n={n}"] = {"mean_diff": float(np.mean(d)), "ci95_prompts": boot_prompts(d),
                                            "n_prompts_better": int(sum(x > 0 for x in d)),
                                            "n_prompts_worse": int(sum(x < 0 for x in d))}
        r["bon_selection"] = sel
        r["bon_paired_vs_RM"] = paired
        res[tname] = r
    out["by_truth_proxy"] = res
    # MC dropout descriptives
    sdm = D["mc_sd"][mask]
    out["mc_dropout"] = {"sd_median": float(np.median(sdm)), "sd_q10_q90": [float(np.quantile(sdm, .1)), float(np.quantile(sdm, .9))],
                         "sd_over_within_prompt_RM_sd": float(np.median(sdm) / np.mean([D["gen10_oldRM_mean"][mask][g == k].std(ddof=1)
                                                                                     for k in np.unique(g)])),
                         "spearman_sd_vs_RM": float(spearmanr(sdm, D["gen10_oldRM_mean"][mask]).statistic),
                         "spearman_sd_vs_RM_within_prompt_z": float(spearmanr(zwithin(sdm, g), zrm).statistic),
                         "spearman_mcmean_vs_det": float(spearmanr(D["mc_mean"][mask], D["R_det"][mask]).statistic),
                         "icc_like_between_prompt_share_of_sd": float(np.var([sdm[g == k].mean() for k in np.unique(g)], ddof=1)
                                                                      / np.var(sdm, ddof=1))}
    return out


def r2():
    d = json.loads((B / "robustness/results_battery.json").read_text(encoding="utf-8"))
    raw = d["raw"]
    rm = {p: np.array(v, float) for p, v in raw["old_rm_sameclips"].items()}
    mild = ["white_snr30", "white_snr20", "pink_snr20", "hum60_snr20", "gain_m6", "gain_p6", "lp8k"]
    mild = [p for p in mild if p in rm]
    orig = rm["orig"]
    sdc = orig.std(ddof=1)
    stack = np.array([rm[p] for p in mild])
    tta_sd = np.vstack([orig, stack]).std(0, ddof=1) / sdc
    sens = np.abs(stack - orig).mean(0) / sdc
    loop_gain = (rm["loop1s"] - orig) / sdc if "loop1s" in rm else None
    out = {"n_clips": int(len(orig)), "mild_probes": mild, "label": d["label"]}
    qs = {"ab_PQ": np.array(raw["ab_PQ"]["orig"], float), "ab_CE": np.array(raw["ab_CE"]["orig"], float),
          "clap": np.array(raw["clap_laion_unfused"]["orig"], float)}
    rows = {}
    zr = (orig - orig.mean()) / sdc
    for qn, q in qs.items():
        zq = (q - q.mean()) / q.std(ddof=1)
        E = np.abs(zr - zq)
        rows[qn] = {"spearman_tta_sd_vs_clean_quality": float(spearmanr(tta_sd, q).statistic),
                    "spearman_tta_sd_vs_abs_err": float(spearmanr(tta_sd, E).statistic),
                    "spearman_sens_vs_abs_err": float(spearmanr(sens, E).statistic)}
    out["relations"] = rows
    out["tta_sd_clean_sd_units"] = {"median": float(np.median(tta_sd)), "max": float(tta_sd.max())}
    if loop_gain is not None:
        out["spearman_tta_sd_vs_loop_exploit_gain"] = float(spearmanr(tta_sd, loop_gain).statistic)
        out["loop_exploit_gain_clean_sd_units_mean"] = float(loop_gain.mean())
    # bootstrap CI for the headline rho (tta_sd vs |err| w.r.t. PQ)
    rng = np.random.default_rng(3)
    zq = (qs["ab_PQ"] - qs["ab_PQ"].mean()) / qs["ab_PQ"].std(ddof=1)
    E = np.abs(zr - zq)
    bs = []
    for _ in range(4000):
        i = rng.integers(0, len(orig), len(orig))
        if len(np.unique(i)) > 3:
            bs.append(spearmanr(tta_sd[i], E[i]).statistic)
    out["ci95_spearman_tta_sd_vs_abs_err_PQ"] = [float(np.nanquantile(bs, .025)), float(np.nanquantile(bs, .975))]
    return out


def r3():
    rows = list(csv.DictReader(open(B / "math/data/perclip_noids.csv", encoding="utf-8")))
    cells = {}
    for r in rows:
        cells.setdefault((r["set"], r["arm"]), []).append(r)
    mets = ["oldRM_mean", "PQ", "CE", "CU", "PC", "CLAP_center10s_music", "MuQ_text_sim"]
    diffs = []
    for (s, a), rr in cells.items():
        if a == "A3" or (s, "A3") not in cells:
            continue
        base = {int(x["prompt_idx"]): x for x in cells[(s, "A3")]}
        d = {}
        for m in mets:
            v = [float(x[m]) - float(base[int(x["prompt_idx"])][m]) for x in rr
                 if int(x["prompt_idx"]) in base and x[m] != "" and base[int(x["prompt_idx"])][m] != ""]
            d[m] = float(np.mean(v)) if v else float("nan")
        d["arm"] = a
        diffs.append(d)
    dRM = np.array([d["oldRM_mean"] for d in diffs])
    out = {"n_cells_vs_A3": len(diffs), "arms": sorted(set(d["arm"] for d in diffs)),
           "label": "REAL-DATA old RM; 30-s-trained policies, panel of 24 prompts per cell; descriptive"}
    out["spearman_dRM_vs"] = {m: float(spearmanr(dRM, [d[m] for d in diffs], nan_policy="omit").statistic)
                              for m in mets[1:]}
    out["frac_cells_RM_up_but_PQ_down"] = float(np.mean([(d["oldRM_mean"] > 0) and (d["PQ"] < 0) for d in diffs]))
    out["mean_dRM_by_arm"] = {a: float(np.mean([d["oldRM_mean"] for d in diffs if d["arm"] == a])) for a in out["arms"]}
    out["mean_dPQ_by_arm"] = {a: float(np.mean([d["PQ"] for d in diffs if d["arm"] == a])) for a in out["arms"]}
    return out


def main():
    D, gid, instr, meta = load_pool()
    res = {"label": "REAL-DATA old RM (reference only); A0 10-s baseline pool; aggregates only",
           "mc_dropout_meta": {k: meta[k] for k in ("T", "seed", "n", "sanity_max_abs_diff_vs_logged",
                                                    "sanity_median_abs_diff_vs_logged")},
           "R1_instr10": r1(D, gid, instr, "instr10"),
           "R1_all20": r1(D, gid, np.ones_like(instr, bool), "all20"),
           "R2_battery": r2(), "R3_policy_panels": r3()}
    RES.mkdir(exist_ok=True)
    (RES / "s5_real_oldrm_results.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("written")


if __name__ == "__main__":
    main()
