"""Assemble results/BENCHMARK_RESULTS.csv, results/COUNTERFACTUAL_SENSITIVITY.csv and results/benchmark_summary.json.

Units of analysis:
  * clip metrics: paired by example_id within one training seed; 95% CI = prompt bootstrap (B = 10000). Prompts are
    the resampling unit for that seed only; method claims need the training seed as unit (only 2 seeds locally).
  * distribution metrics (FD, KID): one value per (seed, arm) against the same-seed base set; p = paired permutation
    (swap arm/base within each prompt). FD-MERT uses frame pooling, layer 12, every 5th frame of three
    independent 10 s chunks (NOT the fadtk FD-MERT input; see EVALUATION_PROTOCOL Tier S).
  * The local reference for FD/KID is the base model (A0), NOT a real-music reference set: these are drift
    distances, not standard FAD. Standard FAD needs the reference set in EVALUATION_PROTOCOL.md (blocked locally).
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core  # noqa: E402
import metrics as M  # noqa: E402
from extract import cache_path, rows  # noqa: E402

SIG = ["trailing_silence_s", "fade_db", "silence_fraction", "clipping_ratio", "flatness_all", "hf_ratio_all"]
AB = ["CE", "CU", "PC", "PQ"]


def _load(kind, uid):
    p = cache_path(kind, uid)
    return np.load(p) if p.exists() else None


def clip_metrics(uid):
    out = {}
    d = _load("aime", uid)
    if d is not None:
        r = d["r"].astype(np.float64)
        out.update(aime_R=r.mean(), aime_body24=r[:24].mean(), aime_tail6=r[24:].mean())
    d = _load("audiobox", uid)
    if d is not None:
        out.update({f"audiobox_{k}": float(v) for k, v in zip(AB, d["scores"])})
    d = _load("muq", uid)
    if d is not None and "sim_full" in d:
        out.update(muq_sim_full=float(d["sim_full"]), muq_sim_win=float(d["sim_win"].mean()))
    d = _load("signal", uid)
    if d is not None:
        out.update({f"sig_{k}": float(d[k]) for k in SIG})
    return out


def frames(uid):
    d = _load("mert", uid)
    return None if d is None else d["f12"].astype(np.float64)


def emb(uid, kind):
    d = _load(kind, uid)
    if d is None:
        return None
    return d["full"].astype(np.float64) if kind == "muq" else d["clip"][12].astype(np.float64)


def suff(uids):
    out = []
    for u in uids:
        x = frames(u)
        out.append((len(x), x.sum(0), x.T @ x))
    return out


def fd_suff(A, B):
    def st(S):
        n = sum(s[0] for s in S)
        mu = sum(s[1] for s in S) / n
        return mu, (sum(s[2] for s in S) - n * np.outer(mu, mu)) / (n - 1)
    return M.frechet(*st(A), *st(B))


def perm_suff(SA, SB, B, seed=0):
    rng = np.random.default_rng(seed)
    obs, ge = fd_suff(SA, SB), 1
    for _ in range(B):
        s = rng.random(len(SA)) < .5
        ge += fd_suff([b if t else a for a, b, t in zip(SA, SB, s)], [a if t else b for a, b, t in zip(SA, SB, s)]) >= obs
    return obs, ge / (B + 1)


def fd_inf_clips(SA, SB, reps=5, seed=0):
    """FD-infinity over clip subsets of the evaluated set, reference = all of SB. Fit in 1/(number of clips): frames
    within a clip are strongly dependent, so the between-clip covariance (the dominant bias source) has n_clips - 1
    degrees of freedom; fitting in 1/frames would treat 450 dependent frames as independent (METRIC_RELIABILITY R4)."""
    rng = np.random.default_rng(seed)
    pts = []
    for n in np.linspace(max(len(SA) // 4, 4), len(SA), 7).astype(int):
        for _ in range(reps):
            sub = [SA[i] for i in rng.choice(len(SA), n, replace=False)]
            pts.append((1 / n, fd_suff(sub, SB)))
    a, b = np.array(pts).T
    return float(np.polyfit(a, b, 1)[1])


def _agg(S, c):
    """Pooled (n, sum, X^T X) of clips with multiplicities c (bootstrap / subset weights)."""
    return [(sum(ci * s[0] for ci, s in zip(c, S)), sum(ci * s[1] for ci, s in zip(c, S)),
             sum(ci * s[2] for ci, s in zip(c, S)))]


def fd_bc_clips(SA, SB, B=100, seed=0):
    """Recording-level (clip) bootstrap bias correction, 2*D - mean(D_boot), both sides resampled by clip
    (Aristorenas, arXiv 2612.00226, Eq. 2 with D_emp = D_sample). Reported NEXT TO the plug-in value."""
    rng = np.random.default_rng(seed)
    d = fd_suff(SA, SB)
    boots = [fd_suff(_agg(SA, np.bincount(rng.integers(0, len(SA), len(SA)), minlength=len(SA))),
                     _agg(SB, np.bincount(rng.integers(0, len(SB), len(SB)), minlength=len(SB)))) for _ in range(B)]
    return float(2 * d - np.mean(boots))


def fd_inf_frames_fadtk_style(uA, uB, steps=25, min_n=500, seed=0):
    """fadtk score_inf applied to these frames: n_frames from min_n to all eval frames (25 values), frames sampled
    WITH replacement from the pooled eval frames, reference = all frames of B, linear fit in 1/n_frames, intercept.
    (fadtk sets no seed; we fix one.) This is the standard FAD-inf recipe, NOT bias-free in the number of clips."""
    rng = np.random.default_rng(seed)
    X = np.concatenate([frames(u) for u in uA])
    Y = np.concatenate([frames(u) for u in uB])
    my, Sy = Y.mean(0), np.cov(Y, rowvar=False)
    pts = []
    for n in np.linspace(min_n, len(X), steps).astype(int):
        Z = X[rng.integers(0, len(X), n)]
        pts.append((1 / n, M.frechet(Z.mean(0), np.cov(Z, rowvar=False), my, Sy)))
    a, b = np.array(pts).T
    return float(np.polyfit(a, b, 1)[1])


def fd_curve_clips(SA, SB, sizes=(10, 20, 30, 40), reps=5, seed=0):
    """Mean plug-in FD when BOTH sides use n_c clips (same subset of prompts on both sides)."""
    rng = np.random.default_rng(seed)
    out = {}
    for n in sizes:
        n = min(n, len(SA))
        v = []
        for _ in range(reps):
            idx = rng.choice(len(SA), n, replace=False)
            v.append(fd_suff([SA[i] for i in idx], [SB[i] for i in idx]))
        out[int(n)] = [float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0]
    return out


def kid_perm(EA, EB, B, seed=0):
    rng = np.random.default_rng(seed)
    obs, ge = M.kid(EA, EB), 1
    for _ in range(B):
        s = (rng.random(len(EA)) < .5)[:, None]
        ge += M.kid(np.where(s, EB, EA), np.where(s, EA, EB)) >= obs
    return obs, ge / (B + 1)


def row(**k):
    base = dict(set="", budget="", arm="", training_seed="", metric="", variant="", value="", base_value="",
                delta_vs_base="", ci_lo="", ci_hi="", p_value="", n_clips="", n_prompts="", reference="", status="",
                source="")
    base.update({a: (float(f"{v:.6g}") if isinstance(v, float) else v) for a, v in k.items()})  # 6 significant digits (m3)
    return base


def paired_block(out, setname, budget, seed, arm, A, Bse, ref_arm, perm_B, source):
    """A, Bse: dict example_id -> uid for the arm and its reference arm (same seed / pair set)."""
    keys = sorted(set(A) & set(Bse))
    ca = {k: clip_metrics(A[k]) for k in keys}
    cb = {k: clip_metrics(Bse[k]) for k in keys}
    for m in sorted(ca[keys[0]]):
        if not all(m in ca[k] and m in cb[k] for k in keys):
            continue
        a = np.array([ca[k][m] for k in keys])
        b = np.array([cb[k][m] for k in keys])
        mu, lo, hi = M.boot_ci(a - b)
        out.append(row(set=setname, budget=budget, arm=arm, training_seed=seed, metric=m, variant="standard-per-clip",
                       value=float(a.mean()), base_value=float(b.mean()), delta_vs_base=mu, ci_lo=lo, ci_hi=hi,
                       n_clips=len(keys), n_prompts=len(keys), reference=ref_arm, status="done-local", source=source))
    if all(_load("mert", A[k]) is not None and _load("mert", Bse[k]) is not None for k in keys):
        SA, SB = suff([A[k] for k in keys]), suff([Bse[k] for k in keys])
        obs, p = perm_suff(SA, SB, perm_B)
        out.append(row(set=setname, budget=budget, arm=arm, training_seed=seed, metric="FD_MERT95M_L12_frame",
                       variant=f"drift-vs-{ref_arm} (not FAD: no real-music reference)", value=obs, p_value=p,
                       n_clips=len(keys), n_prompts=len(keys), reference=ref_arm, status="done-local", source=source))
        out.append(row(set=setname, budget=budget, arm=arm, training_seed=seed, metric="FDinf_MERT95M_L12_frame",
                       variant=f"drift-vs-{ref_arm}; eval-side extrapolation in 1/n_clips (partial: reference side not extrapolated, residual bias remains; R4)",
                       value=fd_inf_clips(SA, SB), n_clips=len(keys), reference=ref_arm, status="done-local",
                       source=source))
        out.append(row(set=setname, budget=budget, arm=arm, training_seed=seed, metric="FDinf_MERT95M_L12_frame",
                       variant=f"drift-vs-{ref_arm}; standard fadtk-style: frame resampling, 1/n_frames",
                       value=fd_inf_frames_fadtk_style([A[k] for k in keys], [Bse[k] for k in keys]),
                       n_clips=len(keys), reference=ref_arm, status="done-local", source=source))
        out.append(row(set=setname, budget=budget, arm=arm, training_seed=seed, metric="FDbc_MERT95M_L12_frame",
                       variant=f"drift-vs-{ref_arm}; clip bootstrap bias correction B=100 (2612.00226)",
                       value=fd_bc_clips(SA, SB), n_clips=len(keys), reference=ref_arm, status="done-local",
                       source=source))
    if all(_load("muq", A[k]) is not None and _load("muq", Bse[k]) is not None for k in keys):
        EA, EB = np.stack([emb(A[k], "muq") for k in keys]), np.stack([emb(Bse[k], "muq") for k in keys])
        obs, p = kid_perm(EA, EB, 1000)
        out.append(row(set=setname, budget=budget, arm=arm, training_seed=seed, metric="KID_MuQMuLan_clip",
                       variant=f"drift-vs-{ref_arm}", value=obs, p_value=p, n_clips=len(keys), reference=ref_arm,
                       status="done-local", source=source))
        out.append(row(set=setname, budget=budget, arm=arm, training_seed=seed, metric="FD_MuQMuLan_clip",
                       variant=f"drift-vs-{ref_arm}; n < d (512): unreliable, shown for completeness",
                       value=M.fd(EA, EB), n_clips=len(keys), reference=ref_arm, status="done-local-unreliable",
                       source=source))
    return keys


def main(perm_B=200):
    R = rows(core.ROOT / "results/manifest.csv")
    out, summ = [], {}
    by = defaultdict(dict)
    for r in R:
        by[(r["set"], r["training_seed"], r["arm"])][r["example_id"]] = r["uid"]
    # 1. regenerated 2560-sample models vs the same-seed base
    for seed in ("42", "45"):
        arms = sorted(a for (s, sd, a) in by if s == "regen2560" and sd == seed)
        base = by[("regen2560", seed, "A0")]
        for arm in arms:
            if arm == "A0":
                for m in sorted(clip_metrics(next(iter(base.values())))):
                    v = np.array([clip_metrics(u).get(m, np.nan) for u in base.values()])
                    out.append(row(set="regen2560", budget=0, arm="A0", training_seed=seed, metric=m,
                                   variant="standard-per-clip", value=float(np.nanmean(v)), n_clips=len(v),
                                   n_prompts=len(v), status="done-local", source="laptop_regen"))
                continue
            paired_block(out, "regen2560", 2560, seed, arm, by[("regen2560", seed, arm)], base, "A0", perm_B,
                         "laptop_regen")
    # noise floor: base model, same prompts, different generation seed (and A3 / A6 across training seeds)
    for arm in ("A0", "A3", "A6"):
        a, b = by[("regen2560", "42", arm)], by[("regen2560", "45", arm)]
        keys = sorted(set(a) & set(b))
        SA, SB = suff([a[k] for k in keys]), suff([b[k] for k in keys])
        EA, EB = np.stack([emb(a[k], "muq") for k in keys]), np.stack([emb(b[k], "muq") for k in keys])
        ua, ub = [a[k] for k in keys], [b[k] for k in keys]
        summ[f"floor_{arm}_s42_vs_s45"] = {"note": ("A0: same model, same prompts, different generation seed -> true FD = 0"
                                                    if arm == "A0" else "different training seeds: not an exact null"),
                                           "n_clips": len(keys),
                                           "FD_MERT95M_L12_frame": fd_suff(SA, SB),
                                           "FDinf_frames_fadtk_style": fd_inf_frames_fadtk_style(ua, ub),
                                           "FDinf_clips": fd_inf_clips(SA, SB),
                                           "FDbc_clips": fd_bc_clips(SA, SB),
                                           "FD_vs_n_clips": fd_curve_clips(SA, SB),
                                           "KID_MuQ": M.kid(EA, EB),
                                           "same_prompt_cos_dist_MuQ": float(np.mean(
                                               1 - np.sum(EA * EB, 1) / np.linalg.norm(EA, axis=1)
                                               / np.linalg.norm(EB, axis=1)))}
    # diversity across prompts (MuQ clip embeddings)
    for (s, sd, a), d in by.items():
        if s == "regen2560":
            summ.setdefault("diversity_across_prompts_MuQ", {})[f"s{sd}_{a}"] = M.mean_pairwise_cos_dist(
                np.stack([emb(u, "muq") for u in d.values()]))
    # window effects (R8): MuQ full-clip vs per-10 s window similarity; AIME per 10 s segment; per seed and arm
    we = {}
    for (s_, sd, a), d in sorted(by.items()):
        if s_ != "regen2560":
            continue
        mw = [_load("muq", u) for u in d.values()]
        ai = [_load("aime", u) for u in d.values()]
        if all(x is not None for x in mw + ai):
            we[f"s{sd}_{a}"] = {"n": len(d), "muq_sim_full": float(np.mean([x["sim_full"] for x in mw])),
                               "muq_sim_win_0_10_20": [float(v) for v in np.mean([x["sim_win"] for x in mw], 0)],
                               "aime_seg_0_10_20": [float(v) for v in np.mean(
                                   [x["r"].astype(np.float64).reshape(3, 10).mean(1) for x in ai], 0)]}
    for sd in ("42", "45"):
        for a in ("A6", "A6_perm", "B1"):
            if f"s{sd}_{a}" in we and f"s{sd}_A3" in we:
                x, y = we[f"s{sd}_{a}"], we[f"s{sd}_A3"]
                we[f"s{sd}_{a}_minus_A3"] = {k: (np.subtract(x[k], y[k]).round(6).tolist() if isinstance(x[k], list)
                                               else round(x[k] - y[k], 6)) for k in x if k != "n"}
    (core.ROOT / "results" / "window_effects.json").write_text(json.dumps(we, indent=1), encoding="utf-8")
    # 2. Codex's 24-prompt A3/A6 pairs (320 / 1280)
    #    arms come from sidecar checkpoint names (build_manifest.pair_arm); the s50 triplet adds the A6->A3 switch
    for (s, sd, a) in sorted(by):
        if not s.startswith("pair"):
            continue
        for arm, ref in (("A6", "A3"), ("A6to3_switch", "A6"), ("A6to3_switch", "A3")):
            if a == arm and (s, sd, ref) in by:
                paired_block(out, s, int(s[4:].split(":")[0]), sd, arm, by[(s, sd, arm)], by[(s, sd, ref)], ref,
                             perm_B, "codex audiobox_local pairs")
    # 3. counterfactual sensitivity of every evaluator (80 base clips, both seeds)
    cf = defaultdict(dict)
    for r in R:
        if r["set"] == "cf":
            cf[r["transform"]][(r["training_seed"], r["example_id"])] = r["uid"]
    cfo = []
    orig = cf["orig"]
    keys = sorted(orig)
    co = {k: clip_metrics(orig[k]) for k in keys}
    SO = suff([orig[k] for k in keys])
    EO = np.stack([emb(orig[k], "muq") for k in keys])
    for t, kind in core.TRANSFORMS.items():
        if t == "orig":
            continue
        ct = {k: clip_metrics(cf[t][k]) for k in keys}
        for m in sorted(co[keys[0]]):
            a = np.array([ct[k][m] for k in keys])
            b = np.array([co[k][m] for k in keys])
            mu, lo, hi = M.boot_ci(a - b)
            sd = float(b.std(ddof=1)) or float("nan")
            cfo.append(dict(transform=t, kind=kind, metric=m, orig_mean=round(float(b.mean()), 6),
                            delta=round(mu, 6), ci_lo=round(lo, 6), ci_hi=round(hi, 6),
                            delta_over_between_clip_sd=round(mu / sd, 3), frac_clips_decreased=round(float(
                                np.mean(a < b)), 3), n_clips=len(keys)))
        obs, p = perm_suff(suff([cf[t][k] for k in keys]), SO, 50)
        cfo.append(dict(transform=t, kind=kind, metric="FD_MERT95M_L12_frame(vs orig)", delta=round(obs, 4),
                        n_clips=len(keys), p_value=p))
        ET = np.stack([emb(cf[t][k], "muq") for k in keys])
        cfo.append(dict(transform=t, kind=kind, metric="KID_MuQMuLan_clip(vs orig)", delta=float(f"{M.kid(ET, EO):.6g}"),
                        n_clips=len(keys)))
    res = core.ROOT / "results"
    cols = list(row().keys())
    with open(res / "BENCHMARK_RESULTS_local.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, cols, lineterminator="\n")
        w.writeheader()
        w.writerows(out)
    cc = ["transform", "kind", "metric", "orig_mean", "delta", "ci_lo", "ci_hi", "delta_over_between_clip_sd",
          "frac_clips_decreased", "n_clips", "p_value"]
    with open(res / "COUNTERFACTUAL_SENSITIVITY.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, cc, lineterminator="\n", restval="")
        w.writeheader()
        w.writerows(cfo)
    (res / "benchmark_summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    print(len(out), len(cfo))


if __name__ == "__main__":
    main()
