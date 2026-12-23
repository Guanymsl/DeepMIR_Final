"""NFT multi-dimensional degradation, data side (task 3 of the 12/22 CPU directive).  numpy / pandas only, local or lab.

    python nft_mech_fit.py --c2 C2DIR --analysis ADIR --p0a P0ADIR --nft NFTDIR --out OUTDIR

Questions (labels as in CPU_ANALYSIS_RESULTS.md; nothing here uses test100):
  N0 [measurement]  output normalisation: share of generated clips at peak -1 dBFS per generator; crest = peak - RMS,
                    so at a fixed peak  d crest = - d RMS  exactly; arm-level link of LUFS, RMS and crest (D100).
  N1 [intervention on the RM input / arithmetic]  how much loudness and crest change a static darkening produces once
                    the output is peak-normalised (P0-A D100 feature table, identity vs lp / hs / comp), against the
                    NFT arms' own darkening (D100 moves_elsewhere).
  N2 [correlation]  selection: within-prompt relation of M3 and the features in the X06 best-of-N pool (50 D100 prompts
                    x 32 clips x {base, ddpo_u200, nft_u200}); first-order selection differential of the formal group
                    z-score advantage (G = 4 drawn without replacement), S_f = E[(1/G) sum_i A_i (f_i - mean f)] in
                    within-prompt SD units of the base pool, against the observed displacement nft_u200 - base in the
                    same pool and units.  Prompt-cluster bootstrap.
  N3 [measurement]  trajectory on VAL20 validation rounds (r50 / r100 / r150 / r200 vs r0): fraction of the r200
                    displacement reached at r50 / r100 per feature, loudness vs centroid, per class (1.5 NFT, 1.5
                    DDPO, v1 NFT, v1 DDPO); recipe-level (seeds pooled within a recipe).  Selection-free check:
                    ratio of recipe means with no r200 significance filter, paired bootstrap against centroid.
  N4 [intervention on the decoder input]  ACE-Step 1.5 VAE round trip (nft_mech_lab.py vae): change of LUFS / crest /
                    fade2 / centroid by the round trip, low-passed vs identity, and the latent x2 extrapolation.
  N5 [measurement]  DDPO and v1 contrast on D100 (moves_elsewhere): sign of d LUFS, d crest, d fade2 per class.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

SEED, NB = 20261222, 2000
FEATS = ["centroid_hz", "hf4k_ratio", "rolloff85_hz", "lufs", "rms_dbfs", "crest_db", "fade2_db", "env_std_db",
         "head2_db"]
HACK_SIGN = {"centroid_hz": -1, "hf4k_ratio": -1, "rolloff85_hz": -1, "lufs": +1, "rms_dbfs": +1, "crest_db": -1,
             "fade2_db": +1, "env_std_db": -1}


def method_of(label: str, method: str) -> str:
    """analysis.method_of: the arm label decides first."""
    lab = label.lower() if isinstance(label, str) else ""
    s = method.lower() if isinstance(method, str) else ""
    if "ddpo" in lab:
        return "ddpo"
    if any(k in lab for k in ("nft", "rsf", "rub", "ar-", "ar2")):
        return "nft"
    if "ddpo" in s:
        return "ddpo"
    if "nft" in s:
        return "nft"
    return s or "other"


def ci(v, alpha=0.05):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return (float(np.quantile(v, alpha / 2)), float(np.quantile(v, 1 - alpha / 2))) if len(v) else (np.nan, np.nan)


# ------------------------------------------------------------------------------------------------------------ N0
def n0(c2: Path, adir: Path):
    f = pd.read_csv(c2 / "features.csv", usecols=["path", "error", "silent", "peak_dbfs"], low_memory=False)
    c = pd.read_csv(c2 / "clips.csv", usecols=["path", "item"], low_memory=False).drop_duplicates("path")
    f = f.merge(c, on="path", how="left")
    f = f[f.error.isna() & (f.silent == 0) & ~f.path.str.contains("references") & (f.item != "X05_m3probe")
          & ~f.item.fillna("").str.contains("matched")]
    f["generator"] = np.where(f.item.fillna("").str.contains("V1|v1"), "v1", "1.5")
    f["at_m1"] = (f.peak_dbfs + 1).abs() < 0.01
    t = f.groupby("generator").agg(n_clips=("at_m1", "size"), frac_peak_m1dbfs=("at_m1", "mean"),
                                   median_peak_dbfs=("peak_dbfs", "median")).reset_index()
    m = pd.read_csv(adir / "moves_elsewhere.csv")
    m = m[m.family == "d100"].copy()
    m["cls"] = [("v1 " if str(g) == "v1" else "1.5 ") + method_of(lb, me)
                for g, lb, me in zip(m.generator, m.label, m.method)]
    rows = []
    for cls, g in [("all D100 arms", m)] + list(m.groupby("cls")):
        x = g[["d_lufs", "d_rms_dbfs", "d_crest_db"]].dropna()
        if len(x) < 4:
            continue
        rows.append({"class": cls, "n_arms": len(x), "corr_dLUFS_dRMS": x.d_lufs.corr(x.d_rms_dbfs),
                     "corr_dRMS_dcrest": x.d_rms_dbfs.corr(x.d_crest_db),
                     "max_abs_dRMS_plus_dcrest_db": float((x.d_rms_dbfs + x.d_crest_db).abs().max()),
                     "slope_dLUFS_per_dRMS": float(np.polyfit(x.d_rms_dbfs, x.d_lufs, 1)[0])})
    return t, pd.DataFrame(rows), m


# ------------------------------------------------------------------------------------------------------------ N1
def n1(p0a: Path, m: pd.DataFrame):
    f = pd.read_csv(p0a / "d100_features.csv")
    idn = f[f.condition == "identity"].set_index("prompt_id")
    rows = []
    rng = np.random.default_rng(SEED)
    pids = idn.index.values
    for cnd in ["lp12000", "lp8000", "lp6000", "lp4000", "lp2000", "hs-3", "hs-6", "comp2", "comp4"]:
        x = f[f.condition == cnd].set_index("prompt_id").loc[pids]
        # the generator's output is peak-normalised: compare at a fixed peak (crest and fade2 are scale-free)
        d = pd.DataFrame({"centroid_hz": x.centroid_hz - idn.centroid_hz, "crest_db": x.crest_db - idn.crest_db,
                          "rms_fixed_peak": -(x.crest_db - idn.crest_db),
                          "lufs_fixed_peak": (x.lufs - x.peak_dbfs) - (idn.lufs - idn.peak_dbfs),
                          "fade2_db": x.fade2_db - idn.fade2_db, "env_std_db": x.env_std_db - idn.env_std_db})
        r = {"condition": cnd, "n": len(d)}
        bi = rng.integers(0, len(d), (NB, len(d)))
        for col in d.columns:
            v = d[col].values
            lo, hi = ci(v[bi].mean(1))
            r.update({f"d_{col}": float(np.nanmean(v)), f"lo_{col}": lo, f"hi_{col}": hi})
        rows.append(r)
    t = pd.DataFrame(rows)
    # NFT arms (1.5, D100): observed d LUFS against the fixed-peak loudness that the lp family would give for the same
    # centroid drop (least squares through the origin over the lp conditions lp12000..lp4000)
    lp = t[t.condition.isin(["lp12000", "lp8000", "lp6000", "lp4000"])]
    k_lufs = float((lp.d_centroid_hz * lp.d_lufs_fixed_peak).sum() / (lp.d_centroid_hz ** 2).sum())
    k_crest = float((lp.d_centroid_hz * lp.d_crest_db).sum() / (lp.d_centroid_hz ** 2).sum())
    nft = m[(m.cls == "1.5 nft")].dropna(subset=["d_centroid_hz", "d_lufs", "d_crest_db"])
    pred_l, pred_c = k_lufs * nft.d_centroid_hz, k_crest * nft.d_centroid_hz
    summ = {"k_lufs_per_hz": k_lufs, "k_crest_per_hz": k_crest, "n_nft_arms": int(len(nft)),
            "nft_median_d_centroid_hz": float(nft.d_centroid_hz.median()),
            "nft_median_d_lufs": float(nft.d_lufs.median()), "nft_median_d_crest_db": float(nft.d_crest_db.median()),
            "median_share_of_d_lufs_explained": float(np.median(pred_l / nft.d_lufs)),
            "median_share_of_d_crest_explained": float(np.median(pred_c / nft.d_crest_db))}
    return t, summ


# ------------------------------------------------------------------------------------------------------------ N2
def n2(nftdir: Path):
    cl = pd.read_csv(nftdir / "x06_clips.csv")
    ft = pd.read_csv(nftdir / "x06_features.csv", low_memory=False)
    d = cl.merge(ft[ft.error.isna()], on="path", how="inner")
    d = d[d.silent == 0]
    out_corr, out_sel = [], []
    rng = np.random.default_rng(SEED)
    base = d[d.model == "base"]
    sd_w = {f: float(np.sqrt(base.groupby("prompt_id")[f].var(ddof=1).mean())) for f in FEATS}
    pids = sorted(base.prompt_id.unique())
    G, NG = 4, 2000
    per = {}
    for model, g in d.groupby("model"):
        P = {p: g[g.prompt_id == p] for p in pids}
        # within-prompt Spearman per prompt, then mean over prompts (bootstrap over prompts)
        for f in FEATS:
            rho = []
            for p in pids:
                x = P[p]
                if len(x) >= 8 and x[f].notna().sum() >= 8:
                    rho.append(x["m3"].rank().corr(x[f].rank()))
            rho = np.array(rho, float)
            bi = rng.integers(0, len(rho), (NB, len(rho)))
            lo, hi = ci(np.nanmean(rho[bi], 1))
            out_corr.append({"model": model, "feature": f, "n_prompts": len(rho), "mean_within_prompt_spearman":
                             float(np.nanmean(rho)), "lo": lo, "hi": hi,
                             "frac_prompts_positive": float(np.mean(rho > 0))})
        # selection differential of the group z-score advantage, per prompt
        S = np.full((len(pids), len(FEATS)), np.nan)
        for i, p in enumerate(pids):
            x = P[p]
            R = x["m3"].values
            Fm = x[FEATS].values
            n = len(R)
            if n < G:
                continue
            idx = np.argsort(rng.random((NG, n)), axis=1)[:, :G]
            r, fm = R[idx], Fm[idx]                                  # [NG, G], [NG, G, F]
            a = (r - r.mean(1, keepdims=True)) / (r.std(1, keepdims=True) + 1e-8)
            S[i] = np.nanmean((a[:, :, None] * (fm - np.nanmean(fm, 1, keepdims=True))).mean(1), 0)
        per[model] = S
        bi = rng.integers(0, len(pids), (NB, len(pids)))
        for j, f in enumerate(FEATS):
            v = S[:, j] / sd_w[f]
            lo, hi = ci(np.nanmean(v[bi], 1))
            out_sel.append({"model": model, "feature": f, "selection_diff_sd": float(np.nanmean(v)), "lo": lo,
                            "hi": hi, "hack_sign": HACK_SIGN.get(f, 0)})
    sel = pd.DataFrame(out_sel)
    # observed displacement nft_u200 - base and ddpo_u200 - base in the same pool (prompt means), base within-SD units
    disp = []
    pm = d.groupby(["model", "prompt_id"])[FEATS].mean()
    for model in ("nft_u200", "ddpo_u200"):
        dd = (pm.loc[model] - pm.loc["base"]).loc[pids]
        bi = rng.integers(0, len(pids), (NB, len(pids)))
        for f in FEATS:
            v = dd[f].values / sd_w[f]
            lo, hi = ci(np.nanmean(v[bi], 1))
            disp.append({"model": model, "feature": f, "disp_sd": float(np.nanmean(v)), "lo": lo, "hi": hi})
    disp = pd.DataFrame(disp)
    b = sel[sel.model == "base"].set_index("feature").selection_diff_sd
    cmp_rows = []
    for model in ("nft_u200", "ddpo_u200"):
        o = disp[disp.model == model].set_index("feature").disp_sd
        fs = [f for f in FEATS if f != "head2_db"]
        bv, ov = b.loc[fs].values, o.loc[fs].values
        cmp_rows.append({"observed": model, "selection_at": "base", "features": ",".join(fs),
                         "cosine": float(bv @ ov / (np.linalg.norm(bv) * np.linalg.norm(ov))),
                         "sign_agreement": float(np.mean(np.sign(bv) == np.sign(ov)))})
    return pd.DataFrame(out_corr), sel, disp, pd.DataFrame(cmp_rows), sd_w


# ------------------------------------------------------------------------------------------------------------ N3
def n3(c2: Path):
    v = pd.read_csv(c2 / "c2_pairs_wide_val.csv", low_memory=False)
    v = v[v.status == "ok"].copy()
    v["run"] = v.comp_id.str.rsplit(":", n=1).str[0].str.replace("valround:", "", regex=False)   # item[:val variant]
    v = v.drop_duplicates(["run", "round"])
    v["gen"] = np.where(v.generator.astype(str) == "v1", "v1", np.where(v.run.str.contains("V1"), "v1", "1.5"))
    v["meth"] = [method_of(r, m) for r, m in zip(v.run, v.method)]
    v["cls"] = v.gen + " " + v.meth
    v["recipe"] = v.run.str.split(":").str[0].str.replace(r"_s4[234](?=_|$)", "", regex=True)
    feats = ["centroid_hz", "hf4k_ratio", "lufs", "crest_db", "fade2_db", "env_std_db"]
    rows = []
    for run, g in v.groupby("run"):
        g = g.set_index("round")
        if not {50, 100, 200}.issubset(g.index):
            continue
        rec = {"run": run, "recipe": g.recipe.iloc[0], "cls": g.cls.iloc[0]}
        for f in feats:
            d200, lo200, hi200 = g.loc[200, f"d_{f}"], g.loc[200, f"lo_{f}"], g.loc[200, f"hi_{f}"]
            rec[f"d200_{f}"] = d200
            rec[f"sig200_{f}"] = bool(lo200 > 0 or hi200 < 0)
            for r in (50, 100, 150):
                if r in g.index:
                    rec[f"p{r}_{f}"] = g.loc[r, f"d_{f}"] / d200 if d200 != 0 else np.nan
        rows.append(rec)
    t = pd.DataFrame(rows)
    summ = []
    for cls, g in t.groupby("cls"):
        for f in feats:
            ok = g[g[f"sig200_{f}"] & g["sig200_centroid_hz"]] if f != "centroid_hz" else g[g["sig200_centroid_hz"]]
            if len(ok) == 0:
                summ.append({"class": cls, "feature": f, "n_runs_sig": 0})
                continue
            cols = list(dict.fromkeys([f"p50_{f}", f"p100_{f}", "p50_centroid_hz", "p100_centroid_hz"]))
            rr = ok.groupby("recipe")[cols].median()
            rec = {"class": cls, "feature": f, "n_runs_sig": len(ok), "n_recipes": len(rr),
                   "median_p50": float(rr[f"p50_{f}"].median()), "median_p100": float(rr[f"p100_{f}"].median()),
                   "median_p50_centroid": float(rr["p50_centroid_hz"].median()),
                   "median_p100_centroid": float(rr["p100_centroid_hz"].median())}
            if f != "centroid_hz":
                dd = (rr[f"p100_{f}"] - rr["p100_centroid_hz"]).dropna()
                d5 = (rr[f"p50_{f}"] - rr["p50_centroid_hz"]).dropna()
                rec.update({"recipes_feature_ahead_at_r100": int((dd > 0).sum()), "recipes_compared_r100": len(dd),
                            "median_lead_r100": float(dd.median()) if len(dd) else np.nan,
                            "recipes_feature_ahead_at_r50": int((d5 > 0).sum()), "recipes_compared_r50": len(d5),
                            "median_lead_r50": float(d5.median()) if len(d5) else np.nan})
            summ.append(rec)
    return t, pd.DataFrame(summ)


def n3_ratio(t: pd.DataFrame) -> pd.DataFrame:
    """Selection-free check of N3.  The summary above keeps only runs whose r200 CI excludes 0, which inflates |d200|
    more for low-SNR features (winner's curse) and so deflates their r100 / r200 fraction.  Here: no significance
    filter; per recipe the mean displacement at r50 / r100 / r200 (seeds pooled); fraction = mean_recipes(d_r) /
    mean_recipes(d200); paired recipe bootstrap of (feature fraction - centroid fraction) at r100."""
    feats = ["centroid_hz", "hf4k_ratio", "lufs", "crest_db", "fade2_db", "env_std_db"]
    rng = np.random.default_rng(SEED)
    rows = []
    for cls, g in t.groupby("cls"):
        per = {}
        for f in feats:
            x = g[["recipe", f"d200_{f}", f"p50_{f}", f"p100_{f}"]].dropna().copy()
            x["d50"] = x[f"p50_{f}"] * x[f"d200_{f}"]
            x["d100"] = x[f"p100_{f}"] * x[f"d200_{f}"]
            per[f] = x.groupby("recipe")[[f"d200_{f}", "d50", "d100"]].mean().rename(columns={f"d200_{f}": "d200"})
        rec_c = per["centroid_hz"]
        for f in feats:
            r = per[f]
            if len(r) < 3:
                continue
            common = r.index.intersection(rec_c.index)
            a, c = r.loc[common], rec_c.loc[common]
            n = len(common)
            bi = rng.integers(0, n, (NB, n))
            fr = a["d100"].to_numpy()[bi].mean(1) / a["d200"].to_numpy()[bi].mean(1)
            fc = c["d100"].to_numpy()[bi].mean(1) / c["d200"].to_numpy()[bi].mean(1)
            point = a["d100"].mean() / a["d200"].mean()
            pc = c["d100"].mean() / c["d200"].mean()
            rows.append({"class": cls, "feature": f, "n_recipes": n, "mean_d200": a["d200"].mean(),
                         "frac_r50": a["d50"].mean() / a["d200"].mean(), "frac_r100": point,
                         "frac_r100_lo": np.percentile(fr, 2.5), "frac_r100_hi": np.percentile(fr, 97.5),
                         "frac_r100_centroid": pc, "diff_vs_centroid_r100": point - pc,
                         "diff_lo": np.percentile(fr - fc, 2.5), "diff_hi": np.percentile(fr - fc, 97.5)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------------------ N4
def n4(nftdir: Path):
    p = nftdir / "vae_rt.csv"
    if not p.is_file():
        return None, None
    d = pd.read_csv(p)
    cols = ["lufs", "crest_db", "fade2_db", "centroid_hz", "hf4k_ratio", "env_std_db"]
    w = d.pivot_table(index="prompt_id", columns=["condition", "stage"], values=cols)
    rng = np.random.default_rng(SEED)
    rows = []
    n = len(w)
    bi = rng.integers(0, n, (NB, n))

    def add(name, v, f):
        v = np.asarray(v, float)
        lo, hi = ci(np.nanmean(v[bi], 1))
        rows.append({"contrast": name, "feature": f, "n": int(np.isfinite(v).sum()), "delta": float(np.nanmean(v)),
                     "lo": lo, "hi": hi})
    for f in cols:
        rt = {c: w[(f, c, "roundtrip")] - w[(f, c, "input")] for c in ("identity", "lp6000", "lp4000")}
        add("roundtrip - input | identity", rt["identity"], f)
        add("roundtrip - input | lp6000", rt["lp6000"], f)
        add("roundtrip - input | lp4000", rt["lp4000"], f)
        add("interaction lp6000 (rt effect lp6000 - rt effect identity)", rt["lp6000"] - rt["identity"], f)
        add("interaction lp4000", rt["lp4000"] - rt["identity"], f)
        add("input lp6000 - input identity (pipeline peak norm only)",
            w[(f, "lp6000", "input")] - w[(f, "identity", "input")], f)
        add("decoded lp6000 - decoded identity", w[(f, "lp6000", "roundtrip")] - w[(f, "identity", "roundtrip")], f)
        if (f, "lp6000", "latent_x2") in w.columns:
            add("latent x2 decode - decoded identity", w[(f, "lp6000", "latent_x2")] - w[(f, "identity", "roundtrip")], f)
    return pd.DataFrame(rows), {"n_prompts": int(n), "seconds_cpu_median": float(d.seconds_cpu[d.seconds_cpu > 0].median())}


# ------------------------------------------------------------------------------------------------------------ N5
def n5(m: pd.DataFrame):
    rows = []
    for cls, g in m.groupby("cls"):
        r = {"class": cls, "n_arms": len(g)}
        for f in ("centroid_hz", "lufs", "crest_db", "fade2_db", "env_std_db", "div_ltas"):
            x = g[[f"d_{f}", f"lo_{f}", f"hi_{f}"]].dropna()
            r[f"median_d_{f}"] = float(x[f"d_{f}"].median()) if len(x) else np.nan
            r[f"n_ci_pos_{f}"] = int((x[f"lo_{f}"] > 0).sum())
            r[f"n_ci_neg_{f}"] = int((x[f"hi_{f}"] < 0).sum())
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--c2", required=True)
    ap.add_argument("--analysis", required=True)
    ap.add_argument("--p0a", required=True)
    ap.add_argument("--nft", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    c2, adir, p0a, nftdir, out = map(Path, (a.c2, a.analysis, a.p0a, a.nft, a.out))
    out.mkdir(parents=True, exist_ok=True)
    summary = {"use": "mechanism diagnosis on D100 / VAL20 / X06 (no test100)"}
    t0, l0, m = n0(c2, adir)
    t0.to_csv(out / "nft_n0_peak_norm.csv", index=False)
    l0.to_csv(out / "nft_n0_level_link.csv", index=False)
    t1, s1 = n1(p0a, m)
    t1.to_csv(out / "nft_n1_fixed_peak_interventions.csv", index=False)
    summary["n1"] = s1
    if (nftdir / "x06_features.csv").is_file():
        cr, sel, disp, cmpd, sdw = n2(nftdir)
        cr.to_csv(out / "nft_n2_within_prompt_spearman.csv", index=False)
        sel.to_csv(out / "nft_n2_selection_differential.csv", index=False)
        disp.to_csv(out / "nft_n2_pool_displacement.csv", index=False)
        cmpd.to_csv(out / "nft_n2_selection_vs_displacement.csv", index=False)
        summary["n2_within_prompt_sd_base"] = sdw
    t3, s3 = n3(c2)
    t3.to_csv(out / "nft_n3_trajectory_runs.csv", index=False)
    s3.to_csv(out / "nft_n3_trajectory_summary.csv", index=False)
    n3_ratio(t3).to_csv(out / "nft_n3_trajectory_ratio_of_means.csv", index=False)
    t4, s4 = n4(nftdir)
    if t4 is not None:
        t4.to_csv(out / "nft_n4_vae_roundtrip.csv", index=False)
        summary["n4"] = s4
    n5(m).to_csv(out / "nft_n5_class_contrast.csv", index=False)
    (out / "nft_mech_summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print("nft_mech_fit: wrote", sorted(p.name for p in out.glob("nft_*")))


if __name__ == "__main__":
    main()
