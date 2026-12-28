"""P1a analyses 3 and 4: reward-hacking diagnostics on existing data + keyword stratification.
Every use of the TEST set below is: reuse of the formal test set, exploratory, not used for any selection."""
import re, zlib
import numpy as np, pandas as pd
from scipy import stats
from p1a_common import *

# ---------------- keyword map (fixed BEFORE looking at category counts) ----------------
GENRE = {
 "rock_metal_punk": r"\b(rock|metal|punk|grunge)\b",
 "electronic_dance": r"\b(electronic|techno|house|edm|trance|dubstep|electro|dance|synthwave|chiptune|drum and bass|dnb|club)\b",
 "ambient_cinematic": r"\b(ambient|atmospheric|cinematic|soundtrack|ethereal|new age|soundscape|score)\b",
 "hiphop_rnb": r"\b(hip hop|hip-hop|rap|trap|r&b|rnb)\b",
 "jazz_blues_funk_soul": r"\b(jazz|blues|funk|soul|swing|bebop)\b",
 "classical_orchestral": r"\b(classical|orchestra|orchestral|symphonic|symphony|baroque|chamber|concerto)\b",
 "folk_country_world": r"\b(folk|country|bluegrass|reggae|latin|bossa nova|flamenco|salsa|celtic|traditional)\b",
 "pop": r"\b(pop)\b",
}
INSTR = {
 "guitar": r"\bguitars?\b",
 "piano_keys": r"\b(piano|keyboard|keys|organ|rhodes|harpsichord)\b",
 "synth": r"\b(synth|synths|synthesizer|synthesizers|synthesiser)\b",
 "drums_percussion": r"\b(drums?|percussion|snare|hi-hats?|kick|cymbals?|tabla|conga)\b",
 "strings": r"\b(violins?|violas?|cellos?|strings?|fiddle)\b",
 "brass_wind": r"\b(trumpets?|trombone|saxophone|sax|flutes?|clarinet|horns?|brass|oboe|whistle)\b",
}
R = {"keyword_map_genre": GENRE, "keyword_map_instrument": INSTR,
     "note": "multi-label; text = caption + aspect list, lower-cased; map fixed before computing counts; no tuning afterwards"}

# ---------------- data -----------------
SP = spectral(); PS = per_sample()
tst = SP[SP.split == "test"].pivot(index="sample_id", columns="model", values=["centroid_hz", "hf_ratio", "bw30_hz", "rolloff85_hz"])
clap = PS.pivot(index="sample_id", columns="model", values="clap"); kl = PS.pivot(index="sample_id", columns="model", values="kl_passt")
ids = clap.index
D = pd.DataFrame(index=ids)
for m in METHODS:
    D[f"dCLAP_{m}"] = clap[m] - clap["baseline"]
    D[f"dKL_{m}"] = kl[m] - kl["baseline"]
    for c, nm in [("centroid_hz", "centroid"), ("hf_ratio", "hf"), ("bw30_hz", "bw30")]:
        D[f"dlog{nm}_{m}"] = np.log(tst[c][m] / tst[c]["baseline"])
    D[f"dCentroidHz_{m}"] = tst["centroid_hz"][m] - tst["centroid_hz"]["baseline"]
    # distance of the log-centroid from that prompt's own reference clip: did the model move toward / away from it?
    D[f"d_absdev_centroid_ref_{m}"] = (np.log(tst["centroid_hz"][m] / tst["centroid_hz"]["reference"]).abs()
                                       - np.log(tst["centroid_hz"]["baseline"] / tst["centroid_hz"]["reference"]).abs())

def spear_ci(x, y, n=5000, k=0, cluster=None):
    x = np.asarray(x, float); y = np.asarray(y, float)
    r = stats.spearmanr(x, y).statistic
    g = rng(k); N = len(x); bs = []
    if cluster is None:
        for _ in range(n):
            i = g.integers(0, N, N); bs.append(stats.spearmanr(x[i], y[i]).statistic)
    else:
        cl = np.asarray(cluster); u = np.unique(cl); idx = {c: np.where(cl == c)[0] for c in u}
        for _ in range(n):
            pick = g.choice(u, len(u)); i = np.concatenate([idx[c] for c in pick]); bs.append(stats.spearmanr(x[i], y[i]).statistic)
    bs = np.array(bs); bs = bs[~np.isnan(bs)]
    return dict(rho=float(r), ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], n=int(N))

# ================== 3a. validation: M3 vs spectral (per prompt, per checkpoint) ==================
V = pd.read_csv(OUT / "p1a_val_per_prompt.csv")
Vu = pd.concat([V[V.method == "ddpo"], V[(V.method == "diffusion_nft") & (V["round"] > 0)]])   # round 0 is shared: count once
assert len(Vu) == 180
feats = ["centroid_hz", "hf_ratio", "bw30_hz", "rolloff85_hz", "val_clap"]
res3 = {"val_pooled_9_checkpoint_states_x_20_prompts_n180": {}, "val_within_prompt_fixed_effects": {}, "val_nft_only_n100": {},
        "val_ddpo_only_n100": {}, "val_delta_vs_round0_nft_rounds50_200_n80": {}, "val_delta_vs_round0_nft_round200_n20": {},
        "val_checkpoint_mean_level_n9": {}}
for f in feats:
    res3["val_pooled_9_checkpoint_states_x_20_prompts_n180"][f] = spear_ci(Vu.m3, Vu[f], k=1, cluster=Vu.sample_id)
    z = Vu.copy(); a = z.m3 - z.groupby("sample_id").m3.transform("mean"); b = z[f] - z.groupby("sample_id")[f].transform("mean")
    res3["val_within_prompt_fixed_effects"][f] = spear_ci(a, b, k=2, cluster=z.sample_id)
    for nm, sub in [("val_nft_only_n100", V[V.method == "diffusion_nft"]), ("val_ddpo_only_n100", V[V.method == "ddpo"])]:
        res3[nm][f] = spear_ci(sub.m3, sub[f], k=3, cluster=sub.sample_id)
# deltas vs round 0 per prompt
base0 = V[(V.method == "ddpo") & (V["round"] == 0)].set_index("sample_id")
nf = V[(V.method == "diffusion_nft")].copy()
for f in ["m3", "centroid_hz", "hf_ratio", "bw30_hz", "val_clap"]:
    nf["d_" + f] = nf[f].values - base0.loc[nf.sample_id, f].values
nf["d_logcentroid"] = np.log(nf.centroid_hz.values / base0.loc[nf.sample_id, "centroid_hz"].values)
nf["d_loghf"] = np.log(nf.hf_ratio.values / base0.loc[nf.sample_id, "hf_ratio"].values)
nf["d_logbw30"] = np.log(nf.bw30_hz.values / base0.loc[nf.sample_id, "bw30_hz"].values)
sub = nf[nf["round"] > 0]; s200 = nf[nf["round"] == 200]
for f in ["d_logcentroid", "d_loghf", "d_logbw30", "d_val_clap"]:
    res3["val_delta_vs_round0_nft_rounds50_200_n80"][f] = spear_ci(sub.d_m3, sub[f], k=4, cluster=sub.sample_id)
    res3["val_delta_vs_round0_nft_round200_n20"][f] = spear_ci(s200.d_m3, s200[f], k=5)
cm = V.groupby(["method", "round"])[["m3", "centroid_hz", "hf_ratio", "bw30_hz", "val_clap"]].mean().reset_index()
cm = pd.concat([cm[cm.method == "ddpo"], cm[(cm.method == "diffusion_nft") & (cm["round"] > 0)]])
for f in ["centroid_hz", "hf_ratio", "bw30_hz", "val_clap"]:
    sr = stats.spearmanr(cm.m3, cm[f]); pr_ = stats.pearsonr(cm.m3, cm[f])
    res3["val_checkpoint_mean_level_n9"][f] = dict(spearman=float(sr.statistic), spearman_p=float(sr.pvalue), pearson=float(pr_.statistic), n=9,
                                                   note="9 autocorrelated trajectory points; descriptive only")
R["validation_hacking"] = res3
nf.to_csv(OUT / "p1a_val_nft_deltas.csv", index=False, float_format="%.6g")

# ================== 3b. test: paired per-prompt relations (reuse of formal test set; exploratory; no selection) ==================
res3b = {"label": "reuse of the formal test set, exploratory, not used for any selection"}
pairs = [("dCLAP", "dKL"), ("dCLAP", "dlogcentroid"), ("dCLAP", "dloghf"), ("dCLAP", "dlogbw30"), ("dKL", "dlogcentroid"), ("dKL", "dloghf"),
         ("dKL", "dlogbw30"), ("dKL", "d_absdev_centroid_ref")]
for m in METHODS:
    res3b[m] = {f"{a}~{b}": spear_ci(D[f"{a}_{m}"], D[f"{b}_{m}"], k=6) for a, b in pairs}
    res3b[m]["fraction_prompts_centroid_down"] = float((D[f"dlogcentroid_{m}"] < 0).mean())
    res3b[m]["fraction_prompts_hf_down"] = float((D[f"dloghf_{m}"] < 0).mean())
    res3b[m]["median_log_centroid_ratio"] = float(D[f"dlogcentroid_{m}"].median())
    res3b[m]["fraction_prompts_closer_to_ref_centroid"] = float((D[f"d_absdev_centroid_ref_{m}"] < 0).mean())
    res3b[m]["mean_dCLAP"] = float(D[f"dCLAP_{m}"].mean()); res3b[m]["mean_dKL"] = float(D[f"dKL_{m}"].mean())
R["test_hacking"] = res3b
D.to_csv(OUT / "p1a_test_paired_deltas.csv", float_format="%.6g")

# ================== 4. stratification (E4; exploratory; test-set reuse) ==================
T = pd.read_csv(PRIV_DATA / "test.csv").set_index("sample_id")
txt = (T.caption.fillna("") + " " + T.aspect_list.fillna("")).str.lower()
cats = {}
for k, p in {**{"genre:" + a: b for a, b in GENRE.items()}, **{"instr:" + a: b for a, b in INSTR.items()}}.items():
    cats[k] = txt.map(lambda s: re.search(p, s) is not None)
C = pd.DataFrame(cats).loc[D.index]
R["coverage"] = dict(n_prompts=int(len(C)), with_any_genre=int(C[[c for c in C if c.startswith("genre:")]].any(axis=1).sum()),
                     with_any_instrument=int(C[[c for c in C if c.startswith("instr:")]].any(axis=1).sum()),
                     with_neither=int((~C.any(axis=1)).sum()), counts={c: int(C[c].sum()) for c in C})
rows = []
def agg(mask, name):
    n = int(mask.sum())
    row = dict(category=name, n=n)
    if n < 5:
        row["suppressed"] = True; rows.append(row); return
    row["suppressed"] = False
    for m in METHODS:
        for col, lab in [(f"dCLAP_{m}", "dCLAP"), (f"dCentroidHz_{m}", "dCentroid_Hz"), (f"dlogcentroid_{m}", "dlogCentroid")]:
            x = D.loc[mask.values, col].values
            lo, hi = boot_ci(x, k=zlib.crc32((name + col).encode()) % 1000)
            row[f"{m}_{lab}"] = x.mean(); row[f"{m}_{lab}_lo"] = lo; row[f"{m}_{lab}_hi"] = hi
    rows.append(row)
agg(pd.Series(True, index=D.index), "ALL")
for c in C: agg(C[c], c)
S = pd.DataFrame(rows); S.to_csv(OUT / "p1a_stratification.csv", index=False, float_format="%.5g")
R["stratification_note"] = "exploratory; test-set reuse; no multiplicity correction; categories overlap (multi-label); n<5 suppressed"
jdump(R, "p1a_hacking_results.json")

# ================== figures ==================
fig, ax = plt.subplots(2, 3, figsize=(13, 7.5))
for j, (f, nm) in enumerate([("centroid_hz", "spectral centroid (Hz, log)"), ("hf_ratio", "HF ratio (log)"), ("bw30_hz", "30 dB bandwidth (Hz, log)")]):
    for m in METHODS:
        d = V[V.method == m]
        sc = ax[0, j].scatter(d[f], d.m3, c=d["round"], cmap="viridis", s=14, marker="o" if m == "ddpo" else "^", alpha=0.8, label=LABEL[m])
    ax[0, j].set_xscale("log"); r_ = res3["val_pooled_9_checkpoint_states_x_20_prompts_n180"][f]
    ax[0, j].set(xlabel=nm, ylabel="val M3", title=f"val (n=180) Spearman {r_['rho']:+.2f} [{r_['ci95'][0]:+.2f},{r_['ci95'][1]:+.2f}]")
ax[0, 0].legend(fontsize=7); fig.colorbar(sc, ax=ax[0, 2], label="round")
for j, (f, nm) in enumerate([("dlogcentroid", "log(centroid / base)"), ("dloghf", "log(HF ratio / base)")]):
    for m in METHODS:
        ax[1, j].scatter(D[f"{f}_{m}"], D[f"dCLAP_{m}"], s=14, color=COL[m], alpha=0.7, label=LABEL[m])
        r_ = res3b[m][f"dCLAP~{f}"]
    ax[1, j].axhline(0, color="k", lw=0.7); ax[1, j].axvline(0, color="k", lw=0.7)
    ax[1, j].set(xlabel=nm + " (test, paired)", ylabel="delta CLAP vs base",
                 title="test (EXPLORATORY): DDPO rho %+.2f, NFT rho %+.2f" % (res3b["ddpo"][f"dCLAP~{f}"]["rho"], res3b["diffusion_nft"][f"dCLAP~{f}"]["rho"]))
for m in METHODS: ax[1, 2].scatter(D[f"dlogcentroid_{m}"], D[f"dKL_{m}"], s=14, color=COL[m], alpha=0.7, label=LABEL[m])
ax[1, 2].axhline(0, color="k", lw=0.7); ax[1, 2].axvline(0, color="k", lw=0.7)
ax[1, 2].set(xlabel="log(centroid / base)", ylabel="delta KL-PaSST vs base", title="test (EXPLORATORY): KL vs centroid change"); ax[1, 2].legend(fontsize=7)
fig.suptitle("Fig 6. Reward-hacking diagnostics (top: validation; bottom: reuse of formal test set, exploratory, not used for selection)")
fig.tight_layout(); savefig(fig, "fig6_hacking_diagnostics.png")

Sp = S[~S.suppressed & (S.category != "ALL")].reset_index(drop=True)
fig, ax = plt.subplots(1, 2, figsize=(12, max(4, 0.32 * len(Sp) + 1.5)), sharey=True)
y = np.arange(len(Sp))
for a_, (lab, ttl) in zip(ax, [("dCLAP", "delta CLAP vs base"), ("dlogCentroid", "delta log centroid vs base")]):
    for off, m in [(-0.18, "ddpo"), (0.18, "diffusion_nft")]:
        a_.errorbar(Sp[f"{m}_{lab}"], y + off, xerr=[Sp[f"{m}_{lab}"] - Sp[f"{m}_{lab}_lo"], Sp[f"{m}_{lab}_hi"] - Sp[f"{m}_{lab}"]], fmt="o", color=COL[m], capsize=2, label=LABEL[m])
    a_.axvline(0, color="k", lw=0.8); a_.set_xlabel(ttl)
ax[0].set_yticks(y); ax[0].set_yticklabels([f"{c} (n={n})" for c, n in zip(Sp.category, Sp.n)]); ax[0].invert_yaxis(); ax[0].legend(fontsize=8)
fig.suptitle("Fig 7. Per-category paired change (test-set reuse, EXPLORATORY, no multiplicity correction, 95% bootstrap CI, n>=5 only)")
fig.tight_layout(); savefig(fig, "fig7_stratification.png")
print("hacking done")
