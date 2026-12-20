"""Stage 5: figures (static PNG, 150 dpi).  Every figure skips arms that are not available yet."""
import csv
import json
import math
from math import comb
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import paths  # noqa: E402
from registry import ARMS, C70, C90  # noqa: E402

OUT = paths.OUT
DATA = paths.DATA
FIG = OUT / "figures"
# reference categorical palette (fixed order, never cycled) + neutral
PAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
GRAY, INK, INK2 = "#8a8a8a", "#191919", "#666666"
plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10, "legend.fontsize": 8.5,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6",
                     "grid.linewidth": .6, "axes.edgecolor": "#9a9a9a", "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "lines.linewidth": 2, "savefig.dpi": 150,
                     "figure.dpi": 150, "legend.frameon": False})
MLAB = {"clap": "ΔCLAP", "fad": "ΔFAD", "kl_passt": "ΔKL-PaSST", "m3": "ΔM3", "centroid_hz": "Δcentroid (Hz)"}


def save(fig, name, made):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / name, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    made.append(name)


def tlog(key):
    a = ARMS[key]
    p = DATA / a["id"] / "run" / "training_log.csv"
    if not p.is_file():
        return None
    with p.open(newline="", encoding="utf-8-sig") as h:
        rows = list(csv.DictReader(h))
    if not rows:
        return None

    def col(c):
        out = []
        for r in rows:
            try:
                out.append(float(r.get(c, "")))
            except ValueError:
                out.append(np.nan)
        return np.array(out)
    return {c: col(c) for c in ("round", "reward_mean", "reference_deviation", "reference_coefficient_used", "dual_D",
                                "ddpo_kl")}


def ma(x, w=10):
    out = np.full(len(x), np.nan)
    for i in range(len(x)):
        seg = x[max(0, i - w + 1):i + 1]
        seg = seg[np.isfinite(seg)]
        if len(seg):
            out[i] = seg.mean()
    return out


def state_txt(meta, key):
    if key not in meta:
        return ""
    s = meta[key].get("state", "?")
    return "" if s == "PASS" else f" [{s.lower()}]"


# ------------------------------------------------------------------------------------------------ (a) learning curves
def fig_learning(meta, made, notes):
    left = [("nft_1686", "formal NFT s42 (5090)", PAL[0], "-"), ("c1_90_s42", "c=1 s42 (5090)", PAL[1], "-"),
            ("ar_pi_s42", "AR-pi s42 (5090)", PAL[2], "-"), ("ar_dual_s42", "AR-dual s42 (5090)", PAL[3], "-"),
            ("ar_prop_s42", "AR-prop s42 (5090)", PAL[4], "-"),
            ("arws2_pi06_s42", "AR-pi δ6.1e-4 s42 (5070 Ti)", PAL[5], "--"),
            ("arws2_pi24_s42", "AR-pi δ2.4e-3 s42 (5070 Ti)", PAL[6], "--")]
    for s, ls in ((43, ":"), (44, "-.")):
        left += [(f"ar_pi_s{s}", f"AR-pi s{s} (5090)", PAL[2], ls), (f"ar_dual_s{s}", f"AR-dual s{s}", PAL[3], ls),
                 (f"ar_prop_s{s}", f"AR-prop s{s}", PAL[4], ls)]
    right = [("nft_1686", "formal NFT s42 (5090)", PAL[0], "-"),
             ("ddpo_b04_s43_u600", "DDPO β.04 s43 (5090, 600r run)", PAL[1], "-"),
             ("ddpo_b02_s42", "DDPO β.02 s42 (5090)", PAL[3], "-"),
             ("ddpo_b04_s46", "DDPO β.04 s46 (5070 Ti)", PAL[2], "--"),
             ("ddpo_b04_s45", "DDPO β.04 s45 (5090)", PAL[5], "-"),
             ("rubric_like", "Rubric-paper-like approx. (5070 Ti)", PAL[6], "-"),
             ("official_like", "official-like light (5090)", PAL[7], "-")]
    fig, ax = plt.subplots(2, 2, figsize=(13, 8.2), sharex="col")
    missing = []
    for c, spec in enumerate((left, right)):
        for key, lab, col, ls in spec:
            d = tlog(key)
            if d is None:
                missing.append(key)
                continue
            r = d["round"]
            lw = 1.4 if ls in (":", "-.") else 2
            part = state_txt(meta, key)
            ax[0, c].plot(r, ma(d["reward_mean"]), color=col, ls=ls, lw=lw, label=lab + part)
            dev = d["reference_deviation"]
            if np.isfinite(dev).any() and np.nanmax(dev) > 0:
                ax[1, c].plot(r, ma(dev), color=col, ls=ls, lw=lw, label=lab + part)
        ax[0, c].set_ylabel("train reward_mean (raw M3), MA10")
        ax[1, c].set_ylabel("reference_deviation, MA10 (log)")
        ax[1, c].set_yscale("log")
        ax[1, c].set_xlabel("training round")
    ax[0, 0].set_title("NFT: formal vs fixed c=1 vs adaptive reference")
    ax[0, 1].set_title("DDPO and settings arms (formal NFT for scale)")
    for c in range(2):
        ax[0, c].legend(loc="upper left", ncol=1, fontsize=7.5)
    fig.suptitle("(a) Learning curves on M3 (training prompts; not D100)", x=.01, ha="left", fontsize=12)
    fig.tight_layout()
    save(fig, "a_learning_curves.png", made)
    notes["a"] = {"missing_logs": sorted(set(missing))}


# ------------------------------------------------------------------------------------------------ (b) AR controller
def fig_ar(meta, made, notes):
    keys = [k for k in ARMS if ARMS[k]["group"] == "adaptive_ref"]
    cols = {"pi": PAL[2], "dual": PAL[3], "prop": PAL[4]}
    fig, ax = plt.subplots(2, 2, figsize=(13, 7.6), sharex=True)
    summ, missing = {}, []
    for k in keys:
        d = tlog(k)
        if d is None:
            missing.append(k)
            continue
        ov = (meta[k].get("overrides") or {}).get("adaptive_reference", {})
        delta = ov.get("delta") or {"d06": 6.06e-4, "d12": 1.2e-3, "d24": 2.4e-3}.get(ARMS[k]["id"].split("_")[-2])
        ctrl = ov.get("controller", k.split("_")[1])
        ws2 = k.startswith("arws2")
        col = cols.get(ctrl, GRAY)
        if ws2:
            col = {"arws2_pi06_s42": PAL[5], "arws2_pi24_s42": PAL[6]}.get(k, PAL[0])
        seed = meta[k]["seed"]
        ls = {42: "-", 43: ":", 44: "-."}.get(seed, "-")
        c = int(ws2)
        lab = f"{ARMS[k]['label']}" + state_txt(meta, k)
        ax[0, c].plot(d["round"], d["reference_coefficient_used"], color=col, ls=ls, lw=1.8, label=lab)
        ax[1, c].plot(d["round"], d["dual_D"], color=col, ls=ls, lw=1.6, label=lab)
        if delta:
            ax[1, c].axhline(delta, color=col, ls="--", lw=1, alpha=.8)
            ax[1, c].annotate(f"δ={delta:.2g}", (d["round"][-1], delta), xytext=(4, 0), textcoords="offset points",
                              fontsize=7.5, color=INK2, va="center")
        cc = d["reference_coefficient_used"]
        sel = (d["round"] >= 100) & (d["round"] <= 200) & np.isfinite(cc)
        dd = d["dual_D"]
        summ[k] = {"rounds_logged": int(np.nanmax(d["round"])), "c_final": float(cc[np.isfinite(cc)][-1]),
                   "c_min_100_200": float(cc[sel].min()) if sel.any() else None,
                   "c_max_100_200": float(cc[sel].max()) if sel.any() else None,
                   "c_maxmin_ratio_100_200": float(cc[sel].max() / cc[sel].min()) if sel.any() else None,
                   "Dbar_median_100_200": float(np.nanmedian(dd[sel])) if sel.any() else None, "delta": delta}
    for c, title in ((0, "5090 controllers (δ = 1.2e-3)"), (1, "5070 Ti pi controller, δ dose")):
        ax[0, c].axhline(1.0, color=GRAY, lw=1, ls="--")
        ax[0, c].axhline(1e-4, color=GRAY, lw=1, ls=":")
        ax[0, c].text(2, 1.08, "fixed c=1", fontsize=7.5, color=INK2)
        ax[0, c].text(2, 1.1e-4, "formal c=1e-4", fontsize=7.5, color=INK2)
        ax[0, c].set_yscale("log")
        ax[0, c].set_ylabel("reference coefficient c used (log)")
        ax[1, c].set_yscale("log")
        ax[1, c].set_ylabel("D̄ = 10-round mean reference_deviation (log)")
        ax[1, c].set_xlabel("training round")
        ax[0, c].set_title(title)
        ax[0, c].legend(fontsize=7.5, loc="lower right")
    fig.suptitle("(b) Adaptive reference: coefficient trajectory and drift D̄ vs target δ (dashed)", x=.01, ha="left",
                 fontsize=12)
    fig.tight_layout()
    save(fig, "b_ar_controller.png", made)
    notes["b"] = {"summary": summ, "missing": missing}
    return summ


# ------------------------------------------------------------------------------------------------ (c) spectra
def load_spectra():
    files = sorted((DATA / "spectra").glob("spec_*.npz"))
    if not files:
        return None
    out = {"per": {}, "ex": {}, "ex_ids": {}}
    for f in files:
        with np.load(f) as z:
            out["mel_hz"] = z["mel_hz"]
            for i, k in enumerate(map(str, z["keys"])):
                out["per"][k] = z["per_clip_logmel"][i].astype(np.float64)
                out["ex"][k] = z["ex_spec"][i].astype(np.float32)
                out["ex_ids"][k] = [str(x) for x in z["ex_ids"][i]]
            out["hop"] = int(z["hop"])
    return out


def fig_spectra(meta, made, notes):
    sp = load_spectra()
    if sp is None:
        notes["c"] = {"state": "PENDING (no spectra npz yet)"}
        return
    hz = sp["mel_hz"]
    rng = np.random.default_rng(42)
    draws = rng.integers(100, size=(1000, 100))
    panels = [(C90, "base5090", [("ref_real", "real D100 reference audio (44.1 kHz)", GRAY), ("nft_1686", "formal NFT s42", PAL[0]),
                                 ("c1_90_s42", "c=1 s42", PAL[1]), ("ar_pi_s42", "AR-pi s42", PAL[2]),
                                 ("ar_dual_s42", "AR-dual s42", PAL[3]), ("ar_prop_s42", "AR-prop s42", PAL[4]),
                                 ("ddpo_b04_s43", "DDPO β.04 s43", PAL[5]), ("official_like", "official-like", PAL[7])]),
              (C70, "base5070", [("nft_r01", "formal NFT s42 R01", PAL[0]), ("c1_70_s42", "c=1 s42", PAL[1]),
                                 ("arws2_pi06_s42", "AR-pi δ6.1e-4", PAL[5]), ("arws2_pi24_s42", "AR-pi δ2.4e-3", PAL[6]),
                                 ("ddpo_b04_s46", "DDPO β.04 s46", PAL[3]), ("rubric_like", "Rubric-like approx.", PAL[7])])]
    fig, ax = plt.subplots(2, 2, figsize=(13, 9), sharex=True)
    tab = {}
    norm_band = (hz >= 50) & (hz <= 16000)
    for i, (card, base, arms) in enumerate(panels):
        if base not in sp["per"]:
            continue
        b = sp["per"][base]
        for key, lab, col in arms:
            if key not in sp["per"]:
                continue
            for row in (0, 1):
                d = sp["per"][key] - b                                  # prompt-paired per-clip difference [100, mels]
                if row == 1:                                            # remove each clip pair's overall level offset
                    d = d - np.nanmean(d[:, norm_band], axis=1, keepdims=True)
                m = np.nanmean(d, axis=0)
                bs = np.nanmean(d[draws], axis=1)
                lo, hi = np.nanquantile(bs, [.025, .975], axis=0)
                ls = ":" if key == "ref_real" else "-"
                ax[row, i].plot(hz, m, color=col, lw=1.8 if key != "ref_real" else 1.4, ls=ls,
                                label=lab + state_txt(meta, key))
                ax[row, i].fill_between(hz, lo, hi, color=col, alpha=.15, lw=0)
                if row == 0:
                    tab[key] = {"card": card, "mean_db_diff_ge4k": float(np.nanmean(m[hz >= 4000])),
                                "mean_db_diff_lt1k": float(np.nanmean(m[hz < 1000]))}
                else:
                    tab[key]["tilt_db_ge4k_minus_lt1k"] = float(np.nanmean(m[hz >= 4000]) - np.nanmean(m[hz < 1000]))
        for row in (0, 1):
            ax[row, i].axhline(0, color=INK2, lw=.8)
            ax[row, i].set_xscale("log")
        ax[1, i].set_xlabel("mel band centre frequency (Hz, log)")
        ax[0, i].set_title(f"{'RTX 5090' if card == C90 else 'RTX 5070 Ti'}: arm − same-card Base (raw level)")
        ax[1, i].set_title("same, level-normalised (per-clip mean over 50 Hz–16 kHz removed)")
        ax[0, i].legend(fontsize=7.5, loc="best")
    ax[0, 0].set_ylabel("mean log-mel difference (dB), 95% prompt CI")
    ax[1, 0].set_ylabel("spectral-shape difference (dB)")
    fig.suptitle("(c) Mean log-mel spectrum difference vs Base over the 100 D100 clips", x=.01, ha="left", fontsize=12)
    fig.tight_layout()
    save(fig, "c_spectrum_diff.png", made)
    # example spectrograms
    rows = [("base5090", "Base (5090)"), ("nft_1686", "formal NFT s42"), ("c1_90_s42", "c=1 s42"),
            ("ar_pi_s42", "AR-pi s42"), ("ddpo_b04_s43", "DDPO β.04 s43")]
    rows = [r for r in rows if r[0] in sp["ex"]]
    if rows:
        ids = sp["ex_ids"][rows[0][0]]
        fig, ax = plt.subplots(len(rows), 3, figsize=(12, 2.0 * len(rows) + .6), sharex=True, sharey=True)
        ax = np.atleast_2d(ax)
        ext_t = sp["ex"][rows[0][0]].shape[2] * 2 * sp["hop"] / 48000.0
        im = None
        for r, (key, lab) in enumerate(rows):
            for c in range(3):
                S = sp["ex"][key][c]
                im = ax[r, c].imshow(S, origin="lower", aspect="auto", cmap="magma", vmin=-100, vmax=-10,
                                     extent=[0, ext_t, 0, len(hz)])
                ax[r, c].grid(False)
                if r == 0:
                    ax[r, c].set_title(f"prompt {ids[c]}", fontsize=9)
                if c == 0:
                    ax[r, c].set_ylabel(lab, fontsize=9)
        tick = [np.argmin(np.abs(hz - f)) for f in (100, 1000, 4000, 10000, 20000)]
        for a in ax[:, 0]:
            a.set_yticks(tick)
            a.set_yticklabels(["100", "1k", "4k", "10k", "20k"])
        for a in ax[-1]:
            a.set_xlabel("time (s)")
        fig.colorbar(im, ax=ax, shrink=.6, label="log-mel power (dB)")
        fig.suptitle("(c) Example log-mel spectrograms (y: mel band, labelled in Hz)", x=.01, ha="left", fontsize=12)
        save(fig, "c_spectrogram_examples.png", made)
    notes["c"] = {"band_means": tab, "arms_with_spectra": sorted(sp["per"])}


# ------------------------------------------------------------------------------------------------ (d) X05 / X06
def read_rows(p):
    with p.open(newline="", encoding="utf-8-sig") as h:
        return list(csv.DictReader(h))


def fig_x05(made, notes):
    p = DATA / "X05_m3probe" / "per_clip.csv"
    if not p.is_file():
        return
    rows = read_rows(p)
    val = {}
    for r in rows:
        src, cond = r["model"].split(":")
        for m in ("m3", "clap"):
            try:
                val[(src, cond, m, r["prompt_id"])] = float(r[m])
            except ValueError:
                pass
    conds = ["lp8000", "lp6000", "lp4000", "lp2000", "lp1000", "lp500", "hp200", "hp1000", "gain_m20", "gain_m6",
             "peaknorm_m1", "keep7.5", "keep5", "keep2.5", "snr30", "snr10", "snr0", "noise_m20", "reverse", "zeros"]
    pids = sorted({k[3] for k in val})
    rng = np.random.default_rng(42)
    draws = rng.integers(len(pids), size=(4000, len(pids)))
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.6), sharey=True)
    y = np.arange(len(conds))
    res = {}
    for j, m in enumerate(("m3", "clap")):
        for s, (src, col, lab) in enumerate((("ref", PAL[0], "real reference source"),
                                              ("base", PAL[1], "generated Base source"))):
            means, los, his = [], [], []
            for cnd in conds:
                d = np.array([val.get((src, cnd, m, p), np.nan) - val.get((src, "identity", m, p), np.nan) for p in pids])
                ok = np.isfinite(d)
                dd = d[ok]
                bs = dd[draws[:, :ok.sum()] % ok.sum()].mean(axis=1) if ok.sum() else np.array([np.nan])
                means.append(dd.mean())
                los.append(np.quantile(bs, .025))
                his.append(np.quantile(bs, .975))
                res.setdefault(m, {}).setdefault(cnd, {})[src] = float(dd.mean())
            off = -.18 if s == 0 else .18
            ax[j].errorbar(means, y + off, xerr=[np.array(means) - los, np.array(his) - means], fmt="o", ms=4.5,
                           color=col, ecolor=col, elinewidth=1.4, capsize=0, label=lab)
        ax[j].axvline(0, color=INK2, lw=.8)
        ax[j].set_xlabel(f"Δ{m.upper() if m == 'm3' else 'CLAP'} (perturbed − identity), 95% prompt CI")
        ax[j].set_title("M3 response" if m == "m3" else "CLAP response")
    ax[0].set_yticks(y)
    ax[0].set_yticklabels(conds)
    ax[0].invert_yaxis()
    ax[0].legend(loc="lower left")
    fig.suptitle("(d) X05 probe: M3 / CLAP response to 20 audio perturbations, 100 D100 prompts", x=.01, ha="left",
                 fontsize=12)
    fig.tight_layout()
    save(fig, "d_x05_probe.png", made)
    notes["d_x05"] = {k: {c: res[k][c] for c in ("lp4000", "lp2000", "gain_m20", "snr10")} for k in res}
    # 68-prompt replication (analysis.json)
    pa = DATA / "P2_X05_matched_replication" / "analysis.json"
    if pa.is_file():
        an = json.loads(pa.read_text(encoding="utf-8"))["contrasts"]
        order = [("lp4k_loudness:identity", "4 kHz LP, loudness restored (primary)"),
                 ("lp4k_rms:identity", "4 kHz LP, RMS restored"), ("lp4k_raw:identity", "4 kHz LP, raw"),
                 ("lp4k_raw:gain_only", "4 kHz LP vs gain-matched"), ("gain_only:identity", "gain only"),
                 ("null_fft:identity", "FFT null")]
        fig, ax = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
        rep = {}
        for j, m in enumerate(("m3", "clap")):
            for i, (k, lab) in enumerate(order):
                if k not in an:
                    continue
                v = an[k][m]["base_minus_ref_interaction"]
                ax[j].errorbar(v["mean"], i, xerr=[[v["mean"] - v["ci95"][0]], [v["ci95"][1] - v["mean"]]], fmt="o",
                               color=PAL[0] if j == 0 else PAL[2], ms=5, elinewidth=1.6)
                rep.setdefault(k, {})[m] = [v["mean"], *v["ci95"]]
            ax[j].axvline(0, color=INK2, lw=.8)
            ax[j].set_title(("M3" if m == "m3" else "CLAP") + " source interaction (Base effect − reference effect)")
        ax[0].set_yticks(range(len(order)))
        ax[0].set_yticklabels([o[1] for o in order])
        ax[0].invert_yaxis()
        fig.suptitle("(d) X05 replication on 68 non-overlapping prompts (136 sources, 816 probes)", x=.01, ha="left",
                     fontsize=12)
        fig.tight_layout()
        save(fig, "d_x05_replication.png", made)
        notes["d_x05_rep"] = rep


def fig_x06(made, notes):
    p = DATA / "X06_bonpool" / "per_clip.csv"
    if not p.is_file():
        return
    rows = read_rows(p)
    models = ["base", "ddpo_u200", "nft_u200"]
    labs = {"base": "Base", "ddpo_u200": "DDPO (Expr4 A1)", "nft_u200": "NFT (Expr4 A3)"}
    by = {}
    for r in rows:
        by.setdefault((r["model"], r["prompt_id"]), []).append(r)
    pids = sorted({k[1] for k in by})
    Ns = [1, 2, 4, 8, 16, 32]
    rng = np.random.default_rng(42)
    draws = rng.integers(len(pids), size=(2000, len(pids)))
    metrics = [("m3", "selected M3"), ("clap", "selected CLAP"), ("kl_passt", "selected KL-PaSST"),
               ("centroid_hz", "selected centroid (Hz)")]
    fig, ax = plt.subplots(1, 4, figsize=(15, 3.9))
    res = {}
    for mi, mod in enumerate(models):
        for j, (met, ylab) in enumerate(metrics):
            per_prompt = np.zeros((len(pids), len(Ns)))
            for pi_, pid in enumerate(pids):
                cand = sorted(by[(mod, pid)], key=lambda r: float(r["m3"]))
                n = len(cand)
                v = np.array([float(r[met]) for r in cand])
                for ni, N in enumerate(Ns):
                    # exact expectation over uniformly random N-subsets of the n candidates (max-M3 pick)
                    w = np.array([comb(i, N - 1) for i in range(n)], dtype=float) / comb(n, N)
                    per_prompt[pi_, ni] = (w * v).sum()
            mean = per_prompt.mean(axis=0)
            bs = per_prompt[draws].mean(axis=1)
            lo, hi = np.quantile(bs, [.025, .975], axis=0)
            ax[j].plot(Ns, mean, "-o", color=PAL[mi], ms=4.5, label=labs[mod])
            ax[j].fill_between(Ns, lo, hi, color=PAL[mi], alpha=.15, lw=0)
            res.setdefault(met, {})[mod] = dict(zip(map(str, Ns), map(float, mean)))
            ax[j].set_xscale("log", base=2)
            ax[j].set_xticks(Ns)
            ax[j].set_xticklabels(map(str, Ns))
            ax[j].set_xlabel("N (best-of-N by M3)")
            ax[j].set_title(ylab)
    ax[0].legend()
    fig.suptitle("(d) X06 best-of-N pool: 50 D100 prompts × 32 candidates per model (exact subset expectation, "
                 "95% prompt CI)", x=.01, ha="left", fontsize=12)
    fig.tight_layout()
    save(fig, "d_x06_bon.png", made)
    notes["d_x06"] = res


# ------------------------------------------------------------------------------------------------ (e) B3
def fig_b3(made, notes):
    items = [("P2_B3_NFT_exact_s42_v2", "s42 weak ref (formal)", PAL[0], "o"),
             ("P2_B3_xseed_s43_weak", "s43 high-LR weak ref", PAL[1], "s"),
             ("P2_B3_xseed_s44_weak", "s44 high-LR weak ref", PAL[3], "D"),
             ("P2_B3_xseed_s43_strong", "s43 high-LR c=1-trained", PAL[2], "^"),
             ("P2_B3_xseed_s44_strong", "s44 high-LR c=1-trained", PAL[6], "v")]
    fig, ax = plt.subplots(1, 4, figsize=(16, 4.2))
    res = {}
    for ii, (item, lab, col, mk) in enumerate(items):
        p = DATA / "b3" / item / "checkpoint_step.json"
        if not p.is_file():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        xs = {"0": 0, "50": 1, "200": 2}
        med = {k: [] for k in ("r1", "d1", "r4", "d4", "cos")}
        for rnd, ck in d["checkpoints"].items():
            if rnd not in xs or rnd == "0":
                continue
            x = xs[rnd] + (ii - 2) * .07
            r1 = [pp["pooled"]["right_norm"] / pp["pooled"]["left_norm"] for pp in ck["prompts"]]
            cs = [pp["pooled"]["cosine"] for pp in ck["prompts"] if pp["pooled"]["cosine"] is not None]
            d1, d4 = [], []
            for pp in ck["prompts"]:
                reps = {r["coefficient"]: r for r in pp["replays"]}
                if reps:
                    z = reps[0.0]["update_norm"]
                    d1.append(reps[1.0]["difference_norm_vs_zero"] / z)
                    d4.append(reps[1e-4]["difference_norm_vs_zero"] / z)
            ax[0].scatter([x] * len(r1), r1, color=col, marker=mk, s=26, alpha=.55, lw=0)
            ax[0].scatter([x], [np.median(r1)], color=col, marker=mk, s=70, edgecolor="white", lw=1.2,
                          label=lab if rnd == "50" else None)
            ax[1].scatter([x] * len(d1), d1, color=col, marker=mk, s=40, edgecolor="white", lw=.8)
            ax[2].scatter([x] * len(r1), np.array(r1) * 1e-4, color=col, marker=mk, s=26, alpha=.7, lw=0)
            ax[2].scatter([x] * len(d4), d4, color=col, marker=mk, s=40, facecolor="none", lw=1.2)
            ax[3].scatter([x] * len(cs), cs, color=col, marker=mk, s=30, alpha=.75, lw=0)
            res.setdefault(lab, {})[rnd] = {"ratio_c1_median": float(np.median(r1)),
                                            "disp_c1_median": float(np.median(d1)) if d1 else None,
                                            "ratio_c1e-4_max": float(max(r1) * 1e-4),
                                            "disp_c1e-4_max": float(max(d4)) if d4 else None,
                                            "cos_median": float(np.median(cs)) if cs else None}
    for a in ax:
        a.set_xticks([1, 2])
        a.set_xticklabels(["round 50", "round 200"])
        a.set_xlim(.5, 2.5)
    ax[0].set_yscale("log")
    ax[0].axhline(1, color=GRAY, lw=1, ls="--")
    ax[0].set_title("c=1: |g_ref| / |g_pol| (pooled)")
    ax[0].set_ylabel("gradient ratio (log)")
    ax[1].axhline(.10, color=GRAY, lw=1, ls="--")
    ax[1].text(.55, .105, "prereg 10%", fontsize=7.5, color=INK2)
    ax[1].set_title("c=1: AdamW step change |d₁−d₀|/|d₀|")
    ax[2].set_yscale("log")
    ax[2].axhline(1e-3, color=GRAY, lw=1, ls="--")
    ax[2].axhline(1e-2, color=GRAY, lw=1, ls=":")
    ax[2].text(.55, 1.15e-3, "0.1% (ratio bound)", fontsize=7.5, color=INK2)
    ax[2].text(.55, 1.15e-2, "1% (step bound)", fontsize=7.5, color=INK2)
    ax[2].set_title("formal c=1e-4: ratio (filled), step change (open)")
    ax[3].axhline(0, color=INK2, lw=.8)
    ax[3].set_title("cos(g_pol, g_ref) per prompt")
    ax[0].legend(fontsize=7.5, loc="lower right")
    fig.suptitle("(e) B3 real-model gradient decomposition (4 fixed prompts; step replay on 2) — round 0 has g_ref = 0",
                 x=.01, ha="left", fontsize=12)
    fig.tight_layout()
    save(fig, "e_b3_gradients.png", made)
    notes["e"] = res


# ------------------------------------------------------------------------------------------------ (f) Q4 interaction
def fig_q4(stats, made, notes):
    vb, q4 = stats["families"]["vs_base"], stats["families"]["q4"]
    cells = {42: dict(lw="q4_lw_s42", ls="q4_ls_s42", hw="nft_1686", hs="c1_90_s42")}
    for s in (43, 44):
        cells[s] = dict(lw=f"q4_lw_s{s}", ls=f"q4_ls_s{s}", hw=f"nft_s{s}", hs=f"c1_90_s{s}")
    mets = ["fad", "kl_passt", "m3", "clap"]
    fig, ax = plt.subplots(len(mets), 3, figsize=(12, 11), sharex=True)
    for c, s in enumerate((42, 43, 44)):
        for r, m in enumerate(mets):
            a = ax[r, c]
            for ref, col, lab, xo in (("w", PAL[0], "weak ref (c=1e-4)", -.03), ("s", PAL[1], "strong ref (c=1)", .03)):
                xs, ys, lo, hi = [], [], [], []
                for xi, lr in enumerate(("l", "h")):
                    k = cells[s][lr + ref]
                    rec = vb.get(k, {})
                    if rec.get("state") != "OK":
                        continue
                    v = rec["metrics"][m]
                    xs.append(xi + xo)
                    ys.append(v["delta"])
                    lo.append(v["delta"] - v["ci95"][0])
                    hi.append(v["ci95"][1] - v["delta"])
                if xs:
                    a.errorbar(xs, ys, yerr=[lo, hi], fmt="-o", color=col, ms=5, elinewidth=1.4, label=lab)
            a.axhline(0, color=INK2, lw=.8)
            it = q4.get(f"s{s}_interaction", {})
            if it.get("state") == "OK":
                v = it["metrics"][m]
                a.text(.02, .95, f"interaction {v['delta']:+.3g} [{v['ci95'][0]:+.3g},{v['ci95'][1]:+.3g}]",
                       transform=a.transAxes, fontsize=7.5, va="top", color=INK)
            if c == 0:
                a.set_ylabel(MLAB[m] + " vs Base")
            if r == 0:
                a.set_title(f"seed {s}")
            a.set_xticks([0, 1])
            a.set_xticklabels(["LR 4e-5", "LR 1e-4"])
            a.set_xlim(-.3, 1.3)
    ax[0, 0].legend(fontsize=7.5, loc="center left")
    fig.suptitle("(f) Q4 LR × reference-strength (NFT, 200 rounds, RTX 5090); points = arm − Base, 95% prompt CI",
                 x=.01, ha="left", fontsize=12)
    fig.tight_layout()
    save(fig, "f_q4_interaction.png", made)


# ------------------------------------------------------------------------------------------------ (g) cross-GPU
def fig_xgpu(stats, made, notes):
    xg = stats["families"]["xgpu"]
    pairs = []
    for name, rec in xg.items():
        if rec.get("card") in (C90,) and rec.get("pair") not in pairs:
            pairs.append(rec["pair"])
    mets = ["clap", "fad", "kl_passt", "m3"]
    fig, ax = plt.subplots(1, 4, figsize=(16, .45 * len(pairs) + 1.8), sharey=True)
    y = np.arange(len(pairs))
    for j, m in enumerate(mets):
        for card, col, off, mk, lab in ((C90, PAL[0], -.17, "o", "RTX 5090"), (C70, PAL[1], .17, "s", "RTX 5070 Ti")):
            for i, p in enumerate(pairs):
                key = f"{p} | {card}" if p != "c3-c1 600r" else f"NFT c=3 - c=1, 600r | {card}"
                rec = xg.get(key, {})
                if rec.get("state") != "OK":
                    if j == 0:
                        ax[j].text(ax[j].get_xlim()[0], i + off, "", fontsize=6)
                    continue
                v = rec["metrics"][m]
                ax[j].errorbar(v["delta"], i + off, xerr=[[v["delta"] - v["ci95"][0]], [v["ci95"][1] - v["delta"]]],
                               fmt=mk, color=col, ms=5, elinewidth=1.4, label=lab if i == 0 else None)
        ax[j].axvline(0, color=INK2, lw=.8)
        ax[j].set_title(MLAB[m] + " (treatment − same-card Base)")
    ylabels = []
    for p in pairs:
        pend = any(xg.get(f"{p} | {c}", {}).get("state") == "PENDING" for c in (C90, C70)) if p != "c3-c1 600r" else False
        ylabels.append(("c=3 − c=1, 600r (within card)" if p == "c3-c1 600r" else p) + (" [pending]" if pend else ""))
    ax[0].set_yticks(y)
    ax[0].set_yticklabels(ylabels)
    ax[0].invert_yaxis()
    h, l = ax[0].get_legend_handles_labels()
    ax[-1].legend(h[:2], l[:2], loc="lower right")
    fig.suptitle("(g) Cross-GPU reproduction: same configuration trained (or generated) on each card", x=.01,
                 ha="left", fontsize=12)
    fig.tight_layout()
    save(fig, "g_cross_gpu.png", made)


# ------------------------------------------------------------------------------------------------ (h) variability
def fig_var(stats, made, notes):
    ab = stats["families"]["absolute"]
    runs = {C90: [("nft_1686", "1686"), ("nft_rep2_90", "rep2"), ("nft_rep3_90", "rep3")],
            C70: [("nft_r01", "R01"), ("nft_ctrl_70", "ctrl"), ("nft_rep3_70", "rep3")]}
    base = {C90: "base5090", C70: "base5070"}
    mets = [("fad", "FAD (absolute)"), ("kl_passt", "KL-PaSST"), ("m3", "M3 (D100 mean)"), ("clap", "CLAP")]
    fig, ax = plt.subplots(1, 4, figsize=(15, 4))
    summ = {}
    for j, (m, lab) in enumerate(mets):
        for ci, (card, col) in enumerate(((C90, PAL[0]), (C70, PAL[1]))):
            vals = []
            for ri, (k, rl) in enumerate(runs[card]):
                rec = ab.get(k, {})
                if rec.get("state") != "OK":
                    continue
                v = rec["metrics"][m]
                x = ci + (ri - 1) * .18
                ax[j].errorbar(x, v["delta"], yerr=[[v["delta"] - v["ci95"][0]], [v["ci95"][1] - v["delta"]]], fmt="o",
                               color=col, ms=6, elinewidth=1.4)
                ax[j].annotate(rl, (x, v["ci95"][1]), xytext=(0, 3), textcoords="offset points", ha="center",
                               fontsize=7, color=INK2)
                vals.append(v["delta"])
            br = ab.get(base[card], {})
            if br.get("state") == "OK":
                bv = br["metrics"][m]["delta"]
                ax[j].hlines(bv, ci - .32, ci + .32, color=GRAY, lw=1.6, ls="--")
                if j == 0:
                    ax[j].annotate("Base", (ci + .32, bv), xytext=(2, 0), textcoords="offset points", fontsize=7,
                                   color=INK2, va="center")
            if len(vals) >= 2:
                summ.setdefault(card, {})[m] = {"values": vals, "mean": float(np.mean(vals)),
                                                "sd": float(np.std(vals, ddof=1)), "range": float(np.ptp(vals))}
        ax[j].set_xticks([0, 1])
        ax[j].set_xticklabels([f"RTX 5090\nSD {summ.get(C90, {}).get(m, {}).get('sd', float('nan')):.3g}",
                               f"RTX 5070 Ti\nSD {summ.get(C70, {}).get(m, {}).get('sd', float('nan')):.3g}"])
        ax[j].set_xlim(-.6, 1.6)
        ax[j].set_title(lab)
    fig.suptitle("(h) Training variability: formal NFT s42, same fingerprint, three reruns per card "
                 "(95% prompt CI; dashed = same-card Base)", x=.01, ha="left", fontsize=12)
    fig.tight_layout()
    save(fig, "h_training_variability.png", made)
    notes["h"] = summ


def run(stats, log):
    made, notes = [], {}
    meta = stats["meta"]
    for f in (lambda: fig_learning(meta, made, notes), lambda: fig_ar(meta, made, notes),
              lambda: fig_spectra(meta, made, notes), lambda: fig_x05(made, notes), lambda: fig_x06(made, notes),
              lambda: fig_b3(made, notes), lambda: fig_q4(stats, made, notes), lambda: fig_xgpu(stats, made, notes),
              lambda: fig_var(stats, made, notes)):
        try:
            f()
        except Exception as e:  # one broken figure must not block the rest
            import traceback
            log(f"FIGURE ERROR: {e}\n{traceback.format_exc()[-1200:]}")
            notes.setdefault("errors", []).append(repr(e))
    log(f"figures written: {len(made)}")
    return made, notes
