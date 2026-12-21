"""Expr4 Phase 3: every standardized figure, drawn only from saved CSV files (spec section 14). Never trains or generates.

  python expr4/phase3/plot_results.py [--tables expr4/phase3/tables] [--figures expr4/phase3/figures] [--only fig01 ...]

Inputs (missing files or missing rows are drawn as NA / "pending", never as zero):
  fig01_offline_corruption     tables/table02_offline_robustness.csv
  fig02_offline_model_scores   tables/offline_reward_scores.csv (variant == clean)
  fig03_reward_curves          tables/table03_validation_metrics.csv
  fig04_quality_curves         tables/table03_validation_metrics.csv
  fig05_training_stability     tables/training_stability.csv  (arm, seed, update, ref_mse, grad_norm, nft_loss,
                               weighted_ref_loss, batch_reward_std, adv_std; one row per optimizer update)
  fig06_final_test_metrics     tables/table04_final_test_metrics.csv (optional <metric>_ci_low / <metric>_ci_high)
  fig07_reward_quality_tradeoff tables/table03_validation_metrics.csv
  fig08_spectral_diagnostics   tables/per_sample_scores.csv (test clips) + tables/table02_offline_robustness.csv
  fig09_human_preference       not drawn until actual labels exist (pending)
Style: white background, DejaVu Sans, 10 pt labels, 9 pt ticks / legends, 1.8 pt lines, light horizontal grid, tight
layout, fixed palette and model order B0, B1, B2, B3, R0, R1, R2 (Stage-0 extra sources B2s43 / B2s44 = the B2 recipe
at seeds 43 / 44, drawn in tints of the B2 colour right after B2). PDF + PNG (300 dpi) with identical content.
Training seeds of R0/R1/R2 (PHASE3_PREREG Amendment A4): seed 42 is primary (thick line / filled marker with CI); seeds
43 / 44 are replications, drawn as thin dotted lines / hollow markers without CIs. Tables without a `seed` column are drawn
as before (one row per arm).
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
ORDER = ["B0", "B1", "B2", "B2s43", "B2s44", "B3", "R0", "R1", "R2"]
COLOR = {"B0": "#777777", "B1": "#607D8B", "B2": "#B65C62", "B2s43": "#CC8A8E", "B2s44": "#8F4349", "B3": "#52677D",
         "R0": "#563D7C", "R1": "#D5A526", "R2": "#9B78C6"}
MARKER = {"B0": "D", "B1": "v", "B2": "P", "B2s43": "p", "B2s44": "h", "B3": "X", "R0": "o", "R1": "s", "R2": "^"}
LABEL = {"B0": "B0 Base", "B1": "B1 DDPO s42", "B2": "B2 NFT s42", "B2s43": "B2-recipe s43", "B2s44": "B2-recipe s44",
         "B3": "B3 NFT c_ref=1 s42", "R0": "R0 z(M3)", "R1": "R1 mean(z_M3, z_AB)", "R2": "R2 min(z_M3, z_AB)"}
CANDIDATE = {"B0": "base", "B1": "DDPO", "B2": "collapse?", "B2s43": "hacking?", "B2s44": "hacking?", "B3": "stable?"}
W_MULTI, W_SINGLE = 7.2, 3.5
PRIMARY_SEED = "42"
CORR_ORDER = ["lpf8k_lm", "lpf6k_lm", "lpf4k_lm", "lpf4k_raw", "noise_snr20", "noise_snr10", "mp3_64k", "mp3_32k"]
CORR_TICK = {"lpf8k_lm": "8k", "lpf6k_lm": "6k", "lpf4k_lm": "4k", "lpf4k_raw": "4k",
             "noise_snr20": "20", "noise_snr10": "10", "mp3_64k": "64", "mp3_32k": "32"}
CORR_GROUPS = [(1.0, "LPF LM\n(kHz)"), (3.0, "LPF\nraw"), (4.5, "Noise\nSNR dB"), (6.5, "MP3\nkbps")]
METRIC_NAME = {"m3": "M3", "ce": "Audiobox CE", "pq": "Audiobox PQ", "ab_z": "Calibrated AB (z)", "z_m3": "z(M3)",
               "r1": "R1", "r2": "R2", "clap": "CLAP (higher better)", "fad": "FAD (lower better)",
               "kl_passt": "KL-PaSST (lower better)"}


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.labelsize": 10, "axes.titlesize": 10,
        "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9, "lines.linewidth": 1.8,
        "lines.markersize": 5, "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#e3e3e3",
        "grid.linewidth": 0.6, "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "axes.edgecolor": "#444444", "pdf.fonttype": 42, "ps.fonttype": 42})


def read(p: Path):
    if not p.is_file():
        return None
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def num(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return math.nan
    return x if math.isfinite(x) else math.nan


def save(fig, out: Path, name: str):
    out.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png", dpi=300)
    plt.close(fig)
    print(f"wrote {out / name}.pdf/.png")


def na_panel(ax, msg="NA (pending)"):
    ax.text(0.5, 0.5, msg, ha="center", va="center", transform=ax.transAxes, fontsize=9, color="#888888")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)


def pending_figure(out, name, ncols, nrows, titles, msg, width=W_MULTI):
    fig, axes = plt.subplots(nrows, ncols, figsize=(width, 2.3 * nrows + 0.3), squeeze=False)
    for ax, t in zip(axes.flat, titles):
        ax.set_title(t)
        na_panel(ax, msg)
    save(fig, out, name)


def keys_present(keys):
    have = set(keys)
    return [k for k in ORDER if k in have]


def seed_of(r):
    s = (r.get("seed") or "").strip()
    return "" if s in ("", "NA") else str(int(float(s)))


def is_primary(r):
    """Seed-42 (primary, A4) row, or a row without a training seed (Base / tables without a seed column)."""
    return seed_of(r) in ("", PRIMARY_SEED)


def other_seeds(rows, arm):
    return sorted({seed_of(r) for r in rows if r["arm"] == arm} - {"", PRIMARY_SEED})


def seed_legend(h, lab, lw=1.8):
    """Proxy legend entries for the line widths used for the primary seed and the replications."""
    from matplotlib.lines import Line2D
    h += [Line2D([], [], color="#333333", lw=lw), Line2D([], [], color="#333333", lw=0.9, ls=":", alpha=0.8)]
    lab += ["seed 42 (primary)", "seeds 43 / 44 (replication)"]
    return h, lab


# ---------------------------------------------------------------------------------------------------- fig01
def fig01(tables: Path, out: Path):
    rows = read(tables / "table02_offline_robustness.csv")
    metrics = ["m3", "ce", "pq", "ab_z", "r1", "r2"]
    titles = [METRIC_NAME[m] for m in metrics]
    if not rows:
        return pending_figure(out, "fig01_offline_corruption", 3, 2, titles, "NA: table02 not available")
    srcs = keys_present(r["source"] for r in rows)
    fig, axes = plt.subplots(2, 3, figsize=(W_MULTI, 6.4), squeeze=False)
    width = 0.8
    offs = {s: (i - (len(srcs) - 1) / 2) * width / max(len(srcs), 1) for i, s in enumerate(srcs)}
    n_pairs = sorted({r["n_pairs"] for r in rows})
    for ax, m in zip(axes.flat, metrics):
        sub = {(r["source"], r["variant"]): r for r in rows if r["metric"] == m}
        if not sub:
            na_panel(ax, "NA")
            ax.set_title(METRIC_NAME[m])
            continue
        for s in srcs:
            for j, v in enumerate(CORR_ORDER):
                r = sub.get((s, v))
                if r is None:
                    continue
                y, lo, hi = num(r["paired_delta"]), num(r["ci_low"]), num(r["ci_high"])
                ax.errorbar(j + offs[s], y, yerr=[[y - lo], [hi - y]], fmt=MARKER[s], color=COLOR[s], ms=3.6,
                            elinewidth=1.0, capsize=0, label=LABEL[s] if j == 0 else None)
        ax.axhline(0, color="#555555", ls="--", lw=1.0)
        for xb in (3.5, 4.5, 6.5):
            ax.axvline(xb, color="#cccccc", lw=0.8)
        ax.set_xticks(range(len(CORR_ORDER)))
        ax.set_xticklabels([CORR_TICK[v] for v in CORR_ORDER], fontsize=7)
        ax.set_xlim(-0.6, len(CORR_ORDER) - 0.4)
        for gx, gl in CORR_GROUPS:
            ax.text(gx, -0.13, gl, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=6.5)
        ax.set_title(METRIC_NAME[m])
        ax.set_ylabel("Δ (corrupted − clean)")
    h, lab = axes.flat[0].get_legend_handles_labels()
    status = sorted({r.get("calibration_status", "") for r in rows if r["metric"] in ("ab_z", "r1", "r2")} - {""})
    fig.legend(h, lab, loc="lower center", ncol=min(len(lab), 3), frameon=False, bbox_to_anchor=(0.5, 0.0),
               fontsize=8)
    fig.text(0.5, 0.085, f"Mean paired delta over n = {'/'.join(n_pairs)} D100 prompts per point; bars: 95% paired "
             f"prompt-bootstrap CI (4000 draws). M3 and Audiobox on CPU.\nLM = loudness-matched (BS.1770). "
             f"z / AB / R1 / R2 calibration: {', '.join(status) or 'NA'}. Source labels are automatic-metric "
             f"candidates, not human judgments.", ha="center", va="bottom", fontsize=6.5)
    fig.tight_layout(rect=(0, 0.13, 1, 1), h_pad=2.2)
    fig.savefig(out / "fig01_offline_corruption.pdf")
    fig.savefig(out / "fig01_offline_corruption.png", dpi=300)
    plt.close(fig)
    print(f"wrote {out}/fig01_offline_corruption.pdf/.png")


# ---------------------------------------------------------------------------------------------------- fig02
def fig02(tables: Path, out: Path):
    rows = read(tables / "offline_reward_scores.csv")
    metrics = ["z_m3", "ab_z", "r1", "r2"]
    titles = ["Calibrated M3 (z)", "Calibrated AB (z)", "R1 = mean(z_M3, z_AB)", "R2 = min(z_M3, z_AB)"]
    if not rows:
        return pending_figure(out, "fig02_offline_model_scores", 2, 2, titles, "NA: offline scores not available")
    rows = [r for r in rows if r["variant"] == "clean"]
    srcs = keys_present(r["source"] for r in rows)
    status = sorted({r["calibration_status"] for r in rows})
    fig, axes = plt.subplots(2, 2, figsize=(W_MULTI, 5.8), squeeze=False)
    rng = np.random.default_rng(0)
    for ax, m, t in zip(axes.flat, metrics, titles):
        data = [np.array([num(r[m]) for r in rows if r["source"] == s]) for s in srcs]
        data = [d[np.isfinite(d)] for d in data]
        bp = ax.boxplot(data, positions=range(len(srcs)), widths=0.55, showfliers=False, patch_artist=True,
                        medianprops=dict(color="black", lw=1.2))
        for patch, s in zip(bp["boxes"], srcs):
            patch.set_facecolor(COLOR[s])
            patch.set_alpha(0.35)
            patch.set_edgecolor(COLOR[s])
        for i, (d, s) in enumerate(zip(data, srcs)):
            ax.scatter(i + rng.uniform(-0.18, 0.18, len(d)), d, s=5, color=COLOR[s], marker=MARKER[s], alpha=0.7,
                       linewidths=0)
            ax.text(i, 1.0, f"n={len(d)}", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=6.5)
        if "B0" in srcs:
            ax.axhline(float(np.mean(data[srcs.index("B0")])), color="#777777", ls="--", lw=1.0)
        ax.set_xticks(range(len(srcs)))
        ax.set_xticklabels([f"{s}\n{CANDIDATE.get(s, '')}" for s in srcs], fontsize=7)
        ax.set_ylabel(t)
    fig.text(0.5, 0.005, "Clean D100 clips (k0, CFG 1, 50 steps). Labels under boxes are AUTOMATIC-METRIC candidate "
             "labels (Phase-2 FAD/CLAP/KL/M3),\nnot human judgments. Dashed line: B0 mean. Calibration: "
             f"{', '.join(status)}. M3 and Audiobox on CPU.", ha="center", va="bottom", fontsize=6.5)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out / "fig02_offline_model_scores.pdf")
    fig.savefig(out / "fig02_offline_model_scores.png", dpi=300)
    plt.close(fig)
    print(f"wrote {out}/fig02_offline_model_scores.pdf/.png")


# ---------------------------------------------------------------------------------------------------- fig03 / 04 / 07
VAL_NOTE = ("Validation: 20 VAL prompts with paired seeds (KL-PaSST / FAD: the 19 with a MusicCaps reference), "
            "in-chain on the RTX 5090.\nNew arms: EMA weights at the actual validation checkpoints. Dashed grey line: "
            "B0 Base.")


def _curves(rows, metrics, titles, out, name, ncols, nrows, note=VAL_NOTE):
    fig, axes = plt.subplots(nrows, ncols, figsize=(W_MULTI, 2.4 * nrows + 0.5), squeeze=False)
    base = [r for r in rows if r["arm"] == "B0"]
    arms = [a for a in ("R0", "R1", "R2") if any(r["arm"] == a for r in rows)]
    multi_seed = any(other_seeds(rows, a) for a in arms)
    for ax, m, t in zip(axes.flat, metrics, titles):
        ax.set_title(t)
        drawn = False
        for a in arms:
            ema = [r for r in rows if r["arm"] == a and r.get("checkpoint_type", "ema") in ("ema", "base")]
            for sd in other_seeds(rows, a):
                sub = sorted([r for r in ema if seed_of(r) == sd], key=lambda r: num(r["update"]))
                ax.plot([num(r["update"]) for r in sub], [num(r[m]) for r in sub], marker=MARKER[a], color=COLOR[a],
                        lw=0.9, ls=":", ms=2.5, alpha=0.7)
            sub = sorted([r for r in ema if is_primary(r)], key=lambda r: num(r["update"]))
            x, y = [num(r["update"]) for r in sub], [num(r[m]) for r in sub]
            if any(math.isfinite(v) for v in y):
                ax.plot(x, y, marker=MARKER[a], color=COLOR[a], label=LABEL[a])
                drawn = True
        if base and math.isfinite(num(base[0][m])):
            ax.axhline(num(base[0][m]), color=COLOR["B0"], ls="--", lw=1.0, label="B0 Base")
        if not drawn:
            na_panel(ax, "NA (pending)")
        ax.set_xlabel("Optimizer updates")
    h, lab = [], []
    for ax in axes.flat:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in lab:
                h.append(hh)
                lab.append(ll)
    if multi_seed:
        h, lab = seed_legend(h, lab)
    if lab:
        rows_leg = math.ceil(len(lab) / 3)
        foot = 0.32 / fig.get_figheight()                          # two note lines (inches -> figure fraction)
        leg_h = (0.2 * rows_leg + 0.05) / fig.get_figheight()
        fig.legend(h, lab, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, foot), fontsize=8)
        fig.text(0.5, 0.005, note, ha="center", va="bottom", fontsize=6.5)
        fig.tight_layout(rect=(0, foot + leg_h, 1, 1))
    else:
        fig.tight_layout()
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png", dpi=300)
    plt.close(fig)
    print(f"wrote {out}/{name}.pdf/.png")


def fig03(tables, out):
    metrics = ["m3", "ce", "pq", "ab_z", "r1", "r2"]
    titles = ["Validation M3", "Validation CE", "Validation PQ", "Validation AB (z)", "Validation R1", "Validation R2"]
    rows = read(tables / "table03_validation_metrics.csv")
    if not rows:
        return pending_figure(out, "fig03_reward_curves", 3, 2, titles, "NA: validation pending")
    _curves(rows, metrics, titles, out, "fig03_reward_curves", 3, 2)


def fig04(tables, out):
    metrics = ["clap", "fad", "kl_passt"]
    titles = ["CLAP (higher better)", "FAD (lower better)", "KL-PaSST (lower better)"]
    rows = read(tables / "table03_validation_metrics.csv")
    if not rows:
        return pending_figure(out, "fig04_quality_curves", 3, 1, titles, "NA: validation pending")
    _curves(rows, metrics, titles, out, "fig04_quality_curves", 3, 1,
            VAL_NOTE + " FAD at n = 19 is noisy (descriptive only).")


def fig05(tables, out):
    metrics = ["ref_mse", "grad_norm", "nft_loss", "weighted_ref_loss", "batch_reward_std", "adv_std"]
    titles = ["Reference velocity MSE", "Gradient norm", "NFT loss", "Weighted reference loss", "Batch reward std",
              "Advantage std"]
    rows = read(tables / "training_stability.csv")
    if not rows:
        return pending_figure(out, "fig05_training_stability", 3, 2, titles, "NA: training pending")
    fig, axes = plt.subplots(2, 3, figsize=(W_MULTI, 5.6), squeeze=False)
    multi_seed = any(other_seeds(rows, a) for a in ("R0", "R1", "R2"))
    for ax, m, t in zip(axes.flat, metrics, titles):
        ax.set_title(t)
        drawn = False
        for a in ("R0", "R1", "R2"):
            for sd in other_seeds(rows, a):
                sub = sorted([r for r in rows if r["arm"] == a and seed_of(r) == sd], key=lambda r: num(r["update"]))
                ax.plot([num(r["update"]) for r in sub], [num(r.get(m)) for r in sub], color=COLOR[a], lw=0.7,
                        ls=":", alpha=0.7)
            sub = sorted([r for r in rows if r["arm"] == a and is_primary(r)], key=lambda r: num(r["update"]))
            y = [num(r.get(m)) for r in sub]
            if any(math.isfinite(v) for v in y):
                ax.plot([num(r["update"]) for r in sub], y, color=COLOR[a], label=LABEL[a], lw=1.2)
                drawn = True
        if not drawn:
            na_panel(ax)
        ax.set_xlabel("Optimizer update")
    h, lab = axes.flat[0].get_legend_handles_labels()
    if multi_seed:
        h, lab = seed_legend(h, lab, lw=1.2)
    if lab:
        fig.legend(h, lab, loc="lower center", ncol=min(len(lab), 3), frameon=False, bbox_to_anchor=(0.5, 0.045),
                   fontsize=8)
    fig.text(0.5, 0.005, "Per-update values from training_log.csv (linear scales; every update kept, none skipped).\n"
             "Reference MSE is 0 at update 1 (policy = reference before the first step). Weighted reference loss = "
             "c_ref x reference MSE (c_ref = 1).", ha="center", va="bottom", fontsize=6.5)
    fig.tight_layout(rect=(0, 0.15 if multi_seed else 0.08, 1, 1))
    fig.savefig(out / "fig05_training_stability.pdf")
    fig.savefig(out / "fig05_training_stability.png", dpi=300)
    plt.close(fig)
    print(f"wrote {out}/fig05_training_stability.pdf/.png")


def fig06(tables, out):
    metrics = ["m3", "ce", "pq", "clap", "fad", "kl_passt"]
    titles = ["M3 (higher better)", "Audiobox CE (higher better)", "Audiobox PQ (higher better)",
              "CLAP (higher better)", "FAD (lower better)", "KL-PaSST (lower better)"]
    rows = read(tables / "table04_final_test_metrics.csv")
    if not rows:
        return pending_figure(out, "fig06_final_test_metrics", 3, 2, titles, "NA: test pending")
    arms = keys_present(r["arm"] for r in rows)
    fig, axes = plt.subplots(2, 3, figsize=(W_MULTI, 5.6), squeeze=False)
    n = sorted({r.get("n_prompts", "NA") for r in rows})
    for ax, m, t in zip(axes.flat, metrics, titles):
        ax.set_title(t)
        for i, a in enumerate(arms):
            prim = [r for r in rows if r["arm"] == a and is_primary(r)]
            r = prim[0] if prim else {}                  # no primary row: replications only (hollow), never filled
            y = num(r.get(m))
            if not math.isfinite(y):
                ax.text(i, 0.5, "NA", transform=ax.get_xaxis_transform(), ha="center", fontsize=8, color="#888888")
                continue
            lo, hi = num(r.get(f"{m}_ci_low")), num(r.get(f"{m}_ci_high"))
            yerr = [[y - lo], [hi - y]] if math.isfinite(lo) and math.isfinite(hi) else None
            ax.errorbar(i, y, yerr=yerr, fmt=MARKER[a], color=COLOR[a], capsize=0, elinewidth=1.0)
            for j, sd in enumerate(other_seeds(rows, a)):
                rr = next(x for x in rows if x["arm"] == a and seed_of(x) == sd)
                ax.plot(i + (0.22 if j == 0 else -0.22), num(rr.get(m)), MARKER[a], mfc="none", mec=COLOR[a], ms=4,
                        mew=0.9)
        ax.set_xticks(range(len(arms)))
        ax.set_xticklabels(arms, fontsize=8)
    fig.text(0.5, 0.005, f"TEST set, n = {'/'.join(n)} prompts per point (RTX 5090, formal_test seeds, one evaluator). "
             "R0/R1/R2: update-50 EMA; filled = seed 42 (primary)\nwith an unpaired 95% prompt-bootstrap CI of the "
             "mean; hollow = seeds 43 / 44 (no CI). B0 = Base; B1/B2/B3 = existing raw r200 weights (no EMA), "
             "seed 42.\nFAD CI: evaluator set-level prompt bootstrap. Paired arm differences and their CIs: table05.",
             ha="center", va="bottom", fontsize=6.3)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(out / "fig06_final_test_metrics.pdf")
    fig.savefig(out / "fig06_final_test_metrics.png", dpi=300)
    plt.close(fig)
    print(f"wrote {out}/fig06_final_test_metrics.pdf/.png")


def fig07(tables, out):
    titles = ["Validation M3 vs CLAP", "Validation M3 vs FAD"]
    rows = read(tables / "table03_validation_metrics.csv")
    if not rows:
        return pending_figure(out, "fig07_reward_quality_tradeoff", 2, 1, titles, "NA: validation pending")
    fig, axes = plt.subplots(1, 2, figsize=(W_MULTI, 3.2), squeeze=False)
    for ax, q, t in zip(axes.flat, ("clap", "fad"), titles):
        ax.set_title(t)
        for a in ("R0", "R1", "R2"):
            sub = sorted([r for r in rows if r["arm"] == a and r.get("checkpoint_type", "ema") in ("ema", "base")
                          and is_primary(r)], key=lambda r: num(r["update"]))
            x, y = [num(r["m3"]) for r in sub], [num(r[q]) for r in sub]
            if not sub:
                continue
            ax.plot(x, y, marker=MARKER[a], color=COLOR[a], label=LABEL[a], lw=1.0)
            for r, xi, yi in zip(sub, x, y):
                ax.annotate(str(int(num(r["update"]))), (xi, yi), fontsize=6, xytext=(2, 2), textcoords="offset points")
        base = [r for r in rows if r["arm"] == "B0"]
        if base and math.isfinite(num(base[0]["m3"])) and math.isfinite(num(base[0][q])):
            ax.plot(num(base[0]["m3"]), num(base[0][q]), MARKER["B0"], color=COLOR["B0"], label="B0 Base (update 0)")
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
        ax.set_xlabel("Validation M3 (higher better)")
        ax.set_ylabel(METRIC_NAME[q])
    h, lab = axes.flat[0].get_legend_handles_labels()
    if lab:
        fig.legend(h, lab, loc="lower center", ncol=len(lab), frameon=False, bbox_to_anchor=(0.5, 0.075), fontsize=8)
    fig.text(0.5, 0.005, "EMA validation checkpoints of seed 42 (primary), labelled by optimizer update and joined in "
             "chronological order;\nCLAP: 20 VAL prompts, FAD: 19. Descriptive only, not proof of hacking.",
             ha="center", va="bottom", fontsize=6.5)
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    fig.savefig(out / "fig07_reward_quality_tradeoff.pdf")
    fig.savefig(out / "fig07_reward_quality_tradeoff.png", dpi=300)
    plt.close(fig)
    print(f"wrote {out}/fig07_reward_quality_tradeoff.pdf/.png")


def fig08(tables, out):
    per = read(tables / "per_sample_scores.csv")
    t2 = read(tables / "table02_offline_robustness.csv")
    fig, axes = plt.subplots(1, 3, figsize=(W_MULTI, 3.0), squeeze=False)
    for ax, m, t in zip(axes.flat[:2], ("spectral_centroid_hz", "spectral_rolloff_hz"),
                        ("Spectral centroid (Hz)", "Spectral rolloff 85% (Hz)")):
        ax.set_title(t)
        if not per:
            na_panel(ax, "NA: test pending")
            continue
        sel = [r for r in per if r.get("primary", "1") in ("1", "True", "true")]
        arms = keys_present(r["arm"] for r in sel)
        data = [[num(r[m]) for r in sel if r["arm"] == a] for a in arms]
        bp = ax.boxplot(data, positions=range(len(arms)), widths=0.55, showfliers=False, patch_artist=True,
                        medianprops=dict(color="black", lw=1.2))
        for patch, a in zip(bp["boxes"], arms):
            patch.set_facecolor(COLOR[a])
            patch.set_alpha(0.45)
            patch.set_edgecolor(COLOR[a])
        ax.set_xticks(range(len(arms)))
        ax.set_xticklabels(arms, fontsize=8)
    ax = axes.flat[2]
    ax.set_title("B0 paired LPF response (LM)")
    if t2:
        for m, c in (("z_m3", COLOR["R0"]), ("ab_z", COLOR["R1"])):
            sub = {r["variant"]: r for r in t2 if r["source"] == "B0" and r["metric"] == m}
            xs = [v for v in ("lpf8k_lm", "lpf6k_lm", "lpf4k_lm") if v in sub]
            if not xs:
                continue
            y = [num(sub[v]["paired_delta"]) for v in xs]
            lo = [num(sub[v]["ci_low"]) for v in xs]
            hi = [num(sub[v]["ci_high"]) for v in xs]
            ax.errorbar(range(len(xs)), y, yerr=[np.subtract(y, lo), np.subtract(hi, y)], color=c, marker="o",
                        label={"z_m3": "z(M3)", "ab_z": "AB (z)"}[m], capsize=0)
        ax.axhline(0, color="#555555", ls="--", lw=1.0)
        ax.set_xticks(range(3))
        ax.set_xticklabels(["8 kHz", "6 kHz", "4 kHz"])
        ax.set_ylabel("Δ z (LPF − clean)")
        ax.legend(frameon=False)
    else:
        na_panel(ax)
    if per:
        fig.text(0.5, 0.005, "Panels 1-2: matched TEST clips (n = 100 per arm; R0/R1/R2 = update-50 EMA, seed 42; "
                 "B1-B3 raw r200), outliers not drawn.\nRolloff = eval.py rolloff85 on the channel mean at the native "
                 "rate. Panel 3: Stage-0 B0 D100 clips (CPU M3, PROVISIONAL Stage-0 calibration),\nloudness-matched "
                 "LPF, 95% paired prompt-bootstrap CI.",
                 ha="center", va="bottom", fontsize=6.3)
        fig.tight_layout(rect=(0, 0.13, 1, 1))
        fig.savefig(out / "fig08_spectral_diagnostics.pdf")
        fig.savefig(out / "fig08_spectral_diagnostics.png", dpi=300)
        plt.close(fig)
        print(f"wrote {out}/fig08_spectral_diagnostics.pdf/.png")
        return
    save(fig, out, "fig08_spectral_diagnostics")


FIGS = {"fig01": fig01, "fig02": fig02, "fig03": fig03, "fig04": fig04, "fig05": fig05, "fig06": fig06,
        "fig07": fig07, "fig08": fig08}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", default=str(HERE / "tables"))
    ap.add_argument("--figures", default=str(HERE / "figures"))
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    style()
    out = Path(a.figures)
    out.mkdir(parents=True, exist_ok=True)
    for k, f in FIGS.items():
        if a.only and k not in a.only:
            continue
        f(Path(a.tables), out)
    print("fig09_human_preference: pending (no human labels; not drawn)")


if __name__ == "__main__":
    main()
