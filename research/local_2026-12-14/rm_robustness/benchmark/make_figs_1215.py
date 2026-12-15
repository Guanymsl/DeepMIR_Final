"""Figures for the 12/15 report (REAL data only). usage: python make_figs_1215.py OUTDIR"""
import json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent; OUT = Path(sys.argv[1])
plt.rcParams.update({"font.family": ["Microsoft JhengHei", "Arial"], "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#e3e8ec", "grid.linewidth": 0.8,
                     "axes.edgecolor": "#8a99a6", "axes.labelcolor": "#173042", "xtick.color": "#536975", "ytick.color": "#536975"})
COL = {"A0": "#6b6b6b", "A3": "#0072B2", "A6": "#D55E00", "R0A6": "#009E73", "DMA6": "#CC79A7", "R0A3": "#56B4E9",
       "PDA6": "#E69F00", "DDPO3e-4": "#E69F00"}
NAME = {"A0": "A0 原始", "A3": "A3 NFT", "A6": "A6 Temporal NFT", "R0A6": "R0A6", "DMA6": "DMA6 降 lr", "R0A3": "R0A3",
        "PDA6": "PDA6", "DDPO3e-4": "DDPO lr 3e-4"}
st = json.load(open(HERE / "stats_extra.json"))
# Fig 1: per-second RM profile, seed 46
fig, ax = plt.subplots(figsize=(7.2, 3.3))
t = [i + 0.5 for i in range(30)]
for a in ("A0", "A3", "A6", "R0A6", "DMA6"):
    p = st["profiles"]["s46"][a]
    ax.plot(t, p["mean"], color=COL[a], lw=2, label=NAME[a])
    if a in ("A3", "A6", "R0A6"):
        ax.fill_between(t, p["lo"], p["hi"], color=COL[a], alpha=0.12, lw=0)
ax.axvspan(24, 30, color="#173042", alpha=0.05, lw=0)
ax.text(27, ax.get_ylim()[1] * 0.92 if ax.get_ylim()[1] > 0 else 0.3, "尾段 24–30 s", ha="center", color="#536975", fontsize=9)
ax.set_xlabel("秒"); ax.set_ylabel("RM 每秒 reward(平均)"); ax.set_xlim(0, 30)
ax.legend(ncol=5, fontsize=8.5, frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0))
fig.tight_layout(); fig.text(0.995, 0.005, "REAL(真實 GPU 訓練 + 評估)", ha="right", va="bottom", fontsize=7, color="#536975"); fig.savefig(OUT / "fig1_rm_profile_s46.png", dpi=200); plt.close(fig)
# Fig 2: windowed Audiobox PQ difference vs A0 (seed 46)
w = json.load(open(HERE / "windowed_audiobox.json"))
fig, ax = plt.subplots(figsize=(7.2, 3.1))
arms = ["A3", "A6", "R0A3", "R0A6", "DMA6", "PDA6"]
for j, a in enumerate(arms):
    c = w["contrasts"][f"{a} - A0"]["PQ"]
    xs = [k + (j - 2.5) * 0.12 for k in range(3)]
    ax.errorbar(xs, [e["mean"] for e in c], yerr=[[e["mean"] - e["ci95"][0] for e in c], [e["ci95"][1] - e["mean"] for e in c]],
                fmt="o", ms=5, color=COL[a], ecolor=COL[a], elinewidth=1.4, capsize=0, label=NAME[a])
ax.axhline(0, color="#8a99a6", lw=1)
ax.set_xticks(range(3)); ax.set_xticklabels(["0–10 s", "10–20 s", "20–30 s"]); ax.set_ylabel("PQ − A0(95% CI)")
ax.legend(ncol=6, fontsize=8, frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0))
fig.tight_layout(); fig.text(0.995, 0.005, "REAL(真實 GPU 訓練 + 評估)", ha="right", va="bottom", fontsize=7, color="#536975"); fig.savefig(OUT / "fig2_window_pq_s46.png", dpi=200); plt.close(fig)
# Fig 3: forest plot, A6 - A3 PQ across seeds + random effects (cluster) and A12 replication
m = st["meta_A6_minus_A3"]["PQ"]; a12 = json.load(open(HERE / "a12_meta_out.json"))["PQ"]
fig, ax = plt.subplots(figsize=(6.0, 2.6))
rows = [(f"seed {f[1:]}", e["mean"], e["mean"] - 1.96 * e["se"], e["mean"] + 1.96 * e["se"]) for f, e in m["per_family"].items()]
rows += [("合併(random effects)", m["random_effects"]["mean"], *m["random_effects"]["ci95"]),
         ("合併(A12 獨立重算)", a12["mean"], *a12["ci95"])]
for i, (lab, mu, lo, hi) in enumerate(rows):
    y = len(rows) - 1 - i; pooled = i >= 4
    ax.plot([lo, hi], [y, y], color="#173042" if pooled else "#D55E00", lw=2)
    ax.plot([mu], [y], marker="D" if pooled else "o", ms=6, color="#173042" if pooled else "#D55E00")
ax.axvline(0, color="#8a99a6", lw=1); ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows][::-1])
ax.set_xlabel("A6 − A3 的 Audiobox PQ(95% CI)"); ax.grid(axis="y", visible=False)
fig.tight_layout(); fig.text(0.995, 0.005, "REAL(真實 GPU 訓練 + 評估)", ha="right", va="bottom", fontsize=7, color="#536975"); fig.savefig(OUT / "fig3_meta_pq.png", dpi=200); plt.close(fig)
print("ok")
