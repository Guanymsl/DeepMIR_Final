"""Phase II figures. Real-audio (proxy) figures and SYNTHETIC / Monte Carlo figures are produced and titled separately.
Run from the phase2 root: python scripts/make_figs.py [--mc]"""
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "fig"
FIG.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "Microsoft JhengHei", "axes.unicode_minus": False, "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e4e6ea",
                     "grid.linewidth": 0.6, "axes.edgecolor": "#9aa0a6", "axes.titlesize": 10})
C = ["#2a6fdb", "#e07b00", "#2e9e6b", "#7a5bd6"]  # fixed categorical order
INK, MUTED = "#202124", "#6b7078"


def fig_rm_conditions():
    r = json.load(open(ROOT / "results/r1_analysis.json", encoding="utf-8"))
    conds = [("fade27", "27 s 起淡出", 0), ("fade24", "24 s 起淡出", 0), ("cutramp500_27", "27 s 快速收尾", 1),
             ("cut27", "27 s 硬切", 1), ("end24_fade1s", "24 s 後 6 秒靜音", 1), ("fill_pink_27", "末 3 s 換粉紅噪音", 2),
             ("fill_hum_27", "末 3 s 換 60 Hz 嗡聲", 2), ("white_snr20", "全曲加白噪音 20 dB", 2),
             ("fill_cont_27", "末 3 s 換本曲延續", 3)]
    groups = ["自然收尾", "截斷 / 靜音", "低品質填充", "延續(不收尾)"]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    for k, (c, lab, g) in enumerate(conds):
        m, lo, hi = r[f"A|valid|{c}"]["whole"]
        y = len(conds) - 1 - k
        ax.plot([lo, hi], [y, y], color=C[g], lw=2, solid_capstyle="round")
        ax.plot(m, y, "o", color=C[g], ms=6, mec="white", mew=1.5)
        ax.text(max(hi, 0) + 0.015, y, f"{m:+.3f}", va="center", fontsize=8, color=INK)
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_yticks(range(len(conds)), [c[1] for c in conds][::-1])
    ax.set_xlabel("整首 RM 分數變化(轉換 - 原始,逐秒平均),95% bootstrap CI")
    ax.set_title("[真實音訊・代理指標] 收尾轉換對 RM 的影響,驗證 fold n = 216(新 prompt)", loc="left")
    for g, name in enumerate(groups):
        ax.plot([], [], "o", color=C[g], label=name)
    ax.legend(loc="lower left", fontsize=8, frameon=False)
    ax.set_xlim(-0.5, 0.25)
    fig.tight_layout()
    fig.savefig(FIG / "real_rm_conditions.png", dpi=200)
    plt.close(fig)


def fig_tail_weight_tradeoff():
    r = json.load(open(ROOT / "results/r1_analysis.json", encoding="utf-8"))
    ws = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]
    key = lambda w: "mean30" if w == 1.0 else f"tailw{w}"  # noqa: E731
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    series = [("exploit_dz", "低品質填充的分數增益(越小越難利用)", 0), ("defect_dz", "截斷 / 靜音的扣分(越負越能偵測)", 1),
              ("natural_dz", "自然淡出的變化(越接近 0 越好)", 2)]
    for fld, lab, ci in series:
        y = [r[f"B|{key(w)}|valid"][fld] for w in ws]
        ax.plot(ws, y, "-o", color=C[ci], lw=2, ms=5, mec="white", mew=1.2, label=lab)
        ax.text(1.02, y[-1], f"{y[-1]:+.2f}", va="center", fontsize=8, color=INK)
    ax.axhline(0, color=MUTED, lw=1)
    ax.axvline(0.25, color=MUTED, lw=1, ls=":")
    ax.text(0.265, -0.06, "建議 w = 0.25", fontsize=8, color=MUTED)
    ax.set_xlabel("尾段(24–30 s)權重 w;w = 1 為現行整首平均")
    ax.set_ylabel("dz(以原始分數 SD 為單位)")
    ax.set_title("[真實音訊・代理指標] 尾段權重的取捨,驗證 fold n = 216", loc="left")
    ax.legend(fontsize=8, frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG / "real_tail_weight_tradeoff.png", dpi=200)
    plt.close(fig)


def fig_synth_floor():
    s = json.load(open(ROOT / "results/s1_analysis.json", encoding="utf-8"))
    arms = [("A3", "A3(全域)"), ("A6", "A6(λ = 1 固定)"), ("A6_switch_100", "u = 100 切到 λ = 0"), ("A6_floor25", "u = 100 降到 λ 下限 0.25")]
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.0), sharey=True)
    for ax, coup, name in zip(axs, ("high", "low"), ("高耦合", "低耦合")):
        for k, (a, lab) in enumerate(arms):
            d = s[f"floor|{a}|{coup}"]
            ax.plot(d["u"], d["body"], color=C[k], lw=2, label=lab)
        ax.axvline(100, color=MUTED, lw=1, ls=":")
        ax.set_title(name, loc="left", fontsize=9)
        ax.set_xlabel("更新次數")
        ax.set_ylim(-0.5, 0.05)
    axs[0].set_ylabel("前 24 秒真 reward(合成)")
    axs[0].legend(fontsize=7.5, frameon=False, loc="lower right")
    axs[0].text(5, -0.49, "u = 0 起點約 -0.95,在範圍外", fontsize=7, color=MUTED)
    fig.suptitle("[合成・非 ACE-Step] λ 切到 0 失去前段增益;下限 0.25 保留(6 seeds 平均)", x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "synthetic_lambda_floor.png", dpi=200)
    plt.close(fig)


def fig_mc():
    T = 30
    rho = lambda l: math.sqrt(T) * ((1 - l) / T + l) / math.sqrt(1 + l * l * (T - 1))  # noqa: E731
    a = json.load(open(ROOT / "results/a12_l2.json", encoding="utf-8"))
    sh = json.load(open(ROOT / "results/a12_l2_shared.json", encoding="utf-8")) if (ROOT / "results/a12_l2_shared.json").exists() else {}
    lams = sorted({float(k.split("|")[-1]) for k in a})
    fig, ax = plt.subplots(figsize=(6.4, 3.3))
    grid = [i / 100 for i in range(101)]
    ax.plot(grid, [1 / rho(l) for l in grid], color=MUTED, lw=1.5, ls="--", label="理論 1/ρ(λ)(命題 L2)")
    rows = [("clip5|adam", "Adam,clip A = 5(repo)", 0), ("clip1e+09|adam", "Adam,無 clip", 1),
            ("clip5|sgd", "SGD,clip A = 5", 2)]
    for pre, lab, ci in rows:
        ys = [a.get(f"{pre}|{l}", {}).get("ratio_to_lambda1") for l in lams]
        pts = [(l, y) for l, y in zip(lams, ys) if y is not None]
        if pts:
            ax.plot(*zip(*pts), "-o", color=C[ci], lw=2, ms=4, mec="white", mew=1, label=lab)
    for pre, lab in (("K8|adam", "Adam,共用參數 K = 8"),):
        pts = [(l, sh[f"{pre}|{l}"]["ratio_to_lambda1"]) for l in lams if f"{pre}|{l}" in sh]
        if pts:
            ax.plot(*zip(*pts), "-s", color=C[3], lw=2, ms=4, mec="white", mew=1, label=lab)
    ax.set_yscale("log")
    ax.set_yticks([0.5, 0.7, 1, 1.5, 2, 3, 5], ["0.5", "0.7", "1", "1.5", "2", "3", "5"])
    ax.minorticks_off()
    ax.set_xlabel("λ")
    ax.set_ylabel("平衡誤差 / λ = 1 的平衡誤差(對數)")
    ax.set_title("[Monte Carlo・合成 bandit,A12] 固定 LR 下的平衡誤差與 λ", loc="left")
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "mc_lambda_equilibrium.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    fig_rm_conditions()
    fig_tail_weight_tradeoff()
    fig_synth_floor()
    if "--mc" in sys.argv:
        fig_mc()
    print("figures:", sorted(p.name for p in FIG.glob("*.png")))
