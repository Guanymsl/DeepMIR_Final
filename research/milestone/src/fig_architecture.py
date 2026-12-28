"""Research architecture diagram (schematic, not data). usage: python fig_architecture.py OUT.png"""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({"font.family": ["Microsoft JhengHei", "Arial"], "font.size": 10})
fig, ax = plt.subplots(figsize=(13, 6.2)); ax.set_xlim(0, 130); ax.set_ylim(0, 62); ax.axis("off")
INK, FROZEN, OURS, EVAL = "#173042", "#e9eef2", "#dff1ef", "#f6efe2"
def box(x, y, w, h, title, sub, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec="#8a99a6", lw=1))
    ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center", fontsize=10.5, weight="bold", color=INK)
    ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center", fontsize=8.3, color="#40596b")
def arrow(x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color="#536975", lw=1.3))
Y = 34; H = 11
box(1, Y, 13, H, "Prompt", "文字描述", FROZEN)
box(18, Y, 17, H, "ACE-Step", "固定 base + LoRA", FROZEN)
box(39, Y, 15, H, "生成音樂", "30 秒 / 首", FROZEN)
box(58, Y, 21, H, "凍結 Reward Model", "逐秒 reward $r_{1:30}$", FROZEN)
box(83, Y, 20, H, "Credit Assignment", "clip / 時間 credit", OURS)
box(107, Y, 22, H, "Diffusion RL 更新", "DDPO / NFT + 約束", OURS)
for a, b in [(14.4, 18), (35.4, 39), (54.4, 58), (79.4, 83), (103.4, 107)]:
    arrow(a, Y + H / 2, b, Y + H / 2)
ax.annotate("", xy=(26.5, Y + H + 0.6), xytext=(118, Y + H + 0.6),
            arrowprops=dict(arrowstyle="-|>", color="#126e75", lw=1.4, connectionstyle="arc3,rad=0.22"))
ax.text(72, 60, "只更新 LoRA;ACE-Step 本體與推論流程固定", ha="center", color="#126e75", fontsize=9.5)
box(30, 3, 70, 10, "評估(與訓練 reward 分開)", "Audiobox PQ/CE/CU/PC · MuQ-MuLan · CLAP ×2 · FAD · 多樣性 · 淡出 · MQAScore", EVAL)
arrow(46.5, Y - 0.6, 52, 13.6)
tags = [(78, 22.5, "R0-body:尾段 reward 換主體平均(reward → credit 之間)"), (93, 29, "A2 / A6 / A6_perm / A7 / A8:時間 credit"),
        (118, 29, "A1 DDPO vs A3 NFT"), (118, 24.5, "PDA6 / PD3A6 / M23A6:偏離約束"),
        (118, 20, "DMA6:降 lr 匹配偏離")]
for x, y, t in tags:
    ax.text(x, y, t, ha="center", va="center", fontsize=8.2, color="#7a3e00",
            bbox=dict(boxstyle="round,pad=0.25", fc="#fff6e8", ec="#e0b77a", lw=0.8))
ax.text(1, 0.2, "灰：固定不動　綠：本研究修改的位置　橙：各代方法改動之處", fontsize=8.5, color="#536975")
fig.savefig(sys.argv[1], dpi=200, bbox_inches="tight"); print("ok")
