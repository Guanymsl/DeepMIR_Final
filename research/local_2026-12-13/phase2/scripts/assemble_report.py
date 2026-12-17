"""Assemble LOCAL_PHASE2_REPORT.md from the handoff, results, math and failure log (no new numbers are introduced here).
Then build with: python scripts/build_report.py LOCAL_PHASE2_REPORT.md"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def body(name, drop_title=True, shift=0):
    t = (ROOT / name).read_text(encoding="utf-8")
    if drop_title:
        t = re.sub(r"\A# [^\n]*\n", "", t)
    if shift:
        t = re.sub(r"^(#+) ", lambda m: "#" * (len(m.group(1)) + shift) + " ", t, flags=re.M)
    return t.strip() + "\n"


FIGS = """
## 圖

> 真實音訊圖(代理指標)與合成 / Monte Carlo 圖分開標示;合成結果不代表真實音樂生成。

![[真實音訊・代理指標] 收尾轉換對 RM 的影響(驗證 fold n = 216)](fig/real_rm_conditions.png){width=92%}

![[真實音訊・代理指標] 尾段權重的取捨(驗證 fold n = 216)](fig/real_tail_weight_tradeoff.png){width=92%}

![[合成・非 ACE-Step] λ 切到 0 vs 下限 0.25](fig/synthetic_lambda_floor.png){width=100%}
"""
MC_FIG = "\n![[Monte Carlo・合成 bandit,A12] 平衡誤差與 λ](fig/mc_lambda_equilibrium.png){width=92%}\n"

parts = [
    "---\ntitle: \"Temporal DiffusionNFT — Local Research Phase II 報告\"\nsubtitle: \"2026-12-13,Claude;本機 RTX 4050 + CPU + A12 CPU(數學 Monte Carlo)\"\n---\n",
    "> 本報告只收 Phase II 的新證據。標示:[代理] 模型評分,不是真人;[離線] credit 重播,不是訓練;[合成] 小網路或 bandit,不是 ACE-Step;[日誌] 訓練日誌分析,非因果。"
    "未讀取 prompts 301–600;未修改正式 branch、credit.py、train.py、ledger 或 worker;未操作實驗室 job。\n",
    "# 一、交接摘要(給 Codex)\n",
    body("LOCAL_PHASE2_HANDOFF_TO_CODEX.md", shift=1),
    FIGS + (MC_FIG if (ROOT / "fig/mc_lambda_equilibrium.png").exists() else ""),
    "# 二、完整結果\n",
    body("LOCAL_PHASE2_RESULTS.md", shift=1),
    "# 三、數學附錄\n",
    body("math/MATH_PHASE2.md", shift=1),
    "# 四、失敗紀錄\n",
    body("FAILURE_LOG.md", shift=1),
]
text = "\n".join(parts)
text = re.sub(r"^> 狀態:進行中[^\n]*\n", "", text, flags=re.M)
# pandoc needs a blank line before a list that follows a paragraph line (ordered lists especially)
out, prev = [], ""
for line in text.split("\n"):
    is_item = bool(re.match(r"(\d+\.|-) ", line))
    prev_is_text = prev.strip() != "" and not re.match(r"\s*(\d+\.|-) |\s*\||\s*>|\s*#|\s*\$\$", prev) and not prev.startswith("  ")
    if is_item and prev_is_text:
        out.append("")
    out.append(line)
    prev = line
text = "\n".join(out)
(ROOT / "LOCAL_PHASE2_REPORT.md").write_text(text, encoding="utf-8")
print("LOCAL_PHASE2_REPORT.md", len(text.splitlines()), "lines")
