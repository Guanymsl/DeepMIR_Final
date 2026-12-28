"""Markdown tables from the A12 Monte Carlo JSONs (results/a12_l2.json, results/a12_l2_shared.json) -> results/a12_tables.md.
Numbers are copied programmatically so nothing is hand-transcribed. SYNTHETIC bandit."""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
a = json.load(open(ROOT / "results/a12_l2.json", encoding="utf-8"))
sh = json.load(open(ROOT / "results/a12_l2_shared.json", encoding="utf-8"))
T = 30
rho = lambda l: math.sqrt(T) * ((1 - l) / T + l) / math.sqrt(1 + l * l * (T - 1))  # noqa: E731
sgd = lambda l: ((1 - l) ** 2 + 2 * l * (1 - l) + l * l * T) / ((1 - l) + l * T)  # noqa: E731
lams = sorted({float(k.split("|")[-1]) for k in a})


def g(d, k):
    v = d.get(k)
    return f"{v['ratio_to_lambda1']:.3f}" if v else "—"


def rng(d, k):
    v = d.get(k)
    if not v:
        return "—"
    ref = [x for x in v["seed_values"]]
    return f"{min(ref):.4f}–{max(ref):.4f}"


L = ["**表 L2b:獨立逐秒 bandit,平衡誤差 V(λ)/V(1)**(3 seeds × 300 重複 × 3,000 更新;合成)", "",
     "| λ | 預測 Adam 1/ρ | Adam,A = 5 | Adam,無 clip | 預測 SGD Var/Cov | SGD,A = 5 | SGD,無 clip |",
     "|---|---|---|---|---|---|---|"]
for l in lams:
    L.append(f"| {l:g} | {1 / rho(l):.3f} | {g(a, f'clip5|adam|{l}')} | {g(a, f'clip1e+09|adam|{l}')} | {sgd(l):.3f} | "
             f"{g(a, f'clip5|sgd|{l}')} | {g(a, f'clip1e+09|sgd|{l}')} |")
L += ["", "**表 L2′:K 個共用參數(正交餘弦基底),V(λ)/V(1)**(3 seeds × 200 重複 × 3,000 更新;clip A = 5;合成)", "",
      "| λ | Adam,K = 3 | Adam,K = 8 | Adam,不共用(L2b) | SGD,K = 3 | SGD,K = 8 | SGD,不共用(L2b) |",
      "|---|---|---|---|---|---|---|"]
for l in lams:
    L.append(f"| {l:g} | {g(sh, f'K3|adam|{l}')} | {g(sh, f'K8|adam|{l}')} | {g(a, f'clip5|adam|{l}')} | "
             f"{g(sh, f'K3|sgd|{l}')} | {g(sh, f'K8|sgd|{l}')} | {g(a, f'clip5|sgd|{l}')} |")
L += ["", "λ = 1 的絕對平衡誤差(各 seed 平均的範圍):"]
for k in ("clip5|adam|1.0", "clip1e+09|adam|1.0", "clip5|sgd|1.0", "clip1e+09|sgd|1.0"):
    L.append(f"- L2b {k}:{rng(a, k)}")
for k in ("K3|adam|1.0", "K8|adam|1.0", "K3|sgd|1.0", "K8|sgd|1.0"):
    L.append(f"- L2′ {k}:{rng(sh, k)}")
(ROOT / "results/a12_tables.md").write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L))
