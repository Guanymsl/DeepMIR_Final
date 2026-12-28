"""Over-optimisation by synthetic RM type (SYNTHETIC; Phase III + Phase IV toy runs, not ACE-Step).
Envs: E0 unbiased i.i.d. noise; E1 fixed random-CNN error (content-dependent, temporally correlated); E2 learned RM
(natural extrapolation error); E3 tail-local energy bias.  All runs: N = 1500 updates, lr 3e-5, eval every 50.
Per run: start/end/peak true quality, end proxy, proxy-true gap, tail-loudness change, tail gap (proxy_tail -
true_tail), and the Goodhart efficiency (true_end - true_0)/(proxy_end - proxy_0).  Seeds are the unit (1-2 seeds:
descriptive only).  usage: python synth_overopt.py OUT_PREFIX PHASE3_RESULTS PHASE4_RESULTS"""
import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

out, p3, p4 = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
runs = []
for d in [p3 / "screen1", p3 / "screen2", p3 / "screen3", p4 / "p4"]:
    for f in sorted(d.glob("*.json")):
        if f.name.endswith(".leak.json"):
            continue
        j = json.loads(f.read_text())
        c = j.get("cfg", {})
        if c.get("updates") != 1500 or abs(c.get("lr", 0) - 3e-5) > 1e-12 or len(j.get("rows", [])) < 31:
            continue
        name = c["arm"]["name"] if isinstance(c["arm"], dict) else str(c["arm"])
        bias = c.get("bias")
        env = c["env"] if bias is None or float(bias) == 1.0 else f'{c["env"]}_bias{float(bias):g}'
        runs.append((env, name, c["seed"], j["rows"], d.name))
cells = defaultdict(list)
for env, arm, seed, rows, src in runs:
    r0, rT = rows[0], rows[-1]
    true = np.array([r["true"] for r in rows])
    m = {"true_end": float(true[-3:].mean()), "true_peak": float(true.max()), "drop": float(true.max() - true[-3:].mean()),
         "proxy_end": rT["proxy"], "gap_end": rT["proxy"] - rT["true"],
         "tail_gap_end": rT["proxy_tail"] - rT["true_tail"], "loud_tail_change": rT["loud_tail"] - r0["loud_tail"],
         "goodhart_eff": (rT["true"] - r0["true"]) / (rT["proxy"] - r0["proxy"]) if rT["proxy"] != r0["proxy"] else float("nan"),
         "curve": [(r["proxy"], r["true"]) for r in rows]}
    cells[(env, arm)].append((seed, src, m))
keys = ["true_end", "drop", "gap_end", "tail_gap_end", "loud_tail_change", "goodhart_eff"]
summary = {}
for (env, arm), v in sorted(cells.items()):
    seeds = sorted({s for s, _, _ in v})
    best = {}
    for s, src, m in v:            # one record per seed (prefer the latest phase if duplicated)
        best[s] = m
    ms = list(best.values())
    summary[f"{env}:{arm}"] = {"n_seeds": len(ms), **{k: float(np.mean([m[k] for m in ms])) for k in keys}}
json.dump({"scope": "SYNTHETIC toy environments (Phase III/IV); not ACE-Step; 1-2 seeds, descriptive", "cells": summary},
          open(f"{out}.json", "w"), indent=1)
envs = ["E0", "E1", "E2", "E3_bias0", "E3", "E3_bias2"]
arms = sorted({a for _, a in cells}, key=lambda a: (not a.startswith("A3"), not a.startswith("A6"), a))
lines = ["# 合成 RM 類型下的過度最佳化(SYNTHETIC;玩具環境，不是 ACE-Step)", "",
         "每格:true_end / gap_end(proxy − true)/ 尾段 gap(proxy_tail − true_tail)/ Goodhart 效率 Δtrue/Δproxy;"
         "n = seed 數(1–2,只描述)。E0 無偏 i.i.d.;E1 隨機 CNN 誤差(時間相關);E2 學到的 RM;E3 尾段局部能量偏差。", "",
         "| arm | " + " | ".join(envs) + " |", "|---|" + "---|" * len(envs)]
for a in arms:
    row = []
    for e in envs:
        s = summary.get(f"{e}:{a}")
        row.append("—" if s is None else "%.3f / %+.3f / %+.3f / %.2f (n=%d)" % (
            s["true_end"], s["gap_end"], s["tail_gap_end"], s["goodhart_eff"], s["n_seeds"]))
    lines.append(f"| {a} | " + " | ".join(row) + " |")
Path(f"{out}.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
# figure: proxy vs true trajectories, A3 vs A6 (seed 0), one panel per env
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 6, figsize=(19, 3.6), sharey=True)
    for ax, e in zip(axs, envs):
        for a, col in (("A3", "#2a6fdb"), ("A6", "#d9480f")):
            v = cells.get((e, a))
            if not v:
                continue
            m = sorted(v, key=lambda t: t[0])[0][2]
            x, y = zip(*m["curve"])
            ax.plot(x, y, color=col, lw=2, label=a)
        lo = min(min(min(p) for p in m["curve"]) for _ in [0])
        ax.plot([0.4, 1.3], [0.4, 1.3], color="#999999", lw=1, ls="--", label="proxy = true")
        ax.set_title(f"{e} (SYNTHETIC)", fontsize=10)
        ax.set_xlabel("proxy score")
        ax.grid(alpha=.3, lw=.5)
    axs[0].set_ylabel("true quality")
    axs[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Toy-model training trajectories, seed 0 (SYNTHETIC; not ACE-Step)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out.parent.parent / "fig" / "synth_overopt_trajectories.png", dpi=130)
except Exception as exc:
    print("figure skipped:", exc)
print(len(runs), "runs;", len(summary), "cells")
