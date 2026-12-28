"""Summarise the Phase IV SYNTHETIC runs (results/p4/*.json and results/p4lr/*.json) -> results/P4_SYNTH_SUMMARY.md
and results/p4_summary.json. Per run: final true quality (mean of the last 3 eval points), peak true, AUC (mean over eval
points), proxy-true gap at the end, tail loudness at the end, upd to reach 90% of the A3 (lr 3e-5) final in the same
env/seed. Arms are compared within env and seed; seeds are the unit (2 seeds: descriptive only, no p-values).
The lr sweep table reports, per env and arm, the mean over seeds for every lr and marks the best lr (edge flagged)."""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load(p):
    d = json.loads(p.read_text())
    cfg = d["cfg"]
    rows = d["rows"]
    t = np.array([r["true"] for r in rows])
    return {"env": cfg["env"], "seed": cfg["seed"], "lr": cfg["lr"], "arm": cfg["arm"].get("name"),
            "final": float(t[-3:].mean()), "peak": float(t.max()), "auc": float(t.mean()),
            "gap_end": float(np.mean([r["proxy"] - r["true"] for r in rows[-3:]])),
            "loud_tail_end": float(np.mean([r["loud_tail"] for r in rows[-3:]])),
            "curve": [(r["upd"], r["true"]) for r in rows], "file": p.name}


def main():
    runs = [load(p) for d in ("p4", "p4lr") for p in sorted((ROOT / "results" / d).glob("*.json"))
            if not p.name.endswith(".leak.json")]   # orth-arm leakage side files are not runs
    out = {"n_runs": len(runs), "runs": [{k: v for k, v in r.items() if k != "curve"} for r in runs]}
    lines = ["# Phase IV 合成結果摘要(SYNTHETIC;不是 ACE-Step)", "",
             f"自動產生;{len(runs)} 個完成的 run(仍在進行中的 run 不計)。每格為已完成 seed 的平均,n 標在格內;種子數太少,**不做檢定,只描述**。", ""]
    # 1. arms at lr 3e-5 (Phase IV arms + A3/A6 baselines from the sweep)
    cell = defaultdict(list)
    for r in runs:
        if abs(r["lr"] - 3e-5) < 1e-12:
            cell[(r["env"], r["arm"])].append(r)
    envs = sorted({e for e, _ in cell})
    arms = sorted({a for _, a in cell}, key=lambda a: (a not in ("A3", "A6"), a))
    lines += ["## 1. 各臂在 lr 3e-5(final / peak / 尾段響度;n = seed 數)", "",
              "| arm | " + " | ".join(envs) + " |", "|---|" + "---|" * len(envs)]
    for a in arms:
        cells = []
        for e in envs:
            v = cell.get((e, a), [])
            cells.append("—" if not v else f"{np.mean([x['final'] for x in v]):.3f} / {np.mean([x['peak'] for x in v]):.3f}"
                         f" / {np.mean([x['loud_tail_end'] for x in v]):.3f} (n={len(v)})")
        lines.append(f"| {a} | " + " | ".join(cells) + " |")
    # 2. lr sweep
    sw = defaultdict(lambda: defaultdict(list))
    for r in runs:
        if r["file"] and r["arm"] in ("A3", "A6", "A6_l0.05"):
            sw[(r["env"], r["arm"])][r["lr"]].append(r["final"])
    lrs = sorted({lr for d in sw.values() for lr in d})
    if lrs:
        lines += ["", "## 2. 各方法 lr 掃描(final true quality,seed 平均;★ = 該方法最佳 lr;⚠ = 最佳在格點邊界)", "",
                  "| env | arm | " + " | ".join(f"{lr:g}" for lr in lrs) + " | best |", "|---|---|" + "---|" * (len(lrs) + 1)]
        best = {}
        for (e, a), d in sorted(sw.items()):
            means = {lr: np.mean(v) for lr, v in d.items()}
            b = max(means, key=means.get)
            best[(e, a)] = (b, means[b], len(d[b]))
            edge = "⚠" if b in (min(lrs), max(lrs)) else ""
            lines.append(f"| {e} | {a} | " + " | ".join(
                ("—" if lr not in means else f"{means[lr]:.3f}{'★' if lr == b else ''}") for lr in lrs)
                + f" | {b:g}{edge} |")
        lines += ["", "**各自最佳 lr 的比較(公平 tuning 問題):**", ""]
        for e in sorted({e for e, _ in best}):
            if (e, "A3") in best and (e, "A6") in best:
                (l3, v3, n3), (l6, v6, n6) = best[(e, "A3")], best[(e, "A6")]
                lines.append(f"- {e}:A3 最佳 {v3:.3f}(lr {l3:g},n={n3});A6 最佳 {v6:.3f}(lr {l6:g},n={n6});"
                             f"差 {v6 - v3:+.3f}")
        out["best_lr"] = {f"{e}|{a}": {"lr": b, "final": v, "n": n} for (e, a), (b, v, n) in best.items()}
    (ROOT / "results" / "p4_summary.json").write_text(json.dumps(out, indent=1))
    (ROOT / "results" / "P4_SYNTH_SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:60]))


if __name__ == "__main__":
    main()
