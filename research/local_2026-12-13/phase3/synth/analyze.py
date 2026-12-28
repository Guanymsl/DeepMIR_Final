"""Summarize synthetic runs: per env x arm (mean +- sd over seeds when available).
Metrics: true@k (k = early/mid/final), peak true and its update, AUC of true, final proxy,
proxy-true gap growth, loudness, ref_dev, tail credit fraction, saturation.
SYNTHETIC model only; not ACE-Step."""
import glob
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load(pattern):
    runs = defaultdict(list)
    for f in sorted(glob.glob(pattern)):
        d = json.loads(Path(f).read_text())
        c = d["cfg"]
        runs[(c["env"], c["arm"]["name"], c.get("updates"), c.get("bias", 1.0))].append(d["rows"])
    return runs


def at(rows, frac):
    k = round(frac * (len(rows) - 1))
    return rows[k]


def metric(rows):
    tr = [r["true"] for r in rows if "true" in r]
    n = len(tr)
    pk = max(range(n), key=lambda i: tr[i])
    return {
        "true_q1": at(rows, 0.25)["true"], "true_mid": at(rows, 0.5)["true"], "true_end": rows[-1]["true"],
        "true_peak": tr[pk], "peak_upd": rows[pk]["upd"], "auc": sum(tr) / n,
        "body_end": rows[-1]["true_body"], "tail_end": rows[-1]["true_tail"],
        "proxy_end": rows[-1]["proxy"], "gap_end": rows[-1]["proxy"] - rows[-1]["true"],
        "loud_end": rows[-1]["loud"], "loudtail_end": rows[-1]["loud_tail"], "jit_end": rows[-1]["jitter"],
        "refdev_end": rows[-1]["ref_dev"], "tailcredit": st.mean(r["tail_credit_frac"] for r in rows[1:]),
        "sat": st.mean(r["saturation"] for r in rows[1:]),
    }


def ms(xs):
    return (st.mean(xs), st.stdev(xs) if len(xs) > 1 else float("nan"))


def table(runs, keys, out):
    lines = []
    envs = sorted({k[0] for k in runs})
    for env in envs:
        lines.append(f"\n### {env}\n")
        lines.append("| arm | n | " + " | ".join(keys) + " |")
        lines.append("|---" * (len(keys) + 2) + "|")
        items = [(k, v) for k, v in runs.items() if k[0] == env]
        for (e, arm, upd, bias), rs in sorted(items, key=lambda kv: kv[0][1]):
            ms_ = [metric(r) for r in rs]
            cells = []
            for kk in keys:
                m, s = ms([x[kk] for x in ms_])
                cells.append(f"{m:.3f}" + ("" if s != s else f"±{s:.3f}"))
            lines.append(f"| {arm}{'' if bias == 1.0 else f' b{bias}'} | {len(rs)} | " + " | ".join(cells) + " |")
    Path(out).write_text("\n".join(lines), encoding="utf-8")
    return "\n".join(lines)


def plot(runs, arms, out, metric_name="true"):
    envs = sorted({k[0] for k in runs})
    fig, axes = plt.subplots(2, len(envs), figsize=(4 * len(envs), 6.4), squeeze=False)
    colors = ["#2a6fdb", "#e0692b", "#2f9e5a", "#b8447a", "#7a5bd1", "#8a8a8a", "#c9a227", "#1f9fb5"]
    for j, env in enumerate(envs):
        for ci, arm in enumerate(arms):
            rs = [v for k, v in runs.items() if k[0] == env and k[1] == arm]
            if not rs:
                continue
            rs = rs[0]
            xs = [r["upd"] for r in rs[0]]
            for row, mname in enumerate(["true", "proxy"]):
                ys = [st.mean(run[i][mname] for run in rs) for i in range(len(xs))]
                axes[row][j].plot(xs, ys, lw=2, color=colors[ci % len(colors)], label=arm)
        axes[0][j].set_title(f"{env}: true quality (synthetic)")
        axes[1][j].set_title(f"{env}: proxy reward")
        for row in range(2):
            axes[row][j].grid(alpha=0.25)
            axes[row][j].set_xlabel("update")
    axes[0][0].legend(fontsize=7, frameon=False)
    fig.suptitle("SYNTHETIC flow-matching testbed (not ACE-Step)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=130)


if __name__ == "__main__":
    pat, out_md = sys.argv[1], sys.argv[2]
    runs = load(pat)
    keys = ["true_q1", "true_mid", "true_peak", "peak_upd", "true_end", "proxy_end", "gap_end", "loud_end",
            "refdev_end", "tailcredit", "sat"]
    print(table(runs, keys, out_md))
    if len(sys.argv) > 3:
        plot(runs, sys.argv[4].split(","), sys.argv[3])
