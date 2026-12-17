"""Offline A8 analysis on the reward matrices logged by finished runs (CPU only, no training).

For every logged update it replays, with the run's own config and tnft.credit:
  own   - the credit the run actually trained on (its method / mapping / placebo seed),
  A6    - double-centred credit with clip, the counterfactual on the same rewards,
  A8    - double-centred credit with the joint projection (mapping="joint").
Credit is c = (w - 1/2) * 2 * adv_clip. Reported per update and per 160-update block:
saturation, row / column residuals of the constraints after clipping, the common credit
cbar_k = mean_i c_ik per second, and the A6-vs-A8 differences. The replay is checked against
the logged global advantage and saturation ratio.

Input: --results DIR (run folders with train_log.jsonl + manifest.json) or --bundle FILE (a gzip
JSON {run: {"manifest":..., "rows": [...]}} with the same fields). Output: --json summary and
a8_*.png figures in --figures.
"""
import argparse
import gzip
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tnft.credit import credit_weights, frame_mass

BLOCK = 160
FAMILIES = {  # report label: run-name prefix
    "formal A3": "formal_A3_", "formal A5": "formal_A5_", "formal A6": "formal_A6_",
    "formal A7": "formal_A7_", "formal B1": "formal_B1_",
    "2560 A3": "weekend_budget2560_A3_", "2560 A7": "weekend_budget2560_A7_",
    "2560 B1": "weekend_budget2560_B1_", "2560 A6": "monday_budget2560_A6_",
    "2560 A5": "monday_budget2560_A5_",
}
DEFAULT_RUNS = ([f"formal_{a}_s{s}_lane{l}" for a in ("A3", "A5", "A6", "A7", "B1")
                 for s, l in ((42, 0), (43, 1), (44, 2))]
                + [f"weekend_budget2560_{a}_s{s}_lane{l}" for a in ("A3", "A7", "B1")
                   for s, l in ((42, 0), (43, 1), (44, 2))]
                + [f"monday_budget2560_A6_s{s}_lane{l}" for s, l in ((42, 0), (43, 1), (44, 2))]
                + ["monday_budget2560_A5_s42_lane0"])


def seed_for(*items):  # same as scripts/train.py
    return int(hashlib.sha256(':'.join(map(str, items)).encode()).hexdigest()[:8], 16) % (2**31 - 1)


def load(args):
    if args.bundle:
        data = json.loads(gzip.open(args.bundle).read())
        return {k: v for k, v in data.items() if v is not None}
    data = {}
    for run in args.runs or DEFAULT_RUNS:
        folder = Path(args.results) / run
        if not (folder / "train_log.jsonl").is_file():
            continue
        rows = [json.loads(line) for line in (folder / "train_log.jsonl").open()]
        data[run] = {"manifest": json.loads((folder / "manifest.json").read_text()), "rows": rows}
    return data


def replay(run, record):
    cfg = record["manifest"]["config"]
    L, lam, method, placebo = cfg["adv_clip"], cfg["lambda_local"], cfg["method"], cfg["placebo"]
    method = {"ddpo": "standard", "local_ddpo": "double_centered"}.get(method, method)
    mapping = cfg.get("mapping", "projection" if method == "global_preserving" else "clip")
    out = {k: [] for k in ("update", "own_sat", "a6_presat", "a6_row", "a6_col", "own_row", "own_col",
                           "a8_changed", "a8_mean_abs", "a8_max_abs", "a8_iterations", "a8_fallback",
                           "a8_ms", "replay_adv_err", "replay_sat_err")}
    own_cbar, a6_cbar, a8_cbar, a5_cbar = [], [], [], []
    for row in record["rows"]:
        r = torch.tensor(row["r"], dtype=torch.float32)
        if r.shape != (cfg["group_size"], 30):
            continue
        frames = row["latent_shape"][1]
        mass = frame_mass(30, frames, duration=cfg["duration"],
                          bin_seconds=cfg["credit_resolution_seconds"]).expand_as(r)
        kw = dict(strength=lam, adv_clip=L)
        w, s = credit_weights(r, None, mass, method=method, mapping=mapping, placebo=placebo,
                              seed=seed_for(cfg["seed"], row["update"] - 1, "placebo"), **kw)
        w6, s6 = credit_weights(r, None, mass, method="double_centered", mapping="clip", **kw)
        t0 = time.perf_counter()
        w8, s8 = credit_weights(r, None, mass, method="double_centered", mapping="joint", **kw)
        ms = 1e3 * (time.perf_counter() - t0)
        w5, _ = credit_weights(r, None, mass, method="clip_centered", mapping="clip", **kw)
        c, c6, c8, c5 = ((x.double() - .5) * 2 * L for x in (w, w6, w8, w5))
        q, a = s["q"].double(), s["global_advantage"].double()
        d = (c8 - c6).abs()
        out["update"].append(row["update"])
        out["own_sat"].append(float(s["saturation_ratio"]))
        out["a6_presat"].append(float(s8["joint_presaturation"]))
        out["a6_row"].append(float(s8["joint_clip_row_violation"]))
        out["a6_col"].append(float(s8["joint_clip_column_violation"]))
        out["own_row"].append(float(((q * c).sum(-1) - a).abs().max()))
        out["own_col"].append(float(c.sum(0).abs().max()))
        out["a8_changed"].append(float((d > 1e-6).double().mean()))
        out["a8_mean_abs"].append(float(d.mean()))
        out["a8_max_abs"].append(float(d.max()))
        out["a8_iterations"].append(int(s8["joint_iterations"]))
        out["a8_fallback"].append(bool(s8["joint_fallback"]))
        out["a8_ms"].append(ms)
        if row.get("global_advantage") is not None:
            out["replay_adv_err"].append(float((s["global_advantage"].double()
                                                - torch.tensor(row["global_advantage"])).abs().max()))
        if row.get("saturation_ratio") is not None:
            out["replay_sat_err"].append(abs(float(s["saturation_ratio"]) - row["saturation_ratio"]))
        own_cbar.append(c.mean(0).tolist())
        a6_cbar.append(c6.mean(0).tolist())
        a8_cbar.append(c8.mean(0).tolist())
        a5_cbar.append(c5.mean(0).tolist())
    out.update(own_cbar=own_cbar, a6_cbar=a6_cbar, a8_cbar=a8_cbar, a5_cbar=a5_cbar,
               method=method, mapping=mapping, placebo=placebo)
    return out


def blocks(values, updates):
    values, updates = np.asarray(values, dtype=float), np.asarray(updates)
    index = (updates - 1) // BLOCK
    return [values[index == b].mean(0).tolist() for b in range(int(index.max()) + 1)]


def summarise(per_run):
    summary = {}
    for run, x in per_run.items():
        u = x["update"]
        entry = {"updates": len(u), "method": x["method"], "mapping": x["mapping"], "placebo": x["placebo"]}
        for key in ("own_sat", "a6_presat", "a6_row", "a6_col", "own_row", "own_col", "a8_changed",
                    "a8_mean_abs", "a8_max_abs", "a8_iterations", "a8_ms"):
            entry[key] = float(np.mean(x[key]))
            entry[key + "_blocks"] = blocks(x[key], u)
        entry["a8_iterations_max"] = int(max(x["a8_iterations"]))
        entry["a8_ms_max"] = float(max(x["a8_ms"]))
        entry["a8_fallbacks"] = int(sum(x["a8_fallback"]))
        entry["updates_with_saturation"] = float(np.mean(np.asarray(x["a6_presat"]) > 0))
        for key in ("own_cbar", "a6_cbar", "a8_cbar", "a5_cbar"):
            entry[key + "_blocks"] = blocks(x[key], u)
            entry[key + "_min_k_blocks"] = [float(min(v)) for v in entry[key + "_blocks"]]
            entry[key + "_last_k_blocks"] = [float(v[-1]) for v in entry[key + "_blocks"]]
        entry["replay_adv_err_max"] = float(max(x["replay_adv_err"], default=float("nan")))
        entry["replay_sat_err_max"] = float(max(x["replay_sat_err"], default=float("nan")))
        summary[run] = entry
    families = {}
    for label, prefix in FAMILIES.items():
        runs = [r for r in summary if r.startswith(prefix)]
        if runs:
            families[label] = runs
    return summary, families


def figures(summary, families, folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    folder.mkdir(parents=True, exist_ok=True)
    # Categorical slots in fixed order, one per arm (dataviz reference palette, light mode).
    arm_color = {"A3": "#257de0", "A5": "#f47230", "A6": "#00b894", "A7": "#f2a600",
                 "B1": "#ee7fac", "A8": "#008a17"}
    block_ramp = ["#9dc8f7", "#519ced", "#2370cd", "#0e3d7e"]  # sequential blue, block 1..4
    ink, ink2, grid = "#191919", "#666666", "#e6e6e6"
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": ink2, "axes.labelcolor": ink,
                         "xtick.color": ink2, "ytick.color": ink2, "axes.grid": True,
                         "grid.color": grid, "grid.linewidth": .6, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False})

    def family_blocks(label, key):
        runs = families[label]
        n = min(len(summary[r][key + "_blocks"]) for r in runs)
        arr = np.array([summary[r][key + "_blocks"][:n] for r in runs])
        return arr  # [seeds, blocks(, T)]

    long = [f for f in ("2560 A3", "2560 A5", "2560 A6", "2560 A7", "2560 B1") if f in families]
    formal = [f for f in ("formal A3", "formal A5", "formal A6", "formal A7", "formal B1") if f in families]

    # 1. Saturation of the A6 counterfactual per block, and of the arm's own credit.
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
    for ax, key, title in ((axes[0], "a6_presat", "A6 credit on these rewards: |c~| > 5"),
                           (axes[1], "own_sat", "Credit the run trained on: at the bound")):
        for label in long:
            arm = label.split()[1]
            arr = 100 * family_blocks(label, key)
            x = np.arange(1, arr.shape[1] + 1)
            for seed in arr:
                ax.plot(x, seed, color=arm_color[arm], lw=.8, alpha=.35)
            ax.plot(x, arr.mean(0), color=arm_color[arm], lw=2, marker="o", ms=4,
                    label=f"{arm} 2560 (n={arr.shape[0]})")
        ax.set_title(title, color=ink, fontsize=9)
        ax.set_xlabel("160-update block")
        ax.set_xticks(range(1, 5))
    axes[0].set_ylabel("entries saturated (%)")
    axes[0].legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(folder / "a8_saturation.png", dpi=180)
    plt.close(fig)

    # 2. Constraint residuals after clipping (A6 counterfactual) vs the arm's own credit; A8 is 0.
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
    for ax, key, title in ((axes[0], "a6_col", "A6 + clip: max_k |sum_i c_ik| (A8: 0)"),
                           (axes[1], "own_col", "Own credit: max_k |sum_i c_ik|")):
        for label in long:
            arm = label.split()[1]
            arr = family_blocks(label, key)
            x = np.arange(1, arr.shape[1] + 1)
            ax.plot(x, arr.mean(0), color=arm_color[arm], lw=2, marker="o", ms=4, label=f"{arm} 2560")
        ax.set_title(title, color=ink, fontsize=9)
        ax.set_xlabel("160-update block")
        ax.set_xticks(range(1, 5))
    axes[0].set_ylabel("per-update max column sum (mean)")
    axes[0].legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(folder / "a8_residuals.png", dpi=180)
    plt.close(fig)

    # 3. Common credit cbar_k of the credit each 2560 run trained on, per block.
    panels = long
    fig, axes = plt.subplots(1, len(panels), figsize=(2.3 * len(panels), 3.0), sharey=True)
    for ax, label in zip(np.atleast_1d(axes), panels):
        arr = family_blocks(label, "own_cbar").mean(0)  # [blocks, T]
        for b, profile in enumerate(arr):
            ax.plot(np.arange(1, 31), profile, color=block_ramp[b], lw=1.6, label=f"block {b + 1}")
        ax.axhline(0, color=ink2, lw=.8)
        ax.set_title(f"{label} (own credit)", color=ink, fontsize=9)
        ax.set_xlabel("second k")
    np.atleast_1d(axes)[0].set_ylabel("cbar_k = mean_i c_ik")
    np.atleast_1d(axes)[-1].legend(loc="lower left", fontsize=7)
    fig.tight_layout()
    fig.savefig(folder / "a8_common_credit.png", dpi=180)
    plt.close(fig)

    # 4. A8 vs A6 + clip on the same rewards: fraction of entries changed and mean |difference|.
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    for ax, key, title, scale in ((axes[0], "a8_changed", "entries changed by A8 (%)", 100),
                                  (axes[1], "a8_mean_abs", "mean |c(A8) - c(A6 + clip)|", 1)):
        for label in long:
            arm = label.split()[1]
            arr = scale * family_blocks(label, key)
            x = np.arange(1, arr.shape[1] + 1)
            ax.plot(x, arr.mean(0), color=arm_color[arm], lw=2, marker="o", ms=4, label=f"rewards of {arm} 2560")
        ax.set_title(title, color=ink, fontsize=9)
        ax.set_xlabel("160-update block")
        ax.set_xticks(range(1, 5))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=8)
    fig.tight_layout(rect=(0, .08, 1, 1))
    fig.savefig(folder / "a8_a6_vs_a8.png", dpi=180)
    plt.close(fig)

    # 5. Formal (640-sample) runs: cbar_k of A5/A6/A7/B1 own credit and the A8 counterfactual.
    if formal:
        fig, ax = plt.subplots(figsize=(5.2, 3.2))
        for label in formal:
            arm = label.split()[1]
            if arm == "A3":
                continue  # a 1^T has cbar_k = mean_i a_i = 0 exactly
            arr = family_blocks(label, "own_cbar").mean(0)[0]
            ax.plot(np.arange(1, 31), arr, color=arm_color[arm], lw=1.8, label=f"{arm} own")
        a8 = np.mean([family_blocks(label, "a8_cbar").mean(0)[0] for label in formal], 0)
        ax.plot(np.arange(1, 31), a8, color=arm_color["A8"], lw=1.8, ls="--", label="A8 (all rewards)")
        ax.axhline(0, color=ink2, lw=.8)
        ax.set_xlabel("second k")
        ax.set_ylabel("cbar_k, mean over 160 updates x 3 seeds")
        ax.set_title("Formal runs (640 samples): common credit per second", color=ink, fontsize=9)
        ax.legend(fontsize=8, loc="lower left")
        fig.tight_layout()
        fig.savefig(folder / "a8_common_credit_formal.png", dpi=180)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results")
    parser.add_argument("--bundle")
    parser.add_argument("--runs", nargs="*")
    parser.add_argument("--json", required=True)
    parser.add_argument("--figures")
    args = parser.parse_args()
    data = load(args)
    per_run = {}
    for run, record in data.items():
        per_run[run] = replay(run, record)
        print(run, len(per_run[run]["update"]), "updates", flush=True)
    summary, families = summarise(per_run)
    Path(args.json).write_text(json.dumps({"families": families, "runs": summary}, indent=1))
    if args.figures:
        figures(summary, families, Path(args.figures))


if __name__ == "__main__":
    main()
