"""E8: where does each arm's training reward gain come from over 640 updates (2,560 samples)?

Source: finished budget-2560 training logs (per-update 4x30 RM rewards on the policy's own training
rollouts), dumped read-only. Same seed => same prompts and same initial model (update 0 identical),
so A6-A3 and A6-A6_perm are paired per seed; the bootstrap resamples seeds.
Training-batch rewards are what the optimiser chases; they are not held-out evaluation.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import RES, write

BLK = 80
rng = np.random.default_rng(11)


def load():
    d = json.loads((RES / "all_logs_budget2560.json").read_text(encoding="utf-8"))
    runs = {}
    for k, v in d.items():
        if not v["done"] or v["n"] < 640:
            continue
        arm = k.split("_budget2560_")[1].rsplit("_s", 1)[0]
        seed = int(k.rsplit("_s", 1)[1].split("_")[0])
        runs[(arm, seed)] = np.array(v["r"][:640])  # 640 x 4 x 30
    return runs


def parts(r):
    return {"body18": r[:, :, :18].mean((1, 2)), "trans18_24": r[:, :, 18:24].mean((1, 2)),
            "body24": r[:, :, :24].mean((1, 2)), "tail6": r[:, :, 24:].mean((1, 2)), "whole": r.mean((1, 2))}


def blocks(v):
    return v.reshape(-1, BLK).mean(1)


def seed_ci(M):  # M: seeds x blocks
    bs = np.array([M[rng.integers(0, len(M), len(M))].mean(0) for _ in range(5000)])
    return {"mean": M.mean(0).round(4).tolist(), "lo": np.percentile(bs, 2.5, 0).round(4).tolist(),
            "hi": np.percentile(bs, 97.5, 0).round(4).tolist(), "pos": (M > 0).sum(0).tolist(), "n": int(len(M))}


def main():
    runs = load()
    out = {"block_updates": BLK, "runs": sorted(f"{a}_s{s}" for a, s in runs), "paired": {}, "levels": {}}
    for a, b in (("A6", "A3"), ("A6", "A6_perm"), ("A6_perm", "A3"), ("A7", "A3"), ("B1", "A3")):
        seeds = sorted(s for (arm, s) in runs if arm == a and (b, s) in runs)
        if len(seeds) < 2:
            continue
        same0 = [float(np.abs(runs[(a, s)][0] - runs[(b, s)][0]).max()) for s in seeds]
        res = {"seeds": seeds, "update0_max_abs_diff": max(same0)}
        for p in ("body18", "trans18_24", "body24", "tail6", "whole"):
            M = np.stack([blocks(parts(runs[(a, s)])[p] - parts(runs[(b, s)])[p]) for s in seeds])
            res[p] = seed_ci(M)
        # per-seed: block where A6 body advantage peaks, first negative block after the peak
        if (a, b) == ("A6", "A3"):
            M = np.stack([blocks(parts(runs[(a, s)])["body24"] - parts(runs[(b, s)])["body24"]) for s in seeds])
            res["peak_block_per_seed"] = M.argmax(1).tolist()
            res["last_block_negative_seeds"] = int((M[:, -1] < 0).sum())
        out["paired"][f"{a}-{b}"] = res
    for arm in ("A3", "A6", "A6_perm", "A7", "B1"):
        seeds = sorted(s for (x, s) in runs if x == arm)
        if not seeds:
            continue
        out["levels"][arm] = {p: seed_ci(np.stack([blocks(parts(runs[(arm, s)])[p]) for s in seeds]))
                              for p in ("body24", "tail6", "whole")}
    write(RES / "e8_trajectory.json", out)
    # figure
    x = (np.arange(640 // BLK) + .5) * BLK * 4  # samples
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    for ax, p, title in zip(axes, ("body24", "tail6", "whole"), ("body 0–24 s", "tail 24–30 s", "whole clip (R)")):
        for key, c in (("A6-A3", "#d62728"), ("A6-A6_perm", "#9467bd"), ("A6_perm-A3", "#7f7f7f")):
            v = out["paired"].get(key)
            if not v:
                continue
            m, lo, hi = map(np.array, (v[p]["mean"], v[p]["lo"], v[p]["hi"]))
            ax.plot(x, m, color=c, marker="o", ms=3, label=f"{key} (n={v[p]['n']})")
            ax.fill_between(x, lo, hi, color=c, alpha=.15)
        ax.axhline(0, color="k", lw=.5)
        ax.set_title(f"paired training-reward difference, {title}", fontsize=9)
        ax.set_xlabel("training samples")
    axes[0].set_ylabel("Δ mean RM reward (per 80 updates)")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(RES / "fig" / "e8_paired_trajectory.png", dpi=150)
    plt.close(fig)
    print(json.dumps({k: {p: v[p]["mean"] for p in ("body24", "tail6")} for k, v in out["paired"].items()}, indent=0))
    print({k: (v.get("peak_block_per_seed"), v.get("last_block_negative_seeds"), v["seeds"], v["update0_max_abs_diff"]) for k, v in out["paired"].items()})


if __name__ == "__main__":
    main()
