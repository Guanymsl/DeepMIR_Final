"""Figure: paired A6-A3 body/tail training reward (80-update moving average, 10 seeds) with the
body-peak range and the dev_x4 trigger range (E9)."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from common import RES

R = json.loads((RES / "all_logs_budget2560.json").read_text(encoding="utf-8"))
T = json.loads((RES / "e9_triggers.json").read_text(encoding="utf-8"))
runs = {}
for k, v in R.items():
    if v["done"] and v["n"] >= 640:
        arm = k.split("_budget2560_")[1].rsplit("_s", 1)[0]
        runs[(arm, int(k.rsplit("_s", 1)[1].split("_")[0]))] = np.array(v["r"][:640])
seeds = sorted(s for (a, s) in runs if a == "A6" and ("A3", s) in runs)
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
for ax, sl, name in ((axes[0], slice(0, 24), "body 0–24 s"), (axes[1], slice(24, 30), "tail 24–30 s")):
    for s in seeds:
        d = runs[("A6", s)][:, :, sl].mean((1, 2)) - runs[("A3", s)][:, :, sl].mean((1, 2))
        ma = np.convolve(d, np.ones(80) / 80, mode="valid")
        ax.plot(np.arange(len(ma)) + 40, ma, color="#d62728", alpha=.35, lw=1)
    ax.axhline(0, color="k", lw=.6)
    trig = [v["triggers"]["dev_x4"] for v in T["per_seed"].values()]
    pk = T["body_peak_update"]["all"]
    ax.axvspan(min(trig), max(trig), color="#1f77b4", alpha=.15, label=f"dev×4 trigger ({min(trig)}–{max(trig)})")
    ax.axvspan(min(pk), max(pk), color="#2ca02c", alpha=.12, label=f"body-advantage peak ({min(pk)}–{max(pk)})")
    ax.set_title(f"A6 − A3 training reward, {name} (10 paired seeds)", fontsize=9)
    ax.set_xlabel("update (4 samples each)")
axes[0].set_ylabel("80-update moving average")
axes[0].legend(fontsize=7, loc="lower left")
fig.tight_layout()
fig.savefig(RES / "fig" / "e9_trigger_vs_peak.png", dpi=150)
print("ok")
