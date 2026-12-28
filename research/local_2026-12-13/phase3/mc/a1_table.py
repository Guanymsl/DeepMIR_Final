"""Summarise a1_adam.json: excess tail drift (beta=1 minus beta=0 null) per optimiser and lambda."""
import json
import math

from common import RES

d = json.load(open(RES / "a1_adam.json", encoding="utf-8"))
pb = d["part_b"]
lines = ["| 情境 | mode | step | opt | λ | ΔQ ± SE | 尾段漂移 β=1 | 尾段漂移 β=0(null) | 超額 ± SE | 超額 / 超額(λ=0) | projB/projQ | ‖θ‖ |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
summary = {}
for variant in ("distributed", "local"):
    for mode in ("vendored", "clean"):
        k1, k0 = f"{variant}_beta1.0_{mode}", f"{variant}_beta0.0_{mode}"
        if k1 not in pb or k0 not in pb:
            continue
        for step in sorted(pb[k1]["traj"], key=int):
            if int(step) not in (250, 1500):
                continue
            r1, r0 = pb[k1]["traj"][step], pb[k0]["traj"][step]
            base = {}
            for a, b in zip(r1, r0):
                assert a["opt"] == b["opt"] and a["lam"] == b["lam"]
                ex = a["dTail"] - b["dTail"]
                se = math.hypot(a["dTail_se"], b["dTail_se"])
                if a["lam"] == 0.0:
                    base[a["opt"]] = ex
                rel = ex / base[a["opt"]]
                summary[f"{variant}_{mode}_{step}_{a['opt']}_{a['lam']}"] = {"excess": ex, "se": se, "rel_to_lam0": rel,
                                                                            "dQ": a["dQ"], "projB_over_projQ": a["proj_bias"] / a["proj_Q"]}
                lines.append(f"| {variant} | {mode} | {step} | {a['opt']} | {a['lam']:.2f} | {a['dQ']:.4f} ± {a['dQ_se']:.4f} | "
                             f"{a['dTail']:.4f} | {b['dTail']:.4f} | {ex:.4f} ± {se:.4f} | {rel:.2f} | "
                             f"{a['proj_bias'] / a['proj_Q']:.3f} | {a['theta_norm']:.3f} |")
part_a = ["", "| SNR m/σ | Adam 平均步長/lr ± SE | m/√(m²+σ²) |", "|---|---|---|"]
for r in d["part_a"]:
    part_a.append(f"| {r['snr']} | {r['mean_step_over_lr']:.5f} ± {r['se']:.5f} | {r['pred_m_over_sqrt_m2_s2']:.5f} |")
open(RES / "a1_table.md", "w", encoding="utf-8").write("\n".join(lines + part_a) + "\n")
json.dump(summary, open(RES / "a1_summary.json", "w", encoding="utf-8"), indent=1)
print(len(lines), "rows")
