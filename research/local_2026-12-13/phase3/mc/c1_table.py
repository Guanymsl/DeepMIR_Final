"""Summarise c1_clip.json into c1_table.md."""
import json

from common import RES

d = json.load(open(RES / "c1_clip.json", encoding="utf-8"))
L = ["| 噪音 | 異質尾段 | 非線性 | split | 尺度 | λ | κ̂ (投影) | 2Φ(L/sd)−1 | P(\\|c\\|<L) | 夾角° ± SE | p(平行) | p(逐 bin Stein) | 與逐 bin 預測夾角° |",
     "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
for r in d["part_b"]:
    L.append(f"| {r['noise']} | {int(r['hetero'])} | {int(r['nonlinear'])} | {int(r['split'])} | {r['scale']} | {r['lam']} | "
             f"{r['kappa_hat']:.4f} | {r['kappa_stein_2Phi']:.4f} | {r['P_inside']:.4f} | {r['angle_deg']:.3f} ± {r['angle_se_jk']:.3f} | "
             f"{r['p_parallel']:.2g} | {r['p_perbin']:.2g} | {r['angle_clip_vs_perbin_stein_deg']:.3f} |")
if "null_no_clip" in d:
    r = d["null_no_clip"]
    L.append(f"| t3 (null, L=1e6) | 0 | 0 | 0 | {r['scale']} | {r['lam']} | {r['kappa_hat']:.6f} | {r['kappa_stein_2Phi']:.4f} | "
             f"{r['P_inside']:.4f} | {r['angle_deg']:.4f} | {r['p_parallel']:.2g} | — | — |")
A = ["", "Part A(雙變量 Stein,N=4e6):", "| sd_X | ρ | 類型 | E[clip(X)Y] ± SE | P(\\|X\\|<L)·Cov | z | E[clip(X)(Y−EY)] |", "|---|---|---|---|---|---|---|"]
for r in d["part_a"]:
    A.append(f"| {r['sd_x']} | {r['rho']} | {r['kind']} | {r['lhs']:.5f} ± {r['lhs_se']:.5f} | {r['rhs_Pinside_cov']:.5f} | {r['z']:.1f} | {r['lhs_centeredY']:.5f} |")
open(RES / "c1_table.md", "w", encoding="utf-8").write("\n".join(L + A) + "\n")
print(len(L), "rows")
