"""Gradient-space leakage of reward-space double-centred local credit (real ACE-Step LoRA gradients, init ckpt,
Codex archive, 6 groups x G=4; read-only; stores no ids).
Archive components per sample i: glob_i = part of the policy gradient due to the clip advantage a_i (A3 credit),
loc_i = part due to the local credit (arm A6 or the permutation placebo A6_perm).  If w is unclipped,
glob_i = s * a_i * u_i and loc_i = s * sum_k lam*l_ik * h_ik with u_i = sum_k h_ik (per-second gradients h_ik).
Leakage (Prop. G1): the component of loc_i along its own clip gradient u_i acts like a clip-advantage shift
    da_i = a_i * <loc_i, glob_i> / ||glob_i||^2      (credit units; 0 iff q-weighted row mean of l_i is 0).
We report da_i, its size relative to |a_i| and to the RMS of the local credit, the leaked energy fraction
cos^2(loc_i, glob_i), the batch-level projection of g_loc on span{glob_j}, and da vs the tail mean of the credit."""
import json, math, itertools
from pathlib import Path
import torch
SRC = Path(__file__).resolve().parents[2] / "codex_independent_audit/takeover_2026-12-12/archived_match_cpu_s45"
OUT = Path(__file__).resolve().parents[1] / "results/real_leakage.json"
TAIL0 = 24
recs, grp = [], []
for f in sorted(SRC.glob("group_*.pt")):
    g = torch.load(f, map_location="cpu", weights_only=False)
    gl = g["sample"]["glob"].double()
    a = g["weights"]["A3"]["global_advantage"].double()
    mask = g["mask"].double()
    for arm in ("A6", "A6_perm"):
        lo = g["sample"][f"loc:{arm}"].double()
        loc_credit = g["weights"][arm]["local"].double() * mask
        for i in range(gl.shape[0]):
            ng = float(gl[i].square().sum())
            if ng == 0 or abs(float(a[i])) < 1e-6:
                continue
            dot = float((lo[i] * gl[i]).sum()); nl = float(lo[i].square().sum())
            da = float(a[i]) * dot / ng
            rms = float(loc_credit[i][mask[i] > 0].square().mean().sqrt())
            tail = float(loc_credit[i, TAIL0:][mask[i, TAIL0:] > 0].mean()) if mask[i, TAIL0:].sum() > 0 else float("nan")
            recs.append({"arm": arm, "a": float(a[i]), "da": da, "da_over_abs_a": da / abs(float(a[i])), "da_over_rms_local": da / rms,
                         "cos2_loc_glob": dot * dot / (ng * nl), "cos_loc_glob": dot / math.sqrt(ng * nl), "tail_mean_local": tail,
                         "rms_local": rms})
        # batch level: least-squares projection of g_loc = sum_i loc_i onto span{glob_j}
        U = gl.T  # P x G
        gloc = lo.sum(0)
        coef = torch.linalg.lstsq(U, gloc.unsqueeze(1)).solution.squeeze(1)
        proj = U @ coef
        grp.append({"arm": arm, "batch_leak_energy": float(proj.square().sum() / gloc.square().sum()),
                    "cos_gloc_gglob": float((gloc * gl.sum(0)).sum() / (gloc.norm() * gl.sum(0).norm()))})
    del g
def summ(arm):
    v = [r for r in recs if r["arm"] == arm]
    med = lambda k: sorted(r[k] for r in v)[len(v) // 2]
    mean = lambda k: sum(r[k] for r in v) / len(v)
    x = [r["tail_mean_local"] for r in v]; y = [r["da"] for r in v]
    mx, my = sum(x) / len(x), sum(y) / len(y)
    corr = sum((p - mx) * (q - my) for p, q in zip(x, y)) / math.sqrt(sum((p - mx) ** 2 for p in x) * sum((q - my) ** 2 for q in y))
    return {"n": len(v), "median_abs_da_over_abs_a": sorted(abs(r["da_over_abs_a"]) for r in v)[len(v) // 2],
            "median_abs_da_over_rms_local": sorted(abs(r["da_over_rms_local"]) for r in v)[len(v) // 2],
            "mean_cos2_loc_glob": mean("cos2_loc_glob"), "median_cos_loc_glob": med("cos_loc_glob"),
            "corr_da_vs_tail_mean_local": corr,
            "batch_leak_energy_median": sorted(r["batch_leak_energy"] for r in grp if r["arm"] == arm)[len(grp) // 4],
            "cos_gloc_gglob": [round(r["cos_gloc_gglob"], 3) for r in grp if r["arm"] == arm]}
res = {"A6": summ("A6"), "A6_perm": summ("A6_perm"), "per_sample": recs, "per_group": grp,
       "note": "init checkpoint, 6 groups x 4 samples; descriptive; random 4-dim subspace in R^5.5M would give cos^2 ~ 7e-7"}
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(res, indent=1))
for arm in ("A6", "A6_perm"):
    print(arm, json.dumps(res[arm]))
