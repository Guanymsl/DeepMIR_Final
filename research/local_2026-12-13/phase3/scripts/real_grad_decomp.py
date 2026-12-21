"""Tail concentration of real ACE-Step LoRA gradient components at three levels (init checkpoint, Codex archive
archived_match_cpu_s45, 6 groups x G=4, read-only; prints/stores no ids).
Component definitions (archive): policy gradient g = null + glob + loc[arm]; glob is the A3 (global-advantage)
part, loc[arm] = g_arm - g_A3 is the part due to the per-second local credit; blocks split every component into
seconds 0-24 (body) and 24-30 (tail) exactly (g = g_body + g_tail).
Levels:  (1) credit: local credit of the arm (L1 and L2 tail shares; tail = last 6 of 30 bins = 20 %),
         (2) output space: per-second cotangent energy sum over samples (credit x per-second flow-matching error),
         (3) parameter space: ||g_tail||^2 / (||g_body||^2 + ||g_tail||^2), plus the cross term 2<g_body, g_tail>.
Tests across the 6 groups (paired): exact sign test and exact sign-flip permutation test of the mean difference."""
import itertools, json, math
from pathlib import Path
import torch
SRC = Path(__file__).resolve().parents[2] / "codex_independent_audit/takeover_2026-12-12/archived_match_cpu_s45"
TAIL0 = 24
rows = []
for f in sorted(SRC.glob("group_*.pt")):
    g = torch.load(f, map_location="cpu", weights_only=False)
    mask = g["mask"].double()
    r = {"valid_tail_seconds_frac": float(mask[:, TAIL0:].sum() / (mask.shape[0] * (mask.shape[1] - TAIL0))),
         "valid_seconds_total": float(mask.sum())}
    for arm in ("A6", "A6_perm"):
        loc = g["weights"][arm]["local"].double() * mask
        r[f"credit_L1_{arm}"] = float(loc[:, TAIL0:].abs().sum() / loc.abs().sum())
        r[f"credit_L2_{arm}"] = float(loc[:, TAIL0:].square().sum() / loc.square().sum())
    for c in ("glob", "loc:A6", "loc:A6_perm"):
        ce = g["stats"]["cot_energy_per_second"][c]
        r[f"out_{c}"] = float(ce[:, TAIL0:].sum() / ce.sum())
        b = g["blocks"][c].double()
        eb, et, x = float(b[0].square().sum()), float(b[1].square().sum()), float(2 * (b[0] * b[1]).sum())
        r[f"par_{c}"] = et / (eb + et)
        r[f"par_tail_over_total_{c}"] = et / (eb + et + x)
        r[f"cross_frac_{c}"] = x / (eb + et)
        r[f"cos_body_tail_{c}"] = x / 2 / math.sqrt(eb * et)
    rows.append(r)
    del g
def exact_tests(d):
    n = len(d); pos = sum(x > 0 for x in d)
    p_sign = sum(math.comb(n, k) for k in range(pos, n + 1)) / 2 ** n
    obs = sum(d) / n
    null = [sum(s * x for s, x in zip(signs, d)) / n for signs in itertools.product((1, -1), repeat=n)]
    return {"n_pos": pos, "n": n, "mean_diff": obs, "p_sign_one_sided": p_sign,
            "p_signflip_one_sided": sum(v >= obs - 1e-15 for v in null) / len(null)}
med = lambda k: sorted(r[k] for r in rows)[len(rows) // 2 - 1: len(rows) // 2 + 1]
summary = {k: sum(med(k)) / 2 for k in rows[0]}
tests = {
  "param: loc A6 vs loc perm": exact_tests([r["par_loc:A6"] - r["par_loc:A6_perm"] for r in rows]),
  "output: loc A6 vs loc perm": exact_tests([r["out_loc:A6"] - r["out_loc:A6_perm"] for r in rows]),
  "credit L2: A6 vs perm": exact_tests([r["credit_L2_A6"] - r["credit_L2_A6_perm"] for r in rows]),
  "A6 param share minus output share (mapping amplification)": exact_tests([r["par_loc:A6"] - r["out_loc:A6"] for r in rows]),
  "perm param share minus output share": exact_tests([r["par_loc:A6_perm"] - r["out_loc:A6_perm"] for r in rows]),
  "A6 output share minus credit L2 share": exact_tests([r["out_loc:A6"] - r["credit_L2_A6"] for r in rows]),
}
out = {"per_group": rows, "median": summary, "tests": tests, "n_groups": len(rows), "tail_seconds": "24-30 of 30"}
(Path(__file__).resolve().parents[1] / "results/real_grad_decomp.json").write_text(json.dumps(out, indent=1))
print(json.dumps({"median": {k: round(v, 3) for k, v in summary.items()}, "tests": tests}, indent=1))
