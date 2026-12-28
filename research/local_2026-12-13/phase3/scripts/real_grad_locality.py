"""Real ACE-Step LoRA gradients (Codex archived matched diagnostic, read-only):
checkpoint 'init' of seed 45 (LoRA B = 0, old = reference = current), 6 groups x G=4, per-sample
components g = null + glob + loc[arm] over 5.5M LoRA params, plus body (0-24 s) / tail (24-30 s) blocks.
Computes (Props. K1/K3/A2):
  leverage  Lambda_g = ||sum_i loc_i|| / ||sum_i glob_i|| per group (late A6-2560 checkpoint: 0.075)
  cross-fit locality ratio  L-1 = sum_{j!=k} <loc_j, glob_k> / sum_{j!=k} <glob_j, glob_k>
  cross-fit cosines between group-mean directions (independent groups only, no self-pairs)
  tail share of gradient energy by component from the block split; A6_perm as placebo.
Prints aggregates only (no ids)."""
import json
import sys
from itertools import permutations
from pathlib import Path

import torch

SRC = Path(__file__).resolve().parents[2] / "codex_independent_audit/takeover_2026-12-12/archived_match_cpu_s45"
OUT = Path(__file__).resolve().parents[1] / "results/real_grad_locality.json"


def main():
    comps = ["glob", "loc:A6", "loc:A6_perm", "null"]
    S = {c: [] for c in comps}
    blk = {c: [] for c in ["glob", "loc:A6", "loc:A6_perm"]}
    per = []
    files = sorted(SRC.glob("group_*.pt"))
    for f in files:
        g = torch.load(f, map_location="cpu", weights_only=False)
        sm = {c: g["sample"][c].double().sum(0) for c in comps}
        for c in comps:
            S[c].append(sm[c])
        for c in blk:
            blk[c].append(g["blocks"][c].double())
        b = {c: g["blocks"][c].double() for c in blk}
        per.append({
            "leverage_A6": float(sm["loc:A6"].norm() / sm["glob"].norm()),
            "leverage_A6_perm": float(sm["loc:A6_perm"].norm() / sm["glob"].norm()),
            "null_over_glob": float(sm["null"].norm() / sm["glob"].norm()),
            "cos_loc_glob_A6": float(torch.nn.functional.cosine_similarity(sm["loc:A6"], sm["glob"], dim=0)),
            "tail_energy_share": {c: float(b[c][1].square().sum() / (b[c][0].square().sum() + b[c][1].square().sum())) for c in blk},
            "block_sum_check": {c: float((b[c].sum(0) - sm[c]).norm() / sm[c].norm()) for c in blk},
            "credit_tail_abs_share_A6": float(g["weights"]["A6"]["local"].abs()[:, 24:].sum() / g["weights"]["A6"]["local"].abs().sum()),
            "saturation_A6": float(g["weights"]["A6"]["saturation"]),
        })
        del g
    n = len(files)

    def cross(a, b):
        return sum(float(S[a][j] @ S[b][k]) for j, k in permutations(range(n), 2))

    res = {"n_groups": n, "checkpoint": "init (LoRA B=0, old=ref=current), seed 45", "per_group": per}
    gg = cross("glob", "glob")
    for arm in ("loc:A6", "loc:A6_perm"):
        lg, ll = cross(arm, "glob"), cross(arm, arm)
        res[arm] = {"crossfit_L_minus_1": lg / gg, "crossfit_signal_glob": gg / (n * (n - 1)),
                    "crossfit_signal_loc": ll / (n * (n - 1)),
                    "crossfit_cos": lg / (abs(ll) * abs(gg)) ** 0.5 * (1 if ll > 0 else float("nan"))}
    # tail-block share of the cross-fit (signal) energy: <tail_j, tail_k> over all blocks
    for c in blk:
        tt = sum(float(blk[c][j][1] @ blk[c][k][1]) for j, k in permutations(range(n), 2))
        bb = sum(float(blk[c][j][0] @ blk[c][k][0]) for j, k in permutations(range(n), 2))
        res.setdefault("crossfit_block_signal", {})[c] = {"body": bb / (n * (n - 1)), "tail": tt / (n * (n - 1))}
    OUT.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
