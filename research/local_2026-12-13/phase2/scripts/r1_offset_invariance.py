"""Numeric test of Proposition R1: any per-position reward offset b_t (same for every sample) leaves the
credit weights of every repo method unchanged (offline credit replay on logged groups; not training).
Also shows that a per-position SCALE (tail weight) does change them. Output: results/r1_offset_invariance.txt"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import credit_ref as CR  # noqa: E402
from p0_posnorm import groups  # noqa: E402

rng = np.random.default_rng(0)
G = [g[3] for g in groups()]
G = G[:: max(1, len(G) // 300)]
cfgs = [("standard", "global", "clip"), ("double_centered", "global", "clip"), ("double_centered", "position", "clip"),
        ("double_centered", "global", "joint")]
lines = [f"groups tested: {len(G)}"]
for method, norm, mapping in cfgs:
    worst_off = worst_scale = 0.0
    for g in G:
        r = torch.tensor(g, dtype=torch.float64)
        b = torch.tensor(rng.normal(0, 1.0, r.shape[1]))
        w0, _ = CR.credit_weights(r, method=method, normalization=norm, mapping=mapping)
        w1, _ = CR.credit_weights(r + b[None, :], method=method, normalization=norm, mapping=mapping)
        sc = torch.ones(r.shape[1], dtype=torch.float64); sc[24:] = 0.25
        w2, _ = CR.credit_weights(r * sc[None, :], method=method, normalization=norm, mapping=mapping)
        worst_off = max(worst_off, float((w1 - w0).abs().max()))
        worst_scale = max(worst_scale, float((w2 - w0).abs().max()))
    lines.append(f"{method:16} {norm:8} {mapping:6}: max |w(r+b_t) - w(r)| = {worst_off:.2e}   max |w(tail x0.25) - w(r)| = {worst_scale:.3f}")
lines.append("ALL PASSED" if all(float(l.split("= ")[1].split()[0]) < 1e-9 for l in lines[1:]) else "FAILED")
Path(__file__).resolve().parents[1].joinpath("results/r1_offset_invariance.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
