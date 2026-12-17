"""Proposition R1 for the R2 path: batch_credit_weights (present only in Codex's UNCOMMITTED working copy of
tnft/credit.py; imported read-only, nothing modified). A per-position offset b_t shared by every sample of the
batch should leave the weights unchanged for std in {group, batch_centered, batch_raw}. Offline replay on logged
groups stacked into batches of B=8 prompts; not training. Output: results/r1_offset_batch_credit.txt"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from p0_posnorm import groups  # noqa: E402

src = HERE.parents[1] / "TemporalDiffusionNFT" / "tnft" / "credit.py"
spec = importlib.util.spec_from_file_location("tnft_credit_wc", src)
C = importlib.util.module_from_spec(spec)
spec.loader.exec_module(C)
rng = np.random.default_rng(0)
G = [g[3] for g in groups()]
batches = [torch.tensor(np.stack(G[i:i + 8]), dtype=torch.float64) for i in range(0, len(G) - 7, 8)][:60]
lines = [f"batches tested: {len(batches)} x B=8 (source: working copy of tnft/credit.py, read-only)"]
ok = True
for std in ("group", "batch_centered", "batch_raw"):
    for mapping in ("clip", "joint"):
        worst = 0.0
        for r in batches:
            b = torch.tensor(rng.normal(0, 1.0, r.shape[2]))
            w0, _ = C.batch_credit_weights(r, std=std, mapping=mapping)
            w1, _ = C.batch_credit_weights(r + b[None, None, :], std=std, mapping=mapping)
            worst = max(worst, float((w1 - w0).abs().max()))
        ok &= worst < 1e-9
        lines.append(f"std={std:15} mapping={mapping:6}: max |w(r+b_t) - w(r)| = {worst:.2e}")
lines.append("not covered: std='running' (depends on the running statistic's history)")
lines.append("ALL PASSED" if ok else "FAILED")
(HERE.parent / "results/r1_offset_batch_credit.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
