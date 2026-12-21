"""Is the synthetic-vs-real leverage gap (Lambda = ||g_loc||/||g_glob||) a gradient-coupling effect (K3) or
already present at the credit level?  Credit-level ratio per group: rms_{i,t}(local) / rms_i(a), lambda = 1,
group std (A6).  Real: logged rewards via the Phase II loader (aggregates only, nothing raw printed).
Synthetic: E0/E2 rewards on base-model samples, as in synth/coupling_check.py.  CPU only."""
import json
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
import torch

P3 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P3 / "synth"))
sys.path.insert(0, str(P3.parent / "local_phase2_2026-12-13" / "scripts"))


def ratio(r):
    r = np.asarray(r, float)
    R = r.mean(1); s = R.std() + 1e-4
    a = (R - R.mean()) / s
    D = (r - r.mean(0, keepdims=True) - r.mean(1, keepdims=True) + r.mean()) / s
    return float(np.sqrt((D ** 2).mean()) / np.sqrt((a ** 2).mean()))


out = {}
from p0_posnorm import groups  # noqa: E402
rs = {"early": [], "tail": []}
for run, seed, stage, r in groups():
    rs[stage].append(ratio(r))
for k, v in rs.items():
    out[f"real_{k}"] = {"n": len(v), "median": float(np.median(v)), "q10": float(np.percentile(v, 10)), "q90": float(np.percentile(v, 90))}

import synth_flow as sf  # noqa: E402
cache = P3 / "cache" / "synth_v1"
mu = sf.styles()
base = sf.Net(); base.load_state_dict(torch.load(cache / "base.pt", map_location="cpu"))
meta = json.loads((cache / "meta.json").read_text())
for kind in ("E0", "E2"):
    rm = None
    if kind == "E2":
        rm = sf.BinCNN(); rm.load_state_dict(torch.load(cache / "rm.pt", map_location="cpu"))
    env = sf.Env(kind, mu, "cpu", base, rm=rm, qstd=meta["q_bin_std"])
    g = torch.Generator().manual_seed(0)
    v = []
    for k in range(64):
        p = torch.full((4,), k % sf.P, dtype=torch.long)
        x0 = sf.sample(base, p, torch.randn(4, sf.FR, sf.C, generator=g))
        v.append(ratio(env.reward(x0, p, g).numpy()))
    out[f"synth_{kind}"] = {"n": len(v), "median": float(np.median(v)), "q10": float(np.percentile(v, 10)), "q90": float(np.percentile(v, 90))}
print(json.dumps(out, indent=1))
(P3 / "review" / "credit_level_ratio.json").write_text(json.dumps(out, indent=1))
