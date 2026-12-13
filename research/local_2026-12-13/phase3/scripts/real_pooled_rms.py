"""Matched-credit RMS on real logged rewards (G=4, 1,104 groups; batches of 8 groups within run x stage; same
batching as real_credit_tails.py). Compares group-std vs pooled (batch_centered) credit: RMS of the global
advantage, RMS of the local credit, and RMS of the post-clip local part (w-mapping, L=5) at lambda in {0.25, 1}.
Outputs the empirical lambda-matching factors (RMS-matched) next to the theory (Gaussian, mc/pooled_std_theory.py)."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "local_phase2_2026-12-13" / "scripts"))
from p0_posnorm import groups
B, EPS, L = 8, 1e-4, 5.0
def run(gs):
    by = {}
    for run_, seed, stage, r in gs: by.setdefault((run_, stage), []).append(r)
    acc = {k: [] for k in ("ag", "ap", "lg", "lp", "cg25", "cp25", "cg1", "cp1")}
    for (run_, st), rs in by.items():
        for k in range(0, len(rs) - B + 1, B):
            batch = rs[k:k + B]; Rb = [r.mean(1) for r in batch]
            sp = np.sqrt(np.mean([((R - R.mean()) ** 2).mean() for R in Rb]))
            for r, R in zip(batch, Rb):
                s = R.std(); D = r - r.mean(0, keepdims=True) - r.mean(1, keepdims=True) + r.mean()
                for tag, sc in (("g", s), ("p", sp)):
                    a = (R - R.mean()) / (sc + EPS); l = D / (sc + EPS)
                    acc["a" + tag].append(a); acc["l" + tag].append(l.ravel())
                    for lam, nm in ((0.25, "25"), (1.0, "1")):
                        c = np.clip(a[:, None] + lam * l, -L, L) - np.clip(a[:, None], -L, L)   # post-clip local part
                        acc["c" + tag + nm].append(c.ravel())
    rms = {k: float(np.sqrt(np.mean(np.concatenate(v) ** 2))) for k, v in acc.items()}
    return {"rms": rms, "lambda_match_rms_local_precip": rms["lg"] / rms["lp"],
            "lambda_match_rms_postclip_lam0.25": rms["cg25"] / rms["cp25"], "lambda_match_rms_postclip_lam1": rms["cg1"] / rms["cp1"],
            "global_rms_ratio_group_over_pool": rms["ag"] / rms["ap"]}
gs = list(groups())
rng = np.random.default_rng(0)
out = {"n_groups": len(gs), "real": run(gs), "gaussian_null": run([(a, b, c, rng.standard_normal(r.shape)) for a, b, c, r in gs]),
       "theory_G4_B8": {"lambda_match_expectation": 1.4375, "lambda_match_rms_local": 1.658, "global_rms_ratio": 1.0}}
(Path(__file__).resolve().parents[1] / "results/real_pooled_rms.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
