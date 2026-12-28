"""Estimate prompt-level heterogeneity of the reward scale on real logged rewards (G=4).
Model: s_b = sigma_b * sqrt(chi2_{G-1}/G), log sigma_b ~ N(m, tau^2) across groups.
Var(log s) = tau^2 + Var(0.5 log chi2_3) = tau^2 + 0.25 * trigamma(3/2). Same estimate on Gaussian null.
Within-run/stage drift of the scale is removed by subtracting each run-stage mean of log s."""
import json, sys
from pathlib import Path
import numpy as np
from scipy.special import polygamma
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "local_phase2_2026-12-13" / "scripts"))
from p0_posnorm import groups
G = 4
base = 0.25 * float(polygamma(1, (G - 1) / 2))
def est(gs):
    by = {}
    for run, seed, stage, r in gs:
        by.setdefault((run, stage), []).append(np.log(r.mean(1).std()))
    dev = np.concatenate([np.array(v) - np.mean(v) for v in by.values()])
    n_groups = len(dev); k = len(by)
    v = dev.var() * n_groups / (n_groups - k)
    return {"var_log_s": float(v), "chi2_part": base, "tau2_hat": float(v - base), "tau_hat": float(np.sqrt(max(v - base, 0))), "groups": int(n_groups)}
gs = list(groups())
rng = np.random.default_rng(1)
null = [(a, b, c, rng.standard_normal(r.shape)) for a, b, c, r in gs]
out = {"real": est(gs), "gaussian_null": est(null)}
(Path(__file__).resolve().parents[1] / "results/real_sigma_heterogeneity.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
