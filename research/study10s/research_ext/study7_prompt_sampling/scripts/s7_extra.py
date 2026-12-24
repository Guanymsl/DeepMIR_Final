"""Study 7 extra Monte Carlo: MC-3 Adam with / without importance weights on a quadratic two-cluster problem
(is IW still 'unbiased' after Adam's normalisation?), MC-4 sampler feedback sign (positive feedback -> collapse).
[SYNTHETIC]. Usage: python s7_extra.py"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import s7_lib as L  # noqa: E402


def mc3(seeds=10):
    a = np.array([0.0, 1.0, 3.0, -2.0])
    q = np.full(4, 0.25)
    out = {}
    for name, p in {"uniform": q, "skew_0.55_0.25_0.15_0.05": np.array([0.55, 0.25, 0.15, 0.05]),
                    "skew_mix0.3": L.mix_uniform(np.array([0.55, 0.25, 0.15, 0.05]), 0.3)}.items():
        for iw in (False, True):
            for lr in (0.01, 0.001):
                th = [L.adam_iw_quadratic(a, q, p, iw, lr=lr, T=20000, seed=s, noise=1.0) for s in range(seeds)]
                out[f"{name}|iw={int(iw)}|lr={lr}"] = {"theta_mean": float(np.mean(th)), "theta_sd": float(np.std(th)),
                                                       "target_Jq_minimiser": float(q @ a), "Jp_minimiser": float(p @ a / p.sum())}
    return {"label": "SYNTHETIC MC-3", "a": a.tolist(), "seeds": seeds, "T": 20000, "results": out}


def mc4():
    up = L.feedback_two_arm(+1)
    dn = L.feedback_two_arm(-1)
    return {"label": "SYNTHETIC MC-4 (deterministic mean field)",
            "easy_first_p_hack_at": {str(t): float(up[t]) for t in (0, 50, 100, 200, 399)},
            "hard_first_p_hack_at": {str(t): float(dn[t]) for t in (0, 50, 100, 200, 399)}}


if __name__ == "__main__":
    res = {"mc3": mc3(), "mc4": mc4()}
    (HERE.parent / "results/s7_extra_results.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res["mc3"]["results"], indent=0)[:2000]); print(res["mc4"])
