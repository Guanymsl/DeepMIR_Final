"""Study 4: adaptive-stopping bias on REAL reward groups (no scores needed: Theorem S4.3 reduces the LOO gradient bias
to E[s^2_N] / sigma^2 under the projection model, and E[s0_N]-type factors for the SD-normalised estimator).

(1) 30-s old-RM logs, G = 4 groups (anonymised export; smoke/parity runs and the two R0-body runs excluded, as in
    REAL_DATA_ESTIMATORS.md): the first two clips are a pilot; the group is "continued" to 4 clips by rule
      R_high  continue iff pilot variance > its median     (more samples when the pilot looks informative)
      R_low   continue iff pilot variance <= its median    (more samples when the pilot looks uncertain/flat)
      R_rand  continue with probability 1/2 (control, non-adaptive)
    LOO factor  = mean s^2_N / mean s^2_4 ; current factor = mean s0_N/(s0_N+eps) * ... reported as the ratio of
    E[sum_i a_i e_i / n] to the non-adaptive control with the same size mix.
(2) 10-s pool (old RM, instrumental 10 prompts): same rules on groups resampled from each prompt's 16 clips; here mu_p is
    known (empirical), so split estimators (pilot-mean baseline for stage-2 clips) can be checked: the naive split (pilot
    weight depends on the decision) and the valid split (fixed pilot weight + inverse-probability-weighted stage 2).
    The per-prompt median threshold makes P(continue) = 1/2 for every prompt by construction.
Output: results/adaptive_bias_real.json.   Run: python adaptive_bias_real.py   (about 20 s)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "study2_shrinkage_advantage"))
import advlib as L  # noqa: E402
import real_pool as RP  # noqa: E402

B10 = HERE.parents[1]
GROUPS = B10 / "math" / "data" / "group_rewards_real_oldRM.csv"
OUT = HERE / "results"
EPS = L.EPS_CODE


def load_g4():
    d = pd.read_csv(GROUPS)
    rc = [c for c in d.columns if c.startswith("r") and c[1:].isdigit()]
    G = d[rc].notna().sum(1)
    keep = (G == 4) & ~d.run.str.startswith("_") & ~d.run.str.contains("R0A")
    return d.loc[keep, ["r0", "r1", "r2", "r3"]].to_numpy(float)


def u_loo(X):
    n = X.shape[1]
    return X.var(1, ddof=1)                  # (1/n) sum_i A_loo,i (r_i - mu) == s^2_n (identity; mu cancels)


def u_cur(X):
    e = X - X.mean(1, keepdims=True)
    return (e * e).sum(1) / X.shape[1] / (X.std(1) + EPS)   # (1/n) sum a_i e_i: mu-free part of E[g|r] direction


def rules(X, rng):
    piv = X[:, :2].var(1, ddof=1)
    med = np.median(piv)
    return {"R_high": piv > med, "R_low": piv <= med, "R_rand": rng.random(len(X)) < 0.5}


def factors(X, cont):
    out = {}
    for name, f in (("loo", u_loo), ("current", u_cur)):
        uN = np.where(cont, f(X), f(X[:, :2]))
        out[name] = float(uN.mean())
    return out


def part_30s(seed=0):
    rng = np.random.default_rng(seed)
    X = load_g4()
    ref4 = {"loo": float(u_loo(X).mean()), "current": float(u_cur(X).mean())}
    ref2 = {"loo": float(u_loo(X[:, :2]).mean()), "current": float(u_cur(X[:, :2]).mean())}
    out = {"n_groups": int(len(X)), "ref_fixed4": ref4, "ref_fixed2": ref2, "rules": {}}
    for rn, cont in rules(X, rng).items():
        f = factors(X, cont)
        frac = float(cont.mean())
        # non-adaptive control with the same size mix: frac * ref4 + (1-frac) * ref2
        ctrl = {k: frac * ref4[k] + (1 - frac) * ref2[k] for k in ref4}
        out["rules"][rn] = {"frac_continued": frac, "u_mean": f, "ratio_to_same_mix_control": {k: f[k] / ctrl[k] for k in f}}
    return out


def part_pool(seed=1, R=200_000):
    rng = np.random.default_rng(seed)
    M = RP.pool_groups(RP.MAIN_METRIC, True)
    res = {}
    for p_rule in ("R_high", "R_low", "R_rand"):
        ratios, split_ratios = [], []
        for p in range(M.shape[0]):
            pool = M[p]
            mu, s2pop = pool.mean(), pool.var()
            X = pool[rng.integers(0, 16, size=(R, 4))]
            cont = rules(X, rng)[p_rule]
            uN = np.where(cont, u_loo(X), u_loo(X[:, :2]))
            ratios.append(uN.mean() / s2pop)
            # split: 1/2 LOO(pilot) + 1/2 stage-2 with pilot-mean baseline (stage 2 = clips 2,3 if continued)
            pm = X[:, :2].mean(1)
            up = X[:, :2].var(1, ddof=1)
            us = ((X[:, 2:] - pm[:, None]) * (X[:, 2:] - mu)).mean(1)
            # naive split: pilot weight depends on the decision (1 if stopped, 1/2 if continued) -> still biased
            u_naive = np.where(cont, 0.5 * up + 0.5 * us, up)
            # valid split: pilot term with FIXED weight 1/2; stage-2 term inverse-probability weighted
            # (P(continue) = 1/2 by construction of the per-prompt median rule; known, data-independent)
            u_ipw = 0.5 * up + 0.5 * cont * us / 0.5
            split_ratios.append((u_naive.mean() / s2pop, u_ipw.mean() / s2pop))
        sr = np.array(split_ratios)
        res[p_rule] = {"loo_factor_mean_over_prompts": float(np.mean(ratios)), "loo_factor_range": [float(min(ratios)), float(max(ratios))],
                       "naive_split_factor_mean": float(sr[:, 0].mean()), "naive_split_factor_range": [float(sr[:, 0].min()), float(sr[:, 0].max())],
                       "ipw_split_factor_mean": float(sr[:, 1].mean()), "ipw_split_factor_range": [float(sr[:, 1].min()), float(sr[:, 1].max())]}
    return res


def main():
    t0 = time.time()
    OUT.mkdir(exist_ok=True)
    rep = {"script": "adaptive_bias_real.py", "label": "REAL-DATA old RM (30-s logs; 10-s pool resampled)",
           "logs_30s_G4": part_30s(), "pool_10s_instrumental": part_pool(), "seconds": None}
    rep["seconds"] = time.time() - t0
    with open(OUT / "adaptive_bias_real.json", "w", encoding="utf8") as f:
        json.dump(rep, f, indent=1, default=L.json_default)
    print(json.dumps(rep, indent=1, default=L.json_default))


if __name__ == "__main__":
    main()
