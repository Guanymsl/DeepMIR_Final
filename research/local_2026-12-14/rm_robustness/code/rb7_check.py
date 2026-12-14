"""Numerical check of Proposition RB7 (THEORY): the spike limit of group-standardized global and double-centered local
credit.  Uses its own 10-line implementation of the credit algebra; if the pinned credit library of the local Phase III
copy is importable (not public), it is cross-checked against it too.
usage: python rb7_check.py [OUT.json]"""
import json, math, sys
from pathlib import Path
import numpy as np


def credit(r):
    """population-std global advantage and double-centered local credit, uniform mass (as the pinned library)"""
    R = r.mean(1)
    s = R.std() + 1e-4
    ag = (R - R.mean()) / s
    loc = (r - R[:, None]) / s
    loc = loc - loc.mean(0, keepdims=True)
    loc = loc - loc.mean(1, keepdims=True)
    return ag, loc


def main(out=None):
    G, T, j, t = 4, 30, 1, 27
    rng = np.random.default_rng(0)
    base = rng.standard_normal((G, T))
    pred = {"global_spike": math.sqrt(G - 1), "global_other": -1 / math.sqrt(G - 1),
            "local_spike": (T - 1) * math.sqrt(G - 1), "local_spike_row_other_sec": -math.sqrt(G - 1),
            "local_other_rows_spike_sec": -(T - 1) / math.sqrt(G - 1), "local_other_rows_other_sec": 1 / math.sqrt(G - 1)}
    rows = []
    for delta in (1e1, 1e2, 1e3, 1e4, 1e6):
        r = base.copy(); r[j, t] += delta
        ag, loc = credit(r)
        o = [i for i in range(G) if i != j]
        got = {"global_spike": ag[j], "global_other": ag[o].mean(), "local_spike": loc[j, t],
               "local_spike_row_other_sec": np.delete(loc[j], t).mean(), "local_other_rows_spike_sec": loc[o, t].mean(),
               "local_other_rows_other_sec": np.delete(loc[o], t, axis=1).mean()}
        spread = float(np.ptp(ag[o]))                         # information left among the non-spike samples
        bound = G * np.ptp(base.mean(1)[o]) / (delta / T * math.sqrt(G - 1))   # predicted O(1/delta) rate
        elem = {"global_spike": [ag[j]], "global_other": ag[o], "local_spike": [loc[j, t]],
                "local_spike_row_other_sec": np.delete(loc[j], t), "local_other_rows_spike_sec": loc[o, t],
                "local_other_rows_other_sec": np.delete(loc[o], t, axis=1).ravel()}
        rows.append({"delta": delta, "max_rel_err_vs_limit": max(abs(got[k] - pred[k]) / abs(pred[k]) for k in pred),
                     "max_rel_err_per_element": float(max(np.max(np.abs(np.asarray(elem[k]) - pred[k])) / abs(pred[k])
                                                          for k in pred)),
                     "nonspike_global_spread": spread, "predicted_spread_rate": float(bound)})
    # the spike limit is not a supremum: L = D / s is unbounded as the group's clip totals tie (s -> 0)
    tie = np.zeros((G, T)); tie[0, 0], tie[0, 1], tie[1, 0], tie[1, 1] = 1, -1, -1, 1
    tie[2:] = rng.standard_normal((G - 2, T)) * 1e-6
    ag_t, loc_t = credit(tie + 0.0)
    res = {"label": "THEORY check (exact algebra, random base rewards)", "G": G, "T": T, "limits": pred,
           "limit_scope": "limits of block means; a single element converges at the same O(1/delta) rate with a larger constant",
           "rows": rows, "near_tie_example_max_abs_local": float(np.abs(loc_t).max()),
           "near_tie_note": "2x2 +-1 pattern with tied clip totals: s is ~0 (only the 1e-4 guard), so |L| is huge; "
                            "(T-1)sqrt(G-1) is the spike limit, not a bound"}
    lib = Path(__file__).resolve().parents[2] / "local_phase3_2026-12-13" / "vendor"
    if (lib / "credit_codex_worktree.py").exists():
        sys.path.insert(0, str(lib))
        import torch
        import credit_codex_worktree as cr
        r = base.copy(); r[j, t] += 1e3
        _, st = cr.credit_weights(torch.tensor(r), method="double_centered", strength=1.0, adv_clip=1e9)
        ag, loc = credit(r)
        res["library_cross_check_max_abs_diff"] = float(max(np.abs(st["global_advantage"].numpy() - ag).max(),
                                                            np.abs(st["local_advantage"].numpy() - loc).max()))
    print(json.dumps(res, indent=1))
    if out:
        json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:2])
