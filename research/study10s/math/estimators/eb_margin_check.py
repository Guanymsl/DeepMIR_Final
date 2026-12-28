"""Robustness margin of the preregistered EB estimator (d0 frozen at 16) under Gaussian noise and a
scaled-inverse-chi^2(d0_true) prompt-variance prior.  Writes eb_margin_check.json.  Seed fixed."""
import json, math, os
import numpy as np
import estimators as E

rng = np.random.default_rng(2026_12_15)
N, G = 400_000, 4
out = []
for d0_true in (2.5, 3.0, 4.0, 5.0, 8.0, 16.0, math.inf):
    if math.isinf(d0_true):
        sig2 = np.ones((N, 1))
    else:
        sig2 = d0_true / rng.chisquare(d0_true, (N, 1))          # scale 1
    mean_sig2 = float(sig2.mean())
    z = rng.standard_normal((N, G))
    R = np.sqrt(sig2) * z
    A, Z = R, z                                                   # mu_p = 0 w.l.o.g. (location equivariance)
    row = {"d0_true": d0_true}
    ests = {
        "a_current": E.current(R, eps=0),
        "b_mean": E.mean_centred(R),
        "e_frozen16_prior_mean": E.eb_shrunk(R, mean_sig2, 16.0, eps=0, clip=None),       # running-mean plug-in (prereg)
        "e_frozen16_prior_scale": E.eb_shrunk(R, mean_sig2 * 14 / 16, 16.0, eps=0, clip=None),
        "e0_pooled": E.pooled(R, mean_sig2, eps=0, clip=None),
    }
    ra = E.oracle_metrics(ests["a_current"], A)["rho2"], E.oracle_metrics(ests["a_current"], Z)["rho2"]
    for k, v in ests.items():
        mA, mZ = E.oracle_metrics(v, A), E.oracle_metrics(v, Z)
        row[k] = {"rho2_A": round(mA["rho2"], 4), "rho2_Z": round(mZ["rho2"], 4),
                  "ess_gain_vs_a_A": round(mA["rho2"] / ra[0] - 1, 4), "ess_gain_vs_a_Z": round(mZ["rho2"] / ra[1] - 1, 4)}
    out.append(row)
    print(d0_true, {k: (row[k]["ess_gain_vs_a_A"], row[k]["ess_gain_vs_a_Z"]) for k in ests})
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "eb_margin_check.json"), "w") as f:
    json.dump(out, f, indent=1, default=str)
