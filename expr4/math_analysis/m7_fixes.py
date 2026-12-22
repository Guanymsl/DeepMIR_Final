"""M7 / P1-C: candidate fixes on one toy (SIM only; never ACE-Step evidence).

Toy: policy N(theta, I_d); latent coordinates q = x0 (true quality), h = x1 (darkening / low-pass direction).
Train RM  R = q + kap h + noise;  second RM (AB-like)  R2 = q - kap2 h + noise;  observed spectral proxy
f = rho_f h + sqrt(1 - rho_f^2) n_f (imperfect);  independent metric I = q - lam h^2 / 2 - ... (FAD-like penalty
grows once h moves); the data anchor theta_d = (q_d, 0) (real audio is not dark).
Group-normalised advantages over a 4 x 4 batch, score-function gradients, Adam, T = 200, reference L2 c |theta|^2.

Methods: base (c = .01), strong_c (c = .3: magnitude), trust_region (clip ||step||), gradnorm_bal (ref grad rescaled to a
fixed ratio of the policy grad), adaptive_ref (dual ascent on c toward a drift target), foa (residualise R on f within
the batch), lagrangian (dual ascent on E[f] <= eps), pcgrad (project the policy grad off the -grad E[f] conflict),
robust_k1 (mean - std of (R, R2) == min), mean_ens (mean of R, R2), data_reg (L2 to the data anchor).
Failure probes: rho_f = .5 (weak proxy); q_on_h = .4 (true quality partly bright -> proxy removal costs real signal).
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from math_analysis import common as C  # noqa: E402

D, P, G, T, ETA = 8, 4, 4, 200, 2e-2


def run(method, seed, kap=0.8, kap2=0.6, rho_f=0.9, q_on_h=0.0, eps=0.1):
    r = np.random.default_rng(seed)
    th = np.zeros(D)
    opt = C.Adam(D, lr=ETA)
    c = 0.3 if method == "strong_c" else 0.01
    lam_dual = 0.0
    anchor = np.zeros(D)
    if method == "data_reg":
        anchor[0] = 0.5
        c = 0.3
    traj_h = []
    for t in range(T):
        z = r.normal(size=(P, G, D))
        x = th + z
        q = x[..., 0] + q_on_h * x[..., 1]
        h = x[..., 1]
        R = q + kap * h + 0.5 * r.normal(size=(P, G))
        R2 = q - kap2 * h + 0.5 * r.normal(size=(P, G))
        f = rho_f * h + math.sqrt(1 - rho_f ** 2) * r.normal(size=(P, G))
        if method == "mean_ens":
            R = (R / R.std() + R2 / R2.std()) / 2
        elif method == "robust_k1":
            R = np.minimum(R / R.std(), R2 / R2.std())
        elif method == "foa":
            fc = f - f.mean(1, keepdims=True)
            Rc = R - R.mean(1, keepdims=True)
            R = Rc - (np.sum(fc * Rc) / max(np.sum(fc * fc), 1e-12)) * fc
        A = (R - R.mean(1, keepdims=True)) / (R.std() + 1e-12)
        g_pol = -(A[..., None] * z).mean((0, 1))
        g_f = (((f - f.mean()) / (f.std() + 1e-12))[..., None] * z).mean((0, 1))   # grad of E[f] (normalised)
        if method == "lagrangian":
            lam_dual = max(0.0, lam_dual + 0.05 * (f.mean() - eps))
            g_pol = g_pol + lam_dual * g_f
        if method == "pcgrad":
            dot = g_pol @ g_f                          # update -g_pol raises E[f] iff g_pol . g_f < 0
            if dot < 0:
                g_pol = g_pol - dot / (g_f @ g_f + 1e-12) * g_f
        g_ref = 2 * c * (th - anchor)
        if method == "gradnorm_bal":
            g_ref = 0.3 * np.linalg.norm(g_pol) * (th / (np.linalg.norm(th) + 1e-12))
        if method == "adaptive_ref":
            c = float(np.clip(c * math.exp(0.05 * (np.linalg.norm(th) / 1.0 - 1)), 1e-4, 10))
            g_ref = 2 * c * th
        before = th.copy()
        opt.step(th, g_pol + g_ref)
        if method == "trust_region":
            step = th - before
            nrm = np.linalg.norm(step)
            if nrm > 0.5 * ETA:
                th[:] = before + step * (0.5 * ETA / nrm)
        traj_h.append(th[1])
    q_end, h_end = th[0] + q_on_h * th[1], th[1]
    return {"dq": q_end, "dh": h_end, "dI": q_end - 0.5 * h_end ** 2 - 0.5 * max(0.0, -h_end) ** 2,
            "dR": q_end + kap * h_end}


METHODS = ["base", "strong_c", "trust_region", "gradnorm_bal", "adaptive_ref", "foa", "lagrangian", "pcgrad",
           "robust_k1", "mean_ens", "data_reg"]


def table(seeds, **kw):
    out = {}
    for m in METHODS:
        res = [run(m, s, **kw) for s in seeds]
        rec = {k: C.mean_ci(np.array([q[k] for q in res])) for k in res[0]}
        rec["hack_per_gain"] = rec["dh"]["mean"] / max(rec["dq"]["mean"], 1e-9)
        out[m] = rec
    return out


def main(quick=False):
    t0 = time.time()
    seeds = range(3) if quick else range(10)
    res = {"label": "SIM (d = 8, 4 x 4 batch, T = 200, Adam 2e-2, %d seeds; mean, 95%% CI)" % len(seeds),
           "main": table(seeds), "weak_proxy_rho_f_0.5": table(seeds, rho_f=0.5),
           "quality_partly_bright_q_on_h_0.4": table(seeds, q_on_h=0.4)}
    C.save("m7_fixes", res, t0)
    return res


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
