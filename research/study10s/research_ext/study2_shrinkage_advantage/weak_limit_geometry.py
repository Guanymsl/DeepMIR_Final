"""Study 2, Theorem S2.1 (general form): optimal advantage scale vs gradient geometry and learnability exponent.

Weak-signal projection model: E[S_i | r_i] = b_p (r_i - mu_p) v_p, b_p = sigma_p^-gamma, residual score noise
isotropic; raw objective J = sum_p J_p.  For A = c(e) e the efficiency is proportional to
(E[c s0^2 omega(sigma)])^2 / E[c^2 s0^2], omega = sigma^-alpha_eff (advlib.alpha_eff), so c* ~ E[omega | e]; under
Gaussian noise and the conjugate prior c* ~ s_tilde^-alpha_eff with the limma weight w* = d/(d0+d).

Parts
 A  population limit by exact quadrature: relative efficiency (to the optimum) of current, mean/pooled, EB (power 1),
    the matched-power EB and an "anti-normalised" e*s_tilde^2, for parallel/orthogonal x gamma in {0, 1};
    argmax of the power on a grid (w = w*) and of w (power = alpha_eff).
 B  direct vector Monte Carlo of the projection model (finite B = 8, exact geometries, d0 = 5 and 16) at G = 4, 16: argmax power
    and agreement of the MC rho2 ratios with the finite-batch formula advlib.weak_limit_index.
 C  REAL 10-s pools (old RM; instrumental 10 prompts; all 20 as sensitivity): per-prompt c_p (held-out oracle,
    unbiased for E[A A*]), m_p (exact), sigma_p (16-clip SD) -> weak-limit index of every estimator relative to
    mean-centring, for the four (geometry, gamma) cases.
Output: results/weak_limit_geometry.json.   Run: python weak_limit_geometry.py   (about 3 min)
"""
import json
import math
import time
from pathlib import Path

import numpy as np

import advlib as L
import real_pool as RP

OUT = Path(__file__).resolve().parent / "results"
GS = [2, 4, 8, 16, 32]
CASES = [("parallel", 0), ("parallel", 1), ("orthogonal", 0), ("orthogonal", 1)]
POWERS = np.round(np.arange(-3.0, 2.01, 0.25), 2)


def part_a():
    out = []
    for d0 in (5.0, 16.4, 21.16):
        sig2, wp = L.prior_nodes("sichi2", d0=d0, s0sq=1.0)
        for G in GS:
            w = L.eb_weight(d0, G)
            for geo, gam in CASES:
                ae = L.alpha_eff(gam, geo)
                opt = L.optimal_scale_rho2(G, sig2, wp, ae)
                rel = lambda c: L.scale_rho2(c, G, sig2, wp, ae) / opt
                row = {"d0": d0, "G": G, "geometry": geo, "gamma": gam, "alpha_eff": ae, "w_star": w,
                       "rel_current": rel(L.family_c(1.0, 1.0, 1.0)), "rel_mean_pooled": rel(L.family_c(1.0, 0.0, 0.0)),
                       "rel_eb_power1": rel(L.family_c(1.0, w, 1.0)), "rel_eb_matched": rel(L.family_c(1.0, w, ae)),
                       "rel_anti_s2": rel(L.family_c(1.0, w, -2.0))}
                pw = [rel(L.family_c(1.0, w, b)) for b in POWERS]
                row["argmax_power_grid"] = float(POWERS[int(np.argmax(pw))])
                if ae != 0:
                    wg = np.linspace(0.01, 1.0, 100)
                    row["argmax_w_grid"] = float(wg[int(np.argmax([rel(L.family_c(1.0, x, ae)) for x in wg]))])
                out.append(row)
    return out


def part_b(seed=4242, d0=5.0):
    rng = np.random.default_rng(seed)
    B, D, NREP, CH, NSETS, kap = 8, 8, 5000, 4, 12, 0.08
    powers = [-2.0, -1.0, 0.0, 1.0]
    res = []
    for G in (4, 16):
        w = L.eb_weight(d0, G)
        for geo, gam in CASES:
            V = np.tile(np.eye(D)[0], (B, 1)) if geo == "parallel" else np.eye(D)[:B]
            ratios_mc, ratios_th = {b: [] for b in powers}, {b: [] for b in powers}
            idx_mc = {b: [] for b in powers}
            for _ in range(NSETS):
                sig = np.sqrt(L.sample_sigma2(B, d0, 1.0, rng))
                bp = sig ** (-gam)
                target = (kap * bp * sig ** 2)[:, None] * V
                g = target.mean(0)
                ghs = {b: [] for b in powers}
                cs = {b: np.zeros(B) for b in powers}
                ms = {b: np.zeros(B) for b in powers}
                for _c in range(CH):
                    z = rng.standard_normal((NREP, B, G))
                    A_star = sig[None, :, None] * z
                    S = (kap * bp[None, :, None] * A_star)[..., None] * V[None, :, None, :] + rng.standard_normal((NREP, B, G, D))
                    R2 = (A_star + 3.0).reshape(-1, G)
                    for b in powers:
                        A = L.scale_family(R2, 1.0, w, b).reshape(NREP, B, G)
                        ghs[b].append(L.update_gradients(A, S))
                        cs[b] += (A * A_star).mean((0, 2)) / CH
                        ms[b] += (A * A).mean((0, 2)) / CH
                r2 = {b: L.grad_metrics(np.concatenate(ghs[b]), g)["rho2"] for b in powers}
                th = {b: L.weak_limit_index(cs[b], ms[b], sig, gam, geo) for b in powers}
                for b in powers:
                    ratios_mc[b].append(L.local_ess(r2[b]) / L.local_ess(r2[0.0]))
                    ratios_th[b].append(th[b] / th[0.0])
                    idx_mc[b].append(r2[b])
            row = {"G": G, "geometry": geo, "gamma": gam, "alpha_eff_theory": L.alpha_eff(gam, geo), "d0": d0,
                   "kappa_coupling": kap, "n_sets": NSETS, "n_rep": NREP * CH,
                   "ess_ratio_vs_power0_mc": {str(b): float(np.mean(v)) for b, v in ratios_mc.items()},
                   "ess_ratio_vs_power0_mc_se": {str(b): float(np.std(v, ddof=1) / math.sqrt(len(v))) for b, v in ratios_mc.items()},
                   "ess_ratio_vs_power0_formula": {str(b): float(np.mean(v)) for b, v in ratios_th.items()},
                   "mean_rho2_mc": {str(b): float(np.mean(v)) for b, v in idx_mc.items()}}
            row["argmax_power_mc"] = float(max(powers, key=lambda b: np.mean(ratios_mc[b])))
            row["argmax_power_formula"] = float(max(powers, key=lambda b: np.mean(ratios_th[b])))
            res.append(row)
            print("B d0", d0, G, geo, gam, "argmax mc", row["argmax_power_mc"], "formula", row["argmax_power_formula"],
                  "theory", row["alpha_eff_theory"], flush=True)
    return res


def part_c(M, Gs=(2, 4, 8)):
    P, n = M.shape
    sig = M.std(1, ddof=1)
    s2_all = M.var(1, ddof=1)
    out = {}
    for G in Gs:
        idx = RP.subsets(n, G)
        comp = np.array([np.setdiff1d(np.arange(n), row) for row in idx])
        cs, ms = {}, {}
        for p in range(P):
            others = np.delete(np.arange(P), p)
            s2p = float(s2_all[others].mean())
            d0p, s0p = L.limma_fit(s2_all[others], n - 1)
            R = M[p][idx]
            est = L.estimator_suite(R, s2_prior=s2p)
            est["eb_limma_lopo"] = L.eb_shrunk(R, s0p, d0p) if np.isfinite(d0p) else L.pooled(R, s0p)
            wl = L.eb_weight(d0p, G) if np.isfinite(d0p) else 0.0
            for bpow in (-2.0, -1.0):
                est[f"eb_power{bpow:+.0f}"] = L.scale_family(R, s0p, wl, bpow)
            Aor = R - M[p][comp].mean(1, keepdims=True)
            for k, A in est.items():
                cs.setdefault(k, np.zeros(P))[p] = (A * Aor).mean()
                ms.setdefault(k, np.zeros(P))[p] = (A * A).mean()
        res = {}
        for geo, gam in CASES:
            ref = L.weak_limit_index(cs["mean"], ms["mean"], sig, gam, geo)
            res[f"{geo}_g{gam}"] = {k: L.weak_limit_index(cs[k], ms[k], sig, gam, geo) / ref for k in cs}
        out[G] = res
    return out


def main():
    t0 = time.time()
    OUT.mkdir(exist_ok=True)
    rep = {"script": "weak_limit_geometry.py"}
    rep["A_population_quadrature"] = part_a()
    print("A done", round(time.time() - t0, 1), flush=True)
    # d0 = 5: strong heterogeneity, but E sigma^6 = inf, so the orthogonal/gamma=0 optimum (power -2) violates the
    # moment condition of S2.1; d0 = 16: all needed moments finite (RECORD.md section 5).
    rep["B_vector_mc"] = part_b(4242, 5.0) + part_b(4343, 16.0)
    print("B done", round(time.time() - t0, 1), flush=True)
    rep["C_real_pool"] = {"label": "REAL-DATA old RM 10-s base pools; index relative to mean-centring",
                          "instrumental10": part_c(RP.pool_groups(RP.MAIN_METRIC, True)),
                          "all20": part_c(RP.pool_groups(RP.MAIN_METRIC, False))}
    rep["seconds"] = time.time() - t0
    with open(OUT / "weak_limit_geometry.json", "w", encoding="utf8") as f:
        json.dump(rep, f, indent=1, default=L.json_default)
    print("total", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
