#!/usr/bin/env python3
"""Post-hoc reading of the stamped G2 result through the attribution theory (theory.tex, Sections 4-5).

Input : g2_out/g2_result.json (output of the stamped g2_analyze.py v2.3; this script never re-reads raw clips).
Output: math/g2_attribution.json and a printed table.

Everything here is POST-HOC and descriptive.  Nothing in it is a pre-registered test.

1. Bin masses.  The gates low04 / low06 / low08 retain the fractions rho(0.4), rho(0.6), rho(0.8) of the full change.
   Under first-order additivity (Theorem 4.1) the differences are the shares created in the noise-level bins
   B1 = [0, .4], B2 = (.4, .6], B3 = (.6, .8], B4 = (.8, 1].
2. Local slope per bin, relative to the full slope: (centroid share) / (reward share)  (Theorem 5.1).
3. Bounds on the reward predictability curve R^2(t) of the BASE model implied by the gate fractions, inside the
   Gaussian-linear spectral model (Theorem 4.14 e) and for several assumed noise-level weightings of the fine-tuned
   field (uniform = exact tilt; NFT = t / a_t with an isotropic Gaussian background of variance lam_bg).
   These bounds are the blind predictions for the branch audit G1b (see G1B_PREREG.md).

   VARIANCE FLOOR (found by the round-3 referee, 2026-12-24).  The spectrum is searched over mode variances
   lambda in [FLOOR, e^12].  Under the uniform weighting the bounds do not depend on FLOOR.  Under the NFT weighting
   the LOWER ends do: a mode of very small variance is decided at very low noise, where the NFT weight vanishes, so
   it is almost not moved by the adapter, is invisible in the gate data and can carry any share of the reward
   variance.  Only the UPPER ends of the NFT rows are identified.  The script therefore reports, for every weighting,
   the bounds at several floors ("by_floor"); the default floor e^-8 = 3.4e-4 is kept only for continuity.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "g2_out" / "g2_result.json"
OUT = HERE / "g2_attribution.json"
GATES = [("low04", 0.4), ("low06", 0.6), ("low08", 0.8)]
TS = [0.4, 0.6, 0.8]

# ---------------------------------------------------------------- spectral model (Theorem 4.14)
FLOORS = {"3.4e-4 (default)": -4.0, "1e-6": 0.5 * np.log(1e-6), "1e-8": 0.5 * np.log(1e-8)}   # omega_min = log sd


def lam_grid(omega_min=-4.0):
    """Mode variances lambda = exp(2 omega), omega on a grid of spacing 0.025 from omega_min to 6."""
    return np.exp(2 * np.linspace(omega_min, 6.0, int(round((6.0 - omega_min) * 40)) + 1))


LAM = lam_grid()
# noise levels: log-spaced near 0 (modes of tiny variance are decided there), uniform above
TGRID = np.unique(np.concatenate([[0.0], np.logspace(-9, -2, 2801), np.linspace(0.01, 1.0, 39601)]))


def phi_prime(lam, t):
    """d/dt of the ODE low-gate retained fraction of a Gaussian mode with variance lam."""
    s2 = (1 - t) ** 2 * lam + t ** 2
    return np.sqrt(lam) * t / np.maximum(s2, 1e-300) ** 1.5


def weight(kind, t, lam_bg=1.0):
    if kind == "uniform":
        return np.ones_like(t)
    if kind == "nft":                       # eta(t) proportional to t / a_t, a_t = sqrt(2/pi) * sd_bg / sigma_t
        return t * np.sqrt((1 - t) ** 2 * lam_bg + t ** 2) / np.sqrt(lam_bg)
    raise ValueError(kind)


def cum_weighted(kind, lam_bg=1.0, lams=None):
    """M[k, j] = int_0^{t_j} w(t) phi'_k(t) dt for t_j in TS, and total[k] = int_0^1."""
    lams = LAM if lams is None else lams
    w = weight(kind, TGRID, lam_bg)
    m = np.zeros((len(lams), len(TS)))
    tot = np.zeros(len(lams))
    dt = np.diff(TGRID)
    for k, lam in enumerate(lams):
        f = w * phi_prime(lam, TGRID)
        c = np.concatenate([[0.0], np.cumsum(0.5 * (f[1:] + f[:-1]) * dt)])
        tot[k] = c[-1]
        m[k] = np.interp(TS, TGRID, c)
    return m, tot


def corr2(lam, t):
    return (1 - t) ** 2 * lam / ((1 - t) ** 2 * lam + t ** 2)


def self_check():
    """Closed forms: uniform weighting must give phi = 1 - q / sqrt(1 + q^2); total must be 1."""
    m, tot = cum_weighted("uniform")
    worst = 0.0
    for j, t in enumerate(TS):
        q = (1 - t) * np.sqrt(LAM) / t
        worst = max(worst, float(np.max(np.abs(m[:, j] - (1 - q / np.sqrt(1 + q * q))))))
    worst = max(worst, float(np.max(np.abs(tot - 1.0))))
    # the pre-registered table (GPU_SPEC 2.5), NFT column, s^2 = 1: .07 .27 .61
    mn, totn = cum_weighted("nft", 1.0)
    k1 = int(np.argmin(np.abs(LAM - 1.0)))
    tab = mn[k1] / totn[k1]
    ok = worst < 2e-4 and np.allclose(tab, [0.07, 0.27, 0.61], atol=0.006)
    return ok, worst, tab.tolist()


def r2_bounds(lo, hi, kind, lam_bg=1.0, lams=None):
    """LP over spectra pi >= 0, sum pi = 1 with lo_j <= F^w(t_j) <= hi_j.  Returns {t: [min R2, max R2]} or None."""
    lams = LAM if lams is None else lams
    m, tot = cum_weighted(kind, lam_bg, lams)
    a_ub, b_ub = [], []
    for j in range(len(TS)):
        a_ub.append(-(m[:, j] - lo[j] * tot)); b_ub.append(0.0)      # F >= lo
        a_ub.append(m[:, j] - hi[j] * tot);    b_ub.append(0.0)      # F <= hi
    a_eq, b_eq = [np.ones(len(lams))], [1.0]
    out = {}
    for t in TS:
        c = corr2(lams, t)
        res = []
        for sign in (+1, -1):
            r = linprog(sign * c, A_ub=np.array(a_ub), b_ub=np.array(b_ub), A_eq=np.array(a_eq), b_eq=np.array(b_eq),
                        bounds=[(0, None)] * len(lams), method="highs")
            if r.status != 0:
                return None
            res.append(sign * r.fun)
        out[str(t)] = [round(float(res[0]), 4), round(float(res[1]), 4)]
    return out


_CACHE = {}


def r2_bounds_by_floor(lo, hi, kind, lam_bg=1.0):
    out = {}
    for label, om in FLOORS.items():
        key = (kind, lam_bg, label)
        if key not in _CACHE:
            _CACHE[key] = lam_grid(om)
        out[label] = r2_bounds(lo, hi, kind, lam_bg, _CACHE[key])
    return out


def main():
    d = json.loads(SRC.read_text(encoding="utf-8"))
    ok, worst, tab = self_check()
    print(f"self-check: closed form max abs err {worst:.2e}; pre-registered NFT row s2=1 -> {np.round(tab, 3).tolist()}"
          f"  => {'PASS' if ok else 'FAIL'}")
    if not ok:
        sys.exit(1)
    result = {"source": str(SRC.name), "self_check": {"max_abs_err": worst, "nft_row_s2_1": tab}, "checkpoints": {}}
    for name, c in d["checkpoints"].items():
        g = c["gates"]
        full = c["delta"]["full"]
        rm = [g[k]["rho_m3"]["value"] for k, _ in GATES]
        rc = [g[k]["rho_cen"]["value"] for k, _ in GATES]
        rm_ci = [g[k]["rho_m3"]["ci95"] for k, _ in GATES]
        rc_ci = [g[k]["rho_cen"]["ci95"] for k, _ in GATES]
        hi_m, hi_c = g["high06"]["rho_m3"]["value"], g["high06"]["rho_cen"]["value"]
        mass_m = [rm[0], rm[1] - rm[0], rm[2] - rm[1], 1 - rm[2]]
        mass_c = [rc[0], rc[1] - rc[0], rc[2] - rc[1], 1 - rc[2]]
        rel = [mc / mm if mm > 0 else float("nan") for mc, mm in zip(mass_c, mass_m)]
        band = (rc[2] - rc[0]) / (rm[2] - rm[0])                      # steps with .4 < t <= .8 only
        full_slope = full["cen"]["value"] / full["m3"]["value"]
        rec = {
            "full": {"dM3": full["m3"]["value"], "dcen": full["cen"]["value"], "slope_hz_per_unit": full_slope},
            "rho_m3": rm, "rho_m3_ci": rm_ci, "rho_cen": rc, "rho_cen_ci": rc_ci,
            "high06": {"rho_m3": hi_m, "rho_cen": hi_c},
            "additivity_low06_plus_high06": {"m3": rm[1] + hi_m, "cen": rc[1] + hi_c},
            "bin_share_m3": mass_m, "bin_share_cen": mass_c, "bin_relative_local_slope": rel,
            "band_04_08": {"share_m3": rm[2] - rm[0], "share_cen": rc[2] - rc[0], "relative_slope": band},
            "gate_relative_slope": [a / b for a, b in zip(rc, rm)],
            "r2_bounds": {},
        }
        lo = [x[0] for x in rm_ci]
        hi = [x[1] for x in rm_ci]
        for label, kind, bg in [("uniform", "uniform", 1.0), ("nft_bg0.3", "nft", 0.3), ("nft_bg1", "nft", 1.0),
                                ("nft_bg3", "nft", 3.0)]:
            rec["r2_bounds"][label] = {"ci_constraints": r2_bounds(lo, hi, kind, bg),
                                       "point_constraints": r2_bounds([x - 1e-4 for x in rm], [x + 1e-4 for x in rm],
                                                                      kind, bg),
                                       "by_floor": r2_bounds_by_floor(lo, hi, kind, bg),
                                       "lower_ends_identified": kind == "uniform"}
        result["checkpoints"][name] = rec
        f3 = lambda v: "[" + ", ".join(f"{x:.3f}" for x in v) + "]"
        print(f"\n== {name}: full dM3 {full['m3']['value']:+.3f}, dcen {full['cen']['value']:+.0f} Hz,"
              f" slope {full_slope:+.0f} Hz/unit")
        print(f"  rho_m3 (.4/.6/.8) {f3(rm)}   rho_cen {f3(rc)}   low06+high06: m3 {rm[1] + hi_m:.3f} cen {rc[1] + hi_c:.3f}")
        print(f"  bin share  m3  {f3(mass_m)}")
        print(f"  bin share  cen {f3(mass_c)}")
        print(f"  local slope / full slope per bin {f3(rel)}   band (.4,.8] {band:.3f}   gates {f3(rec['gate_relative_slope'])}")
        for label, v in rec["r2_bounds"].items():
            a, b = v["ci_constraints"], v["point_constraints"]
            fmt = lambda z: "infeasible" if z is None else "  ".join(f"t={t}: [{z[str(t)][0]:.2f}, {z[str(t)][1]:.2f}]" for t in TS)
            print(f"  R2 bounds, weighting {label:10s} CI-constr: {fmt(a)}")
            print(f"  {'':31s} point-constr: {fmt(b)}")
            for fl, z in v["by_floor"].items():
                print(f"  {'':31s} floor {fl:17s}: {fmt(z)}")
    # naive reference: a single unit-variance mode
    result["reference_unit_variance_R2"] = {str(t): float(corr2(1.0, t)) for t in TS}
    print("\nreference: unit-variance mode R2(t) =", {t: round(float(corr2(1.0, t)), 3) for t in TS})
    OUT.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print("written", OUT.name)


if __name__ == "__main__":
    main()
