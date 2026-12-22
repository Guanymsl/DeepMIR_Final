"""M6 / P0-C: generator prior x RM bias; v1 vs 1.5 tolerance hypotheses.

  A THEOREM  tilt p* = p0 exp(r / beta) / Z: d/de E_{p0 e^{e b}}[s] = Cov_p0(s, b) (finite-difference check);
             Gaussian prior N(m, v), linear bias kappa x: exact shift kappa v / beta (closed form + numeric integration)
  B THEOREM  biased region B: p*(B) / p0(B) = e^{b_B / beta} / Z; mass-flip threshold beta_crit = b_B / log(1 / p0(B))
             (B is reached only if beta < beta_crit); numeric check on a two-region prior
  C THEOREM  Frechet distance with a mean shift delta of the generated embeddings (covariance fixed):
             Delta FD = 2 <delta, mu_b - mu_r> + |delta|^2 (scipy sqrtm check). First order in |delta| when the Base
             mean differs from the reference: a move toward the reference lowers FAD, a move past it raises it
  D REAL     P0-C table of measured contrasts (v1 vs 1.5) and which hypotheses they can / cannot discriminate
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy import integrate, linalg

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from math_analysis import common as C  # noqa: E402


def part_a():
    m, v, beta, kap = 0.3, 0.8, 0.5, 0.4
    p0 = lambda x: math.exp(-(x - m) ** 2 / (2 * v))
    num = integrate.quad(lambda x: x * p0(x) * math.exp(kap * x / beta), -30, 30)[0]
    den = integrate.quad(lambda x: p0(x) * math.exp(kap * x / beta), -30, 30)[0]
    shift = num / den - m
    # first-order tilt with a nonlinear statistic s and bias b
    s = lambda x: math.tanh(x)
    b = lambda x: x ** 2 - 0.5 * x
    def Es(e):
        n_ = integrate.quad(lambda x: s(x) * p0(x) * math.exp(e * b(x)), -12, 12)[0]
        d_ = integrate.quad(lambda x: p0(x) * math.exp(e * b(x)), -12, 12)[0]
        return n_ / d_
    h = 1e-5
    fd = (Es(h) - Es(-h)) / (2 * h)
    Z = integrate.quad(p0, -30, 30)[0]
    Esb = integrate.quad(lambda x: s(x) * b(x) * p0(x), -30, 30)[0] / Z
    Es0 = integrate.quad(lambda x: s(x) * p0(x), -30, 30)[0] / Z
    Eb0 = integrate.quad(lambda x: b(x) * p0(x), -30, 30)[0] / Z
    cov = Esb - Es0 * Eb0
    return {"label": "THEOREM (numeric integration)", "gaussian_shift_numeric": shift, "gaussian_shift_closed": kap * v / beta,
            "abs_err_shift": abs(shift - kap * v / beta), "tilt_fd": fd, "tilt_cov": cov, "abs_err_tilt": abs(fd - cov)}


def part_b():
    rows = []
    for pB in (1e-1, 1e-2, 1e-3):
        bB = 1.0
        bc = bB / math.log((1 - pB) / pB)
        for beta in (0.1, 0.2, 0.3, 0.5, 1.0):
            post = pB * math.exp(bB / beta) / (pB * math.exp(bB / beta) + (1 - pB))
            rows.append({"p0_B": pB, "beta": beta, "post_B": post, "beta_crit_exact": bc,
                         "beta_crit_small_p0": bB / math.log(1 / pB), "rule_ok": (post > 0.5) == (beta < bc)})
    return {"label": "THEOREM (two-region prior: p*(B) > 1/2 iff beta < b_B / log((1 - p0)/p0) ~ b_B / log(1/p0))",
            "rows": rows, "all_rule_ok": all(r["rule_ok"] for r in rows)}


def frechet(mu1, S1, mu2, S2):
    cs = linalg.sqrtm(S1 @ S2).real
    return float(np.sum((mu1 - mu2) ** 2) + np.trace(S1 + S2 - 2 * cs))


def part_c(seed=0):
    r = np.random.default_rng(seed)
    d = 16
    A = r.normal(size=(d, d)) / 4
    Sb = A @ A.T + 0.1 * np.eye(d)
    B = r.normal(size=(d, d)) / 4
    Sr = B @ B.T + 0.1 * np.eye(d)
    mu_r = np.zeros(d)
    mu_b = r.normal(size=d) * 0.5
    errs = []
    curve = []
    u = (mu_r - mu_b) / np.linalg.norm(mu_r - mu_b)
    for t in np.linspace(-1, 3, 9):
        delta = t * np.linalg.norm(mu_r - mu_b) * 0.5 * u + 0.05 * r.normal(size=d)
        dfd = frechet(mu_b + delta, Sb, mu_r, Sr) - frechet(mu_b, Sb, mu_r, Sr)
        th = 2 * delta @ (mu_b - mu_r) + delta @ delta
        errs.append(abs(dfd - th))
        curve.append({"step_toward_ref": float(t), "dFD": dfd})
    return {"label": "THEOREM (exact for a pure mean shift; sqrtm check)", "max_abs_err": float(max(errs)), "curve": curve}


def part_d():
    return {"label": "REAL (report: COMPLETE_RESEARCH_REPORT part 4 §9, FINAL_RESULTS_SUMMARY G3) + HYPOTHESES",
            "measured": {
                "v1_formal_nft_dM3": [0.748, 0.880, 1.059], "v1_formal_nft_dcentroid_hz": [-937, -883, -1108],
                "1.5_formal_nft_s43_s44_dM3": [1.170, 1.094], "1.5_formal_nft_s43_s44_dcentroid_hz": [-876, -648],
                "1.5_formal_s42_collapse": "M3 -0.548 below Base at r200 (beyond the M3 peak)",
                "hz_per_m3_median": {"v1": -1085, "1.5": -872}},
            "hypotheses": {
                "H1_shift": "v1 uses shift 3 (74% of grid steps at t > 0.5), 1.5 shift 1; Flow-SDE w_k and the "
                            "NFT residual weight t/sqrt(den) both depend on the grid -> different effective step",
                "H2_prior_mass": "v1 Base is brighter (+1139 Hz vs 1.5, but v1 vocoder ~16 kHz: not comparable) -> "
                                 "less prior mass in the dark region, needs more drift (M6-B)",
                "H3_fad_geometry": "if the v1 Base embedding mean lies on the bright side of the FAD reference and 1.5 "
                                   "near it, the same darkening lowers v1 FAD and raises 1.5 FAD (M6-C, first order)",
                "H4_moves_less": "v1 moves less in spectral units - ARGUED AGAINST: both drop ~0.9-1.1 kHz",
                "H5_post_training": "ACE-Step 1.5 was itself post-trained with DiffusionNFT (intrinsic reward); which "
                                    "released weights include it is unclear (literature note) -> confounds all of the above",
                "H6_lora_size": "v1 LoRA 7.86M (estimate) vs 1.5 5.51M params; Adam per-coordinate step makes the "
                                "random-walk norm scale with sqrt(n_params) (M1-D)"},
            "discriminable_now": ["H4 (spectral drift sizes, REAL)"],
            "needs_open_requests": ["H3: VGGish means of Base / reference for both backbones",
                                    "H2: within-prompt centroid distribution on each Base pool",
                                    "H1: a shift-matched v1 run (not planned; would be new GPU)",
                                    "H5: release notes / weight provenance (literature, no GPU)",
                                    "H6: logged parameter drift of v1 vs 1.5 runs"]}


def main(quick=False):
    t0 = time.time()
    res = {"A_tilt": part_a(), "B_region": part_b(), "C_frechet": part_c(), "D_p0c": part_d()}
    C.save("m6_prior_bias", res, t0)
    return res


if __name__ == "__main__":
    main()
