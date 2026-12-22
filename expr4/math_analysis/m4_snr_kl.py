"""M4: gradient SNR vs group size G and prompts per update P; NFT reference MSE vs KL; policy drift geometry.

  A THEOREM (Gaussian, large P) + SIM  per-coordinate SNR of the advantage-weighted estimator:
             group std per prompt: SNR^2 = P G c_G^2 r^2;  batch std over P x G (Phase 3): SNR^2 = P (G - 1) r^2,
             independent of the between-prompt variance; E[A^2] = within-prompt variance share rho_w (REAL: Phase 3 log)
  B THEOREM  Gaussian mean-shift: NFT reference MSE D = kappa_fwd |dmu|^2 (kappa_fwd = E_t (t/den)^2), terminal
             KL = |dmu|^2 / 2, DDPO path KL = sum_k w_k (t_k/den_k)^2 |dmu|^2 >= terminal KL (data processing);
             velocity noise floor E[D_hat] = D + 2 s_v^2 and its variance (non-central chi^2), MC checks
  C THEOREM + SIM  Adam isotropises the random walk (every coordinate moves ~0.23 eta per step whatever its gradient
             scale), while coherent drift concentrates on output-sensitive coordinates: anisotropy gain
             gamma = (|J dth|^2 / |dth|^2)_coherent / (...)_random >= 1; numeric demo with a heterogeneous J
  D APPROX   DDPO / NFT velocity-drift ratio implied by M1-D as a function of gamma vs the measured 4-10x (REAL)
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from math_analysis import common as C  # noqa: E402


def snr_sim(P: int, G: int, r: float, tau: float, mode: str, n: int = 200000, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    phi = rng.normal(size=(n, P, G))                                   # per-sample feature (one coordinate)
    mu = tau * rng.normal(size=(n, P, 1))
    R = mu + r * phi + math.sqrt(1 - r * r) * rng.normal(size=(n, P, G))
    cen = R - R.mean(axis=2, keepdims=True)
    if mode == "group":
        A = cen / (cen.std(axis=2, keepdims=True) + 1e-12)
    else:
        A = cen / (R.reshape(n, -1).std(axis=1)[:, None, None] + 1e-12)
    g = (A * phi).mean(axis=(1, 2))
    return float(g.mean() / g.std())


def part_a(quick: bool) -> dict:
    n = 40000 if quick else 200000
    rows = []
    for P, G in ((1, 4), (4, 4), (1, 16), (16, 1 + 3), (4, 8), (8, 4)):
        for tau in (0.0, 1.0):
            r = 0.3
            th_g = math.sqrt(P * G) * C.c_G(G) * r
            th_b = math.sqrt(P * (G - 1)) * r
            sg = snr_sim(P, G, r, tau, "group", n=n)
            sb = snr_sim(P, G, r, tau, "batch", n=n)
            rows.append({"P": P, "G": G, "tau_between": tau, "group_sim": sg, "group_theory": th_g,
                         "batch_sim": sb, "batch_theory": th_b, "rel_err_group": abs(sg - th_g) / th_g,
                         "rel_err_batch": abs(sb - th_b) / th_b})
    # REAL: Phase 3 logged E[A^2] per arm (within-prompt variance share) and the implied relative reference strength
    rowsr = C.read_csv("expr4/phase3/tables/training_stability.csv")
    ea2 = {}
    for q in rowsr:
        ea2.setdefault(q["arm"], []).append(float(q["adv_e_a2"]))
    real = {a: {"mean_E_A2": float(np.mean(v)), "rms_A": math.sqrt(float(np.mean(v)))} for a, v in ea2.items()}
    base = real["R0"]["rms_A"]
    for a in real:
        real[a]["ref_strength_vs_R0"] = base / real[a]["rms_A"]
    g14 = [q["group_sim"] for q in rows if q["P"] == 1 and q["G"] == 4]
    b44 = [q["batch_sim"] for q in rows if q["P"] == 4 and q["G"] == 4]
    return {"label": "APPROX (small r; group-std formula has a persistent 2-3%% MC gap; batch-std exact as P -> inf) "
                     "+ SIM (n = %d batches, r = .3)" % n,
            "mc_ratio_4x4_batch_over_1x4_group": [min(b44) / g14[0], max(b44) / g14[0]],
            "rows": rows, "max_rel_err_P_ge_4": max(max(q["rel_err_group"], q["rel_err_batch"]) for q in rows
                                                       if q["P"] >= 4),
            "phase3_vs_phase2_snr_ratio_theory": math.sqrt(4 * 3 / (4 * C.c_G(4) ** 2)),
            "real_phase3_E_A2": real,
            "real_label": "REAL (expr4/phase3/tables/training_stability.csv, column adv_e_a2, 9 runs x 50 updates)"}


def part_b(quick: bool) -> dict:
    co = C.flow_sde_coeffs()
    t = co["t"]
    den = (1 - t) ** 2 + t ** 2
    w = co["b"] ** 2 / (2 * co["sigma"] ** 2)
    kappa_fwd = float(np.mean((t / den) ** 2))
    path = float(np.sum(w * (t / den) ** 2))
    # MC: velocity difference of two mean-shift policies at forward-noised states
    rng = np.random.default_rng(1)
    d = 8
    dmu = rng.normal(size=d) * 0.1
    n = 20000 if quick else 100000
    D_mc = []
    for k in range(len(t)):
        z = rng.normal(size=(n, d))
        eps = rng.normal(size=(n, d))
        xt = (1 - t[k]) * z + t[k] * eps                         # data N(0, I) for the reference policy
        cv = (2 * t[k] - 1) / den[k]
        v_ref = cv * xt                                          # mu_ref = 0
        v_th = cv * (xt - (1 - t[k]) * dmu) - dmu                # mu = dmu
        D_mc.append(np.mean(np.sum((v_th - v_ref) ** 2, axis=1)) / d)
    D_th = (t / den) ** 2 * (dmu @ dmu) / d
    # noise floor: independent N(0, s_v^2) on both velocity evaluations
    s_v = 0.0092
    n_el = 16000
    Dtrue = 4e-4
    delta = math.sqrt(Dtrue) * np.ones(n_el)
    reps = 2000 if quick else 8000
    est = np.array([np.mean((delta + s_v * rng.normal(size=n_el) - s_v * rng.normal(size=n_el)) ** 2)
                    for _ in range(reps)])
    var_th = (8 * Dtrue * s_v ** 2 + 8 * s_v ** 4) / n_el
    return {"label": "THEOREM (Gaussian mean shift; non-central chi^2) + MC",
            "kappa_fwd": kappa_fwd, "path_factor_sum_wk": path, "terminal_factor": 0.5,
            "path_over_terminal": path / 0.5, "ddpo_beta04_path_over_nft_kappa_fwd": 0.04 * path / kappa_fwd,
            "max_rel_err_D": float(np.max(np.abs(np.array(D_mc) - D_th) / D_th)),
            "floor_mean_mc": float(est.mean()), "floor_mean_theory": Dtrue + 2 * s_v ** 2,
            "floor_var_rel_err": float(abs(est.var() - var_th) / var_th), "s_v": s_v,
            "floor_2sv2": 2 * s_v ** 2, "ar_delta_over_floor": 6.06e-4 / (2 * s_v ** 2)}


def part_c(seed: int = 3, T: int = 200) -> dict:
    """Linear map v = J th, P params, N outputs; J columns with heterogeneous sensitivity; gradient noise J^T eps
    (score-function / residual noise) plus coherent signal J^T e. Compare |J dth|^2 / |dth|^2 under Adam for
    rho -> 0 (random walk) and strong signal (coherent)."""
    rng = np.random.default_rng(seed)
    P, N = 3000, 150
    col = np.exp(rng.normal(0, 1.5, size=P))                     # log-normal column sensitivity
    J = rng.normal(size=(N, P)) * col / math.sqrt(N)
    e = rng.normal(size=N)
    e /= np.linalg.norm(e)
    out = {}
    for name, sig_amp in (("random_walk", 0.0), ("weak_signal", 0.02), ("coherent", 1.0)):
        th = np.zeros(P)
        opt = C.Adam(P, lr=1e-3)
        for _ in range(T):
            g = -(J.T @ (sig_amp * e * math.sqrt(N) + rng.normal(size=N)))
            opt.step(th, g)
        out[name] = {"gain": float(np.sum((J @ th) ** 2) / np.sum(th ** 2)), "param_msd": float(np.mean(th ** 2))}
    avg_eig = float(np.trace(J.T @ J) / P)
    lam = np.linalg.eigvalsh(J @ J.T)
    pr = float(lam.sum() ** 2 / np.sum(lam ** 2))
    return {"label": "THEOREM (Adam isotropisation; gamma >= 1, = P / participation ratio for gradient directions) "
                     "+ SIM (P = 3000, N = 150, T = 200)",
            "runs": out, "gamma_coherent_over_random": out["coherent"]["gain"] / out["random_walk"]["gain"],
            "random_isotropic_gain_theory": avg_eig, "participation_ratio": pr, "P_over_PR": P / pr}


def part_d() -> dict:
    p = C.RESULTS / "m1_ddpo_nft.json"
    m1 = json.loads(p.read_text(encoding="utf-8"))
    arms = m1["D_adam_sim"]["arms"]
    def comp(a):
        eta = a["eta"]
        coh = (a["drift_over_eta"] * eta) ** 2
        rw = (a["rw_sd_over_eta"] * eta) ** 2
        return coh, rw
    cN, rN = comp(arms["nft_formal"])
    cD, rD = comp(arms["ddpo_formal"])
    rows = []
    for gam in (1, 3, 10, 30, 100, 1000, 1e6):
        rows.append({"gamma": gam, "velocity_drift_ratio_nft_over_ddpo": (gam * cN + rN) / (gam * cD + rD)})
    return {"label": "APPROX (M1-D per-coordinate drift components + anisotropy gain gamma) vs REAL 4-10x "
                     "(fixed-bank velocity MSE r200: NFT .013-.032, DDPO .0029-.0034, NUM:12,49-54)",
            "rows": rows, "limit_gamma_inf": cN / cD, "param_space_rms_ratio_ddpo_over_nft": math.sqrt((cD + rD) / (cN + rN)),
            "measured_ratio": {"s44": 0.0130 / 0.00315, "s43": 0.0234 / 0.00315, "s42": 0.0316 / 0.00315}}


def main(quick: bool = False) -> dict:
    t0 = time.time()
    res = {"A_snr": part_a(quick), "B_mse_kl": part_b(quick), "C_anisotropy": part_c(), "D_drift_ratio": part_d()}
    C.save("m4_snr_kl", res, t0)
    return res


if __name__ == "__main__":
    r = main(quick="--quick" in sys.argv)
    print(json.dumps(C._clean(r), indent=0)[:3000])
