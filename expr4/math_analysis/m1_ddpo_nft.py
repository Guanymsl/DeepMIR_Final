"""M1 / P0-B: DDPO vs DiffusionNFT - update direction, per-term signal, effective step under Adam.

Parts (labels as in common.py):
  A1 THEOREM  NFT gradient of the real tnft.objective.nft_loss (autograd + finite differences vs the closed form)
  A2 THEOREM  DDPO single-inner-epoch gradient = -A grad log p / (T C) + beta grad KL (autograd + finite differences)
  A3 THEOREM  KL_k = w_k MSE_k, w_k = b_k^2 / (2 sigma_k^2) on the real 50-step Flow-SDE grid (reproduces the report)
  A4 THEOREM  Adam / AdamW update is invariant to a positive rescaling of the loss (eps aside); eps effect quantified
  A5 THEOREM  |A| <= sqrt(G-1) (group std) and <= sqrt(P(G-1)) (batch std, P prompts): the +-5 clip never binds
  B  THEOREM  linear-Gaussian flow toy: per-term reward correlation of the DDPO score (sum_k corr_k^2 <= 1) and of the
              NFT residual (t / sqrt(den)); MC check; resulting per-coordinate SNR for G, m (APPROX: large d)
  C  APPROX   Adam-normalised OU model of a regulariser, calibrated on the logged DDPO KL (tau 31, plateau .0019);
              predicted B3 ratio vs the measured one (REAL); XM predictions
  D  SIM      per-coordinate Adam with signal rho, noise and restoring force k: drift / random walk / persistence
  E  REAL     Phase 3 training_stability.csv: update norms vs cumulative drift -> persistence -> implied SNR
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from math_analysis import common as C  # noqa: E402


# ------------------------------------------------------------------------------------------------ A1 NFT gradient
def nft_grad_closed_form(cur, old, ref, x0, xt, t, w, beta, adv_clip, c_ref):
    """d loss / d current for tnft.objective.nft_loss (all frames valid), w = mixture weight r per sample."""
    import torch
    b, f, c = cur.shape
    tt = t.reshape(b, 1, 1)
    pos = beta * cur + (1 - beta) * old
    neg = (1 + beta) * old - beta * cur
    xp, xn = xt - tt * pos, xt - tt * neg
    dp = (xp - x0).abs().mean((1, 2)).clamp_min(1e-5)[:, None, None]
    dn = (xn - x0).abs().mean((1, 2)).clamp_min(1e-5)[:, None, None]
    ww = w.reshape(b, 1, 1)
    g_pol = adv_clip / beta * (ww * 2 * (xp - x0) / dp * (-tt * beta) + (1 - ww) * 2 * (xn - x0) / dn * (tt * beta))
    g_ref = c_ref * 2 * (cur - ref)
    return (g_pol + g_ref) / (b * f * c)


def part_a1(seed: int = 0) -> dict:
    import torch
    sys.path.insert(0, str(C.REPO / "temporal_nft"))
    from tnft.objective import nft_loss
    g = torch.Generator().manual_seed(seed)
    out = {}
    for name, at_old in (("generic", False), ("at_old", True)):
        b, f, c = 3, 7, 5
        x0 = torch.randn(b, f, c, generator=g, dtype=torch.float64)
        eps = torch.randn(b, f, c, generator=g, dtype=torch.float64)
        t = torch.tensor([0.9, 0.5, 0.2], dtype=torch.float64)
        xt = (1 - t[:, None, None]) * x0 + t[:, None, None] * eps
        old = torch.randn(b, f, c, generator=g, dtype=torch.float64)
        ref = old + 0.1 * torch.randn(b, f, c, generator=g, dtype=torch.float64)
        cur0 = old.clone() if at_old else old + 0.05 * torch.randn(b, f, c, generator=g, dtype=torch.float64)
        w = torch.tensor([0.2, 0.5, 0.8], dtype=torch.float64)
        cur = cur0.clone().requires_grad_(True)
        loss, _ = nft_loss(cur, old, ref, x0, xt, t, w, beta=1.0, adv_clip=5.0, reference_coefficient=0.3)
        (ga,) = torch.autograd.grad(loss, cur)
        gc = nft_grad_closed_form(cur0, old, ref, x0, xt, t, w, 1.0, 5.0, 0.3)
        # finite differences (denominators are detached in the implementation: hold them fixed)
        fd_err = 0.0
        h = 1e-6
        idx = [(0, 0, 0), (1, 3, 2), (2, 6, 4)]
        for (i, j, k) in idx:
            cp, cm = cur0.clone(), cur0.clone()
            cp[i, j, k] += h
            cm[i, j, k] -= h
            # fixed-denominator loss: evaluate with the detached dp, dn of cur0
            def L(cv):
                tt = t.reshape(b, 1, 1)
                xp, xn = xt - tt * cv, xt - tt * (2 * old - cv)
                xp0, xn0 = xt - tt * cur0, xt - tt * (2 * old - cur0)
                dp = (xp0 - x0).abs().mean((1, 2)).clamp_min(1e-5)[:, None, None]
                dn = (xn0 - x0).abs().mean((1, 2)).clamp_min(1e-5)[:, None, None]
                pol = 5.0 * ((w[:, None, None] * (xp - x0) ** 2 / dp + (1 - w[:, None, None]) * (xn - x0) ** 2 / dn)
                             .mean((1, 2)))
                return float((pol + 0.3 * ((cv - ref) ** 2).mean((1, 2))).mean())
            fd = (L(cp) - L(cm)) / (2 * h)
            fd_err = max(fd_err, abs(fd - float(ga[i, j, k])))
        rec = {"max_abs_err_closed_form": float((ga - gc).abs().max()), "max_abs_err_fd": fd_err,
               "grad_scale": float(ga.abs().max())}
        if at_old:
            # at cur == old the policy part is -(2 t^2 / w_s) A res / (f c) per sample, A = A_max (2r - 1) / 1 ... check
            res = (eps - x0) - old                       # v* - v_old
            tt = t.reshape(b, 1, 1)
            ws = (tt * res).abs().mean((1, 2), keepdim=True)
            A = 5.0 * (2 * w - 1)                          # r = 0.5 + A / (2 A_max)
            g_form = (-(2 * tt ** 2 / ws) * A.reshape(b, 1, 1) * res + 0.3 * 2 * (cur0 - ref)) / (b * f * c)
            rec["max_abs_err_at_old_form"] = float((ga - g_form).abs().max())
        out[name] = rec
    return {"label": "THEOREM (checked: autograd and finite differences on the real nft_loss)", **out}


# ------------------------------------------------------------------------------------------------ A2 DDPO gradient
def part_a2(seed: int = 1) -> dict:
    import torch
    g = torch.Generator().manual_seed(seed)
    TC = 12
    co = C.flow_sde_coeffs()
    k = 20
    cx, bk, sk = float(co["cx"][k]), float(co["b"][k]), float(co["sigma"][k])
    x = torch.randn(TC, generator=g, dtype=torch.float64)
    W = torch.randn(TC, TC, generator=g, dtype=torch.float64) / math.sqrt(TC)
    th_ref = torch.zeros(TC, dtype=torch.float64)
    th0 = 0.05 * torch.randn(TC, generator=g, dtype=torch.float64)

    def mu(th):
        return cx * x + bk * (W @ x + th)

    xn = mu(th0).detach() + sk * torch.randn(TC, generator=g, dtype=torch.float64)
    A, beta, clipc = 1.3, 0.04, 1e-4

    def loss(th):
        lp = -((xn - mu(th)) ** 2).sum() / (2 * sk ** 2)          # log N up to constants
        lp_old = -((xn - mu(th0).detach()) ** 2).sum() / (2 * sk ** 2)
        rho = torch.exp((lp - lp_old) / TC)
        pg = torch.maximum(-A * rho, -A * rho.clamp(1 - clipc, 1 + clipc))
        kl = ((mu(th) - mu(th_ref)) ** 2).mean() / (2 * sk ** 2)
        return pg + beta * kl

    th = th0.clone().requires_grad_(True)
    (ga,) = torch.autograd.grad(loss(th), th)
    # closed form at rho = 1: -A * dlogp/dth / TC + beta * dKL/dth
    dlogp = bk * (xn - mu(th0)) / sk ** 2
    dkl = bk * 2 * (mu(th0) - mu(th_ref)) / (2 * sk ** 2) / TC
    gc = -A * dlogp / TC + beta * dkl
    h = 1e-7
    fd = torch.zeros(TC, dtype=torch.float64)
    for i in range(TC):
        e = torch.zeros(TC, dtype=torch.float64)
        e[i] = h
        fd[i] = (loss(th0 + e) - loss(th0 - e)) / (2 * h)
    return {"label": "THEOREM (single inner epoch: rho = 1, clip inactive; autograd and finite differences)",
            "max_abs_err_closed_form": float((ga - gc).abs().max()), "max_abs_err_fd": float((ga - fd).abs().max()),
            "grad_scale": float(ga.abs().max())}


# ------------------------------------------------------------------------------------------------ A3 KL = w MSE
def part_a3() -> dict:
    co = C.flow_sde_coeffs()
    w = co["b"] ** 2 / (2 * co["sigma"] ** 2)
    beta = 0.04
    # closed form for t < 1: w = (1 + a^2/2)^2 (-dt) (1 - t) / (2 a^2 t)
    a = C.FLOW_SDE_A
    t, dt = co["t"], co["dt"]
    wc = np.where(t < 1, (1 + a * a / 2) ** 2 * (-dt) * (1 - t) / (2 * a * a * t), np.nan)
    err = float(np.nanmax(np.abs(w - wc) / w))
    # identity check on random velocities: KL computed from means vs w * MSE
    r = np.random.default_rng(3)
    vt, vr = r.normal(size=(K := 50, 64)), r.normal(size=(K, 64))
    x = r.normal(size=(K, 64))
    mt = co["cx"][:, None] * x + co["b"][:, None] * vt
    mr = co["cx"][:, None] * x + co["b"][:, None] * vr
    kl = ((mt - mr) ** 2).mean(1) / (2 * co["sigma"] ** 2)
    mse = ((vt - vr) ** 2).mean(1)
    id_err = float(np.max(np.abs(kl - w * mse) / kl))
    return {"label": "THEOREM (KL_k = w_k MSE_k; numbers reproduce COMPLETE_RESEARCH_REPORT part 4 §2)",
            "beta_w0": beta * w[0], "beta_w49": beta * w[-1], "beta_w_mean": beta * w.mean(),
            "ratio_to_cref_1e-4": beta * w.mean() / 1e-4, "matched_beta_for_c1e-4": 1e-4 / w.mean(),
            "closed_form_rel_err": err, "identity_rel_err": id_err,
            "report_values": {"beta_w0": 1.633e-5, "beta_w49": 6.200e-2, "beta_w_mean": 4.428e-3, "matched_beta": 9.03e-4}}


# ------------------------------------------------------------------------------------------------ A4 Adam scale invariance
def part_a4(seed: int = 4) -> dict:
    r = np.random.default_rng(seed)
    T, n = 200, 2000
    base = r.normal(size=(T, n)) + 0.1
    rel = {}
    for mag in (1.0, 6e-7):
        ups = {}
        for lam in (1e-3, 1e-1, 1.0, 1e1, 1e3):
            p = np.zeros(n)
            opt = C.Adam(n, lr=1e-3)
            ups[lam] = np.array([opt.step(p, lam * mag * base[t]) for t in range(T)])
        rel[f"mag_{mag:g}"] = {f"{l:g}": float(np.linalg.norm(ups[l] - ups[1.0]) / np.linalg.norm(ups[1.0]))
                               for l in ups}
    g_coord = 1.4e-3 / math.sqrt(5.5e6)
    return {"label": "THEOREM (update(lambda g) = update(g) as eps -> 0); relative Frobenius difference of the "
                     "200-step update sequence", "rel_diff": rel,
            "ddpo_per_coord_grad": g_coord, "eps_share_ddpo": C.ADAM_EPS / (g_coord + C.ADAM_EPS),
            "eps_share_nft_c1": C.ADAM_EPS / (0.011 / math.sqrt(5.5e6) + C.ADAM_EPS)}


# ------------------------------------------------------------------------------------------------ A5 advantage bounds
def part_a5(seed: int = 5) -> dict:
    r = np.random.default_rng(seed)
    out = {}
    for P, G in ((1, 4), (4, 4), (1, 2), (1, 16)):
        R = r.standard_t(df=2, size=(100000, P, G))
        cen = R - R.mean(axis=2, keepdims=True)
        sig = R.reshape(100000, -1).std(axis=1)
        A = np.abs(cen / sig[:, None, None]).max(axis=(1, 2))
        # adversarial extreme: one sample far away in one group, others equal
        out[f"P{P}_G{G}"] = {"mc_max_abs_A": float(A.max()), "bound": math.sqrt(P * (G - 1))}
    return {"label": "THEOREM (Samuelson-type bound; heavy-tailed MC n = 1e5 batches)", **out,
            "r_range_G4": [0.5 - math.sqrt(3) / 10, 0.5 + math.sqrt(3) / 10],
            "r_range_4x4": [0.5 - math.sqrt(12) / 10, 0.5 + math.sqrt(12) / 10]}


# ------------------------------------------------------------------------------------------------ B linear-Gaussian toy
def toy_chain(K: int = C.K_GRID, a: float = C.FLOW_SDE_A) -> dict:
    """Mean-shift policy N(theta, 1) per coordinate; exact velocity v = c(t) x - (t / den) theta,
    c = (2t - 1) / den, den = (1 - t)^2 + t^2. Flow-SDE chain x_{k+1} = alpha_k x_k + beta_k theta + sigma_k eps_k."""
    co = C.flow_sde_coeffs(K, a)
    t = co["t"]
    den = (1 - t) ** 2 + t ** 2
    cvel = (2 * t - 1) / den
    alpha = co["cx"] + co["b"] * cvel
    btheta = -co["b"] * t / den
    sig = co["sigma"]
    phi_after = np.array([np.prod(alpha[k + 1:]) for k in range(K)])     # propagation from x_{k+1} to x_K
    phi_init = float(np.prod(alpha))
    m_theta = float(np.sum(phi_after * btheta))
    var = phi_init ** 2 + float(np.sum(phi_after ** 2 * sig ** 2))
    corr = phi_after * sig / math.sqrt(var)
    q = btheta / sig                                                     # score coefficient: dlogp/dtheta = q eps
    return {"t": t, "den": den, "alpha": alpha, "btheta": btheta, "sigma": sig, "phi_after": phi_after,
            "phi_init": phi_init, "m_theta": m_theta, "var": var, "corr": corr, "q": q}


def part_b(seed: int = 6, n_mc: int = 400000) -> dict:
    ch = toy_chain()
    K = len(ch["t"])
    r = np.random.default_rng(seed)
    # MC of the scalar chain at theta = 0: corr(x_K, score_k) for every k
    x = r.normal(size=n_mc)
    eps_all = np.empty((K, n_mc))
    for k in range(K):
        e = r.normal(size=n_mc)
        eps_all[k] = e
        x = ch["alpha"][k] * x + ch["sigma"][k] * e
    mc_corr = np.array([np.corrcoef(x, eps_all[k])[0, 1] for k in range(K)])
    err_ddpo = float(np.max(np.abs(np.abs(mc_corr) - np.abs(ch["corr"]))))
    # NFT: data z ~ N(0, 1) (exact policy samples), forward noise, residual res = ((1-t) eps - t z) / den
    t = ch["t"]
    den = ch["den"]
    z = r.normal(size=n_mc)
    nft_corr_th = t / np.sqrt(den)
    mc_nft = []
    for k in range(K):
        e = r.normal(size=n_mc)
        res = ((1 - t[k]) * e - t[k] * z) / den[k]
        mc_nft.append(-np.corrcoef(z, res)[0, 1])
    err_nft = float(np.max(np.abs(np.array(mc_nft) - nft_corr_th)))
    # per-coordinate SNR (large-d approximation, unit |u_j|), group-std advantages with G clips, m of K steps per clip
    snr = {}
    for G in (2, 4, 8, 16):
        for m in (1, 4, 16):
            cg = C.c_G(G)
            # DDPO: mean (1/K) sum_k q_k corr_k * cG ; noise sd sqrt(mean_k q_k^2 / (G m))
            sig_d = cg * abs(np.mean(np.abs(ch["q"]) * np.abs(ch["corr"])))
            noi_d = math.sqrt(np.mean(ch["q"] ** 2) / (G * m))
            # NFT: per term gamma(t) = 2 sqrt(pi/2) t^2 / sqrt(den); mean cG gamma t / den; within a clip the
            # z-part is shared by the m timesteps (exact covariance, timesteps drawn uniformly without replacement)
            gam = 2 * math.sqrt(math.pi / 2) * t ** 2 / np.sqrt(den)
            sig_n = cg * float(np.mean(gam * t / den))
            rr = np.random.default_rng(7)
            vs = []
            for _ in range(4000):
                js = rr.choice(K, size=min(m, K), replace=False)
                g = gam[js]
                ve = np.sum(g ** 2 * (1 - t[js]) ** 2 / den[js] ** 2) / m ** 2
                vz = (np.sum(g * t[js] / den[js]) / m) ** 2
                vs.append(ve + vz)
            noi_n = math.sqrt(np.mean(vs) / G)
            snr[f"G{G}_m{m}"] = {"ddpo_rho1": sig_d / noi_d, "nft_rho1": sig_n / noi_n,
                                 "ratio_nft_over_ddpo": (sig_n / noi_n) / (sig_d / noi_d)}
    return {"label": "THEOREM (per-term correlations, exact in the linear-Gaussian chain) + APPROX (large d SNR)",
            "terminal_mean_coeff_m_theta": ch["m_theta"], "terminal_var": ch["var"],
            "sum_corr2_ddpo": float(np.sum(ch["corr"] ** 2)), "init_share": ch["phi_init"] ** 2 / ch["var"],
            "rms_corr_ddpo": float(np.sqrt(np.mean(ch["corr"] ** 2))), "max_corr_ddpo": float(np.max(np.abs(ch["corr"]))),
            "rms_corr_nft": float(np.sqrt(np.mean(nft_corr_th ** 2))), "mean_corr_nft": float(np.mean(nft_corr_th)),
            "mc_max_abs_err_ddpo_corr": err_ddpo, "mc_max_abs_err_nft_corr": err_nft, "n_mc": n_mc,
            "snr_per_unit_coordinate": snr}


# ------------------------------------------------------------------------------------------------ C Adam-normalised OU
def part_c() -> dict:
    """Per coordinate: g = -mu + k x + sigma xi; Adam with vhat ~ sigma^2 (noise-dominated) gives
    x_{t+1} = (1 - a) x_t + eta (rho + xi'), a = eta k / sigma; equilibrium mean mu / k; stationary sd eta / sqrt(2a).
    Calibration (REAL): formal DDPO KL plateau .0019, tau_KL = 31 rounds (KL ~ x^2 -> tau_x = 2 tau_KL)."""
    eta = 6e-4
    tau_kl = 31.0
    a = 1 / (2 * tau_kl)
    x_rms = eta / math.sqrt(2 * a)                    # stationary random-walk sd per coordinate (rho ~ 0)
    k_over_sigma = a / eta
    ratio_pred = k_over_sigma * x_rms                  # |k x| / sigma = B3 reference/policy gradient-norm ratio
    xm_beta = 9.03e-4
    a_xm = a * xm_beta / 0.04
    out = {"label": "APPROX (isotropic, noise-dominated Adam, linearised KL) calibrated on REAL tau_KL = 31",
           "a_per_round": a, "tau_x_rounds": 1 / a, "x_rms_stationary": x_rms,
           "x_rms_over_eta": x_rms / eta, "free_walk_rms_T200_over_eta": math.sqrt(200.0),
           "variance_reduction_vs_free_T200": 200.0 / (1 / (2 * a) * (1 - math.exp(-2 * a * 200))),
           "signal_drift_fraction_vs_free_T200": (1 - math.exp(-a * 200)) / (a * 200),
           "predicted_B3_ratio_ddpo": ratio_pred, "measured_B3_ratio_ddpo": [0.029, 0.067],
           "xm_ddpo": {"beta": xm_beta, "a": a_xm, "tau_x": 1 / a_xm,
                       "signal_drift_fraction_vs_free_T200": (1 - math.exp(-a_xm * 200)) / (a_xm * 200),
                       "rw_variance_vs_formal_T200": (1 / (2 * a_xm) * (1 - math.exp(-2 * a_xm * 200))) /
                       (1 / (2 * a) * (1 - math.exp(-2 * a * 200)))},
           }
    # effective NFT c with the same Adam-normalised strength (B3 ratio scales ~ linearly in c at similar drift):
    # NFT c=1 self-converged ratio .1-.2 (REAL, INC:151-203)
    out["nft_c_equivalent_of_ddpo_beta04"] = [0.029 / 0.2, 0.067 / 0.1]
    out["nft_formal_ratio_upper"] = 1.5e-4
    out["ddpo_over_nft_formal_effective_strength"] = [0.029 / 1.5e-4, 0.067 / 1.5e-4]
    return out


# ------------------------------------------------------------------------------------------------ D Adam simulation
def adam_coord_sim(rho: float, k_over_sigma: float, eta: float, T: int = 200, n: int = 20000, seed: int = 0,
                   lr_sched=None) -> dict:
    """Per-coordinate Adam on g_t = -(rho + xi_t) + (k/sigma) x_t (sigma = 1 units; descent increases reward).
    Returns drift along the signal (mean x_T), random-walk sd, persistence P = |sum dx| / sqrt(sum dx^2),
    consistency |m_hat| / sqrt(v_hat), and mean step size, all in units of eta."""
    r = np.random.default_rng(seed)
    x = np.zeros(n)
    opt = C.Adam(n, lr=eta)
    s2 = np.zeros(n)
    traj = []
    for t in range(T):
        g = -(rho + r.normal(size=n)) + k_over_sigma * x
        d = opt.step(x, g)
        s2 += d * d
        if (t + 1) in (50, 100, 200):
            traj.append({"t": t + 1, "drift": float(x.mean() / eta), "sd": float(x.std() / eta)})
    P = np.abs(x) / np.sqrt(s2)
    return {"drift_over_eta": float(x.mean() / eta), "rw_sd_over_eta": float(x.std() / eta),
            "msd_over_eta2": float(np.mean(x ** 2) / eta ** 2), "persistence_mean": float(P.mean()),
            "consistency_T": float(opt.consistency().mean()), "step_rms_over_eta": float(np.sqrt(s2.mean() / T) / eta),
            "traj": traj}


def part_d(rho_nft: float, rho_ddpo: float, k_ddpo: float, k_nft_c1: float, seeds=(0, 1, 2)) -> dict:
    arms = {
        "nft_formal": dict(rho=rho_nft, k=0.0, eta=1e-4),
        "nft_c1": dict(rho=rho_nft, k=k_nft_c1, eta=1e-4),
        "ddpo_formal": dict(rho=rho_ddpo, k=k_ddpo, eta=6e-4),
        "ddpo_beta0": dict(rho=rho_ddpo, k=0.0, eta=6e-4),
        "ddpo_xm_beta9e-4": dict(rho=rho_ddpo, k=k_ddpo * 9.03e-4 / 0.04, eta=6e-4),
        "ddpo_m16": dict(rho=2 * rho_ddpo, k=k_ddpo, eta=6e-4),
        "ddpo_lr2e-3": dict(rho=rho_ddpo, k=k_ddpo * 6e-4 / 6e-4, eta=2e-3),
        "ddpo_lr1e-4": dict(rho=rho_ddpo, k=k_ddpo, eta=1e-4),
    }
    out = {}
    for name, a in arms.items():
        reps = [adam_coord_sim(a["rho"], a["k"], a["eta"], seed=s) for s in seeds]
        rec = {kk: float(np.mean([rr[kk] for rr in reps])) for kk in reps[0] if kk != "traj"}
        rec["drift_param_units"] = rec["drift_over_eta"] * a["eta"]
        rec["msd_param_units"] = rec["msd_over_eta2"] * a["eta"] ** 2
        rec.update(a)
        out[name] = rec
    base = out["ddpo_formal"]["msd_param_units"]
    for name in out:
        out[name]["msd_vs_ddpo_formal"] = out[name]["msd_param_units"] / base
        out[name]["signal_vs_ddpo_formal"] = out[name]["drift_param_units"] / out["ddpo_formal"]["drift_param_units"]
    return {"label": "SIM (per-coordinate Adam, n = 20000 coordinates x 3 seeds, T = 200); units: parameter",
            "inputs": {"rho_nft": rho_nft, "rho_ddpo": rho_ddpo, "k_ddpo_param_units": k_ddpo,
                       "k_nft_c1_param_units": k_nft_c1}, "arms": out}


# ------------------------------------------------------------------------------------------------ E real Phase 3 logs
def vector_persistence_sim(rho: float, T: int, n: int = 20000, seed: int = 12) -> float:
    """Pooled (vector-norm) persistence ||sum dx|| / sqrt(sum ||dx||^2), the quantity the logs allow."""
    r = np.random.default_rng(seed)
    x = np.zeros(n)
    opt = C.Adam(n, lr=1.0)
    s2 = 0.0
    for _ in range(T):
        d = opt.step(x, -(rho + r.normal(size=n)))
        s2 += float(np.sum(d * d))
    return float(np.linalg.norm(x) / math.sqrt(s2))


N_LORA_15 = 5505024          # LoRA r8 parameters of ACE-Step 1.5 (P1A:92; expr4/ext/results/P1a/p1a_cost_table.csv)


def part_e() -> dict:
    rows = C.read_csv("expr4/phase3/tables/training_stability.csv")
    runs = {}
    for r in rows:
        key = (r["arm"], r["seed"])
        runs.setdefault(key, []).append(r)
    T = 50
    grid_rho = [0.0, 0.02, 0.05, 0.08, 0.12, 0.16, 0.2, 0.3, 0.45, 0.7, 1.0, 1.5, 2.5]
    pmap = [(rho, vector_persistence_sim(rho, T)) for rho in grid_rho]
    pr = np.array([p for _, p in pmap])
    rr = np.array([r_ for r_, _ in pmap])
    out = {}
    for (arm, seed), lst in sorted(runs.items()):
        lst = sorted(lst, key=lambda z: int(z["update"]))
        un = np.array([float(z["update_norm"]) for z in lst])
        dr = np.array([float(z["drift_raw"]) for z in lst])
        de = np.array([float(z["drift_ema"]) for z in lst])
        gn = np.array([float(z["grad_norm"]) for z in lst])
        ea2 = np.array([float(z["adv_e_a2"]) for z in lst])
        n = len(un)
        P = dr[-1] / math.sqrt(np.sum(un ** 2))
        coh = dr[-1] / np.sum(un)
        rho_impl = float(np.interp(P, pr, rr)) if P <= pr.max() else float("inf")
        out[f"{arm}_s{seed}"] = {
            "updates": n, "drift_raw_50": dr[-1], "sum_update_norm": float(np.sum(un)),
            "persistence_P": P, "coherence_sum": coh, "implied_rho_per_coord": rho_impl,
            "grad_norm_median": float(np.median(gn)), "update_norm_median": float(np.median(un)),
            "ema_over_raw_50": de[-1] / dr[-1], "drift_growth_30_50": dr[49] / dr[29] - 1 if n >= 50 else None,
            "adv_e_a2_mean": float(ea2.mean()),
            "per_coord_rms_drift_over_eta_50": dr[-1] / math.sqrt(N_LORA_15) / 4e-5}
    Ps = [v["persistence_P"] for v in out.values()]
    rhos = [v["implied_rho_per_coord"] for v in out.values()]
    return {"label": "REAL (expr4/phase3/tables/training_stability.csv, 9 runs x 50 updates) + SIM mapping P -> rho",
            "white_noise_P_T50": float(np.interp(0.0, rr, pr)), "pure_signal_P_T50": math.sqrt(T),
            "pmap": pmap, "runs": out,
            "toy_rms_over_eta_T50": {f"rho_{rho}": math.sqrt(50 + (rho * 50) ** 2) for rho in (0.0, 0.1, 0.15, 0.2)}, "P_range": [min(Ps), max(Ps)], "implied_rho_range": [min(rhos), max(rhos)]}


def formal_logs() -> dict:
    rows = C.read_csv("expr4/results/training_logs.csv")
    out = {}
    for m in ("ddpo", "diffusion_nft"):
        g = np.array([float(r["grad_norm"]) for r in rows if r["method"] == m])
        dev = np.array([float(r["reference_deviation"] or 0) for r in rows if r["method"] == m])
        out[m] = {"grad_norm_median": float(np.median(g)), "grad_norm_median_r1_150": float(np.median(g[:150])),
                  "grad_norm_max": float(g.max()), "refdev_mean_last20": float(dev[-20:].mean())}
    out["grad_ratio_nft_over_ddpo_r1_150"] = out["diffusion_nft"]["grad_norm_median_r1_150"] / \
        out["ddpo"]["grad_norm_median_r1_150"]
    return {"label": "REAL (expr4/results/training_logs.csv, formal Expr4 s42)", **out}


def main(quick: bool = False) -> dict:
    t0 = time.time()
    res = {"A1_nft_gradient": part_a1(), "A2_ddpo_gradient": part_a2(), "A3_kl_mse": part_a3(),
           "A4_adam_scale": part_a4(), "A5_adv_bounds": part_a5(),
           "B_linear_gaussian": part_b(n_mc=60000 if quick else 400000), "C_adam_ou": part_c(),
           "formal_logs": formal_logs()}
    res["E_phase3_real"] = part_e()
    # D: rho inputs. rho_nft(1x4 recipe) from the Phase 3 implied rho (4x4) divided by the pooled-ESS factor
    # sqrt(P (G-1) / (G c_G^2)) (M4); rho_ddpo = rho_nft / theory ratio (part B, G4 m4).
    rho_p3 = float(np.median(res["E_phase3_real"]["implied_rho_range"]))
    fac = math.sqrt(4 * 3 / (4 * C.c_G(4) ** 2))
    rho_nft = rho_p3 / fac
    ratio = res["B_linear_gaussian"]["snr_per_unit_coordinate"]["G4_m4"]["ratio_nft_over_ddpo"]
    rho_ddpo = rho_nft / ratio
    k_ddpo = res["C_adam_ou"]["a_per_round"] / 6e-4            # k / sigma in parameter units (a = eta k / sigma)
    # NFT c=1: choose k so that the equilibrium ratio |k x| / sigma ~ rho (balance) is reached with tau = 40 rounds
    k_nft_c1 = (1 / 40.0) / 1e-4
    res["D_adam_sim"] = part_d(rho_nft, rho_ddpo, k_ddpo, k_nft_c1, seeds=(0,) if quick else (0, 1, 2))
    res["D_adam_sim"]["rho_derivation"] = {"rho_phase3_4x4_median": rho_p3, "pooled_ess_factor": fac,
                                          "rho_nft_1x4": rho_nft, "theory_ratio_nft_ddpo": ratio,
                                          "rho_ddpo": rho_ddpo}
    C.save("m1_ddpo_nft", res, t0)
    return res


if __name__ == "__main__":
    r = main(quick="--quick" in sys.argv)
    print({k: (v.get("label") if isinstance(v, dict) else v) for k, v in r.items()})
