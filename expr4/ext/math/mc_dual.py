"""MATH §8 (Study 6): dual (Lagrangian) update of the constraint coefficient. SYNTHETIC MONTE CARLO / simulation,
calibrated to the REAL formal logs where stated; not training evidence.

Update (PREREG): c <- clip(c exp(eta (Dbar - delta)/delta), lo, hi), eta = 0.1, Dbar = 20-round trailing mean of D.
A. Linearised loop stability: plant log D -> log D_eq(c) = const - gamma log c with first-order lag tau_D; find the
   critical eta for MA window 20; compare with the pure-delay bound eta gamma < 2 cos(k pi/(2k+1)).
B. T34 (DDPO, lr 2e-3, dual beta, delta_KL = 0.01) in the Adam + KL toy calibrated to the real DDPO KL
   (plateau 0.0019, time constant 31 rounds at lr 6e-4, beta 0.04), with per-round multiplicative KL noise
   estimated from the real log; multiplicative update vs a PI controller.
C. T33 (NFT, c0 = 1e-4 = lower bound, delta = 0.05): the formal D trajectory (real log) drives the controller; a
   cap model D <= K / c^2 (reference-term balance, MATH §2.2) decides when c starts to act.
"""
from __future__ import annotations

import json
import time

import numpy as np

import mc_common as mc

SEED = 606
B1, B2 = 0.9, 0.999


def ma(x, w=20):
    x = np.asarray(x, float)
    c = np.cumsum(np.r_[0, x])
    out = np.empty(len(x))
    for i in range(len(x)):
        j = max(0, i - w + 1)
        out[i] = (c[i + 1] - c[j]) / (i + 1 - j)
    return out


def part_a():
    res = {}
    for gamma in (1.0, 2.0):
        for tau in (1, 5, 15, 30):
            crit = None
            for eta in np.round(np.arange(0.005, 0.6, 0.005), 3):
                u, y, ys = 0.3, 0.0, []           # u = log c deviation, y = log D deviation
                hist = []
                for n in range(3000):
                    y = y + (-gamma * u - y) / tau
                    ys.append(y)
                    ybar = np.mean(ys[-20:])
                    u = u + eta * ybar             # (D - delta)/delta ~ log(D/delta) near equilibrium
                    hist.append(u)
                amp_late = np.max(np.abs(hist[-500:]))
                if amp_late > 0.3 or not np.isfinite(amp_late):
                    crit = float(eta)
                    break
            k = 9.5 + tau
            res[f"gamma={gamma},tau_D={tau}"] = {"eta_critical": crit, "eta_gamma_critical": crit * gamma if crit else None,
                                                 "pure_delay_bound_eta_gamma(k=9.5+tau)": float(2 * np.cos(k * np.pi / (2 * k + 1))),
                                                 "prereg_eta_0.1_stable": (crit is None) or (0.1 < crit)}
    return res


def real_kl_noise():
    L = mc.load_logs()["ddpo"]
    kl = L["ddpo_kl"]
    m = ma(kl)
    sel = (np.arange(200) >= 50) & (kl > 0)
    return float(np.std(np.log(kl[sel] / m[sel])))


def toy_t34(rng, noise_sd, real, controller="mult", eta=0.1, kp=0.0, ki=0.1, reps=6):
    """Adam + quadratic KL toy (MATH §1.3 calibration) with beta updated from the noisy measured KL."""
    kl_eq, tau_kl = real["ou_fit"]["plateau"], real["ou_fit"]["tau_rounds"]
    lr0, beta0, d = 6e-4, 0.04, 1000
    sig_n = kl_eq * 4 * beta0 / (d * lr0)
    h = sig_n / (2 * lr0 * beta0 * tau_kl)
    lr, delta = 2e-3, 0.01
    traj_b, traj_kl = [], []
    for _ in range(reps):
        x = np.zeros(d); m = np.zeros(d); v = np.zeros(d)
        beta, meas, betas, kls, e_prev = beta0, [], [], [], 0.0
        for t in range(1, 201):
            g = beta * h * x + sig_n * rng.standard_normal(d)
            m = B1 * m + (1 - B1) * g; v = B2 * v + (1 - B2) * g * g
            x -= lr * (m / (1 - B1 ** t)) / (np.sqrt(v / (1 - B2 ** t)) + 1e-8)
            kl = 0.5 * h * x @ x * np.exp(noise_sd * rng.standard_normal() - noise_sd ** 2 / 2)
            meas.append(kl)
            e = (np.mean(meas[-20:]) - delta) / delta
            if controller == "mult":
                beta = beta * np.exp(eta * e)
            else:
                beta = beta * np.exp(ki * e + kp * (e - e_prev))
            beta = float(np.clip(beta, 1e-3, 10)); e_prev = e
            betas.append(beta); kls.append(0.5 * h * x @ x)
        traj_b.append(betas); traj_kl.append(kls)
    B, K = np.array(traj_b), np.array(traj_kl)
    kbar = np.array([ma(k) for k in K])
    first = [int(np.argmax(kb >= delta)) + 1 if np.any(kb >= delta) else None for kb in kbar]
    return {"beta_min_mean": float(B.min(1).mean()), "beta_min_round_mean": float(B.argmin(1).mean() + 1),
            "beta_r200_mean": float(B[:, -1].mean()), "beta_r200_range": [float(B[:, -1].min()), float(B[:, -1].max())],
            "beta_last50_mean": float(B[:, -50:].mean()), "beta_last50_cv": float(B[:, -50:].std() / B[:, -50:].mean()),
            "kl_last50_mean": float(K[:, -50:].mean()), "kl20ma_max_mean": float(kbar.max(1).mean()),
            "first_round_kl20ma_ge_delta": first, "kl_overshoot_ratio": float(kbar.max(1).mean() / delta),
            "theory_beta_star_ou": float(kl_eq * (2e-3 / lr0) * beta0 / delta),
            "beta_traj_mean_every10": B.mean(0)[::10].tolist(), "kl_traj_mean_every10": K.mean(0)[::10].tolist()}


def part_c():
    L = mc.load_logs()["diffusion_nft"]
    D_formal = L["reference_deviation"]
    out = {}
    for signal in (0.03, 0.05, 0.1):
        K = (signal / 2) ** 2                    # dev_eq(c) = (signal / (2c))^2  (MATH §2.2 balance, per element)
        for tau in (5, 15):
            c, D, cs, Ds = 1e-4, 0.0, [], []
            for n in range(200):
                cap = K / c ** 2
                target = D_formal[n]
                D = target if target <= cap else D + (cap - D) / tau if D > cap else min(target, cap)
                Ds.append(D)
                Dbar = np.mean(Ds[-20:])
                c = float(np.clip(c * np.exp(0.1 * (Dbar - 0.05) / 0.05), 1e-4, 10)); cs.append(c)
            first_act = next((i + 1 for i, cc in enumerate(cs) if cc > 1.01e-4), None)
            out[f"signal={signal},tau={tau}"] = {"c_r200": cs[-1], "first_round_c_above_floor": first_act,
                                                 "D_r200": Ds[-1], "D20ma_r200": float(np.mean(Ds[-20:])),
                                                 "D_formal_r200": float(D_formal[-1]), "cap_at_c_r200": K / cs[-1] ** 2,
                                                 "c_needed_for_cap_delta": float(np.sqrt(K / 0.05))}
    return out


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    real = json.load(open(mc.OUT / "real_logs.json", encoding="utf-8"))["ddpo_kl_dynamics"]
    nsd = real_kl_noise()
    res = {"A_linear_stability": part_a(), "real_kl_log_noise_sd_r50_200": nsd,
           "B_T34_mult_eta0.1": toy_t34(rng, nsd, real, "mult", eta=0.1),
           "B_T34_mult_eta0.03": toy_t34(rng, nsd, real, "mult", eta=0.03),
           "B_T34_PI_ki0.03_kp0.3": toy_t34(rng, nsd, real, "pi", kp=0.3, ki=0.03),
           "C_T33_cap_model": part_c()}
    mc.write_json("mc_dual", res, SEED, mc.SYN + " (T33 driven by the REAL formal NFT deviation trajectory)", t0)
    p = mc.plt()
    fig, ax = p.subplots(1, 2, figsize=(10, 3.6))
    for k in ("B_T34_mult_eta0.1", "B_T34_mult_eta0.03", "B_T34_PI_ki0.03_kp0.3"):
        ax[0].plot(np.arange(1, 201, 10), res[k]["beta_traj_mean_every10"], "o-", ms=3, label=k[8:])
        ax[1].plot(np.arange(1, 201, 10), res[k]["kl_traj_mean_every10"], "o-", ms=3, label=k[8:])
    ax[0].axhline(res["B_T34_mult_eta0.1"]["theory_beta_star_ou"], color="k", ls=":", lw=.8)
    ax[1].axhline(0.01, color="k", ls=":", lw=.8)
    ax[0].set_yscale("log"); ax[0].set_title("T34 toy: beta"); ax[1].set_title("T34 toy: KL (synthetic)")
    for a in ax:
        a.set_xlabel("round"); a.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(mc.OUT / "mc_dual.png"); p.close(fig)
    print(f"mc_dual done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
