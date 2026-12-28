"""MATH §1 (and §2 lr / spikes): Adam drift versus random walk. SYNTHETIC MONTE CARLO, not training evidence.

A. Isotropic Adam on g_t = mu + sigma xi_t (per-coordinate SNR rho): drift along mu vs random-walk spread after T.
B. Score-function estimator with m of K = 50 timesteps (T14): gradient SNR and gradient norm versus m.
C. Adam + quadratic KL restoring force (OU) calibrated to the real DDPO KL (plateau 0.0019, KL time constant 31
   rounds; real_logs.json): predicted KL and drift ratios for formal, T11 (lr 2e-3), T12 (6e-3), T13 (beta 0).
D. Adam spike amplification: displacement caused by one large (clipped) gradient at round s.
E. LoRA (B = 0 init) under Adam: time rescaling theta(t; lr) ~ theta_formal(t lr / lr0) and the bilinear
   acceleration crossover (T05 / T06).
"""
from __future__ import annotations

import json
import time

import numpy as np

import mc_common as mc

SEED = 1701
B1, B2, AEPS = 0.9, 0.999, 1e-8


def adam_run(grad_fn, x0, lr, T, wd=0.0, record=None):
    x = x0.copy()
    m = np.zeros_like(x)
    v = np.zeros_like(x)
    rec = []
    for t in range(1, T + 1):
        g = grad_fn(x, t)
        m = B1 * m + (1 - B1) * g
        v = B2 * v + (1 - B2) * g * g
        mh, vh = m / (1 - B1 ** t), v / (1 - B2 ** t)
        x = x * (1 - lr * wd) - lr * mh / (np.sqrt(vh) + AEPS)
        if record is not None:
            rec.append(record(x, t))
    return x, rec


# ---------------- A ----------------
def part_a(rng):
    T, d, sig = 200, 4000, 1e-3
    out = {}
    for rho in (0.003, 0.01, 0.03, 0.07, 0.1, 0.3, 1.0, 3.0):
        mu = rho * sig
        # minimised loss has gradient -mu + noise, so the drift is +T rho / sqrt(1 + rho^2) per coordinate
        x, rec = adam_run(lambda x, t: -mu + sig * rng.standard_normal(d), np.zeros(d), 1.0, T,
                          record=lambda x, t: (x.mean(), x.std()))
        drift, rw = x.mean(), x.std()
        th_drift, th_rw = T * rho / np.sqrt(1 + rho * rho), np.sqrt(T / (1 + rho * rho))
        out[f"rho={rho}"] = {"drift_per_coord_over_lr": drift, "theory_drift": th_drift, "ratio_drift": drift / th_drift,
                             "rw_sd_over_lr": rw, "theory_rw": th_rw, "ratio_rw": rw / th_rw,
                             "drift_over_rw": drift / rw, "theory_rho_sqrtT": rho * np.sqrt(T)}
    # stationary per-step |update| in the noise-dominated regime
    x, rec = adam_run(lambda x, t: sig * rng.standard_normal(d), np.zeros(d), 1.0, 400,
                      record=lambda x, t: x.copy())
    steps = np.diff(np.array(rec[-101:]), axis=0)
    out["noise_only_step_rms_over_lr_t300_400"] = float(np.sqrt((steps ** 2).mean()))
    out["theory_sqrt((1-b1)/(1+b1))"] = float(np.sqrt((1 - B1) / (1 + B1)))
    out["first_step_is_sign_step"] = True  # m1_hat/sqrt(v1_hat) = g/|g| exactly (bias correction)
    return out


# ---------------- B ----------------
def part_b(rng):
    """Reward R = a sum_k z_k + b z_0 (z_k = u . eps_k, eps_k in R^D); score term for step k = eps_k (J = I).
    Estimator: g = mean_{i, k in S_i} A_i eps_{i,k}; |S_i| = m random of K steps; group_std advantages."""
    K, D, G, a, b, n = 50, 128, 4, 1.0, 2.0, 3000
    out = {}
    for m in (4, 16, 50):
        gs = np.empty((n, D))
        for r in range(n):
            z = rng.standard_normal((G, K + 1))
            R = a * z[:, 1:].sum(1) + b * z[:, 0]
            A = mc.adv_group_std(R[None])[0]
            S = np.array([rng.choice(K, m, replace=False) for _ in range(G)])
            zS = np.take_along_axis(z[:, 1:], S, 1)            # u-components of the trained steps
            perp = rng.standard_normal((G, m, D - 1))
            g_u = (A[:, None] * zS).mean()
            g_p = (A[:, None, None] * perp).mean((0, 1))
            gs[r] = np.r_[g_u, g_p]
        mean = gs.mean(0)
        sig2 = float(mean[0] ** 2)                       # the true signal lies along u only
        tot = float((gs ** 2).sum(1).mean())
        S_cos = sig2 / tot                               # = E<g1,g2>/E|g|^2 for independent rounds
        out[f"m={m}"] = {"S_cross_round": S_cos, "S_over_1mS": S_cos / (1 - S_cos), "grad_norm_mean": float(np.linalg.norm(gs, axis=1).mean()),
                         "signal_u": float(mean[0]), "signal_u_se": float(gs[:, 0].std() / np.sqrt(n))}
    b4 = out["m=4"]
    for m in (16, 50):
        out[f"m={m}"]["snr_ratio_vs_m4"] = out[f"m={m}"]["S_over_1mS"] / b4["S_over_1mS"]
        out[f"m={m}"]["theory_snr_ratio"] = m / 4
        out[f"m={m}"]["gradnorm_ratio_vs_m4"] = out[f"m={m}"]["grad_norm_mean"] / b4["grad_norm_mean"]
        out[f"m={m}"]["theory_gradnorm_ratio_noise_dominated"] = float(np.sqrt(4 / m))
    out["share_of_reward_variance_per_step"] = a * a / (K * a * a + b * b)
    return out


# ---------------- C ----------------
def part_c(rng, real):
    """x in R^d; gradient of the minimised loss = -mu u + beta h x + sigma_n xi. KL = 0.5 h |x|^2.
    Calibration (theory): KL_eq = d lr sigma_n / (4 beta); KL time constant tau_KL = sigma_n / (2 lr beta h)."""
    kl_eq, tau_kl = real["ou_fit"]["plateau"], real["ou_fit"]["tau_rounds"]
    lr0, beta0, d, T, reps = 6e-4, 0.04, 1000, 200, 5
    sig_n = kl_eq * 4 * beta0 / (d * lr0)
    h = sig_n / (2 * lr0 * beta0 * tau_kl)
    u = np.ones(d) / np.sqrt(d)
    out = {"calibration": {"d": d, "sigma_n": sig_n, "h": h, "kl_eq_target": kl_eq, "tau_kl_target": tau_kl}}
    scen = {"formal": (6e-4, 0.04), "T11_lr2e-3": (2e-3, 0.04), "T12_lr6e-3": (6e-3, 0.04), "T13_beta0": (6e-4, 0.0)}
    for rho in (0.0, 0.03, 0.1, 0.3):
        mu = rho * sig_n * np.sqrt(d)          # per-coordinate SNR rho along u
        res = {}
        for name, (lr, beta) in scen.items():
            kls, drifts = [], []
            for _ in range(reps):
                def gf(x, t):
                    return -mu * u + beta * h * x + sig_n * rng.standard_normal(d)
                _, rec = adam_run(gf, np.zeros(d), lr, T, record=lambda x, t: (0.5 * h * x @ x, x @ u))
                rec = np.array(rec)
                kls.append(rec[:, 0]); drifts.append(rec[:, 1])
            kl, dr = np.mean(kls, 0), np.mean(drifts, 0)
            res[name] = {"kl_20ma_r200": float(kl[-20:].mean()), "kl_r100": float(kl[99]),
                         "drift_along_u_r200": float(dr[-1]), "drift_along_u_r100": float(dr[99])}
            if beta > 0:
                x_eq = mu / (beta * h)
                res[name]["theory_drift_eq"] = float(x_eq)
                res[name]["theory_kl_eq_noise"] = float(d * lr * sig_n / (4 * beta))
            else:
                res[name]["theory_drift_free"] = float(lr * T * rho / np.sqrt(1 + rho * rho) * np.sqrt(d) * 1.0)
                res[name]["theory_kl_r200_rw_plus_drift"] = float(0.5 * h * d * lr * lr * (T / (1 + rho * rho)
                                                                                         + (T * rho) ** 2 / (1 + rho * rho)))
        f = res["formal"]["drift_along_u_r200"]
        for name in res:
            res[name]["drift_ratio_vs_formal"] = res[name]["drift_along_u_r200"] / f if abs(f) > 0 else None
            res[name]["kl_ratio_vs_formal"] = res[name]["kl_20ma_r200"] / res["formal"]["kl_20ma_r200"]
        out[f"rho={rho}"] = res
    return out


# ---------------- D ----------------
def part_d(rng):
    d, sig, T = 2000, 1e-3, 200
    out = {}
    for s in (20, 100, 190):
        for S in (10, 50, 300):
            spike_dir = rng.standard_normal(d)
            spike_dir /= np.abs(spike_dir).mean()     # per-coordinate size ~1 x S sigma
            noise = sig * rng.standard_normal((T, d))
            def gf(x, t):
                return noise[t - 1] + (S * sig * spike_dir if t == s else 0)
            x_sp, _ = adam_run(gf, np.zeros(d), 1.0, T)
            x_ns, _ = adam_run(lambda x, t: noise[t - 1], np.zeros(d), 1.0, T)
            # per-coordinate displacement along the spike sign, in units of lr
            per = np.mean((x_ns - x_sp) * np.sign(spike_dir))
            out[f"s={s},S={S}"] = {"displacement_per_coord_over_lr": float(per),
                                   "theory_limit_sqrt((1-b2^s)/(1-b2))": float(np.sqrt((1 - B2 ** s) / (1 - B2))),
                                   "theory_limit_truncated_at_T": float(np.sqrt((1 - B2 ** s) / (1 - B2)) * (1 - B1 ** (T - s + 1))),
                                   "equivalent_noise_steps_rms_0.23lr": float(per / 0.229)}
    return out


# ---------------- E ----------------
def part_e(rng):
    """W = B A, B (64x8) = 0, A (8x2048) kaiming-uniform(a = sqrt 5). Loss gradient wrt W: -M + noise (fixed signal
    M, per-entry SNR rho_W). Progress f(t) = <B A, M>/|M|. Adam on A and B (lr), 200 steps."""
    dout, r, din, T = 64, 8, 2048, 200
    bound = np.sqrt(2 / 6) * np.sqrt(3 / din)
    A0 = rng.uniform(-bound, bound, (r, din))
    M = rng.standard_normal((dout, din))
    M /= np.linalg.norm(M)
    sigW = 1.0 / np.sqrt(dout * din)
    out = {"rms_A0": float(A0.std())}
    for rhoW in (0.05, 0.3):
        curves = {}
        for lr in (1e-5, 4e-5, 1e-4, 6e-4):
            prog = np.zeros(T)
            for rep in range(2):
                Bm, Am = np.zeros((dout, r)), A0.copy()
                mB, vB, mA, vA = (np.zeros_like(Bm), np.zeros_like(Bm), np.zeros_like(Am), np.zeros_like(Am))
                for t in range(1, T + 1):
                    GW = -rhoW * sigW * M * np.sqrt(dout * din) + sigW * rng.standard_normal((dout, din))
                    gB, gA = GW @ Am.T, Bm.T @ GW
                    for P, g, mm, vv in ((Bm, gB, mB, vB), (Am, gA, mA, vA)):
                        mm *= B1; mm += (1 - B1) * g
                        vv *= B2; vv += (1 - B2) * g * g
                        P -= lr * (mm / (1 - B1 ** t)) / (np.sqrt(vv / (1 - B2 ** t)) + AEPS) + lr * 0.01 * P
                    prog[t - 1] += np.sum((Bm @ Am) * M) / 2
            curves[lr] = prog
        ref = curves[1e-4]
        res = {}
        for lr, c in curves.items():
            if lr >= 1e-4:
                continue
            tt = int(round(T * lr / 1e-4))
            res[f"lr={lr}"] = {"progress_r200": float(c[-1]), "formal_at_rescaled_round": tt,
                               "formal_progress_at_rescaled_round": float(ref[tt - 1]),
                               "rescaling_ratio": float(c[-1] / ref[tt - 1])}
        lin = ref[19] / 20                      # early slope of the formal-lr curve
        res["formal_lr1e-4_progress_r50_r100_r200"] = [float(ref[49]), float(ref[99]), float(ref[-1])]
        res["formal_superlinearity_r200_over_linear_extrap"] = float(ref[-1] / (lin * 200))
        res["lr6e-4_progress_r33_vs_formal_r200"] = [float(curves[6e-4][32]), float(ref[-1])]
        out[f"rhoW={rhoW}"] = res
        out[f"rhoW={rhoW}_curves"] = {str(k): v[::10].tolist() for k, v in curves.items()}
    return out


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    real = json.load(open(mc.OUT / "real_logs.json", encoding="utf-8"))["ddpo_kl_dynamics"]
    res = {"A_drift_vs_random_walk": part_a(rng), "B_timesteps_T14": part_b(rng),
           "C_kl_ou_T11_T12_T13": part_c(rng, real), "D_spike_amplification": part_d(rng), "E_lora_time_rescaling": part_e(rng)}
    mc.write_json("mc_adam_drift", res, SEED, mc.SYN, t0)
    p = mc.plt()
    fig, ax = p.subplots(1, 2, figsize=(10, 3.6))
    A = res["A_drift_vs_random_walk"]
    rhos = [float(k.split("=")[1]) for k in A if k.startswith("rho=")]
    ax[0].loglog(rhos, [A[f"rho={r}"]["drift_per_coord_over_lr"] for r in rhos], "o", label="MC drift")
    ax[0].loglog(rhos, [A[f"rho={r}"]["theory_drift"] for r in rhos], "-", label=r"$T\rho/\sqrt{1+\rho^2}$")
    ax[0].loglog(rhos, [A[f"rho={r}"]["rw_sd_over_lr"] for r in rhos], "s", label="MC random walk sd")
    ax[0].loglog(rhos, [A[f"rho={r}"]["theory_rw"] for r in rhos], "--", label=r"$\sqrt{T/(1+\rho^2)}$")
    ax[0].set_xlabel("per-coordinate SNR rho"); ax[0].set_ylabel("displacement / lr (T = 200)"); ax[0].legend(fontsize=7)
    E = res["E_lora_time_rescaling"]["rhoW=0.3_curves"]
    for k, v in E.items():
        lr = float(k)
        tt = np.arange(1, 201, 10)
        ax[1].plot(tt * lr / 1e-4, v, label=f"lr {lr:g}")
    ax[1].set_xlabel("rescaled round t*lr/1e-4"); ax[1].set_ylabel("progress <BA, M>"); ax[1].set_xlim(0, 200)
    ax[1].set_title("LoRA under Adam: time rescaling (synthetic)"); ax[1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(mc.OUT / "mc_adam_drift.png"); p.close(fig)
    print(f"mc_adam_drift done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
