"""Study 1: Monte Carlo check of the fixed-rollout trade-off  MSE(G) = (G/N)[Vb + Vw/(G-1)],  G* = 1 + sqrt(Vw/Vb).

Model (linear-Gaussian score model, advlib.ScoreModel conventions, q = 1): per update B = N/G fresh prompts,
w_p = normalise(sqrt(rho) w0 + sqrt(1-rho) xi_p), sigma_p^2 ~ Scaled-Inv-chi2(d0 = 16, 0.123), S ~ N(0, I_D),
r = sigma_p w_p . S.  Population targets: g_A = E[sigma] E[w_p] (raw objective), g_Z = E[w_p] (standardised).
LOO is unbiased for g_A; current / kappa_G is (eps -> 0) unbiased for g_Z under joint Gaussianity.
Predictions use Vb = tr Var_p(grad J_p) (computed from 2e6 prompt draws) and the fourth-moment-corrected
per-sample noise Vw = E[sigma^2] (D + 2) (LOO) and T = D + 2 (current, per unit sigma).
Output: results/gstar_mc.json.   Run: python gstar_mc.py   (about 2 min)
"""
import json
import math
import time
from pathlib import Path

import numpy as np

import glib
from glib import L

OUT = Path(__file__).resolve().parent / "results"
N = 32
GS = [2, 4, 8, 16, 32]
D0, S0SQ = 16.0, 0.123
CONFIGS = [(4, 0.0), (4, 0.7), (4, 0.9), (4, 0.97), (4, 0.995), (16, 0.0), (16, 0.97)]
N_UPD, CHUNK = 40_000, 5_000


def prompt_moments(D, rho, rng, n=2_000_000):
    sig = np.sqrt(L.sample_sigma2(n, D0, S0SQ, rng))
    xi = rng.standard_normal((n, D)) / math.sqrt(D)
    w = math.sqrt(rho) * np.eye(D)[0][None, :] + math.sqrt(1 - rho) * xi
    w /= np.linalg.norm(w, axis=1, keepdims=True)
    Ew = w.mean(0)
    gJ = sig[:, None] * w
    gA = gJ.mean(0)
    VbA = float(((gJ - gA) ** 2).sum(1).mean())
    VbZ = float(((w - Ew) ** 2).sum(1).mean())
    return {"Ew": Ew, "gA": gA, "VbA": VbA, "VbZ": VbZ, "Esig2": float((sig ** 2).mean()), "Esig": float(sig.mean())}


def simulate(D, rho, G, mom, rng):
    B = N // G
    se_loo, se_cur = [], []
    k = L.kappa(G)
    for _ in range(N_UPD // CHUNK):
        sig = np.sqrt(L.sample_sigma2(CHUNK * B, D0, S0SQ, rng)).reshape(CHUNK, B)
        xi = rng.standard_normal((CHUNK, B, D)) / math.sqrt(D)
        w = math.sqrt(rho) * np.eye(D)[0][None, None, :] + math.sqrt(1 - rho) * xi
        w /= np.linalg.norm(w, axis=2, keepdims=True)
        S = rng.standard_normal((CHUNK, B, G, D))
        r = sig[:, :, None] * np.einsum("ubgd,ubd->ubg", S, w)
        R2 = r.reshape(-1, G)
        A_loo = L.loo(R2).reshape(CHUNK, B, G)
        A_cur = L.current(R2).reshape(CHUNK, B, G)
        g_loo = L.update_gradients(A_loo, S)
        g_cur = L.update_gradients(A_cur, S) / k
        se_loo.append(((g_loo - mom["gA"]) ** 2).sum(1))
        se_cur.append(((g_cur - mom["Ew"]) ** 2).sum(1))
    a, c = np.concatenate(se_loo), np.concatenate(se_cur)
    return {"mse_loo": float(a.mean()), "mse_loo_se": float(a.std(ddof=1) / math.sqrt(a.size)),
            "mse_cur": float(c.mean()), "mse_cur_se": float(c.std(ddof=1) / math.sqrt(c.size))}


def main():
    t0 = time.time()
    OUT.mkdir(exist_ok=True)
    rng = np.random.default_rng(31415)
    res = []
    for D, rho in CONFIGS:
        mom = prompt_moments(D, rho, rng)
        Vw = mom["Esig2"] * (D + 2)
        T = D + 2
        row = {"D": D, "rho_w": rho, "N": N, "VbA": mom["VbA"], "VbZ": mom["VbZ"], "Vw": Vw, "T": T,
               "ratio_Vw_Vb": Vw / mom["VbA"], "gstar_loo_continuous": glib.gstar_loo(Vw / mom["VbA"]),
               "gstar_loo_integer": glib.gstar_integer_loo(Vw / mom["VbA"]),
               "gstar_current_integer": glib.gstar_current(mom["VbZ"], T), "byG": []}
        for G in GS:
            sim = simulate(D, rho, G, mom, rng)
            sim.update({"G": G, "pred_loo": float(glib.mse_fixed_N_loo(G, N, mom["VbA"], Vw)),
                        "pred_cur": float(glib.mse_fixed_N_current(G, N, mom["VbZ"], T)[0])})
            row["byG"].append(sim)
        row["best_G_mc_loo"] = min(row["byG"], key=lambda s: s["mse_loo"])["G"]
        row["best_G_mc_cur"] = min(row["byG"], key=lambda s: s["mse_cur"])["G"]
        row["best_G_pred_loo_grid"] = min(row["byG"], key=lambda s: s["pred_loo"])["G"]
        row["best_G_pred_cur_grid"] = min(row["byG"], key=lambda s: s["pred_cur"])["G"]
        res.append(row)
        print(D, rho, "Vw/Vb=%.1f G*=%.2f bestMC(loo,cur)=%d,%d bestPred=%d,%d  %.0fs" % (
            row["ratio_Vw_Vb"], row["gstar_loo_continuous"], row["best_G_mc_loo"], row["best_G_mc_cur"],
            row["best_G_pred_loo_grid"], row["best_G_pred_cur_grid"], time.time() - t0), flush=True)
        for s in row["byG"]:
            print("   G=%2d loo %.4f (pred %.4f)  cur %.4f (pred %.4f)" % (s["G"], s["mse_loo"], s["pred_loo"], s["mse_cur"], s["pred_cur"]))
    with open(OUT / "gstar_mc.json", "w", encoding="utf8") as f:
        json.dump({"script": "gstar_mc.py", "seconds": time.time() - t0, "rows": res}, f, indent=1, default=L.json_default)


if __name__ == "__main__":
    main()
