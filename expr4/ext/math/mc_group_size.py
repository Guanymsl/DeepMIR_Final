"""MATH §3 (Study 1, group size). SYNTHETIC MONTE CARLO, not training evidence.

1. Moments of the group_std advantage vs G for normal, Student-t3 and the empirical M3 residual shape (real logs):
   c_G = E[A_i z_i] (signal attenuation), E[A^2], sigma E[1/s_pop] (Jensen bias of 1/s), ESS_G = G c_G^2 / E[A^2].
2. Gradient SNR of the group estimator vs G in a linear feature model; theory SNR ∝ G c_G^2 / E[A^2].
3. Adam with a fixed rollout budget (800 = T15-T18, T21-T24) and fixed rounds (200 = T19/T20): drift along the
   true direction and random-walk spread for a DDPO-like (low) and an NFT-like (higher) per-round SNR.
"""
from __future__ import annotations

import json
import time

import numpy as np

import mc_common as mc

SEED = 31415
GS = (2, 3, 4, 8, 16, 32)


def draw(kind, size, rng, pool=None):
    if kind == "normal":
        return rng.standard_normal(size)
    if kind == "t3":
        return rng.standard_t(3, size) / np.sqrt(3.0)
    if kind == "t5":
        return rng.standard_t(5, size) / np.sqrt(5 / 3)
    return rng.choice(pool, size=size, replace=True)


def moments(rng, pools, n=200000):
    out = {}
    for kind in ("normal", "t5", "t3", "empirical_ddpo", "empirical_nft_r1_150"):
        pool = pools.get(kind.replace("empirical_", ""), None)
        res = {}
        for G in GS:
            z = draw(kind if pool is None else "emp", (n, G), rng, pool)
            z = (z - (pool.mean() if pool is not None else 0)) / (pool.std() if pool is not None else 1)
            A = mc.adv_group_std(z)
            s = z.std(1)
            inv = 1.0 / (s + mc.EPS)
            c = float((A * z).mean())
            ea2 = float((A * A).mean())
            res[f"G={G}"] = {"c_G": c, "E_A2": ea2, "ESS": G * c * c / ea2, "ESS_over_G": c * c / ea2,
                             "sigma_E_inv_s_eps1e-4": float(inv.mean()), "sigma_median_inv_s": float(np.median(inv)),
                             "theory_c_G_normal": mc.c_G(G), "theory_sigma_E_inv_s_normal": mc.E_inv_s_pop(G),
                             "frac_absA_clipped": float(np.mean(np.abs(A) >= 5 - 1e-9))}
        out[kind] = res
    return out


def grad_snr(rng, pools, D=200, a=0.5, n=20000):
    """phi_i = a z_i u + xi_i; g = mean_i A_i phi_i; SNR = (E g.u)^2 / (E|g|^2 - (E g.u)^2)."""
    u = np.zeros(D); u[0] = 1.0
    out = {}
    for kind in ("normal", "t3", "empirical_ddpo"):
        pool = pools.get("ddpo") if kind.startswith("emp") else None
        res = {}
        for G in GS:
            z = draw(kind if pool is None else "emp", (n, G), rng, pool)
            if pool is not None:
                z = (z - pool.mean()) / pool.std()
            A = mc.adv_group_std(z)
            gu = (A * (a * z + rng.standard_normal((n, G)))).mean(1)
            # orthogonal part: sum of A_i xi_i / G with xi iid N(0, I_{D-1}); its squared norm has mean (D-1) E[sum A^2]/G^2
            perp2 = (D - 1) * (A * A).sum(1) / G ** 2
            sig2 = gu.mean() ** 2
            res[f"G={G}"] = {"snr": float(sig2 / (np.mean(gu ** 2) + perp2.mean() - sig2))}
        base = res["G=4"]["snr"]
        for G in GS:
            th = G * mc.c_G(G) ** 2 / (4 * mc.c_G(4) ** 2)
            res[f"G={G}"].update({"snr_ratio_vs_G4": res[f"G={G}"]["snr"] / base, "theory_ratio_normal": th})
        out[kind] = res
    return out


def adam_budget(rng, D=300, reps=40):
    """Adam on a linear objective with group-standardised gradient estimates. Per-sample feature phi = a z u + xi,
    u = ones/sqrt(D) so every coordinate carries signal. rho4 = per-coordinate SNR of one G = 4 round."""
    u = np.ones(D) / np.sqrt(D)
    out = {}
    for regime, rho4 in (("ddpo_like_rho4=0.02", 0.02), ("nft_like_rho4=0.15", 0.15)):
        a = rho4 * np.sqrt(D) / (2 * mc.c_G(4))          # per-coord signal a c_4/sqrt(D), noise 1/2 at G = 4
        res = {}
        plans = [(G, 800 // G, "budget800") for G in GS] + [(8, 200, "rounds200")]
        for G, N, tag in plans:
            drift, perp = [], []
            for _ in range(reps):
                x = np.zeros(D); m = np.zeros(D); v = np.zeros(D)
                for t in range(1, N + 1):
                    z = rng.standard_normal(G)
                    A = mc.adv_group_std(z[None])[0]
                    phi = a * z[:, None] * u[None, :] + rng.standard_normal((G, D))
                    g = -(A[:, None] * phi).mean(0)             # loss gradient (ascent on the objective)
                    m = 0.9 * m + 0.1 * g; v = 0.999 * v + 0.001 * g * g
                    x -= (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)   # lr = 1
                drift.append(x @ u); perp.append(np.linalg.norm(x - (x @ u) * u))
            rhoG = rho4 * np.sqrt(G * mc.c_G(G) ** 2 / (4 * mc.c_G(4) ** 2))
            res[f"{tag}_G={G}_N={N}"] = {"drift_along_u": float(np.mean(drift)), "drift_sd": float(np.std(drift)),
                                         "random_walk_norm": float(np.mean(perp)),
                                         "theory_drift": float(N * rhoG / np.sqrt(1 + rhoG ** 2) * np.sqrt(D)),
                                         "theory_rw_norm": float(np.sqrt(N * (D - 1) / (1 + rhoG ** 2))),
                                         "drift_over_rw": float(np.mean(drift) / np.mean(perp))}
        ref = res["budget800_G=4_N=200"]["drift_along_u"]
        for k in res:
            res[k]["drift_ratio_vs_formal_G4"] = res[k]["drift_along_u"] / ref
        out[regime] = res
    out["theory_budget_drift_factor_c_G_over_sqrtG"] = {f"G={G}": mc.c_G(G) / np.sqrt(G) for G in GS}
    return out


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    pj = json.load(open(mc.OUT / "real_logs_empirical_pool.json", encoding="utf-8"))["pools"]
    pools = {"ddpo": np.array(pj["ddpo"]["z"]), "nft_r1_150": np.array(pj["nft_r1_150"]["z"])}
    res = {"moments": moments(rng, pools), "gradient_snr": grad_snr(rng, pools), "adam_budget": adam_budget(rng),
           "e_N_normal": {f"N={N}": mc.e_N(N) for N in (1, 2, 4, 8, 16, 32)}}
    mc.write_json("mc_group_size", res, SEED, mc.SYN, t0)
    p = mc.plt()
    fig, ax = p.subplots(1, 2, figsize=(10, 3.6))
    for kind in res["moments"]:
        ax[0].plot(GS, [res["moments"][kind][f"G={G}"]["ESS_over_G"] for G in GS], "o-", label=kind)
    ax[0].plot(GS, [mc.c_G(G) ** 2 for G in GS], "k--", lw=.8, label="normal theory $c_G^2$")
    ax[0].set_xscale("log", base=2); ax[0].set_xlabel("G"); ax[0].set_ylabel("ESS / G"); ax[0].legend(fontsize=7)
    for regime, rr in res["adam_budget"].items():
        if not isinstance(rr, dict) or "budget800_G=4_N=200" not in rr:
            continue
        ax[1].plot(GS, [rr[f"budget800_G={G}_N={800 // G}"]["drift_ratio_vs_formal_G4"] for G in GS], "o-", label=regime)
    ax[1].plot(GS, [mc.c_G(G) / np.sqrt(G) / (mc.c_G(4) / 2) for G in GS], "k--", lw=.8, label="low-SNR theory")
    ax[1].plot(GS, [4 / G for G in GS], "k:", lw=.8, label="high-SNR limit 4/G")
    ax[1].set_xscale("log", base=2); ax[1].set_xlabel("G (800 rollouts)"); ax[1].set_ylabel("drift / drift(G=4)")
    ax[1].legend(fontsize=7); fig.tight_layout(); fig.savefig(mc.OUT / "mc_group_size.png"); p.close(fig)
    print(f"mc_group_size done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
