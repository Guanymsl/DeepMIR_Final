"""MATH §7 (Study 5): LCB reward R' = mu - kappa sigma under group-standardised advantages. SYNTHETIC MONTE CARLO,
not training evidence.

Within a group, mu_i (MC mean) and sigma_i (MC sd) vary; rho_W = sd_within(sigma)/sd_within(mu), r_ms = their
within-group correlation. Reports corr(A(R'), A(mu)), the fraction of groups whose winner changes, the NFT weight
change |r' - r|, and the incentive along a 'hack' feature h that raises mu by b h and sigma by s h: d/dh = b - kappa s.
"""
from __future__ import annotations

import time

import numpy as np

import mc_common as mc

SEED = 99


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    n, G = 20000, 4
    res = {}
    for rho_w in (0.017, 0.05, 0.1, 0.3, 1.0):
        for r_ms in (-0.5, 0.0, 0.5):
            mu = rng.standard_normal((n, G))
            sig_dev = r_ms * mu + np.sqrt(1 - r_ms ** 2) * rng.standard_normal((n, G))
            sig = 1.0 + rho_w * sig_dev                     # sd_within(sigma) = rho_w sd_within(mu)
            for kappa in (1.0,):
                A0 = mc.adv_group_std(mu)
                A1 = mc.adv_group_std(mu - kappa * sig)
                res[f"rhoW={rho_w},r_ms={r_ms},kappa={kappa}"] = {
                    "corr_A_lcb_vs_A_mu": float(np.corrcoef(A0.ravel(), A1.ravel())[0, 1]),
                    "frac_groups_winner_changes": float(np.mean(A0.argmax(1) != A1.argmax(1))),
                    "mean_abs_nft_r_change": float(np.mean(np.abs(A1 - A0)) / 10),
                    "theory_effective_reward_tilt": f"mu - kappa sigma: within-group slope 1 - kappa r_ms rho_w = {1 - kappa * r_ms * rho_w:.3f}"}
    res["hack_incentive"] = {"formula": "d E[R']/dh = b - kappa s; LCB removes the incentive iff s > b / kappa",
                             "note": "s is the MC-dropout sd increase per unit hack; MC dropout cannot see a systematic "
                                     "bias shared by all dropout masks (e.g. a learned low-pass preference)"}
    res["prior_real_evidence_old_RM_rho_W"] = 0.0166
    mc.write_json("mc_lcb", res, SEED, mc.SYN, t0)
    print(f"mc_lcb done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
