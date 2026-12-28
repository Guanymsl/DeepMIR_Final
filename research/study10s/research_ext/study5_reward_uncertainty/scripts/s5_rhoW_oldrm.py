"""Within-group variation ratio rho_W = mean over prompts of SD_within(sigma_hat) / SD_within(r_hat) for the old RM's
MC-dropout sigma (the quantity that decides whether an uncertainty penalty can act under group normalisation, T1).
Also for random G = 4 subgroups. Aggregates only. Usage: python s5_rhoW_oldrm.py"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import s5_real_oldrm as R  # noqa: E402

D, gid, instr, _ = R.load_pool()
out = {"label": "REAL-DATA old RM MC dropout (T = 64), A0 10-s pool; aggregates only"}
for tag, mask in (("instr10", instr), ("all20", np.ones_like(instr, bool))):
    ratios, ratios_g4 = [], []
    rng = np.random.default_rng(0)
    for g in np.unique(gid[mask]):
        m = mask & (gid == g)
        s, r = D["mc_sd"][m], D["R_det"][m]
        ratios.append(float(np.std(s) / np.std(r)))
        idx = np.where(m)[0]
        for _ in range(500):
            sub = rng.choice(idx, 4, replace=False)
            if np.std(D["R_det"][sub]) > 0:
                ratios_g4.append(float(np.std(D["mc_sd"][sub]) / np.std(D["R_det"][sub])))
    out[tag] = {"rho_W_mean_over_prompts": float(np.mean(ratios)), "rho_W_range": [float(min(ratios)), float(max(ratios))],
                "rho_W_G4_subgroups_median": float(np.median(ratios_g4)),
                "rho_W_G4_subgroups_q90": float(np.quantile(ratios_g4, 0.9))}
(HERE.parent / "results/s5_rhoW_oldrm.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
