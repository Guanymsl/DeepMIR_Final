"""MC for E6 optimal pooling strength (SYNTHETIC). Prompts with sigma_p = exp(tau z_p); G rewards per prompt, B prompts.
Scale estimate s_rho^2 = (1-rho) s_g^2 + rho s_pool^2 (unbiased variances). Criterion: E[(log s_rho - log sigma_p)^2]
(error of the per-prompt standardisation weight, the right criterion only if the estimand is the per-prompt
standardised objective). Compare MC-optimal rho with the first-order formula (delta method and exact-trigamma variants)."""
import numpy as np, json
from scipy.special import polygamma
from pathlib import Path
rng = np.random.default_rng(7)
out = []
for G, B in ((4, 8), (4, 32), (8, 8)):
    for tau in (0.0, 0.058, 0.2, 0.5):
        n = 200000
        sig = np.exp(tau * rng.normal(size=(n, B)))
        R = rng.normal(size=(n, B, G)) * sig[..., None]
        sg2 = R.var(-1, ddof=1); sp2 = sg2.mean(-1, keepdims=True)
        rhos = np.linspace(0, 1, 101)
        mse = [float(np.mean((0.5 * np.log((1 - r) * sg2 + r * sp2) - np.log(sig)) ** 2)) for r in rhos]
        r_mc = float(rhos[int(np.argmin(mse))])
        vg_delta = 1 / (2 * (G - 1)); vg_exact = float(polygamma(1, (G - 1) / 2)) / 4
        def rho_star(vg): vp = vg / B; return vg / (tau ** 2 + vg + vp)
        out.append({"G": G, "B": B, "tau": tau, "rho_mc": r_mc, "rho_formula_delta": round(rho_star(vg_delta), 3),
                    "rho_formula_trigamma": round(rho_star(vg_exact), 3), "mse_at_mc": round(min(mse), 4),
                    "mse_rho0": round(mse[0], 4), "mse_rho1": round(mse[-1], 4)})
        print(out[-1])
Path(__file__).resolve().parents[1].joinpath("results/mc_pooling.json").write_text(json.dumps(out, indent=1))
