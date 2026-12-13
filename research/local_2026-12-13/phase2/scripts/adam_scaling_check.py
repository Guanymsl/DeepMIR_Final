"""Numeric test for math/R2_adam_drift.md: Adam displacement under stationary gradient statistics
grows like lr^2 [rho^2 N^2 + (1 - rho^2) N]; local log-log slope in [1, 2]; feedback gives slope > 2.
Pure numpy simulation (SYNTHETIC). Output: results/adam_scaling_check.json"""
import json
from pathlib import Path

import numpy as np


def adam_path(mu, sigma, N, lr=1e-4, b1=0.9, b2=0.999, eps=1e-8, D=4000, scale=None, seed=0):
    """scale: optional per-step gradient-magnitude multiplier (e.g. the logged gradient-norm profile)."""
    rng = np.random.default_rng(seed)
    th = np.zeros(D); m = np.zeros(D); v = np.zeros(D); dev = []
    for t in range(1, N + 1):
        g = (mu + sigma * rng.standard_normal(D)) * (1.0 if scale is None else scale[t - 1])
        m = b1 * m + (1 - b1) * g; v = b2 * v + (1 - b2) * g * g
        th -= lr * (m / (1 - b1 ** t)) / (np.sqrt(v / (1 - b2 ** t)) + eps)
        dev.append(float(np.mean(th ** 2)))
    return np.array(dev)


def slope(dev, lo, hi):
    n = np.arange(1, len(dev) + 1)
    s = (n >= lo) & (n <= hi)
    return float(np.polyfit(np.log(n[s]), np.log(dev[s]), 1)[0])


def main():
    out = {"note": "synthetic Adam simulation; D=4000 independent coordinates; dev = mean squared displacement"}
    lr = 1e-4
    rows = []
    for rho in (0.0, 0.05, 0.1, 0.2, 0.5, 0.9):
        mu, sigma = rho, np.sqrt(1 - rho ** 2)
        d = adam_path(mu, sigma, 80, lr=lr)
        N = np.arange(1, 81)
        pred = lr ** 2 * (rho ** 2 * N ** 2 + (1 - rho ** 2) * N)
        rows.append({"rho": rho, "slope_10_80": slope(d, 10, 80), "slope_20_80": slope(d, 20, 80),
                     "ratio_obs_pred_at_80": float(d[-1] / pred[-1]), "ratio_obs_pred_at_10": float(d[9] / pred[9]),
                     "pred_local_slope_at_40": float((2 * rho ** 2 * 40 + (1 - rho ** 2)) / (rho ** 2 * 40 + (1 - rho ** 2)))})
    out["stationary"] = rows
    # Adam second-moment lag: drive the simulation with each arm's logged gradient-norm profile
    r2 = json.loads(Path(__file__).resolve().parents[1].joinpath("results/r2_offline.json").read_text())
    fb = []
    for arm in ("R1_A3", "R1_A6", "R2_A3", "R2_A6", "R2lr_A3", "R2lr_A6"):
        gn = np.array(r2[arm]["gn"]); N = len(gn)
        amp = gn / np.sqrt(np.cumsum(gn ** 2) / np.arange(1, N + 1))  # |g_t| / rms(g_1..g_t): Adam step inflation proxy
        for rho in (0.2, 0.9):
            d = adam_path(rho, np.sqrt(1 - rho ** 2), N, lr=lr, scale=gn / gn[0])
            d0 = adam_path(rho, np.sqrt(1 - rho ** 2), N, lr=lr)
            fb.append({"arm": arm, "rho": rho, "N": N, "gn_growth": float(gn[-1] / gn[0]), "amp_last": float(amp[-1]), "amp_max": float(amp.max()),
                       "slope_profile": slope(d, 2, N), "slope_flat": slope(d0, 2, N), "dev_ratio_profile_over_flat": float(d[-1] / d0[-1])})
    out["gn_profile"] = fb
    Path(__file__).resolve().parents[1].joinpath("results/adam_scaling_check.json").write_text(json.dumps(out, indent=1))
    for r in rows:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
    for r in fb:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})


if __name__ == "__main__":
    main()
