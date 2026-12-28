"""Study 1, real logs (old RM, 30-s; anonymised exports) + the 10-s pool timing -> cost model.

Inputs (no ids): ../../math/data/trainlog_noids.csv (per-update gradient_norm, update_seconds, peak_vram_gib, G);
../../results_private/A0_pool_eval/per_clip.csv (only the inference_s and gen_gpu columns are read).
GPU of the 30-s lanes is not recorded in the export; lanes differ in speed, so every timing comparison is lane-matched.

1  timing vs G: G screens (G = 2 lane0, 8 lane1, 16 lane2; 160 samples each) vs the standard-NFT G = 4 screens
   (screen_A3_s42_lane0/1/2, same seed, 40 updates = 160 samples) on the same lane -> two-point fit T = c0 + c1 G.
2  VRAM vs G (B = 1 path) and the B = 8 x G = 4 batch path.
3  gradient-norm scaling: y(G) = E||g_hat||^2 = kappa_G^2 A + C/G (B = 1, current estimator; Study 1 RECORD.md
   section 5); weighted LS fit, bootstrap over updates (2,000) -> CI of A, C; implied noise scale C/A and lower
   bound on the fixed-rollout G* (glib.gstar_current with VbZ <= A).
4  cost model for 10-s on the RTX 5070 Ti: generation 1.48 s/clip measured; everything else EXTRAPOLATED.
Output: results/real_logs_G.json.   Run: python real_logs_G.py   (about 30 s)
"""
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

import glib
from glib import L

HERE = Path(__file__).resolve().parent
B10 = HERE.parents[1]
TRAINLOG = B10 / "math" / "data" / "trainlog_noids.csv"
PER_CLIP = B10 / "results_private" / "A0_pool_eval" / "per_clip.csv"
OUT = HERE / "results"
G_RUNS = {2: "screen_G_2_s42_lane0", 8: "screen_G_8_s42_lane1", 16: "screen_G_16_s42_lane2"}
G4_RUNS = {0: "screen_A3_s42_lane0", 1: "screen_A3_s42_lane1", 2: "screen_A3_s42_lane2"}
LANE_OF = {2: 0, 8: 1, 16: 2}


def timing(t):
    out = {}
    for G, run in G_RUNS.items():
        lane = LANE_OF[G]
        sG = t[t.run == run].update_seconds
        s4 = t[t.run == G4_RUNS[lane]].update_seconds
        TG, T4 = float(sG.median()), float(s4.median())
        c1 = (TG - T4) / (G - 4)
        out[G] = {"lane": lane, "n_updates_G": int(len(sG)), "n_updates_G4": int(len(s4)), "median_T_G": TG,
                  "median_T_4": T4, "ratio_TG_T4": TG / T4, "ratio_G_over_4": G / 4, "c1_s_per_clip": c1,
                  "c0_s_per_update": T4 - 4 * c1, "per_clip_G": TG / G, "per_clip_4": T4 / 4}
    lanes4 = t[t.run.str.startswith("screen_") & t.run.str.contains("_s42_lane") & (t.G == 4)]
    lane_med = lanes4.assign(lane=lanes4.run.str[-1].astype(int)).groupby(["lane", "run"]).update_seconds.median()
    out["G4_screen_lane_medians"] = {int(l): [float(lane_med[l].min()), float(lane_med[l].max())] for l in (0, 1, 2)}
    ddpo = t[t.run.str.contains("ddpo", case=False) & (t.G == 4)].update_seconds
    nft4 = t[~t.run.str.contains("ddpo", case=False) & (t.G == 4)].update_seconds
    out["all_G4_median_seconds"] = {"ddpo": float(ddpo.median()), "nft": float(nft4.median()), "n_ddpo": int(len(ddpo)),
                                    "n_nft": int(len(nft4))}
    return out


def vram(t):
    out = {}
    for G in sorted(t.G.unique()):
        v = t[t.G == G].peak_vram_gib
        out[int(G)] = {"median": float(v.median()), "max": float(v.max()), "n": int(len(v)),
                       "path": "B=8 x G=4 batch rounds" if G == 32 else "B=1"}
    return out


def gradnorm(t, n_boot=2000, seed=0, robust=False):
    """robust=False: y = mean of squared norms (the model quantity); robust=True: y = (median norm)^2, which equals
    E||g||^2 up to O(1/dim) for a concentrated high-dimensional noise vector and resists the heavy right tail."""
    rng = np.random.default_rng(seed)
    data = {G: t[t.run == run].gradient_norm.to_numpy() ** 2 for G, run in G_RUNS.items()}
    data[4] = np.concatenate([t[t.run == r].gradient_norm.to_numpy() ** 2 for r in G4_RUNS.values()])
    Gs = np.array(sorted(data))
    k2 = np.array([L.kappa(int(g)) ** 2 for g in Gs])
    stat = (lambda v: np.median(v)) if robust else (lambda v: v.mean())

    def fit(ys):
        y = np.array([stat(ys[g]) for g in Gs])
        se2 = np.array([ys[g].var(ddof=1) / len(ys[g]) for g in Gs])
        X = np.column_stack([k2, 1 / Gs])
        W = np.diag(1 / se2)
        beta = np.linalg.solve(X.T @ W @ X, X.T @ W @ y)
        return beta, y

    (A, C), y = fit(data)
    boots = np.array([fit({g: rng.choice(v, size=len(v), replace=True) for g, v in data.items()})[0] for _ in range(n_boot)])
    A_hi = float(np.quantile(boots[:, 0], 0.975))
    A_lo = float(np.quantile(boots[:, 0], 0.025))
    C_ci = [float(np.quantile(boots[:, 1], 0.025)), float(np.quantile(boots[:, 1], 0.975))]
    # noise-dominated check: per-update SNR = kappa^2 A / (C/G); simple 1/sqrt(G) prediction of the norm ratios
    norm_ratio_obs = float(math.sqrt(data[2].mean() / data[16].mean()))
    out = {"G": Gs.tolist(), "n_updates": {int(g): int(len(data[g])) for g in Gs},
           "mean_sq_norm": {int(g): float(v) for g, v in zip(Gs, y)},
           "median_norm": {int(g): float(np.median(np.sqrt(data[g]))) for g in Gs},
           "fit_A": float(A), "fit_C": float(C), "A_ci95": [A_lo, A_hi], "C_ci95": C_ci,
           "A_over_C_upper": A_hi / C, "norm_ratio_G2_over_G16_obs": norm_ratio_obs,
           "norm_ratio_pred_pure_noise": math.sqrt(8.0),
           "snr_per_update_upper": {int(g): A_hi * L.kappa(int(g)) ** 2 / (C / g) for g in Gs}}
    if A_hi > 0:
        out["noise_scale_C_over_A_lower"] = C / A_hi
        out["gstar_fixed_rollouts_lower_bound"] = glib.gstar_current(A_hi, C)
    return out


def adv_bounds(t):
    out = {}
    for G, run in G_RUNS.items():
        a = np.concatenate([np.array(json.loads(x)) for x in t[t.run == run].global_advantage])
        out[G] = {"max_abs_a": float(np.abs(a).max()), "samuelson": math.sqrt(G - 1), "n": int(a.size)}
    return out


def gen_timing():
    d = pd.read_csv(PER_CLIP, usecols=["inference_s", "gen_gpu", "duration_s"])
    s = d.inference_s
    return {"n_clips": int(len(s)), "mean": float(s.mean()), "sd": float(s.std(ddof=1)), "min": float(s.min()),
            "max": float(s.max()), "median": float(s.median()), "gpu": sorted(d.gen_gpu.unique().tolist()),
            "duration_s": sorted(d.duration_s.unique().tolist()),
            "note": "base model (A0), sequential single-seed generation, 50 steps; LoRA/DDPO-trajectory overhead not measured"}


def cost_tables(t_gen):
    scen = {"low": (0.5, 0.0), "mid": (1.5, 0.5), "high": (3.0, 0.9)}   # (t_other s/clip, c0 s/update)
    out = {}
    for name, (to, c0) in scen.items():
        out[name] = {"t_gen": t_gen, "t_other": to, "c0": c0,
                     "B1_N640": glib.budget_table([2, 4, 8, 16, 32], 640, t_gen, to, c0, B=1),
                     "B1_N2560": glib.budget_table([2, 4, 8, 16, 32], 2560, t_gen, to, c0, B=1),
                     "fixedN32_N2560": [glib.budget_table([G], 2560, t_gen, to, c0, B=32 // G)[0] for G in (2, 4, 8, 16, 32)]}
    return out


def main():
    t0 = time.time()
    OUT.mkdir(exist_ok=True)
    t = pd.read_csv(TRAINLOG)
    g = gen_timing()
    rep = {"script": "real_logs_G.py", "label": "REAL-DATA old RM 30-s logs (timing/VRAM/gradient norm) + 10-s pool timing",
           "timing_30s": timing(t), "vram_30s": vram(t), "gradnorm_30s": gradnorm(t),
           "gradnorm_30s_robust_median": gradnorm(t, robust=True), "adv_bounds_30s": adv_bounds(t),
           "gen_timing_10s": g, "cost_model_10s_EXTRAPOLATED": cost_tables(g["mean"])}
    rep["seconds"] = time.time() - t0
    with open(OUT / "real_logs_G.json", "w", encoding="utf8") as f:
        json.dump(rep, f, indent=1, default=L.json_default)
    print(json.dumps({k: rep[k] for k in ("gradnorm_30s_robust_median", "adv_bounds_30s", "gen_timing_10s")},
                     indent=1, default=L.json_default))


if __name__ == "__main__":
    main()
