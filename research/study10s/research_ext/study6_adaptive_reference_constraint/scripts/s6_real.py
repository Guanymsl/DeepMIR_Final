"""Study 6 real-data offline analysis (old RM, 30-s logs; descriptive). Aggregates only.

F1  Free drift of the global NFT deviation: excess = D - run floor vs update and lr (A3 = NFT_standard family, plus
    A6 for the controller plant). Log-log exponents, lr*t collapse.
F2  Controller replay on logged deviations of the three controlled runs (PDA6: dual_reference_v2; PD3A6, M23A6:
    dual_reference_v3; all act on the GLOBAL deviation): reconstructed c_u, activation, overshoot, band occupancy,
    anti-windup freezes, final-20 mean vs median.
F3  Measurement noise of the per-update logged deviation (active phase): log-residual SD around a rolling median;
    predicted mean/median ratio for a median-tracking controller.
F4  Plant response: log D_ctrl(u) - log D_free(u) (same seed, uncontrolled A6) regressed on log c_{u-L}; gain b and
    lag L (weak: two controlled runs).
F5  Gradient scale vs Adam epsilon by family (NFT vs DDPO): per-coordinate RMS gradient = gn / sqrt(N_lora).
Run metadata (arm, lr) from math/estimators/real_results.json -> run_metadata.
"""
from __future__ import annotations

import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
B = STUDY.parents[1]
sys.path.insert(0, str(HERE))
import s6_lib as L  # noqa: E402

RES = STUDY / "results"
N_LORA = 5_505_024          # LoRA parameter count (STABILITY sec 5 preflight)
EPS46 = 7.7e-4              # controller target, seed 46 (TTR_PAIR_PREREG)
CTRL_RUNS = {"PDA6_v2": ("dm_pd_lane1_s46_PDA6", "v2"), "PD3A6_v3_global": ("ttr3_pd_lane2_s46_PD3A6", "v3"),
             "M23A6_v3_temporal_p2": ("ttr3_m2_lane1_s46_M23A6", "v3")}
FREE_A6_S46 = "monday_budget2560_A6_s46_lane1"
FREE_A3_S46 = "monday_budget2560_A3_s46_lane1"


def load():
    runs = defaultdict(list)
    with open(B / "math/data/trainlog_noids.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            runs[r["run"]].append(r)
    meta = {m["run"]: m for m in json.loads((B / "math/estimators/real_results.json").read_text())["run_metadata"]}
    out = {}
    for k, rr in runs.items():
        rr.sort(key=lambda r: int(r["update"]))
        def col(c):
            return np.array([float(r[c]) if r[c] not in ("", None) else np.nan for r in rr])
        out[k] = {"u": col("update"), "D": col("reference_deviation"), "gn": col("gradient_norm"), "R": col("R_mean")}
    return out, meta


def f1(runs, meta):
    rows = []
    for k, d in runs.items():
        m = meta.get(k)
        if m is None or m["family"] not in ("NFT_standard", "NFT_temporal_or_variant") or d["u"].max() < 160:
            continue
        D = d["D"]
        if np.all(np.isnan(D)):
            continue
        fl = np.nanmedian(D[(d["u"] >= 2) & (d["u"] <= 20)])
        rows.append((k, m["arm"], m["lr"], d["u"], D - fl, fl))
    out = {}
    for arm in ("A3", "A6"):
        sel = [r for r in rows if r[1] == arm and abs(r[2] - 1e-5) < 1e-12 and r[3].max() >= 640]
        ex640, slopes = [], []
        for _, _, _, u, ex, _ in sel:
            m640 = np.nanmean(ex[(u > 620) & (u <= 640)])
            ex640.append(m640)
            mm = (u >= 160) & (u <= 640) & (ex > 0)
            if mm.sum() > 50:
                # log-log slope of the 20-update rolling mean excess vs u
                uu, ee = u[mm], ex[mm]
                bins = np.arange(160, 641, 40)
                xs, ys = [], []
                for a, b in zip(bins[:-1], bins[1:]):
                    w = (uu > a) & (uu <= b)
                    if w.sum() > 5 and np.nanmean(ee[w]) > 0:
                        xs.append(math.log((a + b) / 2))
                        ys.append(math.log(np.nanmean(ee[w])))
                if len(xs) >= 4:
                    slopes.append(float(np.polyfit(xs, ys, 1)[0]))
        out[arm] = {"n_runs_640": len(sel), "excess640_median": float(np.median(ex640)) if ex640 else None,
                    "excess640_iqr": [float(np.quantile(ex640, .25)), float(np.quantile(ex640, .75))] if ex640 else None,
                    "loglog_slope_excess_vs_u_160_640_median": float(np.median(slopes)) if slopes else None,
                    "loglog_slope_iqr": [float(np.quantile(slopes, .25)), float(np.quantile(slopes, .75))] if slopes else None,
                    "n_slopes": len(slopes)}
    # lr*t collapse for A3: excess at matched lr*u for runs with lr != 1e-5
    coll = []
    for k, arm, lr, u, ex, fl in rows:
        if arm == "A3" and abs(lr - 1e-5) > 1e-12:
            for ut in (40, 80, 160):
                if u.max() >= ut:
                    coll.append({"lr": lr, "u": ut, "lr_u": lr * ut, "excess": float(np.nanmean(ex[(u > ut - 10) & (u <= ut)]))})
    out["A3_other_lr_points"] = coll
    out["floor_median_all_nft"] = float(np.median([r[5] for r in rows]))
    return out


def roll_median(x, w=21):
    h = w // 2
    return np.array([np.nanmedian(x[max(0, i - h):i + h + 1]) for i in range(len(x))])


def f2_f3(runs):
    out = {}
    for name, (run, kind) in CTRL_RUNS.items():
        d = runs[run]
        D = d["D"]
        u = d["u"]
        if kind == "v2":
            rp = L.replay("v2", D, target=EPS46, c0=1e-4, c_min=1e-4, c_max=1e4, window=10, gain=1.0)
        else:
            rp = L.replay("v3", D, target=EPS46, c0=1e-4, c_min=1e-4, c_max=100.0, window=10, c_act=3.0, delta=0.05)
        c = rp["c_used"]
        act = np.where(c > 1e-4 * 1.0001)[0]
        a0 = int(act[0]) if len(act) else None
        Ds = np.convolve(D, np.ones(10) / 10, mode="full")[:len(D)]
        lo, hi = 0.5 * EPS46, 2 * EPS46
        res = {"controller": kind, "n_updates": int(len(D)),
               "activation_update": int(u[a0]) if a0 is not None else None,
               "c_max": float(c.max()), "update_of_c_max": int(u[int(np.argmax(c))]),
               "c_final": float(c[-1]), "updates_at_c_min_after_activation": int((c[a0:] <= 1e-4 * 1.0001).sum()) if a0 else None,
               "anti_windup_frozen_updates": int(rp["frozen_updates"]),
               "frac_in_band_after_activation": float(np.mean((D[a0:] >= lo) & (D[a0:] <= hi))) if a0 else None,
               "frac_in_band_window10_after_activation": float(np.mean((Ds[a0:] >= lo) & (Ds[a0:] <= hi))) if a0 else None,
               "overshoot_window10_max_over_eps": float(Ds[a0:].max() / EPS46) if a0 else None,
               "undershoot_window10_min_over_eps": float(Ds[a0 + 10:].min() / EPS46) if a0 else None,
               "final20_mean_over_eps": float(np.mean(D[-20:]) / EPS46),
               "final20_median_over_eps": float(np.median(D[-20:]) / EPS46),
               "active_mean_over_median_last200": float(np.mean(D[-200:]) / np.median(D[-200:]))}
        # F3 noise in the active phase (after activation + 50 updates)
        if a0 is not None:
            seg = D[a0 + 50:]
            lr_ = np.log(seg) - np.log(roll_median(seg))
            s = float(np.nanstd(lr_))
            res["log_residual_sd_active"] = s
            res["lognormal_mean_over_median_pred"] = float(math.exp(s ** 2 / 2))
            res["lag1_autocorr_log_residual"] = float(np.corrcoef(lr_[:-1], lr_[1:])[0, 1])
            # windowed estimate noise (W = 10): SD of log(D_hat) residual
            sh = Ds[a0 + 50:]
            res["log_residual_sd_window10"] = float(np.nanstd(np.log(sh) - np.log(roll_median(sh))))
            # sign-balance test (v2 / v3 move log c only when D_hat and the latest D_u agree): counts of
            # up / down / frozen moves and the stationary quantities the balance condition predicts
            ups = downs = frz = 0
            for i in range(a0, len(D)):
                h = D[max(0, i - 9):i + 1].mean()
                if (h > EPS46) != (D[i] > EPS46):
                    frz += 1
                elif h > EPS46:
                    ups += 1
                else:
                    downs += 1
            Dh = np.array([D[max(0, i - 9):i + 1].mean() for i in range(len(D))])
            seg_h, seg_u = Dh[a0 + 50:], D[a0 + 50:]
            res["sign_balance"] = {"n_up": ups, "n_down": downs, "n_frozen": frz,
                                   "P_both_above": float(np.mean((seg_h > EPS46) & (seg_u > EPS46))),
                                   "P_both_below": float(np.mean((seg_h < EPS46) & (seg_u < EPS46))),
                                   "median_Dhat_over_eps": float(np.median(seg_h) / EPS46),
                                   "mean_Du_over_eps": float(np.mean(seg_u) / EPS46),
                                   "median_Du_over_eps": float(np.median(seg_u) / EPS46),
                                   "window": f"activation+50 .. {len(D)}"}
            # static level ratio in stretches where c stayed within a factor 1.5 for >= 30 updates
            free = runs[FREE_A6_S46]["D"]
            segs = []
            i = a0
            while i < len(c) - 30:
                j = i
                while j + 1 < len(c) and max(c[i:j + 2]) / min(c[i:j + 2]) <= 1.5:
                    j += 1
                if j - i + 1 >= 30:
                    segs.append({"updates": [int(u[i]), int(u[j])], "c_geo_mean": float(np.exp(np.mean(np.log(c[i:j + 1])))),
                                 "D_ctrl_over_D_free": float(np.mean(D[i:j + 1]) / np.mean(free[i:j + 1]))})
                    i = j + 1
                else:
                    i += 1
            res["constant_c_stretches"] = segs
        # c trajectory summary (every 40 updates) for the record
        res["c_every40"] = [float(x) for x in c[::40]]
        res["D_over_eps_every40_window10"] = [float(x / EPS46) for x in Ds[::40]]
        out[name] = res
    return out


def f4(runs):
    free = runs[FREE_A6_S46]
    out = {}
    for name, (run, kind) in CTRL_RUNS.items():
        if name.startswith("M23"):
            continue
        d = runs[run]
        D = d["D"]
        if kind == "v2":
            c = L.replay("v2", D, target=EPS46, c0=1e-4, c_min=1e-4, c_max=1e4, window=10)["c_used"]
        else:
            c = L.replay("v3", D, target=EPS46, c0=1e-4, c_min=1e-4, c_max=100.0, window=10, c_act=3.0, delta=0.05)["c_used"]
        n = min(len(D), len(free["D"]))
        y = np.log(np.convolve(D[:n], np.ones(10) / 10, "same")) - np.log(np.convolve(free["D"][:n], np.ones(10) / 10, "same"))
        act = np.where(c > 1.0001e-4)[0]
        if not len(act):
            continue
        a0 = int(act[0])
        fits = {}
        for lag in (0, 5, 10, 20, 40):
            idx = np.arange(a0 + lag, n - 5)
            x = np.log(c[idx - lag])
            yy = y[idx]
            ok = np.isfinite(x) & np.isfinite(yy)
            if ok.sum() < 30:
                continue
            A = np.c_[np.ones(ok.sum()), x[ok]]
            coef, res_, *_ = np.linalg.lstsq(A, yy[ok], rcond=None)
            r2 = 1 - float(np.sum((yy[ok] - A @ coef) ** 2) / np.sum((yy[ok] - yy[ok].mean()) ** 2))
            # moving-block bootstrap for the slope
            rng = np.random.default_rng(lag)
            xs, ys = x[ok], yy[ok]
            bl = 20
            sl = []
            for _ in range(1000):
                starts = rng.integers(0, len(xs) - bl, len(xs) // bl)
                ii = np.concatenate([np.arange(s, s + bl) for s in starts])
                Ab = np.c_[np.ones(len(ii)), xs[ii]]
                sl.append(np.linalg.lstsq(Ab, ys[ii], rcond=None)[0][1])
            fits[str(lag)] = {"slope_b": float(coef[1]), "slope_ci95_block": [float(np.quantile(sl, .025)), float(np.quantile(sl, .975))],
                              "r2": r2, "n": int(ok.sum())}
        out[name] = {"free_reference_run": "uncontrolled A6, same seed 46", "fits_by_lag": fits,
                     "log_ratio_final50": float(np.nanmean(y[n - 55:n - 5])),
                     "note": "slope of log(D_ctrl/D_free) on log c; quadratic-equilibrium model predicts -2"}
    return out


def f5(runs, meta):
    fam = defaultdict(list)
    for k, d in runs.items():
        m = meta.get(k)
        if m is None or m["family"] not in ("NFT_standard", "NFT_temporal_or_variant", "DDPO"):
            continue
        g = d["gn"][np.isfinite(d["gn"])]
        if len(g):
            fam[m["family"]].append(float(np.median(g)))
    out = {}
    for f, v in fam.items():
        rms = np.median(v) / math.sqrt(N_LORA)
        out[f] = {"n_runs": len(v), "median_gn": float(np.median(v)), "per_coord_rms": float(rms),
                  "rms_over_adam_eps": float(rms / 1e-8), "approx_eps_effect": float(1e-8 / rms)}
    return out


def main():
    runs, meta = load()
    res = {"label": "REAL-DATA old RM, 30-s training logs; descriptive; controller replay is exact for the logged "
                    "open-loop sequence, not a counterfactual", "target_eps46": EPS46,
           "F1_free_drift": f1(runs, meta), "F2_F3_controller_replay": f2_f3(runs), "F4_plant_response": f4(runs),
           "F5_gradient_scale": f5(runs, meta)}
    # reference: uncontrolled same-seed runs (A6, A3) at the same windows
    for nm, run in (("A6_s46_free", FREE_A6_S46), ("A3_s46_free", FREE_A3_S46)):
        D = runs[run]["D"]
        Ds = np.convolve(D, np.ones(10) / 10, mode="full")[:len(D)]
        res.setdefault("free_reference", {})[nm] = {"final20_over_eps": float(np.mean(D[-20:]) / EPS46),
                                                    "D_over_eps_every40_window10": [float(x / EPS46) for x in Ds[::40]],
                                                    "first_update_window10_above_eps": int(np.argmax(Ds > EPS46) + 1) if (Ds > EPS46).any() else None}
    # F6 how much can a final-20 snapshot vary inside the sustained oscillation? rolling 20-update means after
    # activation + 50 for the two v3 runs, and the ratio PD3A6 / M23A6 at the same update
    a = runs[CTRL_RUNS["PD3A6_v3_global"][0]]["D"]
    b = runs[CTRL_RUNS["M23A6_v3_temporal_p2"][0]]["D"]
    ra = np.convolve(a, np.ones(20) / 20, "valid") / EPS46
    rb = np.convolve(b, np.ones(20) / 20, "valid") / EPS46
    st = 287 + 50
    q = lambda x: {k: float(np.quantile(x, v)) for k, v in (("q05", .05), ("q25", .25), ("q50", .5), ("q75", .75), ("q95", .95))}
    res["F6_rolling20"] = {"PD3A6_rolling20_over_eps": q(ra[st:]), "M23A6_rolling20_over_eps": q(rb[st:]),
                           "ratio_PD3A6_over_M23A6_same_update": q(ra[st:] / rb[st:]),
                           "frac_updates_ratio_ge_1.22_over_0.74": float(np.mean(ra[st:] / rb[st:] >= 1.216 / 0.7435)),
                           "active_mean_over_eps": {"PD3A6": float(a[st:].mean() / EPS46), "M23A6": float(b[st:].mean() / EPS46)},
                           "window": "rolling windows ending after update 357"}
    # F7 training reward (old RM, 30 s, logged group mean) in the last 100 / 200 updates, same seed 46; with a
    # moving-block bootstrap CI of the difference vs the free A6 run (descriptive; training reward is the optimised
    # proxy, not an evaluation)
    f7 = {}
    freeR = runs[FREE_A6_S46]["R"]
    for nm, run in list({k: v[0] for k, v in CTRL_RUNS.items()}.items()) + [("A6_s46_free", FREE_A6_S46), ("A3_s46_free", FREE_A3_S46)]:
        R = runs[run]["R"]
        ent = {"R_last100": float(np.nanmean(R[-100:])), "R_last200": float(np.nanmean(R[-200:])),
               "R_first100": float(np.nanmean(R[:100]))}
        if run != FREE_A6_S46:
            d = R[-200:] - freeR[-200:]
            rng = np.random.default_rng(0)
            bs = [np.nanmean(np.concatenate([d[s:s + 20] for s in rng.integers(0, 180, 10)])) for _ in range(2000)]
            ent["diff_vs_free_A6_last200"] = float(np.nanmean(d))
            ent["diff_ci95_block20"] = [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))]
        f7[nm] = ent
    res["F7_training_reward"] = f7
    RES.mkdir(exist_ok=True)
    (RES / "s6_real_results.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("written")


if __name__ == "__main__":
    main()
