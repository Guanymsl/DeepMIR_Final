"""Phase 3 calibration of the pure-noise AdamW replays used in p3_eps_mechanism (SIM; local CPU, fixed seeds).

Question: is the U3 residual (real DDPO walks 25-27 % shorter than the segmented replay) an artefact of the replay?
Three checks, each a known-truth simulation with the real AdamW hyperparameters (betas .9/.999, lr 6e-4, wd .01,
eps 1e-8, T 200):

  C1 segment solve + replay, Gaussian gradients: generate v_hat checkpoints at r50/r100/r150/r200 from a known
     piecewise power profile, solve the segment powers back (adam_sim_measured.solve_segments) and replay
     (U3); also replay with the stationary r200 power (U2). Report d2(replay) / d2(truth).
  C2 the same with Student-t(3) gradients (unit variance), i.e. heavy-tailed v_hat sampling noise.
  C3 round-to-round scale variability: a walk whose common gradient scale follows the real per-round grad_norm
     series of each 1.5 DDPO beta .04 run (real/data/gradscale_log.json) vs a walk with the segment-constant power
     of the same series (what U3 assumes). Report d2(per-round) / d2(segment-constant).

  C4 continuous power profiles (added after the independent review, M2 / L11): stationary, power proportional to t
     (linear growth from 0, mean-normalised) and power proportional to sqrt(t). Reports (i) L3b / truth, where L3b is
     the Phase 2 formula c_n eta^2 T n x Phi / .980 with Phi the r50-r200 mean of E_i[phi_i] (is L3b unbiased for
     stationary white noise, so that U3/U1 ~ 1.33 measures nonstationarity?), and (ii) U3 / truth under growth that
     is continuous within a segment (U3 assumes segment-constant power).
  C5 per-coordinate intermittency (added after the review, M3): stationary power, but each coordinate has a gradient
     only in a random fraction q of rounds (scaled by 1/sqrt(q) to unit variance); the replay is Gaussian with the
     segment powers solved from the realised v_hat (what U3 does with real data). Pure noise, no restoring force.
     Reports truth / U3 and the r200 kappa_bar = mean |m_hat / (sqrt(v_hat) + eps)| of truth and replay.

Power profiles (relative mean square per segment): stationary (1,1,1,1); x1.3 growth (.8,.95,1.1,1.25); LoRA-A-like
growth (.25,.75,1.25,1.75), i.e. gradient power proportional to ||B||^2 growing linearly from B0 = 0. Coordinate
scales 1e-6 (eps-free) and 1e-7 (~ the 1.5 DDPO median sqrt(v_hat), eps-affected).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from math_analysis.common import save  # noqa: E402
from math_analysis.real.adam_sim_measured import ema_weights, solve_segments  # noqa: E402

B1, B2, LR, WD, EPS, T = 0.9, 0.999, 6e-4, 0.01, 1e-8, 200
C_N200, PHI_MC = 1.035, 0.980  # Phase 2 L3b constants (white-noise MC at coordinate scale 1e-6; (1/1.01)^2 = .980)
PROFILES = {"stationary": (1.0, 1.0, 1.0, 1.0), "growth_x1.3": (0.8, 0.95, 1.1, 1.25),
            "lora_A_like": (0.25, 0.75, 1.25, 1.75)}
SCALES = (1e-6, 1e-7)
DDPO_RUNS = ["ddpo_s42_formal", "ddpo_s43", "ddpo_s44", "ddpo_s45", "ddpo_s46"]


def _noise(n, gen, kind):
    z = torch.randn(n, generator=gen, dtype=torch.float64)
    if kind == "gauss":
        return z
    if isinstance(kind, tuple) and kind[0] == "inter":  # active in a fraction q of rounds, unit variance overall
        q = kind[1]
        return z * (torch.rand(n, generator=gen, dtype=torch.float64) < q) / q ** 0.5
    chi = (torch.randn(3, n, generator=gen, dtype=torch.float64) ** 2).sum(0)
    return z / torch.sqrt(chi / 3.0) / (3.0 ** 0.5)  # t3 has variance 3; rescale to unit variance


def walk(sd_of_t, n, seed, kind="gauss", want_v=False, stats=None):
    """sd_of_t(t) -> per-coordinate (or scalar) gradient sd at step t. Returns (dtheta, v_hat at r50..r200).
    If a dict is passed as stats, it receives kappa_r200 = mean |m_hat / (sqrt(v_hat) + eps)| at the last step."""
    gen = torch.Generator().manual_seed(seed)
    p = torch.zeros(n, dtype=torch.float64)
    m = torch.zeros_like(p)
    v = torch.zeros_like(p)
    V = []
    for t in range(1, T + 1):
        g = _noise(n, gen, kind) * sd_of_t(t)
        m.mul_(B1).add_(g, alpha=1 - B1)
        v.mul_(B2).addcmul_(g, g, value=1 - B2)
        mh = m / (1 - B1 ** t)
        vh = v / (1 - B2 ** t)
        p.mul_(1 - LR * WD)
        p.sub_(LR * mh / (vh.sqrt() + EPS))
        if want_v and t % 50 == 0:
            V.append(vh.clone())
    if stats is not None:
        stats["kappa_r200"] = float((mh / (vh.sqrt() + EPS)).abs().mean())
    return p, (torch.stack(V, 1) if want_v else None)


def seg_sd(P):
    """P: n x 4 (or 4,) segment powers -> sd_of_t."""
    S = P.sqrt()
    return lambda t: S[..., min((t - 1) // 50, 3)]


def c1_c2(n, kind, seed0):
    W = ema_weights(B2)
    out = {}
    for name, prof in PROFILES.items():
        for s0 in SCALES:
            P = torch.tensor(prof, dtype=torch.float64).expand(n, 4).clone() * s0 ** 2
            p_true, V = walk(seg_sd(P), n, seed0, kind, want_v=True)
            Pseg, clipped = solve_segments(V, W)
            p_seg, _ = walk(seg_sd(Pseg), n, seed0 + 1, kind)
            p_st, _ = walk(seg_sd(V[:, 3:4].expand(-1, 4).clone()), n, seed0 + 1, kind)
            d2 = float((p_true ** 2).sum())
            out[f"{name}|{s0:.0e}"] = {"U3_seg_over_truth": float((p_seg ** 2).sum()) / d2,
                                       "U2_stat_over_truth": float((p_st ** 2).sum()) / d2,
                                       "frac_clipped": clipped / (4 * n)}
    return out


def c3(n, seed0):
    G = json.load(open(Path(__file__).resolve().parent / "real" / "data" / "gradscale_log.json"))
    out = {}
    for run in DDPO_RUNS:
        gn = torch.tensor(G[run]["grad_norm"][:T], dtype=torch.float64)
        gm = float((gn ** 2).mean().sqrt())
        a = gn / gm
        seg = torch.tensor([float((a[k * 50:(k + 1) * 50] ** 2).mean().sqrt()) for k in range(4)], dtype=torch.float64)
        row = {"cv_round": float(a.std() / a.mean())}
        for s0 in SCALES:
            p_r, _ = walk(lambda t: s0 * a[t - 1], n, seed0)
            p_s, _ = walk(lambda t: s0 * seg[min((t - 1) // 50, 3)], n, seed0)
            row[f"d2_round_over_segconst|{s0:.0e}"] = float((p_r ** 2).sum() / (p_s ** 2).sum())
        out[run] = row
    return out


def l3b_pred_d2(V, n):
    """Phase 2 L3b prediction of d^2 from the realised v_hat checkpoints (n x 4)."""
    sv = V.sqrt()
    phi = float(((sv / (sv + EPS)) ** 2).mean(0).mean())
    return C_N200 * LR ** 2 * T * n * phi / PHI_MC


CONT = {"stationary": lambda t: 1.0, "power_prop_t": lambda t: t / ((T + 1) / 2.0),
        "power_prop_sqrt_t": lambda t: t ** 0.5 / (sum(s ** 0.5 for s in range(1, T + 1)) / T)}


def c4_continuous(n, seed0):
    W = ema_weights(B2)
    out = {}
    for name, pw in CONT.items():
        for s0 in SCALES:
            p_true, V = walk(lambda t: s0 * pw(t) ** 0.5, n, seed0, want_v=True)
            d2 = float((p_true ** 2).sum())
            Pseg, clipped = solve_segments(V, W)
            p_seg, _ = walk(seg_sd(Pseg), n, seed0 + 1)
            p_st, _ = walk(seg_sd(V[:, 3:4].expand(-1, 4).clone()), n, seed0 + 1)
            out[f"{name}|{s0:.0e}"] = {"L3b_over_truth": l3b_pred_d2(V, n) / d2,
                                       "U3_seg_over_truth": float((p_seg ** 2).sum()) / d2,
                                       "U2_stat_over_truth": float((p_st ** 2).sum()) / d2,
                                       "frac_clipped": clipped / (4 * n)}
    return out


def c5_intermittent(n, seed0, qs=(1.0, 0.2, 0.05)):
    W = ema_weights(B2)
    out = {}
    for q in qs:
        for s0 in SCALES:
            st_t, st_r = {}, {}
            kind = "gauss" if q == 1.0 else ("inter", q)
            p_true, V = walk(lambda t: s0, n, seed0, kind=kind, want_v=True, stats=st_t)
            Pseg, clipped = solve_segments(V, W)
            p_seg, _ = walk(seg_sd(Pseg), n, seed0 + 1, stats=st_r)
            d2 = float((p_true ** 2).sum())
            out[f"q{q:g}|{s0:.0e}"] = {"truth_over_U3": d2 / float((p_seg ** 2).sum()),
                                       "kappa_truth": st_t["kappa_r200"], "kappa_replay": st_r["kappa_r200"],
                                       "frac_clipped": clipped / (4 * n)}
    return out


def main(quick: bool = False) -> None:
    t0 = time.time()
    torch.set_num_threads(2)
    n = 20000 if quick else 100000
    res = {"n_coords": n, "C1_gaussian": c1_c2(n, "gauss", 11), "C2_student_t3": c1_c2(n, "t3", 21),
           "C3_round_variability": c3(n, 31), "C4_continuous_profiles": c4_continuous(n, 41),
           "C5_intermittency": c5_intermittent(n, 51)}

    def rng(d, key):
        xs = [v[key] for v in d.values()]
        return [min(xs), max(xs)]
    res["summary"] = {
        "U3_over_truth_gauss": rng(res["C1_gaussian"], "U3_seg_over_truth"),
        "U3_over_truth_t3": rng(res["C2_student_t3"], "U3_seg_over_truth"),
        "U2_over_truth_lora_A_like": [res[c][f"lora_A_like|{s:.0e}"]["U2_stat_over_truth"]
                                      for c in ("C1_gaussian", "C2_student_t3") for s in SCALES],
        "C3_ratio_range": [min(v for r in res["C3_round_variability"].values() for k, v in r.items() if k.startswith("d2")),
                           max(v for r in res["C3_round_variability"].values() for k, v in r.items() if k.startswith("d2"))],
        "L3b_over_truth_stationary": [res["C4_continuous_profiles"][f"stationary|{s:.0e}"]["L3b_over_truth"] for s in SCALES],
        "L3b_over_truth_power_prop_t": [res["C4_continuous_profiles"][f"power_prop_t|{s:.0e}"]["L3b_over_truth"] for s in SCALES],
        "U3_over_truth_within_segment_growth": {k: v["U3_seg_over_truth"] for k, v in res["C4_continuous_profiles"].items()
                                                if not k.startswith("stationary")},
        "truth_over_U3_intermittent": {k: v["truth_over_U3"] for k, v in res["C5_intermittency"].items()},
        "kappa_truth_intermittent": {k: v["kappa_truth"] for k, v in res["C5_intermittency"].items()},
        "verdict": "the segmented replay is unbiased to a few % for segment solving, heavy-tailed v_hat noise and a common "
                   "round-to-round scale (C1-C3); L3b is unbiased for stationary white noise, so U3/U1 measures "
                   "nonstationarity (C4); continuous within-segment growth makes U3 under-predict slightly (conservative); "
                   "per-coordinate intermittency (C5) makes the Gaussian replay over-predict with no restoring force, "
                   "so part of the U3 residual can be intermittency; its size is bounded only through kappa_bar",
    }
    save("p3_replay_calibration", res, t0)


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
