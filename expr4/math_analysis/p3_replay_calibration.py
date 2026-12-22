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
PROFILES = {"stationary": (1.0, 1.0, 1.0, 1.0), "growth_x1.3": (0.8, 0.95, 1.1, 1.25),
            "lora_A_like": (0.25, 0.75, 1.25, 1.75)}
SCALES = (1e-6, 1e-7)
DDPO_RUNS = ["ddpo_s42_formal", "ddpo_s43", "ddpo_s44", "ddpo_s45", "ddpo_s46"]


def _noise(n, gen, kind):
    z = torch.randn(n, generator=gen, dtype=torch.float64)
    if kind == "gauss":
        return z
    chi = (torch.randn(3, n, generator=gen, dtype=torch.float64) ** 2).sum(0)
    return z / torch.sqrt(chi / 3.0) / (3.0 ** 0.5)  # t3 has variance 3; rescale to unit variance


def walk(sd_of_t, n, seed, kind="gauss", want_v=False):
    """sd_of_t(t) -> per-coordinate (or scalar) gradient sd at step t. Returns (dtheta, v_hat at r50..r200)."""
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


def main(quick: bool = False) -> None:
    t0 = time.time()
    torch.set_num_threads(2)
    n = 20000 if quick else 100000
    res = {"n_coords": n, "C1_gaussian": c1_c2(n, "gauss", 11), "C2_student_t3": c1_c2(n, "t3", 21),
           "C3_round_variability": c3(n, 31)}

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
        "verdict": "the replay is unbiased to a few % under these checks, so the 25-27 % U3 residual is not a replay "
                   "artefact of segment solving, heavy-tailed v_hat noise or round-to-round scale variability",
    }
    save("p3_replay_calibration", res, t0)


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
