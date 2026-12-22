"""P2: early-warning signals of collapse.

  A SIM  toy with a collapse threshold: policy N(theta, I_d), RM R = q + kap h; independent metric
         I = q - a max(0, h - h0)^2 (CLAP-like: fine until the darkening passes h0, then falls fast).
         Collapse time = first update with I below its start - delta. Signals (per update, observable in real logs):
         reward growth (rolling slope), spectral proxy f (mean h + measurement noise), parameter drift ||theta||,
         ref/policy gradient ratio, reward - independent divergence. Thresholds calibrated on seeds 0-19 of
         collapsing AND non-collapsing (strong reference) runs at a fixed false-alarm budget; lead time and false-alarm
         rate evaluated on held-out seeds 20-39 (no reuse of the calibration runs).
  B REAL P1a validation trajectories (expr4/ext/results/P1a/p1a_val_checkpoint_table.csv, V20, s42): lead of the spectral
         signals over the CLAP drop; training-reward reversal (report §P1A).
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from math_analysis import common as C  # noqa: E402

D, T = 8, 300


def run(seed, c, kap=0.8, h0=1.5, a=2.0, eta=2e-2, noise_f=0.1):
    r = np.random.default_rng(seed)
    th = np.zeros(D)
    opt = C.Adam(D, lr=eta)
    sig = {k: [] for k in ("reward", "f", "drift", "ref_ratio", "divergence", "I")}
    for t in range(T):
        z = r.normal(size=(4, 4, D))
        x = th + z
        q, h = x[..., 0], x[..., 1]
        R = q + kap * h + 0.5 * r.normal(size=(4, 4))
        A = (R - R.mean(1, keepdims=True)) / (R.std() + 1e-12)
        g_pol = -(A[..., None] * z).mean((0, 1))
        g_ref = 2 * c * th
        opt.step(th, g_pol + g_ref)
        I = th[0] - a * max(0.0, th[1] - h0) ** 2
        sig["reward"].append(R.mean())
        sig["f"].append(h.mean() + noise_f * r.normal())
        sig["drift"].append(float(np.linalg.norm(th)))
        sig["ref_ratio"].append(float(np.linalg.norm(g_ref) / (np.linalg.norm(g_pol) + 1e-12)))
        sig["I"].append(I + 0.05 * r.normal())
        sig["divergence"].append(R.mean() - sig["I"][-1])
    for k in sig:
        sig[k] = np.array(sig[k])
    Ism = np.convolve(sig["I"], np.ones(10) / 10, mode="valid")
    peak = np.maximum.accumulate(Ism)
    drop = np.where(peak - Ism > 0.3)[0]
    sig["collapse_t"] = int(drop[0] + 9) if len(drop) else None
    return sig


def stat(sig, name, t, w=10):
    """Observable at update t (uses data up to t only)."""
    if name == "reward_growth":
        y = sig["reward"][max(0, t - w):t + 1]
        return float(np.polyfit(np.arange(len(y)), y, 1)[0]) if len(y) > 2 else 0.0
    if name == "f":
        return -float(np.mean(sig["f"][max(0, t - w):t + 1]))          # darkening = rising h -> report -f as 'falls'
    if name == "drift":
        return float(sig["drift"][t])
    if name == "ref_ratio":
        return -float(sig["ref_ratio"][t])                               # small ratio = weak restoring force
    if name == "divergence":
        return float(np.mean(sig["divergence"][max(0, t - w):t + 1]))
    raise KeyError(name)


SIGNALS = {"reward_growth": +1, "f": -1, "drift": +1, "ref_ratio": +1, "divergence": +1}


def first_alarm(sig, name, thr):
    sgn = SIGNALS[name]
    for t in range(10, T):
        v = stat(sig, name, t)
        if (sgn > 0 and v > thr) or (sgn < 0 and v < thr):
            return t
    return None


def part_a(quick=False):
    n = 10 if quick else 20
    cal = [run(s, c=0.0) for s in range(n)] + [run(1000 + s, c=0.3) for s in range(n)]
    test = [run(s, c=0.0) for s in range(n, 2 * n)] + [run(1000 + s, c=0.3) for s in range(n, 2 * n)]
    out = {}
    for name, sgn in SIGNALS.items():
        # threshold: the most extreme value reached by the non-collapsing calibration runs (zero false alarms on cal)
        neg = [s for s in cal if s["collapse_t"] is None]
        vals = [stat(s, name, t) for s in neg for t in range(10, T)]
        thr = max(vals) if sgn > 0 else min(vals)
        leads, fa, miss = [], 0, 0
        for s in test:
            ta = first_alarm(s, name, thr)
            if s["collapse_t"] is None:
                fa += ta is not None
            else:
                if ta is None or ta > s["collapse_t"]:
                    miss += 1
                else:
                    leads.append(s["collapse_t"] - ta)
        npos = sum(s["collapse_t"] is not None for s in test)
        out[name] = {"threshold": thr, "median_lead_updates": float(np.median(leads)) if leads else None,
                     "detected_before_collapse": len(leads), "n_collapse_test": npos, "missed_or_late": miss,
                     "false_alarms": fa, "n_control_test": len(test) - npos}
    ct = [s["collapse_t"] for s in test if s["collapse_t"] is not None]
    return {"label": "SIM (toy, %d calibration + %d held-out runs; thresholds set on calibration controls only)" % (2 * n, 2 * n),
            "median_collapse_t": float(np.median(ct)) if ct else None, "signals": out}


def part_b():
    rows = [q for q in C.read_csv("expr4/ext/results/P1a/p1a_val_checkpoint_table.csv") if q["method"] == "diffusion_nft"]
    rows.sort(key=lambda q: int(q["round"]))
    r0 = rows[0]
    traj = [{"round": int(q["round"]), "m3": float(q["m3"]), "clap": float(q["val_clap"]),
             "centroid": float(q["centroid_hz"]), "hf": float(q["hf_ratio"]), "rolloff": float(q["rolloff85_hz"]),
             "clap_lo": float(q["val_clap_lo"])} for q in rows]
    def first(pred):
        for q in traj[1:]:
            if pred(q):
                return q["round"]
        return None
    c0 = traj[0]
    out = {"trajectory": traj,
           "first_centroid_below_85pct": first(lambda q: q["centroid"] < 0.85 * c0["centroid"]),
           "first_rolloff_below_85pct": first(lambda q: q["rolloff"] < 0.85 * c0["rolloff"]),
           "first_hf_below_70pct": first(lambda q: q["hf"] < 0.70 * c0["hf"]),
           "first_clap_below_start_minus_0.02": first(lambda q: q["clap"] < c0["clap"] - 0.02),
           "first_m3_below_previous_checkpoint": None}
    prev = None
    for q in traj:
        if prev is not None and q["m3"] < prev:
            out["first_m3_below_previous_checkpoint"] = q["round"]
            break
        prev = q["m3"]
    out["label"] = ("REAL (P1a V20, one NFT run s42, checkpoints every 50 rounds: lead resolution 50 rounds; no "
                    "independent validation set for the thresholds -> descriptive only)")
    return out


def main(quick=False):
    t0 = time.time()
    res = {"A_toy": part_a(quick), "B_real_p1a": part_b()}
    C.save("p2_warning", res, t0)
    return res


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
