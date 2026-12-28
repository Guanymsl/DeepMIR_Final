"""Per-position reward weights for Temporal DiffusionNFT (proposal for Codex; destined for tnft/reward_weights.py).

Why: local RM-transform tests (results/r1_analysis.json, model-proxy evidence) show the RM's last six
seconds mostly track sustained sound: energy-matched pink noise or 60-Hz hum in place of the last 3 s
raises the tail reward, a 3-s natural fade is neutral, abrupt cuts are punished. Down-weighting the tail
in the TRAINING reward (not the Reward Model) cuts the reward an exploit can earn, while keeping some
penalty for truncation. A per-position OFFSET would be useless: it cancels in every repo credit method
(see the Phase II handoff, math/MATH_PHASE2.md, Propositions R1 and W1).

Config (absent -> identity, bit-for-bit):
    "reward_time_weights": {"kind": "tail", "edge_seconds": 24, "tail_weight": 0.25}
    "reward_time_weights": {"kind": "smooth", "start_seconds": 20, "min_weight": 0.25}
The weight multiplies each aggregated reward bin by w(bin start time); applied right after aggregate()
and before reward noise, smoothing and credit. It is part of cfg, so the run record, resume and fork
checks cover it. Evaluation is unchanged (always report raw RM too).
"""
import math

import torch


def time_weights(spec, bins, bin_seconds=1, duration=30.0):
    if spec is None:
        return None
    if not isinstance(spec, dict) or spec.get("kind") not in ("tail", "smooth"):
        raise ValueError("reward_time_weights needs kind 'tail' or 'smooth'")
    if bins * bin_seconds < duration - 1e-9:
        raise ValueError("reward_time_weights expects bins covering the whole clip")
    starts = [k * bin_seconds for k in range(bins)]
    if spec["kind"] == "tail":
        if set(spec) != {"kind", "edge_seconds", "tail_weight"}:
            raise ValueError("tail weights need edge_seconds and tail_weight")
        edge, w = spec["edge_seconds"], spec["tail_weight"]
        if not (0 < edge < duration) or edge % bin_seconds or not (0 <= w <= 1) or not math.isfinite(w):
            raise ValueError("edge must be a bin boundary inside the clip and 0 <= tail_weight <= 1")
        vals = [1.0 if s < edge else float(w) for s in starts]
    else:
        if set(spec) != {"kind", "start_seconds", "min_weight"}:
            raise ValueError("smooth weights need start_seconds and min_weight")
        s0, wmin = spec["start_seconds"], spec["min_weight"]
        if not (0 < s0 < duration - bin_seconds) or not (0 <= wmin <= 1):
            raise ValueError("bad smooth weight parameters")
        last = starts[-1]
        vals = [1.0 if s < s0 else wmin + (1 - wmin) * 0.5 * (1 + math.cos(math.pi * (s - s0) / (last - s0))) for s in starts]
    return torch.tensor(vals, dtype=torch.float64)


def apply_reward_time_weights(r, spec, bin_seconds=1, duration=30.0):
    """r: [..., bins] aggregated rewards. Returns r unchanged (same object) when spec is None."""
    if spec is None:
        return r
    w = time_weights(spec, r.shape[-1], bin_seconds, duration).to(device=r.device, dtype=r.dtype)
    return r * w
