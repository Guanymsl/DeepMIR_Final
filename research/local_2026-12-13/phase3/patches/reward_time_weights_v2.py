"""Phase III candidate (local research 2026-12-13): mass-consistent reward time weights. NOT applied.

Replaces the Phase II patch (r_it -> v_t r_it after aggregate(), then unchanged credit), which mixed
the global score, the local credit and the temporal mass and so gave clips with and without a tail
different scores for identical raw rewards (0.85 vs 1.00). Standalone module: the block between the
"P3 time weights" markers is what reward_time_weights_v2.diff appends to tnft/credit.py after the
"P3 weighted" block of weighted_projection.diff (stacked diffs).
"""
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "vendor"))
sys.path.insert(0, str(HERE))
from credit_codex_worktree import normalized_mass  # noqa: E402
from weighted_projection import (map_weighted_credit, weighted_projection,  # noqa: E402
                                 weighted_projection_alternating)

# >>> P3 time weights
# Phase III candidate: per-position reward weights v_t inside the credit, not on the rewards.
TIME_LOCAL_MODES = ("scaled", "aggregation_only", "local_only", "scaled_literal")


@torch.no_grad()
def credit_weights_time_weighted(rewards, time_weights, mask=None, mass=None, strength=1., adv_clip=5.,
                                 mapping="clip", local_mode="scaled", eps=1e-4, solver="direct",
                                 on_infeasible="fallback"):
    """Double-centred temporal credit with reward time weights v_t [T] (v >= 0), keeping apart
    (a) global aggregation:  R_i = sum_t q_it v_t r_it / kappa_i,  kappa_i = sum_t q_it v_t
        (a normalised weighted mean: constant raw rewards give the same R for every mask/length;
        full 30-bin clips with v = 1 (24 s) / 0.25 (6 s) give the "denominator 25.5" score);
        "local_only" keeps the vendor R_i = sum_t q_it r_it (v unused, global advantage = A3's);
    (b) local credit scaling, l0 [G,T], each with zero q-weighted row means:
        "scaled"           l0_it = v_t (r_it - Rbar) / kappa_i - (R_i - Rbar),  Rbar = mean_i R_i
        "aggregation_only" l0_it = r_it - R_i  (v enters through R only)
        "local_only"       local = P(v_t * P((r_it - R_i) / (s + eps))), P = weighted_projection:
                           the A6 local credit scaled per bin, then re-centred (both constraints)
        "scaled_literal"   l0_it = v_t r_it / kappa_i - R_i  (the reward level leaks into the local
                           credit when kappa_i differs between clips; kept to document that)
    (c) temporal mass q = normalized_mass(mask, mass): the frame fraction of each bin in the
        frame-averaged loss, unchanged; used in (a), in the projection and in the loss.
    Then local = weighted_projection(l0 / (s + eps), q) (double centring when q_it = q_t), s the
    population std of R, a = ag + strength * local, and the "clip" or "box" mapping of
    credit_weights_weighted. v = 1 gives credit_weights(method="double_centered") exactly; full
    equal-length clips give the Phase II patch with eps replaced by eps * kappa (see the md).
    Only normalization="global": for full equal-length clips the per-position std of the v-scaled
    rewards is v_t / kappa times the raw one, so PN would cancel v_t in the column part.
    """
    if local_mode not in TIME_LOCAL_MODES:
        raise ValueError(local_mode)
    if mapping not in ("clip", "box") or on_infeasible not in ("fallback", "clip_target"):
        raise ValueError("mapping must be clip/box and on_infeasible fallback/clip_target")
    if rewards.ndim != 2 or rewards.shape[0] < 2 or adv_clip <= 0 or eps < 0:
        raise ValueError("Expected [group>=2, temporal bins], positive adv_clip, eps >= 0")
    v = torch.as_tensor(time_weights, dtype=torch.float64, device=rewards.device)
    if v.shape != rewards.shape[-1:] or not torch.isfinite(v).all() or (v < 0).any():
        raise ValueError("time_weights must be finite, nonnegative, one per temporal bin")
    mask = torch.ones_like(rewards, dtype=torch.bool) if mask is None else mask.bool()
    if not torch.isfinite(rewards[mask]).all():
        raise ValueError("Nonfinite valid rewards")
    if solver == "direct":
        project = weighted_projection
    elif solver == "alternating":
        project = lambda x, m: weighted_projection_alternating(x, m)[0]  # noqa: E731
    else:
        raise ValueError(solver)
    L = float(adv_clip)
    q = normalized_mass(mask, mass).to(rewards.device)
    r = torch.where(mask, rewards.double(), 0)
    if local_mode == "local_only":
        kappa = q.sum(-1)  # aggregation weights are 1: kappa_i = 1, R_i as in credit_weights
        R = (q * r).sum(-1)
    else:
        kappa = (q * v).sum(-1)
        if (kappa <= 0).any():
            raise ValueError("Every clip needs positive time weight on its valid bins")
        R = (q * v * r).sum(-1) / kappa
    Rbar = R.mean()
    denom = R.std(unbiased=False) + eps
    ag = (R - Rbar) / denom
    wg = (0.5 + ag.clamp(-L, L) / (2 * L)).clamp(0, 1)
    if local_mode == "scaled":
        l0 = v * (r - Rbar) / kappa[:, None] - (R - Rbar)[:, None]
    elif local_mode in ("aggregation_only", "local_only"):
        l0 = r - R[:, None]
    else:
        l0 = v * r / kappa[:, None] - R[:, None]
    local = project(l0 / denom, q)
    if local_mode == "local_only":
        local = project(v * local, q)
    w, stats = map_weighted_credit(ag, wg, local, q, mask, strength, L, mapping, on_infeasible)
    stats.update(global_reward=R, kappa=kappa, denom=denom)
    return w.to(rewards.dtype), stats
# <<< P3 time weights
