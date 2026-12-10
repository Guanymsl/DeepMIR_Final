"""Detached reward-to-mixture weights; musical time is the last dimension."""
import math

import torch


def normalized_mass(mask, mass=None):
    q = mask.double() if mass is None else mass.double() * mask
    if (q < 0).any() or (q.sum(-1) <= 0).any():
        raise ValueError("Each sample needs positive valid temporal mass")
    return q / q.sum(-1, keepdim=True)


@torch.no_grad()
def bounded_projection(candidate, global_weight, q, iterations=64):
    """Weighted L2 box projection with an exact feasible weighted-mean target.

    KKT: w_k=clip(candidate_k-tau,0,1). Same q occurs in objective and constraint.
    Computed in fp64, cast back; invalid (zero-mass) positions return zero.
    """
    c, q = candidate.double(), q.double()
    valid = q > 0
    if not torch.isfinite(c[valid]).all() or not torch.isfinite(global_weight).all():
        raise ValueError("Nonfinite projection input")
    if (q < 0).any() or (q.sum(-1) <= 0).any():
        raise ValueError("Invalid temporal mass")
    q = q / q.sum(-1, keepdim=True)
    target = global_weight.double().unsqueeze(-1)
    if (target < 0).any() or (target > 1).any():
        raise ValueError("Global weight outside [0,1]")
    c = torch.where(valid, c, torch.zeros_like(c))
    lo = torch.where(valid, c - 1, torch.inf).amin(-1, keepdim=True)
    hi = torch.where(valid, c, -torch.inf).amax(-1, keepdim=True)
    for _ in range(iterations):
        mid = (lo + hi) / 2
        mean = (q * (c - mid).clamp(0, 1)).sum(-1, keepdim=True)
        lo = torch.where(mean > target, mid, lo)
        hi = torch.where(mean > target, hi, mid)
    w = (c - (lo + hi) / 2).clamp(0, 1)
    w = torch.where(target == 0, 0, torch.where(target == 1, 1, w))
    return torch.where(valid, w, 0).to(candidate.dtype)


@torch.no_grad()
def credit_weights(rewards, mask=None, mass=None, method="standard", strength=1.,
                   adv_clip=5., mapping="clip", placebo="none", seed=0,
                   normalization="global", smoothing="none", shift_bins=5):
    if rewards.ndim != 2 or rewards.shape[0] < 2 or adv_clip <= 0:
        raise ValueError("Expected [group>=2, temporal bins] and positive adv_clip")
    mask = torch.ones_like(rewards, dtype=torch.bool) if mask is None else mask.bool()
    if not torch.isfinite(rewards[mask]).all():
        raise ValueError("Nonfinite valid rewards")
    q = normalized_mass(mask, mass).to(rewards.dtype)
    r = torch.where(mask, rewards, 0)
    R = (q * r).sum(-1)
    std = R.std(unbiased=False)
    # Official population-normalized group advantage + epsilon; never divide by zero.
    denom = std + 1e-4
    ag = (R - R.mean()) / denom
    wg = (0.5 + ag.clamp(-adv_clip, adv_clip) / (2 * adv_clip)).clamp(0, 1)
    position_mean = r.sum(0, keepdim=True) / mask.sum(0, keepdim=True).clamp_min(1)
    if method == "standard":
        local = torch.zeros_like(r)
    elif method == "direct_additive":
        # Naive uncentered temporal addition. Unlike the legacy per-position direct
        # arm, it is not algebraically identical to double centering at lambda=1.
        local = (r - R.mean()) / denom
    elif method == "direct":
        local = (r - R.mean()) / denom - ag[:, None]
    elif method in {"clip_centered", "global_preserving"}:
        local = (r - R[:, None]) / denom
    elif method == "group_centered":
        local = (r - position_mean) / denom
    elif method == "double_centered":
        local = (r - R[:, None]) / denom
        local = local - (local * mask).sum(0, keepdim=True) / mask.sum(0, keepdim=True).clamp_min(1)
        local = local - (q * local).sum(-1, keepdim=True)
    else:
        raise ValueError(method)
    if normalization == "position":
        n = mask.sum(0).clamp_min(1)
        pos_std = (((r - position_mean).square() * mask).sum(0) / n).sqrt()
        local = local * denom / (pos_std + 1e-4)
        local = local - (q * local).sum(-1, keepdim=True)
    elif normalization != "global":
        raise ValueError(normalization)
    if smoothing != "none":
        if not mask.all() or method not in {"clip_centered", "global_preserving", "double_centered"}:
            raise ValueError("Smoothing requires fully valid centered credit")
        smooth = smooth_credit(local, smoothing)
        local = smooth - (q * smooth).sum(-1, keepdim=True)
    local = torch.where(mask, local, 0)
    if placebo != "none" and not bool(mask.all()):
        raise ValueError("Placebos currently require all-valid equal-length bins")
    gen = torch.Generator(device="cpu").manual_seed(seed)
    if placebo == "temporal_permutation":
        if not torch.allclose(q, torch.full_like(q, 1 / q.shape[-1])):
            raise ValueError("Permutation requires equal bin mass")
        local = local[:, torch.randperm(local.shape[-1], generator=gen).to(local.device)]
    elif placebo == "sample_shuffle":
        order = torch.randperm(local.shape[0], generator=gen).to(local.device)
        partners = torch.empty_like(order)
        partners[order] = order.roll(1)
        local = match_rms(local[partners], local, q)
    elif placebo == "random_zero_mean":
        noise = torch.randn(local.shape, generator=gen, dtype=local.dtype).to(local.device)
        local = match_rms(noise, local, q)
    elif placebo == "reverse":
        local = local.flip(-1)
    elif placebo == "shift":
        local = local.roll(shift_bins, dims=-1)
    elif placebo == "average":
        local = (q * local).sum(-1, keepdim=True).expand_as(local)
    elif placebo != "none":
        raise ValueError(placebo)
    # The direct arm deliberately allows mean-changing temporal weights.
    if method == "direct":
        local = (r - position_mean) / denom - ag[:, None]
        if placebo != "none":
            raise ValueError("Use centered arms for controlled placebos")
    a = ag[:, None] + strength * local
    candidate = .5 + a / (2 * adv_clip)
    if mapping == "projection":
        w = bounded_projection(candidate, wg, q)
    elif mapping == "clip":
        w = candidate.clamp(0, 1)
    elif mapping == "sigmoid":
        # Different mapping is explicitly an ablation, including at lambda=0.
        w = torch.sigmoid(2 * a / adv_clip)
    elif mapping == "bounded_affine":
        # One affine scale per clip preserves the shape of centered credit.
        delta = a / (2 * adv_clip) - ag[:, None] / (2 * adv_clip)
        delta = torch.where(mask, delta, 0)
        upper = (1 - wg[:, None]) / delta.clamp_min(1e-12)
        lower = wg[:, None] / (-delta).clamp_min(1e-12)
        limit = torch.where(delta > 0, upper, torch.where(delta < 0, lower, torch.inf))
        w = (wg[:, None] + limit.amin(-1, keepdim=True).clamp(max=1) * delta).clamp(0, 1)
    else:
        raise ValueError(mapping)
    w = torch.where(mask, w, 0)
    return w, {"global_reward": R, "global_advantage": ag, "local_advantage": local,
               "global_weight": wg, "q": q, "preservation_error": ((w * q).sum(-1) - wg).abs(),
               "saturation_ratio": (((w <= 1e-6) | (w >= 1-1e-6)) & mask).sum() / mask.sum()}


def match_rms(candidate, original, mass):
    centered = candidate - (mass * candidate).sum(-1, keepdim=True)
    rms = (mass * centered.square()).sum(-1, keepdim=True).sqrt()
    target = (mass * original.square()).sum(-1, keepdim=True).sqrt()
    return centered * target / rms.clamp_min(1e-8)


def smooth_credit(local, method):
    if method == "multiscale":
        scales = (1, 2, 5, 10, 15, 30)
        layers = [
            torch.cat([part.mean(-1, keepdim=True).expand_as(part)
                       for part in local.split(width, dim=-1)], dim=-1)
            for width in scales
        ]
        return torch.stack(layers).mean(0)
    idx = torch.arange(local.shape[-1], device=local.device)
    distance = (idx[:, None] - idx).abs()
    if method == "moving_average":
        kernel = (distance <= 2).to(local.dtype)
    elif method == "gaussian":
        kernel = torch.exp(-.5 * (distance.to(local.dtype) / 1.0).square()) * (distance <= 2)
    else:
        raise ValueError(method)
    return local @ (kernel / kernel.sum(-1, keepdim=True)).T


def temporal_indices(bins, frames, duration=None, bin_seconds=None, device="cpu"):
    if duration is None:duration=float(bins)
    if bin_seconds is None:bin_seconds=duration/bins
    if duration<=0 or bin_seconds<=0 or bins!=math.ceil(duration/bin_seconds-1e-6):
        raise ValueError("Bin count, duration and reward resolution disagree")
    times=(torch.arange(frames,device=device)+.5)*duration/frames
    return (times/bin_seconds).long().clamp_max(bins-1),times,bin_seconds


def frame_map(weights, frame_count, duration, mask=None, mode="segment", bin_seconds=None):
    """Frame-center alignment. Reward bins partition [0,duration) equally.

    Actual frame count is measured from ACE-Step. No assumed 25 Hz or C=64.
    Linear mode is interpolated information, not additional reward observations.
    """
    if frame_count <= 0 or duration <= 0:
        raise ValueError("Invalid audio/latent length")
    mask = torch.ones_like(weights, dtype=torch.bool) if mask is None else mask.bool()
    idx,times,seconds=temporal_indices(weights.shape[-1],frame_count,duration,bin_seconds,weights.device)
    valid = mask[:, idx]
    if mode == "segment":
        mapped = weights[:, idx]
    elif mode == "linear":
        if weights.shape[-1]==1:return weights.expand(-1,frame_count),mask.expand(-1,frame_count)
        lo=torch.arange(weights.shape[-1],device=weights.device)*seconds
        centers=(lo+(lo+seconds).clamp_max(duration))/2
        right=torch.searchsorted(centers,times).clamp(1,weights.shape[-1]-1);left=right-1
        alpha=((times-centers[left])/(centers[right]-centers[left])).clamp(0,1)
        num=(1-alpha)*(weights*mask)[:,left]+alpha*(weights*mask)[:,right]
        den=(1-alpha)*mask[:,left].float()+alpha*mask[:,right].float()
        valid = den > .999999
        mapped = num / den.clamp_min(1e-8)
    else:
        raise ValueError(mode)
    return torch.where(valid, mapped, 0), valid


def frame_mass(bins, frames, device="cpu", duration=None, bin_seconds=None):
    idx,_,_=temporal_indices(bins,frames,duration,bin_seconds,device)
    return torch.bincount(idx, minlength=bins).float() / frames
