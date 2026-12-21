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
    # >>> A8 joint
    elif mapping == "joint":
        # A8: project the combined credit onto box, row mean = a_i and per-bin zero-sum
        # (joint_projection), then map to weights like "clip". Separate return keeps the
        # pre-A8 branches textually unchanged (see the marker note at the end of the file).
        w, joint = joint_weights(a, ag, mask, mass, candidate, wg, q, adv_clip)
        w = torch.where(mask, w, 0)
        return w, {"global_reward": R, "global_advantage": ag, "local_advantage": local,
                   "global_weight": wg, "q": q, "preservation_error": ((w * q).sum(-1) - wg).abs(),
                   "saturation_ratio": (((w <= 1e-6) | (w >= 1-1e-6)) & mask).sum() / mask.sum(),
                   **joint}
    # <<< A8 joint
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
# >>> A8 joint
# Blocks between ">>> A8 joint" and "<<< A8 joint" were added after snapshot 89da052. Deleting
# them (marker lines included) gives that snapshot's file byte for byte, which
# tests/test_joint_projection.py checks, together with bit-identical outputs of every other mapping.

JOINT_TOL = 1e-10          # max |row-mean error| and |column sum| at convergence
JOINT_ACCEPT = 1e-6        # an unconverged solve above this falls back to the row-only projection
JOINT_MAX_ITER = 2000
JOINT_BALANCE_TOL = 1e-5   # unequal row masses: weighted target mean still absorbed as rounding
# Process-wide counts, so that fallbacks stay visible: every fallback warning carries them and so
# has its own text (Python prints a repeated warning text only once per process).
JOINT_COUNTS = {"groups": 0, "fallbacks": 0, "unconverged": 0}


def _monotone_root(y, weight, target, bound):
    """Per row b, the s with sum_j weight_bj * clip(y_bj - s, -bound, bound) = target_b.

    The left side is continuous, piecewise linear and nonincreasing in s, with knots at
    y_bj -/+ bound. It is evaluated at every knot; on the bracketing segment the clip pattern
    is fixed, so the linear equation there is solved exactly (no bisection tolerance).
    Callers keep target_b strictly inside +/- bound * sum_j weight_bj, where the root is unique.
    """
    knots = torch.cat([y - bound, y + bound], -1).sort(-1).values
    value = (weight[:, None, :] * (y[:, None, :] - knots[:, :, None]).clamp(-bound, bound)).sum(-1)
    j = ((value >= target[:, None]).sum(-1, keepdim=True) - 1).clamp(0, knots.shape[-1] - 2)
    lo, hi = knots.gather(-1, j), knots.gather(-1, j + 1)
    mid = (lo + hi) / 2
    free = ((y - mid).abs() < bound) & (weight > 0)
    slope = torch.where(free, weight, 0).sum(-1, keepdim=True)
    fixed = torch.where(free, 0, weight * (y - mid).clamp(-bound, bound)).sum(-1, keepdim=True)
    s = (torch.where(free, weight * y, 0).sum(-1, keepdim=True) + fixed - target[:, None])
    s = torch.where(slope > 0, (s / slope.clamp_min(1e-300)).clamp(lo, hi), lo)
    return s.squeeze(-1)


def _joint_violation(credit, q, support, target):
    row = ((q * credit).sum(-1) - target).abs().max()
    column = torch.where(support, credit, 0).sum(0).abs().max()
    return float(torch.maximum(row, column))


@torch.no_grad()
def joint_projection(credit, target, mass, bound, tol=JOINT_TOL, max_iter=JOINT_MAX_ITER):
    """A8 (PLAN_V2 sec. 2.2-2.3): weighted projection of credit [G,T] onto

        |c_ik| <= bound,   sum_k q_ik c_ik = target_i,   sum_{i valid at k} c_ik = 0,

    minimising sum_ik m_ik (c_ik - credit_ik)^2 / 2. m is the raw temporal mass [G,T] (zero =
    invalid) and q its row normalisation; m must be row-independent on its support (m_ik = m_k),
    as frame_mass(...).expand_as(rewards) is. For uniform mass this is the Frobenius projection
    P_{A cap B} of Proposition 12, and A6 - A5 lies in the normal space of the affine set for any
    such m, so P(A5 credit) = P(A6 credit) also with masks and non-uniform bins.

    KKT: c_ik = clip(credit_ik - mu_i - nu_k, -bound, bound), one shift per sample (mu) and per
    bin (nu). Block coordinate ascent on the concave dual: all mu_i (rows decouple), then all nu_k,
    each an exact 1-D monotone root (_monotone_root), until the larger violation is <= tol.
    Everything is fp64; returns C with zeros off the support, and an info dict.

    Feasibility. Weighting row i by M_i = sum_k m_ik and summing gives sum_i M_i target_i =
    sum_k m_k (column sum k) = 0. Equal row masses M_i (full masks, or masks with the same total
    valid mass in every row) reduce this to sum_i target_i = 0, which group z-scores satisfy exactly;
    there the target mean delta is always subtracted, because any nonzero value is rounding (in fp32
    it grows like ulp(R)/std(R), past 1e-5 for small group spreads). Unequal row masses (unequal
    lengths, or frame mass with holes at different bins) generally violate it; there only
    |delta| <= JOINT_BALANCE_TOL is absorbed, otherwise the group is "unbalanced". With d_ik =
    m_k c_ik the constraints are a bipartite flow with capacities bound*m_k, so (Gale-Hoffman)
    they are feasible iff for every sample subset S
        sum_{i in S} M_i target_i <= sum_k min(U_k(S), U_k(not S)),   U_k(S) = bound m_k #{i in S valid at k}.
    This is checked for G <= 16 and required with a margin for every nonempty proper S (an interior
    point exists, so the dual has a solution); supports that split into disconnected row blocks
    therefore count as infeasible. With full masks it reduces to |target_i| < bound; group z-scores
    have |a_i| <= sqrt(G-1) < 5 for G <= 25, so the formal setting is always feasible.

    C is None when the constraints are unbalanced, infeasible, or the solver ends above
    JOINT_ACCEPT; info["reason"] says which, and the caller falls back.
    """
    G, T = credit.shape
    m = mass.double().expand(G, T)
    support = m > 0
    if (m < 0).any() or not support.any(-1).all():
        raise ValueError("Each sample needs positive valid temporal mass")
    top = torch.where(support, m, -torch.inf).amax(0)
    low = torch.where(support, m, torch.inf).amin(0)
    has = support.any(0)
    if ((top - low) > 1e-9 * top.abs())[has].any():
        raise ValueError("Joint mapping needs row-independent temporal mass")
    x, t = torch.where(support, credit.double(), 0), target.double().to(credit.device)
    if not torch.isfinite(x).all() or not torch.isfinite(t).all():
        raise ValueError("Nonfinite projection input")
    M = m.sum(-1)
    q = m / M[:, None]
    delta = float((M * t).sum() / M.sum())
    info = {"balance_shift": delta, "feasible": False, "converged": False, "iterations": 0,
            "residual": float("nan"), "reason": "", "target": t}
    equal_rows = float(M.max() - M.min()) <= 1e-12 * float(M.max())
    if not equal_rows and abs(delta) > JOINT_BALANCE_TOL:
        info["reason"] = "unbalanced"
        return None, info
    t = t - delta
    info["target"] = t
    if (t.abs() >= bound * (1 - 1e-9)).any():
        info["reason"] = "infeasible"
        return None, info
    if G <= 16:
        S = ((torch.arange(2 ** G, device=x.device)[:, None] >> torch.arange(G, device=x.device)) & 1).double()
        U = bound * m
        slack = torch.minimum(S @ U, (1 - S) @ U).sum(-1) - S @ (M * t)
        if (slack[1:-1] <= 1e-9 * bound * float(M.sum())).any():
            info["reason"] = "infeasible"
            return None, info
    info["feasible"] = True
    C = x.clamp(-bound, bound)
    res, it = _joint_violation(C, q, support, t), 0
    if res > tol:
        nu = x.new_zeros(T)
        column_weight = support.double().T
        for it in range(1, max_iter + 1):
            mu = _monotone_root(x - nu, q, t, bound)
            nu = torch.where(has, _monotone_root((x - mu[:, None]).T, column_weight, x.new_zeros(T), bound), 0)
            C = torch.where(support, (x - mu[:, None] - nu).clamp(-bound, bound), 0)
            res = _joint_violation(C, q, support, t)
            if res <= tol:
                break
    info.update(residual=res, iterations=it, converged=res <= tol)
    if res > tol:
        import warnings
        JOINT_COUNTS["unconverged"] += 1
        warnings.warn(f"A8 joint projection stopped above its tolerance (residual {res:.2e} after "
                      f"{it} iterations; {JOINT_COUNTS['unconverged']} so far)", RuntimeWarning)
        if res > JOINT_ACCEPT:
            info["reason"] = "unconverged"
            return None, info
    return C, info


def joint_weights(credit, advantage, mask, mass, candidate, global_weight, q, adv_clip):
    """mapping="joint": A8 credit mapped to NFT weights as w = 1/2 + c / (2 adv_clip), like "clip".

    If joint_projection returns no solution (unequal row masses, an infeasible mask pattern, a
    target outside the box, or no convergence) the group falls back to the row-only
    bounded_projection (the "projection" mapping), joint_fallback is set and a RuntimeWarning with
    the process-wide counts is issued. Stats compare the result with plain clipping of the same
    credit (what the "clip" mapping would use).
    """
    L = float(adv_clip)
    raw = (mask.double() if mass is None else mass.double() * mask).expand(credit.shape)
    support = raw > 0
    C, info = joint_projection(credit, advantage, raw, L)
    fallback = C is None
    JOINT_COUNTS["groups"] += 1
    if fallback:
        import warnings
        JOINT_COUNTS["fallbacks"] += 1
        warnings.warn(f"A8 joint mapping fell back to the row-only projection ({info['reason']}; "
                      f"{JOINT_COUNTS['fallbacks']} of {JOINT_COUNTS['groups']} joint groups in this "
                      "process)", RuntimeWarning)
        w = bounded_projection(candidate, global_weight, q)
        C = torch.where(support, (w.double() - .5) * 2 * L, 0)
    else:
        w = torch.where(support, (.5 + C / (2 * L)).clamp(0, 1), 0).to(candidate.dtype)
    x = torch.where(support, credit.double(), 0)
    clipped = x.clamp(-L, L)
    q64 = raw / raw.sum(-1, keepdim=True)
    n = support.sum()
    change = (C - clipped).abs()
    scalar = lambda v: torch.tensor(v, dtype=torch.float64)
    return w, {
        "joint_fallback": torch.tensor(fallback), "joint_feasible": torch.tensor(info["feasible"]),
        "joint_converged": torch.tensor(info["converged"]),
        "joint_iterations": torch.tensor(info["iterations"]),
        "joint_residual": scalar(_joint_violation(C, q64, support, info["target"])),
        "joint_balance_shift": scalar(info["balance_shift"]),
        "joint_presaturation": ((x.abs() > L) & support).sum() / n,
        "joint_changed_fraction": ((change > 1e-6) & support).sum() / n,
        "joint_mean_abs_change": (change * support).sum() / n,
        "joint_clip_column_violation": scalar(float(clipped.sum(0).abs().max())),
        "joint_clip_row_violation": scalar(float(((q64 * clipped).sum(-1) - info["target"]).abs().max())),
    }
# <<< A8 joint
# >>> A8 batch
# Multi-prompt credit with one shared scale, a lagged running std and an annealed-lambda helper
# (for the rubric-aligned multi-prompt trainer). Added after 89da052, like the A8 joint block.

BATCH_STD = ("group", "batch_raw", "batch_centered", "running")
BATCH_METHODS = ("standard", "clip_centered", "global_preserving", "double_centered")


def batch_reward_variance(R, kind):
    """Variance of the clip rewards R [B,G] of one batch (population, ddof 0).

    batch_centered: mean over prompts and samples of (R_bi - mean_i R_bi)^2, the pooled
                    within-prompt variance; per-prompt reward offsets do not enter.
    batch_raw:      variance of all B*G values around the batch mean (within + between prompts),
                    so it is never below batch_centered.
    """
    if kind == "batch_centered":
        return (R - R.mean(-1, keepdim=True)).square().mean()
    if kind == "batch_raw":
        return R.reshape(-1).var(unbiased=False)
    raise ValueError(kind)


class RunningRewardStd:
    """EMA of the per-batch reward variance, kept as explicit, checkpointable state.

    kind: "batch_centered" or "batch_raw" (see batch_reward_variance). decay: weight of the old
    estimate per batch; the first batch initialises it (as scripts/credit_toy.py's "g" credit).
    lagged=True (default): the scale used for a batch comes only from earlier batches; on the very
    first batch, which has no history, the batch's own std is used. lagged=False folds the current
    batch in before use (the toy's convention). Neither reads a later batch. Zero variance is
    allowed: callers divide by std + eps, as credit_weights does.
    """

    def __init__(self, kind="batch_centered", decay=.9, lagged=True):
        if kind not in ("batch_centered", "batch_raw") or not 0 <= decay < 1:
            raise ValueError("kind must be batch_centered/batch_raw and 0 <= decay < 1")
        self.kind, self.decay, self.lagged = kind, float(decay), bool(lagged)
        self.variance, self.count = None, 0

    def value(self):
        """Current std estimate (float), or None before any update."""
        return None if self.variance is None else math.sqrt(max(self.variance, 0.))

    def update(self, R):
        variance = float(batch_reward_variance(R.double(), self.kind))
        if not math.isfinite(variance):
            raise ValueError("Nonfinite batch reward variance")
        self.variance = variance if self.variance is None else (
            self.decay * self.variance + (1 - self.decay) * variance)
        self.count += 1

    def scale_for(self, R):
        """(std used for this batch, source) and the state update, in a leakage-free order."""
        if not self.lagged:
            self.update(R)
            return self.value(), "running_including_current"
        if self.variance is None:
            std, source = math.sqrt(float(batch_reward_variance(R.double(), self.kind))), "first_batch_own"
        else:
            std, source = self.value(), "running_lagged"
        self.update(R)
        return std, source

    def state_dict(self):
        return {"kind": self.kind, "decay": self.decay, "lagged": self.lagged,
                "variance": self.variance, "count": self.count}

    def load_state_dict(self, state):
        if (state["kind"], float(state["decay"]), bool(state["lagged"])) != (self.kind, self.decay, self.lagged):
            raise ValueError("Running-std settings differ from the checkpoint")
        self.variance, self.count = state["variance"], int(state["count"])


def lambda_schedule(update, total, start=1., end=0., shape="linear", hold=0):
    """lambda for the 0-based update index: start for the first `hold` updates, then from start to
    end over the remaining total - hold updates (linear or cosine), then end. shape="constant" is
    the fixed-lambda arm. The linear default with end=0 is lambda_0 (1 - t/T) of Proposition 8."""
    if shape == "constant":
        return float(start)
    if total <= hold or hold < 0 or update < 0:
        raise ValueError("Need 0 <= hold < total and update >= 0")
    progress = min(max((update - hold) / (total - hold), 0.), 1.)
    if shape == "cosine":
        progress = (1 - math.cos(math.pi * progress)) / 2
    elif shape != "linear":
        raise ValueError(shape)
    return float(start + (end - start) * progress)


@torch.no_grad()
def batch_credit_weights(rewards, mask=None, mass=None, method="double_centered", strength=1.,
                         adv_clip=5., mapping="clip", std="batch_centered", running=None, eps=1e-4):
    """Temporal credit for B prompts x G samples x T bins, with one shared scale.

    Each prompt's G x T matrix is its own preference group: the global advantage is centred and the
    local credit (clip- or double-)centred within that prompt only; prompts are never pooled into
    one group. Global and local advantages of every prompt are divided by the same denominator
    sigma + eps (eps as in credit_weights), where sigma is
      "group":          each prompt's own std, so every prompt equals credit_weights bit for bit;
      "batch_centered": sqrt(batch_reward_variance(R, "batch_centered")), pooled within-prompt std;
      "batch_raw":      the std of all B*G clip rewards;
      "running":        running.scale_for(R), a RunningRewardStd (lagged by default; it is updated
                        here, after its value is read).
    The weights then follow the chosen mapping per prompt: "clip", "projection" (row-only), or
    "joint" (A8; a prompt whose constraints are infeasible falls back to the row-only projection).

    Bound: with the batch_centered (or batch_raw) std, |a_bi| <= sqrt(B (G - 1)) (one prompt holding
    all the variance in one sample), so A8 stays feasible while B (G - 1) < adv_clip^2, e.g.
    B <= 8 at G = 4 and adv_clip 5 (sqrt 24 = 4.90). Larger batches, or a running std below the
    current spread, can exceed adv_clip; such a prompt falls back (stats "joint_fallback").

    Returns w [B,G,T] and stats: per-prompt tensors with a leading B axis, plus sigma, std source,
    the bound sqrt(B (G - 1)), and the residuals of the row (q-weighted mean = a_bi) and column
    (per-second sum over the group = 0) constraints of the mapped credit.
    """
    if rewards.ndim != 3 or rewards.shape[1] < 2 or adv_clip <= 0:
        raise ValueError("Expected [prompts, group>=2, temporal bins] and positive adv_clip")
    if method not in BATCH_METHODS or std not in BATCH_STD or mapping not in ("clip", "projection", "joint"):
        raise ValueError("Unsupported batch method, std or mapping")
    if (std == "running") != (running is not None):
        raise ValueError("std='running' needs a RunningRewardStd, and only it does")
    B, G, T = rewards.shape
    mask = torch.ones_like(rewards, dtype=torch.bool) if mask is None else mask.bool().expand(B, G, T)
    mass = None if mass is None else mass.expand(B, G, T)
    if not torch.isfinite(rewards[mask]).all():
        raise ValueError("Nonfinite valid rewards")
    qs = [normalized_mass(mask[b], None if mass is None else mass[b]).to(rewards.dtype) for b in range(B)]
    rs = [torch.where(mask[b], rewards[b], 0) for b in range(B)]
    R = torch.stack([(q * r).sum(-1) for q, r in zip(qs, rs)])
    source = std
    if std == "batch_centered" or std == "batch_raw":
        sigma = batch_reward_variance(R, std).sqrt()
    elif std == "running":
        value, source = running.scale_for(R)
        sigma = torch.tensor(value, dtype=rewards.dtype, device=rewards.device)
    ws, per = [], []
    for b in range(B):
        q, r, m = qs[b], rs[b], mask[b]
        Rb = R[b]
        s = Rb.std(unbiased=False) if std == "group" else sigma
        denom = s + eps
        ag = (Rb - Rb.mean()) / denom
        wg = (0.5 + ag.clamp(-adv_clip, adv_clip) / (2 * adv_clip)).clamp(0, 1)
        if method == "standard":
            local = torch.zeros_like(r)
        else:
            local = (r - Rb[:, None]) / denom
            if method == "double_centered":
                local = local - (local * m).sum(0, keepdim=True) / m.sum(0, keepdim=True).clamp_min(1)
                local = local - (q * local).sum(-1, keepdim=True)
        local = torch.where(m, local, 0)
        a = ag[:, None] + strength * local
        candidate = .5 + a / (2 * adv_clip)
        extra = {}
        if mapping == "clip":
            w = candidate.clamp(0, 1)
        elif mapping == "projection":
            w = bounded_projection(candidate, wg, q)
        else:
            w, extra = joint_weights(a, ag, m, None if mass is None else mass[b], candidate, wg, q, adv_clip)
        w = torch.where(m, w, 0)
        c = (w.double() - .5) * 2 * adv_clip
        support = q > 0
        per.append({"global_reward": Rb, "global_advantage": ag, "local_advantage": local,
                    "global_weight": wg, "q": q, "denom": denom,
                    "presaturation": ((a.abs() > adv_clip) & m).sum() / m.sum(),
                    "row_residual": ((q.double() * c).sum(-1) - ag.double()).abs().max(),
                    "column_residual": torch.where(support, c, 0).sum(0).abs().max(), **extra})
        ws.append(w)
    stats = {k: torch.stack([p[k] for p in per]) for k in per[0]}
    stats.update(sigma=stats["denom"] - eps if std == "group" else sigma, std=std, std_source=source,
                 advantage_bound=math.sqrt(B * (G - 1)))
    return torch.stack(ws), stats
# <<< A8 batch
