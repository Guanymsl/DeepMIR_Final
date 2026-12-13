"""Within-clip (local) credit assignment for ddpo_temporal_train.py. Pure numpy / torch, no model.

Time layout of one training clip of `duration` s:
  segments  K pieces of `hop` s that tile [0, duration)          (the unit that gets its own credit)
  windows   W = K - m + 1 windows of `win` = m * hop s, window w = [w*hop, w*hop + win)
            (the unit a temporal reward scores; window w covers segments w .. w+m-1)
  frames    the T latent frames of the DiT; frame f (centre (f + 0.5) / T * duration s) belongs
            to exactly one segment.

Credit (per prompt group of G clips, window rewards r[g, w], clip reward R[g]):
  DDPO gives every frame of clip g the clip advantage A[g] = (R[g] - mean_g R) / std_g R.
  The local advantage adds, per segment, the part of the window reward that is neither the clip's
  own level nor a position effect shared by the whole group:
     d[g, w] = (r[g, w] - mean_w r[g, :]) - mean_g'(r[g', w] - mean_w r[g', :])     (double centring)
     a[g, k] = sum_w cover[k, w] d[g, w]       (mean d of the windows covering segment k)
     a      -= frame-weighted mean of a over the clip's segments          (no net push on the clip)
     a      /= std_g R  (same units as A), clipped to [-adv_clip, adv_clip], then both centrings
               re-applied (the clip breaks them where it bites)
  so with cover = I and R = mean_w r, A[g] + a[g, k] = (r[g, k] - mean_g r[:, k]) / std_g R:
  every segment is judged against the same segment of the other samples of its prompt ("C = I").
  Without the second centring a fixed position effect (an onset, a fade, a reward that is signed
  by position) would be credited to every sample alike: pure variance, and it saturates the clip.
"""
from __future__ import annotations

import numpy as np
import torch


def local_geometry(duration: float, win: float, hop: float):
    """Returns K segments, m (segments per window), W windows and cover (K, W):
    cover[k, w] = 1 / (number of windows covering segment k) if window w covers segment k."""
    K, m = round(duration / hop), round(win / hop)
    assert abs(K * hop - duration) < 1e-6 and abs(m * hop - win) < 1e-6 and 1 <= m <= K, (duration, win, hop)
    W = K - m + 1
    cover = np.zeros((K, W), np.float64)
    for w in range(W):
        cover[w:w + m, w] = 1.0
    return K, m, W, cover / cover.sum(1, keepdims=True)


def segment_matrix(T: int, duration: float, hop: float, K: int):
    """Latent frame f -> segment k. Returns M (T, K) with M[f, k] = 1 / n_k for the segment of f
    (so per-frame values @ M = segment means) and frac (K,) = n_k / T."""
    k = np.minimum(K - 1, np.floor((np.arange(T) + 0.5) / T * duration / hop).astype(int))
    n = np.bincount(k, minlength=K)
    assert (n > 0).all(), (T, K, n)
    M = np.zeros((T, K), np.float64)
    M[np.arange(T), k] = 1.0 / n[k]
    return M, n / T


def local_advantage(win_r, clip_r, seg_frac, cover, adv_clip: float, group_centre: bool = True):
    """Local advantage (G, K) of one prompt group (module docstring). win_r (G, W) window rewards,
    clip_r (G,) the clip rewards behind the clip advantage, seg_frac (K,), cover (K, W).
    group_centre=False (--local-centre clip, an ablation in the spirit of within-utterance centring)
    skips both group-mean steps and keeps only the within-clip centring, so a position effect
    shared by the group is credited to every sample alike; then |a| <= 2 adv_clip."""
    win_r = np.asarray(win_r, np.float64)
    d = win_r - win_r.mean(1, keepdims=True)  # the clip's own level is the clip advantage's job
    if group_centre:
        d = d - d.mean(0, keepdims=True)  # a position effect shared by the group is no one's credit
    a = d @ cover.T
    a = a - (a * seg_frac).sum(1, keepdims=True)
    a = np.clip(a / (np.std(clip_r, ddof=1) + 1e-4), -adv_clip, adv_clip)  # ddof=1 = torch.std
    # Where the clip bites it moves both means off 0: re-centre, group mean per segment first, then
    # the frame-weighted mean per clip (the rows' weighted means then average to 0 over the group,
    # so the second step keeps the first). A no-op where nothing was clipped; |a| <= 4 adv_clip.
    if group_centre:
        a = a - a.mean(0, keepdims=True)
    return a - (a * seg_frac).sum(1, keepdims=True)


def ppo_active(adv, ratio, eps: float):
    """(n,) 1.0 where the clip-level DDPO-clip term max(-A r, -A clip(r, 1 +- eps)) has a gradient,
    0.0 where PPO clipped it (A > 0 and r > 1 + eps, or A < 0 and r < 1 - eps). Not differentiable."""
    with torch.no_grad():
        off = ((adv > 0) & (ratio > 1 + eps)) | ((adv < 0) & (ratio < 1 - eps))
        return (~off).to(ratio.dtype)


def local_loss(seg_lp, seg_old, adv_loc, frac, active):
    """Within-clip credit term: -sum_k frac_k adv_loc_k r_k on the samples the clip-level term
    keeps (active = ppo_active of the clip advantage and ratio), mean over samples.
    seg_lp / seg_old / adv_loc: (n, K); frac: (K,); active: (n,). Returns (loss, r_seg).
    With seg_lp = per-frame log-probs @ M its gradient is -active (1/T) sum_f adv_loc[k(f)] r_k(f)
    grad lp_f, so clip term + local term give every frame -active (A r + adv_loc r_k) / T: one trust
    region per sample (the clip-level one, as in DDPO); the local term only redistributes credit
    inside the clip, and a sample that PPO stopped gets no push at all. A separate clip on the
    per-segment ratios would instead let segments move while the clip term is frozen, i.e. push
    them with adv_loc alone instead of A + adv_loc (and freeze them while the clip term moves)."""
    r = torch.exp(seg_lp - seg_old)
    lo = -adv_loc * r * active[:, None]
    return (lo * frac).sum(1).mean(), r


def derange_rows(a, rng):
    """Placebo control for the local term (--local-shuffle): sample g of a prompt group gets the
    local advantage of sample (g + s) % G, s uniform in 1 .. G-1, so no sample keeps its own.
    The values, their group mean per segment (0) and each row's frame-weighted mean (0) are kept;
    only the link between a clip's audio and the segments it pushes is broken.
    a: (G, K) numpy array; rng: numpy Generator. Returns a new array."""
    G = a.shape[0]
    assert G >= 2, G
    return np.roll(a, -int(rng.integers(1, G)), axis=0)  # row g = a[(g + s) % G]


def permute_segments(a, seg_frac, rng):
    """Time-misalignment control for the local term (--local-permute): one permutation p of the K
    segments, uniform over all K! (identity included), shared by the whole prompt group, so segment
    k of every sample gets the local advantage of segment p[k] of the same sample. Each sample keeps
    its own values; only their place in time is lost. Reordering columns keeps the group mean per
    segment (0); with unequal segment lengths it moves each row's frame-weighted mean off 0, so that
    mean is removed again (the rows' weighted means average to 0 over the group, so this keeps the
    column means at 0). Averaged over all K! permutations every entry is 0: before the re-centring
    a[g, p[k]] averages to the plain mean of row g, and the re-centring removes exactly that.
    a: (G, K) numpy array; seg_frac: (K,); rng: numpy Generator. Returns (new array, p)."""
    p = rng.permutation(a.shape[1])
    b = a[:, p]
    return b - (b * seg_frac).sum(1, keepdims=True), p
