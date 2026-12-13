"""CPU tests of credit_assignment.py and the model-free part of reward_interface.py.
Run: CUDA_VISIBLE_DEVICES= python scripts/test_credit_assignment.py  (prints PASS / raises)."""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from credit_assignment import (derange_rows, local_advantage, local_geometry, local_loss,  # noqa: E402
                               permute_segments, ppo_active, segment_matrix)

torch.set_default_dtype(torch.float64)
rng = np.random.default_rng(0)


def check(name, cond):
    if not cond:
        raise AssertionError(name)
    print("ok", name)


# ---- geometry ----
K, m, W, cover = local_geometry(10.0, 5.0, 2.5)
check("geometry 10/5/2.5", (K, m, W) == (4, 2, 3) and np.allclose(cover, [[1, 0, 0], [.5, .5, 0], [0, .5, .5], [0, 0, 1]]))
K1, m1, W1, cover1 = local_geometry(10.0, 2.5, 2.5)
check("geometry 10/2.5/2.5 = identity", (K1, m1, W1) == (4, 1, 4) and np.allclose(cover1, np.eye(4)))
for bad in [(10.0, 3.0, 2.5), (10.0, 5.0, 3.0), (10.0, 12.5, 2.5)]:
    try:
        local_geometry(*bad)
        raise RuntimeError(f"accepted {bad}")
    except AssertionError:
        pass
check("geometry rejects non-tiling layouts", True)

M, frac = segment_matrix(250, 10.0, 2.5, 4)
n = np.round(frac * 250).astype(int)
check("segment sizes 250 frames", n.tolist() == [62, 63, 62, 63] and np.isclose(frac.sum(), 1))
check("M columns average", np.allclose(np.ones(250) @ M, 1) and np.allclose((np.arange(250) @ M)[0], np.arange(62).mean()))
seg_of = M.argmax(1)
check("segments contiguous, in time order", (np.diff(seg_of) >= 0).all() and seg_of[0] == 0 and seg_of[-1] == 3)

# ---- local advantage ----
G = 8
win_r = rng.normal(size=(G, W))
clip_r = win_r.mean(1) + 0.1 * rng.normal(size=G)
a = local_advantage(win_r, clip_r, frac, cover, 1e9)
check("frame-weighted mean 0 per clip", np.allclose((a * frac).sum(1), 0))
check("group mean 0 per segment", np.allclose(a.mean(0), 0))
check("scale invariant", np.allclose(local_advantage(3 * win_r + 7, 3 * clip_r + 7, frac, cover, 1e9), a, atol=1e-3))
prof = rng.normal(size=G)[:, None] + rng.normal(size=W)[None, :]  # clip level + shared position effect
check("clip level + position effect -> 0", np.allclose(local_advantage(prof, prof.mean(1), frac, cover, 1e9), 0))
amax = np.abs(a).max()
check("adv_clip above max|a| -> no-op", np.allclose(local_advantage(win_r, clip_r, frac, cover, 1.01 * amax), a, atol=1e-12))
for name, cr, c in (("a few clipped", clip_r, 0.6 * amax), ("almost all clipped", clip_r * 1e-3, 5.0)):
    raw = np.clip(local_advantage(win_r, cr, frac, cover, 1e18), -c, c)  # a plain clip, no re-centring
    ac = local_advantage(win_r, cr, frac, cover, c)
    check(f"adv_clip, {name}: a plain clip breaks the centring here",
          not (np.allclose((raw * frac).sum(1), 0) and np.allclose(raw.mean(0), 0)))
    check(f"adv_clip, {name}: both centrings restored, |a| <= 4 adv_clip",
          np.allclose((ac * frac).sum(1), 0) and np.allclose(ac.mean(0), 0) and np.abs(ac).max() <= 4 * c)

# C = I: with cover = I, clip reward = mean window reward and equal segments,
# A_clip + a_k = (r_k - group mean of r_k) / std(R)
M4, frac4 = segment_matrix(200, 10.0, 2.5, 4)  # 50 frames each
wr = rng.normal(size=(G, 4)) + np.array([3.0, 1.0, -1.0, -3.0])
R = wr.mean(1)
sd = R.std(ddof=1) + 1e-4
A = (R - R.mean()) / sd
check("C = I identity", np.allclose(A[:, None] + local_advantage(wr, R, frac4, cover1, 1e9),
                                    (wr - wr.mean(0)) / sd))

# ---- gradient of clip term + local term = -active (A r + a_k r_k) / (n T C) per element ----
n, T, C = 3, 250, 4
Mt, fr = torch.tensor(M), torch.tensor(frac)
lpe0 = torch.randn(n, T, C)
A_t = torch.randn(n)
aloc = torch.tensor(local_advantage(rng.normal(size=(n, W)), rng.normal(size=n), frac, cover, 5.0))
eps = 1e-4


def total_loss(lpe, old_lp, old_seg, A, al):
    """The trainer's loss: DDPO-clip on the clip-level ratio + local term under the same mask."""
    lp = lpe.mean(dim=(1, 2))
    r = torch.exp(lp - old_lp)
    lc = torch.maximum(-A * r, -A * r.clamp(1 - eps, 1 + eps)).mean()
    act = ppo_active(A, r, eps)
    ll, rs = local_loss(lpe.mean(2) @ Mt, old_seg, al, fr, act)
    return lc + ll, r.detach(), rs.detach(), act


def ref_grad(A, al, r, rs, act):
    m = A.shape[0]
    return -(act[:, None] * (A[:, None] * r[:, None] + al[:, seg_of] * rs[:, seg_of]))[:, :, None] / (m * T * C)


lpe = lpe0.clone().requires_grad_(True)
old_lp, old_seg = lpe0.mean(dim=(1, 2)), lpe0.mean(2) @ Mt
loss, r, rs, act = total_loss(lpe, old_lp, old_seg, A_t, aloc)
loss.backward()
ref = -(A_t[:, None, None] + aloc[:, seg_of][:, :, None]) / (n * T * C)
check("on-policy ratios = 1, nothing masked", torch.allclose(rs, torch.ones_like(rs)) and bool((act == 1).all()))
check("on-policy gradient = -(A + a_seg(f)) / (nTC)", torch.allclose(lpe.grad, ref.expand(n, T, C), atol=1e-12))

# clip-level ratio pushed past 1 +- eps in the direction of A for every sample -> PPO stops the
# clip term, and the local term with it: zero gradient in every segment
lpe2 = lpe0.clone().requires_grad_(True)
shift = torch.sign(A_t) * 10 * eps
loss2, _, _, act2 = total_loss(lpe2, old_lp - shift, old_seg - shift[:, None], A_t, aloc)
loss2.backward()
check("clip-level clip masks both terms -> zero gradient",
      bool((act2 == 0).all()) and torch.allclose(lpe2.grad, torch.zeros_like(lpe2.grad)))

# mixed: 4 samples clipped favourably (masked), 4 moved against A beyond eps (kept, PPO's
# pessimistic side), 4 inside the trust region; segment ratios off 1 by different amounts
n8 = 12
lpe8 = torch.randn(n8, T, C)
A8 = torch.tensor(rng.normal(size=n8))
al8 = torch.tensor(local_advantage(rng.normal(size=(n8, W)), rng.normal(size=n8), frac, cover, 5.0))
kind = torch.tensor([0] * 4 + [1] * 4 + [2] * 4)
mag = torch.where(kind == 2, 0.3 * eps, 10 * eps * (1 + torch.rand(n8)))
shift8 = torch.where(kind == 0, torch.sign(A8), -torch.sign(A8)) * mag
shift8[kind == 2] *= torch.sign(torch.randn(4))
seg_jit = 30 * eps * torch.randn(n8, K)
old_lp8 = lpe8.mean(dim=(1, 2)) - shift8
old_seg8 = lpe8.mean(2) @ Mt - shift8[:, None] - seg_jit
x8 = lpe8.clone().requires_grad_(True)
loss8, r8, rs8, act8 = total_loss(x8, old_lp8, old_seg8, A8, al8)
loss8.backward()
check("mixed: mask = favourable clips only", act8.tolist() == [0.0] * 4 + [1.0] * 8)
check("mixed: segment ratios really off 1", float((rs8 - 1).abs().max()) > 10 * eps)
check("mixed: gradient = -active (A r + a_k r_k) / (nTC)",
      torch.allclose(x8.grad, ref_grad(A8, al8, r8, rs8, act8).expand(n8, T, C), atol=1e-12))
xg = lpe8.clone().requires_grad_(True)  # the clip-level PPO term alone
rc = torch.exp(xg.mean(dim=(1, 2)) - old_lp8)
torch.maximum(-A8 * rc, -A8 * rc.clamp(1 - eps, 1 + eps)).mean().backward()
check("ppo_active = where the clip-level PPO term has a gradient",
      ((xg.grad.abs().sum(dim=(1, 2)) > 0).double() == act8).all().item())

# boundaries: PPO clips strictly beyond 1 +- eps; A = 0 and moves against A are never masked
Ab = torch.tensor([1.0, 1.0, -1.0, -1.0, 0.0, 0.0, 1.0, -1.0])
rb = torch.tensor([1 + eps, 1 + 2 * eps, 1 - eps, 1 - 2 * eps, 1 + 2 * eps, 1 - 2 * eps, 1 - 2 * eps, 1 + 2 * eps])
actb = ppo_active(Ab, rb, eps)
check("ppo_active boundaries: r = 1 +- eps kept, beyond masked, A = 0 kept",
      actb.tolist() == [1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0])
rl = rb.clone().requires_grad_(True)
torch.maximum(-Ab * rl, -Ab * rl.clamp(1 - eps, 1 + eps)).sum().backward()
check("ppo_active boundaries agree with the PPO term's gradient (A != 0)",
      ((rl.grad != 0).double() == actb)[Ab != 0].all().item())

# zero local advantage -> zero local loss
ll0, _ = local_loss(lpe0.mean(2) @ Mt, old_seg, 0 * aloc, fr, torch.ones(n))
check("zero local advantage -> zero local loss", float(ll0) == 0.0)

# ---- placebo control: derange_rows ----
ar = local_advantage(rng.normal(size=(G, W)), rng.normal(size=G), frac, cover, 5.0)
ar0 = ar.copy()
ok_perm, shifts = True, set()
for sd in range(200):
    sh = derange_rows(ar, np.random.default_rng([0, sd, 1]))
    src = [int(np.flatnonzero((np.abs(ar - row) < 1e-15).all(1))[0]) for row in sh]
    s = (src[0] - 0) % G
    shifts.add(s)
    ok_perm &= (sorted(src) == list(range(G)) and all(j != g for g, j in enumerate(src))
                and src == [(g + s) % G for g in range(G)]
                and np.allclose(sh.mean(0), 0) and np.allclose((sh * frac).sum(1), 0))
check("derange_rows: a cyclic shift of the rows, no sample keeps its own, both centrings kept", ok_perm)
check("derange_rows: shift covers 1 .. G-1, never 0", shifts == set(range(1, G)))
check("derange_rows: input untouched, same generator seed -> same output",
      np.array_equal(ar, ar0) and np.array_equal(derange_rows(ar, np.random.default_rng([0, 3, 1])),
                                                 derange_rows(ar, np.random.default_rng([0, 3, 1]))))

# ---- ablation: within-clip centring only (group_centre=False) ----
wr_c = rng.normal(size=(G, W))
cr_c = wr_c.mean(1) + 0.1 * rng.normal(size=G)
a_dbl = local_advantage(wr_c, cr_c, frac, cover, 1e9)
a_cc = local_advantage(wr_c, cr_c, frac, cover, 1e9, group_centre=False)
check("group_centre=True is the default", np.array_equal(a_dbl, local_advantage(wr_c, cr_c, frac, cover, 1e9, group_centre=True)))
check("clip-only centring: frame-weighted mean 0 per clip", np.allclose((a_cc * frac).sum(1), 0))
check("clip-only centring: group mean per segment not 0", not np.allclose(a_cc.mean(0), 0))
check("unclipped: double = clip-only minus its group mean per segment", np.allclose(a_dbl, a_cc - a_cc.mean(0)))
pos = np.array([1.0, 0.0, -1.0])  # a position effect shared by the group (windows score lower later)
prof_c = rng.normal(size=G)[:, None] + pos[None, :]
R_c = prof_c.mean(1) + 0.1 * rng.normal(size=G)
a_pos = local_advantage(prof_c, R_c, frac, cover, 1e9, group_centre=False)
check("clip-only centring credits the shared position effect to every sample alike",
      np.allclose(a_pos, a_pos[0]) and not np.allclose(a_pos[0], 0) and a_pos[0, 0] > 0 > a_pos[0, 3]
      and np.allclose(local_advantage(prof_c, R_c, frac, cover, 1e9), 0))
amax_c = np.abs(a_cc).max()
ac_c = local_advantage(wr_c, cr_c, frac, cover, 0.5 * amax_c, group_centre=False)
check("clip-only centring, clipped: weighted mean 0 per clip, |a| <= 2 adv_clip",
      np.allclose((ac_c * frac).sum(1), 0) and np.abs(ac_c).max() <= 2 * 0.5 * amax_c + 1e-12)

# ---- time-misalignment control: permute_segments ----
import itertools  # noqa: E402

perms = [np.array(q) for q in itertools.permutations(range(K))]
for fname, fr_t in (("250-frame segments", frac), ("very unequal segments", np.array([0.1, 0.2, 0.3, 0.4]))):
    ap_ = local_advantage(rng.normal(size=(G, W)), rng.normal(size=G), fr_t, cover, 5.0)
    ap0 = ap_.copy()
    outs, ok = {}, True
    for sd in range(2400):
        b, p = permute_segments(ap_, fr_t, np.random.default_rng([1, sd, 2]))
        shift_g = b - ap_[:, p]  # the re-centring: one constant per row
        ok &= (sorted(p.tolist()) == list(range(K)) and np.allclose(shift_g, shift_g[:, :1])
               and np.allclose(b.mean(0), 0) and np.allclose((b * fr_t).sum(1), 0))
        outs.setdefault(tuple(p.tolist()), []).append(b)
    check(f"permute_segments ({fname}): same permutation for every row, both centrings kept", ok)
    check(f"permute_segments ({fname}): all {len(perms)} permutations drawn, about uniformly",
          len(outs) == len(perms) and min(len(v) for v in outs.values()) > 50 and max(len(v) for v in outs.values()) < 150)
    check(f"permute_segments ({fname}): identity leaves a unchanged",
          np.allclose(outs[tuple(range(K))][0], ap_))
    mean_all = np.mean([outs[tuple(q.tolist())][0] for q in perms], axis=0)
    check(f"permute_segments ({fname}): average over all {len(perms)} permutations = 0", np.allclose(mean_all, 0))
    check(f"permute_segments ({fname}): input untouched, same generator seed -> same output",
          np.array_equal(ap_, ap0) and np.array_equal(permute_segments(ap_, fr_t, np.random.default_rng([1, 5, 2]))[0],
                                                       permute_segments(ap_, fr_t, np.random.default_rng([1, 5, 2]))[0]))
fr_u = np.array([0.1, 0.2, 0.3, 0.4])
au = local_advantage(rng.normal(size=(G, W)), rng.normal(size=G), fr_u, cover, 5.0)
q = np.array([3, 2, 1, 0])
check("unequal segments: a plain column reorder breaks the weighted row mean (re-centring needed)",
      not np.allclose((au[:, q] * fr_u).sum(1), 0))

# ---- reward_interface (model-free part) ----
try:
    from reward_interface import cut, temporal_reward
except Exception as e:  # scorers imports the RM feature modules; only on the cluster
    print("skip reward_interface:", type(e).__name__, e)
else:
    sr = 48000
    t = np.arange(10 * sr) / sr
    x = np.sin(2 * np.pi * 440 * t).astype(np.float32)
    loud_first = x * np.where(t < 5, 0.5, 0.05).astype(np.float32)
    r = temporal_reward("rms_split", None, [loud_first, loud_first[::-1].copy()], sr, 2.5, 2.5, 4)
    check("rms_split signs", (r[0] > [-20, -20, 20, 20]).all() and r[0, :2].min() < 0 and r[0, 2:].min() > 0)
    check("rms_split: loud-first clip wins", r[0].mean() > 5 and r[1].mean() < -5)
    r5 = temporal_reward("rms_split", None, [loud_first], sr, 5.0, 2.5, 3)
    check("rms_split: centred window = 0", r5[0, 1] == 0 and r5[0, 0] < 0 < r5[0, 2])
    sil = np.zeros(10 * sr, np.float32)
    check("rms_split floor", np.allclose(np.abs(temporal_reward("rms_split", None, [sil], sr, 2.5, 2.5, 4)), 60))
    ws = cut(np.arange(10 * sr - 100, dtype=np.float32), sr, 5.0, 2.5, 3)
    check("cut: 3 windows, last slightly short", [len(w) for w in ws] == [5 * sr, 5 * sr, 5 * sr - 100]
          and ws[1][0] == 2.5 * sr)
    try:
        cut(np.zeros(9 * sr, np.float32), sr, 5.0, 2.5, 3)
        raise RuntimeError("accepted a short clip")
    except ValueError:
        check("cut rejects short clip", True)
print("PASS")
