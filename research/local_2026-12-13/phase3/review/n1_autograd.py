"""Independent check of Lemma N1 and the A6 identity against the pinned vendor code. CPU only.

N1: at current == old, d policy_i / d v_if = -(2 t_i / (d_i F C)) clip(c_{i,t(f)}, -L, L) e_if,
    e = x0hat_old - x0.  (The loss is .mean() over the batch, so dloss/dv = N1 / b.)
Also: (a) exact affinity of the policy gradient in w at current != old (null/glob/loc decomposition),
      (b) A6 identity c = (1-lam) a + lam (r - rbar_t)/s for uniform q, and its failure for heterogeneous q,
      (c) K3 row-centring sum_t q_it l_it = 0 for heterogeneous q.
"""
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vendor"))
from objective_a702250 import nft_loss  # noqa: E402
import credit_codex_worktree as cr  # noqa: E402

torch.manual_seed(0)
torch.set_default_dtype(torch.float64)
L = 5.0


def n1_check(b=4, F=12, C=5, T=4, mask_frac=None, beta=1.0):
    fpb = F // T
    x0 = torch.randn(b, F, C)
    eps = torch.randn(b, F, C)
    t = 0.05 + 0.9 * torch.rand(b)
    xt = (1 - t)[:, None, None] * x0 + t[:, None, None] * eps
    v_old = torch.randn(b, F, C)
    cur = v_old.clone().requires_grad_(True)
    ref = cur.detach().clone()                # zero reference gradient at this point
    c_bins = 4.0 * torch.randn(b, T)          # some saturate (|c|>5)
    w_bins = (0.5 + c_bins / (2 * L)).clamp(0, 1)
    w = w_bins.repeat_interleave(fpb, dim=1)
    valid = None
    if mask_frac is not None:
        valid = torch.ones(b, F, dtype=torch.bool)
        valid[0, -3:] = False
        valid[2, -5:] = False
    loss, _ = nft_loss(cur, v_old, ref, x0, xt, t, w, beta=beta, adv_clip=L, frame_valid=valid)
    loss.backward()
    g = cur.grad
    vv = torch.ones(b, F, dtype=torch.bool) if valid is None else valid
    Fi = vv.sum(-1).double()
    x0hat = xt - t[:, None, None] * v_old
    e = x0hat - x0
    d = ((e.abs() * vv[..., None]).sum((1, 2)) / (Fi * C)).clamp_min(1e-5)
    cc = c_bins.clamp(-L, L).repeat_interleave(fpb, dim=1)
    pred = -(2 * t / (d * Fi * C))[:, None, None] * cc[..., None] * e * vv[..., None]
    pred = pred / b
    return float((g - pred).abs().max()), float(g.abs().max())


def affinity_check(b=3, F=8, C=4):
    """policy gradient at current != old is exactly affine in w (dp, dn detached)."""
    x0 = torch.randn(b, F, C); eps = torch.randn(b, F, C); t = 0.1 + 0.8 * torch.rand(b)
    xt = (1 - t)[:, None, None] * x0 + t[:, None, None] * eps
    v_old = torch.randn(b, F, C); v_cur = v_old + 0.3 * torch.randn(b, F, C)
    ref = torch.randn(b, F, C)

    def grad(w):
        cur = v_cur.clone().requires_grad_(True)
        loss, _ = nft_loss(cur, v_old, ref, x0, xt, t, w, beta=1.0, adv_clip=L)
        loss.backward()
        return cur.grad
    w0 = torch.full((b, F), 0.5); w1 = torch.rand(b, F); w2 = torch.rand(b, F)
    g0, g1, g2, g12 = grad(w0), grad(w1), grad(w2), grad(0.5 * (w1 + w2))
    return float((g12 - 0.5 * (g1 + g2)).abs().max()), float(g1.abs().max())


def a6_identity(G=4, T=6, lam=0.7, hetero=False):
    r = torch.randn(G, T)
    if hetero:
        mask = torch.ones(G, T, dtype=torch.bool); mask[1, -2:] = False; mask[3, -1:] = False
        mass = torch.rand(G, T) + 0.2
    else:
        mask, mass = None, None
    w, st = cr.credit_weights(r, mask=mask, mass=mass, method="double_centered", strength=lam,
                              adv_clip=1e6, mapping="clip")
    q = st["q"]; loc = st["local_advantage"]; ag = st["global_advantage"]
    c = ag[:, None] + lam * loc
    m = torch.ones(G, T, dtype=torch.bool) if mask is None else mask
    R = (q * torch.where(m, r, 0)).sum(-1)
    s = R.std(unbiased=False) + 1e-4
    rbar = (torch.where(m, r, 0)).sum(0) / m.sum(0)
    ident = (1 - lam) * ag[:, None] + lam * (r - rbar) / s
    row = (q * loc).sum(-1).abs().max()
    return float(((c - ident) * m).abs().max()), float(row)


if __name__ == "__main__":
    print("N1 full mask       max|g-pred|, max|g| :", n1_check())
    print("N1 with frame mask max|g-pred|, max|g| :", n1_check(mask_frac=True))
    print("N1 beta=0.3        max|g-pred|, max|g| :", n1_check(beta=0.3))
    print("affinity in w at cur!=old (residual, scale):", affinity_check())
    print("A6 identity uniform q (resid, rowsum):", a6_identity())
    print("A6 identity heterogeneous q/mask (resid, rowsum):", a6_identity(hetero=True))
