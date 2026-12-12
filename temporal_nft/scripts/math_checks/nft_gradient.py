"""Full backward gradient of tnft.objective.nft_loss with detached per-branch denominators (MATH_V3 sec. 4).

Per valid element of sample n (N_n valid elements, time t_n, weight w per frame), with
  u = eps - x0 (flow-matching target), e = v_old - u, delta = v - v_old,
  d+ = t mean|beta delta + e|, d- = t mean|e - beta delta|   (fp64, clamp 1e-5, detached),
  h = (1/d+ + 1/d-)/2, D = (1/d+ - 1/d-)/2, c = L (2w - 1):
  dLoss/dv = (1/b) (2 t^2 / N_n) [ beta (L h + c D) delta + (c h + L D) e ] + (1/b) 2 kappa (v - v_ref) / N_n.
Checked against autograd and against central finite differences of the loss with d+-, frozen.
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _util import ROOT, check, save  # noqa: E402

sys.path.insert(0, str(ROOT))
from tnft.objective import nft_loss  # noqa: E402

torch.set_default_dtype(torch.float64)


def setup(seed=0, b=2, f=12, c=3, offpolicy=.3, beta=1.0):
    g = torch.Generator().manual_seed(seed)
    x0 = torch.randn(b, f, c, generator=g)
    eps = torch.randn(b, f, c, generator=g)
    t = torch.tensor([.35, .8])[:b]
    noised = (1 - t[:, None, None]) * x0 + t[:, None, None] * eps
    u = eps - x0
    old = u + .6 * torch.randn(b, f, c, generator=g)                  # old-policy error e = old - u
    cur = old + offpolicy * torch.randn(b, f, c, generator=g)          # delta != 0: off-policy step
    ref = old + .2 * torch.randn(b, f, c, generator=g)
    w = torch.rand(b, f, generator=g)
    valid = torch.ones(b, f, dtype=torch.bool)
    valid[0, -3:] = False                                              # masked frames
    return dict(x0=x0, noised=noised, t=t, u=u, old=old, cur=cur, ref=ref, w=w, valid=valid, beta=beta)


def loss_of(v, s, L=5., kappa=1e-4):
    return nft_loss(v, s["old"], s["ref"], s["x0"], s["noised"], s["t"], s["w"], beta=s["beta"], adv_clip=L,
                    reference_coefficient=kappa, frame_valid=s["valid"])[0]


def denominators(v, s):
    beta, t = s["beta"], s["t"][:, None, None]
    m = s["valid"][..., None].double()
    N = s["valid"].sum(1) * v.shape[-1]
    xp = s["noised"] - t * (beta * v + (1 - beta) * s["old"])
    xn = s["noised"] - t * ((1 + beta) * s["old"] - beta * v)
    dp = ((xp - s["x0"]).abs() * m).sum((1, 2)) / N
    dn = ((xn - s["x0"]).abs() * m).sum((1, 2)) / N
    return dp.clamp_min(1e-5), dn.clamp_min(1e-5), N


def formula(v, s, L=5., kappa=1e-4):
    beta, t = s["beta"], s["t"][:, None, None]
    dp, dn, N = denominators(v, s)
    h = (1 / dp + 1 / dn)[:, None, None] / 2
    D = (1 / dp - 1 / dn)[:, None, None] / 2
    w = s["w"][..., None]
    c = L * (2 * w - 1)
    e = s["old"] - s["u"]
    delta = v - s["old"]
    m = s["valid"][..., None].double()
    Nn = N[:, None, None]
    pol = 2 * t ** 2 / Nn * (beta * (L * h + c * D) * delta + (c * h + L * D) * e)
    refg = 2 * kappa * (v - s["ref"]) / Nn
    return (pol + refg) * m / v.shape[0], dict(h=h, D=D, dp=dp, dn=dn)


def frozen_loss(v, s, dp, dn, L=5., kappa=1e-4):
    """The same loss with the denominators held fixed (what backward differentiates)."""
    beta, t = s["beta"], s["t"][:, None, None]
    m = s["valid"][..., None].double()
    N = s["valid"].sum(1) * v.shape[-1]
    xp = s["noised"] - t * (beta * v + (1 - beta) * s["old"])
    xn = s["noised"] - t * ((1 + beta) * s["old"] - beta * v)
    w = s["w"][..., None]
    pol = L / beta * ((w * (xp - s["x0"]) ** 2 / dp[:, None, None] + (1 - w) * (xn - s["x0"]) ** 2 / dn[:, None, None])
                      * m).sum((1, 2)) / N
    dev = (((v - s["ref"]) ** 2) * m).sum((1, 2)) / N
    return (pol + kappa * dev).mean()


def run(quick=False):
    res = {}
    for beta in (1.0, .1):
        s = setup(beta=beta)
        v = s["cur"].clone().requires_grad_(True)
        loss_of(v, s).backward()
        auto = v.grad.detach()
        ana, parts = formula(s["cur"], s)
        err = (auto - ana).abs().max().item()
        check(res, f"autograd_equals_formula_beta{beta}", err < 1e-12 * max(1, auto.abs().max().item()), f"{err:.1e}")
        # central finite differences of the frozen-denominator loss
        dp, dn = parts["dp"], parts["dn"]
        rng = np.random.default_rng(0)
        idx = [tuple(int(rng.integers(0, n)) for n in s["cur"].shape) for _ in range(40)]
        fd_err, full_gap = 0., 0.
        hstep = 1e-6
        for i in idx:
            vp, vm = s["cur"].clone(), s["cur"].clone()
            vp[i] += hstep
            vm[i] -= hstep
            fd = (frozen_loss(vp, s, dp, dn) - frozen_loss(vm, s, dp, dn)) / (2 * hstep)
            fd_err = max(fd_err, abs(fd.item() - auto[i].item()))
            full = (loss_of(vp, s) - loss_of(vm, s)) / (2 * hstep)   # denominators recomputed
            full_gap = max(full_gap, abs(full.item() - auto[i].item()))
        check(res, f"finite_difference_frozen_beta{beta}", fd_err < 1e-7, f"{fd_err:.1e}")
        res[f"gap_to_true_gradient_beta{beta}"] = full_gap      # backward is not grad of the loss
        check(res, f"masked_frames_zero_grad_beta{beta}", auto[0, -3:].abs().max().item() == 0.)
        res[f"denominators_beta{beta}"] = {"dp": parts["dp"].tolist(), "dn": parts["dn"].tolist()}
    # on-policy: delta = 0 -> d+ = d-, D = 0, gradient = (2 t^2/(N d)) c e  (Prop 9)
    s = setup(offpolicy=0.)
    ana, parts = formula(s["cur"], s, kappa=0.)
    check(res, "onpolicy_D_zero", parts["D"].abs().max().item() == 0.)
    e = s["old"] - s["u"]
    w = s["w"][..., None]
    N = (s["valid"].sum(1) * 3)[:, None, None]
    expect = 2 * s["t"][:, None, None] ** 2 / (N * parts["dp"][:, None, None]) * 5 * (2 * w - 1) * e
    expect = expect * s["valid"][..., None] / 2
    check(res, "onpolicy_reduces_to_prop9", (ana - expect).abs().max().item() < 1e-12)
    # scale invariance: w = 1/2 and delta parallel to e -> gradient exactly zero (no proximal pull along e)
    s = setup()
    s["w"] = torch.full_like(s["w"], .5)
    e = s["old"] - s["u"]
    for eps_ in (.05, .3, .6):
        v = (s["old"] + eps_ * e).clone().requires_grad_(True)
        loss_of(v, s, kappa=0.).backward()
        g_par = v.grad.abs().max().item()
        v2 = (s["old"] + eps_ * e.abs().mean() * torch.randn_like(e)).clone().requires_grad_(True)
        loss_of(v2, s, kappa=0.).backward()
        res[f"w_half_grad_parallel_{eps_}"] = g_par
        res[f"w_half_grad_random_{eps_}"] = v2.grad.abs().max().item()
    check(res, "w_half_no_pull_along_e", max(res[f"w_half_grad_parallel_{x}"] for x in (.05, .3, .6)) < 1e-12,
          "|grad| along delta || e vs random delta: "
          f"{res['w_half_grad_parallel_0.3']:.1e} vs {res['w_half_grad_random_0.3']:.1e}")
    # any w: along delta = eps * e the gradient equals the on-policy one, (2 t^2/(N d0)) c e, for |beta eps| < 1
    s = setup()
    e = s["old"] - s["u"]
    base, _ = formula(s["old"], s, kappa=0.)
    worst = 0.
    for eps_ in (-.4, .2, .7):
        g, _ = formula(s["old"] + eps_ * e, s, kappa=0.)
        worst = max(worst, (g - base).abs().max().item())
    check(res, "parallel_offpolicy_equals_onpolicy", worst < 1e-12, f"{worst:.1e}")
    # credit-independent drift: w = 1/2 but d+ != d-: coefficient on e is L*D != 0
    s = setup()
    s["w"] = torch.full_like(s["w"], .5)
    _, parts = formula(s["cur"], s, kappa=0.)
    check(res, "zero_credit_e_coefficient_LD", parts["D"].abs().max().item() > 1e-3,
          f"D = {parts['D'].flatten().tolist()[:2]}")
    # first-order D for small delta: D ~ -beta t mean(sign(e) delta) / d^2
    s = setup(offpolicy=1e-4)
    _, parts = formula(s["cur"], s, kappa=0.)
    e = s["old"] - s["u"]
    delta = s["cur"] - s["old"]
    m = s["valid"][..., None].double()
    N = s["valid"].sum(1) * 3
    sgn = ((torch.sign(e) * delta) * m).sum((1, 2)) / N
    d0 = s["t"] * ((e.abs() * m).sum((1, 2)) / N)
    pred = -s["beta"] * s["t"] * sgn / d0 ** 2
    D2 = parts["D"][:, 0, 0]
    rel = ((D2 - pred).abs() / pred.abs()).max().item()
    check(res, "first_order_D", rel < 1e-2, f"rel err {rel:.1e}")
    return res


if __name__ == "__main__":
    out = run()
    print(save("nft_gradient", out))
    for k, v in out["checks"].items():
        print(("PASS " if v["ok"] else "FAIL ") + k, v["detail"] if v["detail"] is not None else "")
    print({k: v for k, v in out.items() if k.startswith("gap") or k.startswith("w_half")})
