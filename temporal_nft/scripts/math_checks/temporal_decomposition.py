"""Temporal vs standard NFT at a fixed policy and rollout (MATH_V3 sec. 5).

Identity (class A): with detached denominators (they do not depend on w),
    L_T - L_G = (L/beta) sum_n (1/N_n) sum_{k,ch} (w_k - w_G) (l+_k - l-_k),
    l+- = t^2 |x0hat+- - x0|^2 / d+-,
so the loss, its gradient and any optimizer update differ through Delta w = w_T - w_G only.
Counterexamples: mean-preserving Delta w (sum_k q_k Delta w_k = 0) still changes the loss, the gradient and the
AdamW update; equal expected gradient (random permutation) still gives a different expected AdamW update;
clipping makes everything piecewise linear in lambda.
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
B, F, C, P = 2, 30, 4, 6        # samples, frames (1 per second), channels, parameters


def problem(seed=0):
    g = torch.Generator().manual_seed(seed)
    feats = torch.randn(B, F, C, P, generator=g) / P ** .5     # v = feats @ theta (a linear "network")
    theta0 = torch.randn(P, generator=g)
    x0 = torch.randn(B, F, C, generator=g)
    eps = torch.randn(B, F, C, generator=g)
    t = torch.tensor([.4, .7])
    noised = (1 - t[:, None, None]) * x0 + t[:, None, None] * eps
    old = feats @ (theta0 + .05 * torch.randn(P, generator=g))
    ref = feats @ (theta0 + .05 * torch.randn(P, generator=g))
    return dict(feats=feats, theta0=theta0, x0=x0, noised=noised, t=t, old=old, ref=ref)


def loss(theta, pr, w):
    v = pr["feats"] @ theta
    return nft_loss(v, pr["old"], pr["ref"], pr["x0"], pr["noised"], pr["t"], w)[0]


def grad(theta, pr, w):
    th = theta.clone().requires_grad_(True)
    loss(th, pr, w).backward()
    return th.grad.detach()


def branch_terms(theta, pr, beta=1., L=5.):
    """l+_k - l-_k per sample and frame (channel-summed, /N), denominators at theta."""
    v = pr["feats"] @ theta
    t = pr["t"][:, None, None]
    xp = pr["noised"] - t * (beta * v + (1 - beta) * pr["old"])
    xn = pr["noised"] - t * ((1 + beta) * pr["old"] - beta * v)
    dp = (xp - pr["x0"]).abs().mean((1, 2)).clamp_min(1e-5)[:, None, None]
    dn = (xn - pr["x0"]).abs().mean((1, 2)).clamp_min(1e-5)[:, None, None]
    lp = ((xp - pr["x0"]) ** 2 / dp).sum(-1) / (F * C)
    ln = ((xn - pr["x0"]) ** 2 / dn).sum(-1) / (F * C)
    return L / beta * (lp - ln)


def adamw_step(theta, g, state, lr=1e-2, wd=1e-2):
    p = torch.nn.Parameter(theta.clone())
    opt = torch.optim.AdamW([p], lr=lr, weight_decay=wd)
    opt.state[p] = {k: v.clone() if torch.is_tensor(v) else v for k, v in state.items()}
    p.grad = g.clone()
    opt.step()
    return p.detach() - theta


def warm_state(pr, steps=5, seed=1):
    """An AdamW state after a few earlier noisy steps (identical for both arms)."""
    g = torch.Generator().manual_seed(seed)
    p = torch.nn.Parameter(pr["theta0"].clone())
    opt = torch.optim.AdamW([p], lr=1e-2, weight_decay=1e-2)
    for _ in range(steps):
        p.grad = torch.randn(P, generator=g) * .1
        opt.step()
    st = opt.state[p]
    return {"step": st["step"].clone(), "exp_avg": st["exp_avg"].clone(), "exp_avg_sq": st["exp_avg_sq"].clone()}


def run(quick=False):
    res = {}
    pr = problem()
    th = pr["theta0"]
    rng = np.random.default_rng(0)
    wG = torch.tensor([.62, .38])[:, None].expand(B, F).clone()
    # mean-preserving temporal weights: w_T = w_G + Delta, each row of Delta has mean 0, stays in [0, 1]
    delta = torch.tensor(rng.standard_normal((B, F))) * .08
    delta -= delta.mean(1, keepdim=True)
    wT = wG + delta
    assert (wT >= 0).all() and (wT <= 1).all()
    lG, lT = loss(th, pr, wG), loss(th, pr, wT)
    pred = (delta * branch_terms(th, pr)).sum(1).mean()
    check(res, "identity_LT_minus_LG", abs((lT - lG) - pred).item() < 1e-12, f"{(lT - lG).item():.4e} vs {pred.item():.4e}")
    check(res, "mean_preserving_changes_loss", abs((lT - lG).item()) > 1e-4, f"{(lT - lG).item():.3e}")
    gG, gT = grad(th, pr, wG), grad(th, pr, wT)
    gL = gT - gG
    check(res, "mean_preserving_changes_gradient", gL.norm().item() > 1e-4 * gG.norm().item(),
          f"|gL|/|gG| = {gL.norm().item() / gG.norm().item():.3f}, cos(gG, gL) = "
          f"{(gG @ gL / gG.norm() / gL.norm()).item():+.3f}")
    res["norms"] = {"gG": gG.norm().item(), "gL": gL.norm().item(), "gT": gT.norm().item(),
                    "cos": (gG @ gL / gG.norm() / gL.norm()).item()}
    check(res, "pythagoras_norms", abs(gT.norm() ** 2 - gG.norm() ** 2 - gL.norm() ** 2 - 2 * gG @ gL).item() < 1e-12)
    st = warm_state(pr)
    uG, uT = adamw_step(th, gG, st), adamw_step(th, gT, st)
    check(res, "mean_preserving_changes_adamw_update", (uT - uG).norm().item() > 1e-6,
          f"|dU| = {(uT - uG).norm().item():.2e}, |U_G| = {uG.norm().item():.2e}")
    # zero mean over permutations: E_pi[g_T] = g_G exactly (loss linear in w), but E_pi[AdamW update] != update(g_G)
    perms = [torch.tensor(rng.permutation(F)) for _ in range(2000 if not quick else 300)]
    gs = torch.stack([grad(th, pr, wG + delta[:, p]) for p in perms])
    all_cyc = torch.stack([grad(th, pr, wG + delta.roll(k, 1)) for k in range(F)]).mean(0)
    check(res, "cyclic_average_gradient_equals_standard", (all_cyc - gG).abs().max().item() < 1e-12,
          "average over the F cyclic shifts (a uniform transitive group)")
    usgd = -1e-2 * gs.mean(0)
    for name, state in (("fresh", {"step": torch.tensor(0.), "exp_avg": torch.zeros(P), "exp_avg_sq": torch.zeros(P)}),
                        ("warm", st)):
        us = torch.stack([adamw_step(th, g_, state) for g_ in gs])
        u0 = adamw_step(th, gG, state)
        gap = (us.mean(0) - u0).norm().item() / u0.norm().item()
        mc = (us.std(0) / len(perms) ** .5).norm().item() / u0.norm().item()
        res[f"perm_adamw_gap_{name}"] = {"gap": gap, "mc_se": mc}
        if name == "fresh":
            check(res, "perm_mean_gradient_same_but_adamw_differs", gap > 5 * mc,
                  f"first AdamW step: |E[U_perm] - U_std| / |U_std| = {gap:.3f} (MC se {mc:.3f})")
    check(res, "sgd_is_linear_so_mean_update_matches", (usgd + 1e-2 * gs.mean(0)).abs().max().item() < 1e-15)
    # lambda-linearity: w(lam) = clip(w_G + lam * Delta_unit); loss second difference != 0 once clipping binds
    unit = delta / delta.abs().max()
    lams = np.linspace(0, 1.2, 25)
    Ls = [loss(th, pr, (wG + lam * unit).clamp(0, 1)).item() for lam in lams]
    second = np.diff(Ls, 2)
    first_sat = lams[np.argmax([((wG + lam * unit) > 1).any().item() or ((wG + lam * unit) < 0).any().item()
                                 for lam in lams])]
    pre = np.abs(second[lams[2:] < first_sat - 1e-9]).max()
    post = np.abs(second[lams[1:-1] > first_sat + .1]).max()
    check(res, "lambda_linear_until_clip", pre < 1e-12 and post > 1e-8,
          f"max |2nd diff| before saturation {pre:.1e}, after {post:.1e}, first saturation at lambda {first_sat:.2f}")
    res["lambda_curve"] = {"lambda": lams.tolist(), "loss": Ls}
    return res


if __name__ == "__main__":
    out = run()
    print(save("temporal_decomposition", out))
    for k, v in out["checks"].items():
        print(("PASS " if v["ok"] else "FAIL ") + k, v["detail"] if v["detail"] is not None else "")
