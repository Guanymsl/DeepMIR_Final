"""A3: DiffusionNFT on ACE-Step 1.5 (Zheng et al. 2025, arXiv 2509.16117; official NVlabs/DiffusionNFT
scripts/train_nft_sd3.py at commit cbb14f84, vendored unmodified in temporal_nft/third_party/DiffusionNFT/).

ACE-Step and SD3 share the rectified-flow convention: t in [0, 1] (t = 1 noise), x_t = (1 - t) x_0 + t eps, the
network predicts v = eps - x_0, so x0_hat = x_t - t v. Per round (one prompt, G clips sampled with the OLD policy by
the stock ODE):
  r_i  = clip(0.5 + clip(A_i, -A_max, A_max) / (2 A_max), 0, 1)                  (reward -> optimality probability)
  v+   = beta v_theta + (1 - beta) v_old,   v- = (1 + beta) v_old - beta v_theta (implicit positive / negative policy)
  L    = A_max / beta * [ r ||x_t - t v+ - x_0||^2 / w+ + (1 - r) ||x_t - t v- - x_0||^2 / w- ]
         + c_ref ||v_theta - v_ref||^2                                             (w+- detached mean-abs errors)
with t drawn from the sampling grid (train_timesteps_per_sample indices per clip) and eps from a seeded generator.
The loss is tnft.objective.nft_loss (reviewed port of official lines 929-970); v_ref is the initial LoRA (= base),
v_old the EMA-like old policy updated after each step with upstream return_decay type 1. One backward per (clip,
timestep) with loss / (G t), one clip_grad_norm_, ONE optimizer.step() per round.
"""
from __future__ import annotations

import torch

from . import NonRetryableError, setup_paths

setup_paths()
from tnft.objective import nft_loss  # noqa: E402


def nft_weights(advantages, adv_clip: float) -> torch.Tensor:
    """Official reward transform r = clamp(0.5 + clip(A)/(2 A_max), 0, 1) (equal to tnft credit 'standard', clip)."""
    a = torch.as_tensor(advantages, dtype=torch.float32)
    return (0.5 + a / (2 * adv_clip)).clamp(0, 1)


def nft_update(policy, opt, items, weights, timesteps, noise_seeds, ncfg: dict, adv_clip: float,
               max_grad_norm: float, round_index: int, loss_scale: float = 1.0) -> dict:
    """items: [(clean latent [1, T, C], conditioning dict)] of the G rollouts; weights [G]; timesteps[k] = grid
    indices; noise_seeds[k][j] = seed of the forward-noising draw. loss_scale (extension hook, default 1 = formal):
    every backward uses loss * loss_scale (prompt importance weight); the logged loss stays unscaled."""
    G, dev = len(items), policy.device
    opt.zero_grad(set_to_none=True)
    losses, pol, dev_ref, dev_old, backward = [], [], [], [], 0
    for k, (clean, cond) in enumerate(items):
        x0 = clean.to(dev)
        js = timesteps[k]
        for j in js:
            t = torch.tensor([policy.ts[j]], device=dev)
            g = torch.Generator(device=dev).manual_seed(int(noise_seeds[k][j]))
            noise = torch.randn(x0.shape, generator=g, device=dev)
            xt = (1 - t[:, None, None]) * x0 + t[:, None, None] * noise
            with torch.no_grad():
                with policy.use_state(policy.old_state):
                    old = policy.velocity(xt, t, cond).detach()
                with policy.use_state(policy.reference_state):
                    ref = policy.velocity(xt, t, cond).detach()
            cur = policy.velocity(xt, t, cond)
            loss, d = nft_loss(cur, old, ref, x0, xt, t, weights[k:k + 1].to(dev), beta=float(ncfg["beta"]),
                               adv_clip=adv_clip, reference_coefficient=float(ncfg["reference_coefficient"]))
            if not torch.isfinite(loss):
                raise NonRetryableError(f"non-finite NFT loss at round {round_index}")
            ((loss if loss_scale == 1.0 else loss * loss_scale) / (G * len(js))).backward()
            backward += 1
            losses.append(float(loss.detach()))
            pol.append(float(d["policy_loss"]))
            dev_ref.append(float(d["reference_deviation"]))
            dev_old.append(float(d["old_deviation"]))
            del cur, old, ref, loss
    norm = torch.nn.utils.clip_grad_norm_(policy.lora_params, max_grad_norm)
    if not torch.isfinite(norm):
        raise NonRetryableError(f"non-finite NFT gradient norm at round {round_index}")
    opt.step()
    decay = policy.update_old(round_index, int(ncfg["old_decay_type"]))
    m = len(losses)
    return {"loss": sum(losses) / m, "grad_norm": float(norm), "backward_calls": backward, "optimizer_steps": 1,
            "loss_inputs": weights.tolist(), "nft_policy_loss": sum(pol) / m,
            "reference_deviation": sum(dev_ref) / m, "nft_old_deviation": sum(dev_old) / m, "nft_old_decay": decay}
