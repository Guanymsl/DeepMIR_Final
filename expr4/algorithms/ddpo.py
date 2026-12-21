"""A1: DDPO on ACE-Step 1.5 (Black et al. 2023, arXiv 2305.13301), DDPO-IS with the PPO-clipped ratio, rollout =
the Flow-SDE of the rectified flow (Flow-GRPO, Liu et al. 2025, arXiv 2505.05470), one inner epoch per round.

Port of the reviewed tnft.ddpo.train_group restricted to method "ddpo" (lambda_local = 0, so no temporal credit),
with passes = 1 and the parity rule taken from the config instead of the hard-coded PARITY_LIMIT. Per round:
  1. reference means mu_ref(x_k) under the initial LoRA (no grad) for the KL term;
  2. old log-probabilities log p_old(x_{k+1} | x_k) recomputed in the training layout before any update (grad mode,
     detached), with replay checks against the rollout record: identical time grid, identical std per step,
     per-element |log p_replay - log p_rollout| (parity rule), and the transition-mean gap
     max |mu_replay - (x_{k+1} - sigma_k eps_k)| / sigma_k with eps_k regenerated from the rollout noise seed;
  3. L = mean_{i,k} [ max(-A_i rho, -A_i clip(rho, 1-c, 1+c)) + beta KL_k ],
     rho = exp((log p_theta - log p_old) / (T C)) (per-element mean log-ratio, as tnft), and
     KL_k = ||mu_theta - mu_ref||^2 / (T C) / (2 sigma_k^2) (Gaussian transitions with equal variance);
     one backward per (sample, timestep) with loss / (G t), one clip_grad_norm_, ONE optimizer.step().
With one inner epoch rho = 1 at the (only) pass, so the clip is inactive and the gradient equals the score-function
gradient -A_i grad log p_theta (DDPO-SF); the first-pass check |log rho| <= clip / 2 guards that.
"""
from __future__ import annotations

import math

import torch

from . import NonRetryableError, setup_paths

setup_paths()
from tnft.ddpo import ppo_loss  # noqa: E402  (reviewed elementwise PPO surrogate)


class ReplayError(NonRetryableError):
    pass


def ddpo_update(policy, opt, trajs, timesteps, advantages, dcfg: dict, adv_clip: float, max_grad_norm: float,
                round_index: int, loss_scale: float = 1.0) -> dict:
    """loss_scale (extension hook, default 1 = formal): every backward uses loss * loss_scale (prompt importance
    weight of a non-uniform prompt sampler); the logged loss stays unscaled."""
    n = len(trajs)
    clip, beta = float(dcfg["clip_range"]), float(dcfg["kl_beta"])
    rec_above, abort_above = float(dcfg["parity"]["record_above"]), float(dcfg["parity"]["abort_above"])
    if int(dcfg.get("inner_epochs", 1)) != 1:
        raise ValueError("Expr4 DDPO uses exactly one inner epoch (one optimizer.step() per round)")
    dev = policy.device
    adv = torch.as_tensor(advantages, dtype=torch.float32).clamp(-adv_clip, adv_clip)
    for tr in trajs:
        if list(tr.timesteps) != list(policy.ts):
            raise ReplayError("rollout time grid differs from the replay time grid")
    # 1. frozen reference (initial LoRA), cached before any backward pass
    with torch.no_grad(), policy.use_state(policy.reference_state):
        ref_means = {(i, j): policy.log_probability(tr, j)[2].float().cpu()
                     for i, tr in enumerate(trajs) for j in timesteps[i]}
    # 2. old log-probs in the training layout + replay checks
    old, events = {}, []
    parity_max = mean_gap_max = 0.0
    for i, tr in enumerate(trajs):
        frames, channels = tr.xs.shape[-2:]
        eps = policy.replay_noise(tr)
        for j in timesteps[i]:
            out = policy.log_probability(tr, j)
            old[i, j] = out[1][0].detach()
            with torch.no_grad():
                x = tr.xs[j][None].to(dev)
                _, std = policy.transition(x, out[3].detach(), j)
                if std != tr.stds[j]:
                    raise ReplayError(f"round {round_index} sample {i} step {j}: replay std {std!r} != rollout {tr.stds[j]!r}")
                a = tr.xs[j + 1][None].to(dev)
                gap_mean = float(((out[2].detach().float() - (a - std * eps[j][None])).abs().max()) / std)
            del out
            gap = float(abs(old[i, j] - tr.logp_joint[j].to(old[i, j].device))) / (frames * channels)
            parity_max = max(parity_max, gap)
            mean_gap_max = max(mean_gap_max, gap_mean)
            if gap > rec_above:
                events.append({"round": round_index, "sample": i, "step": j, "gap": gap,
                               "action": "abort" if gap > abort_above else "recorded"})
            if gap > abort_above:
                err = ReplayError(f"DDPO rollout/replay log-prob gap {gap:.4g} > {abort_above} at round {round_index}, "
                                  f"sample {i}, step {j}")
                err.events = events
                raise err
    # 3. one inner epoch, one optimizer step
    opt.zero_grad(set_to_none=True)
    recs, backward, first_pass = [], 0, 0.0
    for i, tr in enumerate(trajs):
        frames, channels = tr.xs.shape[-2:]
        for j in timesteps[i]:
            _, joint, mean, _ = policy.log_probability(tr, j)
            diff = (joint[0] - old[i, j]) / (frames * channels)
            loss, active, ratio = ppo_loss(diff, adv[i].to(dev), clip)
            first_pass = max(first_pass, float(abs(diff.detach())))
            if first_pass > float(dcfg["first_pass_limit"]):
                raise ReplayError(f"DDPO first-pass log-ratio {first_pass:.3g} exceeds {dcfg['first_pass_limit']} "
                                  f"(round {round_index}, step {j})")
            kl = (mean - ref_means[i, j].to(dev)).square().mean() / (2 * tr.stds[j] ** 2)
            loss = loss + beta * kl
            if not torch.isfinite(loss):
                raise NonRetryableError(f"non-finite DDPO loss at round {round_index}")
            ((loss if loss_scale == 1.0 else loss * loss_scale) / (n * len(timesteps[i]))).backward()
            backward += 1
            r = float(ratio.detach())
            recs.append({"loss": float(loss.detach()), "kl": float(kl.detach()), "outside": abs(r - 1) > clip,
                         "clipped": not bool(active)})
    norm = torch.nn.utils.clip_grad_norm_(policy.lora_params, max_grad_norm)
    if not torch.isfinite(norm):
        raise NonRetryableError(f"non-finite DDPO gradient norm at round {round_index}")
    opt.step()
    m = len(recs)
    return {"loss": sum(r["loss"] for r in recs) / m, "grad_norm": float(norm), "backward_calls": backward,
            "optimizer_steps": 1, "loss_inputs": adv.tolist(),
            "ddpo_kl": sum(r["kl"] for r in recs) / m, "reference_deviation": sum(r["kl"] for r in recs) / m,
            "ddpo_clip_fraction": sum(r["clipped"] for r in recs) / m,
            "ddpo_ratio_outside_fraction": sum(r["outside"] for r in recs) / m,
            "logprob_check_max": parity_max, "ddpo_parity_events": len(events), "parity_events": events,
            "ddpo_first_pass_max": first_pass, "ddpo_mean_gap_max": mean_gap_max}


def ddpo_rollout(policy, caption: str, seed: int):
    """One Flow-SDE trajectory under the CURRENT LoRA (on-policy), with its decoded audio."""
    tr = policy.trajectory(caption, seed)
    if tr.audio is None:
        raise RuntimeError("DDPO rollout returned no audio")
    if not math.isfinite(float(tr.audio.abs().max())):
        raise NonRetryableError("DDPO rollout produced non-finite audio")
    return tr
