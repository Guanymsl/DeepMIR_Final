"""DDPO PPO surrogate and DeepMIR-style local credit under the AIME protocol.

All methods share the Flow-SDE rollout, the old-policy recompute and the reference KL. With
rho the whole-clip ratio, rho_k the ratio of second k (both per-element mean log-ratios),
q_k the frame fraction of second k, a_i the global and l_ik the local advantage, and
l^clip(rho, A) = max(-A rho, -A clip(rho, 1-eps, 1+eps)) the PPO surrogate:

  ddpo          L = l^clip(rho, a_i)                                  standard Flow-GRPO
  local_ddpo    L = l^clip(rho, a_i) + lambda sum_k q_k l^clip(rho_k, l_ik)
                Residual temporal credit. Every second is clipped on its own ratio with its own
                active mask. lambda = cfg["lambda_local"]; at lambda = 0 the loss, the gradient
                and the optimizer step equal ddpo exactly.
  segment_ddpo  L = sum_k q_k l^clip(rho_k, clamp(a_i + lambda l_ik))
                Per-segment PPO. At lambda = 0 it is per-segment PPO with the global advantage,
                which is not ddpo: it agrees with ddpo only when every rho_k equals rho (e.g. all
                equal to 1 on the first pass); unequal rho_k change the gradient even inside the
                clip band, and per-second clipping differs from whole-clip clipping outside it.
                It needs its own lambda = 0 control arm.
"""
import torch

from gcca.ace_step.policy import GuidedPolicy
from .generator import NFTGenerator

DDPO_METHODS = ("ddpo", "local_ddpo", "segment_ddpo")
# Defaults for keys the config may set; scripts/train.py fills them with setdefault.
DDPO_DEFAULTS = {"ddpo_passes": 2, "ddpo_clip": 1e-4, "ddpo_kl_beta": .04}


class DDPOGenerator(NFTGenerator):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.n_blocks = int(cfg["duration"])

    def trajectory(self, caption, seed):
        # Reuse GCCA's validated Gaussian sampler only for DDPO data collection.
        previous = self.model.generate_audio
        self.model.generate_audio = GuidedPolicy._generate_audio_hook.__get__(self)
        try:
            with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                return self.rollout(caption, [seed])[0]
        finally:
            self.model.generate_audio = previous

    def log_probability(self, trajectory, step):
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            return self.recompute_step([trajectory], step, check=False, return_mean=True)


def ppo_loss(log_ratio, advantage, clip):
    """Elementwise PPO surrogate. active is False exactly where clipping zeroes the gradient."""
    ratio = log_ratio.clamp(-20, 20).exp()
    clipped = ratio.clamp(1-clip, 1+clip)
    raw = -advantage * ratio
    bound = -advantage * clipped
    return torch.maximum(raw, bound), (raw >= bound).detach(), ratio


# Per-element log-prob gap allowed between the batched rollout pass and the per-trajectory
# recompute. bf16 rounding depends on batch shape and was measured at about 1e-4 per element,
# the same size as the PPO clip range; a wrong step, sigma or state gives gaps of order 1.
PARITY_LIMIT = 1e-2


def train_group(gen, opt, trajs, timesteps, stats, cfg, method):
    """One DDPO group update over `passes` optimizer steps; returns per-group metrics.

    Clip statistics count every (pass, sample, timestep) record, the first pass included:
      ddpo_ratio_outside_fraction        |rho - 1| > clip (the pre-fix ddpo_clip_fraction)
      ddpo_clip_fraction                 the whole-clip PPO term was clipped (gradient zeroed);
                                         None for segment_ddpo, which has no whole-clip term
      ddpo_local_ratio_outside_fraction  fraction of (record, second) with |rho_k - 1| > clip
      ddpo_local_clip_fraction           fraction of (record, second) whose own PPO term was
                                         clipped; None for ddpo, which has no per-second term
    """
    if method not in DDPO_METHODS:
        raise ValueError(f"Unknown DDPO method {method!r}")
    n = len(trajs)
    clip = cfg.get("ddpo_clip", DDPO_DEFAULTS["ddpo_clip"])
    passes = cfg.get("ddpo_passes", DDPO_DEFAULTS["ddpo_passes"])
    if passes < 1:
        raise ValueError("ddpo_passes must be at least 1")
    reference_beta = cfg.get("ddpo_kl_beta", DDPO_DEFAULTS["ddpo_kl_beta"])
    lam = 0. if method == "ddpo" else float(cfg["lambda_local"])
    adv = stats["global_advantage"].clamp(-cfg["adv_clip"], cfg["adv_clip"])
    local = stats["local_advantage"].clamp(-cfg["adv_clip"], cfg["adv_clip"])
    records = []
    # Cache the frozen reference before current-policy backward passes.
    with torch.no_grad(), gen.use_state(gen.reference_state):
        ref_means = {(i, j): gen.log_probability(tr, j)[2].float().cpu()
                     for i, tr in enumerate(trajs) for j in timesteps[i]}
    # Old-policy log-probs are recomputed in the training layout before any update, so the
    # PPO ratio starts at the training-path value instead of carrying rollout rounding.
    # Grad mode stays enabled so kernel selection matches the PPO pass; outputs are detached.
    old = {}
    parity = 0.
    for i, tr in enumerate(trajs):
        frames, channels = tr.xs.shape[-2:]
        for step in timesteps[i]:
            # Keep no reference to any output: each one holds the full decoder graph.
            out = gen.log_probability(tr, step)
            old[i, step] = (out[1][0].detach(), out[0][0].detach())
            del out
            gap = float(abs(old[i, step][0] - tr.logp_joint[step].to(gen.device))) / (frames * channels)
            parity = max(parity, gap)
            if gap > PARITY_LIMIT:
                raise RuntimeError(f"DDPO rollout/recompute parity failed at step {step}: {gap:.3g}")
    first_pass = 0.
    first_pass_local = 0.
    for inner in range(passes):
        opt.zero_grad(set_to_none=True)
        for i, tr in enumerate(trajs):
            frames, channels = tr.xs.shape[-2:]
            block_size = torch.tensor([end-start for start, end in tr.bounds], device=gen.device)
            fractions = block_size / frames
            for step in timesteps[i]:
                block, joint, mean, _ = gen.log_probability(tr, step)
                old_joint, old_block = old[i, step]
                diff = (joint[0]-old_joint)/(frames*channels)
                dblock = (block[0]-old_block)/(block_size*channels)
                loss, active, ratio = ppo_loss(diff, adv[i].to(gen.device), clip)
                if inner == 0:
                    first_pass = max(first_pass, float(abs(diff.detach())))
                    # Logged only: one second averages 1/K of the elements, so its numerical
                    # noise is about sqrt(K) times the whole-clip value checked below.
                    first_pass_local = max(first_pass_local, float(dblock.detach().abs().max()))
                    if first_pass > clip / 2:
                        raise RuntimeError(f"DDPO first-pass log-ratio {first_pass:.3g} exceeds clip/2 at step {step}")
                local_active = surrogate = None
                if method == "local_ddpo":
                    local_loss, local_active, local_ratio = ppo_loss(dblock, local[i].to(gen.device), clip)
                    surrogate = (fractions * local_loss).sum()
                    loss = loss + lam * surrogate
                elif method == "segment_ddpo":
                    segment_adv = (adv[i] + lam * local[i]).clamp(-cfg["adv_clip"], cfg["adv_clip"])
                    segment_loss, local_active, local_ratio = ppo_loss(dblock, segment_adv.to(gen.device), clip)
                    loss = (fractions * segment_loss).sum()
                else:
                    local_ratio = dblock.detach().clamp(-20, 20).exp()
                ref_mean = ref_means[i, step].to(gen.device)
                kl = (mean - ref_mean).square().mean() / (2 * tr.stds[step]**2)
                loss = loss + reference_beta * kl
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite DDPO loss")
                (loss/(n*len(timesteps[i]))).backward()
                ratio = float(ratio.detach())
                records.append({
                    "loss": float(loss.detach()), "kl": float(kl.detach()), "ratio": ratio,
                    "outside": abs(ratio-1) > clip,
                    "clipped": None if method == "segment_ddpo" else bool(~active),
                    "seconds": int(dblock.numel()),
                    "local_outside": int(((local_ratio.detach()-1).abs() > clip).sum()),
                    "local_clipped": None if local_active is None else int((~local_active).sum()),
                    "surrogate": None if surrogate is None else float(surrogate.detach())})
        norm = torch.nn.utils.clip_grad_norm_(gen.lora_params, cfg["max_grad_norm"])
        if not torch.isfinite(norm):
            raise RuntimeError("Nonfinite DDPO gradient")
        opt.step()
    count = len(records)
    seconds = sum(v["seconds"] for v in records)

    def mean_of(key, total):
        return None if records[0][key] is None else sum(v[key] for v in records)/total

    return {"loss":sum(v["loss"] for v in records)/count,
            "ddpo_reference_transition_kl":sum(v["kl"] for v in records)/count,
            "ddpo_clip_fraction":mean_of("clipped", count),
            "ddpo_ratio_outside_fraction":mean_of("outside", count),
            "ddpo_local_clip_fraction":mean_of("local_clipped", seconds),
            "ddpo_local_ratio_outside_fraction":mean_of("local_outside", seconds),
            "ddpo_local_surrogate":mean_of("surrogate", count),
            "ddpo_effective_lambda":lam,
            "gradient_norm":float(norm),
            "ddpo_rollout_parity_max":parity,
            "ddpo_first_pass_logratio_max":first_pass,
            "ddpo_first_pass_local_logratio_max":first_pass_local}
