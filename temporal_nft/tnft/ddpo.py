"""DDPO PPO surrogate and DeepMIR-style local credit under the AIME protocol."""
import torch

from gcca.ace_step.policy import GuidedPolicy
from .generator import NFTGenerator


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
    ratio = log_ratio.clamp(-20, 20).exp()
    clipped = ratio.clamp(1-clip, 1+clip)
    raw = -advantage * ratio
    bound = -advantage * clipped
    return torch.maximum(raw, bound), (raw >= bound).detach(), ratio


def train_group(gen, opt, trajs, timesteps, stats, cfg, method):
    n = len(trajs)
    clip = cfg.get("ddpo_clip", 1e-4)
    passes = cfg.get("ddpo_passes", 2)
    reference_beta = cfg.get("ddpo_kl_beta", .04)
    adv = stats["global_advantage"].clamp(-cfg["adv_clip"], cfg["adv_clip"])
    local = stats["local_advantage"].clamp(-cfg["adv_clip"], cfg["adv_clip"])
    records = []
    # Cache the frozen reference before current-policy backward passes.
    with torch.no_grad(), gen.use_state(gen.reference_state):
        ref_means = {(i, j): gen.log_probability(tr, j)[2].float().cpu()
                     for i, tr in enumerate(trajs) for j in timesteps[i]}
    for inner in range(passes):
        opt.zero_grad(set_to_none=True)
        for i, tr in enumerate(trajs):
            frames, channels = tr.xs.shape[-2:]
            block_size = torch.tensor([end-start for start, end in tr.bounds], device=gen.device)
            fractions = block_size / frames
            for step in timesteps[i]:
                block, joint, mean, _ = gen.log_probability(tr, step)
                diff = (joint[0]-tr.logp_joint[step].to(gen.device))/(frames*channels)
                loss, active, ratio = ppo_loss(diff, adv[i].to(gen.device), clip)
                if inner == 0 and float(abs(diff.detach())) > clip / 2:
                    raise RuntimeError(f"DDPO rollout/recompute parity failed at step {step}: {float(diff.detach()):.3g}")
                if method == "local_ddpo":
                    dblock = (block[0]-tr.logp_blocks[step].to(gen.device))/(block_size*channels)
                    local_ratio = dblock.clamp(-20, 20).exp()
                    loss = loss - active * (fractions * local[i].to(gen.device) * local_ratio).sum()
                ref_mean = ref_means[i, step].to(gen.device)
                kl = (mean - ref_mean).square().mean() / (2 * tr.stds[step]**2)
                loss = loss + reference_beta * kl
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite DDPO loss")
                (loss/(n*len(timesteps[i]))).backward()
                records.append((float(loss.detach()), float(kl.detach()), float(ratio.detach())))
        norm = torch.nn.utils.clip_grad_norm_(gen.lora_params, cfg["max_grad_norm"])
        if not torch.isfinite(norm):
            raise RuntimeError("Nonfinite DDPO gradient")
        opt.step()
    count = len(records)
    return {"loss":sum(v[0] for v in records)/count,
            "ddpo_reference_transition_kl":sum(v[1] for v in records)/count,
            "ddpo_clip_fraction":sum(abs(v[2]-1)>clip for v in records)/count,
            "gradient_norm":float(norm)}
