"""ACE-Step stock ODE sampling; only the final clean latent and conditioning are cached.

No GCCA SDE, graph or policy-gradient trajectory is reused as an NFT objective.
Training predicts the conditional velocity without sampler APG/momentum.
"""
from contextlib import contextmanager
import torch
from .runtime import GCCA
from gcca.common import load_yaml
from gcca.ace_step.policy import GuidedPolicy


class NFTGenerator(GuidedPolicy):
    def __init__(self, cfg):
        r = load_yaml(GCCA / "configs/rollout.yaml")
        g = load_yaml(GCCA / "configs/guidance.yaml")
        r.update(duration=cfg["duration"], steps=cfg["steps"], shift=cfg["shift"],
                 lyrics=cfg["lyrics"], instrumental=cfg["instrumental"],
                 checkpoints_dir=str(GCCA / "checkpoints"),
                 acestep_repo=str(GCCA / "third_party/ACE-Step-1.5"),
                 lora=dict(cfg["lora"], init_seed=cfg["seed"]))
        g["scale"] = cfg["guidance"]
        super().__init__(r, g)
        # FP32 master LoRA avoids quantizing Adam updates to the bf16 parameter grid.
        for p in self.lora_params:
            p.data = p.data.float()
        self.reference_state = self.capture()
        self.old_state = self.capture()
        self.last_clean = None
        self.last_cond = None

    def capture(self):
        return {n: p.detach().float().cpu().clone() for n, p in self.lora_named}

    @torch.no_grad()
    def assign(self, state):
        for n, p in self.lora_named:
            p.copy_(state[n].to(p.device, p.dtype))

    @contextmanager
    def use_state(self, state):
        current = self.capture()
        self.assign(state)
        try:
            yield
        finally:
            self.assign(current)

    def _generate_audio_hook(self, **kw):
        # Capturing conditioning must not leave inference tensors in the trainer.
        with torch.inference_mode(False), torch.no_grad():
            ck = {k: v.clone() if torch.is_tensor(v) else v for k, v in kw.items()}
            cond, _ = self._cond_from_kw(ck)
            self.last_cond = {k: v.detach().cpu().clone() for k, v in cond.items()}
        result = self._orig_generate_audio(**kw)
        with torch.inference_mode(False):
            self.last_clean = result["target_latents"].detach().float().cpu().clone()
        return result

    def sample(self, caption, seeds, old=True):
        with self.use_state(self.old_state if old else self.capture()):
            # Stock model does not know that LoRA masters are fp32.
            with torch.autocast("cuda", dtype=torch.bfloat16):
                result = self.generate_stock(caption, seeds)
        if not result.success or len(result.audios) != len(seeds):
            raise RuntimeError(f"Generation failed: {getattr(result, 'error', None)}")
        clean = self.last_clean.clone()
        cond = {k: v.clone() for k, v in self.last_cond.items()}
        return clean, cond, [(a["tensor"].float().cpu(), int(a.get("sample_rate", 48000))) for a in result.audios]

    def velocity(self, x, t, cond):
        from transformers.cache_utils import DynamicCache, EncoderDecoderCache
        dtype = self.decoder_dtype
        cond = {k: v.to(self.device, dtype) if v.is_floating_point() else v.to(self.device) for k, v in cond.items()}
        tt = t.to(self.device, dtype)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = self.model.decoder(hidden_states=x.to(dtype), timestep=tt, timestep_r=tt,
                attention_mask=cond["attn"], encoder_hidden_states=cond["enc"],
                encoder_attention_mask=cond["enc_m"], context_latents=cond["ctx"], use_cache=False,
                past_key_values=EncoderDecoderCache(DynamicCache(), DynamicCache()))[0]
        return out.float()

    @torch.no_grad()
    def update_old(self, step, decay_type=1):
        # Matches upstream return_decay; scheduling uses optimizer updates.
        if decay_type == 0:
            decay = 0.
        elif decay_type == 1:
            decay = min(.5, max(0., step * .001))
        elif decay_type == 2:
            decay = min(.999, max(0., (step-75) * .0075))
        else:
            raise ValueError(decay_type)
        for n, p in self.lora_named:
            self.old_state[n].mul_(decay).add_(p.detach().float().cpu(), alpha=1-decay)
        return decay
