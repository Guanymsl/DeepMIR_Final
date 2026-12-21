"""Rubric-aligned policy options for the `rubric_variant` experiment type (ext/rubric_variant.py).

Port of the policy part of the teammate's commit 9954a3b ("align DiffusionNFT with Rubric practices") with the review
fixes of notes/expr4_phase2_reviews/RUBRIC_BRANCH_REVIEW_9954a3b.md. The formal policy (algorithms/policy.py) is NOT
changed: every existing experiment builds Expr4Policy exactly as before and its trainer code record is unchanged. Only
a run of type `rubric_variant` builds RubricPolicy and records this file in its checkpoint code record.

  lora.init: gaussian   A ~ N(0, (1/r)^2) per parameter (seed (init_seed + index * 1000003) & 0x7FFFFFFF), B = 0
                        (teammate's gaussian_lora_init, unchanged). Written on the fp32 LoRA masters (review E8: the
                        teammate wrote it before the fp32 cast, i.e. rounded to bf16), then the reference / old states
                        are captured again. B = 0 keeps the initial policy equal to the Base model.
  lora.r / lora.alpha   passed to GuidedPolicy (PEFT LoRAConfig); alpha must be an integer (review E9: GuidedPolicy
                        applies int(alpha)). The resolved values are checked against the live LoRA shapes.
  acestep.steps / shift the GuidedPolicy sampler (K, ts = time_grid(K, shift)); same rule as the ACE-Step 1.5 base
                        generate_audio schedule t -> shift t / (1 + (shift - 1) t) on linspace(1, 0, K + 1).
  precision.decoder: fp32
                        the DiT decoder in fp32, training velocity and stock sampling without bf16 autocast. F1: the
                        teammate assigned `self.decoder_dtype = torch.float32`, but GuidedPolicy.decoder_dtype is a
                        read-only property (derived from the decoder parameters), so the fp32 build crashed. Here the
                        decoder is cast and decoder_dtype follows. UNVERIFIED on the real model (review E2: condition
                        encoder / VAE stay bf16 in the stock pipeline); no scheduled item uses it, a YAML that does
                        needs its own real-model smoke first.
"""
from __future__ import annotations

import torch

from .policy import Expr4Policy

INIT_MODES = ("kaiming", "gaussian")
DECODER_PRECISIONS = ("bf16_autocast", "fp32")


@torch.no_grad()
def gaussian_lora_init(lora_named, seed: int, r: int) -> None:
    """Rubric / NVlabs / PEFT Gaussian LoRA init: lora_A ~ N(0, (1/r)^2) (std = 1/r), lora_B = 0.
    Deterministic per parameter index from `seed` (teammate 9954a3b, unchanged apart from taking the (name, param)
    list instead of the policy). The values are drawn in fp32 and written in the parameter's dtype."""
    r_val = int(r)
    if r_val < 1:
        raise ValueError(f"gaussian_lora_init needs r >= 1, got {r!r}")
    std = 1.0 / float(r_val)
    for idx, (name, p) in enumerate(lora_named):
        if "lora_B" in name:
            p.zero_()
        elif "lora_A" in name:
            g = torch.Generator(device="cpu").manual_seed((int(seed) + idx * 1000003) & 0x7FFFFFFF)
            vals = torch.randn(p.shape, generator=g, dtype=torch.float32) * std
            p.copy_(vals.to(device=p.device, dtype=p.dtype))
        else:
            raise RuntimeError(f"unexpected trainable parameter {name}")


def lora_settings(tcfg: dict) -> tuple[dict, str]:
    """(LoRA dict for GuidedPolicy without the `init` key, init mode)."""
    lc = dict(tcfg["lora"])
    init = str(lc.pop("init", "kaiming"))
    if init not in INIT_MODES:
        raise ValueError(f"lora.init must be one of {INIT_MODES}, got {init!r}")
    return lc, init


def decoder_precision(tcfg: dict) -> str:
    prec = str((tcfg.get("precision") or {}).get("decoder", "bf16_autocast"))
    if prec not in DECODER_PRECISIONS:
        raise ValueError(f"precision.decoder must be one of {DECODER_PRECISIONS}, got {prec!r}")
    return prec


class RubricPolicy(Expr4Policy):
    """Expr4Policy + the Rubric options above. With r 8 / alpha 8 / kaiming / 50 steps / shift 1 / bf16 it builds the
    formal policy (same GuidedPolicy arguments, same init), only the class differs."""

    def __init__(self, tcfg: dict, duration_s: float, lyrics: str, instrumental: bool, device: str = "cuda"):
        lc, init = lora_settings(tcfg)
        prec = decoder_precision(tcfg)
        super().__init__(dict(tcfg, lora=lc), duration_s, lyrics, instrumental, device=device)
        self.rubric_init = init
        self._decoder_fp32 = prec == "fp32"
        self.rubric_decoder_precision = prec
        if self._decoder_fp32:
            # F1: no assignment to the read-only GuidedPolicy.decoder_dtype; it is derived from the parameters
            self.model.decoder.float()
            for p in self.lora_params:                 # LoRA masters stay fp32 (module.float() keeps the objects)
                p.data = p.data.float()
        if init == "gaussian":
            gaussian_lora_init(self.lora_named, int(tcfg["lora"]["init_seed"]), int(tcfg["lora"]["r"]))
            self.reference_state = self.capture()
            self.old_state = self.capture()
            self.init_snapshot_id = self.snapshot_id()

    def velocity(self, x, t, cond):
        if not self._decoder_fp32:
            return super().velocity(x, t, cond)
        from transformers.cache_utils import DynamicCache, EncoderDecoderCache
        dtype = torch.float32
        cond = {k: v.to(self.device, dtype) if v.is_floating_point() else v.to(self.device) for k, v in cond.items()}
        tt = t.to(self.device, dtype)
        out = self.model.decoder(hidden_states=x.to(self.device, dtype), timestep=tt, timestep_r=tt,
                                 attention_mask=cond["attn"], encoder_hidden_states=cond["enc"],
                                 encoder_attention_mask=cond["enc_m"], context_latents=cond["ctx"], use_cache=False,
                                 past_key_values=EncoderDecoderCache(DynamicCache(), DynamicCache()))[0]
        return out.float()

    def sample(self, caption, seeds, old=True):
        if not self._decoder_fp32:
            return super().sample(caption, seeds, old=old)
        with self.use_state(self.old_state if old else self.capture()):
            result = self.generate_stock(caption, seeds)
        if not result.success or len(result.audios) != len(seeds):
            raise RuntimeError(f"Generation failed: {getattr(result, 'error', None)}")
        clean = self.last_clean.clone()
        cond = {k: v.clone() for k, v in self.last_cond.items()}
        return clean, cond, [(a["tensor"].float().cpu(), int(a.get("sample_rate", 48000))) for a in result.audios]

    def identity(self) -> dict:
        return dict(super().identity(), rubric={"lora_init": self.rubric_init,
                                                "decoder_precision": self.rubric_decoder_precision})


def build_rubric_policy(cfg: dict, device: str = "cuda") -> RubricPolicy:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return RubricPolicy(cfg["train"], cfg["duration_s"], cfg["lyrics"], cfg["instrumental"], device=device)
