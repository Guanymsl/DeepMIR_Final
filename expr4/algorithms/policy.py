"""ACE-Step 1.5 policy used by every Expr4 model (A0 / A1 / A3), training, validation and test generation.

Expr4Policy = tnft.ddpo.DDPOGenerator (-> tnft.generator.NFTGenerator -> GCCA GuidedPolicy) with one change: the
ACE-Step DiT checkpoint folder (`model_config`) comes from the Expr4 config (acestep-v15-base) instead of GCCA's
rollout.yaml (acestep-v15-sft). The constructor therefore calls GuidedPolicy.__init__ itself and then repeats the
eight lines of NFTGenerator.__init__ / DDPOGenerator.__init__ (fp32 LoRA masters, reference / old snapshots,
n_blocks = duration); every other method is the reviewed code, unchanged:
  sample()          stock ACE-Step Euler ODE (GuidedPolicy.generate_stock -> generate_music, llm_handler=None,
                    thinking / CoT off), bf16 autocast; captures the clean latent and conditioning (NFT rollout,
                    validation, test generation);
  trajectory()      the Flow-SDE rollout (GuidedPolicy._generate_audio_hook, mode "rollout"): states x_0..x_K,
                    per-step std and joint log-probabilities (DDPO);
  log_probability() GuidedPolicy.recompute_step: differentiable replay of one cached transition;
  velocity()        the conditional DiT velocity at (x_t, t) (NFT training);
  update_old()      upstream return_decay (NFT old / sampling policy).
Added here (no effect on the algorithms): frozen-weight hashes, the LoRA zero-effect check, SDE noise replay for the
transition-mean check, identity record.
"""
from __future__ import annotations

import hashlib
import math
import os
from contextlib import contextmanager
from pathlib import Path

import torch

from . import setup_paths

setup_paths()
from tnft.ddpo import DDPOGenerator  # noqa: E402
from tnft.runtime import GCCA  # noqa: E402
from gcca.common import load_yaml  # noqa: E402
from gcca.ace_step.policy import GuidedPolicy  # noqa: E402


def state_sha256(state: dict) -> str:
    h = hashlib.sha256()
    for k in sorted(state):
        h.update(k.encode())
        h.update(tensor_bytes(state[k]))
    return h.hexdigest()


def tensor_bytes(t: torch.Tensor) -> bytes:
    t = t.detach().to("cpu").contiguous().reshape(-1)
    return t.view(torch.uint8).numpy().tobytes() if t.numel() else b""


@torch.no_grad()
def gaussian_lora_init(policy, seed: int, r: int) -> None:
    """Rubric / NVlabs / PEFT Gaussian LoRA init: lora_A ~ N(0, (1/r)^2) (std = 1/r), lora_B = 0.
    Deterministic per parameter name from `seed`; preserves zero-effect check (B = 0)."""
    r_val = int(r)
    if r_val < 1:
        raise ValueError(f"gaussian_lora_init needs r >= 1, got {r!r}")
    std = 1.0 / float(r_val)
    for idx, (name, p) in enumerate(policy.lora_named):
        if "lora_B" in name:
            p.zero_()
        elif "lora_A" in name:
            g = torch.Generator(device="cpu").manual_seed((int(seed) + idx * 1000003) & 0x7FFFFFFF)
            vals = torch.randn(p.shape, generator=g, dtype=torch.float32) * std
            p.copy_(vals.to(device=p.device, dtype=p.dtype))


class PolicyExtras:
    """Checks shared by the real policy and the CPU test policy."""

    def gpu_name(self) -> str:
        dev = torch.device(self.device)
        return torch.cuda.get_device_name(dev) if dev.type == "cuda" and torch.cuda.is_available() else str(dev.type)

    def lora_sha256(self, state: dict | None = None) -> str:
        return state_sha256(state if state is not None else self.capture())

    def frozen_modules(self) -> dict:
        """name -> torch module that must never change: the DiT (minus LoRA), VAE, text encoder (whatever nn.Module
        attributes the ACE-Step handler holds)."""
        mods = {"dit": self.model}
        handler = getattr(self, "handler", None)
        for k, v in (vars(handler).items() if handler is not None else []):
            if isinstance(v, torch.nn.Module) and v is not self.model:
                mods[f"handler.{k}"] = v
        return mods

    @torch.no_grad()
    def frozen_hashes(self) -> dict:
        """sha256 of every non-LoRA tensor of each frozen module's state_dict (parameters + persistent buffers; non-
        persistent caches such as rotary tables are excluded because they may be built lazily), plus the count of
        non-LoRA parameters that require grad (must be 0)."""
        lora = {id(p) for p in self.lora_params}
        out, trainable = {}, 0
        for name, m in self.frozen_modules().items():
            if not isinstance(m, torch.nn.Module):
                continue
            h = hashlib.sha256()
            items = sorted(m.state_dict(keep_vars=True).items(), key=lambda x: x[0])
            for n, p in items:
                if id(p) in lora:
                    continue
                trainable += int(getattr(p, "requires_grad", False))
                h.update(n.encode())
                h.update(str(p.dtype).encode())
                h.update(tensor_bytes(p))
            out[name] = h.hexdigest()
        out["non_lora_requires_grad"] = trainable
        return out

    def lora_toggles(self) -> list:
        dec = self.model.decoder
        return [m for m in dec.modules() if hasattr(m, "enable_adapters") and hasattr(m, "lora_A")]

    @contextmanager
    def adapters_disabled(self):
        mods = self.lora_toggles()
        if not mods:
            raise RuntimeError("no LoRA layers with enable_adapters() found")
        for m in mods:
            m.enable_adapters(False)
        try:
            yield
        finally:
            for m in mods:
                m.enable_adapters(True)

    @torch.no_grad()
    def zero_effect_check(self, caption: str, seed: int) -> dict:
        """Initial LoRA has no effect: (1) every lora_B is exactly zero; (2) the DiT velocity on a real conditioning
        and (3) a full generated clip are identical with the adapters enabled and disabled."""
        ref = self.reference_state
        b_zero = all(not bool(v.any()) for k, v in ref.items() if "lora_B" in k) and any("lora_B" in k for k in ref)
        with self.use_state(ref):
            _, cond, a_on = self.sample(caption, [seed], old=False)
            g = torch.Generator(device="cpu").manual_seed(seed)
            x = torch.randn(self.last_clean.shape, generator=g).to(self.device)
            t = torch.tensor([self.ts[self.K // 2]])
            v_on = self.velocity(x, t, cond)
            with self.adapters_disabled():
                v_off = self.velocity(x, t, cond)
                _, _, a_off = self.sample(caption, [seed], old=False)
        dv = float((v_on - v_off).abs().max())
        return {"lora_B_all_zero": bool(b_zero), "velocity_max_abs_diff": dv,
                "velocity_rel_diff": dv / max(float(v_on.abs().max()), 1e-12),
                "waveform_max_abs_diff": float((a_on[0][0] - a_off[0][0]).abs().max()),
                "lora_toggle_layers": len(self.lora_toggles())}

    def replay_noise(self, tr) -> torch.Tensor:
        """The K Gaussian draws of the rollout, regenerated from the trajectory's noise seed ([K, T, C]), exactly as
        GuidedPolicy.sample_step draws them (decoder batch 1: one draw of the action shape per step)."""
        g = torch.Generator(device=self.device).manual_seed(self.noise_seed(tr.seed))
        shape = tuple(tr.xs.shape[1:])
        return torch.stack([torch.randn(shape, generator=g, device=self.device) for _ in range(len(tr.stds))])

    def generate(self, caption: str, seed: int, state: dict) -> tuple[torch.Tensor, int]:
        """One clip with the given LoRA state through the stock sampler (validation / test generation)."""
        with self.use_state(state):
            _, _, audios = self.sample(caption, [seed], old=False)
        wave, sr = audios[0]
        return wave, sr


class Expr4Policy(PolicyExtras, DDPOGenerator):
    def __init__(self, tcfg: dict, duration_s: float, lyrics: str, instrumental: bool, device: str = "cuda"):
        a, d = tcfg["acestep"], tcfg["ddpo"]
        if "turbo" in a["model_config"]:
            raise ValueError("Expr4 uses ACE-Step 1.5 Base; turbo models are not allowed")
        if a.get("lm_planner"):
            raise ValueError("the LM planner / caption rewriting is not supported (prompts must reach the DiT unchanged)")
        ckdir = Path(os.environ.get("ACESTEP_CHECKPOINTS_DIR") or GCCA / "checkpoints")
        weights = ckdir / a["model_config"] / "model.safetensors"
        if not weights.is_file():
            raise FileNotFoundError(f"ACE-Step DiT weights not found: <ACESTEP_CHECKPOINTS_DIR>/{a['model_config']}/"
                                    "model.safetensors (download ACE-Step/acestep-v15-base first; no auto-download)")
        r = load_yaml(GCCA / "configs/rollout.yaml")
        g = load_yaml(GCCA / "configs/guidance.yaml")
        r.update(model_config=a["model_config"], duration=float(duration_s), steps=int(a["steps"]),
                 shift=float(a["shift"]), lyrics=lyrics, instrumental=bool(instrumental),
                 transition=d["transition"], noise_level=float(d["noise_level"]), n_blocks=int(duration_s),
                 decoder_batch=1, checkpoints_dir=str(ckdir),
                 acestep_repo=str(os.environ.get("ACESTEP_REPO") or GCCA / "third_party/ACE-Step-1.5"),
                 lora={k: v for k, v in tcfg["lora"].items() if k != "init"})
        g["scale"] = float(a["guidance"])
        GuidedPolicy.__init__(self, r, g, device=device)
        # Expr4: explicitly freeze every non-LoRA parameter of the ACE-Step modules (DiT, VAE, text encoder). GuidedPolicy
        # only freezes what PEFT wraps, leaving other modules at requires_grad=True (smoke job 1553 counted 675 such
        # tensors). The optimizer only ever held the LoRA tensors and the weight hashes were unchanged, so this alters no
        # output and no update; it guarantees no gradient is computed or stored for frozen weights.
        lora_ids = {id(p) for p in self.lora_params}
        for m in self.frozen_modules().values():
            for p in m.parameters():
                if id(p) not in lora_ids:
                    p.requires_grad_(False)
        # --- NFTGenerator.__init__ (reviewed), unchanged unless Rubric-aligned overrides are active:
        if str(tcfg["lora"].get("init", "kaiming")) == "gaussian":
            gaussian_lora_init(self, int(tcfg["lora"]["init_seed"]), int(tcfg["lora"]["r"]))
        for p in self.lora_params:
            p.data = p.data.float()                # fp32 master LoRA (Adam updates not quantised to bf16)
        self._decoder_fp32 = str((tcfg.get("precision") or {}).get("decoder", "bf16_autocast")) == "fp32"
        if self._decoder_fp32:
            self.model.decoder.float()
            self.decoder_dtype = torch.float32
        self.reference_state = self.capture()
        self.old_state = self.capture()
        self.last_clean = None
        self.last_cond = None
        # --- DDPOGenerator.__init__ (reviewed):
        self.n_blocks = int(duration_s)
        self.acestep_model_config = a["model_config"]

    def velocity(self, x, t, cond):
        if not getattr(self, "_decoder_fp32", False):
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
        if not getattr(self, "_decoder_fp32", False):
            return super().sample(caption, seeds, old=old)
        with self.use_state(self.old_state if old else self.capture()):
            result = self.generate_stock(caption, seeds)
        if not result.success or len(result.audios) != len(seeds):
            raise RuntimeError(f"Generation failed: {getattr(result, 'error', None)}")
        clean = self.last_clean.clone()
        cond = {k: v.clone() for k, v in self.last_cond.items()}
        return clean, cond, [(a["tensor"].float().cpu(), int(a.get("sample_rate", 48000))) for a in result.audios]

    def identity(self) -> dict:
        return {"model_config": self.acestep_model_config, "checkpoint_sha256": self.checkpoint_sha256,
                "code": self.code_version(), "precision": self.precision_policy(), "lora": self.lora_info if
                isinstance(getattr(self, "lora_info", None), (dict, str, int)) else str(getattr(self, "lora_info", "")),
                "sampler": self.live_sampler(), "guidance": self.gcfg}


def build_policy(cfg: dict, device: str = "cuda") -> Expr4Policy:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return Expr4Policy(cfg["train"], cfg["duration_s"], cfg["lyrics"], cfg["instrumental"], device=device)


def time_grid_ok(policy, steps: int, shift: float) -> bool:
    from gcca.ace_step.policy import time_grid
    return policy.ts == time_grid(steps, shift) and len(policy.ts) == steps + 1 and math.isclose(policy.ts[0], 1.0)
