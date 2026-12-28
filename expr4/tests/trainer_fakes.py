"""CPU test doubles for the trainer tests (owner: trainer). NOT used by any formal stage.

FakePolicy = PolicyExtras + the reviewed tnft DDPOGenerator / NFTGenerator / GCCA GuidedPolicy code with only the
model replaced: GuidedPolicy.__init__(load=False) and a 64-channel linear "DiT" with one rank-8 LoRA (names lora_A /
lora_B, GuidedPolicy.init_lora), latents [1, 250, 64] (10 s x 25 frames/s). Everything else is the real code:
velocity / capture / assign / use_state / update_old, sample_step / transition (Flow-SDE, noise 0.7) /
recompute_step, log_probability, tnft.objective.nft_loss, tnft.ddpo.ppo_loss. Audio: a 48 kHz stereo 10-s tone whose
loudness follows the clean latent, so a reward on loudness depends on the LoRA.
"""
from __future__ import annotations

import hashlib
import os
import sys
import types
from pathlib import Path

import torch
from torch import nn

HERE = Path(__file__).resolve().parent
EXPR4 = HERE.parent


def find_gcca() -> Path | None:
    if os.environ.get("GCCA_ROOT"):
        return Path(os.environ["GCCA_ROOT"])
    for base in [EXPR4.parent, *EXPR4.parent.parents]:
        cand = base / "gcca_experiment"
        if (cand / "src" / "gcca" / "ace_step" / "policy.py").is_file():
            return cand
    return None


def setup() -> bool:
    """GCCA_ROOT + a transformers.cache_utils stub when transformers is absent. False if GCCA is not available."""
    g = find_gcca()
    if g is None:
        return False
    os.environ["GCCA_ROOT"] = str(g)
    try:
        import transformers.cache_utils  # noqa: F401
    except ImportError:
        mod = types.ModuleType("transformers")
        cu = types.ModuleType("transformers.cache_utils")

        class DynamicCache:
            pass

        class EncoderDecoderCache:
            def __init__(self, *a):
                pass
        cu.DynamicCache, cu.EncoderDecoderCache = DynamicCache, EncoderDecoderCache
        mod.cache_utils = cu
        sys.modules.setdefault("transformers", mod)
        sys.modules.setdefault("transformers.cache_utils", cu)
    return True


class FakeDecoder(nn.Module):
    def __init__(self, C=64, r=8):
        super().__init__()
        g = torch.Generator().manual_seed(0)
        self.base = nn.Linear(C, C)
        with torch.no_grad():
            self.base.weight.copy_(torch.randn(C, C, generator=g) * 0.05)
            self.base.bias.zero_()
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.lora_A = nn.Parameter(torch.zeros(r, C))
        self.lora_B = nn.Parameter(torch.zeros(C, r))
        self.adapters_on = True

    def enable_adapters(self, on: bool):
        self.adapters_on = bool(on)

    def forward(self, hidden_states, timestep, timestep_r, attention_mask, encoder_hidden_states,
                encoder_attention_mask, context_latents, use_cache, past_key_values):
        h = hidden_states
        out = self.base(h) + context_latents.to(h.dtype) - h + 0.1 * timestep.to(h.dtype)[:, None, None]
        if self.adapters_on:
            out = out + (h @ self.lora_A.t().to(h.dtype)) @ self.lora_B.t().to(h.dtype)
        return (out,)


class FakeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.decoder = FakeDecoder()


def make_policy(cfg: dict, audio_scale: float = 1.0, device: str = "cpu"):
    from algorithms.policy import PolicyExtras
    from gcca.ace_step.blocks import block_bounds
    from gcca.ace_step.policy import GuidedPolicy, Trajectory, block_sums, gaussian_logp_elements
    from gcca.common import load_yaml
    from tnft.ddpo import DDPOGenerator
    from tnft.runtime import GCCA

    tc = cfg["train"]

    class FakePolicy(PolicyExtras, DDPOGenerator):
        def __init__(self):
            a, d = tc["acestep"], tc["ddpo"]
            r = load_yaml(GCCA / "configs/rollout.yaml")
            g = load_yaml(GCCA / "configs/guidance.yaml")
            r.update(model_config="FAKE", duration=float(cfg["duration_s"]), steps=int(a["steps"]),
                     shift=float(a["shift"]), lyrics=cfg["lyrics"], instrumental=cfg["instrumental"],
                     transition=d["transition"], noise_level=float(d["noise_level"]), n_blocks=int(cfg["duration_s"]),
                     decoder_batch=1, lora=dict(tc["lora"]))
            g["scale"] = float(a["guidance"])
            GuidedPolicy.__init__(self, r, g, device=device, load=False)
            self.model = FakeModel().to(device)
            dec = self.model.decoder
            self.lora_named = [("decoder.lora_A", dec.lora_A), ("decoder.lora_B", dec.lora_B)]
            self.lora_params = [p for _, p in self.lora_named]
            self.init_lora(int(tc["lora"]["init_seed"]))
            for p in self.lora_params:
                p.data = p.data.float()
            self.reference_state, self.old_state = self.capture(), self.capture()
            self.last_clean = self.last_cond = None
            self.checkpoint_sha256 = "FAKE_DECODER"
            self.acestep_model_config = "FAKE"
            self.T = int(round(cfg["duration_s"] * 25))
            self.n_blocks = int(cfg["duration_s"])
            self.audio_scale = audio_scale

        def _cond(self, caption):
            s = int(hashlib.sha256(caption.encode()).hexdigest()[:8], 16)
            gg = torch.Generator().manual_seed(s)
            return {"enc": torch.randn(1, 4, 8, generator=gg), "enc_m": torch.ones(1, 4),
                    "ctx": 0.1 * torch.randn(1, self.T, 64, generator=gg), "attn": torch.ones(1, self.T)}

        def _audio(self, latent):
            lat = latent.float().reshape(-1, 64)
            env = torch.sigmoid(4 * lat.reshape(10, -1).mean(1))
            amp = (0.02 + 0.3 * env).repeat_interleave(48000) * self.audio_scale
            t = torch.arange(480000) / 48000
            x = amp * torch.sin(2 * torch.pi * 440 * t)
            return torch.stack([x, x]).float()

        def sample(self, caption, seeds, old=True):
            with self.use_state(self.old_state if old else self.capture()), torch.no_grad():
                cond = self._cond(caption)
                x = torch.randn(1, self.T, 64, generator=torch.Generator().manual_seed(int(seeds[0]))).to(self.device)
                for k in range(self.K):
                    v = self.velocity(x, torch.tensor([self.ts[k]]), cond)
                    x = x + (self.ts[k + 1] - self.ts[k]) * v
            self.last_clean, self.last_cond = x.float().cpu(), cond
            return self.last_clean.clone(), {k: v.clone() for k, v in cond.items()}, [(self._audio(x.cpu()), 48000)]

        def trajectory(self, caption, seed):
            # as DDPOGenerator.trajectory: bf16 autocast on CUDA (rollout / replay rounding differ -> parity gaps)
            with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False), torch.no_grad():
                cond = {k: v.to(self.device) for k, v in self._cond(caption).items()}
                x = torch.randn(1, self.T, 64, generator=torch.Generator().manual_seed(int(seed))).to(self.device)
                bounds = block_bounds(self.T, self.n_blocks)
                gen = torch.Generator(device=self.device).manual_seed(self.noise_seed(seed))
                xs, lpj, lpb, stds = [x], [], [], []
                for k in range(self.K):
                    a, mean, std = self.sample_step(xs[k], k, self.rows_for(cond, [0]), [gen])
                    lp = gaussian_logp_elements(a, mean, std)
                    lpj.append(lp.double().sum())
                    lpb.append(block_sums(lp, bounds)[0])
                    stds.append(float(std))
                    xs.append(a)
            tr = Trajectory(caption=caption, seed=int(seed), noise_seed=self.noise_seed(seed), guidance_hash="FAKE",
                            policy_id="FAKE", timesteps=self.ts, stds=stds, bounds=bounds,
                            xs=torch.cat(xs).float().cpu(), logp_joint=torch.stack(lpj).cpu(),
                            logp_blocks=torch.stack(lpb).cpu(), cond={k: v.cpu() for k, v in cond.items()},
                            prompt_emb=torch.zeros(8))
            tr.audio, tr.sample_rate = self._audio(tr.xs[-1]), 48000
            return tr

    return FakePolicy()


def small_config(root: Path, rounds: int = 3, n_test: int = 2) -> dict:
    """The real merged config scaled down for CPU tests (formal path with `rounds` rounds)."""
    import common as C
    cfg = C.load_config(root=root)
    t = cfg["train"]
    t["rounds"] = rounds
    t["checkpoint_rounds"] = [0, 2, rounds] if rounds > 2 else [0, rounds]
    t["val_prompts"] = 2
    cfg["data"]["n_test"] = n_test
    cfg["inference"]["checkpoint_round"] = rounds
    return cfg


def write_data(root: Path, n_train: int = 3, n_val: int = 2, n_test: int = 2) -> None:
    """Synthetic split files (generic prompts; no MusicCaps data)."""
    import common as C
    words = ["calm piano", "fast drums", "warm strings", "bright synth", "slow guitar", "deep bass"]
    fields = ["sample_id", "split", "caption", "gen_prompt", "order"]
    order = [2, 0, 1] + list(range(3, n_train)) if n_train >= 3 else list(range(n_train))
    for split, n in (("train", n_train), ("val", n_val), ("test", n_test)):
        rows = [{"sample_id": f"t_{split}_{i:03d}", "split": split, "caption": f"{words[i % 6]} {split} {i}",
                 "gen_prompt": f"{words[i % 6]} {split} {i}", "order": order[i] if split == "train" else ""}
                for i in range(n)]
        C.write_csv(root / "data" / f"{split}.csv", rows, fields)
