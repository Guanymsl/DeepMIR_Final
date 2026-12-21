"""CPU test doubles for the ACE-Step v1 policy (algorithms/policy_v1). NOT used by any formal stage.

Only the models are fake; the policy code, the reviewed tnft / GCCA functions it binds, the trainer and nft_update are
real. FakeTransformer has the v1 call signatures (encode / decode, [B, 8, 16, T] latents, timestep = sigma * 1000) and
24 blocks with attn / cross_attn to_q / to_k / to_v / to_out.0 (+ unused add_q_proj like the v1 self-attention);
fake_inject mimics PEFT (lora_A / lora_B / enable_adapters, fp32 adapters, everything else frozen). FakeScheduler is the
upstream FlowMatchEulerDiscreteScheduler arithmetic (set_timesteps double shift, Euler step with the omega rescale).
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

D = 128                     # 8 x 16 latent channels per frame
D_TEXT = 16


class FakeAttn(nn.Module):
    def __init__(self):
        super().__init__()
        self.to_q, self.to_k, self.to_v = nn.Linear(D, D), nn.Linear(D, D), nn.Linear(D, D)
        self.to_out = nn.ModuleList([nn.Linear(D, D), nn.Dropout(0.0)])
        self.add_q_proj = nn.Linear(D, D)                 # exists, never called (v1: hasattr checks only)


class FakeBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn, self.cross_attn = FakeAttn(), FakeAttn()


class FakeTransformer(nn.Module):
    def __init__(self, n_blocks: int = 24, seed: int = 0):
        super().__init__()
        torch.manual_seed(seed)
        self.transformer_blocks = nn.ModuleList(FakeBlock() for _ in range(n_blocks))
        self.genre_embedder = nn.Linear(D_TEXT, D)
        self.speaker_embedder = nn.Linear(512, D)
        self.lyric_embs = nn.Embedding(7000, D)
        self.t_embed = nn.Linear(1, D)
        for p in self.parameters():
            p.data.mul_(0.5)

    def encode(self, hs, mask, speaker, lyr, lmask):
        spk = self.speaker_embedder(speaker).unsqueeze(1)
        enc = torch.cat([spk, self.genre_embedder(hs), self.lyric_embs(lyr)], dim=1)
        enc_m = torch.cat([torch.ones(hs.shape[0], 1, device=hs.device), mask, lmask], dim=1)
        return enc, enc_m

    def decode(self, hidden_states, attention_mask, encoder_hidden_states, encoder_hidden_mask, output_length, timestep):
        b, c, h_, t = hidden_states.shape
        h = hidden_states.permute(0, 3, 1, 2).reshape(b, t, c * h_)
        te = self.t_embed((timestep.float() / 1000).reshape(-1, 1, 1).to(h.dtype))
        m = encoder_hidden_mask.to(h.dtype).unsqueeze(-1)
        ctx = (encoder_hidden_states.to(h.dtype) * m).sum(1, keepdim=True) / m.sum(1, keepdim=True)
        for blk in self.transformer_blocks:
            a = blk.attn
            h = h + 0.1 * a.to_out[0](torch.tanh(a.to_q(h)) * torch.sigmoid(a.to_k(h)) * a.to_v(h))
            x = blk.cross_attn
            h = h + 0.1 * x.to_out[0](torch.tanh(x.to_q(h)) * x.to_k(ctx) + x.to_v(ctx))
        out = (h + te).reshape(b, t, c, h_).permute(0, 2, 3, 1)[..., :output_length]
        return SimpleNamespace(sample=out)


class FakeLoraLinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: int):
        super().__init__()
        self.base_layer = base
        self.lora_A = nn.Linear(base.in_features, r, bias=False)
        self.lora_B = nn.Linear(r, base.out_features, bias=False)
        self.scaling = alpha / r
        self._on = True

    def enable_adapters(self, enabled: bool):
        self._on = bool(enabled)

    def forward(self, x):
        y = self.base_layer(x)
        return y + self.lora_B(self.lora_A(x)) * self.scaling if self._on else y


def fake_inject(tr: nn.Module, lcfg: dict) -> list:
    targets = list(lcfg["target_modules"])
    for name, mod in list(tr.named_modules()):
        for child_name, child in list(mod.named_children()):
            full = f"{name}.{child_name}" if name else child_name
            if isinstance(child, nn.Linear) and any(full == t or full.endswith("." + t) for t in targets):
                setattr(mod, child_name, FakeLoraLinear(child, int(lcfg["r"]), int(lcfg["alpha"])))
            elif isinstance(mod, nn.ModuleList) and isinstance(child, nn.Linear) and any(full.endswith("." + t) for t in targets):
                mod[int(child_name)] = FakeLoraLinear(child, int(lcfg["r"]), int(lcfg["alpha"]))
    named = []
    for n, p in tr.named_parameters():
        if "lora_" in n:
            p.data = p.data.float()
            p.requires_grad_(True)
            named.append((n, p))
        else:
            p.requires_grad_(False)
    return named


class FakeScheduler:
    """Upstream FlowMatchEulerDiscreteScheduler (acestep/schedulers, commit 2571b814) arithmetic."""

    def __init__(self, num_train_timesteps: int = 1000, shift: float = 1.0):
        self.N, self.shift = num_train_timesteps, shift
        ts = np.linspace(1.0, num_train_timesteps, num_train_timesteps, dtype=np.float32)[::-1].copy()
        sig = torch.from_numpy(ts).to(torch.float32) / num_train_timesteps
        sig = shift * sig / (1 + (shift - 1) * sig)
        self.sigma_min, self.sigma_max = sig[-1].item(), sig[0].item()

    def set_timesteps(self, n, device=None):
        ts = np.linspace(self.sigma_max * self.N, self.sigma_min * self.N, n)
        sig = ts / self.N
        sig = self.shift * sig / (1 + (self.shift - 1) * sig)
        sig = torch.from_numpy(sig).to(dtype=torch.float32, device=device)
        self.timesteps = (sig * self.N).to(device=device)
        self.sigmas = torch.cat([sig, torch.zeros(1, device=sig.device)])
        self._i = None

    def step(self, model_output, timestep, sample, return_dict=False, omega=0.0, generator=None):
        if self._i is None:
            self._i = int((self.timesteps == timestep).nonzero()[0])
        sample = sample.to(torch.float32)
        sigma, sigma_next = self.sigmas[self._i], self.sigmas[self._i + 1]
        om = 0.9 + 0.2 / (1 + np.exp(-0.1 * omega))
        dx = (sigma_next - sigma) * model_output
        m = dx.mean()
        prev = (sample + ((dx - m) * om + m)).to(model_output.dtype)
        self._i += 1
        return (prev,)


class FakeDCAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.mix = nn.Parameter(torch.ones(2))

    @torch.no_grad()
    def decode(self, latents, sr=None):
        from algorithms.v1_config import output_samples
        n = output_samples(latents.shape[-1], sr)
        t = torch.arange(n, dtype=torch.float32) / sr
        out = []
        for lat in latents:
            amp = 0.1 * (1 + 0.5 * torch.tanh(lat.float().mean()).cpu())
            out.append(torch.stack([amp * self.mix[0].cpu() * torch.sin(2 * math.pi * 440 * t),
                                    amp * self.mix[1].cpu() * torch.sin(2 * math.pi * 220 * t)]))
        return sr, out


class FakeTextEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(1000, D_TEXT)

    def forward(self, input_ids=None, attention_mask=None):
        return SimpleNamespace(last_hidden_state=self.emb(input_ids))


class FakeTokenizer:
    def __call__(self, texts, return_tensors="pt", padding=True, truncation=True, max_length=256):
        ids = [min(999, sum(map(ord, w)) % 997 + 1) for w in texts[0].split()][: max_length - 1] + [1]
        t = torch.tensor([ids])
        return {"input_ids": t, "attention_mask": torch.ones_like(t)}


def randn(shape, generator=None, device=None, dtype=None):
    return torch.randn(shape, generator=generator[0], device=device, dtype=dtype)


def parts(n_blocks: int = 24) -> SimpleNamespace:
    return SimpleNamespace(transformer=FakeTransformer(n_blocks), dcae=FakeDCAE(), text_encoder=FakeTextEncoder(),
                           tokenizer=FakeTokenizer(), randn=randn, scheduler_cls=FakeScheduler, inject=fake_inject,
                           records={"weights": {"transformer_sha256": "fake"}, "upstream": {"commit": "fake"}})


def make_v1_policy(cfg: dict, n_blocks: int = 24, seed: int | None = None):
    from algorithms import policy_v1 as V1
    tc = V1.v1_train_section(cfg["train"])
    if seed is not None:
        tc["lora"]["init_seed"] = seed
    return V1.ExprV1Policy(tc, cfg["duration_s"], cfg["sample_rate"], cfg["lyrics"], cfg["instrumental"], device="cpu",
                           parts=parts(n_blocks))
