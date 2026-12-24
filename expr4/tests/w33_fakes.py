"""A fake decoder with the two properties of the real one that the wave-33 gate has to handle: LoRA in q/k/v/o of self- and
cross-attention, and a cross-attention K/V cache that is filled on the first call and reused afterwards (K/V contain the
adapter output of the step that filled them). The sampler passes one cache object through all steps, like the stock one.
Like the stock one it also runs in a thread of its own and in inference mode: autocast is a per-thread setting, so the
autocast region of the caller does not reach the decoder and the LoRA product is computed in fp32 there, but in bf16 in
velocity(). Only the LoRA product depends on it (the base weights of the real model are bf16 either way)."""
from __future__ import annotations

import threading

import torch
from torch import nn

import test_ext_infer_fakes as X


def fixed():
    """Outside autocast: the parts whose precision does not depend on the caller."""
    return torch.autocast("cpu", enabled=False)


class LoRALinear(nn.Module):
    def __init__(self, i, o, g, r=8):
        super().__init__()
        self.base = nn.Parameter(torch.randn(i, o, generator=g) * 0.05, requires_grad=False)
        self.lora_A = nn.Parameter(torch.zeros(r, i))
        self.lora_B = nn.Parameter(torch.zeros(o, r))
        self.on = True

    def enable_adapters(self, on: bool):
        self.on = bool(on)

    def forward(self, x):
        x = x.float()
        with fixed():
            y = x @ self.base
        return y + (x @ self.lora_A.t()) @ self.lora_B.t() if self.on else y


class Attn(nn.Module):
    def __init__(self, idx, d, e, g):
        super().__init__()
        self.layer_idx = idx
        self.q_proj, self.k_proj, self.v_proj = LoRALinear(d, 8, g), LoRALinear(e, 8, g), LoRALinear(e, 8, g)
        self.o_proj = LoRALinear(8, d, g)

    def forward(self, hidden_states, encoder_hidden_states=None, attention_mask=None, past_key_value=None, use_cache=False):
        src = hidden_states if encoder_hidden_states is None else encoder_hidden_states
        if past_key_value is not None and past_key_value.is_updated.get(self.layer_idx):
            c = past_key_value.cross_attention_cache
            k, v = (c.layers[self.layer_idx].keys, c.layers[self.layer_idx].values) if hasattr(c, "layers") else c[self.layer_idx]
            k, v = k[:, 0], v[:, 0]
        else:
            k, v = self.k_proj(src), self.v_proj(src)
            if past_key_value is not None:
                past_key_value.cross_attention_cache.update(k[:, None], v[:, None], self.layer_idx)
                past_key_value.is_updated[self.layer_idx] = True
        q = self.q_proj(hidden_states)
        with fixed():
            h = torch.softmax(q @ k.transpose(-1, -2), -1) @ v
        return self.o_proj(h)


class Layer(nn.Module):
    def __init__(self, idx, d, e, g):
        super().__init__()
        self.self_attn, self.cross_attn = Attn(idx, d, d, g), Attn(idx, d, e, g)

    def forward(self, h, enc, cache, use_cache):
        h = h + self.self_attn(hidden_states=h, past_key_value=None, use_cache=False)
        return h + self.cross_attn(hidden_states=h, encoder_hidden_states=enc, past_key_value=cache, use_cache=use_cache)


class KVDecoder(nn.Module):
    def __init__(self, d=64, e=8, n=2):
        super().__init__()
        g = torch.Generator().manual_seed(0)
        self.layers = nn.ModuleList([Layer(i, d, e, g) for i in range(n)])

    def forward(self, hidden_states, timestep, timestep_r, attention_mask, encoder_hidden_states, encoder_attention_mask,
                context_latents, use_cache, past_key_values):
        h = hidden_states.float()
        for m in self.layers:
            h = m(h, encoder_hidden_states, past_key_values, use_cache)
        return h + context_latents.float() - hidden_states.float() + 0.1 * timestep.float()[:, None, None], past_key_values


def _sample(self, caption, seeds, old=True):
    from transformers.cache_utils import DynamicCache, EncoderDecoderCache
    res = {}

    def work():
        try:
            with torch.inference_mode():
                x = torch.randn(1, self.T, 64, generator=torch.Generator().manual_seed(int(seeds[0])))
                cache = EncoderDecoderCache(DynamicCache(), DynamicCache())
                for k in range(self.K):
                    tt = torch.full((1,), self.ts[k], dtype=torch.bfloat16)
                    v, cache = self.model.decoder(hidden_states=x, timestep=tt, timestep_r=tt, attention_mask=cond["attn"],
                                                  encoder_hidden_states=cond["enc"], encoder_attention_mask=cond["enc_m"],
                                                  context_latents=cond["ctx"], use_cache=True, past_key_values=cache)
                    x = x + (self.ts[k + 1] - self.ts[k]) * v
                with torch.inference_mode(False):
                    res["x"] = x.float().cpu().clone()
        except BaseException as e:  # noqa: BLE001 - raised again in the calling thread
            res["error"] = e

    with self.use_state(self.old_state if old else self.capture()), torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        cond = self._cond(caption)
        t = threading.Thread(target=work, name="service-generate", daemon=True)
        t.start()
        t.join()
        if "error" in res:
            raise res["error"]
        self.last_clean, self.last_cond = res["x"], cond
        with fixed():
            return self.last_clean.clone(), {k: v.clone() for k, v in cond.items()}, [(self._audio(res["x"].clone()), 48000)]


def _velocity(self, x, t, cond):
    with torch.autocast("cpu", dtype=torch.bfloat16):               # the real one: torch.autocast("cuda", dtype=torch.bfloat16)
        return super(type(self), self).velocity(x, t.to(torch.bfloat16), cond)     # real decoder dtype: bf16, also for t


def kv_policy(cfg: dict):
    p = X.cfg_policy(cfg)
    dec = KVDecoder()
    p.model.decoder = dec
    p.lora_named = [("decoder." + n, q) for n, q in dec.named_parameters() if q.requires_grad]
    p.lora_params = [q for _, q in p.lora_named]
    p.init_lora(int(cfg["train"]["lora"]["init_seed"]))
    p.reference_state, p.old_state = p.capture(), p.capture()
    p.__class__ = type("KVFakePolicy", (type(p),), {"sample": _sample, "velocity": _velocity})
    return p
