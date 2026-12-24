"""CPU test doubles for the extension inference tests (owner: inference/eval). Holds no tests.

cfg_policy(cfg): the trainer's FakePolicy (tests/trainer_fakes.py: real GCCA / tnft code, 64-channel linear "DiT"),
with a `sample()` that follows the STOCK ACE-Step generate_audio path instead of the conditional-only fake:
  * scale = policy.gcfg["scale"], steps = policy.K, times = policy.ts (what ext.gen.sampler overrides);
  * CFG (scale > 1): ONE decoder call per step on the doubled batch [x; x] with encoder_hidden_states =
    [cond; null_condition_emb.expand_as(cond)] (masks / context duplicated), then APG with a fresh MomentumBuffer
    (-0.75), norm threshold 2.5, eta 0, dims [1] (a test copy of acestep apg_forward, see ext/docs/CFG_PATH.md);
  * scale = 1: one decoder call per step on the conditional batch only; Euler x <- x + (t_next - t) v.
The decoder also reads encoder_hidden_states, so the conditional and unconditional branches differ.
stub_dispatch: content-dependent fake CLAP / VGGish / PaSST features written where eval.extract_* would cache them.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

import trainer_fakes as F


class EncDecoder(F.FakeDecoder):
    def forward(self, hidden_states, timestep, timestep_r, attention_mask, encoder_hidden_states,
                encoder_attention_mask, context_latents, use_cache, past_key_values):
        out = super().forward(hidden_states, timestep, timestep_r, attention_mask, encoder_hidden_states,
                              encoder_attention_mask, context_latents, use_cache, past_key_values)[0]
        e = encoder_hidden_states.to(out.dtype).mean(dim=(1, 2))[:, None, None]
        return (out + 0.5 * e,)


class MomentumBuffer:
    def __init__(self, momentum: float = -0.75):
        self.momentum, self.running_average = momentum, 0

    def update(self, v):
        self.running_average = v + self.momentum * self.running_average


def project(v0, v1, dims):
    dtype = v0.dtype
    v0, v1 = v0.double(), v1.double()
    v1 = torch.nn.functional.normalize(v1, dim=dims)
    par = (v0 * v1).sum(dim=dims, keepdim=True) * v1
    return par.to(dtype), (v0 - par).to(dtype)


def apg_forward(pred_cond, pred_uncond, guidance_scale, momentum_buffer=None, eta=0.0, norm_threshold=2.5, dims=(-1, -2)):
    diff = pred_cond - pred_uncond
    if momentum_buffer is not None:
        momentum_buffer.update(diff)
        diff = momentum_buffer.running_average
    if norm_threshold > 0:
        n = diff.norm(p=2, dim=list(dims), keepdim=True)
        diff = diff * torch.minimum(torch.ones_like(n), norm_threshold / n)
    par, orth = project(diff, pred_cond, list(dims))
    return pred_cond + (guidance_scale - 1) * (orth + eta * par)


def _stock_sample(self, caption, seeds, old=True):
    with self.use_state(self.old_state if old else self.capture()), torch.no_grad():
        cond = self._cond(caption)
        x = torch.randn(1, self.T, 64, generator=torch.Generator().manual_seed(int(seeds[0]))).to(self.device)
        scale = float(self.gcfg["scale"])
        cfg_on = scale > 1.0
        enc, enc_m, ctx, attn = cond["enc"], cond["enc_m"], cond["ctx"], cond["attn"]
        if cfg_on:
            enc = torch.cat([enc, self.model.null_condition_emb.to(enc.dtype).expand_as(enc)], 0)
            enc_m, ctx, attn = torch.cat([enc_m, enc_m]), torch.cat([ctx, ctx]), torch.cat([attn, attn])
        mb = MomentumBuffer()
        for k in range(self.K):
            t, tn = self.ts[k], self.ts[k + 1]
            xin = torch.cat([x, x]) if cfg_on else x
            tt = torch.full((xin.shape[0],), t)
            v = self.model.decoder(hidden_states=xin, timestep=tt, timestep_r=tt, attention_mask=attn,
                                   encoder_hidden_states=enc, encoder_attention_mask=enc_m, context_latents=ctx,
                                   use_cache=True, past_key_values=None)[0]
            if cfg_on:
                vc, vu = v.chunk(2)
                v = self._apg_forward(pred_cond=vc, pred_uncond=vu, guidance_scale=scale, momentum_buffer=mb, dims=[1])
            x = x + (tn - t) * v
    self.last_clean, self.last_cond = x.float().cpu(), cond
    return self.last_clean.clone(), {k: v.clone() for k, v in cond.items()}, [(self._audio(x.cpu()), 48000)]


def cfg_policy(cfg: dict):
    p = F.make_policy(cfg)
    p.model.decoder.__class__ = EncDecoder
    g = torch.Generator().manual_seed(7)
    p.model.null_condition_emb = nn.Parameter(torch.randn(1, 1, 8, generator=g), requires_grad=False)
    p._apg_forward = apg_forward
    p.__class__ = type("CFGFakePolicy", (type(p),), {"sample": _stock_sample})
    return p


def fake_checkpoint(cfg: dict, policy, method: str, rnd: int, scale: float = 0.05, run_dir: Path | None = None):
    """A complete, PASSed formal-looking checkpoint runs/<method>/checkpoints/round_XXX (B != 0)."""
    import common as C
    import train as T
    lora = {k: v.clone() for k, v in policy.capture().items()}
    g = torch.Generator().manual_seed(rnd + len(method))
    for k in lora:
        if "lora_B" in k:
            lora[k] = torch.randn(lora[k].shape, generator=g) * scale
    rd = Path(run_dir) if run_dir else C.run_dir(cfg, method)
    d = rd / "checkpoints" / T.ckpt_name(rnd)
    d.mkdir(parents=True, exist_ok=True)
    torch.save({"format": T.FORMAT, "method": method, "round": rnd, "lora": lora,
                "fingerprint": C.train_fingerprint(cfg), "reference_sha256": policy.lora_sha256(policy.reference_state)},
               d / "state.pt")
    sha = C.sha256_file(d / "state.pt")
    C.write_json(d / "META.json", {"round": rnd, "method": method, "state_sha256": sha})
    st = C.read_json(rd / "STATUS.json", {}) or {}
    cks = dict(st.get("checkpoints") or {})
    cks[T.ckpt_name(rnd)] = sha
    C.write_json(rd / "STATUS.json", {"state": "PASS", "rounds_done": max(rnd, int(st.get("rounds_done", 0))),
                                      "checkpoints": cks})
    return sha


def _feat_seed(path: Path) -> int:
    return int(hashlib.sha256(Path(path).read_bytes()).hexdigest()[:8], 16)


def stub_dispatch(cfg, name, ids, captions, only=None):
    """Writes eval-cache-shaped fake features (content dependent: seeded by the wav bytes) for the groups in `only`."""
    import eval as E
    d = E.cache_dir(cfg, name)
    d.mkdir(parents=True, exist_ok=True)
    for g, gd in E.group_dirs(cfg).items():
        if only is not None and g not in only:
            continue
        rs = [np.random.default_rng(_feat_seed(gd / f"{i}.wav")) for i in ids]
        if name == "clap":
            np.savez(d / f"{g}.npz", audio_emb=np.stack([r.normal(size=8) for r in rs]))
        else:
            np.savez(d / f"{g}.npz", vggish=np.stack([r.normal(size=(10, 128)) for r in rs]),
                     passt_logits=np.stack([r.normal(size=527) for r in rs]))
    if name == "clap":
        np.savez(d / "text.npz", text_emb=np.stack([np.random.default_rng(len(c)).normal(size=8) for c in captions]))
    (d / "_stub.json").write_text(json.dumps({"ids": len(ids)}), encoding="utf-8")


def synthetic_dev(cfg: dict, paths, n: int = 3) -> dict:
    """A locked synthetic dev set through ext.devset.write_dev (generic captions, tones; no MusicCaps data)."""
    from ext import devset as DV
    sr = int(cfg["data"]["out_sr"])
    t = np.arange(int(sr * 10)) / sr
    words = ["calm piano", "fast drums", "warm strings", "bright synth", "slow guitar", "deep bass"]
    sel = []
    for i in range(n):
        x = (0.2 * np.sin(2 * np.pi * (220 + 40 * i) * t)).astype(np.float32)
        row = {"ytid": f"syn{i:03d}", "start_s": "0", "end_s": "10", "caption": f"{words[i % 6]} piece {i}",
               "aspect_list": "[]", "pool": ""}
        sel.append((row, np.stack([x, 0.9 * x]), {"vocal_ratio": 0.01}))
    return DV.write_dev(cfg, paths, sel, {"htdemucs_sha256": "SYNTHETIC"})
