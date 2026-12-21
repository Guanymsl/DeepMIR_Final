#!/usr/bin/env python3
"""MusicPrefs reward model: score audio given its prompt (higher = more preferred).

DDPO usage:
    rm = MusicPrefsReward("rm_head.pt")
    rewards = rm(wavs, sr=48000, prompts=captions)   # wavs: (B, C, T) or (B, T) tensor

CLI (score generated files, e.g. the ACE-Step smoke-test outputs):
    python reward.py --head rm_head.pt --prompt "lo-fi beat ..." a.wav b.wav
"""
from __future__ import annotations

import argparse
import os
import sys
from typing import Sequence

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from clap_features import ClapEmbedder, RewardHead, pair_features  # noqa: E402


class MusicPrefsReward:
    def __init__(self, head_path: str, device: str = "cuda"):
        ck = torch.load(head_path, map_location="cpu", weights_only=True)
        cfg = ck["config"]
        self.cfg = cfg
        self.device = device
        self.encoder = cfg.get("encoder", "clap")
        if self.encoder == "audiobox":
            from audiobox_features import AudioboxEmbedder
            self.embedder = AudioboxEmbedder(device=device)
        else:
            self.embedder = ClapEmbedder(cfg["clap_id"], device=device,
                                         bandlimit_sr=cfg.get("bandlimit_sr", 0))
        self.head = RewardHead(cfg["in_dim"], cfg["hidden"], cfg["dropout"])
        self.head.load_state_dict(ck["state_dict"])
        self.head.to(device).eval()

    @staticmethod
    def _to_mono_list(wavs) -> list[np.ndarray]:
        if isinstance(wavs, torch.Tensor):
            w = wavs.detach().float().cpu()
            if w.dim() == 3:  # (B, C, T)
                w = w.mean(dim=1)
            return [x.numpy() for x in w]
        out = []
        for x in wavs:
            x = np.asarray(x, dtype=np.float32)
            if x.ndim == 2:  # (T, C) or (C, T): average the smaller axis
                x = x.mean(axis=int(np.argmin(x.shape)))
            out.append(x)
        return out

    @torch.no_grad()
    def __call__(self, wavs, sr: int, prompts: Sequence[str]) -> torch.Tensor:
        mono = self._to_mono_list(wavs)
        if len(prompts) != len(mono):
            raise ValueError(f"{len(mono)} clips but {len(prompts)} prompts")
        if self.encoder == "audiobox":  # audio-only: prompts are not used
            from audiobox_features import audiobox_features
            x = audiobox_features(*self.embedder.embed(mono, sr), self.cfg["feature"]).to(self.device)
        else:
            a = self.embedder.embed_audio(mono, sr)
            t = self.embedder.embed_text(list(prompts))
            x = pair_features(a, t, self.cfg["mode"]).to(self.device)
        return self.head(x).float().cpu()


def main() -> int:
    import soundfile as sf

    ap = argparse.ArgumentParser()
    ap.add_argument("--head", required=True)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("files", nargs="+")
    args = ap.parse_args()
    rm = MusicPrefsReward(args.head)
    for f in args.files:
        x, sr = sf.read(f, dtype="float32", always_2d=True)
        r = rm([x.mean(axis=1)], sr, [args.prompt])
        print(f"{float(r[0]):+.4f}  {f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
