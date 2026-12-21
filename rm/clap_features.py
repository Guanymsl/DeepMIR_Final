"""Shared CLAP feature code for the MusicPrefs reward model.

Used both offline (embedding extraction for training) and online (scoring
generated audio during DDPO), so the two paths are guaranteed to match.

Audio is converted to mono, optionally band-limited (resampled down to
`bandlimit_sr`, so every clip has the same bandwidth and the reward cannot key
on "which sample rate / which system made this"), resampled to 48 kHz, split into 10 s windows
(a trailing window shorter than 2 s is dropped unless it is the only one),
embedded with CLAP, L2-normalised, averaged over windows and re-normalised.
"""
from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio.functional as AF

CLAP_ID = "laion/larger_clap_music"
CLAP_SR = 48000
WIN_S = 10.0
MIN_TAIL_S = 2.0


def split_windows(wav: np.ndarray, sr: int = CLAP_SR) -> list[np.ndarray]:
    win, tail_min = int(WIN_S * sr), int(MIN_TAIL_S * sr)
    if len(wav) <= win:
        return [wav]
    chunks = [wav[i:i + win] for i in range(0, len(wav), win)]
    if len(chunks[-1]) < tail_min:
        chunks = chunks[:-1]
    return chunks


def _as_tensor(out) -> torch.Tensor:
    """get_*_features returns a tensor in transformers 4.x; be robust to ModelOutput."""
    if isinstance(out, torch.Tensor):
        return out
    for key in ("audio_embeds", "text_embeds", "pooler_output"):
        val = getattr(out, key, None)
        if val is not None:
            return val
    return out[0]


class ClapEmbedder:
    def __init__(self, model_id: str = CLAP_ID, device: str = "cuda", bandlimit_sr: int = 0):
        from transformers import ClapModel, ClapProcessor

        self.model_id = model_id
        self.device = device
        self.bandlimit_sr = int(bandlimit_sr or 0)
        self.processor = ClapProcessor.from_pretrained(model_id)
        self.model = ClapModel.from_pretrained(model_id).to(device).eval()

    @torch.no_grad()
    def embed_audio(self, wavs: Sequence[np.ndarray], srs: int | Iterable[int],
                    batch_windows: int = 16) -> torch.Tensor:
        """wavs: mono 1-D float arrays. Returns (N, D) normalised embeddings on CPU."""
        if isinstance(srs, int):
            srs = [srs] * len(wavs)
        windows, owner = [], []
        for i, (w, sr) in enumerate(zip(wavs, srs)):
            w = np.asarray(w, dtype=np.float32)
            if self.bandlimit_sr and sr > self.bandlimit_sr:
                w = AF.resample(torch.from_numpy(w), int(sr), self.bandlimit_sr).numpy()
                sr = self.bandlimit_sr
            if sr != CLAP_SR:
                w = AF.resample(torch.from_numpy(w), int(sr), CLAP_SR).numpy()
            for c in split_windows(w):
                windows.append(c)
                owner.append(i)
        embs = []
        for s in range(0, len(windows), batch_windows):
            feats = self.processor.feature_extractor(
                windows[s:s + batch_windows], sampling_rate=CLAP_SR, return_tensors="pt")
            feats = {k: v.to(self.device) for k, v in feats.items()}
            e = _as_tensor(self.model.get_audio_features(**feats))
            embs.append(F.normalize(e.float(), dim=-1).cpu())
        embs = torch.cat(embs)
        owner_t = torch.tensor(owner)
        out = torch.zeros(len(wavs), embs.shape[1])
        out.index_add_(0, owner_t, embs)
        out /= torch.bincount(owner_t, minlength=len(wavs)).clamp(min=1).unsqueeze(1)
        return F.normalize(out, dim=-1)

    @torch.no_grad()
    def embed_text(self, texts: Sequence[str], batch: int = 32) -> torch.Tensor:
        embs = []
        for s in range(0, len(texts), batch):
            tok = self.processor.tokenizer(
                list(texts[s:s + batch]), padding=True, truncation=True, return_tensors="pt")
            tok = {k: v.to(self.device) for k, v in tok.items()}
            e = _as_tensor(self.model.get_text_features(**tok))
            embs.append(F.normalize(e.float(), dim=-1).cpu())
        return torch.cat(embs)


def pair_features(a: torch.Tensor, t: torch.Tensor, mode: str) -> torch.Tensor:
    """a: (N, D) audio embeddings, t: (N, D) text embeddings of each clip's prompt."""
    if mode == "audio":
        return a
    if mode == "audio_text":
        return torch.cat([a, a * t, (a * t).sum(-1, keepdim=True)], dim=-1)
    raise ValueError(f"unknown feature mode {mode!r}")


def feature_dim(emb_dim: int, mode: str) -> int:
    return emb_dim if mode == "audio" else 2 * emb_dim + 1


class RewardHead(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 256, dropout: float = 0.2):
        super().__init__()
        if hidden > 0:
            self.net = nn.Sequential(
                nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, 1))
        else:
            self.net = nn.Linear(in_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)
