"""Inputs of DRAGON's aesthetics model (Bai et al., TMLR 2025), for MusicPrefs clips.

Paper: frozen music LAION-CLAP audio encoder on 10 s / 48 kHz chunks (§4.1, §5.1);
training uses 4 uniformly placed, partially overlapping chunks per piece (App. B.2
settings 2/4); inference uses 8 uniformly placed, partially overlapping chunks plus
one "down-sampled" chunk (the whole waveform resampled to the CLAP input length)
and averages the 9 per-chunk scores (App. C.2); every 10 s chunk is peak-normalised
to [-0.5, 0.5] before encoding (setting 4b).

Encoder: HF laion/larger_clap_music (music LAION-CLAP, safetensors). The paper
does not name the checkpoint file; the pickled laion_clap .pt files are not used.
Clips of 10 s or less give one chunk (CLAP repeat-pads it): then all chunks,
including the down-sampled one, are the clip itself.

Shared by extraction (training) and reward scoring, so the two paths match.
"""
from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
import torch
import torch.nn.functional as F
import torchaudio.functional as AF

from clap_features import CLAP_ID, CLAP_SR, ClapEmbedder, _as_tensor

WIN = int(10 * CLAP_SR)
N_TRAIN = 4
N_INFER = 8  # + 1 down-sampled chunk
PEAK = 0.5


def peak_norm(x: np.ndarray, peak: float = PEAK) -> np.ndarray:
    m = float(np.abs(x).max()) if len(x) else 0.0
    return (x * (peak / m)).astype(np.float32) if m > 1e-8 else x.astype(np.float32)


def uniform_chunks(w: np.ndarray, n: int) -> list[np.ndarray]:
    if len(w) <= WIN:
        return [w] * n
    starts = np.linspace(0, len(w) - WIN, n).round().astype(int)
    return [w[s:s + WIN] for s in starts]


def downsampled_chunk(w: np.ndarray) -> np.ndarray:
    """Whole clip time-compressed to exactly WIN samples (ratio rounded to 0.1 %)."""
    if len(w) <= WIN:
        return w
    orig = int(round(1000 * len(w) / WIN))
    x = AF.resample(torch.from_numpy(np.ascontiguousarray(w)), orig, 1000).numpy()
    return x[:WIN] if len(x) >= WIN else np.pad(x, (0, WIN - len(x)))


def clip_chunks(w48: np.ndarray) -> list[np.ndarray]:
    """N_TRAIN training chunks, then N_INFER + 1 inference chunks, all peak-normalised."""
    chunks = uniform_chunks(w48, N_TRAIN) + uniform_chunks(w48, N_INFER) + [downsampled_chunk(w48)]
    return [peak_norm(c) for c in chunks]


class DragonClapEmbedder:
    def __init__(self, model_id: str = CLAP_ID, device: str = "cuda", batch_windows: int = 32):
        self.clap = ClapEmbedder(model_id, device=device)
        self.model_id = model_id
        self.batch_windows = batch_windows

    @torch.no_grad()
    def embed_windows(self, windows: Sequence[np.ndarray]) -> torch.Tensor:
        out = []
        for s in range(0, len(windows), self.batch_windows):
            feats = self.clap.processor.feature_extractor(
                list(windows[s:s + self.batch_windows]), sampling_rate=CLAP_SR, return_tensors="pt")
            feats = {k: v.to(self.clap.device) for k, v in feats.items()}
            e = _as_tensor(self.clap.model.get_audio_features(**feats))
            out.append(F.normalize(e.float(), dim=-1).cpu())
        return torch.cat(out)

    @torch.no_grad()
    def embed(self, wavs: Sequence[np.ndarray], srs: int | Iterable[int]):
        """wavs: mono 1-D float arrays. Returns (train (N, 4, D), infer (N, 9, D)), L2-normalised."""
        if isinstance(srs, int):
            srs = [srs] * len(wavs)
        windows = []
        for w, sr in zip(wavs, srs):
            w = np.asarray(w, dtype=np.float32)
            if int(sr) != CLAP_SR:
                w = AF.resample(torch.from_numpy(w), int(sr), CLAP_SR).numpy()
            windows += clip_chunks(w)
        k = N_TRAIN + N_INFER + 1
        e = self.embed_windows(windows).view(len(wavs), k, -1)
        return e[:, :N_TRAIN], e[:, N_TRAIN:]
