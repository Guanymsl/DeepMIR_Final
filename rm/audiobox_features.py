"""Meta Audiobox Aesthetics as a frozen feature extractor for the MusicPrefs reward model.

Loads facebook/audiobox-aesthetics from its safetensors weights (HF from_pretrained;
the pickled checkpoint.pt is never used). Per clip it returns, exactly as the official
AesPredictor does (16 kHz mono, 10 s windows, hop 10 s, zero-padded tail weighted by
its length):
  scores (N, 4)        CE, CU, PC, PQ on the original 1-10 scale
  emb_in (N, 4, 768)   per-axis input of the projection MLP (layer-weighted WavLM
                       features, mean-pooled, L2-normalised)
  emb_pen (N, 4, 768)  per-axis input of the last Linear of the projection MLP
Window-level values are averaged with the same length weights as the scores.
"""
from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
import torch

AB_ID = "facebook/audiobox-aesthetics"
AXES = ["CE", "CU", "PC", "PQ"]
AB_SR = 16000


class AudioboxEmbedder:
    def __init__(self, device: str = "cuda", batch_windows: int = 16):
        from audiobox_aesthetics.model.aes import AesMultiOutput, Normalize

        self.device = torch.device(device)
        self.batch_windows = batch_windows
        self.model = AesMultiOutput.from_pretrained(AB_ID).to(self.device).eval()
        self.norm = {ax: Normalize(**self.model.target_transform[ax]) for ax in AXES}
        self._cap: dict[str, torch.Tensor] = {}
        for ax in AXES:
            seq = self.model.proj_layer[ax]
            seq.register_forward_pre_hook(self._hook(f"in_{ax}"))
            seq[-1].register_forward_pre_hook(self._hook(f"pen_{ax}"))

    def _hook(self, key):
        def fn(_module, inputs):
            self._cap[key] = inputs[0].detach().float()
        return fn

    @torch.no_grad()
    def embed(self, wavs: Sequence[np.ndarray], srs: int | Iterable[int]):
        """wavs: mono 1-D float arrays. Returns (scores, emb_in, emb_pen) CPU float tensors."""
        import torchaudio.functional as AF
        from audiobox_aesthetics.infer import make_inference_batch

        if isinstance(srs, int):
            srs = [srs] * len(wavs)
        mono = []
        for w, sr in zip(wavs, srs):
            x = torch.as_tensor(np.asarray(w, dtype=np.float32)).unsqueeze(0)
            if int(sr) != AB_SR:
                x = AF.resample(x, int(sr), AB_SR)
            mono.append(x)
        win, mask, weight, bid = make_inference_batch(mono, 10, 10, sample_rate=AB_SR)
        scores, e_in, e_pen = [], [], []
        for s in range(0, len(win), self.batch_windows):
            batch = {"wav": torch.stack(win[s:s + self.batch_windows]).to(self.device),
                     "mask": torch.stack(mask[s:s + self.batch_windows]).to(self.device)}
            preds = self.model(batch)
            scores.append(torch.stack([self.norm[ax].inverse(preds[ax].float()) for ax in AXES], -1).cpu())
            e_in.append(torch.stack([self._cap[f"in_{ax}"] for ax in AXES], 1).cpu())
            e_pen.append(torch.stack([self._cap[f"pen_{ax}"] for ax in AXES], 1).cpu())
        scores, e_in, e_pen = torch.cat(scores), torch.cat(e_in), torch.cat(e_pen)
        w = torch.tensor(weight, dtype=torch.float32)
        b = torch.tensor(bid)
        n = len(wavs)
        den = torch.zeros(n).index_add_(0, b, w).clamp(min=1e-8)

        def agg(v):
            out = torch.zeros((n,) + v.shape[1:]).index_add_(0, b, v * w.view(-1, *[1] * (v.dim() - 1)))
            return out / den.view(-1, *[1] * (v.dim() - 1))

        return agg(scores), agg(e_in), agg(e_pen)


def audiobox_features(scores: torch.Tensor, emb_in: torch.Tensor, emb_pen: torch.Tensor,
                      feature: str) -> torch.Tensor:
    """Reward-head input for a feature variant (must match between training and DDPO)."""
    if feature == "scores":
        return scores
    if feature == "emb":
        return emb_in.flatten(1)
    if feature == "pen":
        return emb_pen.flatten(1)
    raise ValueError(f"unknown audiobox feature {feature!r}")
