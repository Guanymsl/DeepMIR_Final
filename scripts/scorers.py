"""Every score we put on generated audio, shared by gen_eval.py (evaluation) and ddpo_train.py
(reward + logged cross-RM metrics), so training and evaluation use identical code.

  rm_ab      MusicPrefs RM v2: Audiobox-Aesthetics embeddings + MLP head (f only, no system
             offset). This is the DDPO reward.
  rm_dragon  MusicPrefs RM v3/v4: DRAGON recipe (CLAP, 10 s peak-normalised chunks, 8+1
             inference chunks, kernel head, rate-then-average). Evaluation only (cross-RM).
             Computed live only when a head is given (env DRAGON_HEAD); otherwise NaN, and it is
             recomputed post hoc from the saved chunk embeddings (Scorers.last_emb).
  clap_text  cosine(CLAP audio, CLAP text) with laion/larger_clap_general: prompt adherence.
             Audio embedding = mean of the same normalised chunks DRAGON uses.
             (laion/larger_clap_music is NOT used: its released checkpoint has a text tower at
             random init -- word-embedding std 0.0200, logit_scale 0.027, all texts cos 0.999.)
  CE CU PC PQ raw Audiobox Aesthetics axes (NOT independent of rm_ab: same encoder).
  rms_db peak silence_frac  trivial signal statistics, to catch loudness / silence hacking.
"""
from __future__ import annotations

import os
import sys
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F
import torchaudio.functional as AF

B = (os.environ.get("DEEPMIR_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root (README: layout)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "rm"))
from audiobox_features import AXES, AudioboxEmbedder, audiobox_features  # noqa: E402
from clap_features import CLAP_SR, RewardHead  # noqa: E402
from dragon_features import (N_INFER, WIN, DragonClapEmbedder, downsampled_chunk,  # noqa: E402
                             peak_norm, uniform_chunks)
from train_rm_dragon import mean_kernel  # noqa: E402

AB_HEAD = f"{B}/rm_runs/diag_ab/emb_soon_s0/rm_head.pt"
CLAP_TEXT_ID = "laion/larger_clap_general"
KEYS = ["rm_ab", "rm_dragon", "clap_text"] + AXES + ["rms_db", "peak", "silence_frac"]


def to_mono(x) -> np.ndarray:
    """(C, S) or (S,) tensor/array -> float32 mono 1-D."""
    x = x.detach().float().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x, np.float32)
    if x.ndim == 2:
        x = x.mean(axis=int(np.argmin(x.shape)))
    return x.astype(np.float32)


def signal_stats(w: np.ndarray, sr: int) -> tuple[float, float, float]:
    rms = float(np.sqrt(np.mean(w ** 2)) + 1e-12)
    hop = max(1, sr // 20)  # 50 ms frames
    n = len(w) // hop
    fr = w[: n * hop].reshape(n, hop) if n else w.reshape(1, -1)
    frame_db = 20 * np.log10(np.sqrt((fr ** 2).mean(1)) + 1e-12)
    return 20 * np.log10(rms), float(np.abs(w).max()), float((frame_db < -60).mean())


class Scorers:
    def __init__(self, device: str = "cuda", ab_head: str = AB_HEAD, dragon_head: str | None = None,
                 clap_id: str = CLAP_TEXT_ID):
        self.device = torch.device(device)
        self.ab = AudioboxEmbedder(device=device)
        ck = torch.load(ab_head, map_location="cpu", weights_only=True)
        cfg = ck["config"]
        assert cfg.get("encoder") == "audiobox", cfg
        self.ab_feature = cfg["feature"]
        self.ab_head = RewardHead(cfg["in_dim"], cfg["hidden"], cfg["dropout"])
        self.ab_head.load_state_dict(ck["state_dict"])
        self.ab_head.to(self.device).eval()
        self.clap = DragonClapEmbedder(model_id=clap_id, device=device)
        dragon_head = os.environ.get("DRAGON_HEAD", "") if dragon_head is None else dragon_head
        self.dZ = None
        self.dragon = None
        if dragon_head:
            dk = torch.load(dragon_head, map_location="cpu", weights_only=True)
            self.dZ = dk["Z"].to(self.device).float()
            self.dalpha = dk["alpha"].to(self.device).float()
            self.dgamma = float(dk["config"]["gamma"])
            did = dk["config"]["clap_id"]
            self.dragon = self.clap if did == clap_id else DragonClapEmbedder(model_id=did, device=device)
        self.heads = {"ab": ab_head, "dragon": dragon_head or None, "clap_text": clap_id}
        self.last_emb = None  # {"emb": (n_chunks, D) float16, "owner": (n_chunks,) int} of the last call

    def _dragon_chunks(self, w48: np.ndarray) -> list[np.ndarray]:
        # Inference chunks of dragon_features.clip_chunks (8 uniform + 1 down-sampled). A clip of
        # <= 10 s gives 9 identical chunks there; one copy gives the same rate-then-average score.
        if len(w48) <= WIN:
            return [peak_norm(w48)]
        return [peak_norm(c) for c in uniform_chunks(w48, N_INFER) + [downsampled_chunk(w48)]]

    @torch.no_grad()
    def __call__(self, wavs: Sequence, sr: int, prompts: Sequence[str]) -> dict[str, np.ndarray]:
        mono = [to_mono(w) for w in wavs]
        if len(prompts) != len(mono):
            raise ValueError(f"{len(mono)} clips but {len(prompts)} prompts")
        out = {k: np.zeros(len(mono), np.float32) for k in KEYS}
        # Audiobox: raw axes + RM v2 head
        scores, e_in, e_pen = self.ab.embed(mono, sr)
        x = audiobox_features(scores, e_in, e_pen, self.ab_feature).to(self.device)
        out["rm_ab"] = self.ab_head(x).float().cpu().numpy().reshape(-1)
        for j, ax in enumerate(AXES):
            out[ax] = scores[:, j].numpy()
        # CLAP text adherence (+ DRAGON RM when a head is loaded) on the DRAGON chunks
        chunks, owner = [], []
        for i, w in enumerate(mono):
            w48 = w if sr == CLAP_SR else AF.resample(torch.from_numpy(w), sr, CLAP_SR).numpy()
            cs = self._dragon_chunks(w48)
            chunks += cs
            owner += [i] * len(cs)
        owner_t = torch.tensor(owner, device=self.device)
        emb = self.clap.embed_windows(chunks).to(self.device)  # (n_chunks, D), L2-normalised
        self.last_emb = {"emb": emb.half().cpu().numpy(), "owner": np.array(owner, np.int32)}
        a = torch.zeros(len(mono), emb.shape[1], device=self.device).index_add_(0, owner_t, emb)
        a = F.normalize(a, dim=-1)
        t = self.clap.clap.embed_text(list(prompts)).to(self.device)
        out["clap_text"] = (a * t).sum(-1).cpu().numpy()
        if self.dragon is None:
            out["rm_dragon"][:] = np.nan
        else:
            de = emb if self.dragon is self.clap else self.dragon.embed_windows(chunks).to(self.device)
            kmean = torch.zeros(len(mono), len(self.dZ), device=self.device)
            for s in range(0, len(de), 256):
                kmean.index_add_(0, owner_t[s:s + 256],
                                 mean_kernel(de[s:s + 256, None], self.dZ, self.dgamma))
            cnt = torch.bincount(owner_t, minlength=len(mono)).clamp(min=1).float()
            out["rm_dragon"] = ((kmean / cnt[:, None]) @ self.dalpha).cpu().numpy()
        for i, w in enumerate(mono):
            out["rms_db"][i], out["peak"][i], out["silence_frac"][i] = signal_stats(w, sr)
        return out
