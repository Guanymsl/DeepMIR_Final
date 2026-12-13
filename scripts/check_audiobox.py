#!/usr/bin/env python3
"""Check rm/audiobox_features.AudioboxEmbedder against the official AesPredictor (same files).

Usage: check_audiobox.py [SMOKE_DIR]   (default: newest $DEEPMIR_ROOT/runs/smoke_*, written by smoke.slurm)"""
import glob
import os
import sys

import numpy as np
import soundfile as sf
import torch

B = (os.environ.get("DEEPMIR_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "rm"))
from audiobox_features import AXES, AudioboxEmbedder  # noqa: E402
from audiobox_aesthetics.infer import AesPredictor  # noqa: E402

if len(sys.argv) > 1:
    smoke = sys.argv[1]
else:
    cands = sorted(glob.glob(f"{B}/runs/smoke_*"), key=os.path.getmtime)
    if not cands:
        sys.exit(f"no {B}/runs/smoke_* found: run scripts/smoke.slurm first, or pass the dir")
    smoke = cands[-1]
files = sorted(glob.glob(f"{smoke}/*/run0[13]*/*.wav"))
if not files:
    sys.exit(f"no run01/run03 wavs under {smoke}")
wavs, srs, tens = [], [], []
for f in files:
    x, sr = sf.read(f, dtype="float32", always_2d=True)
    wavs.append(x.mean(1)); srs.append(sr)
    tens.append({"path": torch.from_numpy(x.T.copy()), "sample_rate": sr})
mine = AudioboxEmbedder("cuda")
s, ei, ep = mine.embed(wavs, srs)
ref = AesPredictor(checkpoint_pth=None).forward(tens)  # official path, HF safetensors weights
ref = torch.tensor([[r[ax] for ax in AXES] for r in ref])
print("files", len(files), "emb_in", tuple(ei.shape), "emb_pen", tuple(ep.shape))
print("emb_in row norms (window-avg of unit vectors, <=1):", ei.norm(dim=-1)[:, 0].numpy().round(3))
for f, a, b in zip(files, s, ref):
    print(os.path.relpath(f, smoke)[:28], "mine", a.numpy().round(3), "official", b.numpy().round(3))
print("max |diff| =", float((s - ref).abs().max()))
