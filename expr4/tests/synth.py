"""Synthetic Expr4 data root for the eval tests (random audio; no real data)."""
import csv
from pathlib import Path

import numpy as np
import soundfile as sf


def make_root(root: Path, n=8, sr=16000, seconds=10.0, models=("baseline", "ddpo", "diffusion_nft"), seed=0,
              n_human=None):
    rng = np.random.default_rng(seed)
    ids = [f"e4_test_{i:03d}" for i in range(n)]
    (root / "data" / "references").mkdir(parents=True)
    rows = [{"sample_id": s, "split": "test", "caption": f"A synthetic caption number {i}.",
             "gen_prompt": f"Instrumental prompt number {i}, no vocals."} for i, s in enumerate(ids)]
    with open(root / "data" / "test.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    nh = n_human if n_human is not None else n
    with open(root / "data" / "human_test.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows[:nh])
    t = np.arange(int(sr * seconds)) / sr

    def clip(f0):
        x = 0.3 * np.sin(2 * np.pi * f0 * t) + 0.05 * rng.standard_normal(len(t))
        return np.stack([x, 0.9 * x], 1).astype("float32")

    for i, s in enumerate(ids):
        sf.write(root / "data" / "references" / f"{s}.wav", clip(200 + 30 * i), sr)
    for m in models:
        d = root / "outputs" / m
        d.mkdir(parents=True)
        for i, s in enumerate(ids):
            sf.write(d / f"{s}.wav", clip(220 + 31 * i + 7 * len(m)), sr, subtype="PCM_16")
    return ids
