"""Study 5 real-data: MC-dropout uncertainty of the OLD (reference-only) AIME-MERT RM on the A0 10-s baseline pool.

CPU only, offline (HF cache), read-only use of the unmodified gcca RewardScorer. The old RM head is
Linear(1024,128)-GELU-Dropout(0.3)-Linear(128,1) applied per pooled one-second MERT vector; R = masked mean.
MC dropout = run the head T times in train() mode (dropout active) on the SAME frozen MERT features.

Output (PRIVATE cache, no ids / captions / file names): row index aligned with per_clip.csv order,
deterministic R (eval mode), MC mean, MC sd, plus a sanity check against the logged gen10_oldRM_mean.

Usage: python s5_mcdropout_oldrm.py [--T 64] [--limit N]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
B = STUDY.parents[1]                       # study10s_2026-12-15
P = B.parent                               # course folder
GCCA = P / "gcca_experiment"
CK = GCCA / "outputs/checkpoints/rm/rm_head.pt"
OLD_RM_SHA256 = "cd81ecea103bab88f10d3e153bb6407dca6125f50696178e676dbc0399ecb2a2"
PER_CLIP = B / "results_private/A0_pool_eval/per_clip.csv"
WAV_DIR = B / "data_private/A0_dev_panel/A0"
OUT = STUDY / "_private_cache/mcdropout_oldrm_A0pool.json"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--T", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=20261215)
    a = ap.parse_args(argv)

    import soundfile as sf
    import torch
    torch.set_num_threads(max(1, (os.cpu_count() or 4) - 2))
    sys.path.insert(0, str(GCCA / "src"))
    from gcca.reward_model.scorer import RewardScorer
    from gcca.reward_model.pooling import pool_frames

    sc = RewardScorer(CK, device="cpu", expected_sha256=OLD_RM_SHA256)
    rows = list(csv.DictReader(open(PER_CLIP, encoding="utf-8")))
    if a.limit:
        rows = rows[: a.limit]
    g = torch.Generator().manual_seed(a.seed)
    out = []
    t0 = time.time()
    for i, r in enumerate(rows):
        x, sr = sf.read(str(WAV_DIR / Path(r["wav"]).name), dtype="float32", always_2d=True)
        x = x.T                                   # [C, S]
        n10 = int(round(10.0 * sr))
        x = x[:, :n10] if x.shape[1] >= n10 else np.pad(x, ((0, 0), (0, n10 - x.shape[1])))
        x24 = sc.encoder.to_mono_24k(x, sr)
        feats, times, dur = sc.encoder.encode(x24)
        pooled, mask = pool_frames(feats.float(), times, dur)
        pm, mm = pooled[None], mask[None].float()
        with torch.no_grad():
            sc.rm.eval()
            _, R_det = sc.rm(pm, mm)
            sc.rm.train()                         # dropout active; no parameters change (no optimiser, no grad)
            Rs = []
            for _ in range(a.T):
                # torch dropout uses the global RNG; seed it deterministically per clip and pass
                torch.manual_seed(int(torch.randint(0, 2**31 - 1, (1,), generator=g)))
                Rs.append(float(sc.rm(pm, mm)[1][0]))
            sc.rm.eval()
        Rs = np.array(Rs)
        logged = r.get("gen10_oldRM_mean", "")
        out.append({"row": i, "R_det": float(R_det[0]), "mc_mean": float(Rs.mean()), "mc_sd": float(Rs.std(ddof=1)),
                    "logged_oldRM": float(logged) if logged not in ("", None) else None})
        if i % 20 == 0:
            print(f"{i+1}/{len(rows)} {time.time()-t0:.0f}s R_det={float(R_det[0]):.4f} logged={logged} sd={Rs.std(ddof=1):.4f}",
                  flush=True)
    diffs = [abs(o["R_det"] - o["logged_oldRM"]) for o in out if o["logged_oldRM"] is not None]
    meta = {"T": a.T, "seed": a.seed, "n": len(out), "checkpoint_sha256": OLD_RM_SHA256,
            "sanity_max_abs_diff_vs_logged": float(max(diffs)) if diffs else None,
            "sanity_median_abs_diff_vs_logged": float(np.median(diffs)) if diffs else None,
            "note": "PRIVATE cache: row index aligned with results_private/A0_pool_eval/per_clip.csv order; no ids"}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"meta": meta, "rows": out}, indent=1), encoding="utf-8")
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
