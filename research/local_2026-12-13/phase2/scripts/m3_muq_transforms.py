"""M3: MuQ-MuLan tail-window (20-30 s) latents and per-second levels for the R1 ending transforms.
Same clips and transform family as r1_rm_transforms.py (noise realisations differ: r1 seeded with the
process-salted hash(); here zlib.crc32(id), reproducible). Used for the low-cost ensemble and for the
energy-conditional calibration. Output: cache/muq_transforms.npz (resumable).
"""
import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
import argparse
import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch
import torchaudio.functional as AF

sys.path.insert(0, str(Path(__file__).resolve().parent))
from c2 import CACHE, SR, Yield, finish, guard, load_wav  # noqa: E402
from m1_muq_embed import SNAP  # noqa: E402
from r1_rm_transforms import CONDS, plan, transform  # noqa: E402

OUT = CACHE / "muq_transforms.npz"


def per_second_db(y):
    e = (y.astype(np.float64) ** 2).mean(1)[: 30 * SR].reshape(30, SR).mean(1)
    return (10 * np.log10(np.maximum(e, 1e-18))).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=5)
    a = ap.parse_args()
    from muq import MuQMuLan
    model = MuQMuLan(json.loads((SNAP / "config.json").read_text(encoding="utf-8")))
    res = model.load_state_dict(torch.load(SNAP / "pytorch_model.bin", map_location="cpu"), strict=False)
    if res.missing_keys:
        raise RuntimeError("MuQ-MuLan checkpoint does not cover the model")
    model = model.to("cuda").eval()
    jobs = plan()[: a.limit or None]
    store = dict(np.load(OUT)) if OUT.exists() else {}
    t0, n = time.time(), 0
    with torch.no_grad():
        for fold, r in jobs:
            key = f"{r['set']}|{r['seed']}|{r['arm']}|{r['id']}"
            if f"{key}|white_snr20|lat" in store:
                continue
            guard("m3_muq")
            x = load_wav(r["path"])
            rng = np.random.default_rng(zlib.crc32(r["id"].encode()))
            wins, names = [], []
            for cond in CONDS:
                y = transform(x, cond, rng)
                store[f"{key}|{cond}|db"] = per_second_db(y)
                m = AF.resample(torch.from_numpy(np.ascontiguousarray(y.mean(1))), SR, 24000)
                wins.append(m[20 * 24000:30 * 24000]); names.append(cond)
            segs = torch.stack(wins)
            lat = torch.cat([model.mulan_module.get_audio_latents(segs[j:j + a.batch].cuda()).float().cpu()
                             for j in range(0, len(segs), a.batch)]).numpy()
            for cond, v in zip(names, lat):
                store[f"{key}|{cond}|lat"] = v.astype(np.float16)
            n += 1
            if n % 40 == 0:
                np.savez(OUT, **store)
                print(f"{n} clips, {(time.time() - t0) / n:.2f} s/clip, mem {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB", flush=True)
    np.savez(OUT, **store)
    print(f"done: {n} new clips", flush=True)
    finish(f"{n}")


if __name__ == "__main__":
    try:
        main()
    except Yield as e:
        print("YIELD:", e)
        raise SystemExit(75)
