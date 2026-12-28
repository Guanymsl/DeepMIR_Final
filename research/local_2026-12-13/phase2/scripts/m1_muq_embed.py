"""M1: MuQ-MuLan embeddings for every local development clip (cache; analysis is separate).

MuQ-MuLan embeds audio in non-overlapping 10-s clips at 24 kHz and averages the clip latents;
anything that is not a multiple of 10 s gets padded with its own beginning. To stay inside the
model's valid length we only embed real 10-s windows and combine them afterwards:
  starts {0,7,8,10,14,20} s  ->  full=[0,10,20], first18=[0,8], first24=[0,7,14],
  center10=[10], pretail=[14] (14-24 s), tail=[20] (20-30 s, the only valid window that
  contains the last 6 s).
Two loudness conditions: original, and integrated loudness normalised to -16 LUFS (clipped).
Text: one latent per caption. Output: cache/muq_audio.npz (float16 latents), cache/muq_text.npz.
Resumable: existing keys are skipped. Offline after the one-time tokenizer download.
"""
import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
import argparse
import time

import numpy as np
import torch
import torchaudio.functional as AF

from c2 import CACHE, SR, Yield, captions, finish, guard, load_wav, lufs, registry

from pathlib import Path
SNAP = Path.home() / ".cache/huggingface/hub/models--OpenMuQ--MuQ-MuLan-large/snapshots/2e01c796b71dca71b45251384c04cd7b237c9020"
STARTS = (0, 7, 8, 10, 14, 20)
OUT_A, OUT_T = CACHE / "muq_audio.npz", CACHE / "muq_text.npz"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=6)
    a = ap.parse_args()
    from muq import MuQMuLan
    import json as _j
    model = MuQMuLan(_j.loads((SNAP / "config.json").read_text(encoding="utf-8")))
    sd = torch.load(SNAP / "pytorch_model.bin", map_location="cpu")
    res = model.load_state_dict(sd, strict=False)
    print("missing", len(res.missing_keys), res.missing_keys[:3], "unexpected", len(res.unexpected_keys), res.unexpected_keys[:3], flush=True)
    if res.missing_keys:
        raise RuntimeError("MuQ-MuLan checkpoint does not cover the model")
    model = model.to("cuda").eval()
    reg = registry()
    if a.limit:
        reg = reg[:a.limit]
    cap = captions()
    store = dict(np.load(OUT_A)) if OUT_A.exists() else {}
    tstore = dict(np.load(OUT_T)) if OUT_T.exists() else {}
    with torch.no_grad():
        ids = sorted({r["id"] for r in reg} - set(tstore))
        for i in range(0, len(ids), 16):
            t = model(texts=[cap[k] for k in ids[i:i + 16]]).float().cpu().numpy()
            tstore.update({k: v.astype(np.float16) for k, v in zip(ids[i:i + 16], t)})
        np.savez(OUT_T, **tstore)
        t0, n = time.time(), 0
        for r in reg:
            key = f"{r['set']}|{r['seed']}|{r['arm']}|{r['id']}"
            if f"{key}|orig" in store:
                continue
            guard("m1_muq")
            x = load_wav(r["path"])
            L = lufs(x)
            for norm in ("orig", "lufs16"):
                y = x if norm == "orig" else np.clip(x * float(10 ** ((-16 - L) / 20)), -1, 1)
                m = AF.resample(torch.from_numpy(y.mean(1)), SR, 24000)
                segs = torch.stack([m[s * 24000:(s + 10) * 24000] for s in STARTS])
                lat = []
                for j in range(0, len(segs), a.batch):
                    lat.append(model.mulan_module.get_audio_latents(segs[j:j + a.batch].cuda()).float().cpu())
                store[f"{key}|{norm}"] = torch.cat(lat).numpy().astype(np.float16)
            store[f"{key}|lufs"] = np.array([L], np.float32)
            n += 1
            if n % 40 == 0:
                np.savez(OUT_A, **store)
                print(f"{n} clips, {(time.time() - t0) / n:.2f} s/clip, mem {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB", flush=True)
        np.savez(OUT_A, **store)
    print(f"done: {n} new clips; total keys {len(store)}", flush=True)
    finish(f"{n} clips")


if __name__ == "__main__":
    try:
        main()
    except Yield as e:
        print("YIELD:", e)
        raise SystemExit(75)
