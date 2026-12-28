"""E2: independent text-audio alignment with MuQ-MuLan (not the RM's MERT) on existing audio.

Equal-length windows (6 s x5, 10 s x3) and full clip, on original and loudness-normalised
(-16 LUFS integrated) audio, against the matched caption and a fixed mismatched caption
(derangement within the seed set) as a scale control. Alignment != production quality; the
point is whether A6's tail/body differences show up in a model unrelated to the RM.
MuQ-MuLan embeds audio in 10-s clips (24 kHz); a 6-s window is padded to 10 s by MuQ itself by
repeating its own first 4 s, identically for every window and arm. Offline (cached weights only).
"""
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
import argparse
import json
import time

import numpy as np
import torch

from common import ARMS, RES, SR, Yield, captions, clips, guard, load_wav, lufs

OUT = RES / "e2_muq.jsonl"
W6 = [(a, a + 6) for a in range(0, 30, 6)]
W10 = [(0, 10), (10, 20), (20, 30)]


def to24k_mono(x):
    import torchaudio.functional as AF
    m = torch.from_numpy(x.mean(1))
    return AF.resample(m, SR, 24000)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    from muq import MuQMuLan
    model = MuQMuLan.from_pretrained("OpenMuQ/MuQ-MuLan-large").to(a.device).eval()
    cap = captions()
    out = __import__("pathlib").Path(a.out)
    done = set()
    if out.exists():
        done = {(r["seed"], r["arm"], r["id"]) for r in map(json.loads, out.read_text(encoding="utf-8").splitlines())}
    t0, n = time.time(), 0
    with open(out, "a", encoding="utf-8") as f, torch.no_grad():
        for seed, arms in ARMS.items():
            ids = [p.stem for p in clips(seed, "base")]
            texts = [cap[i] for i in ids]
            rng = np.random.default_rng(42)
            perm = rng.permutation(len(ids))
            while (perm == np.arange(len(ids))).any():
                perm = rng.permutation(len(ids))
            temb = model(texts=texts)
            for arm in arms:
                for p in clips(seed, arm, a.limit or None):
                    if (seed, arm, p.stem) in done:
                        continue
                    if a.device == "cuda":
                        guard("e2_muq")
                    j = ids.index(p.stem)
                    x = load_wav(p)
                    row = {"seed": seed, "arm": arm, "id": p.stem, "lufs": lufs(x)}
                    for norm in ("orig", "lufs16"):
                        y = x if norm == "orig" else x * float(10 ** ((-16 - row["lufs"]) / 20))
                        m = to24k_mono(np.clip(y, -1, 1))
                        for tag, wins in (("w6", W6), ("w10", W10), ("full", [(0, 30)])):
                            segs = torch.stack([m[int(s * 24000):int(e * 24000)] for s, e in wins]).to(a.device)
                            aemb = model(wavs=segs)
                            sim = model.calc_similarity(aemb, temb[[j, perm[j]]]).float().cpu().numpy()
                            row[f"{norm}_{tag}_match"] = [round(float(v), 5) for v in sim[:, 0]]
                            row[f"{norm}_{tag}_mismatch"] = [round(float(v), 5) for v in sim[:, 1]]
                    f.write(json.dumps(row) + "\n"); f.flush(); n += 1
                print(f"{seed} {arm}: {n} clips, {(time.time()-t0)/max(n,1):.2f}s/clip", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Yield as e:
        print("YIELD:", e)
