#!/usr/bin/env python3
"""DRAGON-style CLAP chunk embeddings for every MusicPrefs clip (see dragon_features.py).

Writes <out> (.npz): chunks_train (N, 4, D), chunks_infer (N, 9, D), plus the fields
train_rm.load() expects (audio_emb = L2-normalised mean of chunks_infer).
"""
import argparse
import csv
import glob
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from clap_features import CLAP_ID  # noqa: E402
from dragon_features import N_INFER, N_TRAIN, PEAK, DragonClapEmbedder  # noqa: E402
from extract_embeddings import iter_musicprefs  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--clap", default=CLAP_ID)
    ap.add_argument("--batch", type=int, default=16, help="clips per batch (x13 CLAP windows)")
    ap.add_argument("--limit", type=int, default=0, help="debug: stop after this many clips, do not save")
    args = ap.parse_args()

    rows = list(csv.DictReader(open(os.path.join(args.data_dir, "human_preference.csv"), encoding="utf-8")))
    needed = {r["audio_a"] for r in rows} | {r["audio_b"] for r in rows}
    prompts = sorted({r["prompt"] for r in rows})
    shards = sorted(glob.glob(os.path.join(args.data_dir, "data", "train-*.parquet")))
    emb = DragonClapEmbedder(args.clap, device="cuda")

    names, systems, durs, TR, INF = [], [], [], [], []
    t0 = time.time()
    for shard, batch in iter_musicprefs(shards, args.batch):
        tr, inf = emb.embed([b["wav"] for b in batch], [b["sr"] for b in batch])
        TR.append(tr.numpy()); INF.append(inf.numpy())
        names += [b["name"] for b in batch]
        systems += [b["system"] for b in batch]
        durs += [len(b["wav"]) / b["sr"] for b in batch]
        if shard:
            print(f"  {os.path.basename(shard)} done, {len(names)} clips, {time.time() - t0:.0f}s", flush=True)
        if args.limit and len(names) >= args.limit:
            break
    chunks_train = np.concatenate(TR).astype(np.float32)
    chunks_infer = np.concatenate(INF).astype(np.float32)
    mean = chunks_infer.mean(1)
    audio_emb = mean / np.linalg.norm(mean, axis=1, keepdims=True).clip(1e-8)
    # how different are the chunks of one clip? (cosine to the clip mean; 1.0 = identical)
    cos = (chunks_infer * audio_emb[:, None]).sum(-1)
    print(f"clips={len(names)} D={chunks_infer.shape[-1]} extracted in {time.time() - t0:.0f}s; "
          f"chunk-vs-mean cosine min/median={cos.min():.3f}/{np.median(cos):.3f}", flush=True)
    # chunking checks: 4-chunk and 8-chunk grids share their first and last start (0, L-10s);
    # clips <= 10 s must give 13 identical chunks
    first = (chunks_train[:, 0] * chunks_infer[:, 0]).sum(-1).min()
    last = (chunks_train[:, -1] * chunks_infer[:, 7]).sum(-1).min()
    short = np.array(durs) <= 10.0
    all13 = np.concatenate([chunks_train, chunks_infer], 1)[short]
    same = (all13 * all13[:, :1]).sum(-1).min() if short.any() else 1.0
    ok = min(first, last, same) > 0.999
    print(f"check first-chunk cos min={first:.4f} last-chunk cos min={last:.4f} "
          f"short-clip ({int(short.sum())}) all-chunks cos min={same:.4f} -> {'PASS' if ok else 'FAIL'}", flush=True)
    if not ok:
        return 1
    if args.limit:
        print("debug run (--limit): not saving")
        return 0
    missing = needed - set(names)
    if missing:
        print(f"ERROR: {len(missing)} CSV clips have no audio, e.g. {sorted(missing)[:5]}")
        return 1
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez(args.out, names=np.array(names), systems=np.array(systems), durations=np.array(durs),
             audio_emb=audio_emb.astype(np.float32), chunks_train=chunks_train, chunks_infer=chunks_infer,
             prompts=np.array(prompts), clap_id=np.array(args.clap), encoder=np.array("clap_dragon"),
             feature=np.array(f"{N_TRAIN}train_{N_INFER}+1infer_peak{PEAK}"), bandlimit_sr=np.array(0))
    print(f"saved {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
