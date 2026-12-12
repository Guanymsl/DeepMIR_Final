#!/usr/bin/env python3
"""Embed every MusicPrefs clip (and every prompt) with CLAP once, save to .npz.

Training the reward head then needs only these cached embeddings (seconds).
"""
import argparse
import csv
import glob
import io
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from clap_features import CLAP_ID, ClapEmbedder  # noqa: E402


def iter_musicprefs(shards, batch_size):
    """Yields (shard_name_if_last_batch_of_shard_else_None, [{wav (mono), sr, name, system}])."""
    import pyarrow.parquet as pq
    import soundfile as sf

    for shard in shards:
        batches = pq.ParquetFile(shard).iter_batches(batch_size=batch_size, columns=["audio", "system"])
        pending = None
        for rb in batches:
            d = rb.to_pydict()
            items = []
            for aud, system in zip(d["audio"], d["system"]):
                x, sr = sf.read(io.BytesIO(aud["bytes"]), dtype="float32", always_2d=True)
                items.append({"wav": x.mean(axis=1), "sr": sr,
                              "name": os.path.basename(aud["path"]), "system": system})
            if pending is not None:
                yield None, pending
            pending = items
        if pending is not None:
            yield shard, pending


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True, help="local snapshot of i-need-sleep/musicprefs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--clap", default=CLAP_ID)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--bandlimit-sr", type=int, default=0,
                    help="resample every clip down to this rate first (0 = off); 16000 = lowest rate in MusicPrefs")
    args = ap.parse_args()

    csv_path = os.path.join(args.data_dir, "human_preference.csv")
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))
    needed = {r["audio_a"] for r in rows} | {r["audio_b"] for r in rows}
    prompts = sorted({r["prompt"] for r in rows})

    emb = ClapEmbedder(args.clap, device="cuda", bandlimit_sr=args.bandlimit_sr)
    shards = sorted(glob.glob(os.path.join(args.data_dir, "data", "train-*.parquet")))
    print(f"{len(shards)} shards, {len(needed)} clips referenced by {len(rows)} pairs", flush=True)

    names, systems, durs, srs_seen, vecs = [], [], [], set(), []
    t0 = time.time()
    for shard, batch in iter_musicprefs(shards, args.batch):
        wavs = [b["wav"] for b in batch]
        srs = [b["sr"] for b in batch]
        srs_seen.update(srs)
        names += [b["name"] for b in batch]
        systems += [b["system"] for b in batch]
        durs += [len(b["wav"]) / b["sr"] for b in batch]
        vecs.append(emb.embed_audio(wavs, srs).numpy())
        if shard:
            print(f"  {os.path.basename(shard)} done, {len(names)} clips, {time.time() - t0:.0f}s", flush=True)

    audio_emb = np.concatenate(vecs).astype(np.float32)
    text_emb = emb.embed_text(prompts).numpy().astype(np.float32)
    missing = needed - set(names)
    durs_a = np.array(durs)
    print(f"clips={len(names)} missing_from_csv={len(missing)} sample_rates={sorted(srs_seen)} "
          f"dur min/median/max={durs_a.min():.1f}/{np.median(durs_a):.1f}/{durs_a.max():.1f}s "
          f"emb_dim={audio_emb.shape[1]}", flush=True)
    if missing:
        print(f"ERROR: {len(missing)} CSV clips have no audio, e.g. {sorted(missing)[:5]}")
        return 1

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez(args.out, names=np.array(names), systems=np.array(systems), durations=durs_a,
             audio_emb=audio_emb, prompts=np.array(prompts), text_emb=text_emb,
             clap_id=np.array(args.clap), bandlimit_sr=np.array(args.bandlimit_sr))
    print(f"saved {args.out} in {time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
