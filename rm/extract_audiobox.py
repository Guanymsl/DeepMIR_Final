#!/usr/bin/env python3
"""Audiobox Aesthetics features for every MusicPrefs clip, plus a zero-shot check.

Writes <out-dir>/emb_ab_{scores,emb,pen}.npz in the format train_rm.py reads
(audio-only: no text_emb), and prints how often each zero-shot axis (CE, CU, PC, PQ)
agrees with the human pair labels.
"""
import argparse
import csv
import glob
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from audiobox_features import AB_ID, AXES, AudioboxEmbedder, audiobox_features  # noqa: E402
from extract_embeddings import iter_musicprefs  # noqa: E402

LAB = {"a_wins": 1.0, "b_wins": 0.0, "tie": 0.5}


def zero_shot(rows, idx, scores):
    ia = np.array([idx[r["audio_a"]] for r in rows])
    ib = np.array([idx[r["audio_b"]] for r in rows])
    print("== zero-shot pair accuracy on non-tie pairs (all 2515 pairs, no training)")
    for lab in ["musicality", "fidelity", "mean"]:
        if lab == "mean":
            y = np.array([(LAB[r["musicality"]] + LAB[r["fidelity"]]) / 2 for r in rows])
        else:
            y = np.array([LAB[r[lab]] for r in rows])
        m = y != 0.5
        accs = []
        for k, ax in enumerate(AXES):
            d = scores[ia, k] - scores[ib, k]
            accs.append(f"{ax}={float(((d[m] > 0) == (y[m] > 0.5)).mean()):.3f}")
        print(f"  label={lab:10s} n={int(m.sum())}  " + "  ".join(accs))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="debug: stop after this many clips")
    args = ap.parse_args()

    rows = list(csv.DictReader(open(os.path.join(args.data_dir, "human_preference.csv"), encoding="utf-8")))
    needed = {r["audio_a"] for r in rows} | {r["audio_b"] for r in rows}
    prompts = sorted({r["prompt"] for r in rows})
    shards = sorted(glob.glob(os.path.join(args.data_dir, "data", "train-*.parquet")))
    emb = AudioboxEmbedder(device="cuda", batch_windows=args.batch)

    names, systems, durs, S, EI, EP = [], [], [], [], [], []
    t0 = time.time()
    for shard, batch in iter_musicprefs(shards, args.batch):
        s, ei, ep = emb.embed([b["wav"] for b in batch], [b["sr"] for b in batch])
        S.append(s.numpy()); EI.append(ei.numpy()); EP.append(ep.numpy())
        names += [b["name"] for b in batch]
        systems += [b["system"] for b in batch]
        durs += [len(b["wav"]) / b["sr"] for b in batch]
        if shard:
            print(f"  {os.path.basename(shard)} done, {len(names)} clips, {time.time() - t0:.0f}s", flush=True)
        if args.limit and len(names) >= args.limit:
            break
    scores = np.concatenate(S).astype(np.float32)
    feats = {"scores": torch.from_numpy(scores),
             "emb_in": torch.from_numpy(np.concatenate(EI)),
             "emb_pen": torch.from_numpy(np.concatenate(EP))}
    print(f"clips={len(names)} extracted in {time.time() - t0:.0f}s; score mean/std per axis: " +
          "  ".join(f"{ax}={scores[:, k].mean():.2f}/{scores[:, k].std():.2f}" for k, ax in enumerate(AXES)),
          flush=True)
    for sysname in sorted(set(systems)):
        m = np.array(systems) == sysname
        print(f"  {sysname:18s} " + "  ".join(f"{ax}={scores[m, k].mean():.2f}" for k, ax in enumerate(AXES)))

    os.makedirs(args.out_dir, exist_ok=True)
    if args.limit:
        print("debug run (--limit): not saving")
        return 0
    missing = needed - set(names)
    if missing:
        print(f"ERROR: {len(missing)} CSV clips have no audio, e.g. {sorted(missing)[:5]}")
        return 1
    idx = {n: i for i, n in enumerate(names)}
    zero_shot(rows, idx, scores)
    for feature in ["scores", "emb", "pen"]:
        a = audiobox_features(feats["scores"], feats["emb_in"], feats["emb_pen"], feature).numpy()
        path = os.path.join(args.out_dir, f"emb_ab_{feature}.npz")
        np.savez(path, names=np.array(names), systems=np.array(systems), durations=np.array(durs),
                 audio_emb=a.astype(np.float32), prompts=np.array(prompts),
                 clap_id=np.array(AB_ID), encoder=np.array("audiobox"), feature=np.array(feature),
                 bandlimit_sr=np.array(0))
        print(f"saved {path} dim={a.shape[1]}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
