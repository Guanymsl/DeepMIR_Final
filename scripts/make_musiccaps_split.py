#!/usr/bin/env python3
"""MusicCaps prompt split following Rubric-Based Optimization (arXiv 2610.03589v2 §3.3.1):
all 5,521 captions, split once into 4,416 train / 552 val / 553 test, shared by every experiment.

The paper does not release its split, so we reproduce the sizes with a fixed seed
(rows sorted by ytid, then numpy default_rng(seed).permutation). One caption per ytid,
so there is no clip leakage across splits. MusicPrefs prompts do not overlap MusicCaps
captions (checked 2026-11-28: 0 exact matches out of 120).
"""
import argparse
import csv
import json

import numpy as np

SIZES = (4416, 552, 553)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rows = sorted(csv.DictReader(open(args.csv, encoding="utf-8")), key=lambda r: r["ytid"])
    assert len(rows) == sum(SIZES), len(rows)
    perm = np.random.default_rng(args.seed).permutation(len(rows))
    cut = np.cumsum(SIZES)[:-1]
    out = {"source": "google/MusicCaps musiccaps-public.csv", "seed": args.seed,
           "recipe": "Rubric-Based 2610.03589v2 sizes 4416/552/553; sorted by ytid, default_rng(seed).permutation"}
    for name, idx in zip(("train", "val", "test"), np.split(perm, cut)):
        out[name] = [{"ytid": rows[i]["ytid"], "caption": rows[i]["caption"].strip()} for i in sorted(idx)]
    json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    print({k: len(out[k]) for k in ("train", "val", "test")}, "->", args.out)


if __name__ == "__main__":
    main()
