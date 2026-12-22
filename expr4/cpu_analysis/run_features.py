"""Compute features.py features once per unique WAV path of clips.csv (resumable, throttled reads).

    python run_features.py --root <EXPR4_ROOT> --clips clips.csv --out features.csv --workers 3 --tier 1 [--max-rate 20]

Rows already in features.csv (same path, size and mtime) are skipped, so a stopped run resumes.  Reads are capped at
--max-rate files per second over all workers (about 77 MB/s for 10-s 48 kHz stereo float32) to stay gentle on the
shared NAS.  Failures are written with error text instead of features.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import features as F  # noqa: E402

COLS = ["path", "size", "mtime", "error"] + list(F.FEATURES)


def work(args):
    root, rel, min_period = args
    t0 = time.time()
    p = os.path.join(root, rel)
    try:
        st = os.stat(p)
        f = F.features_of_file(p)
        out = {"path": rel, "size": st.st_size, "mtime": int(st.st_mtime), "error": "", **f}
    except Exception as e:  # noqa: BLE001
        out = {"path": rel, "size": "", "mtime": "", "error": repr(e)[:200]}
    rest = min_period - (time.time() - t0)          # per-worker throttle: workers x (1 / min_period) <= max-rate
    if rest > 0:
        time.sleep(rest)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--clips", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--tier", type=int, default=1)
    ap.add_argument("--max-rate", type=float, default=20.0)
    a = ap.parse_args()
    want = []
    seen = set()
    with open(a.clips, newline="") as f:
        for r in csv.DictReader(f):
            if int(r["tier"]) <= a.tier and r["path"] not in seen:
                seen.add(r["path"])
                want.append(r["path"])
    done = set()
    if Path(a.out).is_file():
        with open(a.out, newline="") as f:
            for r in csv.DictReader(f):
                if not r["error"]:
                    done.add(r["path"])
    todo = [p for p in want if p not in done]
    print(f"[features] {len(want)} paths (tier <= {a.tier}), {len(done)} done, {len(todo)} to do", flush=True)
    new = not Path(a.out).is_file()
    t0 = time.time()
    n = 0
    with open(a.out, "a", newline="") as fo, Pool(a.workers) as pool:
        w = csv.DictWriter(fo, COLS)
        if new:
            w.writeheader()
        period = a.workers / a.max_rate
        for row in pool.imap(work, ((a.root, p, period) for p in todo), chunksize=4):
            w.writerow(row)
            n += 1
            if n % 500 == 0:
                fo.flush()
                print(f"[features] {n}/{len(todo)} in {time.time() - t0:.0f}s", flush=True)
    print(f"[features] finished {n} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
