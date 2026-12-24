"""C6 scoring: official Audiobox Aesthetics (CE / CU / PC / PQ) of the Base pool clips, CPU only, read-only on <EXPR4_ROOT>.

    python c6_audiobox_pool.py --root <EXPR4_ROOT> --code <dir holding ext/p3_reward.py> --out <csv> [--threads 2]

Uses the research track's own AudioboxScorer (ext/p3_reward.py: vendored official package, sha-pinned weights, mono =
channel mean at 48 kHz -> 16 kHz, fp32, autocast off), i.e. the code path of the R3 training reward, on the CPU.
One clip per forward pass.  Resumable: rows are appended and flushed; a clip already in the CSV is skipped.
Clips are visited in the order (k, prompt), so a partial file covers every prompt at the low k first.

Parity stage (first, --parity N clips, default 12): the Phase 3 calibration clips (Base clips of TRAIN prompts,
ext/P3_CAL/calibration/clips/<id>.wav) are scored on the CPU and compared with the values stored in
ext/P3_CAL/calibration.json (the production scorer); written to <out stem>_parity.json.  Reported, never used to
adjust anything.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path

COLS = ["key", "prompt_id", "k", "ce", "cu", "pc", "pq", "seconds"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--code", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--parity", type=int, default=12)
    ap.add_argument("--pylib", default=None)
    ap.add_argument("--snapshot", default=None)
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out)
    os.environ.setdefault("EXPR4_ROOT", str(root))
    import numpy as np
    import soundfile as sf
    import torch
    torch.set_num_threads(a.threads)
    sys.path.insert(0, a.code)
    from ext import p3_reward as PR                              # the research track's scorer, unmodified

    rows = [r for r in csv.DictReader(open(root / "ext/X06_bonpool/per_clip.csv", newline="")) if r["model"] == "base"]
    rows.sort(key=lambda r: (int(r["k"]), r["prompt_id"]))
    assert len(rows) == 1600 and len({(r["prompt_id"], r["k"]) for r in rows}) == 1600, len(rows)
    done = set()
    if out.is_file() and out.stat().st_size > 0:
        with open(out, newline="") as f:
            rd = csv.DictReader(f)
            assert rd.fieldnames == COLS, ("unexpected header in the existing output", rd.fieldnames)
            done = {r["key"] for r in rd}
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", newline="") as f:
            csv.DictWriter(f, COLS).writeheader()
    scorer = PR.AudioboxScorer(device="cpu", batch_windows=4, pylib=a.pylib, snapshot=a.snapshot)
    info = scorer.info()
    info.update(code_sha256=hashlib.sha256(open(Path(a.code) / "ext/p3_reward.py", "rb").read()).hexdigest(),
                threads=a.threads, torch=torch.__version__)
    (out.parent / (out.stem + "_meta.json")).write_text(json.dumps(info, indent=1))
    print("[c6] scorer", json.dumps({k: info[k] for k in ("weights_sha256", "package_version", "device")}), flush=True)

    def score_file(path):
        x, sr = sf.read(str(path), dtype="float32", always_2d=True)                      # [T, C]
        assert sr == 48000 and x.shape[1] == 2 and np.isfinite(x).all(), (str(path), sr, x.shape)
        s = scorer.score(torch.from_numpy(np.ascontiguousarray(x.T))[None], sr)          # [1, C, T]
        return {ax: float(s[ax][0]) for ax in ("ce", "cu", "pc", "pq")}

    par = out.parent / (out.stem + "_parity.json")
    if a.parity > 0 and not par.is_file():
        cal = json.loads((root / "ext/P3_CAL/calibration.json").read_text())
        ids = cal["ids"][:a.parity]
        prow = []
        for i, sid in enumerate(ids):
            got = score_file(root / "ext/P3_CAL/calibration/clips" / f"{sid}.wav")
            prow.append({"id": sid, **{f"cpu_{ax}": got[ax] for ax in got},
                         **{f"stored_{ax}": float(cal["scores"][ax][i]) for ax in got}})
        mx = {ax: max(abs(r[f"cpu_{ax}"] - r[f"stored_{ax}"]) for r in prow) for ax in ("ce", "cu", "pc", "pq")}
        par.write_text(json.dumps({"n": len(prow), "max_abs_diff": mx, "stored_from": "ext/P3_CAL/calibration.json",
                                   "ok_0p05": bool(max(mx["ce"], mx["pq"]) <= 0.05), "rows": prow}, indent=1))
        print("[c6] parity (CPU vs stored production scores) max abs diff:", json.dumps(mx), flush=True)
    n = 0
    t00 = time.time()
    with open(out, "a", newline="") as f:
        w = csv.DictWriter(f, COLS)
        for r in rows:
            key = f"{r['prompt_id']}|k{int(r['k'])}"
            if key in done:
                continue
            t0 = time.time()
            g = score_file(root / r["path"])
            w.writerow({"key": key, "prompt_id": r["prompt_id"], "k": int(r["k"]), "ce": repr(g["ce"]),
                        "cu": repr(g["cu"]), "pc": repr(g["pc"]), "pq": repr(g["pq"]),
                        "seconds": round(time.time() - t0, 3)})
            f.flush()
            n += 1
            if n % 100 == 0:
                print(f"[c6] {n + len(done)}/1600  {(time.time() - t00) / n:.2f} s/clip", flush=True)
            if a.limit and n >= a.limit:
                break
    print(f"[c6] done: {n} new, {len(done)} resumed", flush=True)


if __name__ == "__main__":
    main()
