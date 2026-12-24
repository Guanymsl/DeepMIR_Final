"""C4: where does M3's exploitable preference come from?  One embedding pass, every reward head.

M0-M3 of the Robust_RM repository (commit 087c9469) are the same TuneJury MLP head (2048 -> 1 over frozen CLAP audio 512 |
MERT 1024 | CLAP text 512), all fine-tuned from the official TuneJury checkpoint on the same 308 Music Arena pairs
(lr 1e-5, 300 updates, L2-SP 0.01); they differ only in the robustness terms (study/final_configuration.json):
    M0  alpha 0, beta 0   preference loss only
    M1  alpha 1, beta 0   + degradation term   (clean > corrupted)
    M2  alpha 0, beta 1   + monotonicity term  (more severe corruption -> lower)
    M3  alpha 1, beta 1   both                 (the reward of every Expr4 training run)
Training corruptions ("seen" families, robust_rm/config.py SEEN): white noise, clipping, dropout, low-pass.
The official TuneJury checkpoint is scored too when <ROBUST_RM_REPO>/checkpoints/tunejury.pt exists (not downloaded here).

This script scores existing clips (optionally after a registered offline intervention) through the reviewed M3 adapter
(research/study10s/rm/reward_adapter.py, exactly the production preprocessing and encoders), captures the 2048-d input of
the head, and applies every head to that same vector.  The M3 head recomputed here must equal the adapter's own score.
The 2048-d vectors are stored (float32, row order of the CSV), so a further head costs no new encoding.

    python c4_multihead.py --ca <deployed expr4/cpu_analysis> --sources SRC.csv --out OUT.csv --feat OUT.f32 \
        [--conditions identity,lp6000,...] [--threads 2] [--limit N]
SRC.csv: key, prompt_id, path (absolute), caption, [ref_m3].  OUT.csv: one row per (key, condition); resumable.
Extra conditions defined here (not in interventions.py): wn<snr> = additive white noise at <snr> dB SNR, the Robust_RM
training corruption (robust_rm/audio.py noise_at: per-sample standard normal, scaled to the requested SNR), seeded per
clip key.

Run with the M3 venv python and TEAM_RM_TRANSPORT=inprocess, ROBUST_RM_REPO, EXPR4_RM_ADAPTER_DIR set (see c4_run.sh).
CPU only.  Reads audio and checkpoints; writes OUT.csv / OUT.f32 only (text vectors of unseen captions would be cached
by the Robust_RM encoder itself, as in every production call; the D100 captions used here are already cached).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import os
import sys
import time
from pathlib import Path

import numpy as np

DIM = 2048


def white_noise(x: np.ndarray, snr_db: float, key: str) -> np.ndarray:
    seed = int(hashlib.sha256(f"c4|wn|{key}".encode()).hexdigest()[:8], 16)
    n = np.random.default_rng(seed).standard_normal(x.shape)
    px, pn = float(np.mean(x ** 2)), float(np.mean(n ** 2))
    return x + n * np.sqrt(px / (pn * 10 ** (snr_db / 10)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ca", required=True)
    ap.add_argument("--sources", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--feat", required=True)
    ap.add_argument("--conditions", default="identity")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    sys.path.insert(0, a.ca)
    import interventions as I  # noqa: E402
    import score_rm as SR  # noqa: E402
    import soundfile as sf
    import torch
    torch.set_num_threads(a.threads)
    conds = [c for c in a.conditions.split(",") if c]
    bad = [c for c in conds if c not in I.CONDITIONS and not (c.startswith("wn") and c[2:].isdigit())]
    if bad:
        raise SystemExit(f"unregistered conditions {bad}")
    with open(a.sources, newline="") as f:
        src = list(csv.DictReader(f))
    if a.limit:
        src = src[:a.limit]
    t0 = time.time()
    scorer = SR.M3("cpu")
    repo = Path(os.environ["ROBUST_RM_REPO"])
    from robust_rm.models.tunejury import load_head
    heads = {n.lower(): load_head("cpu", repo / f"study/checkpoints/{n}_best.pt") for n in ("M0", "M1", "M2", "M3")}
    if (repo / "checkpoints/tunejury.pt").is_file():
        heads["tunejury"] = load_head("cpu", repo / "checkpoints/tunejury.pt")
    cols = ["key", "prompt_id", "condition", "m3_adapter"] + list(heads) + ["clap_cos", "ref_m3", "seconds", "peak",
                                                                            "clip_frac"]
    print(f"[c4] load {time.time() - t0:.1f}s; heads {list(heads)}; {len(src)} sources x {len(conds)} conditions",
          flush=True)
    out, feat = Path(a.out), Path(a.feat)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if not out.is_file() and feat.is_file():          # vectors without their table: start again
        feat.unlink()
    if out.is_file():
        with open(out, newline="") as f:
            rows = list(csv.DictReader(f))
        nfeat = feat.stat().st_size // (DIM * 4) if feat.is_file() else 0
        keep = min(len(rows), nfeat)
        if keep != len(rows) or (feat.is_file() and feat.stat().st_size != keep * DIM * 4):   # torn last write
            with open(out, "w", newline="") as f:
                w = csv.DictWriter(f, cols)
                w.writeheader()
                w.writerows(rows[:keep])
            with open(feat, "ab") as f:
                f.truncate(keep * DIM * 4)
            rows = rows[:keep]
        done = {(r["key"], r["condition"]) for r in rows}
    new = not out.is_file()
    worst = 0.0
    with open(out, "a", newline="") as fo, open(feat, "ab") as ff:
        w = csv.DictWriter(fo, cols)
        if new:
            w.writeheader()
        for i, r in enumerate(src):
            todo = [c for c in conds if (r["key"], c) not in done]
            if not todo:
                continue
            x, sr = sf.read(r["path"], dtype="float64", always_2d=True)
            for c in todo:
                y = white_noise(x, float(c[2:]), r["key"]) if c.startswith("wn") else I.apply(x, sr, c)
                t1 = time.time()
                sc = scorer.score(y, sr, r["caption"])
                aud = np.asarray(scorer.cap["audio"], np.float32).reshape(-1)
                t = scorer.cap["text"]
                tv = np.asarray(t[r["caption"]] if isinstance(t, dict) else t[0], np.float32).reshape(-1)
                v = np.concatenate((aud, tv)).astype(np.float32)
                if v.shape != (DIM,):
                    raise RuntimeError(f"head input has shape {v.shape}")
                with torch.inference_mode():
                    hs = {n: float(h(torch.from_numpy(v)[None]).float().reshape(-1)[0]) for n, h in heads.items()}
                worst = max(worst, abs(hs["m3"] - sc["m3"]))
                if abs(hs["m3"] - sc["m3"]) > 1e-4:
                    raise RuntimeError(f"M3 head recomputed {hs['m3']} != adapter {sc['m3']} ({r['key']}, {c})")
                ff.write(v.tobytes())
                ff.flush()
                w.writerow({"key": r["key"], "prompt_id": r["prompt_id"], "condition": c, "m3_adapter": sc["m3"], **hs,
                            "clap_cos": sc["clap_cos"], "ref_m3": r.get("ref_m3", ""),
                            "seconds": round(time.time() - t1, 3), "peak": float(np.abs(y).max()),
                            "clip_frac": float(np.mean(np.abs(y) > 1.0))})
                fo.flush()
            if (i + 1) % 25 == 0:
                print(f"[c4] {i + 1}/{len(src)} sources, {time.time() - t0:.0f}s, max |M3 head - adapter| {worst:.2e}",
                      flush=True)
    print(f"[c4] done in {time.time() - t0:.1f}s; max |M3 head - adapter| {worst:.2e}", flush=True)


if __name__ == "__main__":
    main()
