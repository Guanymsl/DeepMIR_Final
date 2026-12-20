"""Stage 0: Audiobox Aesthetics CE / CU / PC / PQ per clip (official model, official windowing), resumable, sharded.

Model: facebook/audiobox-aesthetics safetensors (HF snapshot; sha256 pinned below), package code = vendored
audiobox_aesthetics 0.0.4 (unmodified copy) + the reviewed embedder vendor_rm/audiobox_features.py, which does exactly
what the official AesPredictor does: mono, torchaudio resample to 16 kHz, official make_inference_batch with 10 s
windows / 10 s hop, length-weighted window average, Normalize.inverse to the 1-10 scale. Here mono = channel mean of
the 48 kHz stereo clip (resampling is linear, so mean-then-resample equals resample-then-mean up to rounding).
Only CE and PQ enter Stage 0 rewards; CU and PC are stored for completeness, never used.

  python score_audiobox.py --device cpu --threads 2 --shard 0 --nshards 2 --tag main [--sources B0] [--variants ...]
  python score_audiobox.py --device cuda --clip-list local_list.csv --tag parity   (local parity run)
Env: P3S0_AB_PYLIB (dir with audiobox_aesthetics/ and vendor_rm/), P3S0_AB_SNAPSHOT (dir with model.safetensors)
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s0common as S  # noqa: E402

JOB = os.environ.get("SLURM_JOB_ID", "local")

AB_SHA256 = "a5a3c2412649cc2384ec525ffd5180ce6c4778f43bed6108e0a1303de04d014e"
FIELDS = ["clip_id", "sha256", "ce", "cu", "pc", "pq", "device", "device_name", "torch", "threads", "seconds"]


def build(device: str, batch_windows: int = 4):
    pylib = Path(os.environ["P3S0_AB_PYLIB"])
    sys.path[:0] = [str(pylib), str(pylib / "vendor_rm")]
    try:
        import rich  # noqa: F401
    except ImportError:          # the vendored utils.py imports tqdm.rich only for a progress bar
        import types
        import tqdm.std
        sys.modules["tqdm.rich"] = types.SimpleNamespace(tqdm=tqdm.std.tqdm)
    import audiobox_features as ab
    snap = Path(os.environ["P3S0_AB_SNAPSHOT"])
    if S.sha256_file(snap / "model.safetensors") != AB_SHA256:
        raise RuntimeError("audiobox weights sha256 differs from the pin")
    ab.AB_ID = str(snap)
    return ab.AudioboxEmbedder(device=device, batch_windows=batch_windows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--sources", nargs="*")
    ap.add_argument("--variants", nargs="*")
    ap.add_argument("--bon", action="store_true")
    ap.add_argument("--clip-list")
    ap.add_argument("--out-dir")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--budget-min", type=float, default=0, help="stop cleanly after this many minutes (0 = none)")
    ap.add_argument("--no-claims", action="store_true")
    ap.add_argument("--no-tf32", action="store_true", help="CUDA: disable TF32 in cuDNN convolutions and matmuls")
    a = ap.parse_args()
    import torch
    torch.set_num_threads(a.threads)
    if a.no_tf32:
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    clips = S.clip_table(a.sources, a.variants, a.bon, a.clip_list)[a.shard::a.nshards]
    out_dir = Path(a.out_dir) if a.out_dir else S.WORK / "scores"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"ab_{a.device}_{a.tag}_s{a.shard}j{JOB}.csv"
    done = S.done_ids(out)
    todo = [c for c in clips if (c["clip_id"], c["sha256"]) not in done][:a.limit]
    logf = out_dir / f"ab_{a.device}_{a.tag}_s{a.shard}j{JOB}.log"
    S.log(f"audiobox {a.device}: {len(todo)} to do of {len(clips)} (python {sys.version.split()[0]}, torch "
          f"{torch.__version__})", logf)
    if not todo:
        return
    emb = build(a.device)
    dname = torch.cuda.get_device_name(0) if a.device.startswith("cuda") else "cpu"
    if a.device.startswith("cuda"):
        dname += f" (cudnn_tf32={torch.backends.cudnn.allow_tf32}, matmul_tf32={torch.backends.cuda.matmul.allow_tf32})"
    t0 = time.time()
    n_done = 0
    for i, c in enumerate(todo):
        if a.budget_min and time.time() - t0 > a.budget_min * 60:
            S.log(f"audiobox {a.device}: budget reached after {n_done} clips", logf)
            break
        if not a.no_claims and not a.clip_list and not S.claim(f"ab_{a.device}_{a.tag}", c["clip_id"], c["sha256"]):
            continue
        t1 = time.time()
        if S.sha256_file(c["path"]) != c["sha256"]:
            raise RuntimeError(f"sha mismatch {c['path']}")
        x, sr = S.load_wave(c["path"])
        s, _, _ = emb.embed([x.mean(0)], sr)
        v = [float(t) for t in s[0].numpy().astype(np.float64)]
        if not np.isfinite(v).all():
            raise FloatingPointError(f"nonfinite audiobox score {c['clip_id']}: {v}")
        S.append_csv(out, dict(clip_id=c["clip_id"], sha256=c["sha256"], ce=v[0], cu=v[1], pc=v[2], pq=v[3],
                               device=a.device, device_name=dname, torch=torch.__version__, threads=a.threads,
                               seconds=round(time.time() - t1, 3)), FIELDS)
        n_done += 1
        if n_done % 50 == 0 or n_done == 3:
            S.log(f"audiobox {a.device}: {n_done} scored (pos {i + 1}/{len(todo)}, {(time.time() - t0) / n_done:.2f} "
                  f"s/clip, maxrss {S.rss_gb():.2f} GB)", logf)
    S.log(f"audiobox {a.device}: scored {n_done} in {time.time() - t0:.0f} s, maxrss {S.rss_gb():.2f} GB", logf)


if __name__ == "__main__":
    main()
