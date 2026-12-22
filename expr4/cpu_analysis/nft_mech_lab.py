"""NFT multi-dimensional degradation, data side: lab-side CPU stages (read only on every experiment folder).

    python nft_mech_lab.py x06clips --root <EXPR4_ROOT> --out x06_clips.csv
        Clip list of the X06 best-of-N pool (D100 prompts x 32 samples x {base, ddpo_u200, nft_u200}, M3 per clip) in
        the clips.csv layout that run_features.py reads (path relative to EXPR4_ROOT, tier 1).
    python nft_mech_lab.py vae --sources sources_d100_base.csv --vae <VAE_DIR> --out vae_rt.csv [--n 12]
        ACE-Step 1.5 VAE (diffusers AutoencoderOobleck, fp32, CPU, 4 threads) round trip of the first n D100 Base
        clips (sorted by prompt_id) under identity / lp6000 / lp4000 (interventions.py).  The generation pipeline's own
        post-processing is emulated on every decoded waveform: divide by the peak when it exceeds 1 (ACE-Step
        generate_music_decode), then peak-normalise to -1 dBFS (acestep.inference normalize_audio, enable_normalization
        default True; every generated clip in the experiment has peak -1.000 dBFS).  Inputs are peak-normalised the
        same way before encoding, so input and output are compared at the same peak.
        Encoding uses the posterior mean (deterministic; the generator samples latents with the DiT, it never encodes).
        Encode and decode are tiled (50 latent frames = 2 s per tile, 16 frames of context on each side, trimmed) to
        keep the CPU memory well under the guard cap; the first clip is also decoded with a second tiling (40 / 24)
        and the maximum sample difference is printed as a tiling check.
        Rows: stage in {input, roundtrip}; for lp6000 also stage "latent_x2": decode of z_id + 2 (z_lp6000 - z_id)
        (extrapolation of the low-pass direction in latent space).
Nothing is written except --out.  No GPU (CUDA_VISIBLE_DEVICES="" in the driver).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import features as F  # noqa: E402
import interventions as I  # noqa: E402

PEAK_TARGET = 10 ** (-1.0 / 20)
VAE_CONDS = ("identity", "lp6000", "lp4000")
HOP = 1920                      # Oobleck downsampling 2 * 4 * 4 * 6 * 10 (all strides even: exact frame counts)


def tiled(fn, x, hop_in: int, hop_out: int, core: int = 50, ov: int = 16):
    """Apply fn to overlapping tiles of x along the last axis (frames of hop_in samples) and stitch the trimmed cores
    (frames of hop_out samples) of the outputs."""
    import torch
    T = x.shape[-1] // hop_in
    outs = []
    for s in range(0, T, core):
        e = min(s + core, T)
        a0, a1 = max(0, s - ov), min(T, e + ov)
        y = fn(x[..., a0 * hop_in:a1 * hop_in])
        outs.append(y[..., (s - a0) * hop_out:(e - a0) * hop_out])
    return torch.cat(outs, -1)


def peak_norm(y: np.ndarray) -> np.ndarray:
    """[N, C] -> the ACE-Step output post-processing: /peak if peak > 1, then peak-normalise to -1 dBFS."""
    y = np.asarray(y, np.float64)
    pk = float(np.max(np.abs(y)))
    if pk > 1.0:
        y = y / pk
        pk = 1.0
    return y * (PEAK_TARGET / pk) if pk > 0 else y


def cmd_x06clips(a):
    root = Path(a.root)
    src = root / "ext" / "X06_bonpool" / "per_clip.csv"
    rows = list(csv.DictReader(open(src, newline="")))
    cols = ["path", "tier", "item", "sub", "model", "prompt_id", "k", "m3"]
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        for r in rows:
            w.writerow({"path": r["path"], "tier": 1, "item": "X06_bonpool", "sub": r["model"], "model": r["model"],
                        "prompt_id": r["prompt_id"], "k": r["k"], "m3": r["m3"]})
    print(f"x06clips: {len(rows)} clips -> {a.out}")


def cmd_vae(a):
    import torch
    from diffusers import AutoencoderOobleck
    torch.set_num_threads(4)
    vdir = Path(a.vae)
    st = vdir / "diffusion_pytorch_model.safetensors"
    sha = hashlib.sha256(st.read_bytes()).hexdigest()
    pin = vdir / "diffusion_pytorch_model.safetensors.sha256.json"
    pinned = json.load(open(pin)) if pin.is_file() else {}
    vae = AutoencoderOobleck.from_pretrained(str(vdir), torch_dtype=torch.float32).eval()
    src = sorted(csv.DictReader(open(a.sources, newline="")), key=lambda r: r["prompt_id"])[: a.n]
    cols = ["prompt_id", "condition", "stage", "seconds_cpu", "latent_rms", "vae_sha256", "vae_sha_pinned"] + list(F.FEATURES)
    done = set()
    if Path(a.out).is_file():
        done = {(r["prompt_id"], r["condition"], r["stage"]) for r in csv.DictReader(open(a.out, newline=""))}
    new = not Path(a.out).is_file()
    pinned_sha = next((v for v in pinned.values() if isinstance(v, str) and len(v) == 64), "")
    enc = lambda t: vae.encode(t).latent_dist.mean  # noqa: E731
    dec = lambda t: vae.decode(t).sample  # noqa: E731
    checked = False
    with open(a.out, "a", newline="") as fo, torch.inference_mode():
        w = csv.DictWriter(fo, cols)
        if new:
            w.writeheader()

        def emit(pid, cond, stage, y, sr, secs, zr):
            w.writerow({"prompt_id": pid, "condition": cond, "stage": stage, "seconds_cpu": round(secs, 2),
                        "latent_rms": zr, "vae_sha256": sha, "vae_sha_pinned": pinned_sha, **F.features(y, sr)})
            fo.flush()

        for r in src:
            pid = r["prompt_id"]
            x, sr = F.load(r["path"])
            if sr != 48000 or x.shape[1] != 2:
                print(f"skip {pid}: sr {sr}, channels {x.shape[1]}")
                continue
            z = {}
            for cond in VAE_CONDS:
                xc = peak_norm(I.apply(x, sr, cond))
                if (pid, cond, "input") not in done:
                    emit(pid, cond, "input", xc, sr, 0.0, "")
                t0 = time.time()
                xt = torch.from_numpy(xc[: (xc.shape[0] // HOP) * HOP].T.copy()).float()[None]
                zt = tiled(enc, xt, HOP, 1)
                z[cond] = zt
                if (pid, cond, "roundtrip") not in done:
                    yt = tiled(dec, zt, 1, HOP)
                    if not checked:
                        d2 = float((yt - tiled(dec, zt, 1, HOP, core=40, ov=24)).abs().max())
                        print(f"tiling check {pid} {cond}: max |decode(50/16) - decode(40/24)| = {d2:.2e}", flush=True)
                        checked = True
                    y = yt[0].double().numpy().T
                    emit(pid, cond, "roundtrip", peak_norm(y), sr, time.time() - t0, float(zt.pow(2).mean().sqrt()))
            if (pid, "lp6000", "latent_x2") not in done:
                t0 = time.time()
                ze = z["identity"] + 2.0 * (z["lp6000"] - z["identity"])
                y = tiled(dec, ze, 1, HOP)[0].double().numpy().T
                emit(pid, "lp6000", "latent_x2", peak_norm(y), sr, time.time() - t0, float(ze.pow(2).mean().sqrt()))
            print(f"vae: {pid} done", flush=True)
    print(f"vae: {len(src)} sources -> {a.out}; vae sha256 {sha} (pinned {pinned_sha or 'n/a'})")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("x06clips")
    p.add_argument("--root", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("vae")
    p.add_argument("--sources", required=True)
    p.add_argument("--vae", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=12)
    a = ap.parse_args()
    {"x06clips": cmd_x06clips, "vae": cmd_vae}[a.cmd](a)


if __name__ == "__main__":
    main()
