"""MuQ-MuLan-large audio embeddings for the wave-29 diversity flag (ext/w29.muq_embeddings; W29_PILOT_PREREG.md).

Runs in the CLAP / M3 server venv (the one that has `muq`), offline (cached weights only):
    python ext/w29_muq.py --list <paths.txt> --out <emb.npy>
Each clip: channel mean, resampled to 24 kHz, first 10 s (zero-padded if shorter; MuQ-MuLan embeds 10-s clips), one
embedding per clip in list order, float32 [n, d]. No file other than --out is written.
"""
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
import argparse  # noqa: E402

import numpy as np  # noqa: E402

SR_MUQ, SECONDS, MODEL = 24000, 10.0, "OpenMuQ/MuQ-MuLan-large"


def load_24k(path: str) -> np.ndarray:
    import soundfile as sf
    import torch
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    m = torch.from_numpy(np.ascontiguousarray(x.mean(axis=1)))
    if sr != SR_MUQ:
        import torchaudio.functional as AF
        m = AF.resample(m, int(sr), SR_MUQ)
    n = int(SR_MUQ * SECONDS)
    m = m[:n]
    if m.numel() < n:
        m = torch.nn.functional.pad(m, (0, n - m.numel()))
    return m.numpy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=8)
    a = ap.parse_args()
    import torch
    from muq import MuQMuLan
    paths = [p for p in open(a.list, encoding="utf-8").read().splitlines() if p.strip()]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = MuQMuLan.from_pretrained(MODEL).to(dev).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(paths), a.batch):
            w = torch.from_numpy(np.stack([load_24k(p) for p in paths[i:i + a.batch]])).to(dev)
            out.append(model(wavs=w).float().cpu().numpy())
    emb = np.concatenate(out, axis=0).astype(np.float32)
    if emb.shape[0] != len(paths) or not np.isfinite(emb).all():
        raise SystemExit(f"bad embeddings {emb.shape}")
    tmp = a.out + ".tmp.npy"
    np.save(tmp, emb)
    os.replace(tmp, a.out)


if __name__ == "__main__":
    main()
