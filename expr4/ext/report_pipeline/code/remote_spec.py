"""Mean log-mel spectra per arm over the D100 clips (CFG 1, 50 steps, k=0) + 3 example spectrograms per arm.

Runs inside a CPU-only Slurm job (numpy only; minimal RIFF/WAV reader).  Usage: python3 remote_spec.py MANIFEST.tsv OUT.npz
MANIFEST rows: key <TAB> absolute per_clip.csv path <TAB> model filter ('*' = any) <TAB> audio root (paths in csv are
relative to it).
"""
import csv
import sys
import time

import numpy as np
import struct

N_FFT, HOP, N_MELS, FMIN, FMAX = 2048, 512, 128, 20.0, 24000.0
EX_IDX = (0, 50, 99)          # example prompts: positions in the sorted D100 id list


def hz2mel(f):
    return 2595.0 * np.log10(1.0 + np.asarray(f, np.float64) / 700.0)


def mel2hz(m):
    return 700.0 * (10.0 ** (np.asarray(m, np.float64) / 2595.0) - 1.0)


EDGES = mel2hz(np.linspace(hz2mel(FMIN), hz2mel(FMAX), N_MELS + 2))
CENTERS = EDGES[1:-1]
_FB = {}


def fbank(sr):
    if sr not in _FB:
        f = np.fft.rfftfreq(N_FFT, 1.0 / sr)
        fb = np.zeros((N_MELS, len(f)))
        for i in range(N_MELS):
            lo, c, hi = EDGES[i:i + 3]
            up = (f - lo) / (c - lo)
            dn = (hi - f) / (hi - c)
            fb[i] = np.maximum(0, np.minimum(up, dn))
        fb *= (2.0 / (EDGES[2:] - EDGES[:-2]))[:, None]          # Slaney area normalisation
        valid = EDGES[2:] <= sr / 2.0 + 1e-6
        _FB[sr] = (fb, valid)
    return _FB[sr]


def read_wav(path):
    """Minimal RIFF reader: PCM 8/16/24/32-bit and IEEE float 32/64 (incl. WAVE_FORMAT_EXTENSIBLE)."""
    with open(path, "rb") as h:
        b = h.read()
    if b[:4] != b"RIFF" or b[8:12] != b"WAVE":
        raise ValueError("not a RIFF/WAVE file")
    pos, fmt, data = 12, None, None
    while pos + 8 <= len(b):
        cid, size = b[pos:pos + 4], struct.unpack("<I", b[pos + 4:pos + 8])[0]
        body = b[pos + 8:pos + 8 + size]
        if cid == b"fmt ":
            tag, ch, sr, _, _, bits = struct.unpack("<HHIIHH", body[:16])
            if tag == 0xFFFE and len(body) >= 26:
                tag = struct.unpack("<H", body[24:26])[0]
            fmt = (tag, ch, sr, bits)
        elif cid == b"data":
            data = body
        pos += 8 + size + (size & 1)
    tag, ch, sr, bits = fmt
    if tag == 3:
        x = np.frombuffer(data, dtype="<f4" if bits == 32 else "<f8").astype(np.float32)
    elif bits == 16:
        x = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0
    elif bits == 32:
        x = np.frombuffer(data, dtype="<i4").astype(np.float32) / 2147483648.0
    elif bits == 24:
        u = np.frombuffer(data, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        v = u[:, 0] | (u[:, 1] << 8) | (u[:, 2] << 16)
        x = (np.where(v >= 1 << 23, v - (1 << 24), v)).astype(np.float32) / 8388608.0
    elif bits == 8:
        x = (np.frombuffer(data, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"unsupported wav format {fmt}")
    n = len(x) // ch * ch
    return int(sr), x[:n].reshape(-1, ch)


def load(path):
    sr, x = read_wav(path)
    return sr, x.mean(axis=1)


def logmel(x, sr):
    if len(x) < N_FFT:
        x = np.pad(x, (0, N_FFT - len(x)))
    n = 1 + (len(x) - N_FFT) // HOP
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(n)[:, None]
    frames = x[idx] * np.hanning(N_FFT)[None, :]
    p = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    fb, valid = fbank(sr)
    m = 10.0 * np.log10(p @ fb.T + 1e-10)                      # [frames, mels] in dB
    m[:, ~valid] = np.nan
    return m


def rows_for(pc, model):
    with open(pc, newline="", encoding="utf-8-sig") as h:
        rows = list(csv.DictReader(h))
    out = []
    for r in rows:
        if model != "*" and r["model"] != model:
            continue
        if str(r.get("cfg_scale", "")).strip() not in ("", "None"):
            if float(r["cfg_scale"]) != 1.0 or int(r["steps"]) != 50:
                continue
        if int(r.get("k", 0) or 0) != 0:
            continue
        out.append(r)
    return sorted(out, key=lambda r: r["prompt_id"])


def main():
    man = [ln.rstrip("\n").split("\t") for ln in open(sys.argv[1], encoding="utf-8") if ln.strip()]
    keys, means, per, srs, ex, ids_all, nclip = [], [], [], [], [], [], []
    t0 = time.time()
    for key, pc, model, root in man:
        try:
            rows = rows_for(pc, model)
        except Exception as e:                                # missing csv etc.: skip this arm
            print("SKIP", key, repr(e), flush=True)
            continue
        if len(rows) != 100:
            print("SKIP", key, "n_rows", len(rows), flush=True)
            continue
        clip_means, exs, sr0 = [], [], None
        ok = True
        for i, r in enumerate(rows):
            try:
                sr, x = load(root.rstrip("/") + "/" + r["path"])
            except Exception as e:
                print("SKIP", key, "wav", r["path"], repr(e), flush=True)
                ok = False
                break
            sr0 = sr0 or sr
            m = logmel(x, sr)
            clip_means.append(np.nanmean(m, axis=0) if np.isfinite(m).any() else np.full(N_MELS, np.nan))
            if i in EX_IDX:
                t = m[::2].T                                    # [mels, frames/2]
                exs.append(t)
        if not ok:
            continue
        T = min(e.shape[1] for e in exs)
        keys.append(key)
        per.append(np.stack(clip_means))
        means.append(np.nanmean(np.stack(clip_means), axis=0))
        srs.append(sr0)
        ex.append(np.stack([e[:, :T] for e in exs]))
        ids_all.append([r["prompt_id"] for r in rows])
        nclip.append(len(rows))
        print("OK", key, sr0, "%.0fs" % (time.time() - t0), flush=True)
    T = min(e.shape[2] for e in ex) if ex else 0
    np.savez_compressed(sys.argv[2], keys=np.array(keys), sr=np.array(srs), mel_hz=CENTERS,
                        mean_logmel=np.array(means, dtype=np.float32), per_clip_logmel=np.array(per, dtype=np.float32),
                        ex_spec=np.array([e[:, :, :T] for e in ex], dtype=np.float16),
                        ex_ids=np.array([[ids[i] for i in EX_IDX] for ids in ids_all]),
                        n_clips=np.array(nclip), hop=HOP, n_fft=N_FFT)
    print("DONE", len(keys), "arms", "%.0fs" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
