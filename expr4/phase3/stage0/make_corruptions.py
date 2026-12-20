"""Stage 0 step 2: deterministic corruptions of every clean clip of one source (CPU, no model).

All operations act on the 48 kHz stereo clip in float64 and are written as float32 WAV (no clipping, no gain staging):
  lpf{8,6,4}k_lm  ext.probe.fft_filter (zero-phase rFFT low-pass, 100 Hz raised-cosine transition centred on fc), then
                  gain so the BS.1770 integrated loudness (ext.matched_filter_probe.integrated_mono_loudness: K-weighted
                  channel mean, 400 ms / 100 ms blocks, absolute + relative gating) equals the clean clip's; up to 3
                  correction passes until |gap| < 0.01 LU (the matched_filter_probe.controls rule, any fc)
  lpf4k_raw       the same 4 kHz low-pass without level compensation (identical to X05 'lp4000' / 'lp4k_raw')
  noise_snr{20,10} x + n, n white Gaussian per channel, var(n) = mean(x^2) / 10^(SNR/10) (power over the whole clip,
                  both channels, as ext.probe 'snr<S>'); numpy default_rng(seed_of('noise', 'snr<S>', prompt_id)), so
                  every source of one prompt gets the same noise realisation
  mp3_{64,32}k    libsndfile (LAME encoder / mpg123 decoder via python-soundfile) MPEG-1 Layer III CBR at 48 kHz stereo,
                  compression_level 0.8889 / 0.99; the bitrate is verified from the frame headers of every file. The
                  decoded signal is re-aligned to the clean clip by the integer lag that maximises the cross-correlation
                  of the channel means (|lag| <= 4096), then cropped / zero-padded to 480000 samples (lag recorded).

  python make_corruptions.py --source B0
"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s0common as S  # noqa: E402

FIELDS = ["clip_id", "source", "variant", "prompt_id", "k", "path", "sha256", "clean_sha256", "peak", "rms",
          "loudness_lufs", "clean_loudness_lufs", "loudness_gap_lu", "gain_db", "noise_seed", "mp3_kbps_header",
          "mp3_bytes", "mp3_lag_samples", "mp3_decoded_samples"]
MP3_BITRATES = {1: 32, 2: 40, 3: 48, 4: 56, 5: 64, 6: 80, 7: 96, 8: 112, 9: 128, 10: 160, 11: 192, 12: 224, 13: 256,
                14: 320}
MAX_LAG = 4096


def mp3_header_kbps(path) -> int:
    """Most common bitrate over the MPEG-1 Layer III audio frame headers (walks the frame chain)."""
    b = Path(path).read_bytes()
    i = 0
    if b[:3] == b"ID3":
        i = 10 + ((b[6] << 21) | (b[7] << 14) | (b[8] << 7) | b[9])
    rates = []
    while i < len(b) - 4:
        if b[i] == 0xFF and (b[i + 1] & 0xFE) == 0xFA:        # MPEG-1, Layer III
            bri, sri, pad = (b[i + 2] >> 4) & 15, (b[i + 2] >> 2) & 3, (b[i + 2] >> 1) & 1
            kb, sr = MP3_BITRATES.get(bri), {0: 44100, 1: 48000, 2: 32000}.get(sri)
            if kb and sr:
                rates.append(kb)
                i += 144 * kb * 1000 // sr + pad
                continue
        i += 1
    if not rates:
        raise RuntimeError(f"no MPEG-1 Layer III frames in {path}")
    return Counter(rates[1:] or rates).most_common(1)[0][0]   # first frame may be the Xing / LAME info frame


def best_lag(ref: np.ndarray, y: np.ndarray) -> int:
    """Integer lag L (|L| <= MAX_LAG) maximising sum_n ref[n] y[n + L] (channel means)."""
    a, b = ref.mean(axis=0), y.mean(axis=0)
    n = 1 << int(np.ceil(np.log2(len(a) + len(b))))
    c = np.fft.irfft(np.conj(np.fft.rfft(a, n)) * np.fft.rfft(b, n), n)
    lags = np.r_[np.arange(0, MAX_LAG + 1), np.arange(-MAX_LAG, 0)]
    vals = np.r_[c[:MAX_LAG + 1], c[-MAX_LAG:]]
    return int(lags[int(np.argmax(vals))])


def mp3_roundtrip(x: np.ndarray, kbps: int, tmpdir: Path):
    import soundfile as sf
    p = tmpdir / f"rt_{os.getpid()}_{kbps}.mp3"
    sf.write(str(p), np.ascontiguousarray(x.T.astype(np.float32)), S.RATE, format="MP3", subtype="MPEG_LAYER_III",
             bitrate_mode="CONSTANT", compression_level=S.MP3_COMPRESSION[kbps])
    hk = mp3_header_kbps(p)
    if hk != kbps:
        raise RuntimeError(f"MP3 header bitrate {hk} != {kbps}")
    nbytes = p.stat().st_size
    y, sr = sf.read(str(p), dtype="float64", always_2d=True)
    p.unlink()
    if sr != S.RATE:
        raise RuntimeError(f"decoded rate {sr}")
    y = y.T
    lag = best_lag(x, y)
    z = np.zeros_like(x)
    src = y[:, max(lag, 0):]
    if lag < 0:
        src = np.concatenate([np.zeros((y.shape[0], -lag)), y], axis=1)
    m = min(src.shape[1], x.shape[1])
    z[:, :m] = src[:, :m]
    return z, dict(mp3_kbps_header=hk, mp3_bytes=nbytes, mp3_lag_samples=lag, mp3_decoded_samples=y.shape[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, choices=S.SOURCE_KEYS)
    a = ap.parse_args()
    S.add_expr4_path()
    from ext.probe import fft_filter                                  # reviewed, read-only expr4 code
    from ext.matched_filter_probe import integrated_mono_loudness, canonical
    import soundfile as sf
    clean = [r for r in S.read_csv(S.WORK / "manifests" / "sources.csv") if r["source"] == a.source]
    out_rows = []
    tmp = Path(tempfile.mkdtemp(prefix="p3s0_mp3_", dir=str(S.WORK / "tmp")))
    S.log(f"{a.source}: {len(clean)} clean clips; soundfile {sf.__version__} libsndfile {sf.__libsndfile_version__}")
    for j, r in enumerate(clean):
        if S.sha256_file(r["path"]) != r["sha256"]:
            raise RuntimeError(f"clean sha changed: {r['path']}")
        x = canonical(*S.load_wave(r["path"]))                       # float64 [2, 480000], 48 kHz, finite
        target = integrated_mono_loudness(x)
        pid = r["prompt_id"]
        outs = {}
        for fc, name in ((8000, "lpf8k_lm"), (6000, "lpf6k_lm"), (4000, "lpf4k_lm")):
            low = fft_filter(x, S.RATE, fc, "lp")
            y = low * 10 ** ((target - integrated_mono_loudness(low)) / 20)
            for _ in range(3):
                gap = target - integrated_mono_loudness(y)
                if abs(gap) < 0.01:
                    break
                y = y * 10 ** (gap / 20)
            g = 20 * np.log10(np.sqrt(np.mean(y ** 2)) / max(np.sqrt(np.mean(low ** 2)), 1e-12))
            outs[name] = (y, dict(gain_db=g))
            if fc == 4000:
                outs["lpf4k_raw"] = (low, dict(gain_db=0.0))
        for snr in (20, 10):
            seed = S.seed_of("noise", f"snr{snr}", pid)
            rng = np.random.default_rng(seed)
            p = float(np.mean(x ** 2))
            outs[f"noise_snr{snr}"] = (x + rng.standard_normal(x.shape) * np.sqrt(p / 10 ** (snr / 10)),
                                       dict(noise_seed=seed))
        for kbps in (64, 32):
            z, meta = mp3_roundtrip(x, kbps, tmp)
            outs[f"mp3_{kbps}k"] = (z, meta)
        for name in S.CORRUPTIONS:
            y, meta = outs[name]
            if not np.isfinite(y).all():
                raise RuntimeError(f"nonfinite {name} {pid}")
            path = S.WORK / "audio" / a.source / name / f"{pid}.wav"
            sha = S.write_wave(path, y)
            yl = integrated_mono_loudness(y)
            out_rows.append(dict(clip_id=f"{a.source}|{name}|{pid}", source=a.source, variant=name, prompt_id=pid,
                                 k=r["k"], path=str(path), sha256=sha, clean_sha256=r["sha256"],
                                 peak=float(np.abs(y).max()), rms=float(np.sqrt(np.mean(y ** 2))), loudness_lufs=yl,
                                 clean_loudness_lufs=target, loudness_gap_lu=yl - target, **meta))
        if (j + 1) % 10 == 0:
            S.log(f"{a.source}: {j + 1}/{len(clean)}")
    S.write_csv(S.WORK / "manifests" / f"corrupt_{a.source}.csv", out_rows, FIELDS)
    lm = [abs(float(r["loudness_gap_lu"])) for r in out_rows if r["variant"].endswith("_lm")]
    lags = Counter((r["variant"], r["mp3_lag_samples"]) for r in out_rows if r["variant"].startswith("mp3"))
    S.log(f"{a.source}: wrote {len(out_rows)} clips; max |loudness gap| LPF-matched {max(lm):.4f} LU; mp3 lags {dict(lags)}")
    try:
        tmp.rmdir()
    except OSError:
        pass


if __name__ == "__main__":
    main()
