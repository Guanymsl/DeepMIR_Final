"""Per-clip spectral / loudness / envelope features (C2). numpy + scipy + soundfile only, CPU.

Every feature is computed from the WAV as stored (own sample rate, no resampling):
  mono = channel mean, float64.
  STFT: n_fft 2048, hop 512, Hann, no padding (the same frames as expr4 eval.spectral_metrics).
  centroid_hz, rolloff85_hz: mean over frames with frame RMS > -50 dBFS of the magnitude-weighted mean frequency /
      the lowest bin reaching 85 % of the cumulative magnitude (identical definition to eval.spectral_metrics, so the
      values can be checked against the per_clip.csv columns).  rolloff95_hz: same at 95 %.
  hf4k_ratio: power above 4 kHz / total power of the whole-clip rFFT (= eval hf_ratio).
  band_lt500 / band_500_2k / band_2k_6k / band_gt6k: fractions of the long-term average power spectrum (LTAS = mean
      over all STFT frames of |X|^2) in [0,500), [500,2000), [2000,6000), [6000, sr/2] Hz; they sum to 1.
  lufs: ITU-R BS.1770-4 integrated loudness of the stereo signal (bs1770.integrated_loudness; -inf if all gated,
      reported as NaN).
  peak_dbfs: max |x| over channels and samples; rms_dbfs: RMS over all channels and samples; crest_db = peak - rms.
  env_01..env_10: RMS (all channels) of consecutive 1-s frames in dBFS (frames beyond the clip length are NaN).
  env_std_db, env_slope_db_s: std and least-squares slope (dB per second) of the finite env values.
  fade2_db: 20 log10(RMS(last 2 s) / RMS(whole clip)); head2_db: the same for the first 2 s (symmetric control).
  flatness: mean over gated frames of the spectral flatness (geometric / arithmetic mean of the power spectrum).
  lt_b00..lt_b23: LTAS in dB (10 log10 of mean power) in 24 log-spaced bands between 50 Hz and 20 kHz
      (band edges BAND_EDGES); a band with no bin is NaN.
Silent clips (peak < 1e-6) get NaN spectral features and silent = 1.
"""
from __future__ import annotations

import math

import numpy as np

try:  # package import (python -m cpu_analysis...) or flat import (script dir on sys.path)
    from . import bs1770
except ImportError:  # pragma: no cover
    import bs1770

N_FFT, HOP, GATE_DBFS = 2048, 512, -50.0
BANDS = (("band_lt500", 0.0, 500.0), ("band_500_2k", 500.0, 2000.0), ("band_2k_6k", 2000.0, 6000.0),
         ("band_gt6k", 6000.0, math.inf))
N_LT = 24
BAND_EDGES = np.geomspace(50.0, 20000.0, N_LT + 1)
ENV_N = 10
FEATURES = (["sr", "channels", "seconds", "silent", "centroid_hz", "rolloff85_hz", "rolloff95_hz", "hf4k_ratio"]
            + [b[0] for b in BANDS]
            + ["lufs", "peak_dbfs", "rms_dbfs", "crest_db"]
            + [f"env_{i:02d}" for i in range(1, ENV_N + 1)]
            + ["env_std_db", "env_slope_db_s", "fade2_db", "head2_db", "flatness"]
            + [f"lt_b{i:02d}" for i in range(N_LT)])


def _db(x: float) -> float:
    return float(20 * np.log10(x)) if x > 0 else float("nan")


def frames_of(m: np.ndarray, n_fft: int = N_FFT, hop: int = HOP) -> np.ndarray:
    n = 1 + (len(m) - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n)[:, None]
    return m[idx]


def features(x: np.ndarray, sr: int) -> dict:
    """x: (n,) or (n, channels) float array at its own rate. Returns {name: float} for every name in FEATURES."""
    x = np.asarray(x, np.float64)
    if x.ndim == 1:
        x = x[:, None]
    out = {k: float("nan") for k in FEATURES}
    out.update(sr=float(sr), channels=float(x.shape[1]), seconds=float(len(x) / sr))
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    out["silent"] = float(peak < 1e-6)
    if out["silent"] or len(x) < N_FFT:
        return out
    m = x.mean(axis=1)
    fr = frames_of(m)
    win = np.hanning(N_FFT)
    spec = np.fft.rfft(fr * win[None, :], axis=1)
    mag = np.abs(spec)
    pw = mag ** 2
    f = np.fft.rfftfreq(N_FFT, 1 / sr)
    frms = np.sqrt(np.mean(fr ** 2, axis=1))
    keep = frms > 10 ** (GATE_DBFS / 20)
    if keep.any():
        mk = mag[keep]
        tot = mk.sum(1)
        ok = tot > 0
        if ok.any():
            mk, tot = mk[ok], tot[ok]
            out["centroid_hz"] = float(np.mean((mk * f[None, :]).sum(1) / tot))
            cum = np.cumsum(mk, axis=1)
            out["rolloff85_hz"] = float(np.mean(f[np.argmax(cum >= 0.85 * cum[:, -1:], axis=1)]))
            out["rolloff95_hz"] = float(np.mean(f[np.argmax(cum >= 0.95 * cum[:, -1:], axis=1)]))
            pk = pw[keep][ok]
            geo = np.exp(np.mean(np.log(np.maximum(pk, 1e-30)), axis=1))
            ari = np.maximum(np.mean(pk, axis=1), 1e-30)
            out["flatness"] = float(np.mean(geo / ari))
    full = np.abs(np.fft.rfft(m)) ** 2
    ff = np.fft.rfftfreq(len(m), 1 / sr)
    if full.sum() > 0:
        out["hf4k_ratio"] = float(full[ff > 4000.0].sum() / full.sum())
    ltas = pw.mean(axis=0)
    tot = ltas.sum()
    if tot > 0:
        for name, lo, hi in BANDS:
            out[name] = float(ltas[(f >= lo) & (f < hi)].sum() / tot)
        for i in range(N_LT):
            sel = (f >= BAND_EDGES[i]) & (f < BAND_EDGES[i + 1])
            if sel.any():
                out[f"lt_b{i:02d}"] = float(10 * np.log10(max(ltas[sel].mean(), 1e-30)))
    lufs = bs1770.integrated_loudness(x, sr)
    out["lufs"] = float(lufs) if np.isfinite(lufs) else float("nan")
    rms = float(np.sqrt(np.mean(x ** 2)))
    out["peak_dbfs"], out["rms_dbfs"] = _db(peak), _db(rms)
    out["crest_db"] = out["peak_dbfs"] - out["rms_dbfs"]
    env = []
    for i in range(ENV_N):
        seg = x[i * sr:(i + 1) * sr]
        v = _db(float(np.sqrt(np.mean(seg ** 2)))) if len(seg) >= sr // 2 else float("nan")
        out[f"env_{i + 1:02d}"] = v
        env.append(v)
    e = np.array(env)
    fin = np.isfinite(e)
    if fin.sum() >= 2:
        t = np.arange(ENV_N)[fin] + 0.5
        out["env_std_db"] = float(np.std(e[fin]))
        out["env_slope_db_s"] = float(np.polyfit(t, e[fin], 1)[0])
    n2 = 2 * sr
    if len(x) > 2 * n2 and rms > 0:
        out["fade2_db"] = _db(float(np.sqrt(np.mean(x[-n2:] ** 2))) / rms)
        out["head2_db"] = _db(float(np.sqrt(np.mean(x[:n2] ** 2))) / rms)
    return out


def load(path) -> tuple[np.ndarray, int]:
    import soundfile as sf
    x, sr = sf.read(str(path), dtype="float64", always_2d=True)
    return x, int(sr)


def features_of_file(path) -> dict:
    x, sr = load(path)
    return features(x, sr)
