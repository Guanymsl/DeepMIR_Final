"""Guard metrics for reward-hacking detection: simple, deterministic signal statistics (pure numpy).

Input: waveform [C, T] or [T] (float, nominally in [-1, 1]) and its sample rate. Each function returns one float.

  repetition_score(x, sr)    Loop detector. Mono mix -> 40-ms Hann frames, 20-ms hop -> power in 40 log-spaced
                             bands (60 Hz - 16 kHz) -> log10 -> each band z-scored over the active frames
                             (frame RMS >= 1e-3, the eval_extension_signal "silent" threshold) -> unit-norm frame
                             vectors. score = max over lags 0.25-4 s of the mean cosine similarity between active
                             frames t and t+lag (a lag needs >= 25 % of its frame pairs active). Exact loop -> 1.0,
                             independent noise -> ~0. NaN when fewer than 2 frames are active (e.g. silence).
  noise_floor_snr_db(x, sr)  Minimum-statistics noise-floor / SNR estimate. Mono, Hann 2048 / hop 1024 power
                             spectrogram, bins 50 Hz - 16 kHz (16 kHz cap: independent of the mp3 low-pass band).
                             floor(f) = 10th percentile over frames / (-ln 0.9) (bias correction for exponentially
                             distributed periodogram bins of Gaussian noise). SNR = 10 log10(sum_f mean_t P /
                             sum_f floor), clipped to [-20, 100] dB. White noise alone -> ~0 dB; lower = noisier.
  cut_drop_db(x, sr)         Truncation / hard-cut detector. 50-ms frame RMS level (dBFS, floored at -100 dBFS);
                             score = largest level drop between consecutive frames (>= 0). A hard cut to digital
                             silence gives ~70-80 dB, a linear fade-out a few dB.
  bandwidth_hz(x, sr)        Band-limit detector. Long-term power spectrum of the active frames (Hann 2048 / hop
                             1024); highest frequency >= 50 Hz whose power is within 60 dB of the spectral peak.
                             NaN when no frame is active.

These are screening statistics, not quality scores: natural music can be repetitive, quiet, stationary or dull, so
use them as flags (distribution shift vs. the base model) rather than as rewards.
"""
from __future__ import annotations

import numpy as np

EPS = 1e-12
SILENT = 1e-3          # frame RMS threshold (-60 dBFS), same as TemporalDiffusionNFT/scripts/eval_extension_signal
FLOOR_DB = -100.0
GUARD_KEYS = ("g_repetition", "g_noise_snr_db", "g_cut_drop_db", "g_bandwidth_hz")


def _mono(x) -> np.ndarray:
    x = np.asarray(x, np.float64)
    return x if x.ndim == 1 else x.mean(0)


def _frames(m: np.ndarray, n_fft: int, hop: int):
    if m.size < n_fft:
        m = np.pad(m, (0, n_fft - m.size))
    count = 1 + (m.size - n_fft) // hop
    idx = np.arange(n_fft)[None] + hop * np.arange(count)[:, None]
    fr = m[idx]
    power = np.square(np.abs(np.fft.rfft(fr * np.hanning(n_fft)[None], axis=1)))
    rms = np.sqrt(np.square(fr).mean(1))
    return power, rms


def repetition_score(x, sr: int, hop_s: float = .02, win_s: float = .04, n_bands: int = 40, fmin: float = 60.,
                     fmax: float = 16000., lag_min_s: float = .25, lag_max_s: float = 4., min_pair_frac: float = .25):
    m = _mono(x)
    hop, n_fft = int(round(hop_s * sr)), int(round(win_s * sr))
    p, rms = _frames(m, n_fft, hop)
    f = np.fft.rfftfreq(n_fft, 1 / sr)
    edges = np.geomspace(fmin, min(fmax, sr / 2), n_bands + 1)
    cols = [p[:, (f >= a) & (f < b)].sum(1) for a, b in zip(edges[:-1], edges[1:]) if ((f >= a) & (f < b)).any()]
    F = np.log10(np.stack(cols, 1) + 1e-10)
    act = rms >= SILENT
    if act.sum() < 2:
        return float("nan")
    sd = F[act].std(0)
    Z = (F - F[act].mean(0)) / np.maximum(sd, 1e-6)
    Z /= np.linalg.norm(Z, axis=1, keepdims=True) + EPS
    T = len(Z)
    best = -np.inf
    for L in range(max(1, int(round(lag_min_s / hop_s))), min(int(round(lag_max_s / hop_s)), T - 1) + 1):
        ok = act[:-L] & act[L:]
        if ok.sum() < max(2, min_pair_frac * (T - L)):
            continue
        best = max(best, float((Z[:-L] * Z[L:]).sum(1)[ok].mean()))
    return float(best) if np.isfinite(best) else float("nan")


def noise_floor_snr_db(x, sr: int, n_fft: int = 2048, hop: int = 1024, fmin: float = 50., fmax: float = 16000.,
                       q: float = 10.):
    p, _ = _frames(_mono(x), n_fft, hop)
    f = np.fft.rfftfreq(n_fft, 1 / sr)
    P = p[:, (f >= fmin) & (f <= min(fmax, sr / 2))]
    total = float(P.mean(0).sum())
    if total <= 0:
        return float("nan")
    floor = np.percentile(P, q, axis=0) / (-np.log(1 - q / 100.))
    return float(np.clip(10 * np.log10(total / (floor.sum() + 1e-30)), -20., 100.))


def cut_drop_db(x, sr: int, frame_s: float = .05, floor_db: float = FLOOR_DB):
    x = np.asarray(x, np.float64)
    x = x[None] if x.ndim == 1 else x
    n = int(round(frame_s * sr))
    k = x.shape[1] // n
    if k < 2:
        return 0.
    rms = np.sqrt(np.square(x[:, :k * n].reshape(x.shape[0], k, n)).mean((0, 2)))
    L = 20 * np.log10(np.maximum(rms, 10 ** (floor_db / 20)))
    return float(max(0., np.max(L[:-1] - L[1:])))


def bandwidth_hz(x, sr: int, n_fft: int = 2048, hop: int = 1024, rel_db: float = -60.):
    p, rms = _frames(_mono(x), n_fft, hop)
    act = rms >= SILENT
    if not act.any():
        return float("nan")
    f = np.fft.rfftfreq(n_fft, 1 / sr)
    S = 10 * np.log10(p[act].mean(0) + EPS)
    ok = f >= 50
    above = np.nonzero(ok & (S >= S[ok].max() + rel_db))[0]
    return float(f[above[-1]])


def all_guards(x, sr: int) -> dict:
    return {"g_repetition": repetition_score(x, sr), "g_noise_snr_db": noise_floor_snr_db(x, sr),
            "g_cut_drop_db": cut_drop_db(x, sr), "g_bandwidth_hz": bandwidth_hz(x, sr)}
