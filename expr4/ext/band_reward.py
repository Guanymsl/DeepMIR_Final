"""RD1: 16 band levels of a clip and the reward alpha*M3 + sum_b w_b L_b.  numpy only; needs no other file.
wave: [sample, channel], stereo, 48 kHz.  The clip is first scaled to peak 10^(-1/20) = 0.89125 (as the stored clips are), so the levels do not
depend on the loudness the trainer uses.  An all-zero clip cannot be scaled: it stays zero and every level is the floor, -90 dB.
The levels are those of the channel mean, as in EQ1: of a stereo clip whose channels cancel (antiphase) every level is the floor too.
Nothing is repaired: a wrong shape, a wrong rate or any non-finite input or output raises ValueError, and the trainer must stop on it."""
import numpy as np

EDGES = np.array([50.0, 70.43, 99.2, 139.72, 196.8, 277.2, 390.44, 549.94, 774.6, 1091.04, 1536.75, 2164.54, 3048.8, 4294.29, 6048.6, 8519.58, 12000.0])
NB, TRANSITION, SR, NFFT, HOP, FLOOR = 16, 0.25, 48000, 8192, 4096, 1e-9
PEAK = 10 ** (-1 / 20)


def _weights(f):
    """[band, frequency]: raised-cosine band edges in log frequency; neighbouring bands add to 1"""
    u = NB * np.log(np.maximum(f, 1e-3) / EDGES[0]) / np.log(EDGES[-1] / EDGES[0])
    step = lambda x: .5 - .5 * np.cos(np.pi * np.clip((x + TRANSITION) / (2 * TRANSITION), 0, 1))
    return np.array([step(u - b) - step(u - b - 1) for b in range(NB)])


WB, WIN = _weights(np.fft.rfftfreq(NFFT, 1 / SR)), np.hanning(NFFT)


def normalise(wave):
    x = np.asarray(wave, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 2 or x.shape[0] < NFFT: raise ValueError(f"wave has shape {x.shape}, expected [sample, 2 channels]")
    if not np.isfinite(x).all(): raise ValueError("the wave is not finite")
    p = np.abs(x).max(); return x * (PEAK / p) if p > 0 else x


def band_levels(wave, sample_rate):
    """16 levels in dB re full-scale power, after peak normalisation"""
    if sample_rate != SR: raise ValueError(f"sample rate {sample_rate}, expected {SR}")
    m = np.lib.stride_tricks.sliding_window_view(normalise(wave).mean(1), NFFT)[::HOP]
    p = 2 * (np.abs(np.fft.rfft(m * WIN, axis=1)) ** 2).mean(0) / (NFFT * (WIN ** 2).sum())
    out = 10 * np.log10(WB @ p + FLOOR)
    if not np.isfinite(out).all(): raise ValueError("a band level is not finite")
    return out


def combine(m3, levels, alpha, w):
    """the reward from known numbers; m3 [...], levels [..., 16]"""
    w, lev, m = np.asarray(w, dtype=np.float64), np.asarray(levels, dtype=np.float64), np.asarray(m3, dtype=np.float64)
    if w.shape != (NB,) or lev.shape != m.shape + (NB,): raise ValueError("16 weights and 16 levels per clip are needed")
    if not (np.isfinite(m).all() and np.isfinite(lev).all() and np.isfinite(w).all() and np.isfinite(float(alpha))): raise ValueError("a number that enters the reward is not finite")
    return float(alpha) * m + lev @ w


def reward(m3, wave, sample_rate, alpha, w):
    return float(combine(float(m3), band_levels(wave, sample_rate), alpha, w))
