"""Controlled audio interventions for P0-A (RM dose-response). numpy + scipy only; in memory, nothing is written.

All operations act on x of shape (n, channels), float64, at the clip's own rate, per channel, on the whole clip.
Definitions (fixed in notes/cpu_analysis_20261222/ANALYSIS_PREREG.md before any scoring):
  identity        x unchanged
  null_fft        irFFT(rFFT(x)) (numerical control for the FFT filters)
  lp<fc> / hp<fc> zero-phase FFT filter, raised-cosine transition 100 Hz wide centred on fc (H(fc) = 0.5); the X05
                  definition (ext/probe.py), so results extend X05's lp500..lp8000 / hp200, hp1000.  hp = 1 - lp.
  ls<+-g> / hs<+-g>  zero-phase shelving EQ: the magnitude response |H(f)| of the RBJ Audio-EQ-Cookbook low shelf
                  (f0 = 300 Hz) / high shelf (f0 = 3000 Hz), shelf slope S = 1, gain g dB, applied as a real gain on
                  the rFFT bins (no phase change).  |H| -> 10^(g/20) far inside the shelf and -> 1 far outside.
  gain<+-g>       x * 10^(g/20); no clipping (float), the fraction of samples with |y| > 1 is reported by the caller.
  comp2 / comp4   static feed-forward compressor on a smoothed level: level(t) = 10 log10 of the one-pole-smoothed
                  mean square of the channel mean (attack 10 ms, release 100 ms); threshold T = the 50th (comp2) or
                  30th (comp4) percentile of level(t) over frames above -60 dBFS; ratio 2 (comp2) or 4 (comp4); gain
                  reduction (1 - 1/ratio)(level - T) where level > T, applied to every channel; then a make-up gain
                  so that the BS.1770 integrated loudness equals the original (loudness-matched: isolates dynamics).
"""
from __future__ import annotations

import numpy as np
from scipy import signal

try:
    from . import bs1770
except ImportError:  # pragma: no cover
    import bs1770

TAPER_HZ = 100.0
CUTOFFS = (1000, 2000, 4000, 6000, 8000, 12000)
SHELF_GAINS = (-6, -3, 3, 6)
GAINS = (-12, -6, -3, 3, 6, 12)
LOW_SHELF_HZ, HIGH_SHELF_HZ = 300.0, 3000.0
CONDITIONS = (["identity", "null_fft"] + [f"lp{c}" for c in CUTOFFS] + [f"hp{c}" for c in CUTOFFS]
              + [f"ls{g:+d}" for g in SHELF_GAINS] + [f"hs{g:+d}" for g in SHELF_GAINS]
              + [f"gain{g:+d}" for g in GAINS] + ["comp2", "comp4"])
FAMILIES = {"lp": "low-pass cutoff (Hz)", "hp": "high-pass cutoff (Hz)", "ls": "low shelf 300 Hz (dB)",
            "hs": "high shelf 3 kHz (dB)", "gain": "gain (dB)", "comp": "compression ratio"}


def family_dose(cond: str) -> tuple[str, float]:
    """('lp', 4000.0), ('gain', -6.0), ('comp', 2.0), ('identity', 0.0), ('null_fft', 0.0)."""
    for fam in ("gain", "comp", "lp", "hp", "ls", "hs"):
        if cond.startswith(fam):
            return fam, float(cond[len(fam):])
    return cond, 0.0


def lowpass_gain(freqs: np.ndarray, fc: float, width: float = TAPER_HZ) -> np.ndarray:
    g = np.zeros_like(freqs, dtype=np.float64)
    lo, hi = fc - width / 2, fc + width / 2
    g[freqs <= lo] = 1.0
    mid = (freqs > lo) & (freqs < hi)
    g[mid] = 0.5 * (1 + np.cos(np.pi * (freqs[mid] - lo) / width))
    return g


def _apply_gain_curve(x: np.ndarray, sr: int, curve_fn) -> np.ndarray:
    n = x.shape[0]
    X = np.fft.rfft(x, axis=0)
    f = np.fft.rfftfreq(n, 1 / sr)
    return np.fft.irfft(X * curve_fn(f)[:, None], n=n, axis=0)


def fft_filter(x: np.ndarray, sr: int, fc: float, kind: str) -> np.ndarray:
    if kind == "lp":
        return _apply_gain_curve(x, sr, lambda f: lowpass_gain(f, fc))
    if kind == "hp":
        return _apply_gain_curve(x, sr, lambda f: 1.0 - lowpass_gain(f, fc))
    raise ValueError(kind)


def rbj_shelf(kind: str, f0: float, gain_db: float, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """RBJ cookbook shelf biquad (b, a), slope S = 1."""
    A = 10 ** (gain_db / 40)
    w0 = 2 * np.pi * f0 / sr
    cw, sw = np.cos(w0), np.sin(w0)
    alpha = sw / 2 * np.sqrt(2.0)          # S = 1: sqrt((A + 1/A)(1/S - 1) + 2) = sqrt(2)
    sa = 2 * np.sqrt(A) * alpha
    if kind == "low":
        b = [A * ((A + 1) - (A - 1) * cw + sa), 2 * A * ((A - 1) - (A + 1) * cw), A * ((A + 1) - (A - 1) * cw - sa)]
        a = [(A + 1) + (A - 1) * cw + sa, -2 * ((A - 1) + (A + 1) * cw), (A + 1) + (A - 1) * cw - sa]
    elif kind == "high":
        b = [A * ((A + 1) + (A - 1) * cw + sa), -2 * A * ((A - 1) + (A + 1) * cw), A * ((A + 1) + (A - 1) * cw - sa)]
        a = [(A + 1) - (A - 1) * cw + sa, 2 * ((A - 1) - (A + 1) * cw), (A + 1) - (A - 1) * cw - sa]
    else:
        raise ValueError(kind)
    b, a = np.array(b), np.array(a)
    return b / a[0], a / a[0]


def shelf_curve(kind: str, f0: float, gain_db: float, sr: int):
    b, a = rbj_shelf(kind, f0, gain_db, sr)

    def curve(f):
        _, h = signal.freqz(b, a, worN=np.asarray(f, np.float64), fs=sr)
        return np.abs(h)
    return curve


def smoothed_level_db(m: np.ndarray, sr: int, attack_s: float = 0.010, release_s: float = 0.100) -> np.ndarray:
    """10 log10 of a one-pole attack/release smoothed mean square (per sample)."""
    p = m * m
    aa, ar = np.exp(-1 / (attack_s * sr)), np.exp(-1 / (release_s * sr))
    # vectorised approximation would change the definition; a plain loop over a decimated signal keeps it exact
    # enough and fast: operate on 1-ms block means (attack 10 ms >> 1 ms).
    blk = max(1, sr // 1000)
    nb = len(p) // blk
    pb = p[:nb * blk].reshape(nb, blk).mean(axis=1)
    aa, ar = aa ** blk, ar ** blk
    out = np.empty(nb)
    s = pb[0]
    for i in range(nb):
        v = pb[i]
        c = aa if v > s else ar
        s = c * s + (1 - c) * v
        out[i] = s
    lev = 10 * np.log10(np.maximum(out, 1e-20))
    return np.repeat(lev, blk)[:len(p)] if nb * blk >= len(p) else np.concatenate(
        [np.repeat(lev, blk), np.full(len(p) - nb * blk, lev[-1])])


def compress(x: np.ndarray, sr: int, ratio: float, pct: float) -> np.ndarray:
    m = x.mean(axis=1)
    lev = smoothed_level_db(m, sr)
    active = lev > -60.0
    if not active.any():
        return x.copy()
    thr = float(np.percentile(lev[active], pct))
    red_db = np.where(lev > thr, (1 - 1 / ratio) * (lev - thr), 0.0)
    y = x * (10 ** (-red_db / 20))[:, None]
    target, got = bs1770.integrated_loudness(x, sr), bs1770.integrated_loudness(y, sr)
    if np.isfinite(target) and np.isfinite(got):
        for _ in range(3):
            y = y * 10 ** ((target - got) / 20)
            got = bs1770.integrated_loudness(y, sr)
            if abs(target - got) < 0.01:
                break
    return y


def apply(x: np.ndarray, sr: int, cond: str) -> np.ndarray:
    x = np.asarray(x, np.float64)
    if x.ndim == 1:
        x = x[:, None]
    if cond == "identity":
        return x.copy()
    if cond == "null_fft":
        return np.fft.irfft(np.fft.rfft(x, axis=0), n=x.shape[0], axis=0)
    fam, dose = family_dose(cond)
    if fam in ("lp", "hp"):
        return fft_filter(x, sr, dose, fam)
    if fam == "ls":
        return _apply_gain_curve(x, sr, shelf_curve("low", LOW_SHELF_HZ, dose, sr))
    if fam == "hs":
        return _apply_gain_curve(x, sr, shelf_curve("high", HIGH_SHELF_HZ, dose, sr))
    if fam == "gain":
        return x * 10 ** (dose / 20)
    if fam == "comp":
        return compress(x, sr, dose, 50.0 if dose == 2 else 30.0)
    raise ValueError(f"unknown condition {cond!r}")
