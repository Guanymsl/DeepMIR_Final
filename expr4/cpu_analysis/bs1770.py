"""Integrated loudness (ITU-R BS.1770-4, LUFS) and true peak (4x oversampling, dBTP). numpy + scipy only.

Used by listen_build.py to loudness-match the listening-test clips. Checked in test_listen.py against
the BS.1770 reference points (997 Hz full-scale sine in one channel = -3.01 LUFS) and the published
48 kHz K-weighting coefficients.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import lfilter, resample_poly


def k_weighting(fs: float):
    """K-weighting = high shelf then high pass, as two biquads (b, a) valid at any sample rate."""
    f0, gain_db, q = 1681.974450955533, 3.999843853973347, 0.7071752369554196
    k = np.tan(np.pi * f0 / fs)
    vh = 10 ** (gain_db / 20)
    vb = vh ** 0.4996667741545416
    a0 = 1 + k / q + k * k
    b1 = np.array([(vh + vb * k / q + k * k) / a0, 2 * (k * k - vh) / a0, (vh - vb * k / q + k * k) / a0])
    a1 = np.array([1.0, 2 * (k * k - 1) / a0, (1 - k / q + k * k) / a0])
    f0, q = 38.13547087602444, 0.5003270373238773
    k = np.tan(np.pi * f0 / fs)
    a0 = 1 + k / q + k * k
    b2 = np.array([1.0, -2.0, 1.0])
    a2 = np.array([1.0, 2 * (k * k - 1) / a0, (1 - k / q + k * k) / a0])
    return (b1, a1), (b2, a2)


def integrated_loudness(x, fs: float) -> float:
    """x: (n,) or (n, channels) float in [-1, 1]; L/R/C weights 1 (no surround channels here).
    400 ms blocks with 75 % overlap, absolute gate -70 LUFS, relative gate -10 LU. -inf if all gated."""
    x = np.asarray(x, np.float64)
    if x.ndim == 1:
        x = x[:, None]
    (b1, a1), (b2, a2) = k_weighting(fs)
    y = lfilter(b2, a2, lfilter(b1, a1, x, axis=0), axis=0)
    n_blk, step = int(round(0.4 * fs)), int(round(0.1 * fs))
    if len(y) < n_blk:
        return float("-inf")
    starts = np.arange(0, len(y) - n_blk + 1, step)
    c = np.concatenate([np.zeros((1, y.shape[1])), np.cumsum(y * y, axis=0)])
    z = (c[starts + n_blk] - c[starts]) / n_blk  # (blocks, channels) mean square
    zs = z.sum(1)
    with np.errstate(divide="ignore"):
        lj = -0.691 + 10 * np.log10(zs)
    keep = lj > -70.0
    if not keep.any():
        return float("-inf")
    rel = -0.691 + 10 * np.log10(zs[keep].mean()) - 10.0
    keep &= lj > rel
    return float(-0.691 + 10 * np.log10(zs[keep].mean()))


def true_peak_db(x, oversample: int = 4) -> float:
    """Max |x| after polyphase oversampling, in dB (dBTP). -inf for digital silence."""
    x = np.asarray(x, np.float64)
    if x.ndim == 1:
        x = x[:, None]
    p = float(np.abs(resample_poly(x, oversample, 1, axis=0)).max())
    p = max(p, float(np.abs(x).max()))
    return 20 * np.log10(p) if p > 0 else float("-inf")
