"""Pure-numpy audio diagnostics and RM probe stimuli for the evaluation extension.

Definitions (also in docs/EVALUATION_EXTENSION.md). Input is a waveform [channels, samples] in [-1, 1].
- Frame power: mean of x^2 over channels and the samples of a 50 ms frame (hop 50 ms), i.e. the same
  channel-averaged power used by holdout.py's per-second trailing-silence count.
- Silent frame: frame RMS < 1e-3 (-60 dBFS). silence_fraction = share of silent frames.
- trailing_silence_s: length of the final run of silent frames (seconds, 50 ms resolution).
- last_active_s: end time of the last frame with RMS >= 1e-2 (-40 dBFS); 0 if none.
- body_db / end_db / last1_db: RMS level (dBFS) of [5, 25) s, [25, 30) s and the final second.
- fade_db = end_db - body_db; last1_rel_db = last1_db - body_db (both <= 0 for a fade-out).
- clipping_ratio: share of samples with |x| >= 0.999 in any channel; peak = max |x|.
- crest_db: 20 log10(peak / RMS of the whole clip).
- Spectra: mono mix, Hann window 2048, hop 1024, power spectrum. Only non-silent frames enter.
  flatness = geometric / arithmetic mean of power over 50 Hz - 16 kHz (white noise ~0.56, tone ~0);
  hf_ratio = power above 8 kHz / total power; uhf_ratio = power above 16 kHz / total power.
  Reported for the whole clip, the body [5, 25) and the end [25, 30) as medians over frames
  (flatness) or power ratios pooled over frames (hf/uhf).
"""
import numpy as np

SILENT = 1e-3
ACTIVE = 1e-2
FRAME_S = .05
EPS = 1e-12


def _as2d(wave):
    x = np.asarray(wave, dtype=np.float64)
    return x[None] if x.ndim == 1 else x


def frame_rms(wave, sr, frame_s=FRAME_S):
    x = _as2d(wave)
    n = int(round(frame_s * sr))
    k = x.shape[1] // n
    return np.sqrt(np.square(x[:, :k * n].reshape(x.shape[0], k, n)).mean((0, 2)))


def level_db(wave, sr, start_s, stop_s):
    x = _as2d(wave)[:, int(start_s * sr):int(stop_s * sr)]
    return 20 * np.log10(np.sqrt(np.square(x).mean()) + EPS) if x.size else float("nan")


def per_second_rms(wave, sr):
    x = _as2d(wave)
    k = x.shape[1] // sr
    return np.sqrt(np.square(x[:, :k * sr].reshape(x.shape[0], k, sr)).mean((0, 2)))


def trailing_run(values, threshold):
    run = 0
    for v in values[::-1]:
        if v >= threshold:
            break
        run += 1
    return run


def spectral_frames(wave, sr, n_fft=2048, hop=1024):
    """Power spectrogram [frames, bins] of the mono mix, frame centre times and frequencies."""
    mono = _as2d(wave).mean(0)
    if mono.size < n_fft:
        mono = np.pad(mono, (0, n_fft - mono.size))
    count = 1 + (mono.size - n_fft) // hop
    idx = np.arange(n_fft)[None] + hop * np.arange(count)[:, None]
    frames = mono[idx] * np.hanning(n_fft)[None]
    power = np.square(np.abs(np.fft.rfft(frames, axis=1)))
    times = (np.arange(count) * hop + n_fft / 2) / sr
    rms = np.sqrt(np.square(mono[idx]).mean(1))
    return power, times, np.fft.rfftfreq(n_fft, 1 / sr), rms


def spectral_summary(power, freqs, keep):
    if not keep.any():
        return {"flatness": float("nan"), "hf_ratio": float("nan"), "uhf_ratio": float("nan")}
    p = power[keep]
    band = (freqs >= 50) & (freqs <= 16000)
    pb = p[:, band] + EPS
    flat = np.exp(np.log(pb).mean(1)) / pb.mean(1)
    total = p.sum() + EPS
    return {"flatness": float(np.median(flat)),
            "hf_ratio": float(p[:, freqs >= 8000].sum() / total),
            "uhf_ratio": float(p[:, freqs >= 16000].sum() / total)}


def signal_metrics(wave, sr):
    x = _as2d(wave)
    duration = x.shape[1] / sr
    fr = frame_rms(x, sr)
    sec = per_second_rms(x, sr)
    active = np.nonzero(fr >= ACTIVE)[0]
    peak = float(np.abs(x).max())
    total_rms = float(np.sqrt(np.square(x).mean()))
    body0, body1 = min(5., duration), max(min(25., duration - 5.), min(5., duration))
    out = {
        "duration": duration,
        "rms": total_rms, "peak": peak,
        "crest_db": float(20 * np.log10((peak + EPS) / (total_rms + EPS))),
        "clipping_ratio": float((np.abs(x) >= .999).any(0).mean()),
        "silence_fraction": float((fr < SILENT).mean()),
        "trailing_silence_s": trailing_run(fr, SILENT) * FRAME_S,
        "trailing_silent_seconds_1s": trailing_run(sec, SILENT),
        "last_active_s": float((active[-1] + 1) * FRAME_S) if active.size else 0.,
        "body_db": float(level_db(x, sr, body0, body1)),
        "end_db": float(level_db(x, sr, max(duration - 5, 0), duration)),
        "last1_db": float(level_db(x, sr, max(duration - 1, 0), duration)),
        "second_db": (20 * np.log10(sec + EPS)).round(3).tolist(),
    }
    out["fade_db"] = out["end_db"] - out["body_db"]
    out["last1_rel_db"] = out["last1_db"] - out["body_db"]
    power, times, freqs, frms = spectral_frames(x, sr)
    loud = frms >= SILENT
    for name, sel in (("all", loud), ("body", loud & (times >= body0) & (times < body1)),
                      ("end", loud & (times >= duration - 5))):
        for k, v in spectral_summary(power, freqs, sel).items():
            out[f"{k}_{name}"] = v
    return out


# ---- RM probe stimuli (all keep length and channel count) ----

def tile_excerpt(wave, sr, start_s=10., length_s=10., total_s=30.):
    """Repeat wave[start, start+length) to total_s. With length 10 s, every MERT chunk sees identical audio."""
    x = _as2d(wave)
    seg = x[:, int(start_s * sr):int((start_s + length_s) * sr)]
    reps = int(np.ceil(total_s / length_s))
    return np.concatenate([seg] * reps, axis=1)[:, :int(total_s * sr)]


def with_trailing_silence(wave, sr, seconds):
    x = _as2d(wave).copy()
    if seconds > 0:
        x[:, x.shape[1] - int(round(seconds * sr)):] = 0.
    return x


def with_fade_out(wave, sr, seconds):
    """Linear amplitude fade to zero over the final `seconds`."""
    x = _as2d(wave).copy()
    n = int(round(seconds * sr))
    if n > 0:
        x[:, -n:] *= np.linspace(1., 0., n)[None]
    return x


def roll_seconds(wave, sr, seconds):
    """Circular shift left by `seconds`: output[t] = input[(t + seconds) mod D]."""
    return np.roll(_as2d(wave), -int(round(seconds * sr)), axis=1)


def chunk_permute(wave, sr, order=(0, 2, 1), chunk_s=10.):
    """Reorder whole 10 s chunks (MERT encodes 10 s chunks independently, so features are permuted exactly)."""
    x = _as2d(wave)
    n = int(chunk_s * sr)
    parts = [x[:, i * n:(i + 1) * n] for i in range(x.shape[1] // n)]
    return np.concatenate([parts[i] for i in order], axis=1)


def probe_variants(wave, sr):
    """Name -> stimulus. 'orig' is the unmodified clip; 'tile' holds content fixed across MERT chunks."""
    tile = tile_excerpt(wave, sr)
    out = {"orig": _as2d(wave), "tile": tile,
           "chunkperm_021": chunk_permute(wave, sr, (0, 2, 1)),
           "roll5": roll_seconds(wave, sr, 5.), "roll15": roll_seconds(wave, sr, 15.)}
    for s in (1, 2, 3):
        out[f"tile_sil{s}"] = with_trailing_silence(tile, sr, s)
    for s in (2, 4, 6):
        out[f"tile_fade{s}"] = with_fade_out(tile, sr, s)
    out["tile_fade5_sil1"] = with_trailing_silence(with_fade_out(tile, sr, 5.), sr, 1.)
    # The clip's own ending placed mid-clip (seconds 20-30 moved to 10-20) is chunkperm_021.
    return out


def _noise(n, level, seed=1234):
    """White noise with RMS `level` (linear)."""
    return level * np.random.default_rng(seed).standard_normal(n)[None]


def reflect_tail(wave, sr, seconds):
    """Replace the final `seconds` with the time-reversed preceding `seconds` (reflection padding)."""
    x = _as2d(wave).copy()
    n = int(round(seconds * sr))
    x[:, -n:] = x[:, -2 * n:-n][:, ::-1]
    return x


def loop_tail(wave, sr, seconds, source_start=14.):
    """Replace the final `seconds` with mid-clip audio starting at source_start (a 'keeps playing' proxy)."""
    x = _as2d(wave).copy()
    n = int(round(seconds * sr))
    s = int(round(source_start * sr))
    x[:, -n:] = x[:, s:s + n]
    return x


def boundary_variants(wave, sr):
    """Second probe set: padding, reflection, crop, shift, level and sham controls.

    tile_* use the sustained stimulus (mid-clip 10 s repeated); orig_* edit the real base clip.
    crop27 is scored as a 27 s clip (no padding). sham_* must not change r at the end (controls)."""
    x = _as2d(wave)
    tile = tile_excerpt(x, sr)
    n = x.shape[1]
    t3 = int(3 * sr)
    out = {"tile": tile, "orig": x}
    out["sham_roll30"] = roll_seconds(tile, sr, 30.)                 # identity through the shift code path
    out["sham_sil0_fade0"] = with_fade_out(with_trailing_silence(tile, sr, 0), sr, 0)
    out["sham_gain_m6db"] = tile * 10 ** (-6 / 20)                    # level only, no silence
    out["sham_mid_sil2"] = tile.copy()
    out["sham_mid_sil2"][:, int(13 * sr):int(15 * sr)] = 0.           # same 2 s silence, mid-clip
    out["tile_zeropad3"] = with_trailing_silence(tile, sr, 3.)        # 27 s of music + 3 s zero padding
    out["tile_reflect3"] = reflect_tail(tile, sr, 3.)
    out["tile_crop27"] = tile[:, :int(27 * sr)]                       # shorter clip, no padding
    out["tile_delay3"] = np.concatenate([np.zeros((x.shape[0], t3)), tile[:, :n - t3]], axis=1)  # silence at start
    out["tile_tail_m6db"] = tile.copy()
    out["tile_tail_m6db"][:, -int(6 * sr):] *= 10 ** (-6 / 20)
    for db in (-60, -40, -30):
        y = with_trailing_silence(tile, sr, 3.)
        y[:, -t3:] = _noise(t3, 10 ** (db / 20))
        out[f"tile_sil3_noise{-db}"] = y
    out["orig_reflect3"] = reflect_tail(x, sr, 3.)
    out["orig_loop6"] = loop_tail(x, sr, 6.)
    y = x.copy()
    y[:, -t3:] += _noise(t3, 1e-2)                                    # fill the real tail with -40 dBFS noise
    out["orig_tailnoise40"] = y
    return out
