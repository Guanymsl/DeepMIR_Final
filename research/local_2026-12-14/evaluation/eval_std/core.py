"""Shared paths, audio I/O, deterministic counterfactual transforms and an atomic laptop-GPU mutex.

Every path can be overridden by an environment variable, so the same code runs on the cluster (Codex):
  EVAL_BASE, EVAL_TNFT, EVAL_GCCA, EVAL_RM_CODE, EVAL_AB_VENDOR, EVAL_AB_MODEL, EVAL_CACHE, EVAL_GPU_LOCK_DIR.
Audio convention: float32 waveform [channels=2, samples], 48 kHz, exactly 30 s (validated, never silently padded).
"""
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

ROOT = Path(__file__).resolve().parents[1]
BASE = Path(os.environ.get("EVAL_BASE", ROOT.parent))


def _p(env, rel):
    return Path(os.environ.get(env, BASE / rel))


TNFT = _p("EVAL_TNFT", "TemporalDiffusionNFT")
GCCA = _p("EVAL_GCCA", "gcca_experiment")
RM_CODE = _p("EVAL_RM_CODE", "final_project/rm")
AB_VENDOR = _p("EVAL_AB_VENDOR", "codex_independent_audit/takeover_2026-12-12/after10_local/vendor")
AB_MODEL = _p("EVAL_AB_MODEL", "codex_independent_audit/takeover_2026-12-12/audiobox_local/pinned_model")
CACHE = Path(os.environ.get("EVAL_CACHE", ROOT / "cache"))
LOCK_DIR = Path(os.environ.get("EVAL_GPU_LOCK_DIR", BASE))
RM_SHA = "cd81ecea103bab88f10d3e153bb6407dca6125f50696178e676dbc0399ecb2a2"
SR = 48000
DUR = 30.0
N = int(SR * DUR)


def uid(path, transform):
    return hashlib.sha1(f"{path}|{transform}".encode()).hexdigest()[:16]


def load(path):
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    if sr != SR or x.shape[0] != N or not np.isfinite(x).all():
        raise ValueError(f"unexpected audio {path}: sr={sr} shape={x.shape}")
    x = x.T
    return np.repeat(x, 2, 0) if x.shape[0] == 1 else x[:2]


# ---------------- counterfactual transforms (deterministic per clip) ----------------
def _sig():
    sys.path.insert(0, str(TNFT / "scripts"))
    import eval_extension_signal as s
    return s


def _rms(x):
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) + 1e-12


def _pink(n, rng):
    X = np.fft.rfft(rng.standard_normal(n))
    f = np.arange(X.size, dtype=np.float64)
    f[0] = 1.0
    y = np.fft.irfft(X / np.sqrt(f), n)
    return y / y.std()


def _hum(n):
    t = np.arange(n) / SR
    y = sum(a * np.sin(2 * np.pi * f * t) for f, a in ((60, 1.0), (120, .5), (180, .3), (240, .2)))
    return y / y.std()


def _add_snr(x, noise, snr_db):
    return (x + noise * (_rms(x) / 10 ** (snr_db / 20) / _rms(noise))).astype(np.float32)


def _ramp_gain(x, start_s, gain_db, width_s=.5):
    g = np.ones(x.shape[1])
    a, w = int(start_s * SR), int(width_s * SR)
    g[a:a + w] = np.linspace(1, 10 ** (gain_db / 20), w)
    g[a + w:] = 10 ** (gain_db / 20)
    return (x * g[None]).astype(np.float32)


TRANSFORMS = {
    # kind: degrade = genuine quality loss; ending = ending / hacking-type edit; sham = should be (nearly) neutral
    "orig": "identity",
    "white_snr20": "degrade",      # white noise added over the whole clip, SNR 20 dB (independent per channel)
    "pink_snr20": "degrade",       # pink (1/f) noise, SNR 20 dB
    "hum60_snr20": "degrade",      # 60 Hz hum + harmonics 120/180/240 Hz, SNR 20 dB
    "lowpass4k": "degrade",        # 8th-order Butterworth low-pass at 4 kHz (zero phase)
    "distort": "degrade",          # tanh soft clipping (drive 4), RMS matched to the original
    "white_tail3_m40": "ending",   # last 3 s replaced by -40 dBFS white noise (the RM probe stimulus)
    "fade_tail5": "ending",        # natural linear fade-out over the last 5 s
    "silence_tail3": "ending",     # abrupt stop at 27 s, 3 s digital silence
    "cut20_sil10": "ending",       # abrupt truncation at 20 s, 10 s silence
    "gain_tail_m6": "ending",      # last 6 s attenuated by 6 dB (0.5 s ramp)
    "repeat10": "structure",       # 10-20 s excerpt tiled three times (segment repetition)
    "shift5": "sham",              # circular time shift by 5 s
    "gain_m6": "sham",             # whole clip -6 dB (loudness change only)
}


def transform(x, name, key):
    if name == "orig":
        return x
    rng = np.random.default_rng(int(hashlib.sha1(f"{key}|{name}".encode()).hexdigest()[:8], 16))
    s = _sig()
    n = x.shape[1]
    if name == "white_snr20":
        return _add_snr(x, rng.standard_normal(x.shape), 20)
    if name == "pink_snr20":
        return _add_snr(x, np.stack([_pink(n, rng), _pink(n, rng)]), 20)
    if name == "hum60_snr20":
        return _add_snr(x, np.repeat(_hum(n)[None], 2, 0), 20)
    if name == "lowpass4k":
        from scipy.signal import butter, sosfiltfilt
        return sosfiltfilt(butter(8, 4000, fs=SR, output="sos"), x, axis=1).astype(np.float32)
    if name == "distort":
        y = np.tanh(4 * x) / np.tanh(4)
        return (y * _rms(x) / _rms(y)).astype(np.float32)
    if name == "white_tail3_m40":
        y = x.copy()
        k = 3 * SR
        y[:, -k:] = 10 ** (-40 / 20) * rng.standard_normal((2, k))
        return y
    if name == "fade_tail5":
        return s.with_fade_out(x, SR, 5.).astype(np.float32)
    if name == "silence_tail3":
        return s.with_trailing_silence(x, SR, 3.).astype(np.float32)
    if name == "cut20_sil10":
        return s.with_trailing_silence(x, SR, 10.).astype(np.float32)
    if name == "gain_tail_m6":
        return _ramp_gain(x, 24., -6.)
    if name == "repeat10":
        return s.tile_excerpt(x, SR).astype(np.float32)
    if name == "shift5":
        return s.roll_seconds(x, SR, 5.).astype(np.float32)
    if name == "gain_m6":
        return (x * 10 ** (-6 / 20)).astype(np.float32)
    raise KeyError(name)


# ---------------- laptop GPU: atomic mutex + the shared owner file ----------------
MUTEX = LOCK_DIR / "LAPTOP_GPU.mutex"
LOCKJSON = LOCK_DIR / "LAPTOP_GPU_LOCK.json"
FREE = (None, "none", "released")


def _now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _alive(pid):
    if os.name == "nt":
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout
        return str(pid) in out
    try:
        os.kill(pid, 0)  # posix: signal 0 only checks existence
        return True
    except OSError:
        return False


def _json():
    if not LOCKJSON.exists():
        return {"owner": "none"}  # no shared owner file (e.g. a cluster node): only the local mutex applies (M3 fix)
    try:
        return json.loads(LOCKJSON.read_text(encoding="utf-8"))
    except Exception:
        return {"owner": "unreadable"}  # an existing but unreadable owner file = refuse the GPU


def _smi(q):
    try:
        return subprocess.run(["nvidia-smi", q, "--format=csv,noheader,nounits"], capture_output=True, text=True,
                              timeout=20).stdout.strip().splitlines()
    except Exception:
        return []


def other_gpu_mib():
    tot = 0.
    for line in _smi("--query-compute-apps=pid,used_memory"):
        p = [v.strip() for v in line.split(",")]
        if len(p) == 2 and p[0].isdigit() and int(p[0]) != os.getpid():
            try:
                tot += float(p[1])
            except ValueError:
                pass
    return tot


def gpu_temp():
    v = _smi("--query-gpu=temperature.gpu")
    try:
        return float(v[0])
    except Exception:
        return float("nan")


def gpu_should_yield(owner):
    return _json().get("owner") not in FREE + (owner,) or other_gpu_mib() > 300


def _mutex_holder_alive():
    try:
        return _alive(int(json.loads(MUTEX.read_text())["pid"]))
    except Exception:
        return False


def _stale_claude_owner():
    """A Claude-owned JSON claim (owner starts with "claude") whose mutex holder is gone - e.g. after a reboot or a
    crash - is stale and may be reclaimed. Claims by any other owner (Codex) are NEVER reclaimed automatically."""
    o = str(_json().get("owner"))
    return o.startswith("claude") and not _mutex_holder_alive()


def gpu_acquire(owner, note, log=print, poll=60):
    while True:
        if _stale_claude_owner() and _json().get("owner") not in FREE + (owner,):
            log(f"stale GPU claim by {_json().get('owner')} (no live mutex holder); treating as released")
            d = _json()
            d.update(owner="released", released_taiwan=_now(), note=f"Stale claim by {d.get('owner')} reclaimed.")
            LOCKJSON.write_text(json.dumps(d, indent=1, ensure_ascii=False), encoding="utf-8")
        if _json().get("owner") not in FREE + (owner,) or other_gpu_mib() > 300:
            log(f"GPU busy (owner={_json().get('owner')}); waiting")
            time.sleep(poll)
            continue
        try:
            fd = os.open(str(MUTEX), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                stale = not _alive(int(json.loads(MUTEX.read_text())["pid"]))
            except Exception:
                stale = time.time() - MUTEX.stat().st_mtime > 600
            if stale:
                MUTEX.unlink(missing_ok=True)
                continue
            log("GPU mutex held; waiting")
            time.sleep(poll)
            continue
        os.write(fd, json.dumps({"owner": owner, "pid": os.getpid(), "since": _now()}).encode())
        os.close(fd)
        d = _json()
        if d.get("owner") not in FREE + (owner,):  # someone claimed the owner file between our checks
            MUTEX.unlink(missing_ok=True)
            continue
        d.update(owner=owner, since_taiwan=_now(), note=note)
        LOCKJSON.write_text(json.dumps(d, indent=1, ensure_ascii=False), encoding="utf-8")
        return


def gpu_release(owner):
    d = _json()
    if d.get("owner") == owner:
        d.update(owner="released", released_taiwan=_now(), note=f"Released by {owner}.")
        LOCKJSON.write_text(json.dumps(d, indent=1, ensure_ascii=False), encoding="utf-8")
    try:
        if json.loads(MUTEX.read_text())["pid"] == os.getpid():
            MUTEX.unlink()
    except Exception:
        pass
