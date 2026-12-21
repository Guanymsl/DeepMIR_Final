"""Shared helpers for the overnight local research line (read-only sources, own results dir)."""
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")
sys.dont_write_bytecode = True

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
O = HERE.parent
B = O.parent
RES = O / "results"
REGEN = B / "TemporalDiffusionNFT/results/laptop_regen"
GCCA = B / "gcca_experiment"
LOCK = B / "LAPTOP_GPU_LOCK.json"
SHA = "cd81ecea103bab88f10d3e153bb6407dca6125f50696178e676dbc0399ecb2a2"
SR = 48000
ARMS = {"s42_30s": ("base", "budget2560_A3", "budget2560_A6", "budget2560_B1"),
        "s45_30s": ("base", "budget2560_A3", "budget2560_A6", "budget2560_A6_perm")}
WIN = {"body18": (0, 18), "trans": (18, 24), "body24": (0, 24), "tail6": (24, 30), "whole": (0, 30)}
MYPID = os.getpid()


class Yield(Exception):
    """Raised when the laptop GPU must be handed back (lock owner changed / other process)."""


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def write(p, value):
    p = Path(p)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=1, allow_nan=False, ensure_ascii=False), encoding="utf-8")
    tmp.replace(p)


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_wav(p):
    x, sr = sf.read(p, dtype="float32", always_2d=True)
    if sr != SR or x.shape != (30 * SR, 2) or not np.isfinite(x).all():
        raise ValueError(f"unexpected audio {p}")
    return x


def clips(seed, label, n=None):
    files = sorted((REGEN / seed / label).glob("*.wav"))
    if len(files) != 40:
        raise ValueError(f"{seed}/{label}: expected 40 wavs")
    return files[:n] if n else files


def recorded_r():
    d = read(REGEN / "tail_analysis.json")
    if d["meta"]["rm_sha256"] != SHA:
        raise ValueError("RM hash mismatch")
    return {(x["seed"], x["label"], x["example_id"]): np.array(x["r"]) for x in d["rows"]}


def captions():
    out = {}
    with open(GCCA / "data/manifests/musiccaps_all.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out[f"{row['ytid']}_{int(float(row['start_s']))}"] = row["caption"]
    return out


def windows(r):
    r = np.asarray(r)
    return {k: float(r[a:b].mean()) for k, (a, b) in WIN.items()}


# ---------------- GPU guard / resource log ----------------
_last = {"t": 0.0}


def gpu_status():
    q = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu,memory.used,utilization.gpu,power.draw",
                        "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20).stdout
    t, m, u, p = [float(v) for v in q.strip().split(",")]
    apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                          capture_output=True, text=True, timeout=20).stdout
    other = 0.0
    for line in apps.strip().splitlines():
        parts = [s.strip() for s in line.split(",")]
        if len(parts) == 2 and parts[0].isdigit() and int(parts[0]) != MYPID:
            try:
                other += float(parts[1])
            except ValueError:
                pass
    return {"temp": t, "mem_mib": m, "util": u, "power_w": p, "other_mib": other}


def guard(tag, every=30.0):
    """Check lock owner, other GPU users and temperature. Cool down at >=83C, stop at >=88C."""
    now = time.time()
    if now - _last["t"] < every:
        return
    _last["t"] = now
    if LOCK.exists() and read(LOCK).get("owner") != "claude-overnight":
        raise Yield("lock owner changed")
    s = gpu_status()
    with open(O / "RESOURCE_USAGE.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "tag": tag, **s}) + "\n")
    if s["other_mib"] > 300:
        raise Yield(f"another process holds {s['other_mib']} MiB")
    if s["temp"] >= 88:
        raise RuntimeError(f"GPU temperature {s['temp']}C: stopping GPU work")
    while s["temp"] >= 83:
        time.sleep(30)
        s = gpu_status()


# ---------------- RM ----------------
def scorer():
    sys.path.insert(0, str(GCCA / "src"))
    from gcca.reward_model.scorer import RewardScorer
    return RewardScorer(GCCA / "outputs/checkpoints/rm/rm_head.pt", expected_sha256=SHA)


def score(sc, x):
    out, _, mask = sc.score_audio(x.T.copy(), SR)
    out = out.detach().float().cpu().numpy() if hasattr(out, "detach") else np.asarray(out)
    if out.shape != (30,) or not np.isfinite(out).all():
        raise ValueError("invalid reward")
    return out


# ---------------- audio utilities ----------------
def db(x):
    return 20 * np.log10(max(float(np.sqrt(np.mean(np.square(x), dtype=np.float64))), 1e-12))


def _biquad(b, a, x):
    from scipy.signal import lfilter
    return lfilter(b, a, x, axis=0)


def lufs(x):
    """ITU-R BS.1770-4 integrated loudness at 48 kHz (K-weighting + gating)."""
    b1 = [1.53512485958697, -2.69169618940638, 1.19839281085285]
    a1 = [1.0, -1.69065929318241, 0.73248077421585]
    b2 = [1.0, -2.0, 1.0]
    a2 = [1.0, -1.99004745483398, 0.99007225036621]
    y = _biquad(b2, a2, _biquad(b1, a1, x.astype(np.float64)))
    blk, hop = int(0.4 * SR), int(0.1 * SR)
    z = np.array([np.mean(y[i:i + blk] ** 2, axis=0).sum() for i in range(0, len(y) - blk + 1, hop)])
    lk = -0.691 + 10 * np.log10(np.maximum(z, 1e-12))
    g = z[lk > -70]
    if not len(g):
        return -70.0
    rel = -0.691 + 10 * np.log10(g.mean()) - 10
    g2 = z[(lk > -70) & (lk > rel)]
    return float(-0.691 + 10 * np.log10(g2.mean()))


def ramp(n):
    return (0.5 - 0.5 * np.cos(np.linspace(0, np.pi, n, dtype=np.float32)))


def segment_gain(x, g_front, g_tail, edge=24.0, width=0.5):
    """Piecewise gain (linear factors) with a raised-cosine crossfade centred on `edge`."""
    y = x.copy()
    lo, hi = int((edge - width / 2) * SR), int((edge + width / 2) * SR)
    y[:lo] *= g_front
    y[hi:] *= g_tail
    y[lo:hi] *= (g_front + (g_tail - g_front) * ramp(hi - lo))[:, None]
    return y
