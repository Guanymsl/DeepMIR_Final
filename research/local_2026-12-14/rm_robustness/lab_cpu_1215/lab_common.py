"""Shared helpers for the 2026-12-15 CPU-only analyses (T1 clap2x2, T2 ending). REAL generated panels only.

Read-only inputs: $H/outputs/<set>/<ARM>/<example_id>.wav + .json, ~/claude_eval/results/perclip/<set>.perclip.json,
~/claude_eval/code (imported read-only, no bytecode written). Outputs carry no example ids, captions, host names or
paths: clips are keyed by an anonymised prompt index (rank of the example id among the 24 development prompts).
"""
import glob
import hashlib
import json
import os
import sys
from pathlib import Path

for _k, _v in (("CUDA_VISIBLE_DEVICES", ""), ("HF_HUB_OFFLINE", "1"), ("TRANSFORMERS_OFFLINE", "1"),
               ("PYTHONDONTWRITEBYTECODE", "1"), ("OMP_NUM_THREADS", "4"), ("MKL_NUM_THREADS", "4"),
               ("OPENBLAS_NUM_THREADS", "4"), ("NUMBA_NUM_THREADS", "4")):
    os.environ[_k] = _v
sys.dont_write_bytecode = True

import numpy as np  # noqa: E402

HOME = Path.home()
H = HOME / "tnft_r2_microbatch_v1_20261213"
OUT = H / "outputs"
EVAL_CODE = HOME / "claude_eval" / "code"
PERCLIP = HOME / "claude_eval" / "results" / "perclip"
SR = 48000
N = SR * 30
B = 10000

# (training seed, arm label) -> (set glob under $H/outputs, arm folder)
PANELS = {
    (46, "A0"): ("meas_a0_fixdev_lane1_s46", "A0"),
    (46, "A3"): ("meas_a0_fixdev_lane1_s46", "A3"),
    (46, "A6"): ("meas_a0_fixdev_lane1_s46", "A6"),
    (46, "R0A3"): ("fact_r0_a3_lane1_s46", "R0A3"),
    (46, "R0A6"): ("fact_r0_a6_*_s46", "R0A6"),
    (46, "PDA6"): ("dm_pd_lane1_s46", "PDA6"),
    (46, "DMA6"): ("dm_lr_lane1_s46", "DMA6"),
    (42, "A0"): ("meas_a0_fixdev_lane1_s42", "A0"),
    (42, "A3"): ("meas_a0_fixdev_lane1_s42", "A3"),
    (42, "A6"): ("meas_a0_fixdev_lane1_s42", "A6"),
    (42, "DDPO"): ("fair_a1_lr3e4_s42_2560", "A6"),       # folder "A6" of this set holds DDPO lr 3e-4
    (43, "A3"): ("fair_long_pair_5090_s43", "A3"),
    (43, "A6"): ("fair_long_pair_5090_s43", "A6"),
    (44, "A3"): ("fair_long_pair_5090_s44", "A3"),
    (44, "A6"): ("fair_long_pair_5090_s44", "A6"),
}
T1_ARMS = [(46, a) for a in ("A0", "A3", "A6", "R0A3", "R0A6", "PDA6", "DMA6")] + \
          [(42, a) for a in ("A0", "A3", "A6", "DDPO")]
T2_ARMS = T1_ARMS + [(43, "A3"), (43, "A6"), (44, "A3"), (44, "A6")]


def set_dir(pat):
    ds = sorted(Path(p) for p in glob.glob(str(OUT / pat)) if Path(p).is_dir())
    if len(ds) != 1:
        raise RuntimeError(f"set pattern matched {len(ds)} directories")
    return ds[0]


def clips(seed, arm):
    """[(key=(example_id, generation_seed), wav_path, sidecar_json)] sorted by example id."""
    pat, folder = PANELS[(seed, arm)]
    d = set_dir(pat) / folder
    out = []
    for w in sorted(d.glob("*.wav")):
        j = json.loads(w.with_suffix(".json").read_text())
        out.append(((j["example_id"], int(j["generation_seed"])), w, j))
    if len(out) != 24:
        raise RuntimeError(f"expected 24 clips, got {len(out)}")
    return out


_PIDX = None


def prompt_index():
    """example_id -> anonymised index 0..23 (rank among the development prompts seen in the panels)."""
    global _PIDX
    if _PIDX is None:
        ids = set()
        for k in PANELS:
            ids |= {key[0] for key, _, _ in clips(*k)}
        if len(ids) != 24:
            raise RuntimeError(f"expected 24 development prompts, got {len(ids)}")
        _PIDX = {e: i for i, e in enumerate(sorted(ids))}
    return _PIDX


def perclip_rows(seed, arm):
    """Stored claude_eval per-clip rows for this arm: {(example_id, generation_seed): row}."""
    pat, folder = PANELS[(seed, arm)]
    name = set_dir(pat).name
    d = json.loads((PERCLIP / f"{name}.perclip.json").read_text())
    return {(r["example_id"], int(r["generation_seed"])): r for r in d["rows"] if r["arm"] == folder}


def load_wav(path):
    """float32 [2, N] at 48 kHz, exactly 30 s (the PCM_16 WAV read as float, i.e. k / 32768)."""
    import soundfile as sf
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    if sr != SR or x.shape[0] != N or not np.isfinite(x).all():
        raise ValueError(f"unexpected audio: sr={sr} shape={x.shape}")
    x = x.T
    return np.repeat(x, 2, 0) if x.shape[0] == 1 else x[:2]


def rng_for(name):
    """One RNG per contrast, seeded from sha256(name) (first 8 bytes, little endian)."""
    return np.random.default_rng(int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "little"))


def boot(values, name, B=B):
    """Prompt bootstrap of a mean: resample the n prompts with replacement, 95% percentile interval."""
    x = np.asarray(values, np.float64)
    x = x[np.isfinite(x)]
    n = len(x)
    if n == 0:
        return {"mean": None, "ci95": [None, None], "n": 0}
    m = x[rng_for(name).integers(0, n, (B, n))].mean(1)
    return {"mean": float(x.mean()), "ci95": [float(np.quantile(m, .025)), float(np.quantile(m, .975))], "n": int(n)}


def paired(a, b, name, B=B):
    """a, b: {prompt_index: value}; contrast a - b over prompts present (and finite) in both."""
    ks = sorted(set(a) & set(b))
    d = [a[k] - b[k] for k in ks if np.isfinite(a[k]) and np.isfinite(b[k])]
    return boot(d, name, B)


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=float))
    os.replace(tmp, path)
