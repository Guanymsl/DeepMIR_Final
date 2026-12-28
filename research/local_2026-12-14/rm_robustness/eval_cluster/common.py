"""claude_eval: shared paths, set discovery, audio I/O and caption lookup (CPU only, read-only on inputs).

Inputs (never modified):
  $H/outputs/<set>/<ARM>/<example_id>.wav + .json sidecar, $H/outputs/<set>/paired.json
  $P/gcca/data/manifests/prompts/gradient_eval.json  (development validation pool; captions for MuQ / CLAP text)
  $P/course_data/musiccaps_reference/audio_mp3       (322 MusicCaps clips, descriptive FD reference only)
Outputs: only under ~/claude_eval/results (per-clip embeddings in results/emb/<set>/<ARM>/<stem>.<kind>.npy).
The held-out pool (frozen_candidate_list) is never opened.
"""
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

for _k, _v in (("CUDA_VISIBLE_DEVICES", ""), ("HF_HUB_OFFLINE", "1"), ("TRANSFORMERS_OFFLINE", "1"),
               ("PYTHONDONTWRITEBYTECODE", "1")):
    os.environ.setdefault(_k, _v)
sys.dont_write_bytecode = True

import numpy as np  # noqa: E402

HOME = Path.home()
H = HOME / "tnft_r2_microbatch_v1_20261213"
CE = HOME / "claude_eval"
RES = CE / "results"
EMB = RES / "emb"
LOGS = CE / "logs"
PYLIB = CE / "pylib"
SR = 48000
N = SR * 30
BOOT_SEED = 20261214
MIN_FREE_GB = 2.0          # stop writing if the shared disk drops below this (GPU jobs write to the same disk)


def _project_root():
    src = (H / "after10" / "advance.py").read_text()       # read only, as specified; nothing under after10 is touched
    return Path(re.search(r'ROOT\s*=\s*Path\("([^"]+)"\)', src).group(1))


ROOT = _project_root()
P = ROOT.parent
EVAL_PY = P / "temporal_diffusion_nft/eval_std_20261214/.venv/bin/python"
GCCA_PY = P / "gcca/.venv/bin/python"
CAPTIONS = P / "gcca/data/manifests/prompts/gradient_eval.json"
MUSICCAPS = P / "course_data/musiccaps_reference/audio_mp3"
HF_HUB = HOME / ".cache/huggingface/hub"
AUDIOBOX_SNAP = P / "deepmir/.cache/hf/hub/models--facebook--audiobox-aesthetics/snapshots"
AUDIOBOX_SHA = "a5a3c2412649cc2384ec525ffd5180ce6c4778f43bed6108e0a1303de04d014e"   # == local pinned_model/model.sha256
CLAP_MUSIC_CKPT = HF_HUB / "models--lukewys--laion_clap/snapshots/b3708341862f581175dba5c356a4ebf74a9b6651/music_audioset_epoch_15_esc_90.14.pt"
VGGISH_REPO = HOME / ".cache/torch/hub/harritaylor_torchvggish_master"

# Priority order. Patterns are globs under $H/outputs; a set is processed only when paired.json exists and every
# arm directory holds 24 wav + 24 json (otherwise it is still being generated and is skipped this round).
PRIORITY = ["fact_r0_a6_*_s46", "meas_a0_fixdev_lane1_s46", "meas_a0_fixdev_lane1_s42",
            "fair_long_pair_5090_s43", "fair_lr_nft_high_s42_retry1", "fair_lr_nft_low_s42", "fair_a1_lr3e4_s42_2560",
            "fair_ddpo_lr1e4_1280_s42_eval", "fair_ddpo_lr6e4_1280_s42_eval", "dm_pd_lane1_s46"]
EXTRA_SETS_FILE = CE / "code/extra_sets.txt"   # one glob per line; lets new sets be added without code changes
N_PER_ARM = 24


def set_threads(n):
    import torch
    torch.set_num_threads(n)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass


def log_to(name):
    LOGS.mkdir(parents=True, exist_ok=True)
    f = open(LOGS / name, "a", buffering=1, encoding="utf-8")

    def log(msg):
        f.write(f"{time.strftime('%m-%d %H:%M:%S')} {msg}\n")
    return log


def disk_ok():
    return shutil.disk_usage(HOME).free / 2 ** 30 >= MIN_FREE_GB


def patterns():
    pats = list(PRIORITY)
    if EXTRA_SETS_FILE.exists():
        pats += [ln.strip() for ln in EXTRA_SETS_FILE.read_text().splitlines() if ln.strip() and not ln.startswith("#")]
    return pats


def arms_of(set_dir):
    return sorted(d.name for d in set_dir.iterdir() if d.is_dir() and any(d.glob("*.wav")))


def set_ready(set_dir):
    if not (set_dir / "paired.json").is_file():
        return False, "no paired.json (still generating)"
    arms = arms_of(set_dir)
    if not arms:
        return False, "no arms"
    counts = set()
    for a in arms:   # paired.json is written last by the generator, so counts are final; arms must agree
        w, j = len(list((set_dir / a).glob("*.wav"))), len(list((set_dir / a).glob("*.json")))
        if w != j or w < 2:
            return False, f"arm {a}: {w} wav / {j} json"
        counts.add(w)
    if len(counts) != 1:
        return False, f"unequal arm sizes {sorted(counts)}"
    return True, "ready" if counts == {N_PER_ARM} else f"ready ({counts.pop()} per arm)"


def discover():
    """[(set_name, set_dir, ready, reason)] in priority order, unique."""
    out, seen = [], set()
    for pat in patterns():
        for d in sorted((H / "outputs").glob(pat)):
            if d.is_dir() and d.name not in seen:
                seen.add(d.name)
                ok, why = set_ready(d)
                out.append((d.name, d, ok, why))
    return out


def clips(set_dir):
    """[(arm, wav_path, sidecar_dict)] sorted by arm then file name."""
    out = []
    for a in arms_of(set_dir):
        for w in sorted((set_dir / a).glob("*.wav")):
            out.append((a, w, json.loads(w.with_suffix(".json").read_text())))
    return out


def load(path):
    """Same convention as local eval_std/core.load: float32 [2, N], 48 kHz, exactly 30 s, validated."""
    import soundfile as sf
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    if sr != SR or x.shape[0] != N or not np.isfinite(x).all():
        raise ValueError(f"unexpected audio: sr={sr} shape={x.shape}")
    x = x.T
    return np.repeat(x, 2, 0) if x.shape[0] == 1 else x[:2]


_CAP = None


def caption(example_id):
    global _CAP
    if _CAP is None:
        _CAP = {r["example_id"]: r["caption"] for r in json.loads(CAPTIONS.read_text())}
    return _CAP.get(example_id)


def emb_path(set_name, arm, stem, fname):
    """Per-clip output file; fname carries its extension, e.g. 'muq_full.npy' or 'muq.json'."""
    return EMB / set_name / arm / f"{stem}.{fname}"


def save_atomic(path, arr):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npy")
    np.save(tmp, arr)
    os.replace(tmp, path)


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=float))
    os.replace(tmp, path)
