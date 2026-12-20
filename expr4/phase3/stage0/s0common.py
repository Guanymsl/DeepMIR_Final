"""Expr4 Phase 3 Stage 0 (offline reward evaluation): shared definitions.

No generation and no training happen in Stage 0. Existing D100 dev-set audio (EVD clips, CFG 1, 50 steps, 10 s,
48 kHz stereo float32) is read only; corrupted copies and score caches go to $P3S0_WORK.

Environment (set by the job scripts; nothing site-specific is committed):
  P3S0_SHARED     shared storage root that holds expr4/ext/<ITEM>/ (written as <SHARED> in docs)
  P3S0_WORK       Stage-0 work dir (default <SHARED>/phase3_stage0)
  P3S0_EXPR4      a reviewed, read-only expr4 code dir (for ext.probe.fft_filter and the BS.1770 loudness code)
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

SHARED = Path(os.environ.get("P3S0_SHARED", "<SHARED>"))
EXPR4_ROOT = SHARED / "expr4"
EXT = EXPR4_ROOT / "ext"
WORK = Path(os.environ.get("P3S0_WORK") or (SHARED / "phase3_stage0"))
RATE = 48_000
N_SAMPLES = 10 * RATE

# Existing sources (all D100 x k0, CFG 1, 50 steps, generated on the same RTX 5090 type). Labels are AUTOMATIC-METRIC
# CANDIDATE labels from the Phase-2 D100 tables (FAD / CLAP / KL-PaSST / M3 vs same-card Base), never human judgments.
SOURCES = [
    dict(key="B0", label="B0 Base", candidate="base", item="X01_cfg_1v7", manifest="X01_cfg_1v7/manifest.csv",
         per_clip="X01_cfg_1v7/per_clip.csv", model="base",
         note="ACE-Step 1.5 Base + initial LoRA (B = 0)"),
    dict(key="B1", label="B1 DDPO s42", candidate="ddpo_near_base", item="X01_cfg_1v7",
         manifest="X01_cfg_1v7/manifest.csv", per_clip="X01_cfg_1v7/per_clip.csv", model="ddpo_u200",
         note="formal Expr4 A1 DDPO checkpoint, seed 42, round 200"),
    dict(key="B2", label="B2 NFT s42", candidate="collapse_candidate", item="X01_cfg_1v7",
         manifest="X01_cfg_1v7/manifest.csv", per_clip="X01_cfg_1v7/per_clip.csv", model="nft_u200",
         note="formal Expr4 A3 (original) DiffusionNFT checkpoint, seed 42, round 200: quality falls, M3 gain CI "
              "includes 0 in Phase 2"),
    dict(key="B2s43", label="B2-recipe NFT s43", candidate="hacking_candidate", item="P2_Q4_high_weak_s43_u200",
         manifest="P2_Q4_high_weak_s43_u200/run/evd/manifest.csv",
         per_clip="P2_Q4_high_weak_s43_u200/run/evd/per_clip.csv", model=None,
         note="formal NFT recipe (LR 1e-4, c_ref 1e-4), seed 43, round 200 (Phase-2 runtime): M3 up, FAD/CLAP worse"),
    dict(key="B2s44", label="B2-recipe NFT s44", candidate="hacking_candidate", item="P2_Q4_high_weak_s44_u200",
         manifest="P2_Q4_high_weak_s44_u200/run/evd/manifest.csv",
         per_clip="P2_Q4_high_weak_s44_u200/run/evd/per_clip.csv", model=None,
         note="formal NFT recipe (LR 1e-4, c_ref 1e-4), seed 44, round 200 (Phase-2 runtime): M3 up, FAD worse"),
    dict(key="B3", label="B3 NFT c_ref=1 s42", candidate="stable_candidate", item="P2_Q4_modern_highstrong_s42",
         manifest="P2_Q4_modern_highstrong_s42/run/evd/manifest.csv",
         per_clip="P2_Q4_modern_highstrong_s42/run/evd/per_clip.csv", model=None,
         note="NFT fixed c_ref = 1 at the formal LR 1e-4, seed 42, round 200; chosen by rule (same seed 42, main "
              "Phase-2 c=1 family, prior D100 results only). Not shown to improve quality (Phase-2 GQ FAIL)."),
]
SOURCE_KEYS = [s["key"] for s in SOURCES]
SOURCE_BY_KEY = {s["key"]: s for s in SOURCES}

# variant -> (corruption family, severity label, sort order)
VARIANTS = {
    "clean": ("clean", "none", 0),
    "lpf8k_lm": ("lpf_loudness_matched", "8 kHz", 1),
    "lpf6k_lm": ("lpf_loudness_matched", "6 kHz", 2),
    "lpf4k_lm": ("lpf_loudness_matched", "4 kHz", 3),
    "lpf4k_raw": ("lpf_raw", "4 kHz", 4),
    "noise_snr20": ("gaussian_noise", "SNR 20 dB", 5),
    "noise_snr10": ("gaussian_noise", "SNR 10 dB", 6),
    "mp3_64k": ("mp3", "64 kbps", 7),
    "mp3_32k": ("mp3", "32 kbps", 8),
}
CORRUPTIONS = [v for v in VARIANTS if v != "clean"]
# scoring priority of the corrupted sets after B0 (most informative first: hacking, collapse, stable candidates)
SCORE_ORDER = ["B0", "B1", "B2", "B2s43", "B2s44", "B3"]   # same order as the chunks already running, so sources complete one by one
MP3_COMPRESSION = {64: 0.8889, 32: 0.99}   # libsndfile 1.2.2 CBR compression_level -> LAME bitrate (verified per file)


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def sha256_text(t: str) -> str:
    return hashlib.sha256(t.encode("utf-8")).hexdigest()


def seed_of(*parts) -> int:
    """Deterministic 63-bit seed: first 8 bytes (little endian) of sha256('p3s0|' + '|'.join(parts))."""
    d = hashlib.sha256(("p3s0|" + "|".join(str(p) for p in parts)).encode()).digest()
    return int.from_bytes(d[:8], "little") & ((1 << 63) - 1)


def read_csv(p) -> list[dict]:
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(p, rows, fields) -> None:
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(fields), extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    os.replace(tmp, p)


def append_csv(p, row: dict, fields) -> None:
    p = Path(p)
    new = not p.exists()
    with open(p, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(fields), extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)
        f.flush()
        os.fsync(f.fileno())


def write_json(p, obj) -> None:
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True, default=str), encoding="utf-8")
    os.replace(tmp, p)


def load_wave(p) -> tuple[np.ndarray, int]:
    """[C, N] float32 and the sample rate (same reader as ext.score.load_wave)."""
    import soundfile as sf
    x, sr = sf.read(str(p), dtype="float32", always_2d=True)
    return np.ascontiguousarray(x.T), int(sr)


def write_wave(p, x: np.ndarray, sr: int = RATE) -> str:
    """x [C, N] -> float32 WAV (no clipping, no gain staging); returns the file sha256."""
    import soundfile as sf
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.stem + ".tmp.wav")
    sf.write(str(tmp), np.ascontiguousarray(np.asarray(x, np.float32).T), sr, subtype="FLOAT")
    os.replace(tmp, p)
    return sha256_file(p)


def log(msg: str, f=None) -> None:
    line = f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {msg}"
    print(line, flush=True)
    if f:
        with open(f, "a", encoding="utf-8") as h:
            h.write(line + "\n")


def dev_prompts() -> dict:
    """{prompt_id: gen_prompt} from the locked D100 dev set (private; stays on the cluster)."""
    return {r["sample_id"]: r["gen_prompt"] for r in read_csv(EXT / "data" / "dev.csv")}


def clip_table(sources=None, variants=None, bon: bool = False, clip_list=None) -> list[dict]:
    """Every clip to score (clean from sources.csv, corrupted from corrupt_<SRC>.csv, optional X06 Base BoN pool),
    in priority order: B0 clean, all clean, B0 severe corruptions, B0 others, other sources' corruptions, BoN.
    clip_list: an explicit CSV (clip_id, prompt_id, path, sha256) instead, e.g. local copies for a parity run."""
    if clip_list:
        return S_rows(read_csv(clip_list))
    man = WORK / "manifests"
    rows = read_csv(man / "sources.csv")
    for s in SOURCE_KEYS:
        p = man / f"corrupt_{s}.csv"
        if p.exists():
            rows += read_csv(p)
    if bon:
        rows += read_csv(man / "bon_base.csv")
    rows = [r for r in rows if (r["source"] == "BON" or sources is None or r["source"] in sources)
            and (variants is None or r["variant"] in variants)]

    def prio(r):
        if r["source"] == "BON":
            return (9, 0, r["clip_id"])
        b0, clean = r["source"] == "B0", r["variant"] == "clean"
        severe = r["variant"] in ("noise_snr10", "mp3_32k")
        tier = 0 if (b0 and clean) else 1 if clean else 2 if (b0 and severe) else 3 if b0 else 4
        return (tier, SCORE_ORDER.index(r["source"]), VARIANTS[r["variant"]][2], r["prompt_id"])
    return S_rows(sorted(rows, key=prio))


def S_rows(rows):
    return [dict(clip_id=r["clip_id"], prompt_id=r["prompt_id"], path=r["path"], sha256=r["sha256"],
                 source=r.get("source", ""), variant=r.get("variant", "")) for r in rows]


def done_ids(out_csv) -> set:
    """(clip_id, sha256) already scored in ANY shard file of the same metric/device/tag (out_csv = <prefix>_s<i>.csv),
    so re-sharded or repeated waves never rescore a clip."""
    p = Path(out_csv)
    prefix = p.name.rsplit("_s", 1)[0]
    got = set()
    for f in p.parent.glob(prefix + "_s*.csv"):
        got |= {(r["clip_id"], r["sha256"]) for r in read_csv(f)}
    return got


def claim(kind: str, clip_id: str, sha: str, stale_s: float = 1800.0) -> bool:
    """Cheap cross-job work claim (O_CREAT | O_EXCL file per clip under WORK/claims/<kind>/). A claim older than
    stale_s (its job died) may be taken over. Scoring a clip twice is harmless (deterministic; analysis keeps one row),
    so claims only avoid wasted CPU when jobs on several nodes walk the same priority list."""
    d = WORK / "claims" / kind
    d.mkdir(parents=True, exist_ok=True)
    p = d / (hashlib.sha1(f"{clip_id}|{sha}".encode()).hexdigest() + ".claim")
    tag = f"{os.environ.get('SLURM_JOB_ID', 'local')} {os.getpid()} {time.time():.0f}\n"
    try:
        fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, tag.encode())
        os.close(fd)
        return True
    except FileExistsError:
        try:
            if time.time() - p.stat().st_mtime > stale_s:
                p.write_text(tag)
                return True
        except OSError:
            pass
        return False


def rss_gb() -> float:
    try:
        import resource
    except ImportError:                       # Windows (local parity runs)
        return float("nan")
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20


def add_expr4_path() -> Path:
    code = Path(os.environ["P3S0_EXPR4"])
    if str(code) not in sys.path:
        sys.path.insert(0, str(code))
    return code
