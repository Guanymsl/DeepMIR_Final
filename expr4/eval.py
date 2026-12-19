"""Expr4 objective evaluation (owner: eval): CLAP, FAD (VGGish), KL-PaSST and spectral diagnostics.

    run_eval(cfg)  ->  <root>/eval/{per_sample_metrics.csv, set_metrics.json, spectral_diagnostics.csv, cache/}

Protocol (SPEC section 5; all evaluators frozen, never tuned on results):
  * the 100 ids of every group (3 models + the 100 references) must be one-to-one (check_ids) before any metric;
  * original WAVs are only read.  Every evaluator gets its own converted copy in memory: mono = channel mean, DC removed,
    torchaudio sinc resampling, truncated / zero-padded to exactly 10 s (the av-benchmark preparation used in HW3);
  * CLAP  : LAION-CLAP music checkpoint (HTSAT-base / roberta, no fusion), cosine of the L2-normalised audio embedding
            and the L2-normalised ORIGINAL caption embedding; per sample + mean; no x100 scaling;
  * FAD   : VGGish (av-benchmark port, postprocess off, last ReLU removed), 10 frames x 128 per clip; ONE Frechet distance
            per model between the Gaussian fitted to all pooled frames of its 100 clips and the one fitted to the pooled
            frames of the 100 references; per-sample distances are never computed or averaged;
  * KL    : PaSST (hear21passt, passt-s-f128-p16-s10-ap.476-swa) 527 AudioSet logits, per prompt
            KL(softmax(reference) || softmax(generated)) (av-benchmark compute_kl 'kl_softmax'), mean over the 100 pairs,
            the pair being the generated clip and the reference of the SAME prompt;
  * spectral diagnostics (analysis only): centroid, rolloff85, hf_ratio (> 4 kHz energy share), bw30 (effective bandwidth).

Environments: CLAP needs laion_clap (the M3 venv), VGGish / PaSST need torch + torchaudio + av_bench + hear21passt (the
ACE-Step venv with $EXPR4_METRICS_VENDOR).  run_eval dispatches each extractor to the python named by
$EXPR4_PY_CLAP / $EXPR4_PY_AV (default: the current interpreter); the final computation is numpy only.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_common as C  # noqa: E402

SCHEMA = "expr4-eval-v1"


class EvalError(RuntimeError):
    pass


# ----------------------------------------------------------------------------------------------------------------------
# paths and the one-to-one check
# ----------------------------------------------------------------------------------------------------------------------
def group_dirs(cfg: dict) -> dict[str, Path]:
    """group name -> folder of <sample_id>.wav : the references and the three model outputs."""
    root, ec = C.root_of(cfg), C.eval_cfg(cfg)
    g = {"reference": root / "data" / "references"}
    for k in C.model_keys(ec):
        g[k] = root / "outputs" / k
    return g


def read_test_rows(cfg: dict) -> list[dict]:
    rows = C.read_csv(C.root_of(cfg) / "data" / "test.csv")
    return rows


def _wav_names(d: Path) -> list[str]:
    return sorted(p.stem for p in d.glob("*.wav")) if d.is_dir() else []


def _dataset_verify(root: Path) -> dict:
    import dataset
    return dataset.verify_lock(root)


def verify_lock(root: Path) -> dict:
    """The data owner's dataset.verify_lock(root) (raises when LOCK.json is missing or any locked file differs).  A lock that
    records no files is refused: "0 files verified" is never accepted."""
    lock_path = root / "data" / "LOCK.json"
    if not lock_path.is_file():
        raise EvalError("data/LOCK.json is missing (the data stage has not locked the data)")
    lock = _dataset_verify(root)
    n = len(lock.get("files") or {})
    if n == 0:
        raise EvalError("LOCK.json records no files")
    return {"lock_sha256": C.sha256_file(lock_path), "verified": n, "counts": lock.get("counts")}


def check_ids(cfg: dict, only: list[str] | None = None) -> dict:
    """The ids of all four groups must equal the 100 ids of data/test.csv, one-to-one.  Raises EvalError on any problem."""
    ec, root = C.eval_cfg(cfg), C.root_of(cfg)
    problems: list[str] = []
    rows = read_test_rows(cfg)
    ids = [r["sample_id"] for r in rows]
    n = int(ec["n_prompts"])
    if len(ids) != n:
        problems.append(f"test.csv has {len(ids)} rows, expected {n}")
    if len(set(ids)) != len(ids):
        problems.append("duplicate sample_id in test.csv")
    lock = None
    if ec["require_lock"]:
        if not (root / "data" / "LOCK.json").is_file():
            problems.append("data/LOCK.json is missing (the data stage has not locked the data)")
        else:
            try:
                lock = verify_lock(root)
            except Exception as e:  # noqa: BLE001 - any failure of the lock check fails the stage
                problems.append(f"LOCK check failed: {type(e).__name__}: {e}")
    groups = group_dirs(cfg)
    names: dict[str, list[str]] = {}
    for g, d in groups.items():
        if only is not None and g not in only:
            continue
        found = _wav_names(d)
        names[g] = found
        miss, extra = sorted(set(ids) - set(found)), sorted(set(found) - set(ids))
        if len(found) != len(set(found)):
            problems.append(f"{g}: duplicate file names")
        if miss:
            problems.append(f"{g}: {len(miss)} missing ids, e.g. {miss[:3]}")
        if extra:
            problems.append(f"{g}: {len(extra)} ids not in test.csv, e.g. {extra[:3]}")
    if rows and "reference_sha256" in rows[0]:
        bad = [r["sample_id"] for r in rows if r.get("reference_sha256") and (groups["reference"] / f"{r['sample_id']}.wav").is_file()
               and C.sha256_file(groups["reference"] / f"{r['sample_id']}.wav") != r["reference_sha256"]]
        if bad:
            problems.append(f"reference sha256 differs from test.csv for {len(bad)} ids, e.g. {bad[:3]}")
    man = root / "outputs" / "generation_manifest.csv"
    if man.is_file() and only is None:
        want = {(m["model"], m["sample_id"]): m["wav_sha256"] for m in C.read_csv(man) if m.get("wav_sha256")}
        for g in C.model_keys(ec):
            bad = [i for i in ids if (g, i) in want and (groups[g] / f"{i}.wav").is_file()
                   and C.sha256_file(groups[g] / f"{i}.wav") != want[(g, i)]]
            if bad:
                problems.append(f"{g}: wav sha256 differs from generation_manifest.csv for {len(bad)} ids, e.g. {bad[:3]}")
    if problems:
        raise EvalError("one-to-one check failed:\n  " + "\n  ".join(problems))
    return {"ids": ids, "captions": [r.get(ec["clap"]["text_column"], "") for r in rows], "lock": lock,
            "groups": {g: len(v) for g, v in names.items()}}


# ----------------------------------------------------------------------------------------------------------------------
# audio
# ----------------------------------------------------------------------------------------------------------------------
def load_mono(path) -> tuple[np.ndarray, int, int]:
    """(mono float32 = channel mean, sample rate, channels).  Read only."""
    import soundfile as sf
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return x.mean(axis=1), int(sr), int(x.shape[1])


def prepare(mono: np.ndarray, sr: int, target_sr: int, seconds: float):
    """mono at sr -> torch tensor [1, round(seconds*target_sr)]: DC removal, torchaudio resampling, truncate / zero pad."""
    import torch
    import torchaudio
    x = torch.from_numpy(np.ascontiguousarray(mono, dtype=np.float32))
    x = x - x.mean()
    if sr != target_sr:
        x = torchaudio.functional.resample(x, sr, target_sr)
    n = int(round(seconds * target_sr))
    x = x[:n]
    if len(x) < n:
        x = torch.nn.functional.pad(x, (0, n - len(x)))
    return x.unsqueeze(0)


def audio_report(path, seconds: float, tol: float) -> dict:
    """Format facts of one clip + validity checks (finite, not silent, duration within tol)."""
    m, sr, ch = load_mono(path)
    dur = len(m) / sr
    out = {"sr": sr, "channels": ch, "duration_s": dur, "peak": float(np.abs(m).max()) if len(m) else 0.0}
    errs = []
    if not np.isfinite(m).all():
        errs.append("non-finite samples")
    if out["peak"] <= 1e-6:
        errs.append("silent")
    if abs(dur - seconds) > tol:
        errs.append(f"duration {dur:.3f}s")
    out["errors"] = errs
    return out


# ----------------------------------------------------------------------------------------------------------------------
# metric math (numpy only; unit-tested)
# ----------------------------------------------------------------------------------------------------------------------
def gaussian_stats(x: np.ndarray, ddof: int = 1):
    x = np.asarray(x, np.float64)
    return x.mean(axis=0), np.cov(x, rowvar=False, ddof=ddof)


def _psd_sqrt(s: np.ndarray) -> np.ndarray:
    w, v = np.linalg.eigh((s + s.T) / 2)
    return (v * np.sqrt(np.clip(w, 0, None))) @ v.T


def frechet_distance(mu1, s1, mu2, s2) -> float:
    """||mu1-mu2||^2 + tr S1 + tr S2 - 2 tr (S1 S2)^(1/2); tr (S1 S2)^(1/2) = tr (A S2 A)^(1/2), A = S1^(1/2), by symmetric
    eigendecompositions (round-off negative eigenvalues clipped to 0), so the result is real and stable for singular S."""
    mu1, mu2 = np.asarray(mu1, np.float64), np.asarray(mu2, np.float64)
    s1, s2 = np.asarray(s1, np.float64), np.asarray(s2, np.float64)
    a = _psd_sqrt(s1)
    m = a @ s2 @ a
    tr = float(np.sqrt(np.clip(np.linalg.eigvalsh((m + m.T) / 2), 0, None)).sum())
    d = mu1 - mu2
    return float(d @ d + np.trace(s1) + np.trace(s2) - 2 * tr)


def frechet_scipy(mu1, s1, mu2, s2) -> float:
    """The av-benchmark / pytorch-fid formula with scipy.linalg.sqrtm, for cross-checking only."""
    from scipy import linalg
    covmean = linalg.sqrtm(np.asarray(s1, np.float64) @ np.asarray(s2, np.float64))
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    d = np.asarray(mu1, np.float64) - np.asarray(mu2, np.float64)
    return float(d @ d + np.trace(s1) + np.trace(s2) - 2 * np.trace(covmean))


def fad_from_frames(gen_frames: np.ndarray, ref_frames: np.ndarray, ddof: int = 1) -> float:
    return frechet_distance(*gaussian_stats(gen_frames, ddof), *gaussian_stats(ref_frames, ddof))


def fad_diagnostics(gen_frames: np.ndarray, ref_frames: np.ndarray, ddof: int = 1) -> dict:
    """Covariance and numerical-stability checks of one FAD value."""
    out = {"n_frames_gen": int(len(gen_frames)), "n_frames_ref": int(len(ref_frames)), "dim": int(gen_frames.shape[1])}
    ok = True
    for tag, f in (("gen", gen_frames), ("ref", ref_frames)):
        mu, s = gaussian_stats(f, ddof)
        w = np.linalg.eigvalsh((s + s.T) / 2)
        out[f"{tag}_cov_min_eig"] = float(w.min())
        out[f"{tag}_cov_max_eig"] = float(w.max())
        out[f"{tag}_cov_rank"] = int((w > 1e-10 * max(w.max(), 1e-300)).sum())
        out[f"{tag}_cov_cond"] = float(w.max() / w.min()) if w.min() > 0 else float("inf")
        ok &= bool(np.isfinite(mu).all() and np.isfinite(s).all() and w.min() > -1e-8 * w.max())
    mg, sg = gaussian_stats(gen_frames, ddof)
    mr, sr_ = gaussian_stats(ref_frames, ddof)
    ours = frechet_distance(mg, sg, mr, sr_)
    theirs = frechet_scipy(mg, sg, mr, sr_)
    out["fad"] = ours
    out["fad_scipy_sqrtm"] = theirs
    out["agree_with_scipy"] = bool(np.isclose(ours, theirs, rtol=1e-4, atol=1e-6))
    out["finite_psd_ok"] = bool(ok and np.isfinite(ours) and ours >= -1e-6)
    out["rank_deficient"] = bool(out["gen_cov_rank"] < out["dim"] or out["ref_cov_rank"] < out["dim"])
    return out


class ClipStats:
    """Per-clip sums of frames and outer products: exact Gaussian statistics of any resampled set of clips."""

    def __init__(self, frames: list[np.ndarray]):
        f64 = [np.asarray(f, np.float64) for f in frames]
        self.n = np.array([len(f) for f in f64], np.float64)
        self.s1 = np.stack([f.sum(0) for f in f64])
        self.s2 = np.stack([f.T @ f for f in f64])

    def stats(self, idx: np.ndarray | None = None):
        w = (np.ones(len(self.n)) if idx is None else np.bincount(np.asarray(idx), minlength=len(self.n)).astype(np.float64))
        n, s1, s2 = w @ self.n, w @ self.s1, np.tensordot(w, self.s2, axes=1)
        mu = s1 / n
        return mu, (s2 - n * np.outer(mu, mu)) / (n - 1)


def kl_softmax_pairs(ref_logits: np.ndarray, gen_logits: np.ndarray) -> np.ndarray:
    """Per pair KL(softmax(ref) || softmax(gen)) = sum_c p_c (log p_c - log q_c); float64 log-softmax, no epsilon."""
    r = np.asarray(ref_logits, np.float64)
    g = np.asarray(gen_logits, np.float64)
    lr = r - np.logaddexp.reduce(r, axis=1, keepdims=True)
    lg = g - np.logaddexp.reduce(g, axis=1, keepdims=True)
    return (np.exp(lr) * (lr - lg)).sum(axis=1)


def cosine_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    b = b / np.linalg.norm(b, axis=1, keepdims=True)
    return (a * b).sum(axis=1)


def boot_mean_ci(v, n: int, seed: int, alpha: float = 0.05):
    v = np.asarray(v, np.float64)
    rng = np.random.default_rng(seed)
    m = v[rng.integers(0, len(v), (n, len(v)))].mean(1)
    return [float(np.quantile(m, alpha / 2)), float(np.quantile(m, 1 - alpha / 2))]


def summarize(v, bs: dict) -> dict:
    v = np.asarray(v, np.float64)
    sd = float(v.std(ddof=1)) if len(v) > 1 else float("nan")
    return {"mean": float(v.mean()), "std": sd, "sem": sd / math.sqrt(len(v)) if len(v) > 1 else float("nan"),
            "ci95": boot_mean_ci(v, bs["n"], bs["seed"]), "n": int(len(v)), "min": float(v.min()), "max": float(v.max())}


# ----------------------------------------------------------------------------------------------------------------------
# spectral diagnostics (analysis only)
# ----------------------------------------------------------------------------------------------------------------------
def spectral_metrics(mono: np.ndarray, sr: int, sc: dict) -> dict:
    """centroid / rolloff85: mean over frames whose RMS > gate_dbfs of the magnitude-weighted mean frequency / the lowest
    frequency reaching 85 % of the cumulative magnitude (frames n_fft, hop, Hann, no padding).  hf_ratio: energy above hf_hz
    over total energy of the whole-clip power spectrum.  bw30: highest frequency whose long-term average power (mean over all
    frames) is within bw_db of the peak.  mono = channel mean at the clip's own sample rate."""
    n_fft, hop = int(sc["n_fft"]), int(sc["hop"])
    m = np.asarray(mono, np.float64)
    out = {"centroid_hz": float("nan"), "rolloff85_hz": float("nan"), "hf_ratio": float("nan"), "bw30_hz": float("nan")}
    if len(m) < n_fft:
        return out
    n = 1 + (len(m) - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n)[:, None]
    frames = m[idx]
    mag = np.abs(np.fft.rfft(frames * np.hanning(n_fft)[None, :], axis=1))
    f = np.fft.rfftfreq(n_fft, 1 / sr)
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    keep = rms > 10 ** (float(sc["gate_dbfs"]) / 20)
    if keep.any():
        mk = mag[keep]
        tot = mk.sum(1)
        ok = tot > 0
        if ok.any():
            out["centroid_hz"] = float(np.mean((mk[ok] * f[None, :]).sum(1) / tot[ok]))
            cum = np.cumsum(mk[ok], axis=1)
            out["rolloff85_hz"] = float(np.mean(f[np.argmax(cum >= 0.85 * cum[:, -1:], axis=1)]))
    spec = np.abs(np.fft.rfft(m)) ** 2
    ff = np.fft.rfftfreq(len(m), 1 / sr)
    if spec.sum() > 0:
        out["hf_ratio"] = float(spec[ff > float(sc["hf_hz"])].sum() / spec.sum())
    ltas = np.mean(mag ** 2, axis=0)
    if ltas.max() > 0:
        db = 10 * np.log10(np.maximum(ltas, 1e-30))
        out["bw30_hz"] = float(f[np.nonzero(db >= db.max() - float(sc["bw_db"]))[0].max()])
    return out


def spectral_rows(cfg: dict) -> list[dict]:
    """val (runs/<method>/val/round_XXX) and test (outputs/<model>, references) audio -> one row per clip."""
    ec, root = C.eval_cfg(cfg), C.root_of(cfg)
    sc = ec["spectral"]
    jobs = []  # (split, model, round, sample_id, path)
    for g, d in group_dirs(cfg).items():
        for p in sorted(d.glob("*.wav")) if d.is_dir() else []:
            jobs.append(("test", g, "", p.stem, p))
    for key, mc in ec["models"].items():
        method = mc.get("method")
        if not method:
            continue
        for rd in sorted((root / "runs" / method / "val").glob("round_*")) if (root / "runs" / method / "val").is_dir() else []:
            m = re.fullmatch(r"round_(\d+)", rd.name)
            if m:
                for p in sorted(rd.glob("*.wav")):
                    jobs.append(("val", key, int(m.group(1)), p.stem, p))
    rows = []
    for split, g, rnd, sid, p in jobs:
        mono, sr, _ = load_mono(p)
        r = {"split": split, "model": g, "round": rnd, "sample_id": sid, "sample_rate": sr, "duration_s": len(mono) / sr}
        r.update(spectral_metrics(mono, sr, sc))
        rows.append(r)
    return rows


# ----------------------------------------------------------------------------------------------------------------------
# feature extraction (needs torch + the frozen evaluators; run in the right environment)
# ----------------------------------------------------------------------------------------------------------------------
def cache_dir(cfg: dict, name: str) -> Path:
    return C.root_of(cfg) / "eval" / "cache" / name


def _evaluator_id(ec: dict, name: str) -> dict:
    if name == "clap":
        c = ec["clap"]
        return {"evaluator": "laion_clap", "checkpoint": c["checkpoint"], "sha256": c["sha256"], "amodel": c["amodel"],
                "fusion": c["enable_fusion"], "sr": c["sample_rate"], "seconds": c["seconds"], "schema": SCHEMA}
    return {"evaluator": "vggish+passt", "vggish_sha256": ec["fad"]["vggish_sha256"], "passt_sha256": ec["kl"]["passt_sha256"],
            "vggish_sr": ec["fad"]["sample_rate"], "passt_sr": ec["kl"]["sample_rate"], "seconds": ec["fad"]["seconds"],
            "schema": SCHEMA}


def _group_sources(cfg: dict, ids: list[str], only: list[str] | None = None):
    return {g: [d / f"{i}.wav" for i in ids] for g, d in group_dirs(cfg).items() if only is None or g in only}


def _cache_valid(meta_path: Path, npz_path: Path, expect: dict) -> bool:
    if not (meta_path.is_file() and npz_path.is_file()):
        return False
    try:
        return json.loads(meta_path.read_text(encoding="utf-8")) == expect
    except (OSError, ValueError):
        return False


def _pick_device(ec: dict) -> str:
    import torch
    d = ec.get("device", "auto")
    return ("cuda" if torch.cuda.is_available() else "cpu") if d == "auto" else d


def _check_weight(path: Path, sha: str, label: str) -> None:
    if not path.is_file():
        raise EvalError(f"{label}: {path} missing (weights are never downloaded implicitly)")
    if C.sha256_file(path) != sha:
        raise EvalError(f"{label}: sha256 differs from the pinned value")


def _vendor_paths(ec: dict) -> None:
    v = os.environ.get(ec["env"]["vendor_dir"])
    if v:
        for p in (Path(v) / "site", Path(v)):
            if p.is_dir() and str(p) not in sys.path:
                sys.path.insert(0, str(p))


def _write_runtime(cfg: dict, name: str, group: str, rec: dict) -> None:
    p = cache_dir(cfg, name) / "runtime.json"
    cur = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}
    cur[group] = rec
    C.write_json(p, cur)


def extract_clap(cfg: dict, ids: list[str] | None = None, captions: list[str] | None = None, only: list[str] | None = None) -> None:
    ec = C.eval_cfg(cfg)
    os.environ.setdefault("WANDB_MODE", "disabled")
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    import torch
    torch.set_num_threads(int(ec["threads"]))
    if ids is None:
        chk = check_ids(cfg, only)
        ids, captions = chk["ids"], chk["captions"]
    cc = ec["clap"]
    out = cache_dir(cfg, "clap")
    out.mkdir(parents=True, exist_ok=True)
    srcs = _group_sources(cfg, ids, only)
    ident = _evaluator_id(ec, "clap")
    todo = {}
    shas = {g: [C.sha256_file(p) for p in ps] for g, ps in srcs.items()}
    for g in srcs:
        expect = {**ident, "ids": ids, "wav_sha256": shas[g]}
        if not _cache_valid(out / f"{g}.json", out / f"{g}.npz", expect):
            todo[g] = expect
    text_expect = {**ident, "ids": ids, "caption_sha256": [C.sha256_text(c) for c in captions]}
    need_text = not _cache_valid(out / "text.json", out / "text.npz", text_expect)
    if not todo and not need_text:
        return
    import laion_clap
    ck = os.environ.get(ec["env"]["clap_ckpt"])
    if ck:
        ck = Path(ck)
    else:
        from huggingface_hub import hf_hub_download
        ck = Path(hf_hub_download(cc["hf_repo"], cc["checkpoint"], revision=cc["hf_revision"], local_files_only=True))
    _check_weight(ck, cc["sha256"], "CLAP checkpoint")
    dev = _pick_device(ec)
    torch.manual_seed(0)
    model = laion_clap.CLAP_Module(enable_fusion=bool(cc["enable_fusion"]), amodel=cc["amodel"], device=dev).eval()
    model.load_ckpt(str(ck), verbose=False)
    with torch.inference_mode():
        if need_text:
            t = [torch.nn.functional.normalize(model.get_text_embedding([c], use_tensor=True).float(), dim=-1)[0].cpu().numpy()
                 for c in captions]
            np.savez(out / "text.npz", text_emb=np.stack(t))
            C.write_json(out / "text.json", text_expect)
        for g, expect in todo.items():
            t0 = time.perf_counter()
            embs = []
            for p in srcs[g]:
                mono, sr, _ = load_mono(p)
                x = prepare(mono, sr, int(cc["sample_rate"]), float(cc["seconds"])).to(dev)
                a = model.get_audio_embedding_from_data(x, use_tensor=True).float()
                if not torch.isfinite(a).all():
                    raise EvalError(f"non-finite CLAP embedding for {p.name}")
                embs.append(torch.nn.functional.normalize(a, dim=-1)[0].cpu().numpy())
            np.savez(out / f"{g}.npz", audio_emb=np.stack(embs))
            C.write_json(out / f"{g}.json", expect)
            _write_runtime(cfg, "clap", g, {"seconds": time.perf_counter() - t0, "clips": len(ids), "device": dev,
                                            "peak_cuda_mib": (torch.cuda.max_memory_allocated() / 2**20) if dev == "cuda" else None})


def extract_av(cfg: dict, ids: list[str] | None = None, only: list[str] | None = None) -> None:
    ec = C.eval_cfg(cfg)
    import torch
    torch.set_num_threads(int(ec["threads"]))
    if ids is None:
        ids = check_ids(cfg, only)["ids"]
    out = cache_dir(cfg, "av")
    out.mkdir(parents=True, exist_ok=True)
    srcs = _group_sources(cfg, ids, only)
    ident = _evaluator_id(ec, "av")
    shas = {g: [C.sha256_file(p) for p in ps] for g, ps in srcs.items()}
    todo = {g: {**ident, "ids": ids, "wav_sha256": shas[g]} for g in srcs
            if not _cache_valid(out / f"{g}.json", out / f"{g}.npz", {**ident, "ids": ids, "wav_sha256": shas[g]})}
    if not todo:
        return
    _vendor_paths(ec)
    hub = os.environ.get(ec["env"]["torch_hub_dir"])
    if hub:
        torch.hub.set_dir(hub)
    ckdir = Path(torch.hub.get_dir()) / "checkpoints"
    _check_weight(ckdir / ec["fad"]["vggish_weights"], ec["fad"]["vggish_sha256"], "VGGish")
    _check_weight(ckdir / ec["kl"]["passt_weights"], ec["kl"]["passt_sha256"], "PaSST")
    from av_bench.vggish.vggish import VGGish
    from hear21passt.base import get_basic_model
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = _pick_device(ec)
    vgg = VGGish(pretrained=False, postprocess=False, device=dev).eval()
    res = vgg.load_state_dict(torch.load(ckdir / ec["fad"]["vggish_weights"], map_location="cpu", weights_only=True), strict=False)
    if res.missing_keys:
        raise EvalError(f"VGGish weights do not match: {res.missing_keys}")
    passt = get_basic_model(mode="all").to(dev).eval()
    for g, expect in todo.items():
        t0 = time.perf_counter()
        vf, pl = [], []
        with torch.inference_mode():
            for p in srcs[g]:
                mono, sr, _ = load_mono(p)
                v = prepare(mono, sr, int(ec["fad"]["sample_rate"]), float(ec["fad"]["seconds"]))
                q = prepare(mono, sr, int(ec["kl"]["sample_rate"]), float(ec["kl"]["seconds"])).to(dev)
                a = vgg(v).float().cpu().numpy()[0]
                b = passt(q).float().cpu().numpy()[0]
                if a.ndim != 2 or a.shape[1] != 128 or b.shape != (1295,):
                    raise EvalError(f"unexpected feature shapes {a.shape} {b.shape}")
                if not (np.isfinite(a).all() and np.isfinite(b).all()):
                    raise EvalError(f"non-finite features for {p.name}")
                vf.append(a)
                pl.append(b[:527])
        np.savez(out / f"{g}.npz", vggish=np.stack(vf), passt_logits=np.stack(pl))
        C.write_json(out / f"{g}.json", expect)
        _write_runtime(cfg, "av", g, {"seconds": time.perf_counter() - t0, "clips": len(ids), "device": dev,
                                      "peak_cuda_mib": (torch.cuda.max_memory_allocated() / 2**20) if dev == "cuda" else None})


def _dispatch(cfg: dict, name: str, ids, captions, only=None) -> None:
    """Run extract_<name> in the python named by the environment variable (default: this interpreter)."""
    ec = C.eval_cfg(cfg)
    py = os.environ.get(ec["env"][f"{name}_python"])
    clap_cache = os.environ.get("EXPR4_CLAP_HF_CACHE") if name == "clap" else None
    if not py or Path(py).resolve() == Path(sys.executable).resolve():
        if clap_cache:
            raise EvalError("The isolated CLAP cache requires a separate evaluator interpreter")
        (extract_clap(cfg, ids, captions, only) if name == "clap" else extract_av(cfg, ids, only))
        return
    tmp = C.root_of(cfg) / "eval" / "cache" / f"_cfg_{name}.json"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_text(json.dumps(cfg, default=str), encoding="utf-8")
    env = None if not clap_cache else {**os.environ, "HF_HUB_CACHE": clap_cache, "TRANSFORMERS_CACHE": clap_cache,
                                      "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    r = subprocess.run([py, str(Path(__file__).resolve()), "extract", name, "--cfg-json", str(tmp)] + (["--only", ",".join(only)] if only else []), check=False, env=env)
    if r.returncode != 0:
        raise EvalError(f"extractor '{name}' failed in {py} (exit {r.returncode})")


# ----------------------------------------------------------------------------------------------------------------------
# the stage
# ----------------------------------------------------------------------------------------------------------------------
LIMITATIONS = [
    "FAD is a set-level Frechet distance of pooled VGGish frames: 100 clips x 10 frames = 1000 frames per set against 128 "
    "dimensions.  The 1000 frames are correlated within a clip, so the effective sample size is closer to 100 clips; the "
    "estimator is biased upward at this size and absolute values are not comparable with FAD on large sets.  Only the "
    "ordering of the three models on the SAME 100 references is meaningful; the bootstrap CI resamples prompts.",
    "KL-PaSST pairs a generated clip with the MusicCaps clip of the same prompt; the reference is one recording of the "
    "description, not the only valid realisation, so the absolute value is dominated by prompt ambiguity.",
    "CLAP is computed with the music checkpoint of the course (HW3); the metric saturates in a narrow range, differences "
    "below the bootstrap CI are not evidence of an improvement.",
    "Spectral diagnostics are analysis only; they are not part of Table 1.",
]


def _load_feats(cfg: dict, names: list[str]):
    ec = C.eval_cfg(cfg)
    g = list(group_dirs(cfg))
    clap = {k: np.load(cache_dir(cfg, "clap") / f"{k}.npz")["audio_emb"] for k in g}
    text = np.load(cache_dir(cfg, "clap") / "text.npz")["text_emb"]
    av = {k: np.load(cache_dir(cfg, "av") / f"{k}.npz") for k in g}
    return clap, text, {k: {"vggish": v["vggish"], "passt_logits": v["passt_logits"]} for k, v in av.items()}


def compute_metrics(cfg: dict, ids: list[str], clap, text, av, fmt: dict | None = None) -> tuple[list[dict], dict]:
    """Pure computation from cached features -> (per-sample rows, set metrics)."""
    ec = C.eval_cfg(cfg)
    bs = ec["bootstrap"]
    keys = C.model_keys(ec)
    rows, sets = [], {}
    ref_frames = av["reference"]["vggish"]
    ref_logits = av["reference"]["passt_logits"]
    ref_clip = ClipStats(list(ref_frames))
    per = {}
    for k in keys:
        c = cosine_rows(clap[k], text)
        kl = kl_softmax_pairs(ref_logits, av[k]["passt_logits"])
        per[k] = {"clap": c, "kl": kl}
        for i, sid in enumerate(ids):
            rows.append({"model": k, "sample_id": sid, "clap": float(c[i]), "kl_passt": float(kl[i])})
    cref = cosine_rows(clap["reference"], text)
    for i, sid in enumerate(ids):
        rows.append({"model": "reference", "sample_id": sid, "clap": float(cref[i]), "kl_passt": None})
    gen_clip = {k: ClipStats(list(av[k]["vggish"])) for k in keys}
    nb = int(bs["fad_n"])
    rng = np.random.default_rng(bs["seed"])
    idx = rng.integers(0, len(ids), (nb, len(ids)))
    fad_b = {k: np.array([frechet_distance(*gen_clip[k].stats(i), *ref_clip.stats(i)) for i in idx]) for k in keys}
    for k in keys:
        gf = av[k]["vggish"].reshape(-1, av[k]["vggish"].shape[-1])
        rf = ref_frames.reshape(-1, ref_frames.shape[-1])
        d = fad_diagnostics(gf, rf, int(ec["fad"]["covariance_ddof"]))
        fad_val = max(d["fad"], 0.0) if d["fad"] > -1e-6 else d["fad"]
        sets[k] = {"label": ec["models"][k]["label"], "n": len(ids),
                   "clap": summarize(per[k]["clap"], bs), "kl_passt": summarize(per[k]["kl"], bs),
                   "fad": {"value": fad_val, "bootstrap_ci95": [float(np.quantile(fad_b[k], .025)), float(np.quantile(fad_b[k], .975))],
                           "bootstrap_n": nb, "diagnostics": d}}
    base = keys[0]
    paired = {}
    for k in keys[1:]:
        dfad = np.array([frechet_distance(*gen_clip[k].stats(i), *ref_clip.stats(i)) - frechet_distance(*gen_clip[base].stats(i), *ref_clip.stats(i))
                         for i in idx])
        pc, pk = per[k]["clap"] - per[base]["clap"], per[k]["kl"] - per[base]["kl"]
        paired[f"{k}_minus_{base}"] = {
            "clap": {"mean_diff": float(pc.mean()), "ci95": boot_mean_ci(pc, bs["n"], bs["seed"]), "frac_positive": float((pc > 0).mean())},
            "kl_passt": {"mean_diff": float(pk.mean()), "ci95": boot_mean_ci(pk, bs["n"], bs["seed"]), "frac_negative": float((pk < 0).mean())},
            "fad": {"diff": sets[k]["fad"]["value"] - sets[base]["fad"]["value"],
                    "bootstrap_ci95": [float(np.quantile(dfad, .025)), float(np.quantile(dfad, .975))]}}
    # context numbers
    rng2 = np.random.default_rng(bs["seed"] + 1)
    halves = []
    for _ in range(int(ec["fad"]["split_half_repeats"])):
        perm = rng2.permutation(len(ids))
        a, b = perm[: len(ids) // 2], perm[len(ids) // 2:]
        halves.append(frechet_distance(*ref_clip.stats(a), *ref_clip.stats(b)))
    # (a bincount over index arrays gives the exact subset statistics)
    reference = {"clap": summarize(cref, bs),
                 "fad_split_half_reference_vs_reference": {"mean": float(np.mean(halves)), "std": float(np.std(halves, ddof=1)),
                                                           "note": "two disjoint 50-prompt halves of the references; context for the noise level only"}}
    return rows, {"models": sets, "paired_vs_baseline": paired, "reference": reference}


def run_eval(cfg: dict, refcache_only: bool = False) -> dict:
    """The eval stage.  Idempotent: finished feature caches are reused when the wav / evaluator fingerprints match.
    refcache_only=True (run.py --stage eval --part refcache): check the 100 references against test.csv / LOCK.json and cache
    their CLAP / VGGish / PaSST features only; needs no generated audio.  STATUS.json is written either way."""
    ec = C.eval_cfg(cfg)
    root = C.root_of(cfg)
    t0 = time.perf_counter()
    try:
        return _run_refcache(cfg, ec, root, t0) if refcache_only else _run_full(cfg, ec, root, t0)
    except Exception as e:  # noqa: BLE001 - the controller reads the status file
        C.write_json(root / "eval" / "STATUS.json", {"state": "FAIL", "stage": "eval", "part": "refcache" if refcache_only else "all",
                                                     "errors": [f"{type(e).__name__}: {e}"]})
        raise


def _run_refcache(cfg, ec, root, t0):
    chk = check_ids(cfg, ["reference"])
    bad = []
    for i in chk["ids"]:
        r = audio_report(root / "data" / "references" / f"{i}.wav", float(ec["duration_s"]), float(ec["duration_tol_s"]))
        if r["errors"]:
            bad.append(f"{i}: {','.join(r['errors'])}")
    if bad:
        raise EvalError("invalid reference audio: " + "; ".join(bad[:10]))
    for name in ("clap", "av"):
        _dispatch(cfg, name, chk["ids"], chk["captions"], ["reference"])
    st = {"state": "PASS", "stage": "eval", "part": "refcache", "ids": len(chk["ids"]), "references_cached": len(chk["ids"]),
          "seconds": time.perf_counter() - t0, "errors": []}
    C.write_json(root / "eval" / "STATUS.json", st)
    return st


def _run_full(cfg, ec, root, t0):
    chk = check_ids(cfg)
    ids, captions = chk["ids"], chk["captions"]
    # format facts and validity of every clip (clips are read only)
    fmt, bad = {}, []
    for g, d in group_dirs(cfg).items():
        reps = [audio_report(d / f"{i}.wav", float(ec["duration_s"]), float(ec["duration_tol_s"])) for i in ids]
        fmt[g] = {"sample_rates": sorted({r["sr"] for r in reps}), "channels": sorted({r["channels"] for r in reps}),
                  "duration_s_min": min(r["duration_s"] for r in reps), "duration_s_max": max(r["duration_s"] for r in reps)}
        bad += [f"{g}/{i}: {','.join(r['errors'])}" for i, r in zip(ids, reps) if r["errors"]]
    if bad:
        raise EvalError("invalid audio: " + "; ".join(bad[:10]))
    for name in ("clap", "av"):
        _dispatch(cfg, name, ids, captions)
    clap, text, av = _load_feats(cfg, ids)
    rows, sets = compute_metrics(cfg, ids, clap, text, av, fmt)
    out = root / "eval"
    C.write_csv(out / "per_sample_metrics.csv", rows, ["model", "sample_id", "clap", "kl_passt"])
    srows = spectral_rows(cfg)
    C.write_csv(out / "spectral_diagnostics.csv", srows,
                ["split", "model", "round", "sample_id", "sample_rate", "duration_s", "centroid_hz", "rolloff85_hz", "hf_ratio", "bw30_hz"])
    spec_summary = {}
    for r in srows:
        key = f"{r['split']}|{r['model']}|{r['round']}"
        spec_summary.setdefault(key, []).append(r)
    spec_mean = {k: {m: float(np.nanmean([x[m] for x in v])) for m in ("centroid_hz", "rolloff85_hz", "hf_ratio", "bw30_hz")} | {"n": len(v)}
                 for k, v in spec_summary.items()}
    runtime = {}
    for name in ("clap", "av"):
        p = cache_dir(cfg, name) / "runtime.json"
        if p.is_file():
            runtime[name] = json.loads(p.read_text(encoding="utf-8"))
    protocol = {
        "ids_one_to_one": True, "n_prompts": len(ids), "audio_formats": fmt, "lock": chk["lock"],
        "preparation": "mono = channel mean; DC removed; torchaudio sinc resampling; truncated / zero-padded to 10 s; originals never modified",
        "clap": {"checkpoint": ec["clap"]["checkpoint"], "sha256": ec["clap"]["sha256"], "model": f"{ec['clap']['amodel']}, fusion={ec['clap']['enable_fusion']}",
                 "sample_rate": ec["clap"]["sample_rate"], "text": "original MusicCaps caption (column %s)" % ec["clap"]["text_column"],
                 "score": "cosine of L2-normalised audio and text embeddings, per sample then mean over 100", "scaling": ec["clap"]["scaling"],
                 "higher_is_better": True},
        "fad": {"model": "VGGish (av-benchmark port, postprocess off, last ReLU removed)", "weights": ec["fad"]["vggish_weights"],
                "sha256": ec["fad"]["vggish_sha256"], "sample_rate": ec["fad"]["sample_rate"], "frames_per_clip": int(av["reference"]["vggish"].shape[1]),
                "feature_dim": int(av["reference"]["vggish"].shape[2]), "statistic": "Frechet distance of Gaussians (mean, covariance ddof=1) fitted to all pooled frames; "
                "one value per model against the same 100 references; per-sample distances are never averaged",
                "reference_features_cached": str(Path("eval") / "cache" / "av" / "reference.npz"), "lower_is_better": True},
        "kl_passt": {"model": "hear21passt get_basic_model(mode='all'), logits[:527]", "weights": ec["kl"]["passt_weights"], "sha256": ec["kl"]["passt_sha256"],
                     "sample_rate": ec["kl"]["sample_rate"], "direction": ec["kl"]["direction"], "normalisation": "softmax over the 527 AudioSet logits (log-softmax in float64, no epsilon)",
                     "aggregation": "per prompt, then arithmetic mean over 100 prompts; reference of the same prompt", "lower_is_better": True},
        "spectral": {"definition": spectral_metrics.__doc__, "parameters": ec["spectral"]},
        "bootstrap": {"prompt_bootstrap_B": ec["bootstrap"]["n"], "fad_bootstrap_B": ec["bootstrap"]["fad_n"], "seed": ec["bootstrap"]["seed"]},
    }
    result = {"schema": SCHEMA, **sets, "protocol": protocol, "spectral_means": spec_mean, "runtime": runtime,
              "limitations": LIMITATIONS, "wall_seconds_total": time.perf_counter() - t0,
              "config_sha256": C.sha256_text(json.dumps(ec, sort_keys=True, default=str))}
    C.write_json(out / "set_metrics.json", result)
    C.write_json(out / "STATUS.json", {"state": "PASS", "stage": "eval", "ids": len(ids), "models": list(sets["models"]),
                                       "errors": []})
    return result


def _main(argv=None):
    ap = argparse.ArgumentParser(description="Expr4 objective evaluation (normally started through run.py --stage eval)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract", help="feature extraction in the current environment (used by run_eval's dispatch)")
    e.add_argument("name", choices=["clap", "av"])
    e.add_argument("--cfg-json")
    e.add_argument("--only")
    e.add_argument("--root")
    r = sub.add_parser("run")
    r.add_argument("--root")
    r.add_argument("--part", choices=["all", "refcache"], default="all")
    a = ap.parse_args(argv)
    cfg = json.loads(Path(a.cfg_json).read_text(encoding="utf-8")) if getattr(a, "cfg_json", None) else C.load_cfg_cli(a.root)
    if a.cmd == "extract":
        only = a.only.split(",") if a.only else None
        (extract_clap(cfg, only=only) if a.name == "clap" else extract_av(cfg, only=only))
    else:
        run_eval(cfg, refcache_only=a.part == "refcache")


if __name__ == "__main__":
    _main()
