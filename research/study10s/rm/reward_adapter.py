"""Generic whole-clip reward adapter for the 10-s text-to-music RL study (A3 NFT / A1 DDPO / Best-of-N).

Interface (every implementation):
    score(audio_batch [B, C, T] float32, sample_rate, prompts: list[str] | None) -> np.ndarray [B] float64
    info() -> {name, version, label, weights_path, weights_sha256, preprocess, determinism, ...}

* One scalar per clip. No temporal credit: the RL arms of this study use a whole-clip scalar reward.
* `preprocess` is an explicit, recorded PreprocessConfig (resample rate, mono/stereo, loudness
  normalisation, the crop/pad rule for 10 s). Order: channels -> resample -> crop/pad -> loudness.
* Inference is deterministic: models are put in eval(), every module is checked to be out of training mode,
  seeds are fixed before each call and torch deterministic flags are set where possible.
* Labels: MAIN (allowed as the main-line training/selection RM), REFERENCE_ONLY (old AIME-MERT RM; never the
  main line), SYNTHETIC (MockRM; tests and smoke runs only), STUB (base-class default; never a usable RM).

Implementations:
    OldAIMEMertRM  wraps TemporalDiffusionNFT tnft.reward.AIMEAdapter (frozen MERT-v1-330M + classmate MLP head,
                   sha256 cd81ecea...). REFERENCE ONLY.
    MockRM         explicitly synthetic: 'rms' (loudness target) or 'seeded_random' (hash of audio bytes + seed).
    TeamRM         the delivered M3 (Robust_RM 087c9469, M3_best.pt 07e44165), in-process (M3 venv). Revision 2:
                   official first-30-s length rule, one clip per official call (batch-invariant).
    TeamRMSubprocess  the same TeamRM in the M3 venv as a child process (rm/m3_score_server.py), for training
                   processes in another venv; build_adapter("team") picks it when TEAM_RM_TRANSPORT=subprocess.

TrainRewardBridge turns any adapter into the callable scripts/train.py expects (TemporalRewards with K = ceil(D)
bins). The scalar is broadcast to every bin with an all-True mask, so with method 'standard' (A3) and 'ddpo' (A1)
the group reward R equals the scalar exactly and the local credit is identically zero (see train/TRAINING_PREP.md).
"""
from __future__ import annotations

import abc
import contextlib
import hashlib
import importlib.util
import json
import math
import os
import random
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = Path(os.environ.get("STUDY_BASE", HERE.parents[1]))           # the course folder ("B")
TNFT = Path(os.environ.get("TNFT_ROOT", BASE / "TemporalDiffusionNFT"))
BS1770 = Path(os.environ.get("BS1770_PATH", BASE / "final_project/scripts/bs1770.py"))
ADAPTER_VERSION = "study10s_reward_adapter_v1"

LABELS = ("MAIN", "REFERENCE_ONLY", "SYNTHETIC", "STUB")
CROP_PAD_RULES = ("reject", "crop_or_pad_end", "center_crop_or_pad", "official_first_30s")
OFFICIAL_CLIP_LIMIT_S = 30.0   # Robust_RM score.score_audio: read_wave(path, SECONDS = 30.) = first 30 s, no padding


# ----------------------------------------------------------------------------------------------- preprocess
@dataclass(frozen=True)
class PreprocessConfig:
    """Explicit preprocessing. Recorded in info(); a run's resolved config stores it (resume compares it).

    target_sr       resample to this rate (torchaudio sinc, the same call MERT/GCCA uses; scipy fallback)
    channels        'mono' = channel mean; 'stereo' = keep 2 channels (mono input duplicated, >2 refused)
    loudness_norm   True = scale each clip to target_lufs (ITU-R BS.1770-4 integrated loudness); silent
                    clips (-inf LUFS) are left unchanged and flagged
    duration_s      the expected clip length (10.0 in this study)
    crop_pad        'reject'             length must be duration_s within tolerance_samples, else ValueError
                    'crop_or_pad_end'    keep the first duration_s; zero-pad at the end (padding is reported)
                    'center_crop_or_pad' centre crop; symmetric zero padding
                    'official_first_30s' Robust_RM read_wave semantics: keep at most the first 30 s, never pad;
                                         any shorter length is passed through unchanged (duration_s is not used)
    """
    target_sr: int
    channels: str = "mono"
    loudness_norm: bool = False
    target_lufs: float | None = None
    duration_s: float = 10.0
    crop_pad: str = "crop_or_pad_end"
    tolerance_samples: int = 1

    def __post_init__(self):
        if self.target_sr <= 0 or self.duration_s <= 0:
            raise ValueError("target_sr and duration_s must be positive")
        if self.channels not in ("mono", "stereo"):
            raise ValueError(f"channels must be mono or stereo, not {self.channels!r}")
        if self.crop_pad not in CROP_PAD_RULES:
            raise ValueError(f"crop_pad must be one of {CROP_PAD_RULES}")
        if self.loudness_norm and (self.target_lufs is None or not math.isfinite(self.target_lufs)):
            raise ValueError("loudness_norm needs a finite target_lufs")

    @property
    def n_samples(self) -> int:
        return int(round(self.duration_s * self.target_sr))

    def to_dict(self) -> dict:
        return asdict(self)


def _resample(x: np.ndarray, sr: int, target: int) -> np.ndarray:
    """x [B, C, T] float32 -> resampled along the last axis."""
    if sr == target:
        return x
    try:
        import torch
        import torchaudio.functional as AF
        return AF.resample(torch.from_numpy(np.ascontiguousarray(x)), sr, target).numpy()
    except ImportError:  # pragma: no cover - torchaudio is installed in every project environment
        from scipy.signal import resample_poly
        g = math.gcd(sr, target)
        return resample_poly(x, target // g, sr // g, axis=-1).astype(np.float32)


_bs1770 = None


def _loudness_module():
    global _bs1770
    if _bs1770 is None:
        if not BS1770.is_file():
            raise FileNotFoundError(f"BS.1770 implementation not found at {BS1770} (set BS1770_PATH)")
        spec = importlib.util.spec_from_file_location("study10s_bs1770", BS1770)
        _bs1770 = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_bs1770)
    return _bs1770


def preprocess(audio, sample_rate: int, cfg: PreprocessConfig) -> tuple[np.ndarray, list[dict]]:
    """[B, C, T] float32 -> ([B, C', N] float32, per-clip report). Raises on non-finite input or a bad shape."""
    x = np.asarray(audio.detach().cpu().numpy() if hasattr(audio, "detach") else audio, dtype=np.float32)
    if x.ndim != 3 or x.shape[0] < 1 or x.shape[1] < 1 or x.shape[2] < 1:
        raise ValueError(f"expected audio [B, C, T], got shape {x.shape}")
    if not isinstance(sample_rate, (int, np.integer)) or sample_rate <= 0:
        raise ValueError(f"sample_rate must be a positive int, got {sample_rate!r}")
    if not np.isfinite(x).all():
        raise ValueError("audio contains NaN/Inf")
    B, C, T = x.shape
    if cfg.channels == "mono":
        x = x.mean(1, keepdims=True)
    else:
        if C == 1:
            x = np.repeat(x, 2, 1)
        elif C != 2:
            raise ValueError(f"stereo preprocessing refuses {C} channels")
    x = _resample(x, int(sample_rate), cfg.target_sr)
    n, have = cfg.n_samples, x.shape[-1]
    reports = [{"input_samples": T, "input_sr": int(sample_rate), "resampled_samples": have,
                "padded_samples": 0, "cropped_samples": 0, "gain_db": 0.0, "silent": False} for _ in range(B)]
    if cfg.crop_pad == "reject":
        if abs(have - n) > cfg.tolerance_samples:
            raise ValueError(f"clip is {have / cfg.target_sr:.4f} s; this RM requires {cfg.duration_s} s exactly")
    if cfg.crop_pad == "official_first_30s":            # first 30 s, no padding (Robust_RM audio.read_wave)
        lim = int(round(OFFICIAL_CLIP_LIMIT_S * cfg.target_sr))
        if have > lim:
            x = x[..., :lim]
            for r in reports:
                r["cropped_samples"] = have - lim
    elif have > n:
        start = 0 if cfg.crop_pad != "center_crop_or_pad" else (have - n) // 2
        x = x[..., start:start + n]
        for r in reports:
            r["cropped_samples"] = have - n
    elif have < n:
        left = 0 if cfg.crop_pad != "center_crop_or_pad" else (n - have) // 2
        x = np.pad(x, ((0, 0), (0, 0), (left, n - have - left)))
        for r in reports:
            r["padded_samples"] = n - have
    x = np.ascontiguousarray(x, dtype=np.float32)
    if cfg.loudness_norm:
        bs = _loudness_module()
        for i in range(B):
            lufs = bs.integrated_loudness(x[i].T.astype(np.float64), cfg.target_sr)
            if not math.isfinite(lufs):
                reports[i]["silent"] = True
                continue
            g = cfg.target_lufs - lufs
            x[i] *= np.float32(10 ** (g / 20))
            reports[i]["gain_db"] = float(g)
    return x, reports


# ----------------------------------------------------------------------------------------------- determinism
DETERMINISM = {"scope": "per score() call; previous RNG states and backend flags are restored afterwards",
               "seed": "fixed per adapter (python, numpy, torch CPU + CUDA forked/seeded inside the scope)",
               "torch.use_deterministic_algorithms": "True (warn_only) inside the scope",
               "cudnn.deterministic": True, "cudnn.benchmark": False, "tf32": False,
               "CUBLAS_WORKSPACE_CONFIG": "not set by the adapter (process-wide; set it in standalone validation only)"}


@contextlib.contextmanager
def deterministic_scope(seed: int = 0):
    """Deterministic inference WITHOUT leaking into the caller (e.g. the RL trainer): the global python / numpy /
    torch (CPU + CUDA) RNG states and the torch backend flags are saved, set for the RM call, and restored."""
    py_state, np_state = random.getstate(), np.random.get_state()
    try:
        import torch
    except ImportError:  # pragma: no cover
        torch = None
    if torch is None:
        random.seed(seed); np.random.seed(seed % 2**32)
        try:
            yield
        finally:
            random.setstate(py_state); np.random.set_state(np_state)
        return
    flags = (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled(),
             torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark,
             torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    devices = [torch.cuda.current_device()] if torch.cuda.is_available() and torch.cuda.is_initialized() else []
    with torch.random.fork_rng(devices=devices):
        random.seed(seed); np.random.seed(seed % 2**32); torch.manual_seed(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        try:
            yield
        finally:
            torch.use_deterministic_algorithms(flags[0], warn_only=flags[1])
            torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = flags[2], flags[3]
            torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = flags[4], flags[5]
            random.setstate(py_state); np.random.set_state(np_state)


def assert_eval(*modules) -> None:
    """Every (sub)module must be in eval mode; dropout layers are inert only in eval mode."""
    for m in modules:
        if m is None:
            continue
        bad = [n for n, sub in m.named_modules() if sub.training]
        if bad:
            raise RuntimeError(f"RM module(s) in training mode: {bad[:5]}")


def weights_sha256(path) -> str | None:
    """sha256 of a weights file; for a directory, sha256 over sorted (relative path, file sha256) lines."""
    if path is None:
        return None
    p = Path(path)
    if p.is_file():
        h = hashlib.sha256()
        with p.open("rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        return h.hexdigest()
    if p.is_dir():
        lines = [f"{q.relative_to(p).as_posix()} {weights_sha256(q)}" for q in sorted(p.rglob("*")) if q.is_file()]
        return hashlib.sha256("\n".join(lines).encode()).hexdigest()
    raise FileNotFoundError(p)


# ----------------------------------------------------------------------------------------------- base class
class RewardAdapter(abc.ABC):
    name: str = "abstract"
    version: str = "0"
    label: str = "STUB"
    prompt_conditioned: bool = False   # True = score() uses prompts (a missing prompt list is an error)
    higher_is_better: bool = True

    def __init__(self, preprocess_cfg: PreprocessConfig, weights_path=None, seed: int = 0):
        if self.label not in LABELS:
            raise ValueError(self.label)
        self.preprocess_cfg = preprocess_cfg
        self.weights_path = None if weights_path is None else str(weights_path)
        self.seed = int(seed)
        self._sha = None
        self.determinism = dict(DETERMINISM, seed=self.seed)
        self.last_reports: list[dict] = []

    # subclasses: score already-preprocessed audio [B, C', N] at preprocess_cfg.target_sr
    @abc.abstractmethod
    def _score(self, x: np.ndarray, prompts: list[str] | None) -> np.ndarray:
        ...

    def modules(self) -> list:
        """torch modules whose eval() state is checked before every call (override)."""
        return []

    def score(self, audio_batch, sample_rate: int, prompts: list[str] | None = None, strict: bool = True) -> np.ndarray:
        if prompts is not None and len(prompts) != len(audio_batch):
            raise ValueError("one prompt per clip")
        if self.prompt_conditioned and prompts is None:
            raise ValueError(f"{self.name} is prompt-conditioned: pass prompts")
        x, self.last_reports = preprocess(audio_batch, sample_rate, self.preprocess_cfg)
        assert_eval(*self.modules())
        with deterministic_scope(self.seed):
            s = np.asarray(self._score(x, prompts), dtype=np.float64).reshape(-1)
        if s.shape != (x.shape[0],):
            raise RuntimeError(f"{self.name} returned {s.shape}, expected ({x.shape[0]},)")
        if strict and not np.isfinite(s).all():
            raise FloatingPointError(f"{self.name} produced NaN/Inf scores: {s}")
        return s if self.higher_is_better else -s

    def weights_sha256(self) -> str | None:
        if self._sha is None and self.weights_path is not None:
            self._sha = weights_sha256(self.weights_path)
        return self._sha

    def info(self) -> dict:
        return {"name": self.name, "version": self.version, "label": self.label,
                "adapter_version": ADAPTER_VERSION, "weights_path": self.weights_path,
                "weights_sha256": self.weights_sha256(), "preprocess": self.preprocess_cfg.to_dict(),
                "prompt_conditioned": self.prompt_conditioned, "higher_is_better": self.higher_is_better,
                "determinism": self.determinism, "main_line_allowed": self.label == "MAIN"}


# ----------------------------------------------------------------------------------------------- (a) old RM
OLD_RM_SHA256 = "cd81ecea103bab88f10d3e153bb6407dca6125f50696178e676dbc0399ecb2a2"


class OldAIMEMertRM(RewardAdapter):
    """REFERENCE ONLY - the 30-s study's AIME-MERT RM (frozen MERT-v1-330M last layer + MLP head trained by a
    classmate on AIME Music Quality pairs, BT loss; test pairwise acc 0.699 in-distribution). Wraps the existing
    TemporalDiffusionNFT AIMEAdapter. Scalar = masked mean of its per-second rewards (= GCCA's R). A 10-s clip is
    exactly one MERT chunk; bins 0,1,8,9 have truncated pooling windows. Never the main-line RM of this study."""
    name = "old_aime_mert_rm"
    version = "gcca_rm_head_cd81ecea"
    label = "REFERENCE_ONLY"

    def __init__(self, device: str = "cuda", scorer=None, checkpoint=None, seed: int = 0,
                 crop_pad: str = "crop_or_pad_end"):
        import sys
        if str(TNFT) not in sys.path:
            sys.path.insert(0, str(TNFT))
        from tnft.runtime import GCCA          # puts GCCA/src on sys.path
        from tnft.reward import AIMEAdapter
        ck = Path(checkpoint) if checkpoint else GCCA / "outputs/checkpoints/rm/rm_head.pt"
        # MERT's own to_mono_24k: channel mean then torchaudio resample to 24 kHz, no loudness normalisation.
        super().__init__(PreprocessConfig(target_sr=24000, channels="mono", loudness_norm=False, duration_s=10.0,
                                          crop_pad=crop_pad), weights_path=ck if scorer is None else None, seed=seed)
        if scorer is None:
            from gcca.reward_model.scorer import RewardScorer
            scorer = RewardScorer(ck, device=device, expected_sha256=OLD_RM_SHA256)
        self.scorer = scorer
        self.adapter = AIMEAdapter(scorer=scorer)
        for m in self.modules():
            m.eval()

    def modules(self):
        mods = [getattr(self.scorer, "rm", None), getattr(getattr(self.scorer, "encoder", None), "model", None)]
        return [m for m in mods if hasattr(m, "named_modules")]

    def per_second(self, x: np.ndarray):
        import torch
        return self.adapter(torch.from_numpy(x), sample_rate=self.preprocess_cfg.target_sr)

    def _score(self, x, prompts):
        out = self.per_second(x)
        v, m = out.values.double(), out.mask
        if (m.sum(-1) == 0).any():
            raise RuntimeError("a clip has no valid reward bin")
        return ((v * m).sum(-1) / m.sum(-1)).numpy()

    def info(self):
        d = super().info()
        if d["weights_sha256"] is None:
            d["weights_sha256"] = getattr(self.scorer, "sha256", None)
        d.update(note="REFERENCE ONLY: old AIME-MERT RM of the 30-s study; must not be the main-line RM",
                 encoder="m-a-p/MERT-v1-330M@5240c2708a5acaee1007f43fb9735c7dcd0b78c9 (last layer)",
                 training_data="AIME Music Quality train split (6228 pairs), early stop on val; test acc 0.699")
        return d


# ----------------------------------------------------------------------------------------------- (b) mock
class MockRM(RewardAdapter):
    """SYNTHETIC - for unit tests and smoke runs only; carries no information about music quality.

    mode 'rms'            score = -((rms_dBFS - target_db) / 10)^2  (a loudness target; trivially hackable)
    mode 'seeded_random'  score = N(0,1) draw seeded by sha256(seed, quantised audio bytes): identical audio
                          always gets the identical score, different audio gets an unrelated score."""
    name = "mock_rm"
    version = "1"
    label = "SYNTHETIC"

    def __init__(self, mode: str = "rms", seed: int = 0, target_db: float = -20.0,
                 preprocess_cfg: PreprocessConfig | None = None, weights_path=None, prompt_conditioned: bool = False):
        if mode not in ("rms", "seeded_random"):
            raise ValueError(mode)
        self.mode, self.target_db = mode, float(target_db)
        self.prompt_conditioned = prompt_conditioned
        super().__init__(preprocess_cfg or PreprocessConfig(target_sr=16000, channels="mono", duration_s=10.0),
                         weights_path=weights_path, seed=seed)

    def _score(self, x, prompts):
        if self.mode == "rms":
            rms = np.sqrt(np.mean(np.square(x, dtype=np.float64), axis=(1, 2))) + 1e-12
            return -(((20 * np.log10(rms)) - self.target_db) / 10) ** 2
        out = []
        for i, clip in enumerate(x):
            h = hashlib.sha256(f"{self.seed}|".encode())
            h.update(np.round(clip * 2**15).astype(np.int32).tobytes())
            if prompts is not None:
                h.update(prompts[i].encode())
            out.append(np.random.default_rng(int(h.hexdigest()[:16], 16)).standard_normal())
        return np.array(out)

    def info(self):
        d = super().info()
        d.update(mode=self.mode, target_db=self.target_db, note="SYNTHETIC mock RM - not a quality measure")
        return d


# ----------------------------------------------------------------------------------------------- (c) team stub
DELIVERY_CHECKLIST = """TeamRM is not delivered. Confirm ALL of the following on delivery, fill rm/team_rm_fields.json, then run
rm/rm_validation.py --adapter team (checks 1-8) before any A3/A1 run or Best-of-N selection:
 1. Source: who trained it, code repository + commit, contact; how to load it (class, framework, versions).
 2. Format: weight files (paths), their sha256, total size, dtype; required packages and pinned versions.
 3. Licence of the weights, of the encoder backbone and of every training dataset (redistribution? NC?).
 4. Training data: datasets, splits, preference type (pairwise / rating), annotators; overlap with AIME
    (train/val/test), MusicCaps, our policy_train / gradient_eval / frozen_candidate_list prompts.
 5. Input contract: sample rate, mono/stereo, expected length (10 s? windows?), loudness normalisation,
    value range, behaviour on shorter/longer input (crop/pad/reject).
 6. Text conditioning: does it take the prompt? Which text encoder? (train.py does not pass prompts; the
    study wrapper taps the caption - confirm it is wanted.)
 7. Output: one scalar per clip? higher = better? calibrated (probability / logit / unbounded)? range.
 8. Determinism: dropout off in eval(), any stochastic component (augmentation, MC sampling)?
 9. Compute: GPU memory and seconds per 10-s clip on RTX 5070 Ti (it runs inside every RL update).
10. Validation evidence the team already has (held-out accuracy, on which data).
Then fill PreprocessConfig, implement TeamRM._score, set label='MAIN', freeze sha256 (rm_validation.py check 8)."""

TEAM_RM_FIELDS_TEMPLATE = {
    "source": None, "code_repository_commit": None, "format": None, "weights_files": None,
    "weights_sha256": None, "licence_weights": None, "licence_backbone": None, "licence_training_data": None,
    "training_data": None, "preference_type": None, "overlap_with_aime_test": None,
    "overlap_with_study_prompts": None, "input_sample_rate": None, "input_channels": None,
    "input_duration_s": None, "loudness_normalisation": None, "prompt_conditioned": None,
    "output_semantics": None, "higher_is_better": None, "evaluator_version": None,
}


M3_COMMIT = "087c9469983385c6066f32139e672bbfa43f5a62"
M3_SHA256 = "07e44165321f00bb3d8dfe221d4ee342739929268a2a42504bde9294c9a070aa"
TEAM_ADAPTER_REVISION = 2      # 1 = gate_v1 (2026-12-16 00:47): length 'reject', whole-batch encode


class TeamRM(RewardAdapter):
    """The team's delivered RM: Robust_RM M3 (TuneJury MLP 2048->1024->512->256->128->1 on
    [CLAP audio 512 | MERT-v1-330M 1024 | CLAP text 512]); whole-clip scalar, prompt-conditioned.

    Batch wrapper around the OFFICIAL objects only: score.scorer(device) builds the encoders and head exactly as
    score.score_audio() does (same seed, same checksummed assets), robust_rm.features.Encoders.encode() does the
    official audio processing (mono mean; CLAP source->16k->48k + seeded rand_trunc / repeatpad; MERT source->24k,
    last hidden layer mean, CUDA fp16 autocast) and Encoders.text() the CLAP text embedding (official on-disk
    cache). The audio identity (seed of the CLAP crop) is sha256 of the float32 [T, C] waveform, as in
    score_audio(); for clips <= 10 s CLAP does not crop, so the identity has no effect there.
    No loudness normalisation, padding, repetition or other transform is added: the base-class preprocessing is
    the identity (stereo kept, same sample rate).

    Adapter revision 2 (2026-12-16; TEAM_ADAPTER_REVISION, declared in version and info()):
      * length rule 'official_first_30s' (was 'reject' = exactly duration_s +- 1 sample): any length is accepted
        and the first 30 s are kept with no padding, exactly what score.score_audio does (read_wave(path, 30.)).
        A 10.0-s clip is passed through unchanged under both rules.
      * microbatch = 1 (was: the whole score() batch in one official encode call): each clip goes through its own
        official encode/head call, as in score.score_audio, so a clip's score no longer depends on the other
        clips in the batch (rev 1 differed by up to 1.3e-3 between batch-8 and single scoring on the 320-clip pool
        under CUDA fp16 autocast; 6.6e-4 in the gate's 8-clip compat check). A rev-2 score equals the rev-1 score of the same clip scored alone (batch size 1).
      revision 1 behaviour: TeamRM(crop_pad="reject", microbatch=0)."""
    name = "team_m3_robust_rm"
    version = f"robust_rm_{M3_COMMIT[:8]}_M3_adapter_r2"
    label = "MAIN"
    prompt_conditioned = True

    def __init__(self, device: str = "cuda", repo=None, seed: int = 0, duration_s: float = 10.0,
                 sample_rate: int = 48000, check_commit: bool = True, crop_pad: str = "official_first_30s",
                 microbatch: int = 1):
        import subprocess
        import sys
        repo = Path(repo or os.environ.get("ROBUST_RM_REPO", ""))
        if not (repo / "score.py").is_file():
            raise FileNotFoundError(f"ROBUST_RM_REPO does not point at a Robust_RM checkout: {repo!r}")
        ck = repo / "study/checkpoints/M3_best.pt"
        super().__init__(PreprocessConfig(target_sr=int(sample_rate), channels="stereo", loudness_norm=False,
                                          duration_s=duration_s, crop_pad=crop_pad), weights_path=ck, seed=seed)
        self.microbatch = int(microbatch or 0)          # 0 = whole batch in one call (revision 1)
        if self.microbatch < 0:
            raise ValueError("microbatch must be >= 0")
        if self.weights_sha256() != M3_SHA256:
            raise ValueError(f"M3 checkpoint sha256 {self.weights_sha256()} != {M3_SHA256}")
        self.commit = None
        if (repo / ".git").exists():
            self.commit = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
        if check_commit and self.commit != M3_COMMIT:
            raise ValueError(f"Robust_RM checkout is at {self.commit}, expected {M3_COMMIT}")
        if str(repo) not in sys.path:
            sys.path.insert(0, str(repo))
        import score as official                       # Robust_RM/score.py
        from robust_rm.config import resolve_device
        self.official = official
        self.device = resolve_device(device)
        self.store, self.model = official.scorer(self.device)
        self.repo = str(repo)
        self.protocol = dict(self.store.protocol)
        self.profile = {"calls": 0, "clips": 0, "seconds": 0.0, "max_cuda_mem_mb": 0.0}

    def modules(self):
        return [m for m in (self.model, self.store.clap, self.store.mert) if hasattr(m, "named_modules")]

    def score(self, audio_batch, sample_rate: int, prompts: list[str] | None = None, strict: bool = True) -> np.ndarray:
        """Revision 2: score in micro-batches of self.microbatch clips; each micro-batch is a complete base-class
        call (preprocess, eval check, deterministic scope), so the result does not depend on the batch split."""
        m, n = self.microbatch, len(audio_batch)
        if not m or n <= m:
            return super().score(audio_batch, sample_rate, prompts, strict)
        if prompts is not None and len(prompts) != n:
            raise ValueError("one prompt per clip")
        out, reports = [], []
        for i in range(0, n, m):
            out.append(super().score(audio_batch[i:i + m], sample_rate,
                                     None if prompts is None else list(prompts[i:i + m]), strict))
            reports += self.last_reports
        self.last_reports = reports
        return np.concatenate(out)

    def text_vectors(self, prompts):
        return self.store.text(list(prompts))

    def _score(self, x, prompts):
        import time
        import torch
        t0 = time.monotonic()
        sr = self.preprocess_cfg.target_sr
        jobs = []
        for clip in x:                                   # [C, N] -> official [T, C] float32
            wave = np.ascontiguousarray(clip.T, dtype=np.float32)
            identity = hashlib.sha256(wave.astype("<f4", copy=False).tobytes()).hexdigest()
            jobs.append((wave, sr, identity))
        with self.official.SCORING_LOCK:
            audio = self.store.encode(jobs)              # [B, 1536] = [CLAP 512 | MERT 1024]
            text = self.store.text(list(prompts))
            values = np.stack([np.concatenate((audio[i], text[p])) for i, p in enumerate(prompts)]).astype(np.float32)
            if values.shape[1] != 2048:
                raise RuntimeError(f"M3 input has {values.shape[1]} features, expected 2048")
            with torch.inference_mode():
                s = self.model(torch.from_numpy(values).to(self.device)).float().cpu().numpy().reshape(-1)
        self.profile["calls"] += 1
        self.profile["clips"] += len(jobs)
        self.profile["seconds"] += time.monotonic() - t0
        if self.device == "cuda":
            self.profile["max_cuda_mem_mb"] = max(self.profile["max_cuda_mem_mb"],
                                                  torch.cuda.max_memory_allocated() / 2**20)
        return s

    def info(self):
        d = super().info()
        d.update(repo_commit=self.commit, device=self.device, official_protocol=self.protocol,
                 architecture="TuneJury MLP 2048->1024->512->256->128->1 (dropout 0.5, eval mode)",
                 features="CLAP audio 512 (music_audioset_epoch_15_esc_90.14.pt) | MERT-v1-330M last layer mean 1024"
                          " | CLAP text 512", output_semantics="whole-clip scalar, higher is better",
                 team_adapter_revision=TEAM_ADAPTER_REVISION, microbatch=self.microbatch,
                 length_rule=("official: first 30 s kept, no padding (score.score_audio / read_wave)"
                              if self.preprocess_cfg.crop_pad == "official_first_30s" else self.preprocess_cfg.crop_pad))
        return d


DEFAULT_M3_PYTHON = "set-TEAM_RM_SERVER_PYTHON"   # public copy: lab path removed; set the env var


class TeamRMSubprocess(RewardAdapter):
    """Thin client: the same TeamRM (revision 2) runs in the M3 venv as rm/m3_score_server.py, a child process of
    this one on the same GPU (CUDA_VISIBLE_DEVICES is inherited). Used by training processes whose env cannot
    import the official scorer (training venv torch 2.10 / transformers 4.57 / numpy 2, no laion_clap).

    * Audio [B, C, T] float32 + sample rate + prompts go to the server unchanged; ALL preprocessing and scoring
      happen there with the M3-env code, so scores equal the in-process M3-env TeamRM bit for bit.
    * Fails loudly: server start-up failure, death (EOF / broken pipe), a timeout, a protocol error or an
      interruption mid-call (any exception, incl. KeyboardInterrupt) raise and mark the client unusable: every later
      call raises too and the server is killed. A scoring error reported by a live, in-sync server (e.g. NaN input)
      raises for that call only. No value is ever made up. Calls are serialised by a lock.
    * Lifetime: the server exits on stdin EOF (this process closed the pipe or died), on close() (atexit), and via
      PR_SET_PDEATHSIG / a parent watchdog (<= 5 s) if this process is killed, also when a forked child still holds
      the pipe. Build the client in the main thread (PDEATHSIG fires when the creating thread exits).
    * The server env drops PYTHONPATH/PYTHONHOME (no training-env packages leak into the M3 venv),
      LD_PRELOAD/LD_LIBRARY_PATH/VIRTUAL_ENV/CONDA_PREFIX (no training-env native libraries), TF32 overrides and
      CUBLAS_WORKSPACE_CONFIG (the reference M3 scores were made without it).
    Environment: TEAM_RM_SERVER_PYTHON (default DEFAULT_M3_PYTHON), ROBUST_RM_REPO (required),
    TEAM_RM_SERVER_PATH_PREFIX (prepended to PATH for the server, e.g. a dir with the `git` shim on nodes without
    git: TeamRM records the Robust_RM commit with `git rev-parse HEAD`)."""
    name = TeamRM.name
    version = TeamRM.version
    label = "MAIN"
    prompt_conditioned = True
    SERVER_ENV_DROP = ("PYTHONPATH", "PYTHONHOME", "CUBLAS_WORKSPACE_CONFIG", "LD_PRELOAD", "LD_LIBRARY_PATH",
                       "VIRTUAL_ENV", "CONDA_PREFIX", "NVIDIA_TF32_OVERRIDE", "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE")
    MAX_HEADER_BYTES = 1 << 24

    def __init__(self, device: str = "cuda", repo=None, server_python=None, microbatch: int = 1,
                 crop_pad: str = "official_first_30s", path_prefix=None, startup_timeout_s: float = 1800.0,
                 call_timeout_s: float = 1800.0):
        import atexit
        import subprocess
        import threading
        repo = repo or os.environ.get("ROBUST_RM_REPO")
        if not repo:
            raise FileNotFoundError("ROBUST_RM_REPO is not set (Robust_RM checkout for the scoring server)")
        py = server_python or os.environ.get("TEAM_RM_SERVER_PYTHON") or DEFAULT_M3_PYTHON
        if not Path(py).is_file():
            raise FileNotFoundError(f"M3 server interpreter not found: {py}")
        env = dict(os.environ)
        for k in self.SERVER_ENV_DROP:
            env.pop(k, None)
        env.update(PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1", ROBUST_RM_REPO=str(repo))
        prefix = path_prefix or os.environ.get("TEAM_RM_SERVER_PATH_PREFIX")
        if prefix:
            env["PATH"] = str(prefix) + os.pathsep + env.get("PATH", "")
        self.server_cmd = [py, "-u", str(HERE / "m3_score_server.py"), "--repo", str(repo), "--device", device,
                           "--microbatch", str(int(microbatch)), "--crop-pad", crop_pad, "--parent-pid", str(os.getpid())]
        self.call_timeout_s = call_timeout_s
        self._broken = None
        self._rid = 0
        self._lock = threading.Lock()
        self.proc = subprocess.Popen(self.server_cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=None,
                                     env=env, cwd=str(HERE), bufsize=0, close_fds=True)
        atexit.register(self.close)
        os.set_blocking(self.proc.stdin.fileno(), False)    # writes honour the call deadline (poll + partial writes)
        try:
            hdr, _ = self._recv(startup_timeout_s, "start-up")
            if hdr.get("type") != "ready":
                self._fail(f"M3 scoring server failed to start: {hdr.get('error')}\n{hdr.get('traceback', '')}")
            si = hdr["info"]
            mine = weights_sha256(Path(__file__))
            problems = [m for m, ok in (
                (f"weights sha256 {si.get('weights_sha256')}", si.get("weights_sha256") == M3_SHA256),
                (f"team adapter revision {si.get('team_adapter_revision')}", si.get("team_adapter_revision") == TEAM_ADAPTER_REVISION),
                (f"version {si.get('version')}", si.get("version") == TeamRM.version),
                ("server reward_adapter.py differs from the client's",
                 (si.get("server") or {}).get("reward_adapter_sha256") == mine),
            ) if not ok]
            if problems:
                self._fail("M3 scoring server mismatch: " + "; ".join(problems))
            self.server_info = si
            self.server_runtime = hdr.get("runtime", {})    # pid, GPU: volatile, deliberately not in info()
            super().__init__(PreprocessConfig(**si["preprocess"]), weights_path=None, seed=int(si["determinism"]["seed"]))
            self.version = si["version"]
            self.weights_path = si["weights_path"]
            self._sha = si["weights_sha256"]
            self.microbatch = si.get("microbatch")
        except BaseException as e:  # noqa: BLE001 - never leave a half-started server behind
            if not self._broken:
                self._broken = f"start-up: {type(e).__name__}: {e}"
                self._terminate()
            if isinstance(e, Exception) and not isinstance(e, RuntimeError):
                raise RuntimeError(f"M3 scoring server failed to start: {type(e).__name__}: {e}") from e
            raise

    # ---- transport
    def _fail(self, msg: str):
        self._broken = msg
        self._terminate()
        raise RuntimeError(msg)

    def _dead(self, what: str):
        rc = None
        try:
            rc = self.proc.wait(timeout=10)
        except Exception:  # noqa: BLE001
            pass
        self._fail(f"M3 scoring server died during {what} (exit code {rc}); its stderr is in this job's log. "
                   "No score was returned.")

    def _wait_fd(self, fd: int, events: int, deadline: float, what: str, timeout_s: float):
        import select
        p = select.poll()                                  # poll, not select: works for fds >= 1024
        p.register(fd, events | select.POLLERR | select.POLLHUP)
        left = deadline - time.monotonic()
        if left <= 0 or not p.poll(max(1, int(left * 1000))):
            self._fail(f"M3 scoring server timed out during {what} (> {timeout_s} s); server killed")

    def _write_all(self, data: bytes, deadline: float, what: str, timeout_s: float):
        import select
        fd, view = self.proc.stdin.fileno(), memoryview(data)
        try:
            while view:
                self._wait_fd(fd, select.POLLOUT, deadline, what, timeout_s)
                try:
                    view = view[os.write(fd, view[:1 << 20]):]
                except BlockingIOError:
                    continue
        except OSError:                                    # BrokenPipeError etc.: the server is gone
            self._dead(what)

    def _read_exact(self, n: int, deadline: float, what: str, timeout_s: float) -> bytes:
        import select
        fd, buf = self.proc.stdout.fileno(), bytearray()
        while len(buf) < n:
            self._wait_fd(fd, select.POLLIN, deadline, what, timeout_s)
            chunk = os.read(fd, min(n - len(buf), 1 << 22))
            if not chunk:
                self._dead(what)
            buf += chunk
        return bytes(buf)

    def _recv(self, timeout_s: float, what: str, deadline: float | None = None):
        import struct
        deadline = deadline if deadline is not None else time.monotonic() + timeout_s
        hn = struct.unpack("<Q", self._read_exact(8, deadline, what, timeout_s))[0]
        if not 0 < hn <= self.MAX_HEADER_BYTES:
            self._fail(f"M3 scoring server protocol desync during {what}: header length {hn} (did something write "
                       "to the server's stdout?)")
        try:
            hdr = json.loads(self._read_exact(hn, deadline, what, timeout_s).decode("utf-8"))
            n = int(hdr.get("payload_bytes", 0))
        except (ValueError, AttributeError) as e:
            self._fail(f"M3 scoring server protocol desync during {what}: {type(e).__name__}: {e}")
        return hdr, (self._read_exact(n, deadline, what, timeout_s) if n else b"")

    def _call(self, hdr: dict, payload: bytes = b""):
        import struct
        op = hdr.get("op", "call")
        with self._lock:
            if self._broken:
                raise RuntimeError(f"M3 scoring server is unusable: {self._broken}")
            try:
                if self.proc.poll() is not None:
                    self._dead(op)
                self._rid += 1
                deadline = time.monotonic() + self.call_timeout_s
                h = json.dumps(dict(hdr, id=self._rid, payload_bytes=len(payload))).encode("utf-8")
                self._write_all(struct.pack("<Q", len(h)) + h + payload, deadline, op, self.call_timeout_s)
                rep, data = self._recv(self.call_timeout_s, op, deadline)
                if rep.get("id") != self._rid:
                    self._fail(f"M3 scoring server protocol error: reply id {rep.get('id')} != {self._rid}")
            except BaseException as e:  # noqa: BLE001 - incl. KeyboardInterrupt: the pipe may be mid-frame
                if not self._broken:
                    self._broken = f"interrupted during {op}: {type(e).__name__}: {e}"
                    self._terminate()
                raise
        if not rep.get("ok"):                              # complete reply from a live server: stream still in sync
            raise RuntimeError(f"M3 scoring server error: {rep.get('error')}\n{rep.get('traceback', '')}")
        return rep, data

    # ---- adapter interface
    def _score(self, x, prompts):  # pragma: no cover - score() is overridden; preprocessing runs on the server
        raise NotImplementedError

    def score(self, audio_batch, sample_rate: int, prompts: list[str] | None = None, strict: bool = True) -> np.ndarray:
        x = np.ascontiguousarray(audio_batch.detach().cpu().numpy() if hasattr(audio_batch, "detach") else audio_batch,
                                 dtype=np.float32)
        if x.ndim != 3:
            raise ValueError(f"expected audio [B, C, T], got shape {x.shape}")
        if prompts is not None and len(prompts) != len(x):
            raise ValueError("one prompt per clip")
        if prompts is None:
            raise ValueError(f"{self.name} is prompt-conditioned: pass prompts")
        rep, data = self._call({"op": "score", "shape": list(x.shape), "sample_rate": int(sample_rate),
                                "prompts": [str(p) for p in prompts], "strict": bool(strict)},
                               x.astype("<f4", copy=False).tobytes())
        if len(data) != 8 * len(x) or rep.get("n") != len(x):
            self._fail(f"M3 scoring server returned {len(data)} bytes / n={rep.get('n')} for {len(x)} clips")
        s = np.frombuffer(data, dtype="<f8").astype(np.float64)
        self.last_reports = rep.get("reports", [])
        return s

    def info(self) -> dict:
        d = dict(self.server_info)
        d["transport"] = {"kind": "subprocess (rm/m3_score_server.py in the M3 venv)", "client_python": sys.executable,
                          "server_python": self.server_cmd[0]}         # stable: no pid (train10 --resume compares)
        return d

    def close(self):
        if self.proc is None or self.proc.poll() is not None:
            return
        try:
            if not self._broken:
                self._call({"op": "shutdown"})
            self.proc.stdin.close()
            self.proc.wait(timeout=30)
        except Exception:  # noqa: BLE001
            self._terminate()

    def _terminate(self):
        try:
            if self.proc.poll() is None:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=15)
                except Exception:  # noqa: BLE001
                    self.proc.kill()
        except Exception:  # noqa: BLE001
            pass


# ----------------------------------------------------------------------------------------------- train.py bridge
class CaptionTap:
    """Holds the caption of the clip being generated (train.py calls reward_backend(audio[None], sample_rate=sr)
    without the prompt; the study wrapper sets `caption` inside gen.sample / gen.trajectory)."""
    caption: str | None = None


@dataclass
class _TemporalRewards:  # same fields as tnft.reward.TemporalRewards (used if tnft is not importable)
    values: object
    mask: object
    durations: object


class TrainRewardBridge:
    """adapter -> callable(audio [B,C,T] torch, sample_rate, valid_lengths=None) -> TemporalRewards.

    values [B, K] = the clip scalar broadcast to K = ceil(duration_s) bins, mask all True. K matches
    DDPOGenerator.n_blocks = int(duration) (train.py requires len(bounds) == r.shape[-1]) and frame_mass/frame_map
    with credit_resolution_seconds = 1. Under 'standard'/'ddpo' the credit is then exactly the whole-clip scalar."""

    def __init__(self, adapter: RewardAdapter, duration_s: float, tap: CaptionTap | None = None,
                 length_tolerance_s: float = 0.05):
        self.adapter, self.duration_s, self.tap = adapter, float(duration_s), tap
        self.K = int(math.ceil(self.duration_s - 1e-6))
        self.tol = length_tolerance_s
        self.calls = 0

    def __call__(self, audio, sample_rate, valid_lengths=None):
        import torch
        try:
            from tnft.reward import TemporalRewards
        except ImportError:
            TemporalRewards = _TemporalRewards
        if valid_lengths is not None:
            raise ValueError("whole-clip bridge: variable valid lengths are not supported")
        if audio.ndim != 3:
            raise ValueError("Expected audio [B,C,samples]")
        dur = audio.shape[-1] / sample_rate
        if abs(dur - self.duration_s) > self.tol:
            raise ValueError(f"generated clip is {dur:.3f} s, the study expects {self.duration_s} s")
        prompts = None
        if self.adapter.prompt_conditioned:
            if self.tap is None or self.tap.caption is None:
                raise RuntimeError("prompt-conditioned RM but no caption was tapped")
            prompts = [self.tap.caption] * audio.shape[0]
        s = self.adapter.score(audio, int(sample_rate), prompts)
        self.calls += 1
        values = torch.tensor(s, dtype=torch.float32)[:, None].expand(-1, self.K).clone()
        mask = torch.ones(audio.shape[0], self.K, dtype=torch.bool)
        return TemporalRewards(values, mask, torch.full((audio.shape[0],), dur))


def build_adapter(kind: str, **kw) -> RewardAdapter:
    if kind in ("old_aime_reference", "old_aime"):
        return OldAIMEMertRM(**kw)
    if kind in ("mock", "mock_rms"):
        return MockRM(mode="rms", **kw)
    if kind == "mock_random":
        return MockRM(mode="seeded_random", **kw)
    if kind == "team":
        # TEAM_RM_TRANSPORT=subprocess (training jobs in the training venv): the same TeamRM in the M3 venv, as a
        # child process; info()["transport"] records it. Default: in-process TeamRM (M3 venv).
        if os.environ.get("TEAM_RM_TRANSPORT", "inprocess") == "subprocess":
            return TeamRMSubprocess(**kw)
        if os.environ.get("TEAM_RM_TRANSPORT", "inprocess") != "inprocess":
            raise ValueError(f"TEAM_RM_TRANSPORT must be inprocess or subprocess, not {os.environ['TEAM_RM_TRANSPORT']!r}")
        return TeamRM(**kw)
    if kind == "team_subprocess":
        return TeamRMSubprocess(**kw)
    raise ValueError(f"unknown adapter {kind!r}")


if __name__ == "__main__":
    print(json.dumps(MockRM().info(), indent=1))
