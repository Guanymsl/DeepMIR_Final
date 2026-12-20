"""Expr4 Phase 3 reward scorers: M3 (frozen, unchanged) + official Audiobox Aesthetics CE / PQ, and the calibrated
R0 / R1 / R2 components (ext/p3_math.py). One code path for calibration, training, validation and test.

M3: reward.build_reward(cfg) exactly as every Expr4 stage (team M3 server, original checkpoint and preprocessing, text
= gen_prompt). Never replaced.

Audiobox (official facebook/audiobox-aesthetics, model card license CC-BY-4.0): the vendored official package
audiobox_aesthetics 0.0.4 (AesMultiOutput.from_pretrained on the safetensors snapshot, the official
make_inference_batch: 16 kHz mono, 10-s windows, 10-s hop, zero-padded tail weighted by its length, Normalize.inverse
-> the official 1-10 CE / CU / PC / PQ scale) through the same vendored wrapper (vendor_rm/audiobox_features.py) that
the earlier Expr4 Audiobox evaluations used. Mono = mean of the two channels at the generator rate (48 kHz), then
torchaudio resampling to 16 kHz (the official AesPredictor resamples first and averages after; both are linear, so the
two orders agree up to float rounding). Eval mode, no grad, fp32, autocast disabled, TF32 off (build_policy).
Environment (the controller runtime, no new packages):
    EXPR4_AUDIOBOX_PYLIB     directory holding audiobox_aesthetics/ and vendor_rm/audiobox_features.py
    EXPR4_AUDIOBOX_SNAPSHOT  the HF snapshot directory (config.json, model.safetensors); model.safetensors sha256 pinned
CE / PQ are two heads of ONE model: they are combined into AB_raw before calibration (MATH_CHECKS §4), never treated as
two reward models.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import types
from pathlib import Path

import numpy as np

AB_SHA256 = "a5a3c2412649cc2384ec525ffd5180ce6c4778f43bed6108e0a1303de04d014e"   # model.safetensors (pinned)
AB_AXES = ("CE", "CU", "PC", "PQ")
AB_SR = 16000


def _sha256(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


SITE_FILE = "ext/phase3_site.json"   # under $EXPR4_ROOT on the cluster, not in git (paths only; weights are sha-pinned)


def site_env(name: str) -> str:
    """Environment value `name`, else the same key from $EXPR4_ROOT/ext/phase3_site.json, else ''.

    The controller's shared item environment has no Phase 3 variables; the site file supplies the three Phase 3 paths
    (EXPR4_AUDIOBOX_PYLIB, EXPR4_AUDIOBOX_SNAPSHOT, EXPR4_MUSICCAPS_AUDIO) without a controller change."""
    v = os.environ.get(name)
    if v:
        return v
    root = os.environ.get("EXPR4_ROOT")
    f = Path(root) / SITE_FILE if root else None
    if f is not None and f.is_file():
        return str(json.loads(f.read_text(encoding="utf-8")).get(name) or "")
    return ""


class AudioboxScorer:
    """Official Audiobox Aesthetics per clip -> {"ce", "cu", "pc", "pq"} float64 arrays."""
    label = "audiobox-aesthetics (official)"

    def __init__(self, device: str | None = None, batch_windows: int = 16, pylib=None, snapshot=None):
        import torch
        pylib = Path(pylib or site_env("EXPR4_AUDIOBOX_PYLIB"))
        snapshot = Path(snapshot or site_env("EXPR4_AUDIOBOX_SNAPSHOT"))
        if not (pylib / "audiobox_aesthetics").is_dir() or not (pylib / "vendor_rm" / "audiobox_features.py").is_file():
            raise FileNotFoundError("EXPR4_AUDIOBOX_PYLIB must hold audiobox_aesthetics/ and vendor_rm/audiobox_features.py")
        w = snapshot / "model.safetensors"
        if not w.is_file() or not (snapshot / "config.json").is_file():
            raise FileNotFoundError("EXPR4_AUDIOBOX_SNAPSHOT must hold config.json and model.safetensors")
        self.weights_sha256 = _sha256(w)
        if self.weights_sha256 != AB_SHA256:
            raise RuntimeError(f"Audiobox weights sha256 {self.weights_sha256[:12]} != pinned {AB_SHA256[:12]}")
        for p in (str(pylib), str(pylib / "vendor_rm")):
            if p not in sys.path:
                sys.path.insert(0, p)
        try:
            import rich  # noqa: F401
        except ImportError:       # the vendored utils import tqdm.rich for a progress bar only (same shim as before)
            import tqdm.std
            sys.modules.setdefault("tqdm.rich", types.SimpleNamespace(tqdm=tqdm.std.tqdm))
        import audiobox_features as abf
        abf.AB_ID = str(snapshot)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_windows = int(batch_windows)
        self._e = abf.AudioboxEmbedder(device=self.device, batch_windows=self.batch_windows)
        if self._e.model.training:
            raise RuntimeError("Audiobox model is not in eval mode")
        cfg = json.loads((snapshot / "config.json").read_text(encoding="utf-8"))
        try:
            import audiobox_aesthetics as aa
            ver = getattr(aa, "__version__", None)
        except Exception:  # noqa: BLE001
            ver = None
        self._info = {"name": "audiobox_aesthetics", "label": self.label, "weights_sha256": self.weights_sha256,
                      "snapshot": snapshot.name, "package_version": ver, "device": str(self.device),
                      "batch_windows": self.batch_windows, "precision": cfg.get("precision"),
                      "target_transform": cfg.get("target_transform"),
                      "preprocessing": "mono = channel mean at the generator rate -> torchaudio resample to 16 kHz -> "
                                       "official make_inference_batch(10 s window, 10 s hop) -> length-weighted mean of "
                                       "Normalize.inverse(head outputs)"}

    def score(self, waves, sample_rate: int) -> dict:
        import torch
        x = waves.detach().float().cpu().numpy() if hasattr(waves, "detach") else np.asarray(waves, dtype=np.float32)
        if x.ndim != 3:
            raise ValueError("expected [B, C, T]")
        if not np.isfinite(x).all():
            raise FloatingPointError("non-finite audio")
        mono = [c.mean(axis=0).astype(np.float32) for c in x]
        dev = str(self.device)
        with torch.no_grad(), torch.autocast(device_type="cuda" if dev.startswith("cuda") else "cpu", enabled=False):
            s, _, _ = self._e.embed(mono, int(sample_rate))
        s = s.double().numpy()
        if s.shape != (len(mono), 4) or not np.isfinite(s).all():
            raise FloatingPointError(f"Audiobox returned shape {s.shape} / non-finite scores")
        return {ax.lower(): s[:, i].copy() for i, ax in enumerate(AB_AXES)}

    def info(self) -> dict:
        return dict(self._info)

    def close(self):
        self._e = None


class MockAudiobox:
    """SYNTHETIC CE / PQ for CPU tests and --mock-rm plumbing only (never a result): smooth functions of the clip RMS
    and high-frequency energy, so they depend on the LoRA through the fake audio."""
    label = "SYNTHETIC"

    def score(self, waves, sample_rate: int) -> dict:
        x = waves.detach().double().cpu().numpy() if hasattr(waves, "detach") else np.asarray(waves, dtype=np.float64)
        if not np.isfinite(x).all():
            raise FloatingPointError("non-finite audio")
        rms = np.sqrt(np.mean(x ** 2, axis=(1, 2)))
        hf = np.mean(np.abs(np.diff(x, axis=-1)), axis=(1, 2))
        return {"ce": 5.0 + 20.0 * rms - 3.0 * hf, "cu": 5.0 + rms, "pc": 3.0 + hf, "pq": 6.0 + 10.0 * rms + 50.0 * hf}

    def info(self) -> dict:
        return {"name": "mock_audiobox", "label": self.label, "note": "synthetic; tests and plumbing only"}

    def close(self):
        pass


class P3Scorer:
    """M3 + Audiobox raw scores per clip and, with calibration stats, every Phase 3 component. `score()` returns M3
    (the formal reward interface, used where the trainer code logs `m3`); the arm reward comes from components()."""

    def __init__(self, m3_reward, audiobox, calibration: dict | None = None):
        self.m3, self.ab, self.cal = m3_reward, audiobox, calibration
        self.label = getattr(m3_reward, "label", None)

    def raw(self, waves, sample_rate: int, texts: list[str]) -> dict:
        m3 = np.asarray(self.m3.score(waves, sample_rate, list(texts)), dtype=np.float64).reshape(-1)
        ab = self.ab.score(waves, sample_rate)
        out = {"m3": m3, **{k: np.asarray(v, dtype=np.float64).reshape(-1) for k, v in ab.items()}}
        n = {k: v.size for k, v in out.items()}
        if len(set(n.values())) != 1 or m3.size != len(texts):
            raise ValueError(f"score counts differ: {n}")
        return out

    def components(self, waves, sample_rate: int, texts: list[str]) -> dict:
        from ext import p3_math as M
        if self.cal is None:
            raise RuntimeError("components() needs the calibration statistics")
        r = self.raw(waves, sample_rate, texts)
        c = M.components(r["m3"], r["ce"], r["pq"], self.cal["stats"])
        c.update(cu=r["cu"], pc=r["pc"])
        return c

    def score(self, waves, sample_rate: int, prompts: list[str]) -> np.ndarray:
        return np.asarray(self.m3.score(waves, sample_rate, list(prompts)), dtype=np.float64)

    def info(self) -> dict:
        return {"name": "p3_scorer", "m3": self.m3.info() if hasattr(self.m3, "info") else None,
                "audiobox": self.ab.info() if hasattr(self.ab, "info") else None,
                "calibration_sha256": (self.cal or {}).get("_sha256")}

    def close(self):
        for x in (self.m3, self.ab):
            if hasattr(x, "close"):
                x.close()


def build_scorer(cfg: dict, calibration: dict | None, mock: bool = False, device: str | None = None) -> P3Scorer:
    import reward as RW
    m3 = RW.build_reward(cfg, mock=mock)
    ab = MockAudiobox() if mock else AudioboxScorer(device=device)
    return P3Scorer(m3, ab, calibration)


def load_calibration(path, want_sha256: str | None = None) -> dict:
    """calibration.json by path (+ sha256 check when pinned). Refuses a calibration with problems (prereg §3)."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"calibration file {p} not found (run the P3_CAL item first)")
    sha = _sha256(p)
    if want_sha256 and sha != want_sha256:
        raise RuntimeError(f"calibration sha256 {sha[:12]} != pinned {str(want_sha256)[:12]}")
    cal = json.loads(p.read_text(encoding="utf-8"))
    if cal.get("problems"):
        raise RuntimeError(f"calibration has problems (prereg §3 abort): {cal['problems']}")
    for k in ("m3", "ce", "pq", "ab_raw"):
        st = (cal.get("stats") or {}).get(k) or {}
        if not all(isinstance(st.get(x), (int, float)) for x in ("mean", "std")):
            raise RuntimeError(f"calibration lacks {k} mean / std")
    cal["_sha256"] = sha
    return cal
