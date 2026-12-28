"""M3 reward for Expr4 (owner: trainer).

M3 = Robust_RM (github.com/Guanymsl/Robust_RM) commit 087c9469, checkpoint study/checkpoints/M3_best.pt
(sha256 07e44165...). It is scored only through the OFFICIAL objects (score.scorer / Encoders.encode / the TuneJury
head) via the reviewed adapter research/study10s/rm/reward_adapter.py (TeamRM revision 2, microbatch 1), which runs
in the M3 env as a child process (TEAM_RM_TRANSPORT=subprocess, rm/m3_score_server.py). M3 is frozen: eval mode, no
grad (inference_mode on the server), weights checked by sha256 at start-up, never optimised. Licence fields of the
repo / weights are unconfirmed (gate NOT_ACCEPTED); this is recorded in info(), not resolved.

Interface used by train.py / inference.py:
    r = build_reward(cfg)          # M3Reward, or MockReward for tests / plumbing runs
    r.score(waves [B, C, T] float32, sample_rate, prompts) -> np.ndarray [B] float64 (higher is better)
    r.info() -> dict (stable fields; part of the run record)     r.close()
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

from common import REPO

ADAPTER_DIR = Path(os.environ.get("EXPR4_RM_ADAPTER_DIR") or REPO / "research" / "study10s" / "rm")


class M3Reward:
    label = "MAIN"

    def __init__(self, cfg: dict, device: str = "cuda"):
        rc = cfg["train"]["reward"]
        if rc["kind"] != "m3":
            raise ValueError("M3Reward needs train.reward.kind = m3")
        os.environ["TEAM_RM_TRANSPORT"] = rc["transport"]
        if str(ADAPTER_DIR) not in sys.path:
            sys.path.insert(0, str(ADAPTER_DIR))
        import reward_adapter as ra
        self.adapter = ra.build_adapter("team", device=device)
        info = self.adapter.info()
        problems = [k for k, ok in (
            ("label", info.get("label") == "MAIN"),
            ("weights_sha256", info.get("weights_sha256") == rc["weights_sha256"]),
            ("repo_commit", info.get("repo_commit") == rc["commit"]),
            ("version", info.get("version") == rc["version"]),
        ) if not ok]
        freeze = REPO / rc["freeze_file"]
        if freeze.is_file():
            pin = json.loads(freeze.read_text(encoding="utf-8"))["adapter_info"]
            if info.get("preprocess") != pin["preprocess"]:
                problems.append("preprocess differs from the frozen pin")
            if info.get("official_protocol") != pin.get("official_protocol"):
                problems.append("official_protocol (encoder hashes) differs from the frozen pin")
        else:
            problems.append(f"freeze pin {rc['freeze_file']} missing")
        if problems:
            self.close()
            raise RuntimeError(f"M3 differs from the Expr4 pin: {problems}")
        self.adapter_sha256 = hashlib.sha256((ADAPTER_DIR / "reward_adapter.py").read_bytes()).hexdigest()
        self.licence_gate = rc["licence_gate"]

    def score(self, waves, sample_rate: int, prompts: list[str]) -> np.ndarray:
        s = np.asarray(self.adapter.score(waves, int(sample_rate), list(prompts), strict=True), dtype=np.float64)
        if s.shape != (len(prompts),) or not np.isfinite(s).all():
            raise FloatingPointError(f"M3 returned {s!r}")
        return s

    def info(self) -> dict:
        i = dict(self.adapter.info())
        i.pop("weights_path", None)                      # site path, not part of the identity
        tr = dict(i.get("transport") or {})
        tr.pop("client_python", None)
        tr.pop("server_python", None)
        i["transport"] = tr
        return {**i, "expr4_reward": "M3Reward", "reward_adapter_sha256": self.adapter_sha256,
                "licence_gate": self.licence_gate, "frozen": "eval mode, inference_mode, sha256-pinned, never optimised"}

    def close(self):
        c = getattr(getattr(self, "adapter", None), "close", None)
        if c:
            c()


class MockReward:
    """SYNTHETIC reward for CPU tests and plumbing runs only (never a result). Deterministic in the audio bytes and
    the prompt: closeness of the clip RMS to a prompt-dependent target, plus a tiny spectral term."""
    label = "SYNTHETIC"

    def __init__(self, cfg: dict | None = None, device: str = "cpu"):
        self.calls = 0

    def score(self, waves, sample_rate: int, prompts: list[str]) -> np.ndarray:
        x = waves.detach().cpu().numpy() if hasattr(waves, "detach") else np.asarray(waves)
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 3 or len(prompts) != len(x):
            raise ValueError("expected [B, C, T] and one prompt per clip")
        if not np.isfinite(x).all():
            raise FloatingPointError("non-finite audio")
        self.calls += 1
        out = []
        for clip, p in zip(x, prompts):
            target = 0.05 + 0.1 * (int(hashlib.sha256(p.encode()).hexdigest()[:4], 16) / 65535)
            rms = float(np.sqrt(np.mean(clip ** 2)))
            hf = float(np.mean(np.abs(np.diff(clip, axis=-1)))) if clip.shape[-1] > 1 else 0.0
            out.append(-abs(rms - target) * 10 + 0.1 * hf)
        return np.asarray(out, dtype=np.float64)

    def info(self) -> dict:
        return {"name": "mock_reward", "label": self.label, "note": "synthetic; tests and plumbing only"}

    def close(self):
        pass


def build_reward(cfg: dict, device: str = "cuda", mock: bool = False):
    kind = "mock" if mock else cfg["train"]["reward"]["kind"]
    if kind == "m3":
        return M3Reward(cfg, device=device)
    if kind == "mock":
        return MockReward(cfg, device=device)
    raise ValueError(f"unknown reward kind {kind!r}")
