"""Expr4 algorithms: the ACE-Step policy wrapper, DDPO (A1) and DiffusionNFT (A3).

Both objectives reuse the reviewed implementations in temporal_nft/tnft/ (tnft.objective.nft_loss, tnft.ddpo.ppo_loss,
tnft.generator.NFTGenerator, tnft.ddpo.DDPOGenerator) and the teammates' GCCA GuidedPolicy (ACE-Step 1.5 loading,
LoRA injection, Flow-SDE transition and log-probabilities). Those files are imported unmodified; their sha256 must
equal the reviewed hashes below (the Phase 22 review, research/study10s/train/train10.py REVIEWED_SOURCES).
"""
from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

from common import REPO

TNFT_ROOT = Path(os.environ.get("TNFT_ROOT") or REPO / "temporal_nft").resolve()
REVIEWED_TNFT = {
    "tnft/__init__.py": "537b84b42227a6e883536daeaf85c456796679c348e4d0973f7c11788f2abb0d",
    "tnft/ddpo.py": "7d946044045e47d03937e99f36747a944d0dfce4ba7d7892b2d407735acf92d2",
    "tnft/generator.py": "0ea7bd8162b104110dd7e838ab68b825d71fd4e5c460cf647bb8c939ebb2a83d",
    "tnft/objective.py": "ca4c737f4e96b3e97b7021a9583f7b105fa75223404f87b0454abfdb29400d8d",
    "tnft/runtime.py": "eefa147617243ea7c62dc187ee1b6e6eb2640b365639401e8f3ec8f472c54d10",
}


class NonRetryableError(RuntimeError):
    """A failure that a plain resume would repeat (non-finite values, replay inconsistency, collapse)."""
    retry_allowed = False


def group_advantages(rewards, eps: float):
    """Group-relative advantage shared by A1 and A3 (official DiffusionNFT / Flow-GRPO form, the tnft credit
    'standard' with a whole-clip reward): A_i = (R_i - mean R) / (population std R + eps), float32.
    With std = 0 every R_i - mean R is exactly 0, so A = 0 (no division by zero). Returns (A, std, zero_var)."""
    import torch
    R = torch.as_tensor(rewards, dtype=torch.float32).reshape(-1)
    if R.numel() < 2 or not torch.isfinite(R).all():
        raise NonRetryableError(f"need >= 2 finite rewards, got {R.tolist()}")
    std = R.std(unbiased=False)
    return (R - R.mean()) / (std + eps), float(std), bool(std == 0)


def tnft_hashes() -> dict:
    return {k: hashlib.sha256((TNFT_ROOT / k).read_bytes()).hexdigest() for k in REVIEWED_TNFT}


def setup_paths(check: bool = True) -> dict:
    """Put temporal_nft/ on sys.path (tnft.runtime then adds $GCCA_ROOT/src) and verify the reviewed hashes."""
    if not os.environ.get("GCCA_ROOT"):
        raise RuntimeError("GCCA_ROOT is not set (the teammates' GCCA project: src/gcca, configs/, ACE-Step checkout)")
    if str(TNFT_ROOT) not in sys.path:
        sys.path.insert(0, str(TNFT_ROOT))
    h = tnft_hashes()
    bad = sorted(k for k, v in h.items() if v != REVIEWED_TNFT[k])
    if check and bad:
        raise RuntimeError(f"temporal_nft files differ from the reviewed versions: {bad} (a new review is needed)")
    import tnft.runtime  # noqa: F401  (puts $GCCA_ROOT/src on sys.path, as scripts/train.py does first)
    return h
