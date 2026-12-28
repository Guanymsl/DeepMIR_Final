"""R0-body reward aggregation for the BA-TNFT factorial (RM_ROBUSTNESS.md §5).  NOT DEPLOYED: needs the user's budget
approval, an independent review and controller integration before any submission.

What it does: runs the frozen training script scripts/train.py unchanged, with one change to the per-second rewards
right before credit assignment:
    r[:, 24:30] <- the clip's own 0-23 s mean, weighted with the same temporal mass q that credit_weights uses.
Consequences (tested in test_r0body.py): the clip mean equals the body mean for every sample, so A1 (DDPO) and A3 (NFT)
optimise a body-only aggregate; for double-centered A6 the local credit of the tail seconds is exactly 0, and the tail
frames keep only the global credit.  The trained RM itself is not touched.

Mechanism: tnft.credit.credit_weights is wrapped before scripts/train.py is executed with runpy, so the module-level
`from tnft.credit import credit_weights` in train.py (both the single-group and the multi-prompt paths) binds to the
wrapper.  No file of the training code is modified.
Provenance: the config JSON must contain "reward_transform": "r0_body_v1" (train.py keeps unknown keys in the run
record), otherwise the launcher refuses to start.  Requires 30 complete 1 s bins (credit_resolution_seconds = 1)
with equal temporal mass per bin (checked at every call).
usage: TNFT_CODE=<training code snapshot root> python r0body_train.py --config CFG.json <other train.py arguments>"""
import json
import os
import runpy
import sys
from pathlib import Path

TRANSFORM = "r0_body_v1"
T_BINS, BODY = 30, 24


def r0_body(rewards, mask, mass, normalized_mass):
    """Replace the last T_BINS - BODY bins of every row by that row's q-weighted body mean."""
    if rewards.ndim != 2 or rewards.shape[-1] != T_BINS:
        raise ValueError(f"r0_body expects [group, {T_BINS}] rewards, got {tuple(rewards.shape)}")
    if mask is not None and not bool(mask.bool().all()):
        raise ValueError("r0_body requires complete rewards (all bins valid)")
    import torch
    m = torch.ones_like(rewards, dtype=torch.bool) if mask is None else mask.bool()
    q = normalized_mass(m, mass).to(rewards.dtype)
    # Equal bin mass is required: with unequal mass, credit_weights' row centring (q-weighted) after its column
    # centring (unweighted) shifts every bin of a row, so the tail local credit would not be exactly 0.  The formal
    # runs have equal mass (their temporal-permutation placebo, which checks it, ran without error).
    if not torch.allclose(q, torch.full_like(q, 1.0 / T_BINS)):
        raise ValueError("r0_body_v1 requires equal temporal mass per bin")
    qb = q[:, :BODY]
    body_mean = (qb * rewards[:, :BODY]).sum(-1, keepdim=True) / qb.sum(-1, keepdim=True)
    out = rewards.clone()
    out[:, BODY:] = body_mean
    return out


def install(credit_module):
    """Wrap credit_module.credit_weights in place; returns the original."""
    orig = credit_module.credit_weights

    def credit_weights_r0body(rewards, mask=None, mass=None, *args, **kwargs):
        w, stats = orig(r0_body(rewards, mask, mass, credit_module.normalized_mass), mask, mass, *args, **kwargs)
        if isinstance(stats, dict):
            stats = dict(stats, reward_transform=TRANSFORM)
        return w, stats

    credit_weights_r0body.__wrapped__ = orig
    credit_module.credit_weights = credit_weights_r0body
    return orig


def main(argv):
    code = Path(os.environ.get("TNFT_CODE", ""))
    if not (code / "scripts" / "train.py").exists() or not (code / "tnft" / "credit.py").exists():
        raise SystemExit("set TNFT_CODE to the training code snapshot root")
    if "--config" not in argv:
        raise SystemExit("--config is required (it must declare the reward transform)")
    cfg = json.loads(Path(argv[argv.index("--config") + 1]).read_text())
    if cfg.get("reward_transform") != TRANSFORM:
        raise SystemExit(f'config must contain "reward_transform": "{TRANSFORM}"')
    if cfg.get("credit_resolution_seconds", 1) != 1:
        raise SystemExit("r0_body_v1 requires credit_resolution_seconds = 1")
    sys.path.insert(0, str(code))
    import tnft.credit as credit
    install(credit)
    sys.argv = [str(code / "scripts" / "train.py")] + argv
    runpy.run_path(str(code / "scripts" / "train.py"), run_name="__main__")


if __name__ == "__main__":
    main(sys.argv[1:])
