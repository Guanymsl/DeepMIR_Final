"""Reversed-reward run: the train_variant override `reward_sign: {mode: negate}`.

Every round the advantage step gets -R instead of the G raw rewards R of the prompt; nothing else changes. With the group
z-score the advantages are exactly the negated ones, and with the NFT weight r = clamp(0.5 + clip(A, -5, 5) / 10, 0, 1) the
weight of a clip becomes 1 - r (|A| <= sqrt(G - 1), so for G = 4 neither clip is ever reached).

* No random stream is added or moved: rollout / timestep / noise / prompt / LoRA-init seeds are those of the matched run.
* Raw M3 columns (raw_rewards, reward_mean, reward_std), monitoring and validation keep the true scores; the values the
  advantages were computed from have their own column.
Logged per round (SIGN_FIELDS); verify_run re-derives the used rewards and the advantages from the log."""
from __future__ import annotations

import numpy as np

MODE = "negate"
SIGN_COMPATIBLE = ("seed", "rounds", "reward_sign")         # the only overrides beside it (the matched control's own)
SIGN_FIELDS = ["sign_mode", "sign_reward_used"]


def settings(v, method: str, overrides: dict) -> dict:
    """Validated reward_sign (NFT only, beside seed / rounds only)."""
    if method != "diffusion_nft":
        raise ValueError("reward_sign applies to diffusion_nft only")
    if v != {"mode": MODE}:
        raise ValueError(f"reward_sign must be {{mode: {MODE}}}, got {v!r}")
    bad = sorted(set(overrides) - set(SIGN_COMPATIBLE))
    if bad:
        raise ValueError(f"reward_sign is allowed beside {list(SIGN_COMPATIBLE[:2])} only, got {bad}")
    return {"mode": MODE}


def step(rewards) -> dict:
    """reward_used of a round + its log columns."""
    used = -np.asarray(rewards, dtype=np.float64).reshape(-1)
    return {"reward_used": used, "log": {"sign_mode": MODE, "sign_reward_used": [float(v) for v in used]}}


def _floats(row: dict, k: str) -> list[float]:
    return [float(t) for t in str(row[k]).split(";")]


def log_checks(rows: list[dict], cfg: dict) -> dict:
    """verify_run: every row names the mode, holds the negated raw rewards, and the group z-score of exactly those values as
    advantages. A row that cannot be read fails all three."""
    from algorithms import group_advantages
    eps = float(cfg["train"]["advantage"]["eps"])
    ok = {"mode": bool(rows), "reward_used": bool(rows), "advantages": bool(rows)}
    for x in rows:
        try:
            R, used, adv = (np.array(_floats(x, k)) for k in ("raw_rewards", "sign_reward_used", "advantage_values"))
            ok["mode"] &= x["sign_mode"] == MODE
            ok["reward_used"] &= used.shape == R.shape and bool(np.allclose(used, -R, rtol=0, atol=1e-9))
            want = group_advantages(used, eps)[0].tolist()
            ok["advantages"] &= adv.shape == used.shape and bool(np.allclose(adv, want, rtol=0, atol=1e-6))
        except (KeyError, ValueError, TypeError, IndexError):
            ok = dict.fromkeys(ok, False)
            break
    return ok
