"""Shuffled-reward control (docs/SHUFFLE_CONTROL_PREREG.md): the train_variant override `reward_shuffle: {mode: within_prompt}`.

Every round the G raw rewards of the prompt are handed to the advantage step in a uniformly random order (the identity is
allowed), so each clip is trained on a score that carries no information about that clip, while the multiset of rewards,
hence the group mean / std and the set of advantages, is the one of the true rewards of the same clips.

* The order is drawn from its own stream, numpy default_rng(seed_for(TAG, run seed, round)). It shares no state with the
  rollout / timestep / noise / prompt / LoRA-init seeds, so those stay the ones of the matched informative run, and it is
  a pure function of (run seed, round): a resumed run redraws the same orders without any checkpoint state.
* A uniform permutation, not a derangement: for a permutation drawn uniformly the expected correlation between the used
  and the true reward is 0; excluding fixed points would make it -1 / (G - 1), a reversed reward.
* Raw M3 columns (raw_rewards, reward_mean, reward_std), monitoring and validation keep the true scores.
Logged per round (SHUF_FIELDS); verify_run re-derives the order, the used rewards and the advantages from the log."""
from __future__ import annotations

import math

import numpy as np

import common as C

MODE = "within_prompt"
TAG = "expr4x_reward_shuffle"
SHUF_COMPATIBLE = ("seed", "rounds", "reward_shuffle")      # the only overrides beside it (the matched control's own)
SHUF_FIELDS = ["shuf_mode", "shuf_perm", "shuf_reward_used", "shuf_corr"]


def settings(v, method: str, overrides: dict) -> dict:
    """Validated reward_shuffle (NFT only, beside seed / rounds only)."""
    if method != "diffusion_nft":
        raise ValueError("reward_shuffle applies to diffusion_nft only")
    if v != {"mode": MODE}:
        raise ValueError(f"reward_shuffle must be {{mode: {MODE}}}, got {v!r}")
    bad = sorted(set(overrides) - set(SHUF_COMPATIBLE))
    if bad:
        raise ValueError(f"reward_shuffle is pre-registered beside {list(SHUF_COMPATIBLE[:2])} only, got {bad}")
    return {"mode": MODE}


def run_seed(cfg: dict) -> int:
    """The run seed of a resolved config (train.ext.seed when it differs from the formal one, else the formal seed)."""
    salt = (cfg["train"].get("ext") or {}).get("seed")
    return int(cfg["seed"] if salt is None else salt)


def permutation(seed: int, r: int, G: int) -> list[int]:
    """Order of round r: clip k is trained on the reward of clip perm[k]."""
    return np.random.default_rng(C.seed_for(TAG, int(seed), int(r))).permutation(int(G)).tolist()


def correlation(used, true) -> float:
    a, b = np.asarray(used, dtype=np.float64), np.asarray(true, dtype=np.float64)
    a, b = a - a.mean(), b - b.mean()
    d = math.sqrt(float(a @ a) * float(b @ b))
    return float(a @ b) / d if d > 0 else float("nan")


def step(rewards, seed: int, r: int) -> dict:
    """reward_used of round r + its log columns."""
    R = np.asarray(rewards, dtype=np.float64).reshape(-1)
    perm = permutation(seed, r, len(R))
    used = R[perm]
    return {"reward_used": used,
            "log": {"shuf_mode": MODE, "shuf_perm": perm, "shuf_reward_used": [float(v) for v in used],
                    "shuf_corr": correlation(used, R)}}


def _floats(row: dict, k: str) -> list[float]:
    return [float(t) for t in str(row[k]).split(";")]


def log_checks(rows: list[dict], cfg: dict) -> dict:
    """verify_run / smoke: every row holds the order of its (seed, round), the raw rewards in that order, and the group
    z-score of exactly those values as advantages."""
    from algorithms import group_advantages
    tc = cfg["train"]
    seed = run_seed(cfg)
    order = used_ok = adv_ok = bool(rows)
    for x in rows:
        try:
            R, used = np.array(_floats(x, "raw_rewards")), np.array(_floats(x, "shuf_reward_used"))
            perm = [int(v) for v in _floats(x, "shuf_perm")]
            if x["shuf_mode"] != MODE or perm != permutation(seed, int(x["round"]), len(R)):
                order = False
                continue
            if not (used.shape == R.shape and np.allclose(used, R[perm], rtol=0, atol=1e-9)):
                used_ok = False
                continue
            adv = group_advantages(used, float(tc["advantage"]["eps"]))[0].tolist()
            if not np.allclose(_floats(x, "advantage_values"), adv, rtol=0, atol=1e-6):
                adv_ok = False
        except (KeyError, ValueError, TypeError, IndexError):
            order = False
    return {"order": order, "reward_used": used_ok, "advantages": adv_ok}
