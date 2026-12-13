"""Window-level (temporal) rewards for ddpo_temporal_train.py.

temporal_reward(name, sc, mono, sr, win, hop, n_win) -> (n_clips, n_win) float64: the reward of
window w = [w*hop, w*hop + win) s of every clip (credit_assignment.py: time layout).

  rm_ab      the DDPO reward (scorers.Scorers 'rm_ab', MusicPrefs RM v2) on each window, with the
             same maths as Scorers.__call__ (Audiobox zero-pads windows < 10 s with a mask).
             The RM was trained on whole clips, so a window shorter than 10 s is out of its
             training distribution (notes/ssm_check.md, check 1).
  rms_split  synthetic sanity reward, no model: window loudness (dB, floored at -60) counted +
             for a window centred before the clip centre, - after it, 0 on it. Its clip-level mean
             is "first half louder than the second", a target that lives in time segments.

A learned temporal reward model plugs in here: a function (sc, wins, sr, centres_s, mid_s) ->
(len(wins),) and its name in REWARDS; ddpo_temporal_train.py --temporal-reward <name> uses it.
"""
from __future__ import annotations

import numpy as np
import torch

from scorers import audiobox_features, signal_stats

RMS_FLOOR_DB = -60.0


def cut(w: np.ndarray, sr: int, win: float, hop: float, n_win: int) -> list[np.ndarray]:
    """n_win windows of `win` s every `hop` s from t = 0. The decoder output may be a few samples
    short of the nominal duration; the last window may then be up to 1 % short (Audiobox masks
    padding; rms uses the samples present). Anything shorter is an error, not silently skipped."""
    L, H = int(round(win * sr)), int(round(hop * sr))
    need = (n_win - 1) * H + L
    if len(w) < need - L // 100:
        raise ValueError(f"clip of {len(w)} samples, {n_win} windows of {win}s / hop {hop}s need {need}")
    return [w[i * H:i * H + L] for i in range(n_win)]


@torch.no_grad()
def rm_ab_windows(sc, wins, sr, centres_s, mid_s):
    scores, e_in, e_pen = sc.ab.embed(wins, sr)
    x = audiobox_features(scores, e_in, e_pen, sc.ab_feature).to(sc.device)
    return sc.ab_head(x).float().cpu().numpy().reshape(-1)


def rms_split(sc, wins, sr, centres_s, mid_s):
    db = np.array([max(RMS_FLOOR_DB, signal_stats(w, sr)[0]) for w in wins])
    return np.sign(mid_s - np.asarray(centres_s)) * db


REWARDS = {"rm_ab": rm_ab_windows, "rms_split": rms_split}
TEMPORAL = tuple(REWARDS)


def temporal_reward(name: str, sc, mono, sr: int, win: float, hop: float, n_win: int) -> np.ndarray:
    """(n_clips, n_win) window rewards of mono clips (1-D float32 arrays), one batched call."""
    wins = [x for w in mono for x in cut(w, sr, win, hop, n_win)]
    centres = np.tile(np.arange(n_win) * hop + win / 2, len(mono))
    mid = ((n_win - 1) * hop + win) / 2
    r = np.asarray(REWARDS[name](sc, wins, sr, centres, mid), np.float64)
    return r.reshape(len(mono), n_win)
