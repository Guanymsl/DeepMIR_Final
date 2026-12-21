"""Prompt sampling (Study 7) and adaptive group size (Study 4) of the Expr4 extension (PREREG section 2).

Both are small deterministic state machines: their state is saved in every training checkpoint (to_dict / from_dict)
and every random draw comes from a per-round seeded generator, so a resumed run draws exactly what an uninterrupted
run draws.

Prompt sampling (200 rounds, drawn from the n = 200 formal train prompts with replacement; sampler RNG
numpy.default_rng(seed_for("expr4x_ps", round))):
  uniform     p_i = 1/n
  difficulty  p = 0.8 softmax(-mu / tau) + 0.2 uniform
              mu_i: the prompt's EMA mean reward (weight 0.5 on the newest round; first visit = that round's mean);
              an unseen prompt takes the global mean; tau = running global reward std (population std of every
              individual reward so far). Importance weight w = clip((1/n)/p_i, 0.2, 5), normalised to mean 1 within the
              run ONLINE: divided by the running mean of the clipped weights of rounds 1..r (the current one included).
  progress    p = 0.8 softmax(prog / tau_p) + 0.2 uniform
              prog_i = |mean of the last visit - mean of the visit before|; an unseen or once-seen prompt takes the 90th
              percentile of the defined prog values; tau_p = running std of the progress term (population std of every
              prog value observed so far: one value each time a prompt with >= 2 visits is updated). No IW.
  Whenever tau (tau_p) is undefined (< 2 observations) or 0, or no prompt has a defined term yet, the softmax part is
  uniform, so p is uniform.

Adaptive G (two-stage): draw 2 clips; expand by 6 more (G = 8) if |R1 - R2| >= the running median of the previous
rounds' |R1 - R2| (the first 10 rounds always expand); group_std on the realised group. Stop at 800 rollouts (clips);
at most 400 rounds. An expansion that would exceed the budget is not made (every group has 2 or 8 clips, and the run
ends at exactly 800 clips because every group size is even).
"""
from __future__ import annotations

import math

import numpy as np

from common import seed_for

SAMPLERS = ("uniform", "difficulty", "progress")


class Welford:
    """Running population mean / std (numerically stable, exactly reproducible from its saved state)."""

    def __init__(self, n: int = 0, mean: float = 0.0, m2: float = 0.0):
        self.n, self.mean, self.m2 = int(n), float(mean), float(m2)

    def add(self, x: float) -> None:
        self.n += 1
        d = float(x) - self.mean
        self.mean += d / self.n
        self.m2 += d * (float(x) - self.mean)

    @property
    def std(self) -> float | None:
        return math.sqrt(max(self.m2 / self.n, 0.0)) if self.n >= 2 else None

    def to_dict(self) -> dict:
        return {"n": self.n, "mean": self.mean, "m2": self.m2}

    @classmethod
    def from_dict(cls, d: dict | None) -> "Welford":
        return cls(**(d or {}))


def softmax(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    e = np.exp(z - z.max())
    return e / e.sum()


class PromptSampler:
    def __init__(self, kind: str, n: int, *, mix: float = 0.8, ema: float = 0.5, quantile: float = 90.0,
                 iw_clip=(0.2, 5.0), seed_tag: str = "expr4x_ps", state: dict | None = None):
        if kind not in SAMPLERS:
            raise ValueError(f"unknown prompt sampler {kind!r}; known: {SAMPLERS}")
        self.kind, self.n, self.mix, self.ema, self.quantile = kind, int(n), float(mix), float(ema), float(quantile)
        self.iw_lo, self.iw_hi = float(iw_clip[0]), float(iw_clip[1])
        self.seed_tag = seed_tag
        s = state or {}
        self.mu = list(s.get("mu") or [None] * self.n)                     # difficulty EMA per prompt
        self.visits = [list(v) for v in (s.get("visits") or [[] for _ in range(self.n)])]   # last two visit means
        self.glob = Welford.from_dict(s.get("glob"))                       # every individual reward
        self.prog = Welford.from_dict(s.get("prog"))                       # every observed progress value
        self.iw_sum, self.iw_count = float(s.get("iw_sum", 0.0)), int(s.get("iw_count", 0))
        self.counts = list(s.get("counts") or [0] * self.n)
        if len(self.mu) != self.n or len(self.visits) != self.n:
            raise ValueError("sampler state does not match the prompt pool size")

    # ------------------------------------------------------------------ probabilities
    def probs(self) -> np.ndarray:
        u = np.full(self.n, 1.0 / self.n)
        if self.kind == "uniform":
            return u
        if self.kind == "difficulty":
            tau = self.glob.std
            if tau is None or tau == 0.0:
                return u
            gm = self.glob.mean
            mu = np.array([gm if m is None else m for m in self.mu], dtype=np.float64)
            p = self.mix * softmax(-mu / tau) + (1 - self.mix) * u
        else:
            defined = [abs(v[-1] - v[-2]) for v in self.visits if len(v) >= 2]
            tau = self.prog.std
            if not defined or tau is None or tau == 0.0:
                return u
            fill = float(np.percentile(np.asarray(defined, dtype=np.float64), self.quantile))
            term = np.array([abs(v[-1] - v[-2]) if len(v) >= 2 else fill for v in self.visits], dtype=np.float64)
            p = self.mix * softmax(term / tau) + (1 - self.mix) * u
        return p / p.sum()

    def draw(self, r: int) -> tuple[int, np.ndarray]:
        p = self.probs()
        rng = np.random.default_rng(seed_for(self.seed_tag, r))
        return int(rng.choice(self.n, p=p)), p

    def importance_weight(self, p_i: float) -> tuple[float, float]:
        """(clipped raw weight, weight normalised by the running mean of the clipped weights, this round included).
        Advances the running mean: call exactly once per round, difficulty sampling only."""
        w = min(max((1.0 / self.n) / float(p_i), self.iw_lo), self.iw_hi)
        self.iw_sum += w
        self.iw_count += 1
        return w, w / (self.iw_sum / self.iw_count)

    # ------------------------------------------------------------------ statistics
    def update(self, i: int, rewards) -> None:
        R = np.asarray(rewards, dtype=np.float64).reshape(-1)
        m = float(R.mean())
        for x in R:
            self.glob.add(float(x))
        self.mu[i] = m if self.mu[i] is None else self.ema * m + (1 - self.ema) * self.mu[i]
        self.visits[i] = (self.visits[i] + [m])[-2:]
        self.counts[i] += 1
        if len(self.visits[i]) >= 2:
            self.prog.add(abs(self.visits[i][-1] - self.visits[i][-2]))

    @staticmethod
    def summary(p: np.ndarray) -> dict:
        n = len(p)
        ent = float(-(p * np.log(p)).sum())
        return {"entropy": ent, "kl_to_uniform": float(math.log(n) - ent), "p_max": float(p.max()), "p_min": float(p.min())}

    def to_dict(self) -> dict:
        return {"mu": list(self.mu), "visits": [list(v) for v in self.visits], "glob": self.glob.to_dict(),
                "prog": self.prog.to_dict(), "iw_sum": self.iw_sum, "iw_count": self.iw_count, "counts": list(self.counts)}


class TwoStageG:
    """Adaptive group size (two-stage). decide() is called after the first stage of round r has been scored."""

    def __init__(self, first: int = 2, expand_to: int = 8, warmup: int = 10, budget: int = 800, max_rounds: int = 400,
                 state: dict | None = None):
        if not (2 <= first < expand_to):
            raise ValueError("two-stage G needs 2 <= first < expand_to")
        self.first, self.expand_to, self.warmup = int(first), int(expand_to), int(warmup)
        self.budget, self.max_rounds = int(budget), int(max_rounds)
        self.gaps = list((state or {}).get("gaps") or [])

    def threshold(self) -> float | None:
        return float(np.median(np.asarray(self.gaps, dtype=np.float64))) if self.gaps else None

    def decide(self, r: int, first_rewards, used_before: int) -> dict:
        """first_rewards: the 2 first-stage rewards; used_before: clips generated before this round. Records the gap."""
        R = np.asarray(first_rewards, dtype=np.float64).reshape(-1)
        if R.size != 2 or self.first != 2:
            raise ValueError("the PREREG two-stage rule is defined on |R1 - R2| of 2 first-stage clips")
        gap = float(abs(R[0] - R[1]))
        thr = self.threshold()
        want = r <= self.warmup or (thr is not None and gap >= thr)
        fits = used_before + self.expand_to <= self.budget
        self.gaps.append(gap)
        return {"gap": gap, "threshold": thr, "want_expand": bool(want), "expand": bool(want and fits),
                "budget_blocked": bool(want and not fits)}

    def exhausted(self, used: int, rounds: int) -> bool:
        return used + self.first > self.budget or rounds >= self.max_rounds

    def to_dict(self) -> dict:
        return {"gaps": list(self.gaps)}
