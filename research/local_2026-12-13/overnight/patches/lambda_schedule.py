"""Proposed (NOT integrated) lambda schedule for the temporal-credit strength, for Codex review.

lambda_from_history(update, dev_history, spec, base) is a pure function of the update index and
the reference deviations already logged for updates 1..update (train_log.jsonl rows), so a resumed
run recomputes exactly the same schedule from its log. spec=None returns base (current behaviour).

spec kinds
  {"kind": "switch", "at": 320, "after": 0.0}
      base for updates < at, then `after`.
  {"kind": "linear", "start": 320, "span": 80, "after": 0.0}
      base until start, then linear to `after` over `span` updates.
  {"kind": "dev_trigger", "k": 4.0, "baseline_updates": 80, "ema": 0.95, "span": 80, "after": 0.0,
   "max_at": null}
      Trigger at the first update u > baseline_updates where EMA(ema) of the logged reference
      deviation exceeds k x mean(deviation over the first baseline_updates updates); then linear
      to `after` over `span` updates. max_at (optional) forces the trigger no later than that update.

Evidence for the defaults (overnight E9, offline, 10 paired seeds of the budget-2560 runs):
dev_x4 fired at updates 259-301 in every A6 run, before the A6-A3 body-reward peak (278-425) in
9/10 seeds; never before update 452 in A3 or A6_perm runs. This is an offline replay of logged
training rewards: whether annealing at that point keeps the early body gain is exactly what the
GPU run has to show.
"""
from __future__ import annotations

from typing import Optional, Sequence


def dev_trigger_update(dev_history: Sequence[Optional[float]], k=4.0, baseline_updates=80, ema=0.95):
    """First update (1-based, as logged) whose deviation EMA exceeds k x baseline, or None.
    dev_history[i] is the deviation logged for update i+1; None entries are skipped (EMA held)."""
    vals = [d for d in dev_history[:baseline_updates] if d is not None]
    if len(dev_history) <= baseline_updates or len(vals) < baseline_updates // 2:
        return None
    base = sum(vals) / len(vals)
    if base <= 0:
        return None
    m = None
    for i, d in enumerate(dev_history):
        if d is None:
            continue
        m = d if m is None else ema * m + (1 - ema) * d
        if i + 1 > baseline_updates and m > k * base:
            return i + 1
    return None


def lambda_from_history(update: int, dev_history: Sequence[Optional[float]], spec: Optional[dict], base: float) -> float:
    """lambda for the (0-based) update about to run; dev_history holds the deviations of the
    updates already finished (len == update for a contiguous log)."""
    if not spec:
        return float(base)
    kind = spec["kind"]
    after = float(spec.get("after", 0.0))

    def ramp(start, span):
        if update < start:
            return float(base)
        if span <= 0:
            return after
        frac = min(1.0, (update - start) / span)
        return float(base + frac * (after - base))

    if kind == "switch":
        return float(base) if update < int(spec["at"]) else after
    if kind == "linear":
        return ramp(int(spec["start"]), int(spec.get("span", 80)))
    if kind == "dev_trigger":
        hist = list(dev_history[:update])  # never look at the current or future updates
        t = dev_trigger_update(hist, float(spec.get("k", 4.0)), int(spec.get("baseline_updates", 80)),
                               float(spec.get("ema", 0.95)))
        if spec.get("max_at") is not None:
            t = int(spec["max_at"]) if t is None else min(t, int(spec["max_at"]))
        if t is None:
            return float(base)
        return ramp(t, int(spec.get("span", 80)))
    raise ValueError(f"unknown lambda schedule kind {kind!r}")
