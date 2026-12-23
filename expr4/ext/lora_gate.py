"""Noise-level gate for the LoRA adapters of the ACE-Step DiT: REFERENCE IMPLEMENTATION for G2 / E1 of GPU_SPEC.md.

Not deployed and not run on the real model by its author (no GPU access from that session): only the CPU test
(test_lora_gate.py: fake decoder with a cross-attention K/V cache, fake LoRA layers) has been run.  The research
session integrates and reviews it.

What it does.  A forward pre-hook on the DiT decoder reads the `timestep` of every decoder call, maps it to the grid
index k = round(steps * (1 - t)) (t_k = 1 - k / steps; shift = 1) and switches every LoRA layer on or off for that call:

    with LoraGate(policy.model.decoder, policy.lora_toggles(), on=gate_steps("low06", 50), steps=50) as gate:
        gate.reset()                     # before every generation attempt (as DitProbe.reset), also before a retry
        wave, sr = policy.generate(caption, seed, state)
        gate.check_generation()          # 50 calls, k = 0..49 in order, on-count and cache refreshes as expected

THE CROSS-ATTENTION CACHE (review finding F1, confirmed in modeling_acestep_v15_base.py, lines 316-335 and 1966-2053).
The stock sampler creates one EncoderDecoderCache before the loop and passes it to every decoder call with
use_cache=True; each cross-attention layer computes its key / value states (k_proj, v_proj of the text states) on the
FIRST call only and reuses them for the other 49.  k_proj and v_proj carry LoRA (target_modules q/k/v/o_proj), so
without care the adapter state of step 0 would stay frozen into the cross-attention K/V of every later step and the
gate would silently act on a part of the adapter only (low* gates: Base K/V on the "on" steps; high* gates: LoRA K/V
on the "off" steps; the error is in the direction of the hypothesis being tested).  Therefore the hook replaces the
cache that the sampler passes in by a fresh one, so that K/V are recomputed with the adapter state of the call:
  refresh="always" (default): every decoder call gets a fresh cache, i.e. no caching at all.  Correct for any sampler,
      and the ungated sanity checks S1 / S2 then exercise exactly the code path of the gated conditions.
  refresh="flip": a fresh cache only on the call where the gate state changes, which is what the stock sampler itself
      does when it changes conditioning (line 2036).  This relies on the sampler carrying the cache RETURNED by the
      decoder into the next call (line 2053); the hook verifies that by object identity and raises otherwise.
      It must give the same audio as "always" (sanity check S5 of the spec).

Why the grid index and not `t <= t_c`: under bf16 autocast the timestep tensor is rounded (0.60 -> 0.6015625), so a
comparison against the threshold itself would flip the step that sits on it.  Rounding to the grid has a margin of half
a step (0.01 at 50 steps) against a bf16 error of at most 0.002.

Things the integrator must know:
  * PEFT's enable_adapters(False) also sets requires_grad = False on the adapter tensors and enable_adapters(True) sets
    it back for the active adapter.  The gate re-enables every layer on exit and in finish().  In a TRAINING run (E1)
    call finish() after every rollout, so that the adapters are enabled (and require grad) before the loss is built.
  * While the hook is registered it decides the adapter state of EVERY decoder call, so it overrides
    policy.adapters_disabled() and any manual enable_adapters().  The NFT reference penalty is safe (it uses the B = 0
    reference state, not adapters_disabled()).  A loss forward at a gated-off timestep has no gradient and backward()
    fails loudly: the timestep draw of E1 must be restricted to the gated-on steps (new code, see GPU_SPEC.md).
  * A decoder call without a cache (the training-loss path, use_cache=False) computes K/V on the spot: nothing to do.
  * One decision per decoder call: a batch whose rows fall on both sides of the gate raises.
  * A timestep that is not within `tol_steps` of a grid point 0..steps-1 raises (wrong scale, e.g. 0..1000, a shifted
    grid, or t = 0).
"""
from __future__ import annotations

GATES = {"full": lambda k, n: True, "none": lambda k, n: False}


def gate_steps(name: str, steps: int) -> frozenset:
    """Grid indices k (t_k = 1 - k / steps) on which the adapters are ON.
    full | none | low<XX>: t <= XX / 10 | high<XX>: t > XX / 10   (two digits: low06 -> t <= 0.60, for steps = 50
    k >= 20; high06 -> t >= 0.62, k < 20).  low<XX> and high<XX> are complements."""
    if name in GATES:
        return frozenset(k for k in range(steps) if GATES[name](k, steps))
    for kind in ("low", "high"):
        if name.startswith(kind) and name[len(kind):].isdigit() and len(name) == len(kind) + 2:
            tc = int(name[len(kind):]) / 10.0
            kc = round(steps * (1.0 - tc))                     # first index with t <= tc
            if not (0 < kc < steps) or abs(steps * (1.0 - tc) - kc) > 1e-9:
                raise ValueError(f"gate {name!r}: t_c = {tc} is not an interior grid point of {steps} steps")
            low = frozenset(range(kc, steps))
            return low if kind == "low" else frozenset(range(steps)) - low
    raise ValueError(f"unknown gate {name!r}")


def _stock_cache():
    from transformers.cache_utils import DynamicCache, EncoderDecoderCache
    return EncoderDecoderCache(DynamicCache(), DynamicCache())


class LoraGate:
    def __init__(self, decoder, lora_layers, on, steps: int, tol_steps: float = 0.25, refresh: str = "always",
                 cache_kw: str = "past_key_values", cache_factory=_stock_cache):
        self.dec, self.layers, self.on, self.steps = decoder, list(lora_layers), frozenset(on), int(steps)
        self.tol = float(tol_steps)
        if not self.layers:
            raise RuntimeError("no LoRA layers to gate")
        if not self.on <= frozenset(range(self.steps)):
            raise ValueError("gate indices outside the grid")
        if refresh not in ("flip", "always", "never"):          # "never" exists only to show the F1 failure in tests
            raise ValueError(f"refresh must be flip | always | never, not {refresh!r}")
        self.refresh, self.cache_kw, self.cache_factory = refresh, cache_kw, cache_factory
        self.h = None
        self.reset()

    # ---------------------------------------------------------------- bookkeeping
    def reset(self) -> None:
        self.calls = []                                         # (k, raw t, on, cache_refreshed) of every decoder call
        self._last = None                                       # gate state of the previous call of this generation
        self._handed = None                                     # fresh cache handed to the previous call (flip mode)

    def _index(self, timestep):
        import torch
        t = timestep if torch.is_tensor(timestep) else torch.as_tensor(timestep)
        t = t.detach().float().reshape(-1).cpu()
        if t.numel() == 0 or not bool(torch.isfinite(t).all()):
            raise RuntimeError(f"LoraGate: bad timestep {timestep!r}")
        x = self.steps * (1.0 - t)
        k = torch.round(x)
        if float((x - k).abs().max()) > self.tol:
            raise RuntimeError(f"LoraGate: timestep(s) {t.tolist()} are not on the {self.steps}-step grid (scale?)")
        ks = {int(v) for v in k.tolist()}
        if any(v < 0 or v >= self.steps for v in ks):
            raise RuntimeError(f"LoraGate: grid index outside 0..{self.steps - 1}: {sorted(ks)}")
        flags = {(v in self.on) for v in ks}
        if len(flags) != 1:
            raise RuntimeError(f"LoraGate: one decoder call mixes gated and ungated timesteps {sorted(ks)}")
        return min(ks), float(t[0]), flags.pop()

    def _set(self, on: bool) -> None:
        for m in self.layers:
            m.enable_adapters(bool(on))

    def _hook(self, mod, args, kwargs):
        ts = kwargs.get("timestep")
        if ts is None:
            raise RuntimeError("LoraGate: the decoder call has no `timestep` keyword")
        k, t, on = self._index(ts)
        self._set(on)
        flipped = self._last is not None and on != self._last
        fresh = False
        cache = kwargs.get(self.cache_kw)
        if self.refresh == "flip" and self._handed is not None and cache is not self._handed:
            raise RuntimeError("LoraGate: the sampler did not carry the refreshed cache into the next call; "
                               "use refresh='always'")
        self._handed = None
        if cache is not None and (self.refresh == "always" or (self.refresh == "flip" and flipped)):
            kwargs = dict(kwargs)
            kwargs[self.cache_kw] = self.cache_factory()        # K/V are recomputed with the adapter state of this call
            fresh = True
            if self.refresh == "flip":
                self._handed = kwargs[self.cache_kw]
        self._last = on
        self.calls.append((k, t, on, fresh))
        return (args, kwargs) if fresh else None

    def finish(self) -> None:
        """Adapters back on (and requiring grad).  Call after every rollout of a training run."""
        self._set(True)

    # ---------------------------------------------------------------- checks / record
    def flips(self) -> int:
        """Number of on/off changes along one stock generation (k = 0..steps-1)."""
        seq = [k in self.on for k in range(self.steps)]
        return sum(a != b for a, b in zip(seq, seq[1:]))

    def check_generation(self, cached: bool = True) -> dict:
        """One stock generation since reset(): exactly `steps` calls, k = 0..steps-1 in order; with the stock
        (cached) sampler the number of cache refreshes must equal the number of gate flips (refresh="flip")."""
        ks = [c[0] for c in self.calls]
        if ks != list(range(self.steps)):
            raise RuntimeError(f"LoraGate: decoder calls of one generation are {ks[:6]}...({len(ks)}), "
                               f"expected 0..{self.steps - 1}")
        rec = self.record()
        if rec["on_calls"] != len(self.on):
            raise RuntimeError(f"LoraGate: {rec['on_calls']} gated-on calls, expected {len(self.on)}")
        if cached and self.refresh != "never":
            want = self.flips() if self.refresh == "flip" else self.steps
            if rec["cache_refreshes"] != want:
                raise RuntimeError(f"LoraGate: {rec['cache_refreshes']} cache refreshes, expected {want} "
                                   f"(is the sampler passing `{self.cache_kw}`?)")
        return rec

    def record(self) -> dict:
        on = [c for c in self.calls if c[2]]
        return {"gate_calls": len(self.calls), "on_calls": len(on), "cache_refreshes": sum(c[3] for c in self.calls),
                "t_on_max": max((c[1] for c in on), default=""), "t_on_min": min((c[1] for c in on), default="")}

    # ---------------------------------------------------------------- context
    def __enter__(self):
        self.h = self.dec.register_forward_pre_hook(self._hook, with_kwargs=True)
        return self

    def __exit__(self, *exc):
        if self.h is not None:
            self.h.remove()
            self.h = None
        self.finish()
        return False
