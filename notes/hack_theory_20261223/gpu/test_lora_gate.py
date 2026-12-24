"""CPU test of lora_gate.py with fake decoders (no ACE-Step).  python test_lora_gate.py

Part A: a cache-free fake decoder (grid mapping, counts, dtype rounding, error cases, training-style use).
Part B: a fake decoder with a cross-attention K/V cache that is filled on the first call and reused, as in
        modeling_acestep_v15_base.py (review finding F1).  The gated generation through the CACHED sampler must equal
        an independent, cache-free, piecewise reference; with refresh="never" it must NOT (the test can see the bug).
"""
import torch

from lora_gate import LoraGate, gate_steps

STEPS = 50


class FakeLora(torch.nn.Module):
    def __init__(self, gain):
        super().__init__()
        self.lora_A = torch.nn.ParameterDict({"default": torch.nn.Parameter(torch.tensor(float(gain)))})
        self.on = True

    def enable_adapters(self, enabled):                     # mimics PEFT: also flips requires_grad
        self.on = bool(enabled)
        for p in self.lora_A.values():
            p.requires_grad_(bool(enabled))

    def forward(self, x):
        return x * 0.5 + (self.lora_A["default"] * x if self.on else 0.0)


class FakeDecoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.a, self.b = FakeLora(0.03), FakeLora(-0.02)

    def forward(self, hidden_states=None, timestep=None, **kw):
        return (self.b(self.a(hidden_states)) + timestep.reshape(-1, 1).to(hidden_states.dtype),)


def layers(dec):
    return [m for m in dec.modules() if hasattr(m, "enable_adapters") and hasattr(m, "lora_A")]


def euler(dec, x, dtype=torch.float32):
    ts = torch.linspace(1.0, 0.0, STEPS + 1)
    for k in range(STEPS):
        t = ts[k].reshape(1).to(dtype)                        # what the hook sees (bf16 in the real sampler)
        v = dec(hidden_states=x, timestep=t)[0]
        x = x + (ts[k + 1] - ts[k]) * v.float()
    return x


def run(gate, dtype=torch.float32):
    dec = FakeDecoder()
    x0 = torch.linspace(-1, 1, 8).reshape(1, 8)
    if gate is None:
        return euler(dec, x0, dtype), None
    with LoraGate(dec, layers(dec), gate_steps(gate, STEPS), STEPS) as g:
        g.reset()
        out = euler(dec, x0, dtype)
        rec = g.check_generation(cached=False)
    assert all(m.on for m in layers(dec)) and all(p.requires_grad for m in layers(dec) for p in m.lora_A.values())
    return out, rec


# ------------------------------------------------------------------------------------------- part B: K/V cache
class Lin(torch.nn.Module):                                  # PEFT-like linear with a rank-2 adapter
    def __init__(self, d, seed):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.w = torch.nn.Parameter(torch.randn(d, d, generator=g) * .3, requires_grad=False)
        self.lora_A = torch.nn.Parameter(torch.randn(2, d, generator=g) * .3)
        self.lora_B = torch.nn.Parameter(torch.randn(d, 2, generator=g) * .3)
        self.on = True

    def enable_adapters(self, enabled):
        self.on = bool(enabled)
        self.lora_A.requires_grad_(bool(enabled))
        self.lora_B.requires_grad_(bool(enabled))

    def forward(self, x):
        y = x @ self.w.T
        return y + x @ self.lora_A.T @ self.lora_B.T if self.on else y


class CacheDecoder(torch.nn.Module):
    """q / o on the latent path (recomputed every call), k / v on the text path (cached after the first call)."""

    def __init__(self):
        super().__init__()
        self.q, self.k, self.v, self.o = Lin(8, 1), Lin(8, 2), Lin(8, 3), Lin(8, 4)
        self.kv_computed = 0

    def forward(self, hidden_states=None, timestep=None, enc=None, past_key_values=None, use_cache=False):
        c = past_key_values
        if c is not None and "k" in c:
            k, v = c["k"], c["v"]
        else:
            k, v = self.k(enc), self.v(enc)
            self.kv_computed += 1
            if c is not None:
                c.update(k=k, v=v)
        a = torch.softmax(self.q(hidden_states) @ k.T, -1) @ v
        return self.o(a) - hidden_states * timestep.reshape(-1)[0], c


ENC = torch.randn(5, 8, generator=torch.Generator().manual_seed(9))


def sample(dec, cached, manual=None, adopt=True):
    """The stock sampler pattern: ONE cache object created before the loop, the returned one carried forward
    (adopt=False: a sampler that keeps passing its own object, the pattern of the reviewer's scenario)."""
    x = torch.randn(6, 8, generator=torch.Generator().manual_seed(5))
    c = {} if cached else None
    with torch.no_grad():
        for k in range(STEPS):
            if manual is not None:
                for m in (dec.q, dec.k, dec.v, dec.o):
                    m.enable_adapters(k in manual)
            v, c2 = dec(hidden_states=x, timestep=torch.full((1,), 1 - k / STEPS), enc=ENC, past_key_values=c, use_cache=cached)
            c = c2 if adopt else c
            x = x - v / STEPS
    return x


def part_b():
    dec = CacheDecoder()
    ll = [dec.q, dec.k, dec.v, dec.o]
    full, base = sample(dec, True, manual=set(range(STEPS))), sample(dec, True, manual=set())
    for m in ll:
        m.enable_adapters(True)
    assert not torch.equal(full, base)
    for name in ("full", "none", "low04", "low06", "low08", "high06", "high04"):
        on = gate_steps(name, STEPS)
        ref = sample(dec, False, manual=on)                    # independent: no hook, no cache, manual switching
        for m in ll:
            m.enable_adapters(True)
        outs = {}
        for refresh in ("flip", "always", "never"):
            with LoraGate(dec, ll, on, STEPS, refresh=refresh, cache_factory=dict) as g:
                g.reset()
                n0 = dec.kv_computed
                outs[refresh] = sample(dec, True)
                rec = g.check_generation()
                if refresh == "flip":
                    assert rec["cache_refreshes"] == g.flips() == (0 if name in ("full", "none") else 1), (name, rec)
                    assert dec.kv_computed - n0 == 1 + g.flips(), name     # K/V computed once per constant segment
                if refresh == "always":
                    assert rec["cache_refreshes"] == STEPS and dec.kv_computed - n0 == STEPS, (name, rec)
        # a sampler that does not carry the returned cache forward: "always" stays exact, "flip" must refuse
        with LoraGate(dec, ll, on, STEPS, cache_factory=dict) as g:           # default refresh = "always"
            g.reset()
            assert torch.equal(sample(dec, True, adopt=False), ref), ("always, non-adopting sampler", name)
            g.check_generation()
        if name not in ("full", "none"):
            try:
                with LoraGate(dec, ll, on, STEPS, refresh="flip", cache_factory=dict) as g:
                    g.reset()
                    sample(dec, True, adopt=False)
            except RuntimeError:
                pass
            else:
                raise AssertionError("flip mode must refuse a sampler that drops the refreshed cache")
        assert torch.equal(outs["flip"], ref), ("cached gate != cache-free piecewise reference", name)
        assert torch.equal(outs["always"], ref), ("S5: refresh=always must equal refresh=flip", name)
        if name in ("full", "none"):
            assert torch.equal(outs["never"], ref) and torch.equal(ref, full if name == "full" else base), name
        else:
            assert not torch.equal(outs["never"], ref), ("the test must be able to see finding F1", name)
    # the stock sampler without `past_key_values` would be caught by check_generation
    for refresh in ("always", "flip"):
        with LoraGate(dec, ll, gate_steps("low06", STEPS), STEPS, refresh=refresh, cache_factory=dict) as g:
            g.reset()
            sample(dec, False)
            try:
                g.check_generation()
            except RuntimeError:
                pass
            else:
                raise AssertionError("a sampler that passes no cache must fail the cached check")
            g.check_generation(cached=False)
    # exception inside the context: adapters on, requires_grad restored, hook removed
    try:
        with LoraGate(dec, ll, gate_steps("low06", STEPS), STEPS, cache_factory=dict):
            with torch.inference_mode():
                dec(hidden_states=torch.zeros(6, 8), timestep=torch.ones(1) * 0.98, enc=ENC)
                assert not dec.q.on
            raise ValueError
    except ValueError:
        pass
    assert all(m.on and m.lora_A.requires_grad and m.lora_B.requires_grad for m in ll) and not dec._forward_pre_hooks


def main():
    want = {"full": 50, "none": 0, "low04": 20, "low06": 30, "low08": 40, "high06": 20, "high04": 30}
    for name, n in want.items():
        assert len(gate_steps(name, STEPS)) == n, name
    assert gate_steps("low06", STEPS) == frozenset(range(20, 50)) and gate_steps("high06", STEPS) == frozenset(range(20))
    assert gate_steps("low06", STEPS) | gate_steps("high06", STEPS) == frozenset(range(STEPS))
    for bad in ("low05x", "mid06", "low10", "low00"):
        try:
            gate_steps(bad, STEPS)
        except ValueError:
            continue
        raise AssertionError(bad)
    for dtype in (torch.float32, torch.bfloat16, torch.float16):
        full, _ = run(None, dtype)                               # ungated references with the same timestep dtype
        dec = FakeDecoder()
        for m in layers(dec):
            m.enable_adapters(False)
        base = euler(dec, torch.linspace(-1, 1, 8).reshape(1, 8), dtype)
        out, rec = run("full", dtype)
        assert torch.equal(out, full) and rec["on_calls"] == 50, ("S1", dtype)
        out, rec = run("none", dtype)
        assert torch.equal(out, base) and rec["on_calls"] == 0, ("S2", dtype)
        for name in ("low04", "low06", "low08", "high06"):
            out, rec = run(name, dtype)
            assert rec["gate_calls"] == 50 and rec["on_calls"] == want[name], (name, dtype, rec)
            assert not torch.equal(out, full) and not torch.equal(out, base), name
        r = run("low06", dtype)[1]
        assert abs(r["t_on_max"] - 0.60) < 0.003 and abs(r["t_on_min"] - 0.02) < 0.003, r     # bf16 rounding tolerated
        r = run("high06", dtype)[1]
        assert abs(r["t_on_min"] - 0.62) < 0.003 and abs(r["t_on_max"] - 1.0) < 0.003, r
    # wrong scale, off-grid, t = 0, mixed batch, missing reset
    dec = FakeDecoder()
    with LoraGate(dec, layers(dec), gate_steps("low06", STEPS), STEPS) as g:
        for bad in (torch.tensor([600.0]), torch.tensor([0.61]), torch.tensor([0.0]), torch.tensor([0.60, 0.62])):
            try:
                dec(hidden_states=torch.zeros(bad.numel(), 8), timestep=bad)
            except RuntimeError:
                continue
            raise AssertionError(bad)
        dec(hidden_states=torch.zeros(2, 8), timestep=torch.tensor([0.60, 0.58]))          # same side: allowed
        g.reset()
        euler(dec, torch.zeros(1, 8))
        euler(dec, torch.zeros(1, 8))
        try:
            g.check_generation(cached=False)
        except RuntimeError:
            pass
        else:
            raise AssertionError("two generations without reset must fail the check")
        # training-style use: a rollout that ends gated-off, then finish(), then a loss forward at an allowed step
        g2 = LoraGate(dec, layers(dec), gate_steps("high06", STEPS), STEPS)
    with g2:
        g2.reset()
        euler(dec, torch.zeros(1, 8))
        assert not any(m.on for m in layers(dec))                # last step (t = 0.02) is gated off
        g2.finish()
        assert all(p.requires_grad for m in layers(dec) for p in m.lora_A.values())
        y = dec(hidden_states=torch.ones(1, 8), timestep=torch.tensor([0.80]))[0].sum()
        y.backward()
        assert all(p.grad is not None and float(p.grad.abs()) > 0 for m in layers(dec) for p in m.lora_A.values())
    part_b()
    print("lora_gate: all checks passed (incl. cross-attention K/V cache)")


if __name__ == "__main__":
    main()
