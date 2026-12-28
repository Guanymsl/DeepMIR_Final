"""Tests for the bounded-influence (Huber) local-credit arm: k=inf == A6, lam=0 == A3, centring preserved."""
import importlib.util, torch
spec = importlib.util.spec_from_file_location("s4", __file__.replace("test_huber.py", "synth_flow.py"))
s4 = importlib.util.module_from_spec(spec); spec.loader.exec_module(s4)
torch.manual_seed(1)
r = torch.randn(3, 4, 30, dtype=torch.float64); r[:, :, -5:] += 3 * torch.randn(3, 4, 5, dtype=torch.float64)
assert (s4.huber_weights(r, 1e9, 1.0) - s4._orig_credit(r, {"lam": 1.0}, 1.0, None)[0].double()).abs().max() < 1e-12
assert (s4.huber_weights(r, 1.5, 0.0) - s4._orig_credit(r, {"lam": 0.0}, 0.0, None)[0].double()).abs().max() < 1e-12
r2 = torch.randn(8, 4, 30, dtype=torch.float64)  # no tail spikes, so most rows stay unsaturated
w = s4.huber_weights(r2, 1.5, 1.0); w3 = s4._orig_credit(r2, {"lam": 0.0}, 0.0, None)[0].double()
unsat = (w > 1e-6) & (w < 1 - 1e-6)
# where nothing saturates, the time-mean of w equals the A3 weight (local part sums to zero over time)
rows = unsat.all(-1)
assert rows.sum() >= 1, int(rows.sum())
assert ((w.mean(-1) - w3[..., 0])[rows]).abs().max() < 1e-12
print("ALL PASS")
