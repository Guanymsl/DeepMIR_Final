"""Unit tests for the Phase IV synthetic arms (CPU, tiny)."""
import sys, torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import synth_flow as s4
sf = s4.sf
torch.manual_seed(0)
r = torch.randn(3, 4, sf.T, dtype=torch.float64)
# band B=0 == vendor A6 lambda=1 (group std); band B>=T-1 == A3 (standard)
w0 = s4.band_weights(r, 0); wA6, _ = s4._orig_credit(r, {}, 1.0, None)
wT = s4.band_weights(r, sf.T - 1); wA3, _ = s4._orig_credit(r, {}, 0.0, None)
e1 = float((w0 - wA6.double()).abs().max()); e2 = float((wT - wA3.double()).abs().max())
print("band0 vs A6(1):", e1, " bandT vs A3:", e2); assert e1 < 1e-6 and e2 < 1e-6
# band 2: edge position 0 uses only bins 0..2 but the full denominator 5 (equal pair weights)
w2 = s4.band_weights(r, 2); rr = r - r.mean(1, keepdim=True); sd = r.mean(-1).std(-1, unbiased=False)[:, None] + 1e-4
want0 = (0.5 + (rr[..., 0:3].sum(-1) / 5 / sd) / 10).clamp(0, 1)
want_mid = (0.5 + (rr[..., 8:13].sum(-1) / 5 / sd) / 10).clamp(0, 1)
assert torch.allclose(w2[..., 0], want0) and torch.allclose(w2[..., 10], want_mid); print("band edge weights ok")
# tband: rows picked by noise bucket
w, _ = s4.credit(r, {"tband": [0, 2, 6]}, 0, None)
BG = 12; t = torch.tensor([0.1, 0.5, 0.9] * 4)
captured = {}
def fake(cur, o, rf, x0, noised, t_, wf, **kw): captured["wf"] = wf; return torch.tensor(0.), None
orig = s4._orig_nft; s4._orig_nft = fake
s4.nft_loss(None, None, None, None, None, t, torch.zeros(BG, sf.T * sf.FPB))
s4._orig_nft = orig
bank = s4.STASH["bank"].reshape(3, BG, sf.T)
for i in range(BG):
    k = int(t[i] >= .35) + int(t[i] >= .7)
    assert torch.allclose(captured["wf"][i, ::sf.FPB], bank[k, i])
print("tband row selection ok")
# orth: surrogate gradient == g3 + g_loc - proj(g_loc on g_glob), and is orthogonal-corrected
s4.NETS.clear()
base = sf.Net(); net = sf.Net(); net.load_state_dict(base.state_dict())
for prm in net.parameters(): prm.data += 0.01 * torch.randn_like(prm)
old = sf.Net(); old.load_state_dict(base.state_dict()); ref = sf.Net(); ref.load_state_dict(base.state_dict())
p = torch.arange(3).repeat_interleave(4); x0 = torch.randn(12, sf.FR, sf.C); tt = torch.rand(12) * .9 + .05
eps = torch.randn_like(x0); noised = (1 - tt)[:, None, None] * x0 + tt[:, None, None] * eps
rr = torch.randn(3, 4, sf.T)
s4.credit(rr, {"orth": True, "lam": 1.0}, 1.0, None)
kw = dict(beta=1., adv_clip=5., reference_coefficient=1e-4)
cur = net(noised, tt, p); o = old(noised, tt, p).detach(); rf = ref(noised, tt, p).detach()
Ls, _ = s4.nft_loss(cur, o, rf, x0, noised, tt, torch.zeros(12, sf.FR), **kw)
prm = [q for q in net.parameters()]
gs = torch.autograd.grad(Ls, prm, retain_graph=True)
w3 = s4._flat(s4.STASH["w3"], 12); w6 = s4._flat(s4.STASH["w6"], 12)
L3, _ = s4._orig_nft(cur, o, rf, x0, noised, tt, w3, **kw); L6, _ = s4._orig_nft(cur, o, rf, x0, noised, tt, w6, **kw)
L0, _ = s4._orig_nft(cur, o, rf, x0, noised, tt, torch.full_like(w6, .5), **kw)
vec = lambda gl: torch.cat([g.reshape(-1) for g in gl])
g3 = vec(torch.autograd.grad(L3, prm, retain_graph=True)); g6 = vec(torch.autograd.grad(L6, prm, retain_graph=True))
g0 = vec(torch.autograd.grad(L0, prm, retain_graph=True))
gl, gg = g6 - g3, g3 - g0
want = g3 + gl - (gl @ gg) / (gg @ gg) * gg
err = float((vec(gs) - want).abs().max() / want.abs().max())
print("orth surrogate rel err:", err, " cos(loc,glob) before:", float(gl @ gg / gl.norm() / gg.norm()), " leak log:", s4.LEAK[-1])
assert err < 1e-5
# linearity in w (exactness of the decomposition): g(w) affine
wm = 0.3 * w3 + 0.7 * w6
Lm, _ = s4._orig_nft(cur, o, rf, x0, noised, tt, wm, **kw); gm = vec(torch.autograd.grad(Lm, prm, retain_graph=True))
lin = float((gm - (0.3 * g3 + 0.7 * g6)).abs().max() / gm.abs().max()); print("affine-in-w rel err:", lin); assert lin < 1e-5
print("ALL PASS")
