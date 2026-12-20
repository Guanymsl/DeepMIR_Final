"""Toy check of gradient linearity under bf16 autocast (CPU).
Frozen 'DiT' = stack of Linear layers (bf16 matmuls under autocast); trainable fp32 LoRA (A,B) on each layer.
L_pol = mean(-adv_i * logp_i)  (Gaussian log-prob of a fixed action, adv sums to 0 -> clip cancellation)
L_kl  = mean((mu - mu_ref)^2) / (2 sigma^2)   (mu_ref from the initial adapter)
Compare g_comb = grad(L_pol + c L_kl) (one backward, as ddpo_update) with g_pol + c g_kl (separate backwards summed
in fp32, as the B3 decomposition). Error = ||g_pol + c g_kl - g_comb|| / ||g_comb||."""
import torch, json, sys
torch.manual_seed(0)
D, L, R, N, F = 256, 12, 16, 4, 64          # width, layers, LoRA rank, clips, frames
W = [torch.randn(D, D) / D**0.5 for _ in range(L)]
A = [torch.nn.Parameter(torch.randn(R, D) * 0.02) for _ in range(L)]
B = [torch.nn.Parameter(torch.zeros(D, R)) for _ in range(L)]
params = A + B
def net(x, use_lora=True):
    for l in range(L):
        h = x @ W[l].T
        if use_lora: h = h + (x @ A[l].T) @ B[l].T
        x = torch.tanh(h) + x
    return x
x_in = torch.randn(N, F, D)
sigma = 0.05
with torch.no_grad():
    mu_ref = net(x_in.float(), use_lora=False).float()   # reference = initial adapter (B=0) = base
def set_drift(scale, seed=1):
    g = torch.Generator().manual_seed(seed)
    for b in B: b.data = torch.randn(b.shape, generator=g) * scale
act = mu_ref + sigma * torch.randn(N, F, D, generator=torch.Generator().manual_seed(2))
def losses(dtype, adv):
    with torch.autocast('cpu', dtype=torch.bfloat16, enabled=(dtype == 'bf16')):
        mu = net(x_in)
    mu = mu.float()
    logp = -((act - mu) ** 2).mean((1, 2)) / (2 * sigma**2)
    l_pol = (-adv * logp).mean()
    l_kl = ((mu - mu_ref) ** 2).mean() / (2 * sigma**2)
    return l_pol, l_kl
def flat(gs): return torch.cat([g.reshape(-1).double() for g in gs])
def run(dtype, drift, adv, coefs):
    set_drift(drift)
    lp, lk = losses(dtype, adv)
    gp = flat(torch.autograd.grad(lp, params, retain_graph=True))
    gk = flat(torch.autograd.grad(lk, params))
    out = {}
    for c in coefs:
        lp2, lk2 = losses(dtype, adv)
        gc = flat(torch.autograd.grad(lp2 + c * lk2, params))
        out[c] = float((gp + c * gk - gc).norm() / gc.norm())
    return out, float(gp.norm()), float(gk.norm())
coefs = [0.0, 0.004, 0.02, 0.04, 0.4, 4.0]
res = {}
for dtype in ('fp32', 'bf16'):
    for drift in (0.002, 0.02):
        for name, adv in (('balanced', torch.tensor([-1.26, 0.29, 1.45, -0.48])), ('one-sided', torch.tensor([0.4, 0.3, 0.2, 0.1]))):
            e, np_, nk = run(dtype, drift, adv, coefs)
            res[f'{dtype}|drift{drift}|{name}'] = e
            print(f'{dtype:4s} drift {drift:<6} adv {name:9s} |g_pol| {np_:.3g} |g_kl| {nk:.3g}  ' + '  '.join(f'c{c}:{v:.2e}' for c, v in e.items()))
json.dump(res, open(sys.argv[1] if len(sys.argv) > 1 else 'toy_out.json', 'w'), indent=1)
