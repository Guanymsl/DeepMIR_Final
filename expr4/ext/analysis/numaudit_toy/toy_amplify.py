"""Amplification of the bf16 combined-vs-separate backward error: policy-gradient scale (|adv|) and per-clip
cancellation of the KL gradient (clips drifted in opposite directions)."""
import torch, json, sys
exec(open('toy_bf16_linearity.py').read().split("coefs = [")[0])   # reuse model/losses (no main loop)
def cancel_ratio(dtype, adv):
    gs = []
    for i in range(N):
        with torch.autocast('cpu', dtype=torch.bfloat16, enabled=(dtype == 'bf16')):
            mu = net(x_in[i:i+1])
        lk = ((mu.float() - mu_ref[i:i+1]) ** 2).mean() / (2 * sigma**2)
        gs.append(flat(torch.autograd.grad(lk, params)))
    pooled = sum(gs) / N
    return float(sum(g.norm() for g in gs) / N / pooled.norm())
rows = []
base_adv = torch.tensor([-1.26, 0.29, 1.45, -0.48])
for drift in (0.02,):
    for adv_scale in (1, 5, 15):
        for flip in (False, True):
            set_drift(drift)
            if flip:   # make per-clip KL gradients oppose each other: mirror the input of clips 2,3
                x_in[2:] = -x_in[:2].clone()
                with torch.no_grad(): mu_ref[:] = net(x_in, use_lora=False).float()
            adv = base_adv * adv_scale
            e, gp, gk = run('bf16', drift, adv, [0.0, 0.04, 4.0])
            cr = cancel_ratio('bf16', adv)
            rows.append(dict(adv_scale=adv_scale, opposed_clips=flip, cancel_kl=cr, g_pol=gp, g_kl=gk, err=e))
            print(f'adv x{adv_scale:<3} opposed {flip!s:5}  cancKL {cr:5.2f}  |g_pol| {gp:8.3g} |g_kl| {gk:8.3g}  ' + '  '.join(f'c{c}:{v:.2e}' for c, v in e.items()))
            torch.manual_seed(0); x_in[:] = torch.randn(N, F, D)
            with torch.no_grad(): mu_ref[:] = net(x_in, use_lora=False).float()
json.dump(rows, open('toy_amplify.json', 'w'), indent=1)
