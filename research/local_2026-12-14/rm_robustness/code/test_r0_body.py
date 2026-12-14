"""usage: python test_r0_body.py <path to a TemporalDiffusionNFT checkout (read-only import)>"""
import sys
import torch
sys.path.insert(0, sys.argv[1])
from tnft.credit import credit_weights          # unmodified formal credit code
from r0_body import r0_body

torch.manual_seed(20261214)
fails = 0
for trial in range(200):
    G, T, B = 4, 30, 24
    r = torch.randn(G, T, dtype=torch.float64) * torch.rand(1, dtype=torch.float64) * 3
    if trial % 3 == 0:
        r[:, B:] += 5 * torch.randn(G, 1, dtype=torch.float64)      # strong tail bias
    rb = r0_body(r, B)
    _, s = credit_weights(rb, method="double_centered", strength=1.0, adv_clip=5.0, mapping="clip")
    _, s3 = credit_weights(rb, method="standard", adv_clip=5.0, mapping="clip")
    tail = s["local_advantage"][:, B:].abs().max().item()
    mean_err = (s["global_reward"] - r[:, :B].mean(-1)).abs().max().item()
    # body local credit == double-centring of body-only rewards, with the same denom
    body = r[:, :B]
    Rb = body.mean(-1, keepdim=True)
    denom = body.mean(-1).std(unbiased=False) + 1e-4
    ref = (body - Rb) / denom
    ref = ref - ref.mean(0, keepdim=True)
    # no row re-centring needed: after column centring every row already has q-weighted mean 0
    body_err = (s["local_advantage"][:, :B] - ref).abs().max().item()
    a3_same = (s["global_advantage"] - s3["global_advantage"]).abs().max().item()
    ok = tail < 1e-12 and mean_err < 1e-12 and a3_same == 0 and body_err < 1e-10
    if not ok:
        fails += 1
        print("FAIL", trial, tail, mean_err, body_err, a3_same)
print("ALL PASS" if fails == 0 else f"{fails} FAIL", "(200 random groups, 1/3 with strong tail bias)")
