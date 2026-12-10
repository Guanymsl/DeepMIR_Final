"""NFT port of NVlabs/DiffusionNFT (commit cbb14f8, Apache-2.0) train_nft_sd3.py lines 929-970, modified for per-frame weights.

    x_t = (1-t) x_0 + t eps; v target = eps-x_0; x0_hat = x_t-t*v.
    Global detached adaptive denominators are retained in every temporal arm.
"""
import torch


def nft_loss(current, old, reference, clean, noised, t, weights, beta=1.,
             adv_clip=5., reference_coefficient=1e-4, frame_valid=None):
    if beta <= 0 or adv_clip <= 0:
        raise ValueError("beta and adv_clip must be positive")
    if current.ndim != 3 or clean.shape != current.shape:
        raise ValueError("Expected [batch,musical frames,channels]")
    if (weights < 0).any() or (weights > 1).any():
        raise ValueError("Mixture weights must lie in [0,1]")
    b, f, c = current.shape
    valid = torch.ones((b, f), device=current.device, dtype=torch.bool) if frame_valid is None else frame_valid.bool()
    if (valid.sum(-1) == 0).any():
        raise ValueError("All-masked sample")
    def average(x):
        return (x * valid[..., None]).sum((1, 2)) / (valid.sum(-1) * c)
    tt = t.reshape(b, 1, 1)
    positive = beta * current + (1-beta) * old.detach()
    negative = (1+beta) * old.detach() - beta * current
    xp, xn = noised - tt * positive, noised - tt * negative
    # Official implementation computes detached per-sample denominators in fp64.
    with torch.no_grad():
        dp = average((xp.double() - clean.double()).abs()).clamp_min(1e-5)[:, None, None]
        dn = average((xn.double() - clean.double()).abs()).clamp_min(1e-5)[:, None, None]
    lp, ln = (xp-clean).square() / dp, (xn-clean).square() / dn
    if weights.ndim == 1:
        weights = weights[:, None].expand(b, f)
    policy = adv_clip / beta * average(weights[..., None] * lp + (1-weights[..., None]) * ln)
    deviation = average((current-reference.detach()).square())
    loss = (policy + reference_coefficient * deviation).mean()
    return loss, {"policy_loss": policy.mean().detach(), "reference_deviation": deviation.mean().detach(),
                  "old_deviation": average((current-old.detach()).square()).mean().detach()}
