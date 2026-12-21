import torch
from tnft.reward_noise import multiscale_rewards,perturb_rewards


def test_temporal_noise_preserves_global_mean():
    r=torch.randn(4,30,generator=torch.Generator().manual_seed(150))
    mask=torch.ones_like(r,dtype=torch.bool)
    for kind,strength in (("gaussian",.5),("shift",5),("blur",5),("missing_random",.3),("missing_contiguous",.2)):
        out,seen=perturb_rewards(r,mask,kind,strength,seed=42)
        assert torch.allclose(out.mean(-1),r.mean(-1),atol=1e-7)
        assert torch.allclose(out[~seen],r.mean(-1)[:,None].expand_as(out)[~seen],atol=1e-7)
        if kind.startswith("missing"):
            assert ((~seen).sum(-1)==round(strength*30)).all()


def test_weighted_multiscale_preserves_clip_mean():
    r=torch.randn(4,30)
    for method in ("coarse_multiscale","fine_multiscale"):
        assert torch.allclose(multiscale_rewards(r,method).mean(-1),r.mean(-1),atol=1e-7)
