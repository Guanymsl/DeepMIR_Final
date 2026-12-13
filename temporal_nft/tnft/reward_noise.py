"""Known temporal reward perturbations with explicit global mean handling."""
import torch
from torch.nn import functional as F


def perturb_rewards(rewards, present, kind, strength, seed, preserve_global=True):
    if rewards.ndim != 2 or present.shape != rewards.shape:
        raise ValueError("Expected reward and mask matrices")
    if kind == "none":
        return rewards, present
    rng = torch.Generator().manual_seed(seed)
    observed = present.clone()
    valid = present.sum(-1, keepdim=True).clamp_min(1)
    mean = torch.where(present,rewards,0).sum(-1,keepdim=True)/valid
    centered = torch.where(present,rewards-mean,0)
    rms = (centered.square().sum(-1,keepdim=True)/valid).sqrt()
    if kind == "gaussian":
        signal = centered + strength*rms*torch.randn(rewards.shape,generator=rng,dtype=rewards.dtype).to(rewards.device)
    elif kind == "shift":
        signal = centered.roll(int(strength),dims=-1)
    elif kind == "blur":
        width = int(strength)
        if width < 1 or width%2 == 0:
            raise ValueError("Blur width must be positive and odd")
        signal = F.avg_pool1d(centered[:,None],width,stride=1,padding=width//2,count_include_pad=False)[:,0]
    elif kind in {"missing_random","missing_contiguous"}:
        count = round(strength*rewards.shape[-1])
        if not 0 <= count < rewards.shape[-1]:
            raise ValueError("Missing fraction must leave valid observations")
        signal = centered
        for i in range(len(rewards)):
            if kind=="missing_random":
                indices = torch.randperm(rewards.shape[-1],generator=rng)[:count]
            else:
                start = int(torch.randint(rewards.shape[-1]-count+1,(1,),generator=rng))
                indices = torch.arange(start,start+count)
            observed[i,indices.to(rewards.device)] = False
    else:
        raise ValueError(kind)
    if preserve_global:
        shift=torch.where(observed,signal,0).sum(-1,keepdim=True)/observed.sum(-1,keepdim=True).clamp_min(1)
        signal=signal-shift
    # Missing observations receive the intact clip score as an explicit neutral
    # fill. The observed mask is also returned for diagnostics.
    return mean+torch.where(observed,signal,0), observed


def multiscale_rewards(rewards, method):
    scales=(1,2,5,10,15,30)
    weights={"coarse_multiscale":(1,1,2,3,4,5),"fine_multiscale":(5,4,3,2,1,1)}[method]
    layers = [
        torch.cat([piece.mean(-1,keepdim=True).expand_as(piece)
                   for piece in rewards.split(width,dim=-1)],dim=-1)
        for width in scales
    ]
    mass=rewards.new_tensor(weights)
    return (torch.stack(layers)*mass[:,None,None]).sum(0)/mass.sum()
