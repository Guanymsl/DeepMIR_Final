"""Measure reward-to-weight robustness on recorded, matched reward matrices."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tnft.credit import bounded_projection,credit_weights
from tnft.reward_noise import multiscale_rewards,perturb_rewards
from tnft.runtime import ROOT,json_write
from train import seed_for


ARMS={
    "standard":("standard","clip","none"),"direct":("direct_additive","clip","none"),
    "clipping":("clip_centered","clip","none"),"projected":("global_preserving","projection","none"),
    "double_centered":("double_centered","clip","none"),
    "smoothed":("global_preserving","projection","gaussian"),
    "equal_multiscale":("global_preserving","projection","multiscale"),
    "coarse_multiscale":("global_preserving","projection","coarse_multiscale"),
    "fine_multiscale":("global_preserving","projection","fine_multiscale"),
}
NOISE=(("none",0.),*(("gaussian",x) for x in (.25,.5,1.,2.)),
       *(("shift",x) for x in (-5,-3,-2,-1,1,2,3,5)),
       *(("missing_random",x) for x in (.1,.2,.3)),
       ("missing_contiguous",.2),("blur",3),("blur",5),("blur",9))


def weights(r,method,mapping,smoothing):
    if smoothing in {"fine_multiscale","coarse_multiscale"}:
        r=multiscale_rewards(r,smoothing)
        smoothing="none"
    return credit_weights(r,method=method,mapping=mapping,smoothing=smoothing)


def metrics(w,baseline,stats,clipped):
    a=baseline-stats["global_weight"][:,None]
    b=w-stats["global_weight"][:,None]
    denom=a.norm()*b.norm()
    return {"weight_rmse":float((w-baseline).square().mean().sqrt()),
            "credit_cosine":float((a*b).sum()/denom) if denom>1e-8 else None,
            "within_clip_weight_sd":float(w.std(-1,unbiased=False).mean()),
            "mean_weight_error":float(stats["preservation_error"].mean()),
            "positive_weight_mean":float(w.mean()),"negative_weight_mean":float((1-w).mean()),
            "saturation":float(stats["saturation_ratio"]),
            "difference_from_clip_rmse":float((w-clipped).square().mean().sqrt())}


def main():
    torch.set_num_threads(2)
    files=sorted((ROOT/"results").glob("pilot_a_*_cfg1/train_log.jsonl"))
    rows=[json.loads(line) for path in files for line in path.read_text().splitlines()]
    if not rows:
        raise RuntimeError("Pilot matrices were not found")
    groups={}
    for row in rows:
        clean=torch.tensor(row["r"])
        mask=torch.ones_like(clean,dtype=torch.bool)
        anchors={name:weights(clean,*arm)[0] for name,arm in ARMS.items()}
        for kind,strength in NOISE:
            noisy,seen=perturb_rewards(clean,mask,kind,strength,
                seed_for("offline",row["prompt_id"],kind,strength))
            clipped=weights(noisy,*ARMS["clipping"])[0]
            for name,arm in ARMS.items():
                w,d=weights(noisy,*arm)
                groups.setdefault((name,kind,strength),[]).append({
                    **metrics(w,anchors[name],d,clipped),
                    "missing_fraction":float((~seen).float().mean()),
                    "global_reward_change":float((noisy.mean(-1)-clean.mean(-1)).abs().max())})
    data=[]
    for (name,kind,strength),values in groups.items():
        average={}
        for key in values[0]:
            usable=[r[key] for r in values if r[key] is not None]
            average[key]=float(np.mean(usable)) if usable else None
        data.append({"method":name,"noise":kind,"strength":strength,"n_groups":len(values),**average})
    extremes=[]
    candidate=torch.linspace(-.5,1.5,30).reshape(1,30)
    for value in (0.,.01,.10,.50,.90,.99,1.):
        q=torch.ones_like(candidate)/30
        w=bounded_projection(candidate,torch.tensor([value]),q)
        extremes.append({"global_weight":value,"projected_mean":float(w.mean()),"sd":float(w.std()),
                         "saturation":float(((w<=1e-6)|(w>=1-1e-6)).float().mean())})
    json_write(ROOT/"results/weekend/reward_noise_offline.json",{"results":data,
        "extreme_projection":extremes,"scope":"Paired weight diagnostics on fixed pilot rollouts, not audio quality."})


if __name__=="__main__":
    main()
