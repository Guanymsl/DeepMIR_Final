"""Compare gradient covariance trace at the same initial policy and identical groups."""
import json
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from tnft.runtime import ROOT, GCCA, json_write
from tnft.credit import credit_weights, frame_map
from tnft.generator import NFTGenerator
from tnft.objective import nft_loss
from tnft.reward import AIMEAdapter
from train import seed_for


def main():
    cfg=json.loads((ROOT/"configs/standard_nft.json").read_text())
    gen=NFTGenerator(cfg)
    reward=AIMEAdapter(cfg)
    prompts=json.loads((GCCA/"data/manifests/prompts/pilot_val.json").read_text())[:8]
    methods={"standard":("standard","none"),"projected":("global_preserving","none"),
             "permuted":("global_preserving","temporal_permutation")}
    sums={name:torch.zeros(sum(p.numel() for p in gen.lora_params),device=gen.device)
          for name in methods}
    squared={name:[] for name in methods}
    for prompt in prompts:
        ident=prompt["example_id"]
        data=[];scores=[]
        for i in range(4):
            x0,cond,tracks=gen.sample(prompt["caption"],[seed_for("gradient_diag",ident,i)])
            wave,sr=tracks[0]
            batch=reward(wave[None],sample_rate=sr)
            if tuple(batch.values.shape)!=(1,30) or not batch.mask.all():
                raise ValueError("Expected complete 30-second rewards")
            scores.append(batch.values[0])
            t=torch.tensor([(.2,.4,.6,.8)[i]],device=gen.device)
            x0=x0.to(gen.device)
            rng=torch.Generator(device=gen.device).manual_seed(seed_for("gradient_noise",ident,i))
            noise=torch.randn(x0.shape,device=gen.device,generator=rng)
            xt=(1-t[:,None,None])*x0+t[:,None,None]*noise
            data.append((x0,xt,t,cond))
        for name,(method,placebo) in methods.items():
            weights,_=credit_weights(torch.stack(scores),method=method,placebo=placebo,
                mapping="clip" if name=="standard" else "projection",
                seed=seed_for("gradient_permutation",ident))
            frame_weights,_=frame_map(weights,data[0][0].shape[1],30,bin_seconds=1)
            gen.model.zero_grad(set_to_none=True)
            for i,(x0,xt,t,cond) in enumerate(data):
                v=gen.velocity(xt,t,cond)
                loss,_=nft_loss(v,v.detach(),v.detach(),x0,xt,t,frame_weights[i:i+1].to(gen.device),
                    beta=cfg["nft_beta"],adv_clip=cfg["adv_clip"],reference_coefficient=cfg["reference_coefficient"])
                (loss/4).backward()
            g=torch.cat([p.grad.reshape(-1) for p in gen.lora_params])
            sums[name]+=g
            squared[name].append(float(g.double().square().sum()))
    n=len(prompts)
    results={}
    for name in methods:
        mean_squared_norm=sum(squared[name])/n
        mean_vector_norm_sq=float((sums[name].double()/n).square().sum())
        results[name]={"trace_sample_covariance":n/(n-1)*(mean_squared_norm-mean_vector_norm_sq),
                       "group_gradient_norm_squared":squared[name]}
    json_write(ROOT/"results/research/final/gradient_diagnostic.json",{
        "n_prompt_groups":n,"scope":"development captions, fixed initial policy, matched rollouts and noise",
        "results":results})


if __name__=="__main__":
    main()
