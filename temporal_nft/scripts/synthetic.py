"""End-to-end analytic flow model test, separate from ACE-Step musical claims."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from tnft.credit import credit_weights
from tnft.objective import nft_loss
from tnft.runtime import ROOT,json_write


def run(method,seed,steps,device):
    torch.manual_seed(seed)
    mu=torch.nn.Parameter(torch.zeros(30,1,device=device))
    opt=torch.optim.AdamW([mu],lr=.02,weight_decay=0)
    target=torch.where(torch.arange(30,device=device)%2==0,1.,-1.)[:,None]
    base_error=float((mu-target).square().mean())
    old=mu.detach().clone()
    def velocity(x,t,m):
        tt=t[:,None,None]
        var=(1-tt).square()+tt.square()
        return (2*tt-1)/var*(x-(1-tt)*m)-m
    trace=[]
    for step in range(steps):
        clean=old[None]+torch.randn(4,30,1,device=device)
        rewards=-(clean[...,0]-target[:,0]).square()
        arm='standard' if method=='standard' else 'global_preserving'
        placebo='temporal_permutation' if method=='permuted' else 'none'
        mapping='projection' if method in {'global_preserving','permuted'} else 'clip'
        w,d=credit_weights(rewards,method=arm,mapping=mapping,placebo=placebo,seed=seed+step)
        t=torch.rand(4,device=device)*.98+.01
        noise=torch.randn_like(clean)
        xt=(1-t[:,None,None])*clean+t[:,None,None]*noise
        cur=velocity(xt,t,mu)
        old_v=velocity(xt,t,old).detach()
        ref=velocity(xt,t,torch.zeros_like(old)).detach()
        loss,_=nft_loss(cur,old_v,ref,clean,xt,t,w,reference_coefficient=0.)
        opt.zero_grad();loss.backward();opt.step()
        old=mu.detach().clone()
        if step%50==0 or step+1==steps:
            trace.append({'step':step+1,'mean_target_error':float((mu.detach()-target).square().mean()),'loss':float(loss.detach())})
    error=float((mu.detach()-target).square().mean())
    return {'method':method,'seed':seed,'steps':steps,'initial_error':base_error,'final_error':error,'trace':trace,
            'improved':error<base_error,'mu':mu.detach().cpu()[:,0].tolist()}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--device',default='cpu');ap.add_argument('--steps',type=int,default=400)
    args=ap.parse_args();torch.set_num_threads(2)
    rows=[run(m,s,args.steps,args.device) for m in ['standard','temporal','permuted','global_preserving'] for s in [42,43,44]]
    # Analytic-model optimization is a correctness gate, not a musical-quality claim.
    passed=all(r['improved'] and r['final_error']<.25 for r in rows if r['method'] in {'temporal','global_preserving'})
    json_write(ROOT/'results/synthetic/analytic.json',{'passed':passed,'rows':rows,'scope':'analytic Gaussian flow model, not ACE-Step audio'})
    print(json.dumps({'passed':passed,'rows':[{k:v for k,v in r.items() if k not in {'trace','mu'}} for r in rows]}),flush=True)
    if not passed:raise SystemExit(1)


if __name__=='__main__':main()
