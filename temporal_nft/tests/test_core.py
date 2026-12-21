import torch
import pytest
from tnft.credit import bounded_projection, credit_weights, frame_map, frame_mass
from tnft.objective import nft_loss


@pytest.mark.parametrize("dtype",[torch.float16,torch.bfloat16,torch.float32,torch.float64])
def test_projection(dtype):
    c=torch.tensor([[3.,-2.,.2,.8],[5.,4.,-3.,2.],[4.,1.,0.,.3]],dtype=dtype)
    q=torch.tensor([[.1,.2,.3,.4],[.25,.25,0.,.5],[.1,.1,.1,.7]],dtype=torch.float64)
    g=torch.tensor([.37,0.,1.],dtype=dtype)
    w=bounded_projection(c,g,q)
    assert ((w>=0)&(w<=1)).all()
    assert torch.allclose((w.double()*q).sum(-1),g.double(),atol=.003,rtol=0)
    assert w[1,2]==0


@pytest.mark.parametrize("method",["standard","direct","clip_centered","double_centered","global_preserving"])
def test_constant_time_and_zero_variance(method):
    r=torch.tensor([1.,2.,3.,4.])[:,None].expand(4,30)
    w,d=credit_weights(r,method=method,mapping="projection")
    assert torch.allclose(w,d['global_weight'][:,None].expand_as(w),atol=1e-6)
    w,d=credit_weights(torch.ones(4,30),method=method,mapping="projection")
    assert torch.isfinite(w).all() and torch.allclose(w,torch.full_like(w,.5))


def test_global_preservation_variable_valid_frames():
    torch.manual_seed(7)
    r=torch.randn(4,7)
    mask=torch.ones_like(r,dtype=torch.bool);mask[0,-1]=False
    q=frame_mass(7,101).expand_as(r)
    w,d=credit_weights(r,mask,q,method="double_centered",strength=4,mapping="projection")
    assert d['preservation_error'].max()<2e-7
    assert (d['local_advantage']*d['q']).sum(-1).abs().max()<1e-6
    assert w[0,-1]==0


def test_alignment():
    w=torch.arange(30.)[None]/30
    mapped,valid=frame_map(w,750,30)
    for k in range(30): assert torch.equal(mapped[0,k*25:(k+1)*25],w[0,k].expand(25))
    assert valid.all()


def test_control_preserves_distribution():
    r=torch.randn(4,30)
    w,a=credit_weights(r,method="global_preserving",mapping="projection")
    wp,b=credit_weights(r,method="global_preserving",mapping="projection",placebo="temporal_permutation",seed=8)
    assert torch.allclose(w.sort(-1).values,wp.sort(-1).values,atol=2e-7)
    assert torch.allclose(a['global_weight'],b['global_weight'])


def test_official_objective_and_gradients():
    torch.manual_seed(4)
    x0=torch.randn(4,11,3);noise=torch.randn_like(x0);t=torch.rand(4)
    xt=(1-t[:,None,None])*x0+t[:,None,None]*noise
    cur=torch.randn_like(x0,requires_grad=True);old=torch.randn_like(x0);ref=torch.randn_like(x0)
    weights=torch.rand(4);beta=.4;clip=5.;reg=.001
    loss,_=nft_loss(cur,old,ref,x0,xt,t,weights,beta,clip,reg)
    # Independent literal transcription of upstream sample-level reductions.
    p=xt-t[:,None,None]*(beta*cur+(1-beta)*old.detach())
    n=xt-t[:,None,None]*((1+beta)*old.detach()-beta*cur)
    dp=(p.double()-x0.double()).abs().mean((1,2),keepdim=True).clamp_min(1e-5).detach()
    dn=(n.double()-x0.double()).abs().mean((1,2),keepdim=True).clamp_min(1e-5).detach()
    expected=(clip/beta*(weights*((p-x0).square()/dp).mean((1,2))+(1-weights)*((n-x0).square()/dn).mean((1,2)))+reg*(cur-ref).square().mean((1,2))).mean()
    assert torch.allclose(loss,expected,atol=1e-10,rtol=1e-7)
    g1=torch.autograd.grad(loss,cur,retain_graph=True)[0]
    g2=torch.autograd.grad(expected,cur)[0]
    assert torch.allclose(g1,g2,atol=1e-7,rtol=1e-6)


def test_lambda_zero():
    r=torch.randn(4,30);w,d=credit_weights(r,method="global_preserving",strength=0,mapping="projection")
    assert torch.allclose(w,d['global_weight'][:,None].expand_as(w),atol=1e-6)
