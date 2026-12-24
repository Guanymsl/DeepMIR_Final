# reviewer's extra scenarios for lora_gate.py (fake decoder)
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "gpu"))
import torch
from torch import nn
from lora_gate import LoraGate, gate_steps
class L(nn.Module):                       # PEFT-like: enable_adapters toggles flag AND requires_grad
    def __init__(s,d,seed):
        super().__init__(); g=torch.Generator().manual_seed(seed)
        s.w=nn.Parameter(torch.randn(d,d,generator=g)*.3,requires_grad=False)
        s.A=nn.Parameter(torch.randn(2,d,generator=g)*.3); s.B=nn.Parameter(torch.randn(d,2,generator=g)*.3); s.off=False
    def enable_adapters(s,on): s.off=not on; s.A.requires_grad_(on); s.B.requires_grad_(on)
    def forward(s,x):
        y=x@s.w.T
        return y if s.off else y+x@s.A.T@s.B.T
class Dec(nn.Module):                     # one self-attn-like q path, one cross-attn with K/V cache
    def __init__(s):
        super().__init__(); s.q=L(8,1); s.k=L(8,2); s.v=L(8,3); s.o=L(8,4)
    def forward(s,x,timestep=None,enc=None,cache=None):
        if cache is not None and 'k' in cache: k,v=cache['k'],cache['v']
        else:
            k,v=s.k(enc),s.v(enc)
            if cache is not None: cache.update(k=k,v=v)
        a=torch.softmax(s.q(x)@k.T,-1)@v
        return s.o(a)-x*timestep.reshape(-1)[0]
D=Dec(); LL=[D.q,D.k,D.v,D.o]; enc=torch.randn(5,8,generator=torch.Generator().manual_seed(9))
def gen(cache,on=None,n=50,manual=None):
    x=torch.randn(6,8,generator=torch.Generator().manual_seed(5)); c={} if cache else None
    with torch.no_grad():
        for k in range(n):
            if manual is not None: [m.enable_adapters(k in manual) for m in LL]
            x=x-D(x,timestep=torch.full((1,),1-k/n),enc=enc,cache=c)/n
    return x
nm=lambda a,b: float((a-b).abs().max())
allon=set(range(50)); base=gen(True,manual=set()); full=gen(True,manual=allon)
print('S1/S2 with cache: full diff',end=' ')
for name,ref in(('full',full),('none',base)):
    with LoraGate(D,LL,gate_steps(name,50),50) as g: r=gen(True); g.check_generation()
    print(name,nm(r,ref),end=' ')
print()
for name in('low04','low06','low08','high06'):
    with LoraGate(D,LL,gate_steps(name,50),50) as g: c=gen(True); g.check_generation(); u=gen(False)
    ref=gen(False,manual=gate_steps(name,50))
    print(name,'uncached-gate vs independent piecewise ref',nm(u,ref),'| cached-gate vs ref',round(nm(c,ref),4),'| |full-base|',round(nm(full,base),4), '| retention cached/uncached', round(float(((c-base)*(full-base)).sum()/((full-base)**2).sum()),3), round(float(((u-base)*(full-base)).sum()/((full-base)**2).sum()),3))
# E1: reference velocity under adapters_disabled while the gate is active
[m.enable_adapters(True) for m in LL]; x=torch.randn(6,8); t=torch.full((1,),.4)
cur=D(x,timestep=t,enc=enc).detach(); [m.enable_adapters(False) for m in LL]; ref=D(x,timestep=t,enc=enc).detach()
with LoraGate(D,LL,gate_steps('low06',50),50):
    [m.enable_adapters(False) for m in LL]; ref_g=D(x,timestep=t,enc=enc).detach()
print('E1 ref: true |cur-ref|',round(nm(cur,ref),4),'gated |cur-ref|',nm(cur,ref_g))
# exception + inference_mode
try:
    with LoraGate(D,LL,gate_steps('low06',50),50):
        with torch.inference_mode(): D(x,timestep=torch.ones(1),enc=enc); print('off in step 0:',D.q.off)
        raise ValueError
except ValueError: print('after exception: off',D.q.off,'grad',D.q.A.requires_grad,'hooks',len(D._forward_pre_hooks))
