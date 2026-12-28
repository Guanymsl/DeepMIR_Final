import numpy as np
rng=np.random.default_rng(1); G,T,N=4,30,40000
r=rng.standard_normal((N,G,T))
d=r-r.mean(1,keepdims=True); R=r.mean(2); sig=R.std(1)+1e-4
a=(R-R.mean(1,keepdims=True))/sig[:,None]
D=r-r.mean(1,keepdims=True)-R[:,:,None]+R.mean(1)[:,None,None]
for l in (0,0.1,0.25,0.5,0.75,1.0):
    c=a[:,:,None]+l*D/sig[:,None,None]
    cc=np.clip(c,-5,5)
    pr=np.mean([np.corrcoef(c[:,:,t].ravel(),d[:,:,t].ravel())[0,1] for t in range(T)])
    pc=np.mean([np.corrcoef(cc[:,:,t].ravel(),d[:,:,t].ravel())[0,1] for t in range(T)])
    # within-group (sigma-free) alignment: corr of sigma*c with d
    pw=np.mean([np.corrcoef((c*sig[:,None,None])[:,:,t].ravel(),d[:,:,t].ravel())[0,1] for t in range(T)])
    print(f"iid G=4 lam={l}: pooled unclipped {pr:.3f}  clipped(A=5) {pc:.3f}  sigma-removed {pw:.3f}")
