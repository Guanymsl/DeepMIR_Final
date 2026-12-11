import glob, json, sys
import numpy as np
root=sys.argv[1]; T,W,CLIP=30,5,5.0
def box(x):
    k=np.ones(W)/W; n=np.convolve(np.ones(T),np.ones(W),mode="same")/W
    return np.stack([np.convolve(r,k,mode="same") for r in x])/n
rs=[]
for p in sorted(glob.glob(f"{root}/formal_A3_s4[234]_lane*/train_log.jsonl")):
    for line in open(p):
        r=np.asarray(json.loads(line)["r"],float)
        if r.shape==(4,T): rs.append(r)
pos_all=[];ratio=[];sat=[];share=[]
for r in rs:
    R=r.mean(1); denom=R.std()+1e-4; dev=r-R[:,None]
    pos_all.append(dev.mean(0))
    ag=(R-R.mean())/denom
    dc=dev-dev.mean(0,keepdims=True); dc=dc-dc.mean(1,keepdims=True)   # double centred
    th=box(dc); th=th-th.mean(1,keepdims=True)                           # theory: box adjoint
    ratio.append([np.sqrt((x**2).mean())/(np.sqrt((ag**2).mean())+1e-12) for x in (dc/denom,th/denom)])
    sat.append([(((.5+(ag[:,None]+x)/(2*CLIP))<=0)|((.5+(ag[:,None]+x)/(2*CLIP))>=1)).mean() for x in (dc/denom,th/denom)])
P=np.array(pos_all); g=P.mean(0)
print("global mean profile (30 s):",np.round(g,2).tolist())
print("var of global profile:",round(float(g.var()),4),"| mean per-group profile var:",round(float(P.var(1).mean()),4))
print("edge seconds (0,1,28,29) share of global-profile energy:",round(float((g[[0,1,28,29]]**2).sum()/(g**2).sum()),3))
print("double-centred local rms/ag median:",np.round(np.median(np.array(ratio),0),3).tolist(),"(raw dc, theory box)")
print("saturation mean:",np.round(np.mean(np.array(sat),0),4).tolist(),"(raw dc, theory box)")
