import numpy as np
B, s2, phi = 0.3590565247139566, 0.07919981835090731, 0.8583503814708486
def F(n,p): return n + 2*sum((n-k)*p**k for k in range(1,n))
def cov_cross(p, nb=24, nt=6):
    # Cov(sum body e, sum tail e) for AR(1) unit marginal var, body t=0..23, tail t=24..29
    return sum(p**(t2-t1) for t1 in range(nb) for t2 in range(nb, nb+nt))
for p in (0.0, 0.5, 0.8, phi, 0.9):
    Sb, St, C = s2*F(24,p), s2*F(6,p), s2*cov_cross(p)
    K = St + 36*B
    w_doc = Sb/(4*K)
    w_full = (Sb - 4*C)/(4*K - C)
    # brute-force check
    ws = np.linspace(0, 2, 200001)
    f = (Sb + 2*ws*C + ws**2*K)/(24+6*ws)**2
    print(f"phi={p:.3f} w_doc={w_doc:.4f} w_with_cross={w_full:.4f} brute={ws[f.argmin()]:.4f}")
# iid derivation brute force
s=s2
ws=np.linspace(0,2,200001); f=(36*B*ws**2+(24+6*ws**2)*s)/(24+6*ws)**2
print("iid brute", ws[f.argmin()], s/(s+6*B))
# SGD ratio min
T=30; lam=np.linspace(0,1,100001); r=(1+lam**2*(T-1))/((1-lam)+lam*T); print("SGD min", lam[r.argmin()], r.min())
# L1 iid
def rho(l,T=30): return np.sqrt(T)*((1-l)/T+l)/np.sqrt(1+l**2*(T-1))
print([round(rho(l),3) for l in (0,0.1,0.25,0.5,0.75,1)])
# L1 Monte Carlo check of iid closed form with G=4 groups
rng=np.random.default_rng(0); G,T=4,30
for l in (0,0.25,1):
    cs=[];ds=[]
    for _ in range(20000):
        r=rng.standard_normal((G,T)); d=r-r.mean(0); R=r.mean(1); sig=R.std()
        a=(R-R.mean())/sig; D=r-r.mean(0)-R[:,None]+R.mean(); c=a[:,None]+l*D/sig
        cs.append(c[:,3]); ds.append(d[:,3])
    print("MC rho", l, np.corrcoef(np.concatenate(cs),np.concatenate(ds))[0,1], "closed", rho(l))
# T1 causal vs non-causal
for p in (0.5,1,2,3):
    for k in (2,4):
        W=40; base=np.mean(np.arange(W)**p)
        u_nc=int(np.ceil((k*base)**(1/p)))
        u_c=next(u for u in range(W,100000) if u**p>k*base)
        print(f"T1 p={p} k={k} noncausal={u_nc} causal(u>=W)={u_c} closed={W*(k/(p+1))**(1/p):.1f}")
# check E9 rule implication p=2.26,k=4,W=80
print("E9 closed form p=2.26:", 80*(4/3.26)**(1/2.26))
