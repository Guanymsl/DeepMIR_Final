# independent: (A) quadrature of the retention integrals, (B) RK4 ODE of gated linear flow, (C) 50-step Euler as the sampler does
import numpy as np
from scipy.integrate import quad, solve_ivp
T={0.3:(.37,.66,.86,.19,.45,.72),1:(.17,.45,.76,.07,.27,.61),3:(.07,.24,.60,.03,.13,.46),4.5:(.05,.18,.53,.02,.10,.40),10:(.02,.10,.38,.01,.05,.27)}
sig=lambda t,s2: np.sqrt(t*t+(1-t)**2*s2)
# velocity error e(t): tilt -> mean shift d of x0: v changes by [ -(post mean shift) ]/t ; post mean shift = d*t^2/sig^2
tilt=lambda t,s2: -(t/sig(t,s2)**2)
# NFT: post-mean shift = Cov(A,x0|xt)/(c a_t), Cov prop. to posterior var; velocity error = -Cov/(c a_t), a_t prop 1/sqrt(t^2+(1-t)^2)
# (objective acts on v; v=(x_t-x0)/t => e_v = -(1/t) Cov(A,x0|xt)/(..)) both conventions tried
def nftv(t,s2,conv):
    pv=s2*t*t/sig(t,s2)**2
    e=-pv*np.sqrt(t*t+(1-t)**2)
    return e/t if conv=='v' else e
av=lambda t,s2: (t-(1-t)*s2)/sig(t,s2)**2   # base velocity slope for zero-mean N(0,s2)
def ode(e,s2,tc):
    f=lambda t,y:[av(t,s2)*y[0]+(e(t) if t<=tc else 0)]
    y=0.
    if tc<1: pass
    r=solve_ivp(f,(tc,0),[0.],rtol=1e-10,atol=1e-13,max_step=.01); return r.y[0,-1]
def euler(e,s2,tc,n=50):
    d=0.
    for k in range(n):
        t=1-k/n
        d-= (av(t,s2)*d+(e(t) if t<=tc+1e-9 else 0))/n
    return d
def q(e,s2,tc): return quad(lambda t:-e(t)*np.sqrt(s2)/sig(t,s2),0,tc,epsabs=1e-12)[0]
mx={}
for conv in('x0','v'):
  print('NFT conv',conv)
  for s2,row in T.items():
    out=[]
    for i,(nm,tc) in enumerate([(m,t) for m in('tilt','nft') for t in(.4,.6,.8)]):
        e=(lambda t:tilt(t,s2)) if nm=='tilt' else (lambda t:nftv(t,s2,conv))
        a=q(e,s2,tc)/q(e,s2,1); b=ode(e,s2,tc)/ode(e,s2,1); c=euler(e,s2,tc)/euler(e,s2,1)
        out.append(f'{row[i]:.2f}|{a:.4f}|{b:.4f}|{c:.4f}|{a-row[i]:+.4f}')
        k=(conv,nm); m=mx.setdefault(k,[0,0,0]); m[0]=max(m[0],abs(a-row[i]));m[1]=max(m[1],abs(a-b));m[2]=max(m[2],abs(c-row[i]))
    print(s2,*out)
print('max |quad-table|, |quad-ode|, |euler50-table|',mx)
