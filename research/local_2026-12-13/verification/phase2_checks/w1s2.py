import numpy as np
B, s2obs, phi = 0.3590565247139566, 0.07919981835090731, 0.8583503814708486
def F(n,p): return n + 2*sum((n-k)*p**k for k in range(1,n))
# expected demeaned sample variance factor (with n/(n-1) correction) under AR(1) unit var
n=24; fac=(1-F(n,phi)/n**2)*n/(n-1)
s2=s2obs/fac
C=s2*sum(phi**(t2-t1) for t1 in range(24) for t2 in range(24,30))
Sb,St=s2*F(24,phi),s2*F(6,phi); K=St+36*B
print("factor",fac,"s2 corrected",s2,"w* with cross",(Sb-4*C)/(4*K-C),"doc formula",Sb/(4*K))
