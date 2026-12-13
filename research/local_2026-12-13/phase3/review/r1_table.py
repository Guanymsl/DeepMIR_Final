"""Recompute every number of the R1 table and the S1 numbers in math/MATH_PHASE3.md."""
import math
for G in (4, 8, 16, 32):
    Es = math.sqrt(2 / G) * math.gamma(G / 2) / math.gamma((G - 1) / 2)
    Einv = math.sqrt(G / 2) * math.gamma((G - 2) / 2) / math.gamma((G - 1) / 2)
    kap = Einv / (Es * G / (G - 1))
    E2 = G / (G - 3)
    nu = G - 1
    kurt = math.inf if nu <= 4 else 3 + 6 / (nu - 4)
    print(f"G={G}: sqrt(G-1)={math.sqrt(G-1):.3f} E[s/sig]={Es:.4f} E[sig/s]={Einv:.4f} kappa={kap:.4f} "
          f"(G-1)/(G-2)={(G-1)/(G-2):.4f} ratio={Einv/Es:.4f} G/(G-2)={G/(G-2):.4f} E[sig2/s2]={E2:.3f} kurt(t_{nu})={kurt:.3f}")
n = 24
import numpy as np
rng = np.random.default_rng(0)
x = np.sqrt(rng.chisquare(n, 4_000_000) / n)
print(f"S1 pooled dof 24: E[s^]E[1/s^]-1 = {x.mean()*(1/x).mean()-1:.4f}  (doc ~1/(2 dof) = {1/(2*n):.4f}); bound sqrt(24)={math.sqrt(24):.3f}")
