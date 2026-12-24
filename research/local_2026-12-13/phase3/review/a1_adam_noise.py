"""A1: Adam on a pure-noise coordinate. Per-step |update| vs displacement after n steps (lr = 1)."""
import numpy as np
rng = np.random.default_rng(0)
K, n, b1, b2 = 20000, 2000, 0.9, 0.999
m = np.zeros(K); v = np.zeros(K); x = np.zeros(K); steps = []
for t in range(1, n + 1):
    g = rng.standard_normal(K)
    m = b1 * m + (1 - b1) * g; v = b2 * v + (1 - b2) * g * g
    u = (m / (1 - b1 ** t)) / (np.sqrt(v / (1 - b2 ** t)) + 1e-12)
    x -= u
    if t > 1000: steps.append(u.std())
print(f"per-step update sd (t>1000): {np.mean(steps):.3f}  (doc 0.23)")
print(f"displacement sd after n={n}: {x.std():.1f} = {x.std()/np.sqrt(n):.3f} * sqrt(n)  (0.23*sqrt(n) would be {0.229*np.sqrt(n):.1f})")
