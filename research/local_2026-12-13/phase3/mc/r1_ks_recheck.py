"""Re-check of the two marginal G=4 KS p-values in r1_groupstd.json on fresh, larger samples."""
import math
import numpy as np
from scipy import stats
from common import save_json
out = {}
for seed in (1, 2, 3):
    rng = np.random.default_rng(seed)
    G, N = 4, 2_000_000
    R = rng.standard_normal((N, G)); s = R.std(1); l = rng.standard_normal(N)
    k1 = stats.kstest(G * s ** 2, stats.chi2(G - 1).cdf)
    k2 = stats.kstest(l / s * math.sqrt((G - 1) / G), stats.t(G - 1).cdf)
    out[f"seed{seed}"] = {"chi2_law_ks_p": float(k1.pvalue), "chi2_law_ks_stat": float(k1.statistic),
                          "t_law_ks_p": float(k2.pvalue), "t_law_ks_stat": float(k2.statistic), "N": N}
    print(out[f"seed{seed}"])
save_json("r1_ks_recheck.json", out)
