"""Pooled-std theory check (Claude, Phase III). Homogeneous Gaussian rewards, T bins, G per group, B groups per batch.
Scales: 'group' (population std of the group's R), 'pool' (batch_centered: centre R within each group, pool over the
B*G centred values, own group included), 'indep' (scale independent of the batch, e.g. lagged running std; taken = sigma).
Theory (s^2 = sigma^2 chi2_nu / n,  group: nu = G-1, n = G;  pool: nu = B(G-1), n = BG):
  global multiplier vs fixed sigma  m_glob = E[s/sigma] * G/(G-1)
  local  multiplier vs fixed sigma  m_loc  = E[sigma/s] (local numerator independent of s)
  effective-lambda inflation        kappa  = m_loc / m_glob = nu/(nu-1)
  global RMS  E[a^2] = 1 exactly for group and pool (exchangeability);  local RMS^2 factor E[sigma^2/s^2] = n/(nu-2)
  local excess kurtosis 6/(nu-4) for nu > 4 (scale mixture with chi2_nu)
  heterogeneous prompt scales sigma_b = e^{tau Z}: pooled weights prompts by sigma_b/sigma_rms; dispersion-only SNR factor
  E[w]/sqrt(E[w^2]) = e^{-tau^2/2} (denominator fluctuation adds more loss)."""
import json, math, sys
import numpy as np
sys.path.insert(0, __file__.rsplit("\\", 1)[0].rsplit("/", 1)[0])
from common import save_json
from scipy.special import gammaln
def Es(nu, n, p):  # E[(s/sigma)^p], s^2 = sigma^2 chi2_nu / n
    return math.exp(p / 2 * math.log(2 / n) + gammaln((nu + p) / 2) - gammaln(nu / 2)) if nu + p > 0 else float("inf")
def theory(G, B):
    out = {}
    for name, nu, n in (("group", G - 1, G), ("pool", B * (G - 1), B * G)):
        mg, ml = Es(nu, n, 1) * G / (G - 1), Es(nu, n, -1)
        out[name] = {"nu": nu, "m_glob": mg, "m_loc": ml, "kappa": ml / mg, "kappa_formula": nu / (nu - 1),
                     "local_rms_factor": math.sqrt(n / (nu - 2)) if nu > 2 else float("inf"),
                     "local_excess_kurtosis": 6 / (nu - 4) if nu > 4 else float("inf")}
    out["lambda_match_expectation_pool_over_group"] = out["group"]["kappa"] / out["pool"]["kappa"]
    out["lambda_match_rms_pool_over_group"] = out["group"]["local_rms_factor"] / out["pool"]["local_rms_factor"]
    return out
def mc(G, B, n_batch=200000, T=30, seed=0):
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n_batch, B, G))                     # signal direction carried by R
    R = z                                                        # sigma = 1
    e = rng.standard_normal((n_batch, B, G, T)); e -= e.mean(-1, keepdims=True); loc_num = e - e.mean(-2, keepdims=True)
    y = rng.standard_normal((n_batch, B, G, T))                  # independent local signal channel
    Rc = R - R.mean(-1, keepdims=True)
    res = {}
    for name in ("group", "pool", "indep"):
        s = {"group": Rc.std(-1, keepdims=True), "pool": np.sqrt((Rc ** 2).mean((-1, -2), keepdims=True)), "indep": np.ones_like(Rc[..., :1])}[name]
        a = Rc / s; ell = loc_num / s[..., None]
        m_glob = float((a * z).mean() / ((Rc * z).mean()))      # vs fixed sigma
        m_loc = float((ell * (loc_num)).mean() / (loc_num ** 2).mean())
        k = ell.ravel(); kurt = float(((k - k.mean()) ** 4).mean() / k.var() ** 2 - 3)
        res[name] = {"m_glob": m_glob, "m_loc": m_loc, "kappa": m_loc / m_glob, "global_rms2": float((a ** 2).mean()),
                     "local_rms_factor": float(math.sqrt((ell ** 2).mean() / (loc_num ** 2).mean())), "local_excess_kurtosis_sample": kurt}
    return res
def hetero(tau, G=4, B=8, n_batch=40000, seed=1):
    """gradient SNR of the batch-mean global signal: each prompt carries signal z with scale sigma_b."""
    rng = np.random.default_rng(seed)
    sig = np.exp(tau * rng.standard_normal((n_batch, B, 1)))
    mu = 0.3
    x = rng.standard_normal((n_batch, B, G)); z = x.copy()
    R = sig * (mu * z + x)                                       # reward carries signal through z
    Rc = R - R.mean(-1, keepdims=True)
    out = {}
    for name in ("group", "pool"):
        s = Rc.std(-1, keepdims=True) if name == "group" else np.sqrt((Rc ** 2).mean((-1, -2), keepdims=True))
        gstat = ((Rc / s) * z).mean((-1, -2))                    # projection of the update on the signal direction
        out[name] = float(gstat.mean() / gstat.std())
    out["pool_over_group"] = out["pool"] / out["group"]; out["dispersion_formula_e^-tau2/2"] = math.exp(-tau ** 2 / 2)
    return out
if __name__ == "__main__":
    res = {"theory": {f"G{G}_B{B}": theory(G, B) for G in (4, 8, 16, 32) for B in (8, 32)},
           "mc_G4_B8": mc(4, 8), "mc_G8_B8": mc(8, 8, n_batch=80000),
           "hetero": {str(t): hetero(t) for t in (0.0, 0.076, 0.25, 0.5, 1.0)}}
    save_json("pooled_std_theory.json", res)
    t = res["theory"]["G4_B8"]; print("theory G4 B8", json.dumps(t, indent=0)[:900])
    print("mc G4 B8", json.dumps(res["mc_G4_B8"], indent=0)); print("mc G8 B8", json.dumps(res["mc_G8_B8"], indent=0))
    print("hetero", json.dumps(res["hetero"], indent=0))
    for G in (4, 8, 16, 32):
        for B in (8, 32):
            t = res["theory"][f"G{G}_B{B}"]
            print(G, B, "kappa grp/pool", round(t["group"]["kappa"], 4), round(t["pool"]["kappa"], 4), "rms grp/pool", round(t["group"]["local_rms_factor"], 3), round(t["pool"]["local_rms_factor"], 3),
                  "kurt", t["group"]["local_excess_kurtosis"], round(t["pool"]["local_excess_kurtosis"], 3), "match E/RMS", round(t["lambda_match_expectation_pool_over_group"], 4), round(t["lambda_match_rms_pool_over_group"], 3))
