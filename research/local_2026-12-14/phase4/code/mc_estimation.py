"""CPU Monte Carlo for the estimation-theory propositions (MATH_PHASE4 §5). SYNTHETIC linear-Gaussian model.
Rollout: latent z ~ N(0, I_T); rewards r = A z + e_r (A banded, half-width Br: true influence band);
per-position score vectors s_m = z_m u_m + f v + e_m  (f ~ N(0,1) shared factor = parameter sharing, E[s_m] = 0).
Then Gamma_km = Cov(r_k, s_m) = A_km u_m (exactly banded).  Estimand mu0 = (1/T) sum_km Gamma_km (gradient of E[mean r]).
Estimators from a group of G rollouts use unbiased sample covariances C_km (= RLOO / U-statistic form):
  W-family  g_W = sum_km W_km C_km;  A3: W = J/T;  local: W = I;  A6(lam): (1-lam) J/T + lam I;  band(B): J_B/T.
  band+CV: band estimator minus beta' U_out, U_out = out-of-band C_km (unbiased estimators of 0), beta cross-fitted."""
import numpy as np, json
from pathlib import Path
rng = np.random.default_rng(1)
T, d, G = 12, 3, 8
def setup(Br=2, shared=1.0, noise=1.0, bias=None, seed=0):
    r_ = np.random.default_rng(seed)
    A = np.zeros((T, T))
    for k in range(T):
        for m in range(T):
            if abs(k - m) <= Br: A[k, m] = 1.0 / (1 + abs(k - m))
    U = r_.normal(size=(T, d)); V = r_.normal(size=d)
    return dict(A=A, U=U, V=V, shared=shared, noise=noise, bias=bias)
def rollouts(P, n, rng):
    z = rng.normal(size=(n, T)); f = rng.normal(size=(n, 1))
    r = z @ P["A"].T + P["noise"] * rng.normal(size=(n, T))
    if P["bias"] is not None:                      # proxy bias: local, on the tail positions, depends on own z_k
        r = r + P["bias"][None] * z
    s = z[:, :, None] * P["U"][None] + P["shared"] * f[:, :, None] * P["V"][None, None] + 0.5 * rng.normal(size=(n, T, d))
    return r, s
def gamma(P, with_bias=True):
    A = P["A"] + (np.diag(P["bias"]) if (with_bias and P["bias"] is not None) else 0)
    return A[:, :, None] * P["U"][None]               # Gamma_km = Cov(r_k, s_m) = A_km u_m
def C_hat(r, s):                                       # unbiased sample covariance per group, [ng, T, T, d]
    rc = r - r.mean(1, keepdims=True)
    return np.einsum("gik,gimd->gkmd", rc, s) / (r.shape[1] - 1)
def W_of(name, lam=0.0, B=0):
    k = np.arange(T)
    if name == "A3": return np.ones((T, T)) / T
    if name == "local": return np.eye(T)
    if name == "A6": return (1 - lam) * np.ones((T, T)) / T + lam * np.eye(T)
    if name == "band": return (np.abs(k[:, None] - k[None]) <= B) / T
def stats(est, target):
    m = est.mean(0); bias = m - target
    var = est.var(0).sum(); mse = ((est - target) ** 2).sum(1).mean()
    cos = float(m @ target / np.linalg.norm(m) / np.linalg.norm(target))
    e2 = (est ** 2).sum(1).mean()                      # scale-free MSE: best scalar c (learning rate absorbs scale)
    smse = 1 - (m @ target) ** 2 / (e2 * (target @ target))
    return {"rel_bias": float(np.linalg.norm(bias) / np.linalg.norm(target)), "rel_var": float(var / (target @ target)),
            "scale_free_mse": float(smse),
            "rel_mse": float(mse / (target @ target)), "cos_mean": cos}
out = {}
# ---------------- E2: unbiasedness, BLUE under band locality, control variates, efficiency -----------------
P = setup(Br=2)
mu0 = gamma(P).sum((0, 1)) / T
ng = 40000
r, s = rollouts(P, ng * G, rng); r = r.reshape(ng, G, T); s = s.reshape(ng, G, T, d)
C = C_hat(r, s)
res = {}
for name, kw in [("A3", {}), ("local", {}), ("A6_0.25", {"lam": .25}), ("A6_1", {"lam": 1.}), ("band1", {"B": 1}), ("band2", {"B": 2}), ("band4", {"B": 4})]:
    base = "A6" if name.startswith("A6") else ("band" if name.startswith("band") else name)
    W = W_of(base, **kw)
    est = np.einsum("km,gkmd->gd", W, C)
    res[name] = stats(est, mu0)
# band + cross-fitted control variates on out-of-band zero-mean statistics (per parameter dim, scalar features)
Wb = W_of("band", B=2); kk = np.arange(T); out_mask = np.abs(kk[:, None] - kk[None]) > 2
est_b = np.einsum("km,gkmd->gd", Wb, C)
Uo = C[:, out_mask, :]                                  # [ng, n_out, d]
feat = Uo.reshape(ng, -1)
half = ng // 2
def cv(est, feat, tr, te):
    X = feat[tr] - feat[tr].mean(0); Y = est[tr] - est[tr].mean(0)
    beta = np.linalg.lstsq(X, Y, rcond=None)[0]
    return est[te] - feat[te] @ beta
e1 = cv(est_b, feat, slice(0, half), slice(half, None)); e2 = cv(est_b, feat, slice(half, None), slice(0, half))
res["band2+CV(crossfit)"] = stats(np.concatenate([e2, e1]), mu0)
# population efficiency bound (residual variance of band estimator on ALL out-of-band zero statistics, in-sample OLS)
X = feat - feat.mean(0); Y = est_b - est_b.mean(0)
beta_all = np.linalg.lstsq(X, Y, rcond=None)[0]
resid = Y - X @ beta_all
res["efficiency_bound_band2"] = {"rel_var": float(resid.var(0).sum() / (mu0 @ mu0))}
out["E2_band_model_Br2_G8"] = res
# ---------------- E2b: no UMVUE - optimal CV coefficient depends on P --------------------------------------------
cmp = {}
for tag, sh in (("shared0", 0.0), ("shared2", 2.0)):
    Pq = setup(Br=2, shared=sh)
    rq, sq = rollouts(Pq, 20000 * G, rng); rq = rq.reshape(-1, G, T); sq = sq.reshape(-1, G, T, d)
    Cq = C_hat(rq, sq); eb = np.einsum("km,gkmd->gd", Wb, Cq); fq = Cq[:, out_mask, :].reshape(len(Cq), -1)
    Xq = fq - fq.mean(0); Yq = eb - eb.mean(0)
    cmp[tag] = {"beta": np.linalg.lstsq(Xq, Yq, rcond=None)[0], "X": Xq, "Y": Yq}
for a_ in cmp:
    for b_ in cmp:
        Y, X = cmp[b_]["Y"], cmp[b_]["X"]
        cmp[a_].setdefault("var_at", {})[b_] = float((Y - X @ cmp[a_]["beta"]).var(0).sum())
out["E2b_no_UMVUE"] = {f"beta_from_{a_}": {f"var_at_{b_}": round(v, 4) for b_, v in cmp[a_]["var_at"].items()} for a_ in cmp}
out["E2b_no_UMVUE"]["beta_norm"] = {a_: float(np.linalg.norm(cmp[a_]["beta"])) for a_ in cmp}
# ---------------- E3: bias amplification by local credit ------------------------------------------------------
amp = []
for Br in (0, 2, 5):
    bias = np.zeros(T); bias[-3:] = 0.6                 # local tail bias: Beta_km = 0.6 * 1[k=m in tail] u_m
    Pb = setup(Br=Br, bias=bias)
    Gs = gamma(Pb, with_bias=False); Gb = gamma(Pb, with_bias=True) - Gs
    mu_s, D_s = Gs.sum((0, 1)) / T, np.einsum("mmd->d", Gs)
    mu_b, D_b = Gb.sum((0, 1)) / T, np.einsum("mmd->d", Gb)
    for lam in (0, .1, .25, .5, 1):
        sig = (1 - lam) * mu_s + lam * D_s; bb = (1 - lam) * mu_b + lam * D_b
        amp.append({"Br_signal": Br, "lam": lam, "bias_to_signal": float(np.linalg.norm(bb) / np.linalg.norm(sig)),
                    "L_signal": float(np.linalg.norm(D_s) / np.linalg.norm(mu_s)), "L_bias": float(np.linalg.norm(D_b) / np.linalg.norm(mu_b))})
out["E3_bias_amplification"] = amp
# ---------------- E4: minimax linear shrinkage with bounded bias (closed form vs grid) ---------------------------
chk = []
for S, eps, s2 in [(1.0, 0.3, 0.2), (1.0, 0.8, 0.05), (1.0, 1.2, 0.1), (0.5, 0.1, 0.5)]:
    v = np.linspace(0, 1, 100001)
    worst = ((1 - v) * S + v * eps) ** 2 + v ** 2 * s2
    v_grid = float(v[worst.argmin()])
    v_cf = 0.0 if eps >= S else min(1.0, S * (S - eps) / ((S - eps) ** 2 + s2))
    chk.append({"S": S, "eps": eps, "sigma2_over_n": s2, "v_grid": round(v_grid, 5), "v_closed": round(v_cf, 5)})
out["E4_minimax_shrinkage"] = chk
Path(__file__).resolve().parents[1].joinpath("results/mc_estimation.json").write_text(json.dumps(out, indent=1))
for k_, v_ in out["E2_band_model_Br2_G8"].items(): print(k_, {a: round(b, 4) for a, b in v_.items()})
print("E2b", out["E2b_no_UMVUE"])
for a in amp: print("E3", a)
for c in chk: print("E4", c)
