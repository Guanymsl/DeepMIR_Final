"""Exact numerical checks (no training):
N2  per-frame NFT optimum: for a discrete x0 law, fixed x_t, minimise the population NFT loss over the free
    per-frame output v (closed form of a quadratic) and compare with v_o + (2/beta) Cov(w_m, u_m | x_t).
W1  stationary Gaussian prior on a ring: the normalised posterior influence kernel Gamma(t) = Phi * Cov(x0|x_t)
    gets monotonically more local (centre-tap share up, spectral ratio up) as noise t decreases, if S(w) <= S(0)."""
import numpy as np, json
from pathlib import Path
rng = np.random.default_rng(0)
out = {}
# ---------- N2 ----------
T, n, beta, t = 6, 40, 0.7, 0.55
X0 = rng.normal(size=(n, T)); p0 = rng.dirichlet(np.ones(n))
r = np.tanh(X0 @ rng.normal(size=(T, T)) * 0.5)              # per-frame rewards depend on several frames
W = 0.5 + 0.4 * np.tanh(r + 0.3 * r.mean(1, keepdims=True))   # per-frame weights in (0,1)
xt = rng.normal(size=T) * 0.6
eps = (xt[None] - (1 - t) * X0) / t                             # eps implied by each x0 given x_t
lik = np.exp(-0.5 * (eps ** 2).sum(1)) / t ** T
post = p0 * lik; post /= post.sum()
u = (xt[None] - X0) / t                                          # target velocity eps - x0
vo = post @ u                                                    # old policy = posterior mean velocity
# population loss per frame: E[w ||beta v + (1-beta) vo - u||^2 + (1-w) ||(1+beta) vo - beta v - u||^2 | x_t]
# quadratic in v_m: a v^2 + b v + c ; minimiser -b/(2a)
v_star = np.empty(T)
for m in range(T):
    w, um = W[:, m], u[:, m]
    A = post @ (w * beta ** 2 + (1 - w) * beta ** 2)
    B = post @ (w * 2 * beta * ((1 - beta) * vo[m] - um) + (1 - w) * (-2 * beta) * ((1 + beta) * vo[m] - um))
    v_star[m] = -B / (2 * A)
cov = np.array([post @ ((W[:, m] - post @ W[:, m]) * (u[:, m] - vo[m])) for m in range(T)])
pred = vo + 2 / beta * cov
out["N2_max_abs_err"] = float(np.abs(v_star - pred).max()); out["N2_scale"] = float(np.abs(v_star - vo).max())
cov_x0 = np.array([post @ ((W[:, m] - post @ W[:, m]) * (X0[:, m] - post @ X0[:, m])) for m in range(T)])
out["N2_u_vs_x0_form_err"] = float(np.abs(cov + cov_x0 / t).max())
# ---------- W1 ----------
Tn = 64; d = np.minimum(np.arange(Tn), Tn - np.arange(Tn))
res = []
for xi in (2.0, 5.0, 10.0):
    S = np.real(np.fft.fft(np.exp(-d / xi)))                     # OU-type prior, low-pass: S(w) <= S(0)
    Phi = np.real(np.fft.fft(np.where(d <= 2, 1.0, 0.0) / 5))    # 5-frame centred RM window
    prev = None
    for tt in (0.95, 0.8, 0.6, 0.4, 0.2, 0.05):
        rho = ((1 - tt) / tt) ** 2
        G = Phi * S / (1 + rho * S)                              # spectrum of Gamma(t)
        k = np.real(np.fft.ifft(G))
        centre_share = k[0] / k.sum()                            # Gamma_mm / sum_k Gamma_km
        width = np.sqrt((k * d ** 2).sum() / k.sum())
        res.append({"xi": xi, "t": tt, "centre_share": round(float(centre_share), 4), "rms_width": round(float(width), 3)})
        if prev is not None: assert centre_share >= prev - 1e-12
        prev = centre_share
out["W1_table"] = res
Path(__file__).resolve().parents[1].joinpath("results/check_n2_w1.json").write_text(json.dumps(out, indent=1))
print("N2 max|v*-pred| =", out["N2_max_abs_err"], "(scale", round(out["N2_scale"], 3), ") u/x0 form err", out["N2_u_vs_x0_form_err"])
for x in res: print(x)
