"""Adaptive-lambda estimation error (Claude, Phase III). SYNTHETIC linear-Gaussian model (mc/k1_model.py).

True quality f_Q,u = alpha x_u + (1-alpha) mean_t x_t (partly local, partly global).
Proxy f_R = f_Q + bias * x_u on the last TAIL bins (tail-local RM bias); bias = 0 is the unbiased control.
Per batch (B prompts x G rollouts, group std, no clipping) we form the A3 global gradient gG and A6 local
gradient gL (K-dim). Plug-in adaptive lambda: cross-fit halves for a,b (target direction estimated by the
other half's A3 gradient, i.e. the PROXY direction), own-batch c,d,e; lambda_hat = argmax over [0,1] of
sign(a+lb)(a+lb)^2 / M(l). Optional averaging of the five moments over n consecutive batches.
Population quantities from a large MC; lambda*_Q uses the exact grad E[Q] (Stein), lambda*_R grad E[R].
Reports where lambda_hat lands and the TRUE one-step efficiency rho_Q(lambda_hat)/rho_Q(lambda*_Q)."""
import json, sys
import numpy as np
sys.path.insert(0, __file__.rsplit("\\", 1)[0].rsplit("/", 1)[0])
from k1_model import Model
from common import credit_np, save_json

T, K, G, TAIL = 30, 6, 4, 6
GRID = np.linspace(0, 1, 101)

def build(alpha, bias):
    m = Model(T=T, K=K, rho=0.7, kind="cos")
    gQ = alpha * np.eye(T) + (1 - alpha) / T
    gR = gQ.copy(); gR[np.arange(T - TAIL, T), np.arange(T - TAIL, T)] += bias
    return m, gQ, gR

def batch_grads(m, gR, rng, N, B):
    x, eta, _ = m.sample(rng, (N, B, G))
    r = x @ gR.T + rng.standard_normal(x.shape)
    c, ag, loc, den, _ = credit_np(r, 1.0, clip=False)
    hG = np.einsum("nbg,nbgt,tk->nbk", ag, eta / T, m.Bm)      # per-group global grad
    hL = np.einsum("nbgt,nbgt,tk->nbk", loc, eta / T, m.Bm)    # per-group local grad (same time mass q=1/T)
    return hG, hL

def rho(a, b, c, d, e, lam):
    s = a + lam * b
    return np.sign(s) * s ** 2 / (c + 2 * d * lam + e * lam ** 2)

def best(a, b, c, d, e):
    return GRID[np.argmax(rho(a[..., None], b[..., None], c[..., None], d[..., None], e[..., None], GRID), -1)]

def run(alpha, bias, B, navg, Nbatch=6000, seed=0):
    rng = np.random.default_rng(seed)
    m, gQ, gR = build(alpha, bias)
    gstarQ = m.Bm.T @ (np.full(T, 1 / T) @ gQ); gstarR = m.Bm.T @ (np.full(T, 1 / T) @ gR)
    # population moments at batch size B
    pops = []
    for _ in range(8):
        hG, hL = batch_grads(m, gR, rng, 4000, B)
        gGb, gLb = hG.mean(1), hL.mean(1)
        pops.append((gGb.mean(0), gLb.mean(0), (gGb ** 2).sum(1).mean(), (gGb * gLb).sum(1).mean(), (gLb ** 2).sum(1).mean()))
    EgG = np.mean([p[0] for p in pops], 0); EgL = np.mean([p[1] for p in pops], 0)
    c, d, e = (np.mean([p[i] for p in pops]) for i in (2, 3, 4))
    lamQ = best(np.array(gstarQ @ EgG), np.array(gstarQ @ EgL), np.array(c), np.array(d), np.array(e))
    lamR = best(np.array(gstarR @ EgG), np.array(gstarR @ EgL), np.array(c), np.array(d), np.array(e))
    rhoQ = lambda l: rho(gstarQ @ EgG, gstarQ @ EgL, c, d, e, l)
    # plug-in estimates
    hG, hL = batch_grads(m, gR, rng, Nbatch, B)
    h = B // 2
    G1, G2, L1, L2 = hG[:, :h].mean(1), hG[:, h:].mean(1), hL[:, :h].mean(1), hL[:, h:].mean(1)
    gGb, gLb = hG.mean(1), hL.mean(1)
    mom = np.stack([(G1 * G2).sum(1), 0.5 * ((L1 * G2).sum(1) + (L2 * G1).sum(1)),
                    (gGb ** 2).sum(1), (gGb * gLb).sum(1), (gLb ** 2).sum(1)], 1)
    mom = mom[: (len(mom) // navg) * navg].reshape(-1, navg, 5).mean(1)
    lh = best(*[mom[:, i] for i in range(5)])
    eff = rhoQ(lh) / rhoQ(lamQ)
    return {"alpha": alpha, "bias": bias, "B": B, "navg": navg, "lam_star_Q": float(lamQ), "lam_star_R": float(lamR),
            "lam_hat_q10_50_90": [float(np.quantile(lh, q)) for q in (0.1, 0.5, 0.9)],
            "frac_at_0": float((lh == 0).mean()), "frac_at_1": float((lh == 1).mean()),
            "median_abs_err_vs_R": float(np.median(np.abs(lh - lamR))), "median_abs_err_vs_Q": float(np.median(np.abs(lh - lamQ))),
            "true_eff_hat_mean": float(eff.mean()), "true_eff_fixed": {str(l): float(rhoQ(l) / rhoQ(lamQ)) for l in (0.0, 0.25, 0.5, 1.0)},
            "true_eff_lamR": float(rhoQ(lamR) / rhoQ(lamQ)), "n_estimates": int(len(lh))}

if __name__ == "__main__":
    out = []
    for alpha in (0.3, 0.8):
        for bias in (0.0, 1.0):
            for B in (8, 32):
                for navg in (1, 20):
                    r = run(alpha, bias, B, navg)
                    out.append(r)
                    print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k != "true_eff_fixed"}), {k: round(v, 3) for k, v in r["true_eff_fixed"].items()}, flush=True)
    save_json("adaptive_lambda.json", out)
