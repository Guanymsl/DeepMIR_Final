"""S1: robust scale estimators for the A6 credit, G=4, B=8 prompts, T=30.

Model: K1 linear-Gaussian shared-basis policy ("nonlocal" rewards of k1_kernel), one batch =
B prompts x G samples; prompt b has a reward-scale multiplier nu_b (homogeneous: nu_b = 1;
heterogeneous: log nu_b ~ N(0, tau^2), redrawn every batch) and r_b = nu_b * (f(x) + noise).
True per-prompt std of R: sigma_b = nu_b * sigma_0 (sigma_0 from a pilot).
S streams of consecutive batches are simulated in parallel (needed for the lagged EMA).

Scale estimators s_hat (denominator s_hat + eps, as in the vendored code):
  a      group std s_b                                  (vendored A6 default)
  b      pooled within-prompt std over the B prompts    (batch_centered; own group included)
  b_ex   leave-own-prompt-out pooled std                (extra)
  c      lagged EMA (decay .9) of the batch_centered variance (RunningRewardStd semantics)
  d25/d50  sqrt((1-a) s_b^2 + a s_pool^2), a = .25/.5
  e50/e75  max(s_b, f s_pool), f = .5/.75
  oracle sigma_b (null control: inflation 1)
Metrics (steps >= burn-in), SE from 20 jackknife blocks of streams:
  E[sigma_b/s_hat]; kappa_eff (signal-slope: local slope / global slope vs fixed-sigma_b credit);
  Var and kurtosis of the local credit entries (kurtosis on the first half vs all: divergence check);
  P(|c| > L) at lam=1; max |a_b,i| and P(|a| > L); gradient SNR ||E g||^2 / tr Cov(g) per batch with
  the clip mapping at lam = 1 and 0.5, and cos(E g, grad E[R]).
"""
import math
import sys
import time

import numpy as np

from common import save_json, EPS
from k1_kernel import make

T, G, B, Lc = 30, 4, 8, 5.0
EST = ("a", "b", "b_ex", "c", "d25", "d50", "e50", "e75", "oracle")
LAMS = (0.5, 1.0)
NBLK = 20


def run(tau, S=1000, steps=250, burn=30, seed=0):
    rng = np.random.default_rng(seed)
    M = make("nonlocal")
    K = M.K
    _, _, fp = M.sample(rng, (200000,))
    sigma0 = float(M.rewards(rng, fp).mean(-1).std())
    gER = M.grad_ER()
    ema = None
    blk = np.arange(S) * NBLK // S                      # stream -> jackknife block
    # accumulators per block: dict est -> array of per-block sums
    acc = {e: {k: np.zeros(NBLK) for k in ("ratio", "n_pb", "sgs_gf", "sgf2", "sls_lf", "slf2", "ls2", "ls4",
                                          "ls2_h", "ls4_h", "n_ent", "n_ent_h", "clip1", "abig", "n_a")}
           for e in EST}
    amax = {e: 0.0 for e in EST}
    gsum = {(e, lam): np.zeros((NBLK, K)) for e in EST for lam in LAMS}
    gout = {(e, lam): np.zeros((NBLK, K, K)) for e in EST for lam in LAMS}
    ng = np.zeros(NBLK)
    half = burn + (steps - burn) // 2
    for step in range(steps):
        nu = np.exp(tau * rng.standard_normal((S, B))) if tau > 0 else np.ones((S, B))
        x, eta, f = M.sample(rng, (S, B, G))
        r = nu[..., None, None] * M.rewards(rng, f)      # [S,B,G,T]
        R = r.mean(-1)                                   # [S,B,G]
        Rc = R - R.mean(-1, keepdims=True)
        s_b = R.std(-1)                                  # [S,B]
        within = (Rc ** 2).mean(-1)                      # [S,B]
        var_pool = within.mean(-1, keepdims=True)        # [S,1] batch_centered variance
        s_pool = np.sqrt(var_pool) * np.ones((1, B))
        s_ex = np.sqrt((within.sum(-1, keepdims=True) - within) / (B - 1))
        if ema is None:                                  # lagged: first batch uses its own
            s_c = s_pool.copy()
            ema = var_pool[:, 0].copy()
        else:
            s_c = np.sqrt(ema)[:, None] * np.ones((1, B))
            ema = 0.9 * ema + 0.1 * var_pool[:, 0]
        sig_b = nu * sigma0
        scales = {"a": s_b, "b": s_pool, "b_ex": s_ex, "c": s_c,
                  "d25": np.sqrt(0.75 * s_b ** 2 + 0.25 * s_pool ** 2),
                  "d50": np.sqrt(0.5 * s_b ** 2 + 0.5 * s_pool ** 2),
                  "e50": np.maximum(s_b, 0.5 * s_pool), "e75": np.maximum(s_b, 0.75 * s_pool),
                  "oracle": sig_b}
        if step < burn:
            continue
        loc_num = (r - r.mean(-2, keepdims=True)) - Rc[..., None]       # double-centred local numerator
        gf = Rc / sig_b[..., None]
        lf = loc_num / sig_b[..., None, None]
        ng += np.bincount(blk, minlength=NBLK)
        for e in EST:
            d = scales[e] + EPS
            gs = Rc / d[..., None]
            ls = loc_num / d[..., None, None]
            A = acc[e]
            A["ratio"] += np.bincount(blk, (sig_b / scales[e]).sum(-1), NBLK)
            A["n_pb"] += np.bincount(blk, np.full(S, B), NBLK)
            A["sgs_gf"] += np.bincount(blk, (gs * gf).sum((1, 2)), NBLK)
            A["sgf2"] += np.bincount(blk, (gf ** 2).sum((1, 2)), NBLK)
            A["sls_lf"] += np.bincount(blk, (ls * lf).sum((1, 2, 3)), NBLK)
            A["slf2"] += np.bincount(blk, (lf ** 2).sum((1, 2, 3)), NBLK)
            l2 = (ls ** 2).sum((1, 2, 3)); l4 = (ls ** 4).sum((1, 2, 3))
            A["ls2"] += np.bincount(blk, l2, NBLK); A["ls4"] += np.bincount(blk, l4, NBLK)
            A["n_ent"] += np.bincount(blk, np.full(S, B * G * T), NBLK)
            if step < half:
                A["ls2_h"] += np.bincount(blk, l2, NBLK); A["ls4_h"] += np.bincount(blk, l4, NBLK)
                A["n_ent_h"] += np.bincount(blk, np.full(S, B * G * T), NBLK)
            A["abig"] += np.bincount(blk, (np.abs(gs) > Lc).sum((1, 2)), NBLK)
            A["n_a"] += np.bincount(blk, np.full(S, B * G), NBLK)
            amax[e] = max(amax[e], float(np.abs(gs).max()))
            for lam in LAMS:
                c = gs[..., None] + lam * ls
                if lam == 1.0:
                    A["clip1"] += np.bincount(blk, (np.abs(c) > Lc).sum((1, 2, 3)), NBLK)
                cc = np.clip(c, -Lc, Lc)
                g = (cc * eta).sum((1, 2)) @ M.Bm / (B * G)              # [S,K]
                key = (e, lam)
                for j in range(NBLK):   # block sums
                    sel = blk == j
                    gsum[key][j] += g[sel].sum(0)
                    gout[key][j] += g[sel].T @ g[sel]
    # aggregate with jackknife over blocks
    def jk(fun):
        full = fun(np.ones(NBLK, bool))
        vals = np.array([fun(np.arange(NBLK) != j) for j in range(NBLK)])
        se = math.sqrt((NBLK - 1) / NBLK * ((vals - vals.mean(0)) ** 2).sum(0)) if np.ndim(full) == 0 else None
        return float(full), (float(se) if se is not None else None)
    res = {"tau": tau, "S": S, "steps": steps, "burn": burn, "sigma0": sigma0}
    for e in EST:
        A = acc[e]
        o = {}
        o["E_sigma_over_shat"] = jk(lambda m: A["ratio"][m].sum() / A["n_pb"][m].sum())
        o["kappa_eff"] = jk(lambda m: (A["sls_lf"][m].sum() / A["slf2"][m].sum()) / (A["sgs_gf"][m].sum() / A["sgf2"][m].sum()))
        o["local_var"] = jk(lambda m: A["ls2"][m].sum() / A["n_ent"][m].sum())
        o["local_kurt_all"] = jk(lambda m: (A["ls4"][m].sum() / A["n_ent"][m].sum()) / (A["ls2"][m].sum() / A["n_ent"][m].sum()) ** 2)
        o["local_kurt_firsthalf"] = jk(lambda m: (A["ls4_h"][m].sum() / A["n_ent_h"][m].sum()) / (A["ls2_h"][m].sum() / A["n_ent_h"][m].sum()) ** 2)
        o["frac_abs_c_gt_L_lam1"] = jk(lambda m: A["clip1"][m].sum() / A["n_ent"][m].sum())
        o["P_abs_a_gt_L"] = jk(lambda m: A["abig"][m].sum() / A["n_a"][m].sum())
        o["max_abs_a"] = amax[e]
        for lam in LAMS:
            key = (e, lam)

            def snr(m, key=key):
                n = ng[m].sum()
                mu = gsum[key][m].sum(0) / n
                cov = gout[key][m].sum(0) / n - np.outer(mu, mu)
                return mu @ mu / np.trace(cov)

            def cosg(m, key=key):
                mu = gsum[key][m].sum(0)
                return mu @ gER / np.linalg.norm(mu) / np.linalg.norm(gER)
            o[f"snr_lam{lam}"] = jk(snr)
            o[f"cos_gradER_lam{lam}"] = jk(cosg)
        res[e] = o
    return res


def main(S=1000, steps=250):
    t0 = time.time()
    out = {}
    for tau in (0.0, 0.5, 1.0):
        out[f"tau{tau}"] = run(tau, S=S, steps=steps, seed=int(10 * tau) + 3)
        print(f"tau={tau} done {time.time()-t0:.0f}s", flush=True)
        for e in EST:
            o = out[f"tau{tau}"][e]
            print(f"  {e:6s} E[s/sh]={o['E_sigma_over_shat'][0]:.3f} kappa={o['kappa_eff'][0]:.3f}±{o['kappa_eff'][1]:.3f} "
                  f"var={o['local_var'][0]:.2f} kurt={o['local_kurt_firsthalf'][0]:.1f}/{o['local_kurt_all'][0]:.1f} "
                  f"clip1={o['frac_abs_c_gt_L_lam1'][0]:.4f} P|a|>L={o['P_abs_a_gt_L'][0]:.2e} max|a|={o['max_abs_a']:.2f} "
                  f"snr1={o['snr_lam1.0'][0]:.4f}±{o['snr_lam1.0'][1]:.4f} snr.5={o['snr_lam0.5'][0]:.4f} "
                  f"cos1={o['cos_gradER_lam1.0'][0]:.4f}", flush=True)
        save_json("s1_scales.json", out)


if __name__ == "__main__":
    main(*(int(a) for a in sys.argv[1:]))
