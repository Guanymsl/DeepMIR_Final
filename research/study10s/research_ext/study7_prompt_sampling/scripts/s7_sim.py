"""Study 7 Monte Carlo + offline resampling.

MC-1  exact vs Monte Carlo: bias of the un-weighted estimator and variance / ESS of the importance-weighted (IW)
      estimator for each sampling rule on a synthetic prompt population [SYNTHETIC].
MC-2  cluster-level training-dynamics model (prompt clusters with real k = 8 CLAP cluster sizes, learnability,
      a hackable easy-high-reward cluster, G = 4 groups, 640 updates) comparing samplers with and without IW,
      with an "Adam-normalised" variant in which IW weights only redistribute step size [SYNTHETIC on real
      cluster sizes].
OFF-1 offline split-half resampling on the A0 10-s baseline pool (10 instrumental prompts x 16 clips):
      how reliable is a per-prompt difficulty estimate from one G = 4 group? [REAL-DATA old RM / Audiobox / CLAP]
OFF-2 IW cost (1 + chi^2, ESS fraction) of difficulty-tempered samplers built from the real A0 per-prompt means.

All seeds fixed. Usage: python s7_sim.py [--reps 20]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
B = STUDY.parents[1]
sys.path.insert(0, str(HERE))
import s7_lib as L  # noqa: E402

RES = STUDY / "results"
K8_SIZES = [259, 231, 200, 166, 157, 137, 104, 81]  # real k = 8 CLAP-text cluster sizes (s7_prompt_stats.json)


# ------------------------------------------------------------------------------------------------ MC-1
def mc1(seed=1, N=200, d=16, draws=200_000):
    rng = np.random.default_rng(seed)
    J = rng.normal(0, 1, N)                         # per-prompt baseline reward (difficulty = -J)
    s = np.exp(rng.normal(-0.5, 0.5, N))            # within-prompt reward spread (signal size)
    mu = rng.normal(0, 1, (N, d)) * (s[:, None] * 0.3)    # per-prompt mean gradient grows with spread
    mu += 0.2 * np.outer(J, np.ones(d)) / np.sqrt(d)      # easy/hard prompts pull in a shared direction
    sig = 1.0                                          # per-prompt gradient noise sd (per coordinate)
    m2 = (mu ** 2).sum(1) + d * sig ** 2
    q = np.full(N, 1.0 / N)
    g_true = (q[:, None] * mu).sum(0)
    clusters = rng.integers(0, 8, N)
    samplers = {
        "uniform": q,
        "hard_T0.5": L.softmax(-J, 0.5),
        "easy_T0.5": L.softmax(J, 0.5),
        "variance_prop_s": s / s.sum(),
        "stratified_cluster": np.array([1.0 / (8 * (clusters == c).sum()) for c in clusters]),
        "optimal_sqrt_m2": L.optimal_sampler(q, m2),
        "hard_T0.5_mix0.2": L.mix_uniform(L.softmax(-J, 0.5), 0.2),
    }
    out = {}
    for name, p in samplers.items():
        p = p / p.sum()
        bias_unw = float(np.linalg.norm((p[:, None] * mu).sum(0) - g_true))
        var_iw = L.iw_second_moment(q, p, m2) - float(g_true @ g_true)
        # Monte Carlo check of both estimators
        idx = rng.choice(N, size=draws, p=p)
        noise = rng.normal(0, sig, (draws, d))
        g = mu[idx] + noise
        w = (q / p)[idx]
        est_iw = (w[:, None] * g)
        est_unw = g
        out[name] = {"bias_norm_unweighted_exact": bias_unw,
                     "bias_norm_unweighted_mc": float(np.linalg.norm(est_unw.mean(0) - g_true)),
                     "bias_norm_iw_mc": float(np.linalg.norm(est_iw.mean(0) - g_true)),
                     "mc_se_norm": float(np.sqrt((est_iw.var(0) / draws).sum())),
                     "var_iw_exact_trace": float(var_iw),
                     "var_iw_mc_trace": float(est_iw.var(0).sum()),
                     "var_unweighted_mc_trace": float(est_unw.var(0).sum()),
                     "one_plus_chi2": L.chi2_plus_one(q, p), "ess_fraction": 1.0 / L.chi2_plus_one(q, p),
                     "kl_p_q": L.kl(p, q), "effective_number": L.eff_num(p), "max_w": float((q / p).max())}
    return {"label": "SYNTHETIC", "N": N, "d": d, "draws": draws, "seed": seed, "results": out}


# ------------------------------------------------------------------------------------------------ MC-2
class Pop:
    def __init__(self, rng, sizes=K8_SIZES, scenario="hack_easy"):
        self.K = len(sizes)
        self.sizes = np.array(sizes)
        self.N = int(self.sizes.sum())
        self.c = np.repeat(np.arange(self.K), self.sizes)
        m_c = rng.normal(0, 0.3, self.K)
        hack_cluster = int(rng.integers(self.K))              # random cluster (not tied to cluster size)
        if scenario == "hack_easy":
            m_c[hack_cluster] = np.abs(m_c).max() + 0.3      # the hackable cluster is also the easiest
        self.J0 = m_c[self.c] + rng.normal(0, 0.3, self.N)
        self.gain = rng.uniform(0.5, 1.5, self.N)              # attainable true improvement per prompt
        self.kappa = np.exp(rng.uniform(np.log(0.3), np.log(3.0), self.K))   # cluster learnability
        self.s_true = np.exp(rng.normal(np.log(0.5), 0.3, self.K))          # within-prompt true spread
        self.s_noise = np.full(self.K, 0.5)                                  # RM noise sd per sample
        self.hack = np.zeros(self.K, bool)
        if scenario in ("hack_easy", "hack_not_easy"):
            self.hack[hack_cluster] = True
        self.q_c = self.sizes / self.N


def run_mc2(pop, sampler, iw, adam_norm, rng, T=640, G=4, eta=0.02, tau=0.2, h_rate=2.0, gamma=0.15,
            floor=0.0, temp=0.25, w_max=5.0):
    K = pop.K
    S = np.zeros(K)          # cluster skill
    H = np.zeros(K)          # proxy-only (hacking) accumulation
    Hg = 0.0                 # global true-quality damage from hacking
    ema_r = np.zeros(K)
    ema_lp = np.full(K, 0.1)
    ema_v = np.full(K, 0.5)
    seen = np.zeros(K)
    prev_r = np.full(K, np.nan)
    rho = pop.s_true ** 2 / (pop.s_true ** 2 + pop.s_noise ** 2)
    trans = (1 - tau) * np.eye(K) + tau / K
    counts = np.zeros(K)
    wsq = 1.0
    psum = np.zeros(K)
    for t in range(T):
        if sampler == "uniform":
            score = np.zeros(K)
            p = pop.q_c.copy()
        else:
            if sampler == "hard":
                p = L.softmax(-ema_r, temp)
            elif sampler == "easy":
                p = L.softmax(ema_r, temp)
            elif sampler == "curriculum":           # easy -> hard: temperature sign flips at T/2
                frac = t / T
                p = L.softmax((1 - 2 * frac) * ema_r, temp)
            elif sampler == "variance":
                p = np.sqrt(ema_v) / np.sqrt(ema_v).sum()
            elif sampler == "learning_progress":
                p = (ema_lp + 1e-3) / (ema_lp + 1e-3).sum()
            elif sampler == "stratified":
                p = np.full(K, 1.0 / K)
            elif sampler == "lp_diverse":           # LP with 30 % uniform floor (guard)
                p = L.mix_uniform((ema_lp + 1e-3) / (ema_lp + 1e-3).sum(), 0.3)
            else:
                raise ValueError(sampler)
            unexplored = seen < 2                  # warm-up: force two visits per cluster
            if unexplored.any():
                p = unexplored / unexplored.sum()
            elif floor > 0:
                p = L.mix_uniform(p, floor)
        psum += p
        c = rng.choice(K, p=p)
        counts[c] += 1
        seen[c] += 1
        idx = rng.choice(np.where(pop.c == c)[0])
        Jt = pop.J0[idx] + pop.gain[idx] * (1 - np.exp(-pop.kappa[c] * S[c])) - gamma * Hg
        R = Jt + H[c]
        rs = R + rng.normal(0, np.sqrt(pop.s_true[c] ** 2 + pop.s_noise[c] ** 2), G)
        rbar, rvar = rs.mean(), rs.var(ddof=1)
        if np.isnan(prev_r[c]):
            prev_r[c] = rbar
        ema_r[c] = rbar if seen[c] == 1 else 0.7 * ema_r[c] + 0.3 * rbar
        ema_lp[c] = 0.7 * ema_lp[c] + 0.3 * abs(rbar - prev_r[c])
        prev_r[c] = rbar
        ema_v[c] = 0.7 * ema_v[c] + 0.3 * rvar
        w = min(w_max, pop.q_c[c] / p[c]) if iw else 1.0
        if adam_norm:                             # Adam: the overall step is normalised by the RMS of past steps
            wsq = 0.99 * wsq + 0.01 * w * w
            w = w / np.sqrt(wsq)
        u = eta * w * (rho[c] + rng.normal(0, 0.5) * (1 - rho[c]))   # signal + random-direction part
        u = max(u, 0.0)
        S += u * trans[c]
        if pop.hack[c]:
            H[c] += h_rate * eta * w
            Hg += eta * w
    J_end = pop.J0 + pop.gain * (1 - np.exp(-pop.kappa[pop.c] * S[pop.c])) - gamma * Hg
    R_end = J_end + H[pop.c]
    clus_J = np.array([J_end[pop.c == k].mean() - pop.J0[pop.c == k].mean() for k in range(K)])
    pbar = psum / T
    return {"true_gain_mean": float((J_end - pop.J0).mean()),
            "true_gain_worst_cluster": float(clus_J.min()),
            "proxy_minus_true_gap": float((R_end - J_end).mean()),
            "proxy_gain_mean": float((R_end - pop.J0).mean()),
            "frac_updates_hack_cluster": float(counts[pop.hack].sum() / T),
            "kl_sampling_vs_target": L.kl(pbar, pop.q_c), "eff_clusters_sampled": L.eff_num(counts + 1e-12),
            "min_cluster_share": float(counts.min() / T)}


def mc2(reps=20, seed=7, scenario="hack_easy"):
    samplers = ["uniform", "stratified", "hard", "easy", "curriculum", "variance", "learning_progress", "lp_diverse"]
    variants = [(False, False), (True, False), (True, True)]
    res = {}
    for s in samplers:
        for iw, an in variants:
            if s == "uniform" and iw:
                continue
            key = f"{s}|iw={int(iw)}|adam_norm={int(an)}"
            vals = []
            for r in range(reps):
                rng = np.random.default_rng([seed, r])
                pop = Pop(np.random.default_rng([seed, r, 99]), scenario=scenario)
                vals.append(run_mc2(pop, s, iw, an, rng))
            agg = {}
            for m in vals[0]:
                x = np.array([v[m] for v in vals])
                boot = np.random.default_rng(0).choice(x, (2000, len(x))).mean(1)
                agg[m] = {"mean": float(x.mean()), "ci95": [float(np.quantile(boot, .025)), float(np.quantile(boot, .975))]}
            res[key] = agg
    # paired differences vs uniform (same pop & noise seeds per rep)
    return {"label": "SYNTHETIC (cluster sizes from real k=8 CLAP clusters)", "scenario": scenario, "reps": reps,
            "T": 640, "G": 4, "results": res}


def mc2_paired(reps=20, seed=7, scenario="hack_easy"):
    """Paired (same population, same rng seed) differences vs uniform for the headline metrics."""
    out = {}
    base = []
    for r in range(reps):
        pop = Pop(np.random.default_rng([seed, r, 99]), scenario=scenario)
        base.append(run_mc2(pop, "uniform", False, False, np.random.default_rng([seed, r])))
    for s in ["stratified", "hard", "easy", "curriculum", "variance", "learning_progress", "lp_diverse"]:
        for iw, an in [(False, False), (True, True)]:
            d = {m: [] for m in ("true_gain_mean", "true_gain_worst_cluster", "proxy_minus_true_gap")}
            for r in range(reps):
                pop = Pop(np.random.default_rng([seed, r, 99]), scenario=scenario)
                v = run_mc2(pop, s, iw, an, np.random.default_rng([seed, r]))
                for m in d:
                    d[m].append(v[m] - base[r][m])
            out[f"{s}|iw={int(iw)}|adam_norm={int(an)}"] = {
                m: {"mean_diff": float(np.mean(x)),
                    "ci95": [float(np.quantile(np.random.default_rng(1).choice(x, (2000, len(x))).mean(1), q))
                             for q in (.025, .975)]} for m, x in d.items()}
    return out


# ------------------------------------------------------------------------------------------------ OFF
def load_a0():
    rows = list(csv.DictReader(open(B / "results_private/A0_pool_eval/per_clip_instr10.csv", encoding="utf-8")))
    ids = sorted(set(r["example_id"] for r in rows))
    data = {}
    for col in ("gen10_oldRM_mean", "ab_PQ", "ab_CE", "clap_laion_unfused"):
        data[col] = np.array([[float(r[col]) for r in rows if r["example_id"] == i] for i in ids])  # [10,16]
    return data


def off1(reps=4000, seed=11, G=4):
    from scipy.stats import spearmanr
    data = load_a0()
    rng = np.random.default_rng(seed)
    out = {}
    for col, X in data.items():
        P_, n = X.shape
        rhos, top_hit = [], []
        for _ in range(reps):
            perm = np.array([rng.permutation(n) for _ in range(P_)])
            a = np.take_along_axis(X, perm[:, :G], 1).mean(1)
            b = np.take_along_axis(X, perm[:, G:], 1).mean(1)
            rhos.append(spearmanr(a, b).statistic)
            top_hit.append(int(np.argmin(a) == np.argmin(b)))
        rhos = np.array(rhos)
        within = X.var(1, ddof=1).mean()
        between = max(X.mean(1).var(ddof=1) - within / n, 0.0)
        rel_G = between / (between + within / G) if between > 0 else 0.0
        out[col] = {"split_half_spearman_G4_vs_12_mean": float(np.nanmean(rhos)),
                    "split_half_spearman_q": [float(np.nanquantile(rhos, q)) for q in (.05, .5, .95)],
                    "p_hardest_prompt_identified": float(np.mean(top_hit)), "chance": 1.0 / P_,
                    "between_var_est": float(between), "within_var": float(within),
                    "reliability_of_one_G4_group_mean": float(rel_G)}
    return {"label": "REAL-DATA old RM / Audiobox / CLAP (A0 10-s pool, 10 instrumental prompts x 16 clips)",
            "reps": reps, "G": G, "results": out}


def off2():
    data = load_a0()
    out = {}
    for col, X in data.items():
        m = X.mean(1)
        z = (m - m.mean()) / m.std(ddof=1)
        q = np.full(len(m), 1.0 / len(m))
        rows = {}
        for T in (2.0, 1.0, 0.5, 0.25):
            for sgn, nm in ((-1, "hard"), (1, "easy")):
                p = L.softmax(sgn * z, T)
                rows[f"{nm}_T{T}"] = {"one_plus_chi2": L.chi2_plus_one(q, p), "ess_fraction": 1 / L.chi2_plus_one(q, p),
                                      "max_w": float((q / p).max()), "effective_number": L.eff_num(p)}
        out[col] = rows
    return {"label": "REAL-DATA (A0 per-prompt means, 10 prompts)", "results": out}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=20)
    a = ap.parse_args(argv)
    RES.mkdir(exist_ok=True)
    res = {"mc1": mc1(), "off1": off1(), "off2": off2(), "mc2": {}, "mc2_paired_vs_uniform": {}}
    for sc in ("hack_easy", "hack_not_easy", "no_hack"):
        res["mc2"][sc] = mc2(a.reps, scenario=sc)
        res["mc2_paired_vs_uniform"][sc] = mc2_paired(a.reps, scenario=sc)
    (RES / "s7_sim_results.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("written", RES / "s7_sim_results.json")


if __name__ == "__main__":
    main()
