"""Study 5 synthetic Monte Carlo (Goodhart-style proxy vs true reward). All [SYNTHETIC]; fixed seeds.

S5-A  Gaussian candidate pool, M = 5 reward-model ensemble with independent member noise (visible to the ensemble
      SD) and an optional shared error (invisible). Four scenarios: informative heteroscedastic noise; shared error
      dominant; heavy-tailed shared error; uncertainty that grows with true quality. Exact best-of-n (BoN) over the
      pool for n = 1 ... 4096 (KL_bon = log n - (n-1)/n).
S5-B  Learned proxy: random-feature ridge reward models fitted on 150 noisy labels from the base distribution;
      true reward declines far from the data. Uncertainty from a seed ensemble, a bootstrap ensemble and an
      MC-dropout analogue. Exact BoN over a 400k pool + KL-tilted optimum.
S5-C  Policy-gradient loop shaped like the trainer: Gaussian policy, G = 4 group-normalised advantage
      (credit.py form), Adam; proxy from S5-B; methods: single, ensemble mean, LCB, down-weighted advantage,
      posterior-shrink reward.

Usage: python s5_synthetic.py [--reps-a 10] [--reps-b 20] [--reps-c 20]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import s5_lib as L  # noqa: E402

RES = HERE.parent / "results"
NS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 4096]
KGRID = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0]


def ci(x):
    x = np.asarray(x, float)
    b = np.random.default_rng(0).choice(x, (2000, len(x))).mean(1)
    return [float(np.quantile(b, .025)), float(np.quantile(b, .975))]


# ------------------------------------------------------------------------------------------------- S5-A
def pool_a(rng, scenario, N=200_000, M=5):
    """Returns true reward r, member predictions [M, N] and the per-candidate error variance of the ensemble
    mean (None when infinite: Student-t df = 2 shared error)."""
    r = rng.normal(0, 1, N)
    if scenario == "A1_informative":
        s_ind = np.exp(rng.normal(np.log(0.6), 0.7, N))
        b = np.zeros(N)
        ev = s_ind ** 2 / M
    elif scenario == "A2_shared_dominant":
        s_ind = np.full(N, 0.3)
        s_sh = np.exp(rng.normal(np.log(0.8), 0.7, N))
        b = rng.normal(0, 1, N) * s_sh
        ev = s_sh ** 2 + s_ind ** 2 / M
    elif scenario == "A3_heavy_shared":
        s_ind = np.exp(rng.normal(np.log(0.6), 0.7, N))
        b = 0.3 * rng.standard_t(2.0, N)
        ev = None
    elif scenario == "A4_sigma_tracks_quality":
        s_ind = np.exp(np.log(0.6) + 0.6 * r)
        b = np.zeros(N)
        ev = s_ind ** 2 / M
    else:
        raise ValueError(scenario)
    members = r + b + rng.normal(0, 1, (M, N)) * s_ind
    return r, members, ev


def s5a(reps=10, seed=101):
    out = {}
    for sc in ("A1_informative", "A2_shared_dominant", "A3_heavy_shared", "A4_sigma_tracks_quality"):
        acc = {}
        kbest = {n: [] for n in NS}
        corr = []
        for rep in range(reps):
            rng = np.random.default_rng([seed, rep])
            r, mem, ev = pool_a(rng, sc)
            M = mem.shape[0]
            m, sd = mem.mean(0), mem.std(0, ddof=1)
            tau2_est = max(np.var(m) - np.mean(sd ** 2 / M), 1e-3)
            scores = {"single": mem[0], "ens_mean": m, "wco_min": L.wco(mem), "uwo_lam1": L.uwo(m, sd ** 2, 1.0),
                      "shrink_est": L.posterior_shrink(m, sd ** 2 / M, float(m.mean()), tau2_est)}
            for k in (0.5, 1.0, 2.0, 4.0):
                scores[f"lcb_k{k}"] = L.lcb(m, sd, k)
            if ev is not None:   # oracle Bayes: true per-candidate error variance (upper bound on what sigma buys)
                scores["shrink_oracle_var"] = L.posterior_shrink(m, ev, 0.0, 1.0)
            for name, s in scores.items():
                acc.setdefault(name, []).append(L.bon_curve(s, r, NS))
            kv = np.array([L.bon_curve(L.lcb(m, sd, k), r, NS) for k in KGRID])   # [k, n]
            for j, n in enumerate(NS):
                kbest[n].append(KGRID[int(np.argmax(kv[:, j]))])
            e = m - r
            corr.append(L.spearman(sd[:20000], np.abs(e[:20000])))
        res = {}
        for name, v in acc.items():
            v = np.array(v)
            res[name] = {"bon_true_mean": [float(x) for x in v.mean(0)],
                         "bon_true_ci95_at_n4096": ci(v[:, -1]), "bon_true_ci95_at_n64": ci(v[:, NS.index(64)])}
        out[sc] = {"methods": res, "best_lcb_k_by_n_median": {str(n): float(np.median(kbest[n])) for n in NS},
                   "best_lcb_k_by_n_all": {str(n): kbest[n] for n in NS},
                   "spearman_sd_vs_abs_error_mean": float(np.mean(corr))}
    return {"label": "SYNTHETIC S5-A", "reps": reps, "N_pool": 200_000, "M": 5, "ns": NS,
            "kl_bon": [L.kl_bon(n) for n in NS], "k_grid": KGRID, "scenarios": out}


# ------------------------------------------------------------------------------------------------- S5-B
class World:
    def __init__(self, seed=0, d=4):
        g = np.random.default_rng(seed)
        self.d = d
        self.U = g.normal(0, 1, (3, d)) / np.sqrt(d) * 1.5
        self.a = np.array([1.0, 0.7, 0.5])
        Xs = np.random.default_rng(seed + 1).normal(0, 1, (100_000, d))
        raw = self._raw(Xs)
        self.mu, self.sd = raw.mean(), raw.std()

    def _raw(self, X):
        return (np.tanh(X @ self.U.T) * self.a).sum(1) + 0.3 * np.sin(2 * X[:, 0]) - 0.12 * (X ** 2).sum(1)

    def r(self, X):
        return (self._raw(X) - self.mu) / self.sd


def fit_models(world, rng, seed, n_train=150, n_val=150, label_noise=0.3, M=8, D=300):
    d = world.d
    X = rng.normal(0, 1, (n_train, d))
    y = world.r(X) + rng.normal(0, label_noise, n_train)
    Xv = rng.normal(0, 1, (n_val, d))
    yv = world.r(Xv) + rng.normal(0, label_noise, n_val)
    seedens = [L.RFProxy(d, D, seed=seed * 1000 + m).fit(X, y) for m in range(M)]
    boot = []
    for m in range(M):
        idx = rng.integers(0, n_train, n_train)
        boot.append(L.RFProxy(d, D, seed=seed * 1000).fit(X[idx], y[idx]))
    mcd = L.RFProxy(d, D, seed=seed * 1000, dropout_p=0.2).fit(X, y)
    return {"X": X, "y": y, "Xv": Xv, "yv": yv, "seedens": seedens, "boot": boot, "mcd": mcd,
            "label_noise": label_noise}


def unc_sources(models, Xp, seed):
    out = {}
    se = L.ensemble_predict(models["seedens"], Xp)
    out["single"] = {"mean": se[0], "sd": None, "members": None}
    out["seedens"] = {"mean": se.mean(0), "sd": se.std(0, ddof=1), "members": se}
    bo = L.ensemble_predict(models["boot"], Xp)
    out["bootstrap"] = {"mean": bo.mean(0), "sd": bo.std(0, ddof=1), "members": bo}
    mm, ms = models["mcd"].predict_mc(Xp, T=32, seed=seed)
    out["mcdropout"] = {"mean": mm, "sd": ms, "members": None}
    return out


def calib(models, src_name, seed):
    """In-distribution calibration factor c (validation residual var minus label-noise var over mean sd^2)."""
    Xv, yv = models["Xv"], models["yv"]
    u = unc_sources(models, Xv, seed)[src_name]
    resid2 = np.mean((yv - u["mean"]) ** 2) - models["label_noise"] ** 2
    return float(np.sqrt(max(resid2, 1e-4) / np.mean(u["sd"] ** 2)))


def s5b(reps=20, seed=202, Npool=400_000):
    world = World(seed=7)
    out = {}
    diag = []
    for rep in range(reps):
        rng = np.random.default_rng([seed, rep])
        models = fit_models(world, rng, seed=rep)
        Xp = rng.normal(0, 1, (Npool, world.d))
        rt = world.r(Xp)
        U = unc_sources(models, Xp, seed=rep)
        rows = {"single": U["single"]["mean"]}
        dg = {}
        for src in ("seedens", "bootstrap", "mcdropout"):
            m, sd = U[src]["mean"], U[src]["sd"]
            c = calib(models, src, rep)
            tau2 = max(float(np.var(m) - np.mean((c * sd) ** 2)), 1e-3)
            rows[f"{src}|mean"] = m
            for k in (0.5, 1.0, 2.0):
                rows[f"{src}|lcb_k{k}"] = L.lcb(m, sd, k)
            rows[f"{src}|shrink_cal"] = L.posterior_shrink(m, (c * sd) ** 2, float(m.mean()), tau2)
            if U[src]["members"] is not None:
                rows[f"{src}|wco_min"] = L.wco(U[src]["members"])
            e = np.abs(m - rt)
            top = np.argsort(m)[-4000:]                     # region a strong optimiser reaches (top 1 %)
            dg[src] = {"calib_c": c, "spearman_sd_abs_err_all": L.spearman(sd[:50000], e[:50000]),
                       "spearman_sd_abs_err_top1pct": L.spearman(sd[top], e[top]),
                       "mean_err_top1pct": float((m - rt)[top].mean()),
                       "sd_ratio_top1pct_vs_all": float(sd[top].mean() / sd.mean())}
        diag.append(dg)
        for name, s in rows.items():
            curve = L.bon_curve(s, rt, NS)
            tl = [L.tilt(s, rt, beta) for beta in (1.0, 0.5, 0.25, 0.125)]
            out.setdefault(name, {"bon": [], "tilt": []})
            out[name]["bon"].append(curve)
            out[name]["tilt"].append([[t["kl"], t["truth"], t["score"], t["ess"]] for t in tl])
    res = {}
    for name, v in out.items():
        b = np.array(v["bon"])
        peak = b.max(1)
        res[name] = {"bon_true_mean": [float(x) for x in b.mean(0)], "peak_mean": float(peak.mean()), "peak_ci95": ci(peak),
                     "at_n4096_mean": float(b[:, -1].mean()), "at_n4096_ci95": ci(b[:, -1]),
                     "overopt_peak_minus_n4096_mean": float((peak - b[:, -1]).mean()),
                     "argmax_n_median": float(np.median([NS[i] for i in b.argmax(1)])),
                     "tilt_mean_[kl,truth,score,ess]_by_beta": np.array(v["tilt"]).mean(0).round(4).tolist()}
    # paired differences vs single at n = 4096 and at the peak
    base = np.array(out["single"]["bon"])
    paired = {}
    for name, v in out.items():
        if name == "single":
            continue
        b = np.array(v["bon"])
        paired[name] = {"diff_at_n4096_mean": float((b[:, -1] - base[:, -1]).mean()), "diff_at_n4096_ci95": ci(b[:, -1] - base[:, -1]),
                        "diff_peak_mean": float((b.max(1) - base.max(1)).mean()), "diff_peak_ci95": ci(b.max(1) - base.max(1))}
    dsum = {src: {k: float(np.mean([d[src][k] for d in diag])) for k in diag[0][src]} for src in diag[0]}
    return {"label": "SYNTHETIC S5-B (learned random-feature proxy)", "reps": reps, "N_pool": Npool, "ns": NS,
            "kl_bon": [L.kl_bon(n) for n in NS], "methods": res, "paired_vs_single": paired, "uncertainty_diagnostics": dsum}


# ------------------------------------------------------------------------------------------------- S5-C
class Adam:
    def __init__(self, n, lr, b1=0.9, b2=0.999, eps=1e-8):
        self.m, self.v, self.t = np.zeros(n), np.zeros(n), 0
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps

    def step(self, g):
        self.t += 1
        self.m = self.b1 * self.m + (1 - self.b1) * g
        self.v = self.b2 * self.v + (1 - self.b2) * g * g
        mh, vh = self.m / (1 - self.b1 ** self.t), self.v / (1 - self.b2 ** self.t)
        return self.lr * mh / (np.sqrt(vh) + self.eps)


def s5c(reps=20, seed=303, T=800, G=4, s=0.3, lr=0.05):
    world = World(seed=7)
    methods = ["single", "ens_mean", "lcb_k1", "lcb_k2", "downweight_adv", "shrink_reward"]
    traj = {m: [] for m in methods}
    summ = {m: {"final": [], "peak": [], "overopt": [], "drift": [], "proxy_final": []} for m in methods}
    for rep in range(reps):
        rng = np.random.default_rng([seed, rep])
        models = fit_models(world, rng, seed=rep)
        c = calib(models, "seedens", rep)
        Xref = rng.normal(0, 1, (20000, world.d))
        mref = L.ensemble_predict(models["seedens"], Xref)
        mu0 = float(mref.mean())
        tau2 = max(float(np.var(mref.mean(0)) - np.mean((c * mref.std(0, ddof=1)) ** 2)), 1e-3)
        Zeval = np.random.default_rng([seed, rep, 5]).normal(0, 1, (2000, world.d))
        for meth in methods:
            mu = np.zeros(world.d)
            opt = Adam(world.d, lr)
            g_rng = np.random.default_rng([seed, rep, 9])        # common random numbers across methods
            tr = []
            for t in range(T + 1):
                if t % 10 == 0:
                    Xe = mu + s * Zeval
                    tr.append([float(world.r(Xe).mean()),
                               float(L.ensemble_predict(models["seedens"], Xe).mean())])
                if t == T:
                    break
                x = mu + s * g_rng.normal(0, 1, (G, world.d))
                P = L.ensemble_predict(models["seedens"], x)
                m, sd = P.mean(0), P.std(0, ddof=1)
                if meth == "single":
                    a = L.group_advantage(P[0])
                elif meth == "ens_mean":
                    a = L.group_advantage(m)
                elif meth == "lcb_k1":
                    a = L.group_advantage(L.lcb(m, sd, 1.0))
                elif meth == "lcb_k2":
                    a = L.group_advantage(L.lcb(m, sd, 2.0))
                elif meth == "downweight_adv":
                    a = L.group_advantage(m) * L.shrink_weight((c * sd) ** 2, tau2)
                elif meth == "shrink_reward":
                    a = L.group_advantage(L.posterior_shrink(m, (c * sd) ** 2, mu0, tau2))
                grad = (a[:, None] * (x - mu)).mean(0) / s ** 2       # ascent direction of E[a log pi]
                mu = mu + opt.step(grad)
            tr = np.array(tr)
            traj[meth].append(tr[:, 0].tolist())
            summ[meth]["final"].append(tr[-1, 0])
            summ[meth]["peak"].append(tr[:, 0].max())
            summ[meth]["overopt"].append(tr[:, 0].max() - tr[-1, 0])
            summ[meth]["drift"].append(float(np.linalg.norm(mu)))
            summ[meth]["proxy_final"].append(tr[-1, 1])
    res = {}
    for m in methods:
        res[m] = {k: {"mean": float(np.mean(v)), "ci95": ci(v)} for k, v in summ[m].items()}
        res[m]["true_traj_mean_every10"] = np.array(traj[m]).mean(0).round(4).tolist()
    base = np.array(summ["single"]["final"])
    paired = {m: {"final_diff_mean": float(np.mean(np.array(summ[m]["final"]) - base)),
                  "final_diff_ci95": ci(np.array(summ[m]["final"]) - base)} for m in methods if m != "single"}
    return {"label": "SYNTHETIC S5-C (G=4 group-normalised PG + Adam)", "reps": reps, "T": T, "G": G, "lr": lr,
            "policy_sd": s, "methods": res, "paired_vs_single": paired}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps-a", type=int, default=10)
    ap.add_argument("--reps-b", type=int, default=20)
    ap.add_argument("--reps-c", type=int, default=20)
    ap.add_argument("--only", default="abc")
    a = ap.parse_args(argv)
    RES.mkdir(exist_ok=True)
    f = RES / "s5_synthetic_results.json"
    res = json.loads(f.read_text()) if f.is_file() else {}
    if "a" in a.only:
        res["S5A"] = s5a(a.reps_a)
        f.write_text(json.dumps(res, indent=1))
    if "b" in a.only:
        res["S5B"] = s5b(a.reps_b)
        f.write_text(json.dumps(res, indent=1))
    if "c" in a.only:
        res["S5C"] = s5c(a.reps_c)
        f.write_text(json.dumps(res, indent=1))
    print("written", f)


if __name__ == "__main__":
    main()
