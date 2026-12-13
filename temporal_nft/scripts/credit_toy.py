"""Analytic linear-Gaussian toy for temporal credit across RL frameworks (CPU only).

Policy: action y = theta + e, e~N(0,I_T); output x = K y + s*z*1, z~N(0,1); K spreads one
second's action over neighbouring seconds (generator coupling). Reward per second j is the RM-like centred 5 s
window mean of local quality u_k = -a(x_k-c_k)^2, plus a global term -g*(mean x - m)^2, the
measured shared time profile p_j, and window-smoothed RM noise. J(theta) and grad J are exact.

Frameworks are on-policy first-order directions (docs/UNIFIED_CREDIT_2026-12-10.md):
  SF   Flow-GRPO score function of the action, y - theta
  NFT  clip(a, +-5) times own-sample regression direction (y - theta) + d
  AWM  a times (y - theta) + d                       (paper: no advantage bound)
  AWMc clip(a, +-1) times (y - theta) + d            (official code: advantage_max = 1)
d is the mean of the own-sample regression gradient when the model is not self-consistent
(for example under classifier-free guidance); the score function has no such term.
"""
import argparse
import json
from multiprocessing import Pool

import numpy as np

T, G, NFT_CLIP = 30, 4, 5.0
# Global mean within-clip profile measured from formal A3 training logs (scripts/reward_profile.py).
PROFILE = np.array([0.26, 0.24, 0.23, 0.18, 0.19, 0.21, 0.22, 0.32, 0.43, 0.43, 0.43, 0.41, 0.32, 0.21,
                    0.22, 0.22, 0.23, 0.33, 0.44, 0.45, 0.45, 0.42, 0.27, 0.05, -0.15, -0.47, -1.02,
                    -1.52, -1.82, -2.17])
IDX = np.arange(T)
DIST = abs(IDX[:, None] - IDX[None])


def window(half):
    k = (DIST <= half).astype(float)
    return k / k.sum(1, keepdims=True)


GLOBAL_G = 0.45                                  # whole-clip share of within-group R variance ~0.6, as measured
B = window(2)                                      # row j: centred 5 s RM window of second j
WK = B.mean(0)                                     # weight of x_k in J
SCENARIOS = {"local": dict(couple=0, drift=0.), "drift": dict(couple=0, drift=.15),
             "wide": dict(couple=4, drift=0.), "global": dict(couple=0, drift=0., g=GLOBAL_G)}


class Toy:
    """Action y = theta + e (independent per second, like one Flow-GRPO step); the generator
    output is x = K y + s z 1, so K spreads one second's action over neighbouring seconds."""

    def __init__(self, couple=0, drift=0., s=.35, a=.25, g=.3, noise=.35, spread=.6, seed=0):
        rng = np.random.default_rng(1000 + seed)
        self.s, self.a, self.g, self.noise = s, a, g, noise
        self.c = rng.normal(0, spread, T)
        self.m = .5
        K = window(couple) if couple else np.eye(T)
        self.K = K / np.sqrt((K ** 2).sum(1, keepdims=True))   # unit marginal variance
        self.d = drift * rng.standard_normal(T)

    def J(self, th):
        v = self.K @ th
        return -self.a * (WK * (v - self.c) ** 2).sum() - self.g * (v.mean() - self.m) ** 2

    def grad(self, th):
        v = self.K @ th
        return self.K.T @ (-2 * self.a * WK * (v - self.c) - 2 * self.g / T * (v.mean() - self.m))

    def optimum(self):
        H = self.K.T @ (-2 * self.a * np.diag(WK) - 2 * self.g / T ** 2 * np.ones((T, T))) @ self.K
        b = self.K.T @ (2 * self.a * WK * self.c + 2 * self.g / T * self.m)   # grad J = H theta + b
        th = np.linalg.lstsq(H, -b, rcond=None)[0]
        return th, self.J(th)

    def sample(self, th, rng, n):
        y = th + rng.standard_normal((n, T))
        x = y @ self.K.T + self.s * rng.standard_normal(n)[:, None]
        u = -self.a * (x - self.c) ** 2
        q = -self.g * (x.mean(1) - self.m) ** 2
        r = u @ B.T + q[:, None] + PROFILE + (self.noise * rng.standard_normal((n, T))) @ B.T
        return y, r


def block_mean(x, width):
    out = np.empty_like(x)
    for start in range(0, T, width):
        out[:, start:start + width] = x[:, start:start + width].mean(1, keepdims=True)
    return out


def centre(x):
    return x - x.mean(1, keepdims=True)


def double_centre(x):
    return centre(x - x.mean(0, keepdims=True))


STATE = {"var": None, "t": 0, "T": 1}             # running variance ("g"), schedule position ("a")


def credit(r, name, rng):
    """Per-frame advantage a_{ik} for a group of G samples and T seconds."""
    R = r.mean(1)
    denom = R.std() + 1e-4
    anneal = 1.
    if name.endswith("a"):                          # lambda decays linearly to 0 over the run
        anneal = max(0., 1 - STATE["t"] / STATE["T"])
        name = name[:-1]
    if name.endswith("g"):                          # running (global) std, as global_std=True
        v = R.var()
        STATE["var"] = v if STATE["var"] is None else .9 * STATE["var"] + .1 * v
        denom = np.sqrt(STATE["var"]) + 1e-4
        name = name[:-1]
    ag = (R - R.mean()) / denom
    glob = np.repeat(ag[:, None], T, 1)
    dev = r - R[:, None]                            # clip-centred: still holds the shared profile
    dc = dev - dev.mean(0, keepdims=True)           # double-centred (rows already sum to zero)
    kind, _, arg = name.partition(":")
    lam = (float(arg) if arg and kind in ("C2cc", "C2dc", "C3") else 1.) * anneal
    if kind == "C0":
        return glob
    if kind == "C1":                                # per-second GRPO with per-second std
        return (r - r.mean(0, keepdims=True)) / (r.std(0, keepdims=True) + 1e-4)
    if kind == "C1loc":                             # local only, no global term
        return dc / denom
    if kind == "C2cc":                              # A7-like clip-centred residual
        return glob + lam * dev / denom
    if kind == "C2dc":                              # global + lambda * double-centred residual
        return glob + lam * dc / denom
    if kind == "C3":                                # global + lambda * window adjoint of dc
        return glob + lam * centre(dc @ B) / denom
    if kind == "C3w":                               # sliding window of another half-width
        return glob + centre(dc @ window(int(arg)).T) / denom
    if kind == "C4":                                # code's multiscale: mean of block means
        ms = np.mean([block_mean(dc, w) for w in (1, 2, 5, 10, 15, 30)], 0)
        return glob + centre(ms) / denom
    adj = centre(dc @ B) / denom
    if kind == "C5perm":                            # one permutation for the whole group
        return glob + adj[:, rng.permutation(T)]
    if kind == "C5shift":
        return glob + np.roll(adj, 5, 1)
    if kind in ("SEL", "RND", "SELraw"):            # local credit on k% of seconds only
        k = max(1, round(T * float(arg) / 100))
        key = {"SEL": dc, "SELraw": r}.get(kind)
        mask = np.zeros_like(adj, dtype=bool)
        for i in range(len(r)):
            pick = np.argsort(key[i])[:k] if key is not None else rng.choice(T, k, replace=False)
            mask[i, pick] = True
        return glob + double_centre(np.where(mask, adj, 0.))
    raise ValueError(name)


def direction(toy, th, x, a, framework):
    if framework == "SF":                           # exact score of the per-second action
        return (a * (x - th)).mean(0)
    h = x - th + toy.d                              # own-sample regression; d = self-consistency gap
    if framework == "NFT":
        return (np.clip(a, -NFT_CLIP, NFT_CLIP) * h).mean(0)
    if framework == "AWM":
        return (a * h).mean(0)
    if framework == "AWMc":
        return (np.clip(a, -1, 1) * h).mean(0)
    raise ValueError(framework)


def run(toy, framework, name, lr, updates, seed):
    rng = np.random.default_rng(seed)
    th = np.zeros(T)
    STATE.update(var=None, t=0, T=updates)
    for step in range(updates):
        STATE["t"] = step
        x, r = toy.sample(th, rng, G)
        th = th + lr * direction(toy, th, x, credit(r, name, rng), framework)
        if not np.isfinite(th).all() or abs(th).max() > 1e3:
            return None
    return th


def moments(toy, framework, name, n=4000, seed=7):
    rng = np.random.default_rng(seed)
    th = np.zeros(T)
    STATE["var"] = None
    gs = []
    for _ in range(n):
        x, r = toy.sample(th, rng, G)
        gs.append(direction(toy, th, x, credit(r, name, rng), framework))
    gs = np.array(gs)
    mean = gs.mean(0)
    true = toy.grad(th)
    cos = float(mean @ true / (np.linalg.norm(mean) * np.linalg.norm(true) + 1e-12))
    return {"cos": cos, "noise_to_signal": float(np.trace(np.cov(gs.T)) / (mean @ mean + 1e-12))}


def bottom10(toy, th, rng, n=1000):
    _, r = toy.sample(th, rng, n)
    return float(np.sort(r - PROFILE, 1)[:, :3].mean())


def global_share(toy, rng, n=4000):
    """Within-group variance of the whole-clip term over that of the clip mean reward."""
    vq, vR = [], []
    for _ in range(n):
        y = rng.standard_normal((G, T))
        x = y @ toy.K.T + toy.s * rng.standard_normal(G)[:, None]
        q = -toy.g * (x.mean(1) - toy.m) ** 2
        r = (-toy.a * (x - toy.c) ** 2) @ B.T + q[:, None] + (toy.noise * rng.standard_normal((G, T))) @ B.T
        vq.append(q.var()); vR.append(r.mean(1).var())
    return float(np.mean(vq) / np.mean(vR))


def calibrate(toy, rng, n=4000):
    stats = []
    for _ in range(n):
        _, r = toy.sample(np.zeros(T), rng, G)
        R = r.mean(1)
        dev = r - R[:, None]
        pos = dev.mean(0)
        d2 = dev - pos
        z = d2 / (d2.std() + 1e-12)
        stats.append([R.var(), dev.var(1).mean(), pos.var(), *[np.mean(z[:, :T - L] * z[:, L:]) for L in (1, 2, 3, 4, 5)]])
    return np.round(np.mean(stats, 0), 3).tolist()


CONFIGS = ["C0", "C1", "C1loc", "C2cc:1", "C2dc:0.5", "C2dc:1", "C2dc:2", "C3:0.5", "C3:1", "C3:2", "C3:4",
           "C3w:0", "C3w:1", "C3w:4", "C3w:7", "C4", "C5perm", "C5shift",
           "SEL:10", "RND:10", "SEL:25", "RND:25", "SEL:50", "RND:50", "SELraw:25"]
NORM_CONFIGS = ["C0", "C0g", "C3:1", "C3:1g", "C2dc:1", "C2dc:1g"]
LONG_CONFIGS = ["C0", "C0g", "C2dc:1g", "C3:0.5g", "C3:1g", "C3:0.5ga", "C3:1ga", "C3:2ga", "C5perm"]
GRID = np.geomspace(1e-2, 300., 19)


def job(task):
    scenario, framework, updates, tune_seeds, eval_seeds, configs = task
    toy = Toy(**SCENARIOS[scenario])
    _, j_star = toy.optimum()
    j0 = toy.J(np.zeros(T))
    rows = []
    for name in configs:
        best = None
        for lr in GRID:                  # equal tuning budget: same grid and seeds for every arm
            outs = [run(toy, framework, name, lr, updates, 100 + s) for s in range(tune_seeds)]
            if any(o is None for o in outs):
                continue
            score = np.mean([(toy.J(o) - j0) / (j_star - j0) for o in outs])
            if best is None or score > best[0]:
                best = (score, lr)
        row = {"scenario": scenario, "framework": framework, "credit": name}
        if best is None:
            row["diverged"] = True
        else:
            outs = [run(toy, framework, name, best[1], updates, 1000 + s) for s in range(eval_seeds)]
            ok = [o for o in outs if o is not None]
            gains = [(toy.J(o) - j0) / (j_star - j0) for o in ok]
            rng = np.random.default_rng(99)
            row.update(lr=float(best[1]), gain=float(np.mean(gains)),
                       se=float(np.std(gains, ddof=1) / np.sqrt(len(gains))),
                       bottom10=float(np.mean([bottom10(toy, o, rng) for o in ok[:10]])),
                       diverged_eval=len(outs) - len(ok), **moments(toy, framework, name))
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--updates", type=int, default=160)
    ap.add_argument("--tune-seeds", type=int, default=8)
    ap.add_argument("--eval-seeds", type=int, default=40)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out", default="results/credit_toy.json")
    ap.add_argument("--norm", action="store_true", help="only the std-normalisation comparison")
    ap.add_argument("--long", action="store_true", help="running-std and annealed-lambda comparison")
    ap.add_argument("--configs", help="comma-separated credit names, overriding the preset lists")
    ap.add_argument("--scenarios", default="local,drift,wide")
    ap.add_argument("--frameworks", default="SF,NFT,AWM,AWMc")
    ap.add_argument("--shares", action="store_true", help="whole-clip share of within-group R variance")
    args = ap.parse_args()
    if args.calibrate:
        for name, kw in SCENARIOS.items():
            print(name, "var(R), within-clip var, shared-profile var, ACF lag 1-5:",
                  calibrate(Toy(**kw), np.random.default_rng(0)))
        return
    if args.shares:
        for name, kw in SCENARIOS.items():
            print(name, "whole-clip share", round(global_share(Toy(**kw), np.random.default_rng(0)), 3))
        return
    configs = LONG_CONFIGS if args.long else NORM_CONFIGS if args.norm else CONFIGS
    if args.configs:
        configs = args.configs.split(",")
    tasks = [(s, f, args.updates, args.tune_seeds, args.eval_seeds, configs)
             for s in args.scenarios.split(",") for f in args.frameworks.split(",")]
    with Pool(args.workers) as pool:
        rows = [r for part in pool.map(job, tasks) for r in part]
    base = {s: bottom10(Toy(**SCENARIOS[s]), np.zeros(T), np.random.default_rng(5), 4000) for s in args.scenarios.split(",")}
    with open(args.out, "w") as f:
        json.dump({"bottom10_base": base, "updates": args.updates, "results": rows}, f, indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
