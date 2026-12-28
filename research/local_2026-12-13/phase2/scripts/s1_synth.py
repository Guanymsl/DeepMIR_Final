"""S1: synthetic temporal-generation training (SYNTHETIC EXPERIMENT, not ACE-Step / not music).

Policy: a shared MLP maps (prompt c, time embedding of second t) to the mean of a Gaussian over a
k-dim frame x_t, t = 0..29 (body t<24, tail t>=24). One update = one prompt, G=4 samples, one AdamW
step (as in train.py: one clip, one optimizer step per round), gradient-norm clipping, optional
L2 pull toward the reference (initial) policy.
True reward per second: r*_t = -||x_t - g(c,t)||^2/k, where the target decays in the tail (the
piece should end). Proxy reward ("RM"): r_t = r*_t + b * 1[t>=24] * (||x_t||/sqrt(k) - e0) + noise,
i.e. a systematic tail bias that pays for sustained energy, plus random noise.
Credit: per-second advantages from the group's proxy rewards with the same formulas as credit.py
(global / double-centred / position-normalised / A8 joint), clip mapping w = clip(.5 + a/(2A)),
used as the weight of -log pi(x_t). Shared parameters couple seconds; `coupling` sets how smooth
the time embedding is (low = mostly shared features across seconds).
Run: python scripts/s1_synth.py --grid main   (CPU, multiprocessing)
"""
import argparse
import itertools
import json
import math
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

T, TB, K, DC, A = 30, 24, 4, 8, 5.0


def dc(m):
    return m - m.mean(0, keepdims=True) - m.mean(1, keepdims=True) + m.mean()


def local_credit(r, kind):
    """r: [G,T] proxy rewards -> (a [G], l [G,T]) following credit.py conventions."""
    R = r.mean(1)
    sig = R.std() + 1e-4
    a = (R - R.mean()) / sig
    if kind == "global":
        return a, np.zeros_like(r)
    D = dc(r)
    l6 = D / sig
    if kind in ("A6", "A8"):
        return a, l6
    s2 = ((r - r.mean(0, keepdims=True)) ** 2).mean(0)
    if kind == "PN":
        L = D / (np.sqrt(s2) + 1e-4)
        L = L - L.mean(1, keepdims=True)
        return a, L
    if kind == "PNregion":
        sc = np.where(np.arange(T) < TB, np.sqrt(s2[:TB].mean()), np.sqrt(s2[TB:].mean()))
        L = dc(D / sc)
    elif kind == "PNstable":
        ker = np.ones(5)
        v = np.convolve(s2, ker, "same") / np.convolve(np.ones(T), ker, "same")
        L = dc(D / np.sqrt(np.maximum(v, 0.25 * s2.mean())))
    else:
        raise ValueError(kind)
    return a, L * np.sqrt((l6 ** 2).mean()) / (np.sqrt((L ** 2).mean()) + 1e-12)  # same RMS as A6


class Policy(torch.nn.Module):
    def __init__(self, coupling, hidden=64):
        super().__init__()
        nf = 2 if coupling == "high" else 8  # number of time frequencies
        freqs = torch.tensor([2 ** (i / 2) for i in range(nf)]) * (2 * math.pi / 60)
        t = torch.arange(T, dtype=torch.float32)[:, None]
        self.register_buffer("temb", torch.cat([torch.sin(t * freqs), torch.cos(t * freqs)], 1))
        self.net = torch.nn.Sequential(torch.nn.Linear(DC + 2 * nf, hidden), torch.nn.Tanh(),
                                       torch.nn.Linear(hidden, hidden), torch.nn.Tanh(), torch.nn.Linear(hidden, K))
        # high coupling: one shared output gain for all seconds (a 'global loudness' parameter);
        # pushing tail energy through it also scales the body
        self.log_gain = torch.nn.Parameter(torch.zeros(())) if coupling == "high" else None

    def forward(self, c):  # c [P, DC] -> mu [P, T, K]
        P = c.shape[0]
        z = torch.cat([c[:, None, :].expand(P, T, DC), self.temb[None].expand(P, T, -1)], -1)
        out = self.net(z)
        return out * self.log_gain.exp() if self.log_gain is not None else out


def run(cfg):
    seed = cfg["seed"]
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    W = torch.tensor(rng.normal(0, 1, (DC, K)) / math.sqrt(DC), dtype=torch.float32)
    prompts = torch.tensor(rng.normal(0, 1, (96, DC)), dtype=torch.float32)
    train_p, eval_p = prompts[:64], prompts[64:]
    tt = torch.arange(T, dtype=torch.float32)
    shape = torch.where(tt < TB, 1 + 0.3 * torch.sin(tt / 3), (1 + 0.3 * math.sin(TB / 3)) * torch.exp(-(tt - TB + 1) / 2.0))

    def target(c):
        return torch.tanh(c @ W)[:, None, :] * shape[None, :, None] * 1.5

    pol = Policy(cfg["coupling"])
    ref = Policy(cfg["coupling"]); ref.load_state_dict(pol.state_dict())
    for p in ref.parameters():
        p.requires_grad_(False)
    params = list(pol.parameters())
    if cfg["opt"] == "adamw":
        opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=0.0)
    else:
        opt = torch.optim.SGD(params, lr=cfg["lr_sgd"], momentum=0.0)
    sd, b, noise, e0 = 0.3, cfg["bias"], cfg["noise"], cfg["e0"]
    log = []

    def evaluate(u):
        with torch.no_grad():
            out = {}
            for name, P in (("train", train_p), ("eval", eval_p)):
                mu = pol(P)
                g = target(P)
                rs = -((mu - g) ** 2).mean(-1)  # true per-second reward of the mean output
                e = mu.norm(dim=-1) / math.sqrt(K)
                proxy = rs + b * (tt >= TB).float() * (e - e0)
                out[name] = {"body": float(rs[:, :TB].mean()), "tail": float(rs[:, TB:].mean()),
                             "proxy": float(proxy.mean()), "tail_energy": float(e[:, TB:].mean())}
            dev = float(((pol(eval_p) - ref(eval_p)) ** 2).mean())
        log.append({"u": u, **{f"{n}_{k}": v for n, d in out.items() for k, v in d.items()}, "dev": dev})

    evaluate(0)
    t0 = time.time()
    for u in range(cfg["updates"]):
        c = train_p[rng.integers(0, 64)][None]
        with torch.no_grad():
            mu = pol(c)[0]
            x = mu[None] + sd * torch.randn(4, T, K)
            g = target(c)[0]
            rstar = -((x - g) ** 2).mean(-1)
            e = x.norm(dim=-1) / math.sqrt(K)
            r = (rstar + b * (tt >= TB).float() * (e - e0)).numpy() + rng.normal(0, noise, (4, T))
        lam = cfg["lam"]
        if cfg.get("anneal"):
            a0, a1 = cfg["anneal"]
            fl = cfg.get("floor", 0.0)
            lam = fl + (lam - fl) * float(np.clip((a1 - u) / max(a1 - a0, 1), 0, 1)) if u >= a0 else lam
        if cfg.get("switch") is not None and u >= cfg["switch"]:
            lam = cfg.get("floor", 0.0)
            if cfg.get("reset_opt") and u == cfg["switch"]:
                opt.state.clear()  # drop AdamW moments and step counts at the switch
        if cfg.get("correct") == "body_only":
            r = r.copy(); r[:, TB:] = r[:, :TB].mean(1, keepdims=True)
        elif cfg.get("correct") == "calib70":  # subtract 70% of the true bias (imperfect calibration)
            r = r - 0.7 * b * (tt >= TB).float().numpy() * (e.numpy() - e0)
        aa, L = local_credit(r, cfg["credit"])
        tot = aa[:, None] + lam * L
        if cfg["credit"] == "A8" and lam > 0:
            import credit_ref as CR
            rt = torch.tensor(r, dtype=torch.float64)
            mask = torch.ones_like(rt, dtype=torch.bool)
            q = CR.normalized_mass(mask, None).to(rt.dtype)
            wg = torch.tensor(np.clip(0.5 + np.clip(aa, -A, A) / (2 * A), 0, 1))
            w, _ = CR.joint_weights(torch.tensor(tot), torch.tensor(aa), mask, None, 0.5 + torch.tensor(tot) / (2 * A), wg, q, A)
            adv = torch.tensor((w.numpy() - 0.5) * 2 * A, dtype=torch.float32)
        else:
            adv = torch.tensor((np.clip(0.5 + tot / (2 * A), 0, 1) - 0.5) * 2 * A, dtype=torch.float32)
        if cfg.get("body_weight", 1.0) != 1.0:
            adv[:, :TB] *= cfg["body_weight"]
        mu = pol(c)[0]
        logp = -((x - mu[None]) ** 2).sum(-1) / (2 * sd ** 2)  # [G,T]
        reg = cfg["ref"] * ((mu - ref(c)[0]) ** 2).mean()
        opt.zero_grad()
        if cfg.get("gate"):
            lb = -(adv[:, :TB] * logp[:, :TB]).mean() * TB / T
            lt = -(adv[:, TB:] * logp[:, TB:]).mean() * (T - TB) / T
            gb = torch.autograd.grad(lb + reg, params, retain_graph=True)
            gt = torch.autograd.grad(lt, params)
            fb = torch.cat([v.reshape(-1) for v in gb]); ft = torch.cat([v.reshape(-1) for v in gt])
            dot = float(fb @ ft)
            if dot < 0:
                ft = ft - dot / float(fb @ fb + 1e-12) * fb
            flat = fb + ft
            i = 0
            for p in params:
                n = p.numel(); p.grad = flat[i:i + n].view_as(p).clone(); i += n
        else:
            loss = -(adv * logp).mean() + reg
            loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if (u + 1) % cfg["every"] == 0:
            evaluate(u + 1)
    return {"cfg": cfg, "log": log, "seconds": time.time() - t0}


BASE = dict(updates=600, lr=3e-3, lr_sgd=0.3, opt="adamw", coupling="high", bias=1.0, noise=0.3, e0=0.5, lam=1.0,
            ref=0.0, every=20, credit="global")
METHODS = {
    "A3": dict(credit="global"), "A6": dict(credit="A6"), "PN": dict(credit="PN"), "PNregion": dict(credit="PNregion"),
    "PNstable": dict(credit="PNstable"), "A8": dict(credit="A8"),
    "A6_anneal_150_250": dict(credit="A6", anneal=(150, 250)), "A6_switch_100": dict(credit="A6", switch=100),
    "A6_switch_200": dict(credit="A6", switch=200),
    "A3_bodyonly": dict(credit="global", correct="body_only"), "A6_bodyonly": dict(credit="A6", correct="body_only"),
    "A6_calib70": dict(credit="A6", correct="calib70"), "A3_calib70": dict(credit="global", correct="calib70"),
    "A6_bodyw2": dict(credit="A6", body_weight=2.0), "A6_gate": dict(credit="A6", gate=True),
    "A6_switch_100_reset": dict(credit="A6", switch=100, reset_opt=True),
    "A6_floor25": dict(credit="A6", anneal=(150, 250), floor=0.25), "A6_floor50": dict(credit="A6", anneal=(150, 250), floor=0.5),
    "A6_calib70_floor25": dict(credit="A6", anneal=(150, 250), floor=0.25, correct="calib70"),
}


def grid(name):
    jobs = []
    if name == "smoke":
        for m in ("A3", "A6"):
            for bias in (0.0, 1.0):
                for coup in ("high", "low"):
                    jobs.append({**BASE, **METHODS[m], "method": m, "bias": bias, "coupling": coup, "seed": 0})
    elif name == "main":
        for m, bias, coup, seed in itertools.product(METHODS, (0.0, 1.0), ("high", "low"), range(6)):
            jobs.append({**BASE, **METHODS[m], "method": m, "bias": bias, "coupling": coup, "seed": seed})
    elif name == "momentum":
        for m, opt, seed in itertools.product(("A6", "A6_switch_100", "A3"), ("adamw", "sgd"), range(6)):
            jobs.append({**BASE, **METHODS[m], "method": m, "opt": opt, "seed": seed, "every": 10})
    elif name == "floor":  # longer horizon: lambda floor, AdamW reset at the switch
        for m, coup, seed in itertools.product(("A3", "A6", "A6_switch_100", "A6_switch_100_reset", "A6_anneal_150_250", "A6_floor25",
                                                 "A6_floor50", "A6_calib70", "A6_calib70_floor25"), ("high", "low"), range(6)):
            jobs.append({**BASE, **METHODS[m], "method": m, "coupling": coup, "seed": seed, "updates": 1200, "every": 20})
    elif name == "ref":
        for m, refc, seed in itertools.product(("A3", "A6", "PNstable", "A6_anneal_150_250"), (0.0, 1.0, 10.0), range(6)):
            jobs.append({**BASE, **METHODS[m], "method": m, "ref": refc, "seed": seed})
    return jobs


def init_worker():
    torch.set_num_threads(1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", default="smoke")
    ap.add_argument("--procs", type=int, default=6)
    a = ap.parse_args()
    jobs = grid(a.grid)
    t0 = time.time()
    with Pool(a.procs, initializer=init_worker) as pool:
        res = pool.map(run, jobs, chunksize=1)
    out = Path(__file__).resolve().parents[1] / "results" / f"s1_synth_{a.grid}.json"
    out.write_text(json.dumps(res), encoding="utf-8")
    print(f"{len(res)} runs in {time.time() - t0:.0f}s -> {out.name}")
    if a.grid == "smoke":
        for r in res:
            L = r["log"]
            print(r["cfg"]["method"], "bias", r["cfg"]["bias"], r["cfg"]["coupling"], f"{r['seconds']:.1f}s",
                  " ".join(f"u{x['u']}:B{x['eval_body']:+.3f}/T{x['eval_tail']:+.3f}/E{x['eval_tail_energy']:.2f}" for x in L[::5]))
