"""Pure-noise AdamW replay with measured per-coordinate gradient scales (read-only, CPU, 2 threads, <= 3 GiB).

Usage: python adam_sim_measured.py --root <EXPR4_ROOT> --out <OUT_DIR> [--frac 0.2] [--mem-gib 3]

For every run of eps_probe.RUNS (XM / REG excluded) a fixed random subsample of LoRA coordinates is taken. For each
coordinate the saved bias-corrected v_hat at r50 / r100 / r150 / r200 gives four EMA averages of E[g^2]; solving the
lower-triangular EMA system (beta2 and the bias correction exactly as torch.optim.AdamW) gives a piecewise-constant
gradient power a_k^2 on the segments (0,50], (50,100], (100,150], (150,200] (negative solutions clipped at 0).
AdamW (real betas, lr, weight decay, eps' in EPS_LIST) is then run for 200 steps on zero-mean Gaussian gradients
with those powers (no signal, no pull, no cross-coordinate feedback). Variants:
  seg   measured nonstationary powers (main)
  stat  stationary power a^2 = v_hat(r200) for all steps (isolates the nonstationarity term)
Outputs per run: simulated and measured sum of dtheta^2 (on the subsample, total and per group A/B x self/cross x
proj), mean |u| and mean s^2 at r200 (simulated vs measured), fraction sqrt(v) < 10 eps, fraction of clipped
segment powers. Checkpoints are memory-mapped and read one at a time; a guard thread stops the job if the node's
MemAvailable < 25 % of MemTotal or this process's RSS exceeds --mem-gib. Nothing is written next to the runs.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path

import torch

torch.set_num_threads(2)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from eps_probe import RUNS, EPS_LIST, group_of  # noqa: E402

SEG_ENDS = [50, 100, 150, 200]


def load(p):
    try:
        return torch.load(p, map_location="cpu", weights_only=False, mmap=True)
    except Exception:  # noqa: BLE001  (older zip formats cannot be memory-mapped)
        return torch.load(p, map_location="cpu", weights_only=False)


def _meminfo():
    d = {}
    for line in open("/proc/meminfo"):
        k, v = line.split(":", 1)
        d[k] = int(v.split()[0])
    return d


def _rss_kib():
    for line in open("/proc/self/status"):
        if line.startswith("VmRSS:"):
            return int(line.split()[1])
    return 0


def start_guard(mem_gib, period=5.0):
    """Exit (code 3) if node MemAvailable < 25 % of MemTotal or own RSS > mem_gib."""
    if not os.path.exists("/proc/meminfo"):
        return

    def run():
        while True:
            mi = _meminfo()
            rss = _rss_kib()
            if mi.get("MemAvailable", 1) < 0.25 * mi.get("MemTotal", 1) or rss > mem_gib * 1024 * 1024:
                print(f"GUARD STOP: MemAvailable {mi.get('MemAvailable')} kB / MemTotal {mi.get('MemTotal')} kB, "
                      f"RSS {rss} kB", flush=True)
                os._exit(3)
            time.sleep(period)
    threading.Thread(target=run, daemon=True).start()


def ema_weights(b2):
    W = torch.zeros(4, 4, dtype=torch.float64)
    for i, r in enumerate(SEG_ENDS):
        bc = 1 - b2 ** r
        lo = 0
        for k, hi in enumerate(SEG_ENDS):
            if lo >= r:
                break
            s = torch.arange(lo + 1, min(hi, r) + 1, dtype=torch.float64)
            W[i, k] = float(((1 - b2) * b2 ** (r - s)).sum() / bc)
            lo = hi
    return W


def solve_segments(V, W):
    """V: n x 4 measured v_hat; returns n x 4 nonnegative segment powers (forward substitution, clipped)."""
    A = torch.zeros_like(V)
    clipped = 0
    for i in range(4):
        rest = V[:, i] - (A[:, :i] @ W[i, :i]) if i else V[:, i]
        a = rest / W[i, i]
        clipped += int((a < 0).sum())
        A[:, i] = a.clamp_min(0.0)
    return A, clipped


def simulate(P, b1, b2, lr, wd, eps, gen, T=200):
    """P: n x 4 segment powers. Returns dtheta, u(T), m_hat^2 / v_hat (T), sqrt(v_hat(T)) as float64."""
    n = P.shape[0]
    sd = P.sqrt().float()
    p = torch.zeros(n)
    m = torch.zeros(n)
    v = torch.zeros(n)
    for t in range(1, T + 1):
        k = min((t - 1) // 50, 3)
        g = torch.randn(n, generator=gen) * sd[:, k]
        m.mul_(b1).add_(g, alpha=1 - b1)
        v.mul_(b2).addcmul_(g, g, value=1 - b2)
        mh = m / (1 - b1 ** t)
        vh = v / (1 - b2 ** t)
        p.mul_(1 - lr * wd)
        den = vh.sqrt() + eps
        u = torch.where(den > 0, mh / torch.where(den > 0, den, torch.ones_like(den)), torch.zeros_like(mh))
        p.sub_(u, alpha=lr)
    pos = vh > 0
    c = torch.where(pos, mh * mh / torch.where(pos, vh, torch.ones_like(vh)), torch.zeros_like(vh))
    return p.double(), u.double(), c.double(), vh.sqrt().double()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--frac", type=float, default=0.2)
    ap.add_argument("--mem-gib", type=float, default=3.0)
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args()
    start_guard(a.mem_gib)
    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    res = {"runs": {}, "frac": a.frac, "eps_list": EPS_LIST, "missing": []}
    for label, rel in RUNS.items():
        if a.only and label not in a.only:
            continue
        ck = root / rel / "checkpoints"
        if not all((ck / f"round_{r:03d}" / "state.pt").exists() for r in [0] + SEG_ENDS):
            res["missing"].append(rel)
            continue
        s0 = load(ck / "round_000" / "state.pt")
        keys = list(s0["lora"].keys())
        sizes = [s0["lora"][k].numel() for k in keys]
        N = sum(sizes)
        gsel = torch.Generator().manual_seed(12345)
        sel = torch.rand(N, generator=gsel) < a.frac
        th0 = torch.cat([s0["lora"][k].detach().double().reshape(-1) for k in keys])[sel]
        tid = torch.cat([torch.full((n,), j, dtype=torch.int32) for j, n in enumerate(sizes)])[sel]
        del s0
        nsub = int(sel.sum())
        V = torch.zeros(nsub, 4, dtype=torch.float64)
        for i, r in enumerate(SEG_ENDS):
            s = load(ck / f"round_{r:03d}" / "state.pt")
            opt = s["optimizer"]
            g = opt["param_groups"][0]
            ids = [i_ for grp in opt["param_groups"] for i_ in grp["params"]]
            b1, b2 = g["betas"]
            eps, lr, wd = float(g["eps"]), float(g["lr"]), float(g.get("weight_decay") or 0.0)
            V[:, i] = torch.cat([(opt["state"][i_]["exp_avg_sq"].double() / (1 - b2 ** float(opt["state"][i_]["step"]))).reshape(-1)
                                 for i_ in ids])[sel]
            if r == 200:
                mh_meas = torch.cat([(opt["state"][i_]["exp_avg"].double() / (1 - b1 ** float(opt["state"][i_]["step"]))).reshape(-1)
                                     for i_ in ids])[sel]
                th200 = torch.cat([s["lora"][k].detach().double().reshape(-1) for k in keys])[sel]
            del s, opt
        sv_meas = V[:, 3].sqrt()
        W = ema_weights(b2)
        Pseg, clipped = solve_segments(V, W)
        Pstat = V[:, 3:4].expand(-1, 4).clone()
        dth = th200 - th0
        glabels = sorted({"/".join(group_of(k)) for k in keys})
        tgrp = torch.tensor([glabels.index("/".join(group_of(k))) for k in keys], dtype=torch.int64)
        gindex = tgrp[tid.long()]

        def by_group(x2):
            o = torch.zeros(len(glabels), dtype=torch.float64).index_add_(0, gindex, x2)
            return {glabels[j]: float(o[j]) for j in range(len(glabels))}
        pos = V[:, 3] > 0
        c_meas = torch.where(pos, mh_meas ** 2 / torch.where(pos, V[:, 3], torch.ones_like(V[:, 3])), torch.zeros_like(mh_meas))
        bb = (1 - b1) / (1 + b1)
        rec = {"n_sub": nsub, "N": N, "lr": lr, "wd": wd, "eps": eps, "betas": [b1, b2], "W": W.tolist(),
               "frac_seg_power_clipped": clipped / (4 * nsub),
               "seg_power_mean": Pseg.mean(0).tolist(),
               "measured": {"d2_sub": float((dth ** 2).sum()), "d2_groups": by_group(dth ** 2),
                            "kappa_r200": float((mh_meas / (sv_meas + eps)).abs().mean()),
                            "s2_r200": float(((c_meas - bb) / (1 - bb)).mean()),
                            "f10_r200": float((sv_meas < 10 * eps).double().mean()),
                            "share_d2_lt10eps": float((dth[sv_meas < 10 * eps] ** 2).sum() / (dth ** 2).sum())},
               "sim": {}}
        for variant, P in (("seg", Pseg), ("stat", Pstat)):
            for e in EPS_LIST:
                if variant == "stat" and e != 1e-8:
                    continue
                gen = torch.Generator().manual_seed(777)            # same noise across variants / eps
                p, u, c, svs = simulate(P, b1, b2, lr, wd, e, gen)
                rec["sim"][f"{variant}|{e:g}"] = {
                    "d2_sub": float((p ** 2).sum()), "d2_groups": by_group(p ** 2),
                    "kappa_r200": float(u.abs().mean()), "s2_r200": float(((c - bb) / (1 - bb)).mean()),
                    "f10_r200": float((svs < 10 * eps).double().mean()),
                    "share_d2_lt10eps": float((p[svs < 10 * eps] ** 2).sum() / (p ** 2).sum())}
            print(label, variant, "done", round(time.time() - t0, 1), flush=True)
        res["runs"][label] = rec
        del V, Pseg, Pstat, th0, th200, dth, mh_meas
    res["seconds"] = time.time() - t0
    json.dump(res, open(out / "adam_sim_measured.json", "w"), indent=0)
    print("wrote", round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
