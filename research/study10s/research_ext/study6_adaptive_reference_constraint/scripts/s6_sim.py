"""Study 6 closed-loop simulation on a per-coordinate AdamW toy plant calibrated to the real logs [SYNTHETIC].

Calibration (s6_real.py / STABILITY.md, old RM, 30-s logs):
  A6-like plant: median excess deviation at 640 = 8.07e-3, median log-log slope 3.59 (22 A6 runs, s6_real.py F1);
                 plant shape (snr 0.6, growth 1.5) from a coarse sweep (slope 3.67), h rescales to the real excess.
                 Penalty scale kappa = 2e-7 set by hand between sweep values 1e-7 and 3e-7, which give D_ctrl/D_free
                 0.84 / 0.63 and 0.61 / 0.31 under the PD3A6 c-schedule (1.94 from update 287, 3.75 from 357), to
                 bracket the real constant-c stretch ratios 0.72 / 0.37 (s6_real.py).
  A3-like plant: median excess at 640 = 7.0e-4, slope 2.66 (22 A3 runs); sweep shape snr 0.25, growth 1.0 (slope 2.70).
  DDPO-like plant: per-coordinate gradient 20*eps (F5), 2 AdamW steps per update, same drift shape as A3, its own
                 deviation units (target = 1); penalty scale matched to the same fixed-schedule strength as A6.
                 Hypothesis-level only: no DDPO deviation log exists.
Measurement noise: multiplicative lognormal, sd 0.6 (PD3A6 / M23A6 active-phase log residual 0.58-0.65).

Controllers (s6_lib.Ctl): fixed c = 1e-4 (formal), fixed best constant (hindsight), Ziegler adaptive KL (with the
v3 activation jump), dual_reference_v2, dual_reference_v3, projected dual ascent, PID-Lagrangian (PI), log-space PI,
v3 + proportional term, decoupled v3 (shrink toward the reference outside Adam).

Usage: python s6_sim.py [--seeds 8]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import s6_lib as L  # noqa: E402

RES = HERE.parent / "results"
EPS = 7.7e-4


class Sched:
    """Open-loop c schedule (for calibration)."""
    def __init__(self, seq):
        self.seq, self.i, self.c, self.frozen = seq, 0, seq[0], 0

    def step(self, d):
        self.i += 1
        self.c = self.seq[min(self.i, len(self.seq) - 1)]
        return self.c


class V3P(L.Ctl):
    """dual_reference_v3 integral part plus a proportional term in log space: log c = log c_I + kp_log * clip(log(D_hat/eps), +-1)."""
    def __init__(self, *a, kp_log=0.5, **k):
        super().__init__(*a, **k)
        self.kp_log = kp_log
        self.cI = self.c

    def step(self, d):
        c_save = self.c
        self.c = self.cI
        super().step(d)                     # integral update on c_I (kind = v3)
        self.cI = self.c
        le = max(-1.0, min(1.0, math.log(max(self.d_hat(), 1e-12) / self.target))) if self.active else 0.0
        self.c = min(self.c_max, max(self.c_min, self.cI * math.exp(self.gain * self.kp_log * le)))
        return self.c


def plant(name, obs_sd=0.6, decoupled=False):
    if name == "A6":
        return L.PlantCfg(snr=0.6, alpha_growth=1.5, h=4268.0, kappa=2e-7, obs_sd=obs_sd, decoupled=decoupled)
    if name == "A3":
        return L.PlantCfg(snr=0.25, alpha_growth=1.0, h=1132.0, kappa=2e-7, obs_sd=obs_sd, decoupled=decoupled)
    if name == "DDPO":
        return L.PlantCfg(snr=0.25, alpha_growth=1.0, sigma=2.0e-7, steps_per_update=2, h=1.0, floor=0.0,
                          kappa=2e-7, obs_sd=obs_sd, decoupled=decoupled)
    raise ValueError(name)


def calibrate_kappa(cfg, T=640, target_ratio=0.37, lo=1e-10, hi=1e3, seeds=(0, 1)):
    """Bisection (log scale) so that the PD3A6-like schedule gives D_ctrl/D_free = target_ratio over 367-398."""
    seq = np.full(T, 1e-4)
    seq[287:357], seq[357:] = 1.94, 3.75
    base = dict(cfg.__dict__)
    base["obs_sd"] = 0.0
    free = np.mean([L.run_plant(L.PlantCfg(**base), None, T=T, seed=s)["D_true"] for s in seeds], 0)
    for _ in range(40):
        mid = math.sqrt(lo * hi)
        b = dict(base, kappa=mid)
        D = np.mean([L.run_plant(L.PlantCfg(**b), Sched(seq), T=T, seed=s)["D_true"] for s in seeds], 0)
        r = D[366:398].mean() / free[366:398].mean()
        lo, hi = (mid, hi) if r > target_ratio else (lo, mid)
    return math.sqrt(lo * hi)


def make_ctl(kind, target, gain=1.0, window=10):
    kw = dict(target=target, window=window, gain=gain)
    if kind == "fixed_formal":
        return L.Ctl("fixed", c0=1e-4, **kw)
    if kind == "v2":
        return L.Ctl("v2", c0=1e-4, c_max=1e4, **kw)
    if kind == "v3":
        return L.Ctl("v3", c0=1e-4, c_max=100.0, c_act=3.0, delta=0.05, **kw)
    if kind == "ziegler_act":
        return ZieglerAct(**kw)
    if kind == "dual_act":
        return Act(L.Ctl("dual", c0=3.0, c_max=100.0, ki=0.05, c_scale=3.0, **kw), target)
    if kind == "pid_act":
        inner = L.Ctl("pid", c0=3.0, c_max=100.0, kp=0.5, ki=0.05, c_scale=3.0, **kw)
        inner.integ = 1.0 / 0.05                     # c = 3 at activation
        return Act(inner, target)
    if kind == "logpi_act":
        return Act(L.Ctl("logpi", c0=3.0, c_max=100.0, kp=0.5, ki=0.05, c_scale=3.0, **kw), target)
    if kind == "v3_plus_P":
        return V3P("v3", c0=1e-4, c_max=100.0, c_act=3.0, delta=0.05, kp_log=0.5, **kw)
    raise ValueError(kind)


class Act:
    """Hold c = 1e-4 until the windowed D first exceeds the target, then hand over to the inner controller (same
    activation rule as dual_reference_v3, so all adaptive laws start from the same state)."""
    def __init__(self, inner, target):
        self.inner, self.target, self.active, self.c, self.hist, self.frozen = inner, target, False, 1e-4, [], 0

    def step(self, d):
        self.hist.append(d)
        if not self.active:
            w = self.hist[-self.inner.window:]
            if sum(w) / len(w) > self.target:
                self.active = True
                self.inner.hist = list(self.hist)
                self.c = self.inner.c
            return self.c
        self.c = self.inner.step(d)
        return self.c


class ZieglerAct(Act):
    def __init__(self, target, window=10, gain=1.0):
        super().__init__(L.Ctl("ziegler", target=target, c0=3.0, c_max=100.0, window=window, gain=gain), target)


def metrics(r, free, target, T):
    D, c, J, st = r["D_true"], r["c"], r["J"], r["step_rms"]
    Ds = np.convolve(D, np.ones(10) / 10, mode="full")[:len(D)]
    act = np.where(c > 1.0001e-4)[0]
    a0 = int(act[0]) if len(act) else None
    out = L.band_metrics(D, target, c, J, st, start=a0)
    if a0 is not None:
        seg = np.log(Ds[a0 + 20:] / target)
        out["log_dev_sd_active"] = float(np.std(seg))
        out["median_window_over_target_active"] = float(np.exp(np.median(seg)))
        exits = np.sum(np.abs(np.diff(((Ds[a0 + 20:] >= 0.5 * target) & (Ds[a0 + 20:] <= 2 * target)).astype(int))))
        out["band_transitions"] = int(exits)
        out["c_log_sd_active"] = float(np.std(np.log(c[a0:])))
    out["J_over_free"] = float(J[-1] / free["J"][-1])
    out["step_rms_over_free"] = float(st[-20:].mean() / free["step_rms"][-20:].mean())
    out["D_final20_over_free"] = float(D[-20:].mean() / free["D_true"][-20:].mean())
    # reward per unit deviation (first-order gain J is linear in displacement, excess D quadratic)
    ex = max(D[-20:].mean() - (free["D_true"][0] if free["D_true"][0] > 0 else 0.0), 1e-30)
    exf = max(free["D_true"][-20:].mean() - (free["D_true"][0] if free["D_true"][0] > 0 else 0.0), 1e-30)
    out["J_over_free_per_sqrt_excess_ratio"] = float(out["J_over_free"] / math.sqrt(ex / exf))
    return out


def agg(rows):
    keys = [k for k in rows[0] if isinstance(rows[0][k], (int, float)) and rows[0][k] is not None]
    out = {}
    for k in keys:
        x = np.array([r[k] for r in rows if r.get(k) is not None], float)
        if len(x):
            out[k] = {"mean": float(np.nanmean(x)), "sd": float(np.nanstd(x))}
    return out


CTLS = ["fixed_formal", "fixed_best", "ziegler_act", "v2", "v3", "dual_act", "pid_act", "logpi_act", "v3_plus_P",
        "decoupled_v3"]


def run_grid(pname, seeds, T, target, obs_sd=0.6, gain=1.0, window=10, kappa=None, kappa_dec=None, ctls=CTLS):
    cfg = plant(pname, obs_sd)
    if kappa is not None:
        cfg.kappa = kappa
    free = [L.run_plant(cfg, None, T=T, seed=s) for s in seeds]
    res = {}
    # fixed best: grid of constants, choose the one whose seed-mean final-20 D is closest to the target (hindsight)
    best_c = None
    if "fixed_best" in ctls:
        grid = np.exp(np.linspace(np.log(0.03), np.log(100), 25))
        errs = []
        for cc in grid:
            seq = np.full(T, 1e-4)
            seq[:] = cc
            Df = np.mean([L.run_plant(cfg, Sched(seq), T=T, seed=s)["D_true"][-20:].mean() for s in seeds[:2]])
            errs.append(abs(math.log(Df / target)))
        best_c = float(grid[int(np.argmin(errs))])
    for kind in ctls:
        rows = []
        for i, s in enumerate(seeds):
            if kind == "fixed_best":
                r = L.run_plant(cfg, Sched(np.full(T, best_c)), T=T, seed=s)
            elif kind == "decoupled_v3":
                cd = plant(pname, obs_sd, decoupled=True)
                cd.kappa = kappa_dec
                r = L.run_plant(cd, make_ctl("v3", target, gain, window), T=T, seed=s)
            else:
                r = L.run_plant(cfg, make_ctl(kind, target, gain, window), T=T, seed=s)
            rows.append(metrics(r, free[i], target, T))
        res[kind] = agg(rows)
    return {"fixed_best_c": best_c, "results": res}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=8)
    a = ap.parse_args(argv)
    seeds = list(range(a.seeds))
    out = {"label": "SYNTHETIC closed-loop AdamW toy plant calibrated to old-RM 30-s logs", "seeds": a.seeds}
    # calibrations
    cA6 = plant("A6", 0.0)
    kap_dec = calibrate_kappa(plant("A6", 0.0, decoupled=True))
    kap_ddpo = calibrate_kappa(plant("DDPO", 0.0))
    out["calibration"] = {"A6_kappa_fixed": cA6.kappa, "decoupled_kappa": kap_dec, "DDPO_kappa": kap_ddpo}
    # DDPO target: free D at 640 / 3 in its own units
    fd = np.mean([L.run_plant(plant("DDPO", 0.0, False), None, T=640, seed=s)["D_true"][-20:].mean() for s in seeds[:2]])
    tgt_ddpo = float(fd) / 3.0
    fa3 = np.mean([L.run_plant(plant("A3", 0.0), None, T=1280, seed=s)["D_true"] for s in seeds[:2]], 0)
    out["calibration"]["DDPO_target_own_units"] = tgt_ddpo
    out["calibration"]["A3_free_first_update_above_eps_T1280"] = int(np.argmax(fa3 > EPS) + 1) if (fa3 > EPS).any() else None
    # main grids
    out["main"] = {
        "A6_T640": run_grid("A6", seeds, 640, EPS, kappa_dec=kap_dec),
        "A3_T1280": run_grid("A3", seeds, 1280, EPS, kappa_dec=kap_dec),
        "DDPO_T640": run_grid("DDPO", seeds, 640, tgt_ddpo, kappa=kap_ddpo, kappa_dec=kap_dec,
                              ctls=[c for c in CTLS if c != "decoupled_v3"]),
    }
    # sensitivity on the A6 plant (the one with real controller data)
    sens_ctls = ["ziegler_act", "v3", "dual_act", "pid_act", "logpi_act", "v3_plus_P"]
    out["sens_gain"] = {str(g): run_grid("A6", seeds, 640, EPS, gain=g, ctls=sens_ctls) for g in (0.5, 2.0)}
    out["sens_noise"] = {str(s): run_grid("A6", seeds, 640, EPS, obs_sd=s, ctls=sens_ctls) for s in (0.0, 1.0)}
    out["sens_window"] = {str(w): run_grid("A6", seeds, 640, EPS, window=w, ctls=sens_ctls) for w in (5, 20)}
    # linear stability tables
    out["stability_tables"] = {
        "max_stable_kb_window": {f"W={W},tau={tau}": L.max_stable_kb(W, tau) for W in (1, 5, 10, 20) for tau in (0, 5, 20)},
        "pure_delay_K_numeric_vs_levin_may": {str(Lg): [L.max_stable_K_pure_delay(Lg), L.delay_bound_levin_may(Lg)]
                                              for Lg in (1, 2, 5, 10, 20)},
        "adam_momentum_K_bound_2(1+b1)": 2 * (1 + 0.9)}
    RES.mkdir(exist_ok=True)
    (RES / "s6_sim_results.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("written")


if __name__ == "__main__":
    main()
