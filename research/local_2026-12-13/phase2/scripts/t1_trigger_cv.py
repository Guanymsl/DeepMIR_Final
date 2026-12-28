"""T1: leave-one-seed-out evaluation of online annealing triggers (offline log replay, NOT training).

Per fold, one A6 seed (and that seed's A3/A6_perm controls) is held out. A trigger configuration is
chosen on the other nine seeds only, then applied unchanged to the held-out seed.
Target window: the trigger should fire no later than the held-out seed's body peak and no more
than 200 updates before it (body peak = argmax of the 80-update moving average of the paired A6-A3
body24 training reward, as in E9). Controls: any firing of an A3/A6_perm run before update 400 counts
as an early false alarm; all firing times are reported.
Baseline: a static schedule whose start is the median training-fold peak minus 100 updates.
Signals are those the A6 run itself logs online: reference deviation, gradient norm, and the batch
tail-minus-body reward gap. All update indices are zero-based.
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from c2 import B, RES, write  # noqa: E402

OV = B / "overnight_local_2026-12-13/results"
ALPHAS, WARM, KDEV, PERSIST = (0.9, 0.95, 0.98), (40, 80, 120), (2, 3, 4, 6, 8), (1, 10, 25)
COMBOS = ("dev", "dev_and_gn2", "dev_and_gap0.3")


def ema(v, a):
    out, m = np.empty_like(v), v[0]
    for i, x in enumerate(v):
        m = a * m + (1 - a) * x
        out[i] = m
    return out


def first_persist(cond, start, m):
    run = 0
    for i in range(start, len(cond)):
        run = run + 1 if cond[i] else 0
        if run >= m:
            return i  # decision is available at update i (after m consecutive exceedances)
    return None


def fire(sig, cfg):
    a, W, k, m, combo = cfg
    dev, gn, gap = sig
    c = ema(dev, a) > k * dev[:W].mean()
    if combo == "dev_and_gn2":
        c &= ema(gn, a) > 2 * gn[:W].mean()
    elif combo == "dev_and_gap0.3":
        eg = ema(gap, a)
        c &= eg > eg[W // 2] + 0.3
    return first_persist(c, W, m)


def load():
    R = json.loads((OV / "all_logs_budget2560.json").read_text(encoding="utf-8"))
    D = json.loads((OV / "all_dev_budget2560.json").read_text(encoding="utf-8"))
    runs = {}
    for k, v in R.items():
        if not v["done"] or k not in D or len(D[k]) < 640:
            continue
        arm = k.split("_budget2560_")[1].rsplit("_s", 1)[0]
        seed = int(k.rsplit("_s", 1)[1].split("_")[0])
        dd = np.array([[x[1], x[2]] for x in D[k][:640]], float)
        r = np.array(v["r"][:640])
        gap = r[:, :, 24:].mean((1, 2)) - r[:, :, :24].mean((1, 2))
        runs[(arm, seed)] = {"r": r, "sig": (dd[:, 0], dd[:, 1], gap)}
    peaks = {}
    for (arm, s), v in runs.items():
        if arm == "A6" and ("A3", s) in runs:
            bd = v["r"][:, :, :24].mean((1, 2)) - runs[("A3", s)]["r"][:, :, :24].mean((1, 2))
            ma = np.convolve(bd, np.ones(80) / 80, mode="valid")
            peaks[s] = int(ma.argmax() + 40)
    return runs, peaks


def score(cfg, runs, peaks, seeds):
    hit = miss = 0
    for s in seeds:
        t = fire(runs[("A6", s)]["sig"], cfg)
        if t is None:
            miss += 1
        elif peaks[s] - 200 <= t <= peaks[s]:
            hit += 1
    ctr = [(a, s) for (a, s) in runs if a in ("A3", "A6_perm") and s in seeds]
    early = sum(1 for c in ctr if (t := fire(runs[c]["sig"], cfg)) is not None and t < 400)
    return hit / len(seeds) - 0.5 * early / max(len(ctr), 1) - 0.25 * miss / len(seeds)


def main():
    runs, peaks = load()
    seeds = sorted(peaks)
    cfgs = list(itertools.product(ALPHAS, WARM, KDEV, PERSIST, COMBOS))
    folds = []
    for h in seeds:
        tr = [s for s in seeds if s != h]
        sc = [score(c, runs, peaks, tr) for c in cfgs]
        best = cfgs[int(np.argmax(sc))]
        th = fire(runs[("A6", h)]["sig"], best)
        static = int(np.median([peaks[s] for s in tr]) - 100)
        ctr = {f"{a}_s{s}": fire(runs[(a, s)]["sig"], best) for (a, s) in runs if a in ("A3", "A6_perm") and s == h}
        folds.append({"held_out": h, "cfg": {"alpha": best[0], "warmup": best[1], "k_dev": best[2], "persist": best[3], "combo": best[4]},
                      "train_score": float(max(sc)), "peak": peaks[h], "trigger": th,
                      "lead": None if th is None else peaks[h] - th,
                      "in_window": th is not None and peaks[h] - 200 <= th <= peaks[h],
                      "static_start": static, "static_lead": peaks[h] - static,
                      "static_in_window": peaks[h] - 200 <= static <= peaks[h], "controls": ctr})
    # E9's fixed dev_x4 rule (alpha .95, warm-up 80, k 4, persist 1) on every run, for the full distribution
    e9 = (0.95, 80, 4, 1, "dev")
    dist = {f"{a}_s{s}": fire(v["sig"], e9) for (a, s), v in sorted(runs.items())}
    ctrl = {k: v for k, v in dist.items() if not k.startswith("A6_s")}
    # sensitivity of the E9 rule to each knob, on all ten A6 seeds and all controls
    sens = {}
    for name, vals, idx in (("alpha", ALPHAS, 0), ("warmup", WARM, 1), ("k_dev", KDEV, 2), ("persist", PERSIST, 3)):
        for v in vals:
            c = list(e9); c[idx] = v; c = tuple(c)
            t6 = [fire(runs[("A6", s)]["sig"], c) for s in seeds]
            tc = [fire(runs[k]["sig"], c) for k in runs if k[0] in ("A3", "A6_perm")]
            sens[f"{name}={v}"] = {"A6_fire": [t for t in t6], "A6_in_window": int(sum(t is not None and peaks[s] - 200 <= t <= peaks[s] for t, s in zip(t6, seeds))),
                                   "ctrl_fired": int(sum(t is not None for t in tc)), "ctrl_before400": int(sum(t is not None and t < 400 for t in tc)),
                                   "ctrl_first": min([t for t in tc if t is not None], default=None)}
    hold = [f for f in folds]
    out = {"note": "offline log replay; leave-one-seed-out; zero-based updates", "peaks": peaks, "folds": folds,
           "summary": {"adaptive_in_window": int(sum(f["in_window"] for f in hold)), "static_in_window": int(sum(f["static_in_window"] for f in hold)),
                       "adaptive_abs_err_from_peak_minus100": float(np.mean([abs(f["lead"] - 100) for f in hold if f["lead"] is not None])),
                       "static_abs_err_from_peak_minus100": float(np.mean([abs(f["static_lead"] - 100) for f in hold])),
                       "held_out_control_fired": int(sum(v is not None for f in hold for v in f["controls"].values())),
                       "held_out_control_before400": int(sum(v is not None and v < 400 for f in hold for v in f["controls"].values())),
                       "held_out_controls": int(sum(len(f["controls"]) for f in hold)),
                       "chosen_configs": sorted({json.dumps(f["cfg"]) for f in hold})},
           "e9_rule_distribution": dist, "e9_rule_controls_fired": int(sum(v is not None for v in ctrl.values())),
           "e9_rule_control_times": sorted(v for v in ctrl.values() if v is not None), "sensitivity": sens}
    write(RES / "t1_trigger_cv.json", out)
    print(json.dumps(out["summary"], indent=1))
    for f in folds:
        print(f["held_out"], f["cfg"], "peak", f["peak"], "trig", f["trigger"], "lead", f["lead"], "static", f["static_start"], f["controls"])
    print("E9 rule control firing times:", out["e9_rule_control_times"])
    for k, v in sens.items():
        print(k, "A6 in window", v["A6_in_window"], "ctrl fired", v["ctrl_fired"], "before400", v["ctrl_before400"], "first", v["ctrl_first"])


if __name__ == "__main__":
    main()
