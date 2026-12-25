"""E3 power simulation (CPU, local, before any PC-arm data exist).  python e3_power.py controls.csv OUT_JSON
Noise is resampled from the existing control arms (per-prompt deltas, val20, 3 seeds); effects are assumed."""
import csv, json, sys
from collections import defaultdict
import numpy as np
SEEDS = (42, 43, 44); NB, NSIM = 2000, 2000; rng = np.random.default_rng(20261225)
rows = list(csv.DictReader(open(sys.argv[1], newline="")))
T = defaultdict(dict)
for r in rows:
    T[(r["arm"], int(r["train_seed"]), r["stage"], r["set"])][r["prompt_id"]] = r
pids = sorted(T[("R0", 42, "S5", "base")]); assert len(pids) == 20 and all(sorted(v) == pids for v in T.values())
def delta(arm, col, st="raw_u200", stage="S5"):
    return np.array([[float(T[(arm, s, stage, st)][p][col]) - float(T[(arm, s, stage, "base")][p][col]) for p in pids] for s in SEEDS])
W = np.zeros((NB, 20)); np.add.at(W, (np.repeat(np.arange(NB), 20), rng.integers(0, 20, (NB, 20)).ravel()), 1 / 20)
def ci(x):                       # x [..., 20] -> lower, upper of the prompt bootstrap
    b = x @ W.T; return np.quantile(b, .025, axis=-1), np.quantile(b, .975, axis=-1)
out = {"arms": {}, "base_identical": {}}
for c in ("pc", "centroid_hz", "rolloff85_hz"):
    a = np.array([[float(T[("R0", s, "S5", "base")][p][c]) for p in pids] for s in SEEDS])
    for arm in ("R0", "R1", "R2", "R3"):
        b = np.array([[float(T[(arm, s, "S5", "base")][p][c]) for p in pids] for s in SEEDS])
        out["base_identical"][f"{arm}_{c}_maxabs_vs_R0_s42"] = float(np.abs(b - a[0]).max())
D = {}
for arm in ("R0", "R1", "R2", "R3"):
    o = {}
    for c in ("pc", "m3", "centroid_hz", "rolloff85_hz"):
        d = delta(arm, c); D[arm, c] = d; l, u = ci(d.mean(0))
        o[c] = dict(mean=round(float(d.mean()), 3), ci=[round(float(l), 3), round(float(u), 3)], per_seed=d.mean(1).round(3).tolist(),
                    sd_prompt_of_seedmean=round(float(d.mean(0).std(ddof=1)), 3), sd_seedmean=round(float(d.mean(1).std(ddof=1)), 3))
    for c in ("pc", "centroid_hz"):
        d = (D[arm, c] - D["R0", c]).mean(0); l, u = ci(d); o[c + "_minus_R0"] = [round(float(v), 3) for v in (d.mean(), l, u)]
    out["arms"][arm] = o
# simulation: new arm = effect + seed-level shift + prompt residuals drawn jointly (pc, centroid) from arm R3 or R1; paired R0 kept real, prompts resampled
def sim(src, gain, cent, seed_sd=True):
    q = rng.integers(0, 20, (NSIM, 20))
    r = {c: D[src, c] - D[src, c].mean() if seed_sd else D[src, c] - D[src, c].mean(1, keepdims=True) for c in ("pc", "centroid_hz")}
    # seed shifts: redraw the seed-mean component as a normal with the pooled sd over the 4 arms
    sd = {c: np.sqrt(np.mean([D[a, c].mean(1).var(ddof=1) for a in ("R0", "R1", "R2", "R3")])) for c in r}
    x = {}
    for c in r:
        base = (D[src, c] - D[src, c].mean(1, keepdims=True)).mean(0)[q]
        shift = rng.normal(0, sd[c] / np.sqrt(3), (NSIM, 1)) if seed_sd else 0
        x[c] = base + shift
    r0 = D["R0", "pc"].mean(0)[q]
    pc = r0.mean() + gain + x["pc"]; ce = cent + x["centroid_hz"]
    lc, uc = ci(ce); lg, _ = ci(pc - r0)
    ok = lg > 0; br = lc > 0; dk = (uc < 0) & ok; un = (lc <= 0) & (uc >= 0) & ok
    return dict(BRIGHTENS=float(br.mean()), DARKENS=float(dk.mean()), UNCLEAR=float(un.mean()), UNTESTABLE=float((~br & ~ok).mean()),
                gain_ok=float(ok.mean()), half_centroid=float(np.median(uc - lc) / 2))
out["seed_sd"] = {c: float(np.sqrt(np.mean([D[a, c].mean(1).var(ddof=1) for a in ("R0", "R1", "R2", "R3")]))) for c in ("pc", "centroid_hz")}
out["sim"] = {}
for src in ("R3", "R1", "R0"):
    for sdf in (True, False):
        for g in (0.0, 0.1, 0.2, 0.3):
            for ce in (-169, -85, -40, 0, 40, 75, 120, 160):
                out["sim"][f"{src}|seed={int(sdf)}|gain={g}|cent={ce}"] = sim(src, g, ce, sdf)
json.dump(out, open(sys.argv[2], "w"), indent=1)
print(json.dumps(out["base_identical"])); print(json.dumps(out["seed_sd"]))
for a, o in out["arms"].items(): print(a, json.dumps(o))
for src in ("R3", "R1", "R0"):
    for sdf in (1, 0):
        for ce in (-169, -85, -40, 0, 40, 75, 120, 160):
            s = [out["sim"][f"{src}|seed={sdf}|gain={g}|cent={ce}"] for g in (0.0, 0.1, 0.2, 0.3)]
            print(src, sdf, "cent%+5d" % ce, "BR %.2f" % s[0]["BRIGHTENS"], "half %.0f" % s[0]["half_centroid"], "| DK by gain", *("%.2f" % v["DARKENS"] for v in s), "| gain_ok", *("%.2f" % v["gain_ok"] for v in s))
