"""Does the reward's bias inside the Base pool predict how the features drift after RL?  RETROSPECTIVE (written 2026-12-26,
all arms already trained; the centroid / PC / M3 drifts had been read before).  Rules fixed here before this script was run:
 * Rewards: M3 (R0), mean (R1), min (R2), z_AB (R3), Audiobox PC (RPC).  Five P3E arms, seeds 42-44, 20 val prompts, raw u200 - Base.
 * Features (8): m3 ce cu pc pq clap centroid_hz rolloff85_hz.  Unit = pooled within-prompt SD of the Base pool (50 prompts x 32).
 * Prediction rho[r,f] = within-prompt correlation of reward r and feature f in the Base pool (= drift per unit of selection
   intensity, first order).  No trained clip enters it.
 * MAIN statistic: Pearson r over the 40 cells after removing, per feature, the mean over rewards (common drift is not the claim).
   Null: all 120 relabelings of the five rewards (exact).  SECONDARY: the same without 'own' cells (features that enter the reward);
   spectral features only; uncentred cosine; leave-one-reward-out skill against 'the held-out reward drifts like the mean of the others'.
 * Interval: 4000 joint bootstraps (pool prompts, val prompts, seeds within reward).  EMA u200 = sensitivity.
python bias_drift.py DATA_DIR OUT_JSON"""
import csv, itertools, json, sys
from pathlib import Path
import numpy as np
D, OUT = Path(sys.argv[1]), Path(sys.argv[2])
F = ["m3", "ce", "cu", "pc", "pq", "clap", "centroid_hz", "rolloff85_hz"]
ARMS = ["R0", "R1", "R2", "R3", "RPC"]; SEEDS = [42, 43, 44]; NB, RNG = 4000, np.random.default_rng(20261226)
OWN = {"R0": ["m3"], "R1": ["m3", "ce", "pq"], "R2": ["m3", "ce", "pq"], "R3": ["ce", "pq"], "RPC": ["pc"]}
def read(p):
    with open(p, newline="", encoding="utf-8") as f: return list(csv.DictReader(f))
cal = json.loads((D / "P3_CAL/calibration.json").read_text())["stats"]
z = lambda x, k: (x - cal[k]["mean"]) / cal[k]["std"]
# ---- Base pool
rows = [r for r in read(D / "X06_bonpool/per_clip.csv") if r["model"] == "base"]
ab = {(r["prompt_id"], int(r["k"])): r for r in read(D / "out/c6/ab_pool.csv")}
pids = sorted({r["prompt_id"] for r in rows}); assert len(pids) == 50 and len(rows) == 1600 and len(ab) == 1600
P = {f: np.full((50, 32), np.nan) for f in F}
for r in rows:
    i, k = pids.index(r["prompt_id"]), int(r["k"]); a = ab[(r["prompt_id"], k)]
    for f in F: P[f][i, k] = float(a[f]) if f in ("ce", "cu", "pc", "pq") else float(r[f])
assert all(np.isfinite(P[f]).all() for f in F)
def rewards(X):
    zm = z(X["m3"], "m3"); zab = z((z(X["ce"], "ce") + z(X["pq"], "pq")) / 2, "ab_raw")
    return {"R0": zm, "R1": (zm + zab) / 2, "R2": np.minimum(zm, zab), "R3": zab, "RPC": X["pc"]}
RW = rewards(P)
CAND = {"CE": P["ce"], "CU": P["cu"], "PQ": P["pq"], "CLAP": P["clap"], "-PC": -P["pc"], "-M3": -P["m3"], "-CU": -P["cu"]}
cw = lambda x: x - x.mean(1, keepdims=True)
def comp(a, b): return (cw(a) * cw(b)).sum(1)                      # per-prompt cross products
Sff = np.array([comp(P[f], P[f]) for f in F])                      # [F, 50]
def parts(R): return np.array([[comp(x, P[f]) for f in F] for x in R.values()]), np.array([comp(x, x) for x in R.values()])
Srf, Srr = parts(RW); Crf, Crr = parts(CAND)
def rho(srf, srr, w): return (srf @ w) / np.sqrt((srr @ w)[:, None] * (Sff @ w)[None])
w1 = np.ones(50); sd = np.sqrt(Sff.sum(1) / (50 * 31)); RHO = rho(Srf, Srr, w1)
# ---- observed drift [arm, seed, prompt, feature] in pool within-prompt SD
def load(kind):
    X = np.full((5, 3, 20, 8), np.nan); vp = None
    for i, a in enumerate(ARMS):
        for j, s in enumerate(SEEDS):
            d = D / f"P3E_CK_{a}_s{s}_S5"
            b = {r["prompt_id"]: r for r in read(d / "base/per_clip_p3.csv")}; t = {r["prompt_id"]: r for r in read(d / kind / "per_clip_p3.csv")}
            vp = vp or sorted(b); assert sorted(b) == sorted(t) == vp and len(vp) == 20
            assert all(b[p]["seed"] == t[p]["seed"] for p in vp)
            X[i, j] = [[(float(t[p][f]) - float(b[p][f])) for f in F] for p in vp]
    assert np.isfinite(X).all(); return X / sd
own = np.array([[f in OWN[a] for f in F] for a in ARMS]); spec = np.array([f in ("centroid_hz", "rolloff85_hz") for f in F])
def cc(x, y, m=None):
    """column-centred Pearson through 0 (columns centred over the rewards kept in the mask)"""
    m = np.ones_like(x, bool) if m is None else m
    n = m.sum(0); keep = n >= 2; g = lambda v: np.where(m, v - np.where(m, v, 0).sum(0) / np.maximum(n, 1), 0)[:, keep]
    a, b = g(x), g(y); return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))
def stats(R, O):
    return {"main_centred_r": cc(R, O), "centred_r_without_own": cc(R, O, ~own), "centred_r_spectral": cc(R[:, spec], O[:, spec]),
            "uncentred_cosine": float((R * O).sum() / np.sqrt((R * R).sum() * (O * O).sum()))}
def loo(R, O):
    e1 = e0 = 0.0; det = {}
    for i in range(5):
        o = [k for k in range(5) if k != i]; Rm, Om = R[o].mean(0), O[o].mean(0); a, b = R[o] - Rm, O[o] - Om
        k = float((a * b).sum() / (a * a).sum()); pred = Om + k * (R[i] - Rm); s1, s0 = ((O[i] - pred) ** 2).sum(), ((O[i] - Om) ** 2).sum()
        e1 += s1; e0 += s0; det[ARMS[i]] = {"kappa": round(k, 3), "sse_bias": round(float(s1), 4), "sse_mean": round(float(s0), 4)}
    return {"skill": 1 - e1 / e0, "per_reward": det}
res = {"features": F, "rewards": ARMS, "within_prompt_sd": dict(zip(F, sd.round(5).tolist())), "rho_base": RHO.round(3).tolist()}
q = lambda v: [round(float(np.quantile(v, x)), 3) for x in (.025, .975)]
for kind in ("raw_u200", "ema_u200"):
    X = load(kind); O = X.mean((1, 2)); st = stats(RHO, O); L = loo(RHO, O)
    perm = [stats(RHO[list(p)], O) if not np.any(own[list(p)] != own) else {**stats(RHO[list(p)], O)} for p in itertools.permutations(range(5))]
    pl = [loo(RHO[list(p)], O)["skill"] for p in itertools.permutations(range(5))]
    pv = {k: sum(x[k] >= st[k] - 1e-12 for x in perm) / 120 for k in st}; pv["loo_skill"] = sum(x >= L["skill"] - 1e-12 for x in pl) / 120
    bs = {k: [] for k in st}; bs["loo_skill"] = []
    for _ in range(NB):
        w = np.bincount(RNG.integers(0, 50, 50), minlength=50).astype(float); vi = RNG.integers(0, 20, 20)
        Ob = np.stack([X[i][RNG.integers(0, 3, 3)][:, vi].mean((0, 1)) for i in range(5)]); Rb = rho(Srf, Srr, w)
        for k, v in stats(Rb, Ob).items(): bs[k].append(v)
        bs["loo_skill"].append(loo(Rb, Ob)["skill"])
    res[kind] = {"drift_sd_units": O.round(3).tolist(), "common_drift": O.mean(0).round(3).tolist(), "drift_by_seed": X.mean(2).round(3).tolist(),
                 "stats": {k: {"value": round(v, 3), "ci95": q(bs[k]), "perm_p": round(pv[k], 4)} for k, v in {**st, "loo_skill": L["skill"]}.items()}, "loo": L["per_reward"]}
CR = rho(Crf, Crr, w1); cb = np.array([rho(Crf, Crr, np.bincount(RNG.integers(0, 50, 50), minlength=50).astype(float)) for _ in range(1000)])
res["candidates"] = {n: {f: [round(float(CR[i, j]), 3)] + q(cb[:, i, j]) for j, f in enumerate(F)} for i, n in enumerate(CAND)}
OUT.write_text(json.dumps(res, indent=1)); pr = lambda M: "\n".join("%-5s" % a + " ".join("%+6.2f" % v for v in r) for a, r in zip(ARMS, M))
print("      " + " ".join("%6s" % f[:6] for f in F)); print("rho (Base pool)\n" + pr(RHO))
for kind in ("raw_u200", "ema_u200"):
    r = res[kind]; print(f"\n{kind}: drift in within-prompt SD\n" + pr(r["drift_sd_units"])); print("mean " + " ".join("%+6.2f" % v for v in r["common_drift"]))
    for k, v in r["stats"].items(): print("  %-24s %+.3f %s perm p=%.4f" % (k, v["value"], v["ci95"], v["perm_p"]))
    print("  loo", r["loo"])
print("\ncandidates rho:"); [print("%-5s" % n + " ".join("%+6.2f" % v[f][0] for f in F)) for n, v in res["candidates"].items()]
