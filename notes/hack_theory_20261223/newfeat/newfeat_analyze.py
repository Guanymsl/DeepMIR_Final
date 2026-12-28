"""Rules: NEW_FEATURES_PREREG.md.  python newfeat_analyze.py OLD_DATA_DIR NEW_FEATURES.csv OUT.json
OLD_DATA_DIR holds the per-clip tables of bias_drift.py (rewards of the Base pool); NEW_FEATURES.csv keys: pool|prompt|k and run|arm|seed|weights|prompt."""
import csv, itertools, json, sys
from pathlib import Path
import numpy as np
from scipy import stats as ss
from features import F
D, NEW, OUT = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]); NB = int(sys.argv[4]) if len(sys.argv) > 4 else 4000
ARMS = ["R0", "R1", "R2", "R3", "RPC"]; SEEDS = [42, 43, 44]; KAPPA = {"raw_u200": .328, "ema_u200": .158}; RNG = np.random.default_rng(20261226)
read = lambda p: list(csv.DictReader(open(p, newline="", encoding="utf-8")))
V = {r["key"]: np.array([float(r[f]) for f in F]) for r in read(NEW)}; assert all(np.isfinite(v).all() for v in V.values())
cal = json.loads((D / "P3_CAL/calibration.json").read_text())["stats"]; z = lambda x, k: (x - cal[k]["mean"]) / cal[k]["std"]
rows = {(r["prompt_id"], int(r["k"])): r for r in read(D / "X06_bonpool/per_clip.csv") if r["model"] == "base"}; ab = {(r["prompt_id"], int(r["k"])): r for r in read(D / "out/c6/ab_pool.csv")}
pids = sorted({p for p, _ in rows}); assert len(pids) == 50 and len(rows) == len(ab) == 1600
g = lambda t, c: np.array([[float(t[p, k][c]) for k in range(32)] for p in pids])
zm, zab = z(g(rows, "m3"), "m3"), z((z(g(ab, "ce"), "ce") + z(g(ab, "pq"), "pq")) / 2, "ab_raw")
RW = np.array([zm, (zm + zab) / 2, np.minimum(zm, zab), zab, g(ab, "pc")]); P = np.array([[V[f"pool|{p}|{k}"] for k in range(32)] for p in pids]).transpose(2, 0, 1)
cw = lambda x: x - x.mean(-1, keepdims=True); R_, P_ = cw(RW), cw(P)
Srf, Srr, Sff = np.einsum("rpk,fpk->rfp", R_, P_), (R_ ** 2).sum(-1), (P_ ** 2).sum(-1)
rho = lambda w: (Srf @ w) / np.sqrt((Srr @ w)[:, None] * (Sff @ w)[None]); RHO = rho(np.ones(50)); sd = np.sqrt(Sff.sum(1) / (50 * 31))
vp = sorted({k.split("|")[4] for k in V if k.startswith("run|")}); assert len(vp) == 20
def load(kind): return np.array([[[V[f"run|{a}|{s}|{kind}|{p}"] - V[f"run|{a}|{s}|base|{p}"] for p in vp] for s in SEEDS] for a in ARMS]) / sd
nonspec = np.array([f not in ("flatness", "low_db") for f in F])
def centred(R, O, m): a, b = (x[:, m] - x[:, m].mean(0) for x in (R, O)); return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))
def skill(R, O, k, m): return float(1 - ((O - k * R)[:, m] ** 2).sum() / (O[:, m] ** 2).sum())
al = np.ones(10, bool); q = lambda v: [round(float(np.quantile(v, x)), 3) for x in (.025, .975)]
def allst(R, O, k): return {"skill": skill(R, O, k, al), "skill_nonspectral": skill(R, O, k, nonspec), "centred_r": centred(R, O, al), "centred_r_nonspectral": centred(R, O, nonspec)}
res = {"features": F, "rewards": ARMS, "within_prompt_sd": dict(zip(F, sd.round(5).tolist())), "rho_base": RHO.round(3).tolist()}
for kind, k in KAPPA.items():
    X = load(kind); O = X.mean((1, 2)); st = allst(RHO, O, k); perm = [allst(RHO[list(p)], O, k) for p in itertools.permutations(range(5))]; bs = {n: [] for n in st}
    for _ in range(NB):
        w = np.bincount(RNG.integers(0, 50, 50), minlength=50).astype(float); vi = RNG.integers(0, 20, 20)
        for n, v in allst(rho(w), np.stack([X[i][RNG.integers(0, 3, 3)][:, vi].mean((0, 1)) for i in range(5)]), k).items(): bs[n].append(v)
    M = X.mean(2); m, se = M.mean(1), M.std(1, ddof=1) / np.sqrt(3); p = 2 * ss.t.sf(np.abs(m / se), 2); o = np.argsort(p.ravel()); adj = np.empty(50); adj[o] = np.minimum(1, np.maximum.accumulate(p.ravel()[o] * (50 - np.arange(50))))
    h = ss.t.ppf(.975, 2) * se
    res[kind] = {"kappa_fixed": k, "best_kappa_posthoc": float((RHO * O).sum() / (RHO ** 2).sum()), "drift_sd_units": O.round(3).tolist(), "lo": (m - h).round(3).tolist(), "hi": (m + h).round(3).tolist(), "holm_p": adj.reshape(5, 10).round(4).tolist(),
                 "stats": {n: {"value": round(v, 3), "ci95": q(bs[n]), "perm_p": round(sum(x[n] >= v - 1e-12 for x in perm) / 120, 4)} for n, v in st.items()}}
OUT.write_text(json.dumps(res, indent=1)); show = lambda A, B=None: [print("%-4s" % a + " ".join("%+7.2f%s" % (A[i][j], "*" if B is not None and B[i][j] else " ") for j in range(10))) for i, a in enumerate(ARMS)]
print("     " + " ".join("%-8s" % f[:8] for f in F)); print("rho"); show(RHO)
for kind in KAPPA:
    r = res[kind]; print(kind, "drift in SD (* = 95 % t interval over seeds excludes 0), Holm-clear:", int((np.array(r["holm_p"]) < .05).sum())); show(r["drift_sd_units"], (np.array(r["lo"]) > 0) | (np.array(r["hi"]) < 0))
    print("  best kappa (post hoc) %.3f" % r["best_kappa_posthoc"]); [print("  %-24s %+.3f %s p=%.4f" % (n, v["value"], v["ci95"], v["perm_p"])) for n, v in r["stats"].items()]
