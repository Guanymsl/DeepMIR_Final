"""Independent re-implementation (NumPy/SciPy, run locally, not on A12) of the headline point estimates, to cross-check
the pure-Python A12 code. Uses torch-free re-derivation of tnft/credit.py double_centered. usage: python crosscheck_numpy.py DATA_JSON"""
import json
import sys

import numpy as np
from scipy.stats import kendalltau, spearmanr

d = json.load(open(sys.argv[1], encoding="utf-8"))
clips = [c for c in d["clips"] if not c["replicate"]]
prompts = sorted({c["prompt"] for c in clips})
fams = {}
for c in clips:
    fams.setdefault(c["family"], {}).setdefault(c["arm"], {})[c["prompt"]] = c
A6T = {"A6", "PDA6", "DMA6", "A6hi"}


def X(fam, arms, key):
    if key == "r":
        return np.array([[fams[fam][a][p]["r"] for a in arms] for p in prompts])   # [P, A, 30]
    return np.array([[fams[fam][a][p][key] for a in arms] for p in prompts])


out = {}
# S1-C1: pooled non-A6 tau(body24, PQ) - tau(mean, PQ)
taus = {"mean": [], "body24": []}
for fam in ("F46", "F42"):
    arms = sorted(a for a in fams[fam] if a not in A6T)
    r, pq = X(fam, arms, "r"), X(fam, arms, "PQ")
    for name, est in (("mean", r.mean(-1)), ("body24", r[..., :24].mean(-1))):
        taus[name].append([kendalltau(est[i], pq[i]).statistic for i in range(len(prompts))])
tm = np.nanmean(np.array(taus["mean"]), 0).mean()
tb = np.nanmean(np.array(taus["body24"]), 0).mean()
out["S1C1_tau_mean"], out["S1C1_tau_body24"], out["S1C1_diff"] = tm, tb, tb - tm
# S1 hack gap seed mean for mean / body24
H = {"mean": [], "body24": []}
for fam in ("F42", "F43", "F44", "F46"):
    r, pq = X(fam, ["A3", "A6"], "r"), X(fam, ["A3", "A6"], "PQ")
    def delta(v):
        return (v[:, 1] - v[:, 0]).mean() / np.sqrt((v[:, 0].var(ddof=1) + v[:, 1].var(ddof=1)) / 2)
    for name, est in (("mean", r.mean(-1)), ("body24", r[..., :24].mean(-1))):
        H[name].append(delta(est) - delta(pq))
out["H_seedmean_mean"], out["H_seedmean_body24"] = np.mean(H["mean"]), np.mean(H["body24"])


# S2: A6 double-centred vs PB (time-centred r - b), pooled F46+F42
def dc(r):  # r [G, 30]
    R = r.mean(1)
    dd = R.std() + 1e-4
    L = (r - R[:, None]) / dd
    L = L - L.mean(0, keepdims=True)
    return L - L.mean(1, keepdims=True), dd


tail = {"A6": [0, 0], "PB": [0, 0]}
mt = {"A6": [], "PB": []}
fade = []
body = {"A6": [], "PB": []}
for fam in ("F46", "F42"):
    arms = sorted(fams[fam])
    r, l1 = X(fam, arms, "r"), X(fam, arms, "last1_rel_db")
    a0 = X(fam, ["A0"], "r")[:, 0, :]     # [P, 30]
    for i in range(len(prompts)):
        b = np.delete(a0, i, axis=0).mean(0)
        L6, dd = dc(r[i])
        x = r[i] - b
        LP = (x - x.mean(1, keepdims=True)) / dd
        for k, L in (("A6", L6), ("PB", LP)):
            tail[k][0] += (L[:, 24:] ** 2).sum()
            tail[k][1] += (L ** 2).sum()
            mt[k] += list(L[:, 24:].mean(1))
            body[k] += list(L[:, :24].ravel())
        fade += list(l1[i])
for k in ("A6", "PB"):
    out[f"S2_tailmass_{k}"] = tail[k][0] / tail[k][1]
    out[f"S2_rho_{k}"] = spearmanr(mt[k], fade).statistic
out["S2_bodyret_PB"] = np.corrcoef(body["PB"], body["A6"])[0, 1]
print(json.dumps({k: float(v) for k, v in out.items()}, indent=1))
