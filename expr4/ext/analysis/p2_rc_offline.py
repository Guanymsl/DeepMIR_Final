"""Offline validation O1-O3 of the pre-registered M3 spectral-support correction (PHASE2_W25I_PREREG.md). CPU only."""
import csv, json, math, sys
from collections import defaultdict
import numpy as np
LO, HI, KAPPA = 9.7243, 12.7784, 1.0
root = sys.argv[1]
def phi(r):
    v = r.get("rolloff85_hz", "")
    return math.log2(float(v) + 1) if v not in ("", "nan", None) else float("nan")
def pen(p): return 0.0 if math.isnan(p) else KAPPA * (max(0.0, LO - p) + max(0.0, p - HI))  # NaN (silent): no penalty, as pre-registered
def load(fn, model=None):
    R = [r for r in csv.DictReader(open(f"{root}/{fn}", encoding="utf-8"))]
    R = [r for r in R if (model is None or r["model"] == model) and r.get("steps", "50") in ("50", "") and r.get("cfg_scale", "1") in ("1", "1.0", "")]
    return {r["prompt_id"]: r for r in R if r.get("k", "0") == "0"} if model is not None or "k" in R[0] else R
res = {}
base = load("X01_cfg_1v7/per_clip.csv", "base")
res["O1a_base_zero_penalty_share"] = float(np.mean([pen(phi(r)) == 0 for r in base.values()]))
# O1b: X06 Base pool, within-prompt Spearman(r', M3)
X = [r for r in csv.DictReader(open(f"{root}/X06_bonpool/per_clip.csv", encoding="utf-8")) if r["model"] == "base"]
by = defaultdict(list)
for r in X: by[r["prompt_id"]].append(r)
def spearman(a, b):
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b)); return float(np.corrcoef(ra, rb)[0, 1])
rhos = []
for pid, L in by.items():
    m = np.array([float(r["m3"]) for r in L]); rc = np.array([float(r["m3"]) - pen(phi(r)) for r in L])
    rhos.append(spearman(rc, m) if np.ptp(rc) > 0 else 1.0)
res["O1b_x06_base_mean_spearman"] = float(np.mean(rhos)); res["O1b_x06_base_min_spearman"] = float(np.min(rhos))
res["X06_penalty_share"] = {m: float(np.mean([pen(phi(r)) > 0 for r in csv.DictReader(open(f"{root}/X06_bonpool/per_clip.csv", encoding="utf-8")) if r["model"] == m])) for m in ("base", "ddpo_u200", "nft_u200")}
# O2: degradation sensitivity on D100, paired against Base
rng = np.random.default_rng(42)
ids = sorted(base); draws = rng.integers(len(ids), size=(4000, len(ids)))
arms = {"formal_nft_u200": ("X01_cfg_1v7/per_clip.csv", "nft_u200"), "R03": ("X09_rep_evd/per_clip.csv", "rep:R03_nft_rep5090:nft_u200"),
        "m1686_weak": ("P2_Q4_modern_base_s42/run/evd/per_clip.csv", "ext:P2_Q4_modern_base_s42:r200"),
        "m1694_c1": ("P2_Q4_modern_highstrong_s42/run/evd/per_clip.csv", None), "ddpo_formal": ("X01_cfg_1v7/per_clip.csv", "ddpo_u200")}
for name, (fn, model) in arms.items():
    A = load(fn, model) if model else {r["prompt_id"]: r for r in csv.DictReader(open(f"{root}/{fn}", encoding="utf-8"))}
    assert sorted(A) == ids, name
    dm = np.array([float(A[p]["m3"]) - float(base[p]["m3"]) for p in ids])
    dr = np.array([(float(A[p]["m3"]) - pen(phi(A[p]))) - (float(base[p]["m3"]) - pen(phi(base[p]))) for p in ids])
    ci = lambda v: [float(x) for x in np.quantile(v[draws].mean(axis=1), [.025, .975])]
    res[name] = {"penalty_share": float(np.mean([pen(phi(A[p])) > 0 for p in ids])), "mean_penalty": float(np.mean([pen(phi(A[p])) for p in ids])),
                 "dM3": [float(dm.mean())] + ci(dm), "dRC": [float(dr.mean())] + ci(dr)}
o2 = all(res[a]["penalty_share"] >= .5 and res[a]["dRC"][0] < res[a]["dM3"][0] and res[a]["dRC"][2] < 0 for a in ("formal_nft_u200", "R03", "m1686_weak"))
res["verdict"] = {"O1": res["O1a_base_zero_penalty_share"] >= .85 and res["O1b_x06_base_mean_spearman"] >= .95, "O2": o2, "O3": res["m1694_c1"]["penalty_share"] <= .25}
res["verdict"]["PASS"] = all(res["verdict"].values())
# descriptive: X05 dose series under r' (base vs ref sources) and 68-prompt lp4k_loudness interaction
P = list(csv.DictReader(open(f"{root}/X05_m3probe/per_clip.csv", encoding="utf-8")))
dose = defaultdict(list)
for r in P: dose[r["model"]].append((float(r["m3"]), float(r["m3"]) - pen(phi(r))))
res["desc_x05_dose"] = {k: [round(float(np.mean([a for a, _ in v])), 3), round(float(np.mean([b for _, b in v])), 3)] for k, v in sorted(dose.items()) if k.split(":")[1] in ("identity", "lp8000", "lp6000", "lp4000", "lp2000", "lp1000", "lp500")}
Q = list(csv.DictReader(open(f"{root}/P2_X05_matched_replication/per_clip.csv", encoding="utf-8")))
v = {(r["model"], r["prompt_id"]): r for r in Q}
pids = sorted({p for (_, p) in v})
def eff(src, f):
    return np.array([f(v[(f"{src}:lp4k_loudness", p)]) - f(v[(f"{src}:identity", p)]) for p in pids])
out = {}
for lab, f in (("m3", lambda r: float(r["m3"])), ("rc", lambda r: float(r["m3"]) - pen(phi(r)))):
    inter = eff("base", f) - eff("ref", f); d2 = np.random.default_rng(42).integers(len(pids), size=(4000, len(pids)))
    out[lab] = [float(inter.mean())] + [float(x) for x in np.quantile(inter[d2].mean(axis=1), [.025, .975])]
res["desc_lp4k_loudness_interaction_68"] = out
json.dump(res, open(sys.argv[2], "w", encoding="utf-8"), indent=1)
print(json.dumps(res["verdict"]), json.dumps({k: res[k] for k in ("O1a_base_zero_penalty_share", "O1b_x06_base_mean_spearman", "O1b_x06_base_min_spearman", "X06_penalty_share")}))
for a in arms: print(a, json.dumps(res[a]))
print("dose", json.dumps(res["desc_x05_dose"])); print("lp4k_loud_68", json.dumps(out))
