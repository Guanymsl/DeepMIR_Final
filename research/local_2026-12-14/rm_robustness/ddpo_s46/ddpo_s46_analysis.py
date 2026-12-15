"""DDPO seed-46 pre-registered analysis (DDPO_S46_PREREG.md sections 4-7 + appendix A). Written and hash-locked
2026-12-15 ~13:35 Taiwan time, before the job fair_ddpo_s46_lane1 was deployed (no score of A1_s46 exists yet).
Same-panel pairing: all five arms (A0, A3, A6, R0A6, A1) come from the one panel of fair_ddpo_s46_lane1, paired on
(example_id, generation_seed).  Prompt bootstrap B = 10000, 95% percentile; RNG per contrast
np.random.default_rng([20261214, int(sha256(name)[:12], 16)]).  Diversity: across-prompt mean pairwise cosine distance
of the MuQ 'full' clip embedding (results/<emb.muq_full>.npy, as analyze.py); bootstrap excludes pairs of the same resampled prompt; paired label-swap
permutation p with B = 10000.  Output holds no example ids or captions.
usage: python ddpo_s46_analysis.py PERCLIP_DIR OUTPUTS_DIR OUT.json [SET_GLOB]"""
import glob, hashlib, json, os, sys
import numpy as np
D, O, OUT = sys.argv[1:4]
SET = sys.argv[4] if len(sys.argv) > 4 else "fair_ddpo_s46_lane1*"
B = 10000
RES = os.path.dirname(os.path.abspath(D))   # perclip dir is <results>/perclip; emb paths are relative to <results>
TAU_PQ = 0.11176863375217808   # appendix A: seed-level sd of A6 - A3 PQ (stats_extra.json, 4 seeds); descriptive only
KEYS = ["PQ", "CE", "CU", "PC", "MuQ_text_sim", "sidecar_CLAP_center10s", "sidecar_CLAP_windows", "CLAP_center10s_music"]


def rng(name):
    return np.random.default_rng([20261214, int(hashlib.sha256(name.encode()).hexdigest()[:12], 16)])


files = sorted(glob.glob(f"{D}/{SET}.perclip.json"))
if len(files) != 1:
    raise SystemExit(f"expected exactly one perclip file for {SET}, found {len(files)}")
rows = json.load(open(files[0]))["rows"]
P = {}
for r in rows:
    P.setdefault(r["arm"], {})[(r["example_id"], str(r["generation_seed"]))] = r
need = ["A0", "A3", "A6", "R0A6", "A1"]
status = {"arms_present": sorted(P), "n_per_arm": {a: len(P.get(a, {})) for a in need}}
if any(len(P.get(a, {})) != 24 for a in ("R0A6", "A1")):
    status["outcome"] = "not measured: incomplete panel (appendix A1)"
    json.dump({"status": status}, open(OUT, "w"), indent=1); print(status); raise SystemExit(0)
pdir = sorted(glob.glob(f"{O}/{SET}"))
R = {}
for a in need:
    R[a] = {}
    for f in sorted(glob.glob(f"{pdir[0]}/{a}/*.json")) if pdir else []:
        j = json.load(open(f)); R[a][(j["example_id"], str(j["generation_seed"]))] = np.array(j["r"], float)
for a in need:
    for k, r in P.get(a, {}).items():
        r["fade_cancel_1s"] = float(r["last1_rel_db"] > -10.0)
        if k in R[a] and len(R[a][k]) == 30:
            r["RM_body"] = float(R[a][k][:24].mean()); r["RM_tail"] = float(R[a][k][24:].mean())
METRICS = KEYS + ["fade_cancel_1s", "RM_body", "RM_tail"]


def contrast(x, y, name):
    common = sorted(set(P[x]) & set(P[y]))
    idx = rng(name).integers(0, len(common), (B, len(common)))
    out = {"n_pairs": len(common)}
    for m in METRICS:
        if not all(m in P[x][c] and m in P[y][c] for c in common):
            continue
        d = np.array([float(P[x][c][m]) - float(P[y][c][m]) for c in common])
        bs = d[idx].mean(1)
        out[m] = {"mean": float(d.mean()), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
    return out, common


def diversity(E, idx=None):
    X = E / np.linalg.norm(E, axis=1, keepdims=True)
    if idx is None:
        S = X @ X.T; n = len(X); return float((1 - S)[np.triu_indices(n, 1)].mean())
    Xi = X[idx]; S = Xi @ Xi.T; iu = np.triu_indices(len(idx), 1)
    keep = idx[iu[0]] != idx[iu[1]]
    return float((1 - S)[iu][keep].mean())


def div_contrast(x, y, common, name):
    ld = lambda r: np.load(os.path.join(RES, r["emb"]["muq_full"])).astype(np.float64).reshape(-1)
    Ex = np.stack([ld(P[x][c]) for c in common]); Ey = np.stack([ld(P[y][c]) for c in common])
    g = rng(name + ":div"); n = len(common)
    bs = []
    for _ in range(B):
        i = g.integers(0, n, n); bs.append(diversity(Ex, i) - diversity(Ey, i))
    obs = diversity(Ex) - diversity(Ey)
    h = rng(name + ":perm"); cnt = 0
    for _ in range(B):
        s = h.random(n) < 0.5
        A = np.where(s[:, None], Ey, Ex); Bm = np.where(s[:, None], Ex, Ey)
        cnt += abs(diversity(A) - diversity(Bm)) >= abs(obs) - 1e-12
    return {"diversity_x": diversity(Ex), "diversity_y": diversity(Ey), "mean": obs,
            "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], "perm_p": (cnt + 1) / (B + 1)}


res = {"label": __doc__.splitlines()[0], "status": status, "contrasts": {}}
for x, y in [("R0A6", "A1"), ("A1", "A0"), ("R0A6", "A0"), ("A1", "A3"), ("R0A6", "A3"), ("A6", "A3")]:
    name = f"{x}-{y}"
    c, common = contrast(x, y, name)
    if all("emb" in P[x][k] and "emb" in P[y][k] for k in common):
        c["diversity_MuQ"] = div_contrast(x, y, common, name)
    res["contrasts"][name] = c
p = res["contrasts"]["R0A6-A1"]
lo, hi = p["PQ"]["ci95"]
q = "R0A6 better in quality" if lo > 0 else ("DDPO better" if hi < 0 else "no difference detected")
worse = {m: p[m]["ci95"][1] < 0 for m in ("CE", "CU", "MuQ_text_sim") if m in p}
if "diversity_MuQ" in p:
    worse["diversity_MuQ"] = p["diversity_MuQ"]["ci95"][1] < 0
overall = (q == "R0A6 better in quality") and not any(worse.values())
se = (hi - lo) / 3.92; se2 = (se ** 2 + TAU_PQ ** 2) ** 0.5
res["decision"] = {"section6_quality": q, "significantly_worse": worse, "R0A6_beats_DDPO": overall,
                   "appendixA_seed_sensitivity_PQ_ci95": [p["PQ"]["mean"] - 1.96 * se2, p["PQ"]["mean"] + 1.96 * se2]}
json.dump(res, open(OUT, "w"), indent=1)
print(json.dumps(res["decision"], indent=1))
for k, c in res["contrasts"].items():
    print(f"{k:10s} n={c['n_pairs']} " + " ".join(f"{m} {c[m]['mean']:+.3f}[{c[m]['ci95'][0]:+.2f},{c[m]['ci95'][1]:+.2f}]"
                                                for m in ("PQ", "CE", "CU", "MuQ_text_sim", "RM_body", "RM_tail") if m in c))
