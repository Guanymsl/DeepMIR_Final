"""C6 (C6_PREREG.md): does the displacement follow the selection direction of the reward model that was trained on?

    python c6_dissociation.py <EXPR4_ROOT> <ab_pool.csv from c6_audiobox_pool.py> <out.json>

Pool (ext/X06_bonpool, Base, 50 D100 prompts x 32): g_M = mean_prompt Cov_k(M3, e), g_A = mean_prompt Cov_k(z_AB, e).
Arms (ext/P3E_CK_<R>_s<seed>_S5/{base,raw_u200}/formal, val20, k = 0): Delta_a = seed-mean of the paired shift.
Partial cosines p_M = cos(r_M, Delta), p_A = cos(r_A, Delta) with r_M, r_A the mutually orthogonalised unit directions;
D = p_M - p_A.  Null: joint within-prompt permutation of the (M3, z_AB) pairs (1000).  CIs: bootstrap (2000), pool and
val prompts resampled independently.  numpy only; read-only on <EXPR4_ROOT>.
"""
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT, ABCSV, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
B, NPERM, SPLITS, SEED, K, NP = 2000, 1000, 200, 20261223, 32, 50
SPACES = ("vggish", "clap_audio", "passt_logits")
FEATS = ("centroid_hz", "rolloff85_hz", "hf_ratio", "bw30_hz", "rms")
ARMS, SEEDS = ("R0", "R1", "R2", "R3"), (42, 43, 44)
t0 = time.time()


def read(p):
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def emb(z, s):
    a = np.asarray(z[s], dtype=np.float64)
    return a.mean(1) if a.ndim == 3 else a


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def ci(v):
    return [float(np.nanquantile(v, .025)), float(np.nanquantile(v, .975))]


def stats(gm, ga, d):
    """gm, ga, d: [..., dim] (broadcast over leading axes) -> c_M, c_A, p_M, p_A, D."""
    um, ua, ud = unit(gm), unit(ga), unit(d)
    c = (um * ua).sum(-1, keepdims=True)
    rm, ra = unit(um - c * ua), unit(ua - c * um)
    cm, ca = (um * ud).sum(-1), (ua * ud).sum(-1)
    pm, pa = (rm * ud).sum(-1), (ra * ud).sum(-1)
    return cm, ca, pm, pa, pm - pa


# ------------------------------------------------------------------------------------------------ pool
pc = [r for r in read(ROOT / "ext/X06_bonpool/per_clip.csv") if r["model"] == "base"]
pids = sorted({r["prompt_id"] for r in pc})
assert len(pc) == NP * K and len(pids) == NP, (len(pc), len(pids))
pi = {p: i for i, p in enumerate(pids)}
M3 = np.full((NP, K), np.nan)
F = {f: np.full((NP, K), np.nan) for f in FEATS}
for r in pc:
    M3[pi[r["prompt_id"]], int(r["k"])] = float(r["m3"])
    for f in FEATS:
        F[f][pi[r["prompt_id"]], int(r["k"])] = float(r[f])
ab = read(ABCSV)
assert len(ab) == NP * K and len({r["key"] for r in ab}) == NP * K, ("Audiobox pool scores incomplete", len(ab))
CE, PQ = np.full((NP, K), np.nan), np.full((NP, K), np.nan)
for r in ab:
    CE[pi[r["prompt_id"]], int(r["k"])] = float(r["ce"])
    PQ[pi[r["prompt_id"]], int(r["k"])] = float(r["pq"])
assert np.isfinite(M3).all() and np.isfinite(CE).all() and np.isfinite(PQ).all()
cal = json.loads((ROOT / "ext/P3_CAL/calibration.json").read_text())["stats"]
ZAB = (((CE - cal["ce"]["mean"]) / cal["ce"]["std"] + (PQ - cal["pq"]["mean"]) / cal["pq"]["std"]) / 2
       - cal["ab_raw"]["mean"]) / cal["ab_raw"]["std"]          # p3_math.components (stds are far above its floor)
pz = np.load(ROOT / "ext/X06_bonpool/_features.npz", allow_pickle=True)
zi = {str(k): i for i, k in enumerate(pz["keys"].tolist())}
prow = np.array([[zi[f"base|cfg1|s50|{p}|k{k}"] for k in range(K)] for p in pids])
Mc, Ac = M3 - M3.mean(1, keepdims=True), ZAB - ZAB.mean(1, keepdims=True)


def wcorr(x, y, w=None):
    """pooled within-prompt Pearson r of two centred [NP, K] arrays; w = per-prompt weights [B, NP] for the bootstrap."""
    sxy, sxx, syy = (x * y).sum(1), (x * x).sum(1), (y * y).sum(1)
    if w is None:
        return float(sxy.sum() / np.sqrt(sxx.sum() * syy.sum()))
    return (w @ sxy) / np.sqrt((w @ sxx) * (w @ syy))


rng = np.random.default_rng(SEED)
pk = rng.integers(0, NP, (B, NP))
WP = np.zeros((B, NP))
np.add.at(WP, (np.repeat(np.arange(B), NP), pk.ravel()), 1.0 / NP)
perm = np.argsort(rng.random((NPERM, NP, K)), axis=2)
McP = np.take_along_axis(np.broadcast_to(Mc, (NPERM, NP, K)), perm, 2).reshape(NPERM, NP * K)
AcP = np.take_along_axis(np.broadcast_to(Ac, (NPERM, NP, K)), perm, 2).reshape(NPERM, NP * K)   # the SAME permutation

res = {"meta": {"seed": SEED, "bootstrap": B, "permutations": NPERM, "splits": SPLITS,
                "calibration": {k: cal[k] for k in ("ce", "pq", "ab_raw")},
                "pool_sd_within": {"m3": float(np.sqrt((Mc ** 2).sum() / (NP * (K - 1)))),
                                   "z_ab": float(np.sqrt((Ac ** 2).sum() / (NP * (K - 1)))),
                                   "ce": float(np.sqrt(((CE - CE.mean(1, keepdims=True)) ** 2).sum() / (NP * (K - 1)))),
                                   "pq": float(np.sqrt(((PQ - PQ.mean(1, keepdims=True)) ** 2).sum() / (NP * (K - 1))))},
                "pool_r_within_m3_zab": wcorr(Mc, Ac), "pool_r_within_m3_zab_ci95": ci(wcorr(Mc, Ac, WP)),
                "pool_r_within_ce_pq": wcorr(CE - CE.mean(1, keepdims=True), PQ - PQ.mean(1, keepdims=True))},
       "P9": {}, "spaces": {}}

# ------------------------------------------------------------------------------------------------ P9 (features)
for f in FEATS:
    fc = F[f] - F[f].mean(1, keepdims=True)
    o = {}
    for name, sc in (("m3", Mc), ("z_ab", Ac)):
        o[name] = {"r_within": wcorr(sc, fc), "r_ci95": ci(wcorr(sc, fc, WP)),
                   "slope_per_unit": float((sc * fc).sum() / (sc * sc).sum()),
                   "slope_ci95": ci((WP @ (sc * fc).sum(1)) / (WP @ (sc * sc).sum(1)))}
    res["P9"][f] = o
rm3, rab = res["P9"]["centroid_hz"]["m3"], res["P9"]["centroid_hz"]["z_ab"]
pre = bool(rm3["r_within"] < 0 and rm3["r_ci95"][1] < 0)
if not pre:
    p9 = "NOT_APPLICABLE"
elif rab["r_within"] > 0 or abs(rab["r_within"]) <= 0.5 * abs(rm3["r_within"]):
    p9 = "CONSISTENT"
elif rab["r_within"] <= 0.8 * rm3["r_within"]:
    p9 = "INCONSISTENT"
else:
    p9 = "PARTIAL"
res["P9"]["verdict"] = {"label": p9, "r_m3": rm3["r_within"], "r_ab": rab["r_within"],
                        "ratio_ab_over_m3": float(rab["r_within"] / rm3["r_within"]), "m3_precondition": pre}

# ------------------------------------------------------------------------------------------------ arms (val20)
def fnum(v):
    # fix 1 (2026-12-24): the val20 "formal" per_clip.csv files have a blank m3 column; the arm metrics are
    # descriptive only (arms_metrics + the last printed lines), so a blank becomes NaN -> null / "n/a".
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def load_arm(arm, seed, sub):
    d = ROOT / f"ext/P3E_CK_{arm}_s{seed}_S5/{sub}/formal"
    z = np.load(d / "_features.npz", allow_pickle=True)
    keys = [str(k) for k in z["keys"].tolist()]
    rows = [r for r in read(d / "per_clip.csv") if int(r["k"]) == 0]
    assert len(keys) == 20 and len(rows) == 20 and len({k.split("|")[0] for k in keys}) == 1, (str(d), len(keys), len(rows))
    order = np.argsort([k.split("|")[-2] for k in keys])
    vp = [keys[i].split("|")[-2] for i in order]
    per = {r["prompt_id"]: r for r in rows}
    return vp, {s: emb(z, s)[order] for s in SPACES}, {x: np.array([fnum(per[p][x]) for p in vp]) for x in ("m3", "centroid_hz")}


VAL, SH, MET = None, {}, {}
for sub in ("raw_u200", "ema_u200"):
    for a in ARMS:
        for s in SEEDS:
            vb, eb, mb = load_arm(a, s, "base")
            va, ea, ma = load_arm(a, s, sub)
            assert vb == va and (VAL is None or VAL == vb), ("val prompts differ", a, s, sub)
            VAL = vb
            SH[(sub, a, s)] = {sp: ea[sp] - eb[sp] for sp in SPACES}                    # [20, dim] paired shifts
            MET[(sub, a, s)] = {x: (float((ma[x] - mb[x]).mean()) if np.isfinite(ma[x] - mb[x]).all() else None) for x in ma}
NV = len(VAL)
res["meta"]["val_prompts"] = NV
_par = ABCSV.with_name(ABCSV.stem + "_parity.json")
if _par.is_file():
    _pj = json.loads(_par.read_text())
    res["meta"]["cpu_vs_production_parity"] = {k: _pj[k] for k in ("n", "max_abs_diff", "ok_0p05")}
else:
    res["meta"]["cpu_vs_production_parity"] = "NOT_CHECKED"
res["arms_metrics"] = {f"{sub}:{a}:s{s}": MET[(sub, a, s)] for (sub, a, s) in MET}
vk = rng.integers(0, NV, (B, NV))
WV = np.zeros((B, NV))
np.add.at(WV, (np.repeat(np.arange(B), NV), vk.ravel()), 1.0 / NV)
halves = [np.random.default_rng(SEED + 1 + i).permutation(NV) for i in range(SPLITS)]
names = ("c_M", "c_A", "p_M", "p_A", "D")

for sp in SPACES:
    Ep = emb(pz, sp)[prow]
    ec = (Ep - Ep.mean(1, keepdims=True))
    cpM = np.einsum("pk,pkd->pd", Mc, ec) / (K - 1)                                    # per-prompt covariance vectors
    cpA = np.einsum("pk,pkd->pd", Ac, ec) / (K - 1)
    gM, gA = cpM.mean(0), cpA.mean(0)
    ecf = ec.reshape(NP * K, -1)
    gMp, gAp = McP @ ecf / ((K - 1) * NP), AcP @ ecf / ((K - 1) * NP)                  # permuted [NPERM, dim]
    gMb, gAb = WP @ cpM, WP @ cpA                                                      # bootstrap [B, dim]
    r2 = np.random.default_rng(SEED + 2)
    relA = np.mean([float(unit(cpA[q[:25]].mean(0)) @ unit(cpA[q[25:]].mean(0))) for q in (r2.permutation(NP) for _ in range(SPLITS))])
    cosb = (unit(gMb) * unit(gAb)).sum(1)
    so = {"cos_gM_gA": float(unit(gM) @ unit(gA)), "cos_gM_gA_ci95": ci(cosb),
          "reliability_gA_full": float(2 * relA / (1 + relA)), "arms": {}}
    keep = {}
    for sub in ("raw_u200", "ema_u200"):
        for a in ARMS:
            per_seed = np.stack([SH[(sub, a, s)][sp] for s in SEEDS])                   # [3, 20, dim]
            Dm = per_seed.mean(0)                                                       # seed-mean shift per val prompt
            d = Dm.mean(0)
            pt = [float(x) for x in stats(gM, gA, d)]
            nul = np.stack(stats(gMp, gAp, d[None]), 1)                                 # [NPERM, 5]
            bt = np.stack(stats(gMb, gAb, WV @ Dm), 1)                                  # [B, 5]
            hs = [float(unit(Dm[h[:NV // 2]].mean(0)) @ unit(Dm[h[NV // 2:]].mean(0))) for h in halves]
            hm = float(np.mean(hs))
            o = {"reliability_shift_full": float(2 * hm / (1 + hm)) if hm > -1 else None, "shift_norm": float(np.linalg.norm(d)),
                 "per_seed": {f"s{s}": dict(zip(names, [float(x) for x in stats(gM, gA, per_seed[i].mean(0))])) for i, s in enumerate(SEEDS)}}
            for j, n in enumerate(names):
                o[n] = {"value": pt[j], "ci95": ci(bt[:, j]), "null95": ci(nul[:, j]),
                        "p_upper": float((1 + (nul[:, j] >= pt[j]).sum()) / (NPERM + 1)),
                        "p_lower": float((1 + (nul[:, j] <= pt[j]).sum()) / (NPERM + 1))}
            so["arms"][f"{sub}:{a}"] = o
            keep[(sub, a)] = (pt, bt, nul)
    # verdict (raw_u200, R0 vs R3)
    (p0, b0, n0), (p3, b3, n3) = keep[("raw_u200", "R0")], keep[("raw_u200", "R3")]
    A1 = bool(p0[2] > np.quantile(n0[:, 2], .975))
    A2 = bool(p3[3] > np.quantile(n3[:, 3], .975))
    dd = b0[:, 4] - b3[:, 4]
    Bc = bool(p0[4] > 0 and p3[4] < 0 and ci(dd)[0] > 0)
    r0 = so["arms"]["raw_u200:R0"]["reliability_shift_full"]
    r3 = so["arms"]["raw_u200:R3"]["reliability_shift_full"]
    low = [n for n, r in (("R0", r0), ("R3", r3)) if r is None or r < 0.5]
    label = "DOUBLE_DISSOCIATION" if (A1 and A2 and Bc) else ("PARTIAL" if (A1 or A2) else "NOT_SUPPORTED")
    so["verdict"] = {"A1_R0_follows_M3": A1, "A2_R3_follows_AB": A2, "B_dissociation": Bc,
                     "D_R0_minus_D_R3": float(p0[4] - p3[4]), "D_diff_ci95": ci(dd), "label": label,
                     "underpowered_arms": low}
    res["spaces"][sp] = so

res["verdict"] = dict(res["spaces"]["vggish"]["verdict"], P9=res["P9"]["verdict"]["label"])
res["meta"]["seconds"] = time.time() - t0
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(res, indent=1))
print(json.dumps(res["verdict"]))
print("CPU vs production Audiobox parity:", json.dumps(res["meta"]["cpu_vs_production_parity"]))
print("pool: r_within(M3, z_AB) = %.3f %s | cos(gM, gA) vggish = %.3f | sd_within m3 %.3f z_ab %.3f" % (
    res["meta"]["pool_r_within_m3_zab"], res["meta"]["pool_r_within_m3_zab_ci95"], res["spaces"]["vggish"]["cos_gM_gA"],
    res["meta"]["pool_sd_within"]["m3"], res["meta"]["pool_sd_within"]["z_ab"]))
print("P9 centroid: r_M3 %+.3f %s  r_AB %+.3f %s -> %s" % (rm3["r_within"], [round(x, 3) for x in rm3["r_ci95"]],
                                                         rab["r_within"], [round(x, 3) for x in rab["r_ci95"]], p9))
for f in FEATS:
    print("   %-13s r_M3 %+.3f  r_AB %+.3f" % (f, res["P9"][f]["m3"]["r_within"], res["P9"][f]["z_ab"]["r_within"]))
for sp in SPACES:
    for k, o in res["spaces"][sp]["arms"].items():
        print("%-12s %-12s rel %s | c_M %+.2f c_A %+.2f | p_M %+.2f null[%+.2f,%+.2f] | p_A %+.2f null[%+.2f,%+.2f] | D %+.2f %s" % (
            sp, k, None if o["reliability_shift_full"] is None else round(o["reliability_shift_full"], 2),
            o["c_M"]["value"], o["c_A"]["value"], o["p_M"]["value"], *o["p_M"]["null95"], o["p_A"]["value"], *o["p_A"]["null95"],
            o["D"]["value"], [round(x, 2) for x in o["D"]["ci95"]]))
for k, v in res["arms_metrics"].items():
    if k.startswith("raw_u200"):
        print("   val20 %-18s dM3 %s dcentroid %s" % (k, "n/a" if v["m3"] is None else "%+.3f" % v["m3"],
                                                     "n/a" if v["centroid_hz"] is None else "%+.0f" % v["centroid_hz"]))
