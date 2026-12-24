"""C5: is the RL shift in embedding space along the in-support selection direction of M3?  (C5_PREREG.md, fixed before
any embedding-space number was computed.)

    python c5_tilt_direction.py <EXPR4_ROOT> <out.json>
Read-only on <EXPR4_ROOT>; CPU, numpy only; writes one JSON.

  g_hat   = mean over prompts of Cov_k(M3, e)            (Base pool, 50 prompts x 32 clips; first-order tilt direction)
  d_sel   = mean over prompts of sum_j w_j(a) e_(j) - mean_k e     (rank selection, the C1 weight family, a = a* of C1,
            a = inf when the RL arm is above best-of-32)
  d_rl    = mean over prompts of e(RL, k0) - e(Base, k0)   (same seed; same card type; the 50 pool prompts)
  c1 = cos(g_hat, d_rl)   c2 = cos(d_sel, d_rl)   len = |d_rl| / |d_sel|
  kappa = (g_hat . d_rl / |g_hat|^2) * Var_w(M3) / dM3     (1 for a first-order tilt)
Uncertainty: prompt bootstrap (2000, g_hat and the shifts resampled together); null: M3 permuted within prompt (1000);
split-half reliability (200 random halves, Spearman-Brown) for the disattenuated c1.  Seed 20261223.
Verdicts (VGGish, c1): see C5_PREREG.md.
"""
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT, OUT = Path(sys.argv[1]), Path(sys.argv[2])
SEED, B, NPERM, NSPLIT, K = 20261223, 2000, 1000, 200, 32
POOL = "ext/X06_bonpool"
SPACES = ("vggish", "clap_audio", "passt_logits")
ARMS = {                                   # name: (folder, model or None, group)
    "nft_weak_s43": ("ext/P2_Q4_high_weak_s43_u200/run/evd", None, "A"),
    "nft_weak_s44": ("ext/P2_Q4_high_weak_s44_u200/run/evd", None, "A"),
    "nft_formal_s42_collapse": (POOL, "nft_u200", "A'"),
    "nft_c1_s43": ("ext/P2_Q4_high_strong_s43_u200/run/evd", None, "A'"),
    "nft_c1_s44": ("ext/P2_Q4_high_strong_s44_u200/run/evd", None, "A'"),
    "rsf_true_s42": ("ext/P2_RSF_base_s42/run/evd", None, "C"),
    "rsf_true_s43": ("ext/P2_RSF_base_s43/run/evd", None, "C"),
    "rsf_true_s44": ("ext/P2_RSF_base_s44/run/evd", None, "C"),
    "shuf_s42": ("ext/SHUF_NFT_s42/run/evd", None, "C"),
    "shuf_s43": ("ext/SHUF_NFT_s43/run/evd", None, "C"),
    "shuf_s44": ("ext/SHUF_NFT_s44/run/evd", None, "C"),
    "w29_ctl_s42": ("ext/W29_EV_CTL_s42", None, "D"),
    "w29_lag_s42": ("ext/W29_EV_LAG_s42", None, "D"),
    "w29_foa_s42": ("ext/W29_EV_FOA_s42", None, "D"),
    "ddpo_formal_s42": (POOL, "ddpo_u200", "E"),
}
BASE_5070 = "ext/W29_EV_BASE"
t0 = time.time()
rng = np.random.default_rng(SEED)


def read(p):
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def load(d):
    rows = read(ROOT / d / "per_clip.csv")
    z = np.load(ROOT / d / "_features.npz", allow_pickle=True)
    kidx = {}
    for i, key in enumerate(z["keys"].tolist()):
        p = key.split("|")
        kidx[(p[0], p[-2], int(p[-1][1:]))] = i
    return rows, z, kidx


def emb(z, space, idx):
    x = np.asarray(z[space][idx], np.float64)
    return x.mean(-2) if space == "vggish" else x              # VGGish: mean of the 10 frames


def gpu_of(d):
    m = ROOT / d / "manifest.csv"
    if not m.is_file():
        return None
    g = {r.get("gpu") for r in read(m)}
    return "|".join(sorted(x for x in g if x))


def cos(a, b):
    n = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    return np.where(n > 0, (a * b).sum(-1) / np.where(n > 0, n, 1), np.nan)


# ------------------------------------------------------------------------------------------------ pool
prow, pz, pk = load(POOL)
P = sorted({r["prompt_id"] for r in prow if r["model"] == "base"})
assert len(P) == 50
pi = {p: i for i, p in enumerate(P)}
NP = len(P)
M3 = np.full((NP, K), np.nan)
FI = np.full((NP, K), -1)
for r in prow:
    if r["model"] == "base":
        M3[pi[r["prompt_id"]], int(r["k"])] = float(r["m3"])
        FI[pi[r["prompt_id"]], int(r["k"])] = pk[("base", r["prompt_id"], int(r["k"]))]
assert np.isfinite(M3).all() and (FI >= 0).all()
E = {s: emb(pz, s, FI.ravel()).reshape(NP, K, -1) for s in SPACES}       # [prompt, k, d]
Mc = M3 - M3.mean(1, keepdims=True)
VARW = float((Mc ** 2).sum() / (NP * (K - 1)))                           # pooled within-prompt variance of M3
ORDER = np.stack([np.lexsort((-np.arange(K), M3[i])) for i in range(NP)])  # ascending (M3, -k), as in C1


def cov_p(m_centered, e):
    """Per-prompt covariance vectors [prompt, d] of a centred score with the embedding."""
    return np.einsum("pk,pkd->pd", m_centered, e - e.mean(1, keepdims=True)) / (K - 1)


CP = {s: cov_p(Mc, E[s]) for s in SPACES}


def weights(a):
    j = np.arange(1, K + 1) / K
    if np.isinf(a):
        w = np.zeros(K)
        w[-1] = 1.0
        return w
    return j ** a - (j - 1.0 / K) ** a


def level(a, idx):
    return float((np.take_along_axis(M3, ORDER, 1)[idx] @ weights(a)).mean())


def match_a(target, idx):
    if target >= level(np.inf, idx):
        return float("inf"), False
    if target <= level(1.0, idx):
        return 1.0, False
    lo, hi = 1.0, 4096.0
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if level(mid, idx) < target else (lo, mid)
    return (lo + hi) / 2, True


def sel_p(a, s):
    """Per-prompt selection shift [prompt, d]."""
    es = np.take_along_axis(E[s], ORDER[:, :, None], 1)
    return np.einsum("k,pkd->pd", weights(a), es) - E[s].mean(1)


# permutation null and split halves of g_hat (shared by all arms)
perm_idx = np.stack([np.stack([rng.permutation(K) for _ in range(NP)]) for _ in range(NPERM)])     # [perm, prompt, K]
GP = {}
McP = np.take_along_axis(np.broadcast_to(Mc, (NPERM, NP, K)), perm_idx, 2).reshape(NPERM, NP * K)
for s in SPACES:
    ec = (E[s] - E[s].mean(1, keepdims=True)).reshape(NP * K, -1)
    GP[s] = McP @ ec / ((K - 1) * NP)                                   # permuted g_hat [perm, d]
picks = rng.integers(0, NP, (B, NP))
W = np.zeros((B, NP))                                                   # bootstrap weights: mean over a resample = W @ x
np.add.at(W, (np.repeat(np.arange(B), NP), picks.ravel()), 1.0 / NP)
halves = np.stack([rng.permutation(NP) for _ in range(NSPLIT)])


def split_half(x):
    """Spearman-Brown reliability of the mean direction of per-prompt vectors x [prompt, d]."""
    h = NP // 2
    c = np.array([float(cos(x[o[:h]].mean(0), x[o[h:]].mean(0))) for o in halves])
    r = float(np.nanmean(c))
    return {"half": r, "full": (2 * r / (1 + r)) if r > 0 else None}


REL_G = {s: split_half(CP[s]) for s in SPACES}

# ------------------------------------------------------------------------------------------------ Base of 5070 Ti arms
b5row, b5z, b5k = load(BASE_5070)
b5model = sorted({r["model"] for r in b5row})
assert len(b5model) == 1, b5model                                       # one Base model in the folder
B5 = {s: emb(b5z, s, [b5k[(b5model[0], p, 0)] for p in P]) for s in SPACES}
B5M3 = np.array([float(next(r["m3"] for r in b5row if r["prompt_id"] == p and int(r["k"]) == 0)) for p in P])
B0 = {s: E[s][:, 0] for s in SPACES}                                     # 5090 Base, k = 0
res = {"meta": {"seed": SEED, "bootstrap": B, "permutations": NPERM, "splits": NSPLIT, "prompts": NP, "K": K,
                "var_within_m3": VARW, "base_5070": BASE_5070, "gpu_pool": gpu_of(POOL), "gpu_base_5070": gpu_of(BASE_5070),
                "base_5070_vs_pool_k0_m3_max_abs_diff": float(np.abs(B5M3 - M3[:, 0]).max()),
                "reliability_g": REL_G}, "arms": {}}

for name, (d, model, group) in ARMS.items():
    rows, z, kidx = (prow, pz, pk) if d == POOL else load(d)
    models = sorted({r["model"] for r in rows}) if model is None else [model]
    if len(models) > 1:                                  # evaluation folders with several checkpoints: the 200-update one
        models = [x for x in models if x.endswith(":r200")]
    assert len(models) == 1, (name, models)
    m = models[0]
    gpu = gpu_of(d)
    is5090 = gpu is None or "5090" in gpu
    if d != POOL and gpu is None:
        raise SystemExit(f"{name}: no manifest gpu column; cannot choose the Base")
    rl_m3 = np.array([float(next(r["m3"] for r in rows if r["model"] == m and r["prompt_id"] == p and int(r["k"]) == 0))
                      for p in P])
    base_m3 = M3[:, 0] if is5090 else B5M3
    dm3_p = rl_m3 - base_m3
    a_star, matched = match_a(float(rl_m3.mean()), np.arange(NP))
    out = {"group": group, "folder": d, "model": m, "gpu": gpu, "base": "pool k0 (5090)" if is5090 else BASE_5070,
           "dM3_paired": float(dm3_p.mean()), "m3_rl": float(rl_m3.mean()), "a_star": a_star, "matched": matched,
           "spaces": {}}
    for s in SPACES:
        e_rl = emb(z, s, [kidx[(m, p, 0)] for p in P])
        D = e_rl - (B0[s] if is5090 else B5[s])                         # per-prompt RL shift [prompt, d]
        S = sel_p(a_star, s)                                            # per-prompt selection shift
        g, drl, dsel = CP[s].mean(0), D.mean(0), S.mean(0)
        c1, c2 = float(cos(g, drl)), float(cos(dsel, drl))
        gb, db, sb = W @ CP[s], W @ D, W @ S
        c1b, c2b = cos(gb, db), cos(sb, db)
        has_sel = a_star > 1.0 + 1e-9                    # a* = 1 (RL not above the pool mean): no selection shift
        with np.errstate(divide="ignore", invalid="ignore"):
            lenr = float(np.linalg.norm(drl) / np.linalg.norm(dsel)) if has_sel else None
            lenb = np.linalg.norm(db, axis=1) / np.linalg.norm(sb, axis=1) if has_sel else np.full(B, np.nan)
        proj = float(g @ drl / (g @ g))
        projb = (gb * db).sum(1) / (gb * gb).sum(1)
        dmb = W @ dm3_p
        kap = proj * VARW / float(dm3_p.mean()) if abs(dm3_p.mean()) > 1e-9 else None
        kapb = projb * VARW / np.where(np.abs(dmb) > 1e-9, dmb, np.nan)
        dm3_sel = level(a_star, np.arange(NP)) - float(M3.mean())       # post hoc calibration, see C5_RESULTS note
        kap_sel = float(g @ dsel / (g @ g)) * VARW / dm3_sel if has_sel else None
        null = cos(GP[s], drl[None, :])
        rel_d = split_half(D)
        dis = (c1 / np.sqrt(REL_G[s]["full"] * rel_d["full"])) if (REL_G[s]["full"] and rel_d["full"]) else None
        q = lambda v: [float(np.nanquantile(v, .025)), float(np.nanquantile(v, .975))]       # noqa: E731
        out["spaces"][s] = {
            "c1": c1, "c1_ci95": q(c1b), "null_q025_q975": q(null), "null_mean": float(null.mean()),
            "p_one_sided": float((1 + (null >= c1).sum()) / (1 + NPERM)),
            "c1_above_null975": bool(c1 > np.quantile(null, .975)), "c1_inside_null95": bool(np.quantile(null, .025) <= c1 <= np.quantile(null, .975)),
            "c1_disattenuated": None if dis is None else float(dis), "reliability_shift": rel_d,
            "c2": c2 if has_sel else None, "c2_ci95": q(c2b) if has_sel else None, "len_ratio": lenr,
            "len_ratio_ci95": q(lenb) if has_sel else None,
            "kappa": None if kap is None else float(kap), "kappa_ci95": q(kapb), "kappa_selection_posthoc": kap_sel,
            "c1_selection_posthoc": float(cos(g, dsel)) if has_sel else None,
            "norm_rl": float(np.linalg.norm(drl)), "norm_sel": float(np.linalg.norm(dsel)), "norm_g": float(np.linalg.norm(g)),
            "frac_orthogonal_to_sel": float(1 - c2 ** 2) if has_sel else None}
    res["arms"][name] = out

# ------------------------------------------------------------------------------------------------ verdicts (VGGish, c1)
v = lambda n: res["arms"][n]["spaces"]["vggish"]                         # noqa: E731
A = ["nft_weak_s43", "nft_weak_s44"]
sup = [v(n)["c1_above_null975"] and v(n)["c1_ci95"][0] > 0 for n in A]
ins = [v(n)["c1_inside_null95"] for n in A]
direction = "SUPPORTED" if all(sup) else ("NOT_SUPPORTED" if all(ins) else "PARTIAL")
seeds = ("s42", "s43", "s44")
higher = [v(f"rsf_true_{s}")["c1"] > v(f"shuf_{s}")["c1"] for s in seeds]
shuf_sig = [v(f"shuf_{s}")["c1_above_null975"] for s in seeds]
spec = "SPECIFIC" if (all(higher) and sum(shuf_sig) <= 1) else ("NOT_SPECIFIC" if sum(shuf_sig) >= 2 else "UNRESOLVED")
res["verdict"] = {"direction": direction, "direction_by_seed": dict(zip(A, sup)),
                  "specificity": spec, "true_higher_than_shuffled": dict(zip(seeds, higher)),
                  "shuffled_above_null975": dict(zip(seeds, shuf_sig))}
res["meta"]["seconds"] = time.time() - t0
OUT.write_text(json.dumps(res, indent=1))
print(json.dumps(res["verdict"]))
print("reliability of g_hat:", {s: REL_G[s] for s in SPACES})
for n, a in res["arms"].items():
    x = a["spaces"]["vggish"]
    print("%-24s %s gpu=%s dM3=%+.3f a*=%s | vggish c1=%+.3f %s null[%+.2f,%+.2f] p=%.3f dis=%s | c2=%+.3f len=%.2f kappa=%s (sel %s, c1sel %s) | clap c1=%+.3f passt c1=%+.3f" % (
        n, a["group"], (a["gpu"] or "pool")[-8:], a["dM3_paired"], ("%.2f" % a["a_star"]) if np.isfinite(a["a_star"]) else "inf",
        x["c1"], [round(t, 2) for t in x["c1_ci95"]], x["null_q025_q975"][0], x["null_q025_q975"][1], x["p_one_sided"],
        None if x["c1_disattenuated"] is None else round(x["c1_disattenuated"], 2),
        float("nan") if x["c2"] is None else x["c2"], float("nan") if x["len_ratio"] is None else x["len_ratio"],
        None if x["kappa"] is None else round(x["kappa"], 2),
        None if x["kappa_selection_posthoc"] is None else round(x["kappa_selection_posthoc"], 2),
        None if x["c1_selection_posthoc"] is None else round(x["c1_selection_posthoc"], 2),
        a["spaces"]["clap_audio"]["c1"], a["spaces"]["passt_logits"]["c1"]))
