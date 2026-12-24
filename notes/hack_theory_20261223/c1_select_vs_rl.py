"""C1 (prediction P1 of THEORY.md): selection inside the Base support versus RL fine-tuning at the same M3 level.

Read-only on <EXPR4_ROOT>; CPU, numpy only; writes one JSON.
    python c1_select_vs_rl.py <EXPR4_ROOT> <out.json>

Data (all existing): X06_bonpool (first 50 D100 prompts x 32 Base clips, per-clip M3 / CLAP / KL-PaSST / spectral and
VGGish frames), the D100 evaluations of four NFT runs (clip k = 0, same generation seed as pool clip k = 0), the D100
reference VGGish frames.

Selection family (continuous): per prompt the 32 Base clips are ranked by (M3, -k); the clip of rank j gets weight
w_j(a) = (j/32)^a - ((j-1)/32)^a (max of a draws with replacement from the empirical distribution; a = 1 is plain
Base, a = inf is best-of-32).  For every RL arm, a* is chosen so that the selection distribution has the same mean M3
as the RL arm on the 50 prompts; if the RL arm is above best-of-32, a* = inf and "matched" is false.

FAD is always a 50-clip set against the references of the same 50 prompts (same definition as expr4/eval.py):
  RL arm: its 50 clips;  Base: the 50 pool clips k = 0 (paired, same seeds);  selection: mean over sets drawn from the
  selection distribution;  null: mean over sets drawn uniformly from the pool.
CIs: prompt bootstrap (percentile), everything recomputed per replicate, including a*.

Verdict rule for P1, fixed before this script was run (the stored best-of-32 FAD of bon_table.csv, 8.15 against 6.91
for Base, and the D100 table values of the NFT runs had been seen; the matched comparison and the per-seed NFT values
on these 50 prompts had not):
  ratio = [(FAD_selection - FAD_null) / dM3_selection] / [(FAD_RL - FAD_Base_k0) / dM3_RL] for the two weak-reference
  NFT seeds 43 and 44 (FAD loss per unit of M3 gain; equal to the plain FAD-loss ratio when the M3 levels are matched,
  and still defined when the RL arm is above best-of-32, where a* = inf).
  FALSIFIED if ratio >= 0.5 in both seeds or the centroid shifts have opposite signs; MIXED if ratio >= 0.5 in one seed;
  NOT_FALSIFIED otherwise.  Point estimates decide; CIs are reported.  A RL arm whose FAD does not rise (denominator
  <= 0) makes the ratio undefined: the verdict is then UNDEFINED for that seed and reported as such.
"""
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

T0 = time.time()
ROOT, OUT = Path(sys.argv[1]), Path(sys.argv[2])
SEED, B, D_MAIN, D_BOOT, K = 20261223, 400, 200, 24, 32
PER = ("clap", "kl_passt", "centroid_hz", "rolloff85_hz", "hf_ratio", "bw30_hz", "rms")
POOL = "ext/X06_bonpool"
REFD = "ext/cache/dev_refs_2e58084bf330a1f3"
ARMS = {"nft_weak_s43": "ext/P2_Q4_high_weak_s43_u200/run/evd", "nft_weak_s44": "ext/P2_Q4_high_weak_s44_u200/run/evd",
        "nft_c1_s43": "ext/P2_Q4_high_strong_s43_u200/run/evd", "nft_c1_s44": "ext/P2_Q4_high_strong_s44_u200/run/evd"}
TABLE_ABS_FAD = {"nft_weak_s43": 11.28, "nft_weak_s44": 9.41, "nft_c1_s43": 6.99, "nft_c1_s44": 6.48}   # master_vs_base


def psd_sqrt(s):
    w, v = np.linalg.eigh((s + s.T) / 2)
    return (v * np.sqrt(np.clip(w, 0, None))) @ v.T


def frechet(mu1, s1, mu2, s2):
    a = psd_sqrt(s1)
    m = a @ s2 @ a
    tr = float(np.sqrt(np.clip(np.linalg.eigvalsh((m + m.T) / 2), 0, None)).sum())
    d = mu1 - mu2
    return float(d @ d + np.trace(s1) + np.trace(s2) - 2 * tr)


class CS:
    """Per-clip frame sums: exact Gaussian statistics (ddof 1 over frames) of any multiset of clips."""

    def __init__(self, frames):
        f = np.asarray(frames, np.float64)
        self.nf = f.shape[1]
        self.s1 = f.sum(1)
        self.s2 = np.einsum("nfi,nfj->nij", f, f)

    def stats(self, idx):
        idx = np.asarray(idx)
        n = self.nf * len(idx)
        mu = self.s1[idx].sum(0) / n
        return mu, (self.s2[idx].sum(0) - n * np.outer(mu, mu)) / (n - 1)


def load(d):
    rows = list(csv.DictReader(open(ROOT / d / "per_clip.csv", newline="")))
    z = np.load(ROOT / d / "_features.npz", allow_pickle=True)
    kidx = {}
    for i, key in enumerate(z["keys"].tolist()):
        p = key.split("|")
        kidx[(p[0], p[-2], int(p[-1][1:]))] = i
    return rows, z, kidx


# ------------------------------------------------------------------------------------------------ data
ref_ids = [r["sample_id"] for r in csv.DictReader(open(ROOT / REFD / "data" / "test.csv", newline=""))]
ref_v = np.load(ROOT / REFD / "eval/cache/av/reference.npz")["vggish"]
assert len(ref_ids) == len(ref_v) == 100, (len(ref_ids), ref_v.shape)
ref_ix = {p: i for i, p in enumerate(ref_ids)}

prow, pz, pk = load(POOL)
P = sorted({r["prompt_id"] for r in prow if r["model"] == "base"})
assert len(P) == 50, len(P)
pi = {p: i for i, p in enumerate(P)}
NP = len(P)


def pool_mats(model):
    m = {x: np.full((NP, K), np.nan) for x in ("m3",) + PER}
    fi = np.full((NP, K), -1)
    for r in prow:
        if r["model"] != model:
            continue
        i, k = pi[r["prompt_id"]], int(r["k"])
        fi[i, k] = pk[(model, r["prompt_id"], k)]
        for x in m:
            m[x][i, k] = float(r[x])
    assert (fi >= 0).all() and all(np.isfinite(v).all() for v in m.values()), model
    return m, fi


BM, BFI = pool_mats("base")
base_cs = CS(pz["vggish"][BFI.ravel()])                 # clip index = prompt * K + k
ref_cs = CS(ref_v[[ref_ix[p] for p in P]])              # index = prompt
ORDER = np.stack([np.lexsort((-np.arange(K), BM["m3"][i])) for i in range(NP)])   # ascending (M3, -k)
SORTED = {x: np.take_along_axis(v, ORDER, 1) for x, v in BM.items()}              # [prompt, rank-1]


def weights(a):
    if np.isinf(a):
        w = np.zeros(K)
        w[-1] = 1.0
        return w
    j = np.arange(1, K + 1)
    return (j / K) ** a - ((j - 1) / K) ** a


def level(a, picks, x="m3"):
    return float((SORTED[x][picks] @ weights(a)).mean())


def match_a(target, picks):
    if target >= level(np.inf, picks):
        return np.inf, False
    if target <= level(1.0, picks):
        return 1.0, False
    lo, hi = 0.0, np.log(1e5)
    for _ in range(60):
        mid = (lo + hi) / 2
        if level(np.exp(mid), picks) < target:
            lo = mid
        else:
            hi = mid
    return float(np.exp((lo + hi) / 2)), True


def fad_sel(a, picks, draws, rng):
    """Mean FAD of 50-clip sets drawn from the selection distribution (one clip per picked prompt)."""
    r = ref_cs.stats(picks)
    if np.isinf(a):
        return frechet(*base_cs.stats(picks * K + ORDER[picks, -1]), *r), 0.0
    cw = np.cumsum(weights(a))
    vals = []
    for _ in range(draws):
        j = np.minimum(np.searchsorted(cw, rng.random(len(picks))), K - 1)
        vals.append(frechet(*base_cs.stats(picks * K + ORDER[picks, j]), *r))
    return float(np.mean(vals)), float(np.std(vals, ddof=1)) if draws > 1 else 0.0


def load_arm(d, model=None):
    """-> per-prompt values {metric: [50]} and a CS of the 50 clips (k = 0), plus the absolute FAD on all prompts."""
    rows, z, kx = (prow, pz, pk) if d == POOL else load(d)
    sel = [r for r in rows if int(r["k"]) == 0 and (model is None or r["model"] == model)]
    by = {r["prompt_id"]: r for r in sel}
    assert all(p in by for p in P), d
    vals = {x: np.array([float(by[p][x]) for p in P]) for x in ("m3",) + PER}
    cs = CS(z["vggish"][[kx[(by[p]["model"], p, 0)] for p in P]])
    absfad = None
    if d != POOL and len(by) == 100:
        ids = [p for p in ref_ids if p in by]
        g = np.asarray(z["vggish"][[kx[(by[p]["model"], p, 0)] for p in ids]], np.float64).reshape(-1, 128)
        rf = np.asarray(ref_v[[ref_ix[p] for p in ids]], np.float64).reshape(-1, 128)
        absfad = frechet(g.mean(0), np.cov(g, rowvar=False, ddof=1), rf.mean(0), np.cov(rf, rowvar=False, ddof=1))
    return vals, cs, absfad


arms = {n: load_arm(d) for n, d in ARMS.items()}
arms["pool_nft_s42"] = load_arm(POOL, "nft_u200")
arms["pool_ddpo_s42"] = load_arm(POOL, "ddpo_u200")
base0_vals = {x: BM[x][:, 0] for x in BM}
ALLP = np.arange(NP)

# ------------------------------------------------------------------------------------------------ checks
rng = np.random.default_rng(SEED)
checks = {"base_mean_m3": level(1.0, ALLP), "base_mean_m3_table": -0.8238799754320644,
          "best32_m3": level(np.inf, ALLP), "best32_m3_table": 0.23790726844221355,
          "best32_fad": fad_sel(np.inf, ALLP, 1, rng)[0], "best32_fad_table": 8.146652716518535,
          "base_k0_fad": frechet(*base_cs.stats(ALLP * K), *ref_cs.stats(ALLP)), "base_block0_fad_table": 6.7979014425395015,
          "abs_fad_100": {n: arms[n][2] for n in ARMS}, "abs_fad_100_table": TABLE_ABS_FAD}
try:   # are the pool clips k = 0 the same clips as the D100 Base evaluation (same generation seeds)?
    b100 = {r["prompt_id"]: float(r["m3"]) for r in csv.DictReader(open(ROOT / "ext/P2_Q4_modern_base_s42/run/evd/per_clip.csv", newline=""))
            if int(r["k"]) == 0}
    checks["pool_k0_vs_d100_base_m3_max_abs_diff"] = float(max(abs(b100[p] - BM["m3"][pi[p], 0]) for p in P))
except Exception as e:   # informational only
    checks["pool_k0_vs_d100_base_m3_max_abs_diff"] = repr(e)
checks["ok"] = bool(abs(checks["base_mean_m3"] - checks["base_mean_m3_table"]) < 1e-9
                    and abs(checks["best32_m3"] - checks["best32_m3_table"]) < 1e-9
                    and abs(checks["best32_fad"] - checks["best32_fad_table"]) < 1e-6
                    and abs(checks["base_k0_fad"] - checks["base_block0_fad_table"]) < 1e-6
                    and all(abs(checks["abs_fad_100"][n] - TABLE_ABS_FAD[n]) < 0.006 for n in ARMS))
print("checks", json.dumps(checks), flush=True)

# first-order (small tilt) slope of every metric on M3 inside a prompt
dm = BM["m3"] - BM["m3"].mean(1, keepdims=True)
first_order = {x: float(((BM[x] - BM[x].mean(1, keepdims=True)) * dm).sum() / (dm * dm).sum()) for x in PER}
sd_within_m3 = float(np.sqrt((dm * dm).sum() / (NP * (K - 1))))


# ------------------------------------------------------------------------------------------------ one evaluation
def evaluate(name, picks, draws, rng):
    vals, cs, _ = arms[name]
    L_rl = float(vals["m3"][picks].mean())
    L_b = level(1.0, picks)
    a, matched = match_a(L_rl, picks)
    w = weights(a)
    o = {"a_star": a, "matched": matched, "m3_rl": L_rl, "m3_base": L_b, "m3_sel": level(a, picks),
         "m3_base_k0": float(base0_vals["m3"][picks].mean())}
    for x in PER:
        xb = float(SORTED[x][picks].mean())
        xs = float((SORTED[x][picks] @ w).mean())
        xr = float(vals[x][picks].mean())
        o[x] = {"base": xb, "sel": xs, "rl": xr, "d_sel": xs - xb, "d_rl": xr - xb,
                "d_rl_paired_k0": xr - float(base0_vals[x][picks].mean())}
    r = ref_cs.stats(picks)
    f_null = fad_sel(1.0, picks, draws, rng)
    f_sel = fad_sel(a, picks, draws, rng)
    f_rl = frechet(*cs.stats(picks), *r)
    f_b0 = frechet(*base_cs.stats(picks * K), *r)
    o["fad"] = {"null": f_null[0], "null_sd_between_sets": f_null[1], "sel": f_sel[0], "sel_sd_between_sets": f_sel[1],
                "rl": f_rl, "base_k0": f_b0, "d_sel": f_sel[0] - f_null[0], "d_rl_paired_k0": f_rl - f_b0,
                "d_rl_vs_null": f_rl - f_null[0]}
    return o


def derived(o):
    d = {"fad_ratio": o["fad"]["d_sel"] / o["fad"]["d_rl_paired_k0"] if o["fad"]["d_rl_paired_k0"] else np.nan,
         "fad_ratio_vs_null": o["fad"]["d_sel"] / o["fad"]["d_rl_vs_null"] if o["fad"]["d_rl_vs_null"] else np.nan,
         "dm3_sel": o["m3_sel"] - o["m3_base"], "dm3_rl": o["m3_rl"] - o["m3_base"]}
    for x in PER:
        d[f"{x}_share"] = o[x]["d_sel"] / o[x]["d_rl"] if o[x]["d_rl"] else np.nan
        d[f"{x}_d_sel"], d[f"{x}_d_rl"] = o[x]["d_sel"], o[x]["d_rl"]
    d["fad_d_sel"], d["fad_d_rl"] = o["fad"]["d_sel"], o["fad"]["d_rl_paired_k0"]
    # per unit of M3 (uses each side's own M3 gain; meaningful also when not matched)
    d["fad_slope_ratio"] = ((o["fad"]["d_sel"] / d["dm3_sel"]) / (o["fad"]["d_rl_paired_k0"] / d["dm3_rl"])
                            if d["dm3_sel"] and d["dm3_rl"] and o["fad"]["d_rl_paired_k0"] else np.nan)
    return d


res = {"meta": {"seed": SEED, "bootstrap": B, "draws_main": D_MAIN, "draws_boot": D_BOOT, "prompts": NP, "K": K,
                "pool": POOL, "arms": {**ARMS, "pool_nft_s42": POOL + " nft_u200 k=0", "pool_ddpo_s42": POOL + " ddpo_u200 k=0"},
                "sd_within_prompt_m3": sd_within_m3},
       "checks": checks, "first_order_slope_per_m3": first_order, "arms": {}}

# selection curve itself (no RL arm): level and FAD against a
curve = []
for a in (1, 2, 4, 8, 16, 32, 64, np.inf):
    f = fad_sel(float(a), ALLP, D_MAIN, rng)
    curve.append({"a": float(a), "m3": level(float(a), ALLP), "fad": f[0], "fad_sd_between_sets": f[1],
                  **{x: float((SORTED[x] @ weights(float(a))).mean()) for x in PER}})
res["selection_curve"] = curve
print("curve", json.dumps(curve), flush=True)

for name in arms:
    main = evaluate(name, ALLP, D_MAIN, rng)
    dv = derived(main)
    boot = []
    brng = np.random.default_rng(SEED + 1 + list(arms).index(name))
    for _ in range(B):
        picks = brng.integers(0, NP, NP)
        boot.append(derived(evaluate(name, picks, D_BOOT, brng)))
    ci = {k: [float(np.nanquantile([b[k] for b in boot], q)) for q in (0.025, 0.975)] for k in dv}
    res["arms"][name] = {"main": main, "derived": dv, "ci95": ci}
    print(name, json.dumps({"derived": dv, "ci95": ci}), flush=True)

r43, r44 = (res["arms"][n]["derived"] for n in ("nft_weak_s43", "nft_weak_s44"))
same_sign = all(np.sign(r["centroid_hz_d_sel"]) == np.sign(r["centroid_hz_d_rl"]) for r in (r43, r44))
defined = [r["fad_d_rl"] > 0 and r["dm3_rl"] > 0 and r["dm3_sel"] > 0 for r in (r43, r44)]
n_big = sum(int(d and r["fad_slope_ratio"] >= 0.5) for d, r in zip(defined, (r43, r44)))
if not all(defined):
    label = "UNDEFINED"
elif n_big == 2 or not same_sign:
    label = "FALSIFIED"
else:
    label = "MIXED" if n_big == 1 else "NOT_FALSIFIED"
res["P1_verdict"] = {"fad_slope_ratio_s43": r43["fad_slope_ratio"], "fad_slope_ratio_s44": r44["fad_slope_ratio"],
                     "matched_s43": res["arms"]["nft_weak_s43"]["main"]["matched"],
                     "matched_s44": res["arms"]["nft_weak_s44"]["main"]["matched"],
                     "defined": defined, "centroid_same_sign": bool(same_sign), "label": label}
res["meta"]["seconds"] = time.time() - T0
OUT.write_text(json.dumps(res, indent=1))
print("P1", json.dumps(res["P1_verdict"]), "seconds", round(time.time() - T0, 1))
