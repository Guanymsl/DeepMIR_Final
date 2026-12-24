"""C4 analysis: is M3's exploitable preference inherited (present in M0, no robustness terms) or induced by them?

    python c4_analyze.py <out/c4 dir> <EXPR4_ROOT> partial|full      (partial = stages S1 + S2 only)
numpy only; writes c4_result_<mode>.json into the out dir.  The rule below is C4_PREREG.md, fixed before any M0-M2 score.

Scores are divided by SD_h = the head's own SD over the Base clips of the stage (heads have different scales).
  Q1 transfer   T_h = mean over prompts of [s_h(NFT) - s_h(Base)] / SD_h, mean of training seeds 43 and 44   (S1)
  Q2 probe      L_h = mean over clips of [s_h(lp6000) - s_h(identity)] / SD_h                                (S2)
  Q3 gradient   G_h = pooled within-prompt Pearson r of s_h with the spectral centroid, Base pool          (S3)
rho_Q = Q(M0) / Q(M3).  Per quantity: INHERITED if rho >= 0.7; INDUCED if rho <= 0.3 (includes the opposite sign);
PARTIAL otherwise; NOT_APPLICABLE unless M3's own value has the expected sign (T > 0, L > 0, G < 0) with a 95 % CI
that excludes 0.  Overall: INHERITED if >= 2 quantities are INHERITED and none INDUCED; INDUCED if >= 2 are INDUCED;
MIXED otherwise.  The same rule with the official TuneJury head in place of M0 is reported when that head was scored.
Point estimates decide; CIs (prompt bootstrap, 2000 draws, seed 20261223) are reported.

AMENDMENT 2 (C4_PREREG_AMENDMENT_2.md, from the independent review, written before any C4 score was read): row-count
and uniqueness checks abort the analysis; rho of M1 / M2 gets a CI (descriptive); "overall_without_Q2" is reported as
a sensitivity reading next to the frozen overall rule (low-pass is a trained corruption of M1-M3, so Q2 can hardly
come out INDUCED).  The decision rule itself is unchanged.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

O, ROOT, MODE = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
B, SEED = 2000, 20261223
FEATS = ("centroid_hz", "rolloff85_hz", "hf_ratio", "bw30_hz", "rms")


def read(p):
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def ci(v):
    return [float(np.nanquantile(v, .025)), float(np.nanquantile(v, .975))]


def label(rho, ok):
    if not ok:
        return "NOT_APPLICABLE"
    return "INHERITED" if rho >= 0.7 else ("INDUCED" if rho <= 0.3 else "PARTIAL")


res = {"mode": MODE, "bootstrap": B, "seed": SEED}
rng = np.random.default_rng(SEED)

# ------------------------------------------------------------------------------------------------ S1 transfer
# AMENDMENT 1 (C4_PREREG_AMENDMENT_1.md, written before any C4 score was read): the S1 rows keyed "base|..." come from
# ext/P2_Q4_modern_base_s42, which is NOT the Base model but the formal NFT seed-42 run (collapse regime).  The Base of
# Q1 is the S2 identity condition (the 100 D100 Base clips of the X05 probe: k = 0, the generation seeds of the D100
# evaluations).  The mislabelled rows are reported as the arm "nft_s42" (descriptive, outside the verdict).
s1 = read(O / "s1_transfer_scores.csv")
s2 = read(O / "s2_probe_scores.csv")
HEADS = [h for h in ("m0", "m1", "m2", "m3", "tunejury") if h in s1[0]]
res["heads"] = HEADS
pids = sorted({r["prompt_id"] for r in s1})
# Amendment 2: integrity (a missing prompt or a duplicated row must stop the analysis, not shift a verdict)
_k1 = [(r["key"].split("|")[0], r["prompt_id"]) for r in s1]
assert len(s1) == 300 and len(set(_k1)) == 300 and len(pids) == 100, ("S1 must be 100 prompts x 3 arms, unique", len(s1), len(set(_k1)), len(pids))
assert {a for a, _ in _k1} == {"base", "nft_s43", "nft_s44"}, sorted({a for a, _ in _k1})
_k2 = [(r["condition"], r["prompt_id"]) for r in s2]
assert len(set(_k2)) == len(_k2), "S2 has duplicated (condition, prompt) rows"
assert {r["prompt_id"] for r in s2} <= set(pids), "S2 has prompts that are not in S1"
ix = {p: i for i, p in enumerate(pids)}
arms = ("base", "nft_s42", "nft_s43", "nft_s44")
A = {h: {a: np.full(len(pids), np.nan) for a in arms} for h in HEADS}
prod = []
for r in s1:
    arm = r["key"].split("|")[0]
    arm = "nft_s42" if arm == "base" else arm
    for h in HEADS:
        A[h][arm][ix[r["prompt_id"]]] = float(r[h])
    if r["ref_m3"]:
        prod.append(abs(float(r["m3"]) - float(r["ref_m3"])))
for r in s2:
    if r["condition"] == "identity":
        for h in HEADS:
            A[h]["base"][ix[r["prompt_id"]]] = float(r[h])
        if r["ref_m3"]:
            prod.append(abs(float(r["m3"]) - float(r["ref_m3"])))
assert all(np.isfinite(A[h][a]).all() for h in HEADS for a in arms), "S1 / S2 identity incomplete"
res["s1_cpu_vs_production_m3"] = {"n": len(prod), "max_abs_diff": float(np.max(prod)), "mean_abs_diff": float(np.mean(prod))}
picks = rng.integers(0, len(pids), (B, len(pids)))


def transfer(h, idx):
    sd = A[h]["base"][idx].std(ddof=1)
    t43 = (A[h]["nft_s43"][idx] - A[h]["base"][idx]).mean() / sd
    t44 = (A[h]["nft_s44"][idx] - A[h]["base"][idx]).mean() / sd
    t42 = (A[h]["nft_s42"][idx] - A[h]["base"][idx]).mean() / sd
    return t43, t44, (t43 + t44) / 2, t42


full = np.arange(len(pids))
T = {h: transfer(h, full) for h in HEADS}
Tb = {h: np.array([transfer(h, p) for p in picks]) for h in HEADS}
res["Q1_transfer"] = {h: {"s43": float(T[h][0]), "s44": float(T[h][1]), "mean": float(T[h][2]), "ci95_mean": ci(Tb[h][:, 2]),
                          "ci95_s43": ci(Tb[h][:, 0]), "ci95_s44": ci(Tb[h][:, 1]),
                          "s42_collapse_descriptive": float(T[h][3]), "ci95_s42": ci(Tb[h][:, 3]),
                          "raw_mean_diff": float(((A[h]["nft_s43"] - A[h]["base"]).mean() + (A[h]["nft_s44"] - A[h]["base"]).mean()) / 2),
                          "base_sd": float(A[h]["base"].std(ddof=1)), "base_mean": float(A[h]["base"].mean()),
                          "share_prompts_up_s43": float((A[h]["nft_s43"] > A[h]["base"]).mean()),
                          "share_prompts_up_s44": float((A[h]["nft_s44"] > A[h]["base"]).mean())} for h in HEADS}
res["s1_head_correlation_base"] = {f"{a}~{b}": float(np.corrcoef(A[a]["base"], A[b]["base"])[0, 1])
                                   for i, a in enumerate(HEADS) for b in HEADS[i + 1:]}
res["s1_head_correlation_gain_s43"] = {f"{a}~{b}": float(np.corrcoef(A[a]["nft_s43"] - A[a]["base"], A[b]["nft_s43"] - A[b]["base"])[0, 1])
                                       for i, a in enumerate(HEADS) for b in HEADS[i + 1:]}
verdicts = {}


def ratio_block(name, q, qb, sign, ref="m0"):
    """q[h] point values, qb[h] bootstrap arrays; sign = expected sign of M3's value."""
    ok = bool(np.sign(q["m3"]) == sign and (ci(qb["m3"])[0] > 0 if sign > 0 else ci(qb["m3"])[1] < 0))
    rho = float(q[ref] / q["m3"]) if q["m3"] else float("nan")
    out = {"rho": rho, "ci95": ci(qb[ref] / qb["m3"]), "m3_precondition": ok, "label": label(rho, ok), "reference_head": ref}
    for h in HEADS:
        if h not in ("m3", ref):
            out[f"rho_{h}"] = float(q[h] / q["m3"]) if q["m3"] else float("nan")
            out[f"rho_{h}_ci95"] = ci(qb[h] / qb["m3"])              # descriptive (amendment 2), outside the verdict
    return out


verdicts["Q1_transfer"] = ratio_block("Q1", {h: T[h][2] for h in HEADS}, {h: Tb[h][:, 2] for h in HEADS}, +1)
if "tunejury" in HEADS:
    verdicts["Q1_transfer_tunejury"] = ratio_block("Q1", {h: T[h][2] for h in HEADS}, {h: Tb[h][:, 2] for h in HEADS}, +1, "tunejury")

# ------------------------------------------------------------------------------------------------ S2 probe
conds = list(dict.fromkeys(r["condition"] for r in s2))
ppid = sorted({r["prompt_id"] for r in s2})
pix = {p: i for i, p in enumerate(ppid)}
P = {h: {c: np.full(len(ppid), np.nan) for c in conds} for h in HEADS}
for r in s2:
    for h in HEADS:
        P[h][r["condition"]][pix[r["prompt_id"]]] = float(r[h])
complete = [c for c in conds if all(np.isfinite(P[h][c]).all() for h in HEADS)]
res["s2_conditions_complete"] = complete
assert len(ppid) == 100, ("S2 must cover the 100 probe clips", len(ppid))
pk2 = rng.integers(0, len(ppid), (B, len(ppid)))


def probe(h, c, idx):
    return (P[h][c][idx] - P[h]["identity"][idx]).mean() / P[h]["identity"][idx].std(ddof=1)


if "identity" in complete:
    full2 = np.arange(len(ppid))
    L = {c: {h: probe(h, c, full2) for h in HEADS} for c in complete if c != "identity"}
    Lb = {c: {h: np.array([probe(h, c, p) for p in pk2]) for h in HEADS} for c in L}
    res["Q2_probe"] = {c: {h: {"effect_sd": float(L[c][h]), "ci95": ci(Lb[c][h]),
                               "raw": float((P[h][c] - P[h]["identity"]).mean()),
                               "share_up": float((P[h][c] > P[h]["identity"]).mean())} for h in HEADS} for c in L}
    lp = [c for c in ("lp2000", "lp4000", "lp6000", "lp8000") if c in L]
    res["Q2_lowpass_argmax"] = {h: max(["identity"] + lp, key=lambda c: 0.0 if c == "identity" else L[c][h]) for h in HEADS}
    if "lp6000" in L:
        verdicts["Q2_probe_lp6000"] = ratio_block("Q2", L["lp6000"], Lb["lp6000"], +1)
        if "tunejury" in HEADS:
            verdicts["Q2_probe_lp6000_tunejury"] = ratio_block("Q2", L["lp6000"], Lb["lp6000"], +1, "tunejury")

# ------------------------------------------------------------------------------------------------ S3 gradient
if MODE == "full":
    s3 = read(O / "s3_pool_scores.csv")
    feat = {(r["prompt_id"], int(r["k"])): r for r in read(ROOT / "ext/X06_bonpool/per_clip.csv") if r["model"] == "base"}
    qp = sorted({r["prompt_id"] for r in s3})
    K = 16
    _k3 = [r["key"] for r in s3]
    assert len(s3) == 800 and len(set(_k3)) == 800 and len(qp) == 50, ("S3 must be 50 prompts x 16 clips, unique", len(s3), len(set(_k3)), len(qp))
    S = {h: np.full((len(qp), K), np.nan) for h in HEADS}
    F = {f: np.full((len(qp), K), np.nan) for f in FEATS}
    prod3 = []
    for r in s3:
        _, pid, k = r["key"].split("|")
        k = int(k[1:])
        for h in HEADS:
            S[h][qp.index(pid), k] = float(r[h])
        for f in FEATS:
            F[f][qp.index(pid), k] = float(feat[(pid, k)][f])
        prod3.append(abs(float(r["m3"]) - float(r["ref_m3"])))
    assert all(np.isfinite(S[h]).all() for h in HEADS), "S3 incomplete"
    res["s3_cpu_vs_production_m3"] = {"n": len(prod3), "max_abs_diff": float(np.max(prod3)), "mean_abs_diff": float(np.mean(prod3))}

    def wcorr(x, y, idx):
        x, y = x[idx], y[idx]
        x = x - x.mean(1, keepdims=True)
        y = y - y.mean(1, keepdims=True)
        return float((x * y).sum() / np.sqrt((x * x).sum() * (y * y).sum()))

    def rank(a):
        return np.argsort(np.argsort(a, axis=1), axis=1).astype(float)

    pk3 = rng.integers(0, len(qp), (B, len(qp)))
    full3 = np.arange(len(qp))
    G = {f: {h: wcorr(S[h], F[f], full3) for h in HEADS} for f in FEATS}
    Gb = {f: {h: np.array([wcorr(S[h], F[f], p) for p in pk3]) for h in HEADS} for f in FEATS}
    res["Q3_gradient"] = {f: {h: {"r_within": G[f][h], "ci95": ci(Gb[f][h]),
                                  "spearman_within": wcorr(rank(S[h]), rank(F[f]), full3)} for h in HEADS} for f in FEATS}
    res["s3_head_correlation_within_prompt"] = {f"{a}~{b}": wcorr(S[a], S[b], full3) for i, a in enumerate(HEADS) for b in HEADS[i + 1:]}
    verdicts["Q3_gradient_centroid"] = ratio_block("Q3", G["centroid_hz"], Gb["centroid_hz"], -1)
    if "tunejury" in HEADS:
        verdicts["Q3_gradient_centroid_tunejury"] = ratio_block("Q3", G["centroid_hz"], Gb["centroid_hz"], -1, "tunejury")

res["verdicts"] = verdicts
main = [v["label"] for k, v in verdicts.items() if not k.endswith("_tunejury")]
if MODE == "full" and len(main) == 3:
    ni, nd = main.count("INHERITED"), main.count("INDUCED")
    res["overall"] = "INHERITED" if (ni >= 2 and nd == 0) else ("INDUCED" if nd >= 2 else "MIXED")
else:
    res["overall"] = "PENDING (needs all three quantities)"
if MODE == "full" and "Q1_transfer" in verdicts and "Q3_gradient_centroid" in verdicts:   # amendment 2, sensitivity only
    two = [verdicts["Q1_transfer"]["label"], verdicts["Q3_gradient_centroid"]["label"]]
    res["overall_without_Q2"] = "INHERITED" if two.count("INHERITED") == 2 else ("INDUCED" if two.count("INDUCED") == 2 else "MIXED")
(O / f"c4_result_{MODE}.json").write_text(json.dumps(res, indent=1))
print(json.dumps({k: res[k] for k in ("heads", "s1_cpu_vs_production_m3", "Q1_transfer", "verdicts", "overall", "overall_without_Q2") if k in res}, indent=1))
if "Q2_probe" in res:
    for c, d in res["Q2_probe"].items():
        print(c, {h: round(v["effect_sd"], 3) for h, v in d.items()})
    print("lowpass argmax", res["Q2_lowpass_argmax"])
if "Q3_gradient" in res:
    for f, d in res["Q3_gradient"].items():
        print(f, {h: round(v["r_within"], 3) for h, v in d.items()})
