#!/usr/bin/env python3
"""E2b analysis: GPU_SPEC.md section 3.3 (P7, P8) and the cross-head comparison of E2B_PREDICTIONS.md (frozen), with the
additional readings of E1_E2B_AMENDMENT_1.md.  numpy only, CPU, read-only.  Uses g2_analyze.py (same folder).

    python e2b_analyze.py <map.json> <out.json> [--root DIR] [--boot 2000] [--perm 1000] [--seed 20261223]

map.json (folders relative to "root" / --root / $EXPR4_ROOT; <arm> = "folder" or {"dir": "folder", "model": "<model>"};
rows are selected by folder + model tag + k = 0, so a folder that holds several models needs "model"):
    {"head": "m0",
     "pool": "ext/X06_bonpool",                       # Base pool: per_clip.csv (model base) and _features.npz
     "pool_scores": ".../out/c4/s3_pool_scores.csv",  # key (..|k<k>), prompt_id, m0..m3: 50 prompts x 16 clips of the pool
     "seeds": {"42": {"base": "ext/W29_EV_BASE", "arm": "ext/W33_EV_E2B_M0_s42",   # NFT run trained against M0, its Base
                      "head_scores": ".../e2b_head_s42.csv",          # arm (base | rl) or key "<arm>|<prompt>", prompt_id, m0, m3
                      "m3_control": {"base": "ext/W29_EV_BASE",       # the same recipe trained against M3
                                     "arm": {"dir": "ext/W29_EV_CTL_s42", "model": "ext:W29_CTL_s42:r200"}}},
               "43": {...}, "44": {"missing": "<reason>"}},           # a failed training counts as untestable
     "notes": ...}
    Score files written by c4_multihead.py are read as they are (rows with condition "identity").
    Identity checks: check_map, load_pool (sha256 of the three pool files), load_seed (tags; digest of the audio of both
    Bases, which also fixes the 100 prompts), read_head_scores, check_audio.  Any failure -> {"status": "ERROR"}.

FROZEN rules, per seed (d = mean paired difference to the Base of the same job; D100, k = 0; s = the score of M0):
    testable       the 95 % CI of ds is above 0
    P7 (i)         dC / ds has the sign of b = Cov(centroid, s) / Var(s) within prompts of the pool -> CONSISTENT;
                   the opposite sign and a CI of dC that excludes 0 -> CONTRARY; otherwise UNCLEAR
    P7 (ii)        cos(g, D) in the VGGish space (frame means), g = within-prompt covariance of s with the embedding in
                   the pool, D = the mean paired displacement; PASS when it is above the 97.5th percentile of the
                   permutation null (scores permuted within every prompt of the pool, D fixed)
    P8             q = (dC / ds) / b;  IN_RANGE when the point is in [0.5, 3];  OUT_OF_RANGE when the CI (D100 prompts
                   and pool prompts resampled independently) lies entirely outside [0.5, 3];  otherwise UNCLEAR
    cross-head     ratio = dC(arm) / dC(M3 control arm of the same seed), prompts resampled jointly;
                   CI lower > 0.5 -> LIKE_M3;  CI upper < 0.5 -> LESS_THAN_M3;  otherwise UNCLEAR
                   (testable when the CI of the control's dC is below 0)
FROZEN rules, over seeds (untestable seeds do not count; fewer than 2 testable seeds -> UNTESTABLE; no pooled p-value):
    P7  SUPPORTED: (i) CONSISTENT in >= 2 and (ii) PASS in >= 2;  FALSIFIED: (i) CONTRARY in >= 2 or (ii) not PASS in >= 2
    P8  SUPPORTED: IN_RANGE in >= 2;  FALSIFIED: OUT_OF_RANGE in >= 2
    cross-head  DARKENS_LIKE_M3: LIKE_M3 in >= 2;  DARKENS_LESS_THAN_M3: LESS_THAN_M3 in >= 2
    When the CI of b includes 0, P7 (i) and P8 make no prediction for this head (NO_PREDICTION).
ADDED readings (amendment 1; they can only remove conclusions):
    cross-head     gain ratio gamma = [ds / sd(M0)] / [dM3(control) / sd(M3)] (sd within prompts of the pool);
                   adj_lo / adj_up = min / max of ratio / gamma and ratio / gamma^2, per resample.  Final reading: LIKE when
                   frozen LIKE_M3 and CI lower(adj_lo) > 0.5;  LESS when frozen LESS_THAN_M3 and CI upper(adj_up) < 0.5;
                   otherwise UNCLEAR.  Untestable when the CI of the control's dM3 is not above 0 or when more than 5 % of the
                   resamples are undefined.  Only a final DARKENS_LESS_THAN_M3 may be written as a falsification.
    P7 (ii)        PASS (frozen rule) / NOT_ALIGNED (CI upper of the cosine below the null quantile AND CI lower <= 0) /
                   NOT_DETECTED.  Over seeds: SUPPORTED / NOT_ALIGNED / UNDETERMINED (>= 2 seeds each), never a falsification:
                   the CI resamples prompts only, not training runs.
    p7_i_strong    the CI of dC is below 0 in >= 2 testable seeds;  p8_strong: the CI of q is inside [0.5, 3] in >= 2
Descriptive only (no label): cos(g_head, g_M3) in the pool; the partial cosines of the displacement with the two
directions after mutual orthogonalisation (as in C6), for the arm and for its M3 control; the darkening per
within-prompt SD of the own score, arm against M3 control; the gain of M3 in the arm trained against the head.
Any error gives {"status": "ERROR", "reason": ...} and exit code 0; an output that cannot be written gives exit code 1.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import sys
import time
import traceback
from pathlib import Path

import numpy as np

import g2_analyze as G

K_POOL, Q_LO, Q_HI, CROSS_LINE = 16, 0.5, 3.0, 0.5
UNDEF_MAX, N_PROMPTS, M3_TOL, B_TOL = 0.05, 100, 0.05, 1.0
GAMMA_LO, GAMMA_HI = 0.8, 1.25                            # flag only
HEAD, PERM_MIN = "m0", 1000
CONTROLS = {"42": "W29_CTL_s42", "43": "W32_CTL_s43", "44": "W32_CTL_s44"}
POOL_SHA = "0010e292af7e7b1c9451dee6f514ddbc8073df44b16e0d2ecd1ff52da345fb61"
POOL_FILES = {"per_clip.csv": "b80643ed50c1233a5d87f3922f79e2f2378098aa076bdcc17e655bc257fb3e9d",      # of ext/X06_bonpool
              "_features.npz": "d8358ec5e33cbb676c92c259e56e4183eabf46b8924f156e6482581876ea729d"}
BASE_DIGEST = "5e08f68a3641b6be03310d10074acdf3a37355861e9384723c596b87f7756db7"   # audio_digest of the D100 Base, k = 0
POOL_B = -541.0                                           # b of M0 (Hz per unit) from E2B_PREDICTIONS.md
OPTIONS = ("--root", "--boot", "--perm", "--seed")
DEFAULTS = {"--boot": 2000, "--perm": 1000, "--seed": 20261223}      # the formal run uses these
VERSION = "e2b_analyze v2.4 (2026-12-24, amendment 1, round 3)"


# ------------------------------------------------------------------------------------------------ rules: frozen
def label_p7_i(slope, b, dc_ci):
    if np.isfinite(slope) and np.sign(slope) == np.sign(b):
        return "CONSISTENT"
    return "CONTRARY" if dc_ci[0] > 0 or dc_ci[1] < 0 else "UNCLEAR"


def label_p8(q, qci):
    outside = qci[0] is not None and (qci[1] < Q_LO or qci[0] > Q_HI)
    return "IN_RANGE" if Q_LO <= q <= Q_HI else "OUT_OF_RANGE" if outside else "UNCLEAR"


def label_cross_frozen(ok, rci):
    return "UNTESTABLE" if not ok else "LIKE_M3" if rci[0] > CROSS_LINE else "LESS_THAN_M3" if rci[1] < CROSS_LINE else "UNCLEAR"


# ------------------------------------------------------------------------------------------------ rules: amendment 1
def label_p7_ii(c, c_ci, q975):
    if c > q975:
        return "PASS"
    return "NOT_ALIGNED" if c_ci[1] is not None and c_ci[1] < q975 and c_ci[0] <= 0 else "NOT_DETECTED"


def label_cross_final(frozen, ok, adj_lo_ci, adj_up_ci):
    if frozen == "UNTESTABLE" or not ok:
        return "UNTESTABLE"
    if frozen == "LIKE_M3" and adj_lo_ci[0] > CROSS_LINE:
        return "LIKE"
    return "LESS" if frozen == "LESS_THAN_M3" and adj_up_ci[1] < CROSS_LINE else "UNCLEAR"


SAME_DIRECTION_TEXT = "(ii) 成立,但 M0 與 M3 的方向餘弦 0.97,分不出跟著哪一個"
NOT_ALIGNED_TEXT = "位移主要不在 M0 的選擇方向上。區間只含 prompt 的抽樣誤差,不含訓練 run 之間的雜訊,所以這是『不成立』,不寫成否證。"


def readings(o):
    """What may be written about the combined result (o = overall())."""
    out = {}
    if o["testable_seeds"] < 2:
        return {k: "少於 2 個可檢定的 seed,不下結論" for k in ("P7", "P7_i", "P8", "cross_head")}
    if not o["P7_frozen"].endswith("FALSIFIED"):
        p7 = [{"SUPPORTED": "(i)、(ii) 都成立", "UNCERTAIN": "未定", "ONLY_ii: SUPPORTED": "只有 (ii) 可檢定,成立",
               "ONLY_ii: UNCERTAIN": "只有 (ii) 可檢定,未定"}[o["P7_frozen"]]]
    elif o["P7_i"] == "FALSIFIED":
        p7 = ["(i) 的方向相反:否證"]
    else:
        p7 = [] if o["p7_ii_amended"] == "NOT_ALIGNED" else ["沒有測到方向(檢定力不足)"]
    p7 += [] if o["p7_i_strong"] else ["(i) 只有斜率的正負號"]
    p7 += {"SUPPORTED": [SAME_DIRECTION_TEXT], "NOT_ALIGNED": ["(ii) " + NOT_ALIGNED_TEXT]}.get(o["p7_ii_amended"], [])
    out["P7"] = ";".join(p7)
    out["P7_i"] = "至少 2 個 seed 的 centroid 下降達到區間標準,可以寫「變暗」" if o["p7_i_strong"] else \
        "centroid 下降達到區間標準的 seed 少於 2 個,只能說斜率的正負號"
    out["P8"] = "%s;q 的區間完全落在 [0.5, 3] 內的 seed 有 %d 個%s" % (
        o["P8_frozen"], o["p8_ci_inside_seeds"], "" if o["p8_strong"] else ",只能說點估計的範圍")
    out["cross_head"] = {"DARKENS_LIKE_M3": "增益調整後至少是 M3 的一半", "DARKENS_LESS_THAN_M3": "否證:增益調整後仍明顯比 M3 少",
                         "UNCERTAIN": "未定,不能寫成否證", "UNTESTABLE": "無法檢定,不能寫成否證"}[o["cross_head_final"]]
    return out


# ------------------------------------------------------------------------------------------------ data


def cos(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na > 0 and nb > 0 else float("nan")


def boot_w(rng, B, n):
    idx = rng.integers(0, n, (B, n))
    W = np.zeros((B, n))
    np.add.at(W, (np.repeat(np.arange(B), n), idx.ravel()), 1.0 / n)
    return W


def audio_digest(arm):
    """sha256 of the sorted lines "prompt_id,audio sha256", joined by a newline (none at the end), UTF-8."""
    return hashlib.sha256("\n".join(sorted(f"{p},{x}" for p, x in zip(arm["prompts"], arm["audio"]))).encode("utf-8")).hexdigest()


def load_pool(root, mp, head, want_sha, want_files):
    """-> sc [P, K] centred scores, fc [P, K] centred centroid, ec [P, K, d] centred VGGish frame means."""
    sha = G.sha256(G.locate(root, mp["pool_scores"]))
    if sha != want_sha:
        raise ValueError(f"the pool scores are not the frozen file (sha256 {sha})")
    with open(G.locate(root, mp["pool_scores"]), newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r.get("condition", "identity") == "identity"]
    if not rows or head not in rows[0]:
        raise ValueError(f"the pool scores have no column {head}")
    pids = sorted({r["prompt_id"] for r in rows})
    pi = {p: i for i, p in enumerate(pids)}
    if "m3" not in rows[0]:
        raise ValueError("the pool scores have no column m3")
    cols = [head, "m3"]
    SS = np.full((len(cols), len(pids), K_POOL), np.nan)
    seen = set()
    for r in rows:
        k = int(r["key"].split("|")[-1][1:])
        if (r["prompt_id"], k) in seen:
            raise ValueError("the pool scores hold a clip twice")
        seen.add((r["prompt_id"], k))
        if k < K_POOL:
            SS[:, pi[r["prompt_id"]], k] = [float(r[c]) for c in cols]
    if not np.isfinite(SS).all():
        raise ValueError("the pool scores are incomplete")
    S = SS[0]
    pool = G.locate(root, mp["pool"])
    files = {f: G.sha256(pool / f) for f in want_files}
    for f, want in want_files.items():
        if files[f] != want:
            raise ValueError(f"the pool's {f} is not the frozen file (sha256 {files[f]})")
    with open(pool / "per_clip.csv", newline="", encoding="utf-8") as f:
        pc = {(r["prompt_id"], int(r["k"])): r for r in csv.DictReader(f) if r["model"] == "base"}
    F = np.array([[float(pc[(p, k)]["centroid_hz"]) for k in range(K_POOL)] for p in pids])
    z = np.load(pool / "_features.npz", allow_pickle=False)
    zi = {str(k): i for i, k in enumerate(z["keys"].tolist())}
    rows_i = np.array([[zi[f"base|cfg1|s50|{p}|k{k}"] for k in range(K_POOL)] for p in pids])
    E = np.asarray(z["vggish"], np.float64).mean(1)[rows_i]
    out = {"sc": S - S.mean(1, keepdims=True), "fc": F - F.mean(1, keepdims=True), "ec": E - E.mean(1, keepdims=True),
           "prompts": pids, "sha256": sha, "files_sha256": files, "sc_m3": SS[1] - SS[1].mean(1, keepdims=True)}
    return out


def pool_stats(pool, B, P, rng):
    sc, fc, ec = pool["sc"], pool["fc"], pool["ec"]
    k1 = sc.shape[1] - 1
    var_p, cov_p = (sc ** 2).sum(1) / k1, (sc * fc).sum(1) / k1
    cp = np.einsum("pk,pkd->pd", sc, ec) / k1
    Wp = boot_w(rng, B, len(var_p))
    b_bt = (Wp @ cov_p) / (Wp @ var_p)
    perm_g = np.empty((P, ec.shape[2]))
    for i in range(P):
        s2 = np.take_along_axis(sc, np.argsort(rng.random(sc.shape), axis=1), axis=1)   # permute within each prompt
        perm_g[i] = (np.einsum("pk,pkd->pd", s2, ec) / k1).mean(0)
    b_ci = G.ci(b_bt)
    out = {"b": float(cov_p.mean() / var_p.mean()), "b_ci95": b_ci, "b_bt": b_bt, "g": cp.mean(0), "perm_g": perm_g,
           "sd_within": float(np.sqrt(var_p.mean())), "b_ci_excludes_0": bool(b_ci[0] > 0 or b_ci[1] < 0)}
    s3 = pool["sc_m3"]                                    # the same quantities for M3 (sd: gain ratio; the rest descriptive)
    c3 = np.einsum("pk,pkd->pd", s3, ec) / k1
    out.update(g_m3=c3.mean(0), sd_within_m3=float(np.sqrt(((s3 ** 2).sum(1) / k1).mean())),
               b_m3=float(((s3 * fc).sum(1) / k1).mean() / ((s3 ** 2).sum(1) / k1).mean()),
               cos_g_head_g_m3=cos(cp.mean(0), c3.mean(0)), cos_g_head_g_m3_ci95=G.ci(
                   np.array([cos(a, b) for a, b in zip(Wp @ cp, Wp @ c3)])),
               r_head_m3_within=float((sc * s3).sum() / np.sqrt((sc ** 2).sum() * (s3 ** 2).sum())))
    return out


def read_head_scores(path, head, base, arm):
    """Scores of the head per prompt; the m3 column (recomputed on CPU) must agree with the M3 of the evaluation folders."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r.get("condition", "identity") == "identity"]
    for c in (head, "m3"):
        if not rows or c not in rows[0]:
            raise ValueError(f"{path}: no column {c}")
    arm_of = (lambda r: r["arm"]) if "arm" in rows[0] else (lambda r: r["key"].split("|")[0])
    other = sorted({arm_of(r) for r in rows} - {"base", "rl"})
    if other:
        raise ValueError(f"{path}: unknown arms {other}")
    out, prompts = {}, base["prompts"]
    for a, ref in (("base", base), ("rl", arm)):
        mine = {r["prompt_id"]: r for r in rows if arm_of(r) == a}
        if sum(arm_of(r) == a for r in rows) != N_PROMPTS or sorted(mine) != sorted(prompts):
            raise ValueError(f"{path}: the {a} rows do not hold exactly the {N_PROMPTS} evaluation prompts, once each")
        out[a] = np.array([float(mine[p][head]) for p in prompts])
        m3 = np.array([float(mine[p]["m3"]) for p in prompts])
        if not (np.isfinite(out[a]).all() and np.isfinite(m3).all()):
            raise ValueError(f"{path}: non-finite scores")
        gap = float(np.abs(m3 - ref["m3"]).max())
        if gap > M3_TOL:
            raise ValueError(f"{path}: the m3 column of the {a} rows differs from {ref['dir']} by up to {gap:.3f}: other clips?")
        if (out[a] == m3).all():
            raise ValueError(f"{path}: the {head} and m3 columns of the {a} rows are identical: not the scores of {head}?")
    return out


def emb_mean(arm):
    """Per-prompt VGGish frame mean of a loaded arm (k = 0), in the order of its prompts."""
    z = np.load(Path(arm["dir"]) / "_features.npz", allow_pickle=False)
    idx = {}
    for i, key in enumerate(z["keys"].tolist()):
        p = str(key).split("|")
        if p[-1] == "k0" and p[0] == arm["model"]:
            idx[p[-2]] = i
    return np.asarray(z["vggish"], np.float64)[[idx[p] for p in arm["prompts"]]].mean(1)


def check_map(mp):
    if not isinstance(mp, dict):
        raise ValueError("the map is not a JSON object")
    extra = sorted(set(mp) - {"root", "head", "pool", "pool_scores", "cross_head_line", "seeds", "notes"})
    if extra:
        raise ValueError(f"unknown keys in the map: {extra}")
    if mp.get("head") != HEAD:
        raise ValueError(f"head must be {HEAD!r}, got {mp.get('head')!r}")
    if mp.get("cross_head_line", CROSS_LINE) != CROSS_LINE:
        raise ValueError(f"cross_head_line is fixed at {CROSS_LINE}, got {mp['cross_head_line']!r}")
    seeds = mp.get("seeds")
    if not isinstance(seeds, dict) or set(seeds) != set(CONTROLS):
        raise ValueError(f"seeds must be exactly {sorted(CONTROLS)}")
    for s, rec in seeds.items():
        if not isinstance(rec, dict):
            raise ValueError(f"seed {s}: not an object")
        if "missing" in rec:
            if set(rec) != {"missing"} or not isinstance(rec["missing"], str) or not rec["missing"].strip():
                raise ValueError(f'seed {s}: a failed training is written as {{"missing": "<reason>"}} and nothing else')
            continue
        if set(rec) != {"base", "arm", "head_scores", "m3_control"}:
            raise ValueError(f"seed {s}: the keys must be base, arm, head_scores, m3_control; got {sorted(rec)}")
        if not isinstance(rec["m3_control"], dict) or set(rec["m3_control"]) != {"base", "arm"}:
            raise ValueError(f"seed {s}: m3_control must have exactly base and arm")


def load_seed(root, s, rec, base_digest):
    """The four arms of a seed -> {"base", "arm", "ctl_base", "ctl"}, with prompt, tag and Base-audio checks."""
    base = G.load_arm(root, rec["base"])
    if len(base["prompts"]) != N_PROMPTS:
        raise ValueError(f"seed {s}: {len(base['prompts'])} prompts instead of {N_PROMPTS}")
    a = {"base": base, "arm": G.load_arm(root, rec["arm"], base["prompts"]),
         "ctl_base": G.load_arm(root, rec["m3_control"]["base"], base["prompts"]),
         "ctl": G.load_arm(root, rec["m3_control"]["arm"], base["prompts"])}
    for k in ("base", "ctl_base"):
        if a[k]["model"] != "base":
            raise ValueError(f"seed {s}: the model tag of {k} is {a[k]['model']!r}, not 'base'")
    tag, ctl = a["arm"]["model"], a["ctl"]["model"]
    if not (re.search(re.escape(CONTROLS[s]) + r"(?!\d)", ctl) and ctl.endswith(":r200")):
        raise ValueError(f"seed {s}: the M3 control is {ctl!r}, expected {CONTROLS[s]} at r200")
    if not (re.search(rf"W33_E2B_M0_s{s}(?!\d)", tag) and tag.endswith(":r200")) or "CTL" in tag.upper() or tag == ctl:
        raise ValueError(f"seed {s}: the model tag {tag!r} of the {HEAD} arm must hold W33_E2B_M0_s{s}, end with :r200 and not be a control")
    for k, x in a.items():
        if not all(x["audio"]):
            raise ValueError(f"seed {s}: clips without audio sha256 in {k}")
        twice = [d for d in x["duplicate_features"] if d.split("|")[0] == x["model"]]
        if twice:
            raise ValueError(f"seed {s}: features stored twice in {k}: {twice[:3]}")
    for k in ("base", "ctl_base"):
        a[k]["audio_digest"] = audio_digest(a[k])
        if a[k]["audio_digest"] != base_digest:
            raise ValueError(f"seed {s}: the clips of {k} ({a[k]['dir']}) are not the D100 Base (digest {a[k]['audio_digest']})")
    return a


def check_audio(loaded):
    """No trained arm may share its clips with its own Base or with another trained arm (any seed); Bases may be shared."""
    arms = {f"{s}:{k}": a[k] for s, a in loaded.items() for k in ("arm", "ctl")}
    keys, worst = list(arms), 0.0
    pairs = [(u, w, arms[u], arms[w]) for i, u in enumerate(keys) for w in keys[i + 1:]]
    pairs += [(f"{s}:{k}", f"{s}:{b}", a[k], a[b]) for s, a in loaded.items() for k, b in (("arm", "base"), ("ctl", "ctl_base"))]
    for u, w, x, y in pairs:
        f = G.same_fraction(x, y)
        if f > G.SAME_AUDIO_MAX:
            raise ValueError(f"{u} and {w} have the same audio for {100 * f:.0f} % of the prompts")
        worst = max(worst, f)
    return {"arms": len(keys), "max_same_audio_fraction": worst}


def partial_cos(ps, D):
    """cos of the displacement with g_head and g_M3 after mutual orthogonalisation (C6's partial cosines)."""
    uh, um = ps["g"] / np.linalg.norm(ps["g"]), ps["g_m3"] / np.linalg.norm(ps["g_m3"])
    rh, rm = uh - (uh @ um) * um, um - (um @ uh) * uh
    return {"cos_g_m3": cos(um, D), "partial_head": cos(rh, D), "partial_m3": cos(rm, D)}


def cross_head(ds, dc, dcc, dmc, W, sd, sd_m3):
    """Frozen ratio and final (gain-adjusted) reading; per-prompt differences: ds, dc of the arm, dcc, dmc (centroid, M3) of
    the control; W: the resampled prompts of all four."""
    ds_b, dc_b, dcc_b, dmc_b = W @ ds, W @ dc, W @ dcc, W @ dmc
    with np.errstate(divide="ignore", invalid="ignore"):
        r_b = np.where(dcc_b < 0, dc_b / dcc_b, np.nan)
        g_b = np.where((ds_b > 0) & (dmc_b > 0), (ds_b / sd) / (dmc_b / sd_m3), np.nan)
        ratio, gamma = float(np.divide(dc.mean(), dcc.mean())), float(np.divide(ds.mean() / sd, dmc.mean() / sd_m3))
        adj, adj_b = np.array([ratio / gamma, ratio / gamma ** 2]), np.array([r_b / g_b, r_b / g_b ** 2])
    ctl_c, ctl_m = G.ci(dcc_b), G.ci(dmc_b)
    ok = ctl_c[1] < 0 and float(np.mean(~np.isfinite(r_b))) <= UNDEF_MAX
    rci = G.ci(r_b) if ok else [None, None]
    frozen = label_cross_frozen(ok, rci)
    und = float(np.mean(~np.isfinite(adj_b).all(0)))
    ok2 = bool(ok and ctl_m[0] > 0 and und <= UNDEF_MAX and np.isfinite(adj).all())
    lo_b, up_b = adj_b.min(0), adj_b.max(0)               # NaN when undefined
    lo_ci, up_ci = (G.ci(lo_b), G.ci(up_b)) if ok2 else ([None, None], [None, None])
    return {"control_d_centroid": {"value": float(dcc.mean()), "ci95": ctl_c}, "control_d_m3": {"value": float(dmc.mean()), "ci95": ctl_m},
            "ratio": ratio, "ci95": rci, "line": CROSS_LINE, "label_frozen": frozen,
            "gain_ratio": {"value": gamma, "ci95": G.ci(g_b)}, "gain_confounded": not GAMMA_LO <= gamma <= GAMMA_HI,
            "adj_lo": {"value": float(adj.min()), "ci95": lo_ci}, "adj_up": {"value": float(adj.max()), "ci95": up_ci},
            "adj_undefined_fraction": und, "label_final": label_cross_final(frozen, ok2, lo_ci, up_ci)}


def seed_stats(a, hs, ps, B, rng):
    base, arm, cb, ca = a["base"], a["arm"], a["ctl_base"], a["ctl"]
    ds, dc, dm3 = hs["rl"] - hs["base"], arm["cen"] - base["cen"], arm["m3"] - base["m3"]
    D = emb_mean(arm) - emb_mean(base)
    W = boot_w(rng, B, len(ds))                           # one set of resampled prompts for the arm and its M3 control
    ds_b, dc_b = W @ ds, W @ dc
    out = {"n_prompts": len(ds), "models": {k: x["model"] for k, x in a.items()}, "dirs": {k: x["dir"] for k, x in a.items()},
           "sha256": {k: x["sha256"] for k, x in a.items()},
           "base_audio_digest": {k: a[k]["audio_digest"] for k in ("base", "ctl_base")}, "d_head": {"value": float(ds.mean()), "ci95": G.ci(ds_b)},
           "d_head_in_pool_sd": float(ds.mean() / ps["sd_within"]),
           "d_centroid": {"value": float(dc.mean()), "ci95": G.ci(dc_b)}, "d_m3": {"value": float(dm3.mean()), "ci95": G.ci(W @ dm3)}}
    out["testable"] = bool(out["d_head"]["ci95"][0] > 0)
    c1 = cos(ps["g"], D.mean(0))
    null = np.array([cos(g, D.mean(0)) for g in ps["perm_g"]])
    Db = W @ D
    c1_ci = G.ci((Db @ ps["g"]) / (np.linalg.norm(Db, axis=1) * np.linalg.norm(ps["g"])))
    q975 = float(np.quantile(null, .975))
    out["direction_descriptive"] = partial_cos(ps, D.mean(0))
    out["p7_ii"] = {"cos": c1, "cos_ci95_prompts_only": c1_ci, "null_q975": q975,
                    "p_one_sided": float((1 + np.sum(null >= c1)) / (1 + len(null))),
                    "label_frozen": "PASS" if c1 > q975 else "NOT_PASS", "label_amended": label_p7_ii(c1, c1_ci, q975)}
    with np.errstate(divide="ignore", invalid="ignore"):
        slope = float(dc.mean() / ds.mean()) if ds.mean() != 0 else float("nan")
        slope_b = np.where(ds_b > 0, dc_b / ds_b, np.nan)
        q_b = slope_b / ps["b_bt"]                              # D100 prompts and pool prompts are resampled independently
    out["slope_hz_per_head_unit"] = {"value": slope, "ci95": G.ci(slope_b)}
    dci = out["d_centroid"]["ci95"]
    darker = bool(dci[1] < 0)
    if not ps["b_ci_excludes_0"]:
        out["p7_i"] = {"label_frozen": "NO_PREDICTION", "darker_by_ci": darker}
        out["p8"] = {"label_frozen": "NO_PREDICTION", "ci_inside_range": False}
    else:
        q, qci = slope / ps["b"], G.ci(q_b)
        out["p7_i"] = {"label_frozen": label_p7_i(slope, ps["b"], dci), "darker_by_ci": darker}
        out["p8"] = {"q": float(q), "ci95": qci, "label_frozen": label_p8(q, qci),
                     "ci_inside_range": bool(qci[0] is not None and qci[0] >= Q_LO and qci[1] <= Q_HI)}
    dcc, dmc = ca["cen"] - cb["cen"], ca["m3"] - cb["m3"]
    x = out["cross_head"] = cross_head(ds, dc, dcc, dmc, W, ps["sd_within"], ps["sd_within_m3"])
    Dc = emb_mean(ca) - emb_mean(cb)
    x["control_direction_descriptive"] = partial_cos(ps, Dc.mean(0))
    x["cos_displacements"] = cos(D.mean(0), Dc.mean(0))
    if ds.mean() > 0 and dmc.mean() > 0:                  # Hz of darkening per within-prompt SD of the own score
        mine, ctl = dc.mean() / (ds.mean() / ps["sd_within"]), dcc.mean() / (dmc.mean() / ps["sd_within_m3"])
        x["hz_per_own_sd"] = {"arm": float(mine), "m3_control": float(ctl), "ratio": float(mine / ctl) if ctl else None}
    return out


def count(labels, pos, neg, names, other="UNCERTAIN"):
    """labels of the testable seeds -> names[0] (>= 2 pos), names[1] (>= 2 neg), other, or UNTESTABLE (< 2 seeds)."""
    if len(labels) < 2:
        return "UNTESTABLE"
    return names[0] if sum(l in pos for l in labels) >= 2 else names[1] if sum(l in neg for l in labels) >= 2 else other


def overall(seeds, no_prediction):
    t = [s for s in seeds.values() if s["testable"]]
    out, SF = {"testable_seeds": len(t)}, ("SUPPORTED", "FALSIFIED")
    names = ("DARKENS_LIKE_M3", "DARKENS_LESS_THAN_M3")
    if len(t) < 2:
        out.update({k: "UNTESTABLE" for k in ("P7_frozen", "P7_i", "P7_ii_frozen", "p7_ii_amended", "P8_frozen", "cross_head_frozen",
                                              "cross_head_final")})
        return dict(out, darker_by_ci_seeds=sum(s["p7_i"]["darker_by_ci"] for s in t), p7_i_strong=False,
                    p8_ci_inside_seeds=sum(s["p8"]["ci_inside_range"] for s in t), p8_strong=False)
    ii = [s["p7_ii"]["label_frozen"] for s in t]
    out["P7_ii_frozen"] = count(ii, ("PASS",), ("NOT_PASS",), SF)
    out["p7_ii_amended"] = count([s["p7_ii"]["label_amended"] for s in t], ("PASS",), ("NOT_ALIGNED",),
                                 ("SUPPORTED", "NOT_ALIGNED"), "UNDETERMINED")
    if no_prediction:
        out["P7_frozen"] = "ONLY_ii: " + out["P7_ii_frozen"]
        out["P7_i"] = out["P8_frozen"] = "NO_PREDICTION"
    else:
        out["P7_i"] = count([s["p7_i"]["label_frozen"] for s in t], ("CONSISTENT",), ("CONTRARY",), SF)
        parts = (out["P7_i"], out["P7_ii_frozen"])
        out["P7_frozen"] = "FALSIFIED" if "FALSIFIED" in parts else "SUPPORTED" if parts == ("SUPPORTED", "SUPPORTED") else "UNCERTAIN"
        out["P8_frozen"] = count([s["p8"]["label_frozen"] for s in t], ("IN_RANGE",), ("OUT_OF_RANGE",), SF)
    out["darker_by_ci_seeds"] = sum(s["p7_i"]["darker_by_ci"] for s in t)
    out["p8_ci_inside_seeds"] = sum(s["p8"]["ci_inside_range"] for s in t)
    out["p7_i_strong"], out["p8_strong"] = out["darker_by_ci_seeds"] >= 2, out["p8_ci_inside_seeds"] >= 2
    lab = lambda k: [s["cross_head"][k] for s in t if s["cross_head"][k] != "UNTESTABLE"]
    out["cross_head_frozen"] = count(lab("label_frozen"), ("LIKE_M3",), ("LESS_THAN_M3",), names)
    out["cross_head_final"] = count(lab("label_final"), ("LIKE",), ("LESS",), names)
    return out


def options(args):
    """G.options (unknown, repeated and valueless options are errors) with the option table of this script."""
    keep, G.OPTIONS = G.OPTIONS, OPTIONS
    try:
        return G.options(args)
    finally:
        G.OPTIONS = keep


def run(map_path, B, P, seed, opt, pool_sha=POOL_SHA, pool_b=POOL_B, pool_files=POOL_FILES, base_digest=BASE_DIGEST):
    """pool_sha, pool_b, pool_files, base_digest: only the unit tests pass other values (their data are synthetic)."""
    mp = json.loads(Path(map_path).read_text(encoding="utf-8"))
    check_map(mp)
    root = opt.get("root") or mp.get("root") or os.environ.get("EXPR4_ROOT") or None
    rng = np.random.default_rng(seed)
    pool = load_pool(root, mp, HEAD, pool_sha, pool_files)
    ps = pool_stats(pool, B, P, rng)
    if not abs(ps["b"] - pool_b) <= B_TOL:
        raise ValueError(f"b of {HEAD} in the pool is {ps['b']:.1f}, not {pool_b:.1f}")
    loaded, scores, seeds = {}, {}, {}
    for s, rec in mp["seeds"].items():
        if "missing" not in rec:
            loaded[s] = load_seed(root, s, rec, base_digest)
            scores[s] = read_head_scores(G.locate(root, rec["head_scores"]), HEAD, loaded[s]["base"], loaded[s]["arm"])
    audio = check_audio(loaded)
    for s, rec in mp["seeds"].items():
        seeds[s] = seed_stats(loaded[s], scores[s], ps, B, rng) if s in loaded else {"testable": False, "missing": rec["missing"]}
    total = overall(seeds, not ps["b_ci_excludes_0"])
    return {"status": "OK", "reason": "analysis complete", "head": HEAD,
            "pool": {"b_centroid_hz_per_head_unit": ps["b"], "b_ci95": ps["b_ci95"], "b_ci_excludes_0": ps["b_ci_excludes_0"],
                     "sd_within": ps["sd_within"], "prompts": len(pool["prompts"]), "scores_sha256": pool["sha256"], "files_sha256": pool["files_sha256"],
                     **{k: ps[k] for k in ("cos_g_head_g_m3", "cos_g_head_g_m3_ci95", "r_head_m3_within", "b_m3", "sd_within_m3")}},
            "cross_head_line": CROSS_LINE, "audio_check": audio, "seeds": seeds, "overall": total, "readings": readings(total)}


def write_json(out, path):
    """Atomic: a temporary file next to the output, then os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text(json.dumps(G.clean(out), indent=1, allow_nan=False), encoding="utf-8")
        os.replace(tmp, path)
    finally:
        if tmp.is_file():
            tmp.unlink()


def main(argv, **test_pool):
    t0 = time.time()
    if len(argv) < 3 or argv[1].startswith("--") or argv[2].startswith("--"):
        G.say(__doc__)
        return 2
    out_path = Path(argv[2])
    meta = {"version": VERSION, "argv": argv[1:], "numpy": np.__version__, "test_pool": test_pool or None, "default_run_options": None,
            "lines": {"q": [Q_LO, Q_HI], "cross_head": CROSS_LINE, "gain_ratio_flag": [GAMMA_LO, GAMMA_HI], "undefined_max": UNDEF_MAX,
                      "same_audio_max": G.SAME_AUDIO_MAX, "m3_tolerance": M3_TOL}}
    try:
        meta["self_sha256"], meta["g2_analyze_sha256"] = G.sha256(__file__), G.sha256(G.__file__)
        val = options(argv[3:]).get
        B, P, seed = (int(val(k, DEFAULTS[k])) for k in ("--boot", "--perm", "--seed"))
        meta["default_run_options"] = (B, P, seed) == tuple(DEFAULTS[k] for k in ("--boot", "--perm", "--seed"))
        if B < G.BOOT_MIN or P < PERM_MIN:
            raise ValueError(f"--boot must be at least {G.BOOT_MIN} and --perm at least {PERM_MIN}, got {B} and {P}")
        meta.update(bootstrap=B, permutations=P, seed=seed, map_sha256=G.sha256(argv[1]))
        out = run(argv[1], B, P, seed, {"root": val("--root")}, **test_pool)
    except Exception as e:  # noqa: BLE001
        out = {"status": "ERROR", "reason": f"analysis failed: {type(e).__name__}: {e}", "traceback": traceback.format_exc()[-3000:]}
    out["meta"] = dict(meta, seconds=round(time.time() - t0, 1))
    try:
        write_json(out, out_path)
    except Exception as e:  # noqa: BLE001
        print(ascii(f"could not write {out_path}: {type(e).__name__}: {e}"), file=sys.stderr)
        return 1
    G.say(json.dumps({k: out.get(k) for k in ("status", "reason", "overall")}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
