"""C5, P1-A, P1-B, P0-C (--part main) and P2 early warning (--part p2) on C1 / C2 / C4 outputs (ANALYSIS_PREREG.md).

    python analysis.py --root <EXPR4_ROOT> --out <OUT> --part main|p2 [--tables DIR]

Reads <OUT>/c1/RUN_MANIFEST.csv, <OUT>/c2/{clips,features,c2_pairs_wide*}.csv, <OUT>/c4/{curve_summary.csv,
curves_wide.csv.gz}, and the report-pipeline tables (default: newest <SHARED>/expr4_report_auto/out/*/tables found
next to <EXPR4_ROOT>, or --tables) for D100 dFAD / dCLAP / dKL with 95 % CIs.  Writes <OUT>/analysis/*.csv.
Every number is descriptive; labels are attached in the summary (CPU_ANALYSIS_RESULTS.md).
"""
from __future__ import annotations

import argparse
import csv
import gzip
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import stats_util as SU  # noqa: E402

CI_RE = re.compile(r"^\s*([+-]?[\d.]+(?:e[+-]?\d+)?)\s*\[\s*([+-]?[\d.]+(?:e[+-]?\d+)?)\s*,\s*([+-]?[\d.]+(?:e[+-]?\d+)?)\s*\]")


def fnum(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def rd(p):
    p = Path(p)
    return list(csv.DictReader(open(p, newline=""))) if p.is_file() else []


def wr(p, rows, cols=None):
    if cols is None:
        cols = []
        for r in rows:
            for k in r:
                if k not in cols:
                    cols.append(k)
    cols = cols or ["empty"]
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def parse_ci(s):
    m = CI_RE.match(s or "")
    return tuple(float(x) for x in m.groups()) if m else (fnum(s), None, None)


def find_tables(root: Path, given):
    if given:
        return Path(given)
    base = root.parent / "expr4_report_auto" / "out"
    latest = base / "LATEST"
    if latest.is_dir() and (latest / "tables").is_dir():
        return latest / "tables"
    if latest.is_file():
        q = base / latest.read_text().strip() / "tables"
        if q.is_dir():
            return q
    cands = sorted(p for p in base.glob("2*/tables") if p.is_dir())
    return cands[-1] if cands else None


def report_deltas(tdir):
    """{registry key: {dFAD, dFAD_lo, dFAD_hi, dCLAP..., dKL..., dM3..., GQ, table}} from every table with a key."""
    out = {}
    if not tdir:
        return out
    for f in sorted(Path(tdir).glob("*.csv")):
        rows = rd(f)
        if not rows or "key" not in rows[0]:
            continue
        for r in rows:
            k = r["key"]
            rec = out.setdefault(k, {"table": f.stem})
            for met in ("FAD", "CLAP", "KL", "M3"):
                col = next((c for c in (f"d{met}_95CI", f"vsBase_d{met}_95CI") if c in r and r[c]), None)
                if col and f"d{met}" not in rec:
                    m, lo, hi = parse_ci(r[col])
                    if m is not None:
                        rec.update({f"d{met}": m, f"d{met}_lo": lo, f"d{met}_hi": hi})
            gq = r.get("GQ") or r.get("GQ_vs_Base")
            if gq and "GQ" not in rec:
                rec["GQ"] = gq
    return out


def method_of(r, man):
    s = (r.get("method") or "").lower()
    lab = (r.get("label") or "").lower()
    # the arm label decides first: some eval items (X01_cfg_1v7, X09_rep_evd, P2_WS2_rep_evd) hold both methods
    if "ddpo" in lab:
        return "ddpo"
    if "nft" in lab or "rsf" in lab or "rub" in lab or "ar-" in lab or "ar2" in lab:
        return "nft"
    if "ddpo" in s:
        return "ddpo"
    if "nft" in s:
        return "nft"
    return s or "other"


def spearman_matrix(cells, variables, stratum, fdr_vars, n_boot=SU.N_BOOT, n_perm=2000, approx_ci=False):
    """Pairwise Spearman over cells.  Cell-level: percentile bootstrap CI over cells + permutation p (vectorized on
    ranks).  approx_ci=True (large clip-level n): Bonett-Wright Fisher-z interval, no permutation p."""
    rows = []
    for i, x in enumerate(variables):
        for y in variables[i + 1:]:
            xs = [fnum(c.get(x)) for c in cells]
            ys = [fnum(c.get(y)) for c in cells]
            pr = [(a, b) for a, b in zip(xs, ys) if a is not None and b is not None]
            if len(pr) < 6:
                rows.append({"stratum": stratum, "x": x, "y": y, "n_cells": len(pr), "rho": "", "lo": "", "hi": "",
                             "note": "fewer than 6 cells: not interpreted"})
                continue
            a, b = np.array(pr).T
            if approx_ci:
                rho = SU.spearman(a, b)
                n = len(a)
                se = math.sqrt((1 + rho * rho / 2) / (n - 3)) if n > 3 else math.nan
                z = math.atanh(max(min(rho, 0.999999), -0.999999))
                rows.append({"stratum": stratum, "x": x, "y": y, "n_cells": n, "rho": rho,
                             "lo": math.tanh(z - 1.96 * se), "hi": math.tanh(z + 1.96 * se),
                             "note": "Bonett-Wright approx CI; clips are not independent (shared prompts)"})
                continue
            rho, lo, hi = SU.spearman_ci(a, b, n_boot=n_boot)
            if not np.isfinite(rho):
                rows.append({"stratum": stratum, "x": x, "y": y, "n_cells": len(pr), "rho": "", "lo": "", "hi": "",
                             "note": "constant variable in stratum: rho undefined, excluded from BH"})
                continue
            ra, rb = SU.rankdata(a), SU.rankdata(b)
            ra = (ra - ra.mean()) / (ra.std() + 1e-12)
            rb = (rb - rb.mean()) / (rb.std() + 1e-12)
            rng = np.random.default_rng(SU.SEED)
            idx = np.argsort(rng.random((n_perm, len(rb))), axis=1)
            perm = (rb[idx] @ ra) / len(ra)
            p = (np.sum(np.abs(perm) >= abs(rho) - 1e-12) + 1) / (n_perm + 1)
            rows.append({"stratum": stratum, "x": x, "y": y, "n_cells": len(pr), "rho": rho, "lo": lo, "hi": hi,
                         "perm_p": p, "in_fdr_family": int(x in fdr_vars and y in fdr_vars), "note": ""})
    fam = [r for r in rows if r.get("in_fdr_family") == 1]
    if fam:
        q = SU.bh_fdr([r["perm_p"] for r in fam])
        for r, qq in zip(fam, q):
            r["bh_q"] = qq
    return rows


def pareto(cells, xk, yk, maximize_x=True, minimize_y=True):
    pts = [(c, fnum(c.get(xk)), fnum(c.get(yk))) for c in cells]
    pts = [(c, x, y) for c, x, y in pts if x is not None and y is not None]
    flags = {}
    for c, x, y in pts:
        dom = False
        for c2, x2, y2 in pts:
            if c2 is c:
                continue
            bx = x2 >= x if maximize_x else x2 <= x
            by = y2 <= y if minimize_y else y2 >= y
            sx = x2 > x if maximize_x else x2 < x
            sy = y2 < y if minimize_y else y2 > y
            if bx and by and (sx or sy):
                dom = True
                break
        flags[c["comp_id"]] = int(not dom)
    return flags


def part_main(root, out, tdir):
    A = out / "analysis"
    A.mkdir(parents=True, exist_ok=True)
    man = {r["id"]: r for r in rd(out / "c1" / "RUN_MANIFEST.csv")}
    wide = rd(out / "c2" / "c2_pairs_wide.csv")
    rep = report_deltas(tdir)
    log = [f"report tables: {tdir}", f"report keys with deltas: {len(rep)}"]

    # 1. feature validation against recorded per_clip spectral columns
    feats = {r["path"]: r for r in rd(out / "c2" / "features.csv") if not r["error"]}
    val = defaultdict(list)
    for r in rd(out / "c2" / "clips.csv"):
        f = feats.get(r["path"])
        if not f or r["fmt"] not in ("score", "p3"):
            continue
        for mine, rec in (("centroid_hz", "centroid_hz"), ("rolloff85_hz", "rolloff85_hz"), ("hf4k_ratio", "hf_ratio")):
            a, b = fnum(f.get(mine)), fnum(r.get(rec))
            if a is not None and b is not None:
                val[mine].append((a, b))
    fv = []
    for k, pr in val.items():
        a, b = np.array(pr).T
        fv.append({"feature": k, "n_clip_rows": len(a), "max_abs_diff": float(np.max(np.abs(a - b))),
                   "median_abs_diff": float(np.median(np.abs(a - b))), "pearson": float(np.corrcoef(a, b)[0, 1])})
    wr(A / "feature_validation.csv", fv)

    # 2. C5 cells: D100 registry comparisons + report dFAD
    cells = []
    for r in wide:
        if r["family"] != "d100" or r["status"] != "ok":
            continue
        key = r["key"]
        c = dict(r)
        c.update(rep.get(key, {}))
        c["method2"] = method_of(r, man)
        c["primary"] = int(not (key.endswith("_u600") or "raw" in key))
        cells.append(c)
    wr(A / "c5_cells.csv", cells)
    V = ["d_m3", "dFAD", "d_clap", "d_centroid_hz", "d_lufs", "d_fade2_db"]
    EXTRA = ["d_kl_passt", "d_hf4k_ratio", "d_rolloff85_hz", "d_crest_db"]
    prim = [c for c in cells if c["primary"]]
    corr = []
    for name, sel in (("all", prim), ("gen_1.5", [c for c in prim if c["generator"] != "v1"]),
                      ("nft", [c for c in prim if c["method2"] == "nft"]),
                      ("ddpo", [c for c in prim if c["method2"] == "ddpo"])):
        corr += spearman_matrix(sel, V + EXTRA, name, V)
    wr(A / "c5_spearman.csv", corr)
    inter = defaultdict(list)
    for c in prim:
        inter[(c["generator"], c["method2"], c["card"], c["group"])].append(c)
    it = []
    for (g, m, cd, grp), cs in sorted(inter.items()):
        row = {"generator": g, "method": m, "card": cd, "group": grp, "n_cells": len(cs)}
        for v in V + ["d_kl_passt"]:
            xs = [fnum(c.get(v)) for c in cs if fnum(c.get(v)) is not None]
            row[f"mean_{v}"] = float(np.mean(xs)) if xs else ""
            row[f"min_{v}"] = float(np.min(xs)) if xs else ""
            row[f"max_{v}"] = float(np.max(xs)) if xs else ""
        it.append(row)
    wr(A / "c5_interactions.csv", it)

    # 2b. "hack moves elsewhere": every arm vs its own base (same prompts, same card), all families with features
    ELSE = [("lufs", "loudness LUFS"), ("rms_dbfs", "RMS dBFS"), ("crest_db", "crest dB"),
            ("env_std_db", "1-s envelope SD dB (dynamics)"), ("hf4k_ratio", "energy > 4 kHz"),
            ("band_gt6k", "energy > 6 kHz"), ("rolloff85_hz", "rolloff 85 %"), ("rolloff95_hz", "rolloff 95 %"),
            ("centroid_hz", "centroid"), ("fade2_db", "last-2-s fade dB"), ("head2_db", "first-2-s level dB"),
            ("env_slope_db_s", "envelope slope dB/s"), ("flatness", "spectral flatness"),
            ("div_ltas", "cross-prompt LTAS-shape spread dB (diversity proxy)")]
    mv = []
    for r in wide:
        if r["status"] != "ok" or r["family"] not in ("d100", "test100", "within", "val20"):
            continue
        row = {k: r.get(k, "") for k in ("comp_id", "family", "prompt_set", "card", "key", "group", "label", "seed",
                                        "generator", "method", "reward_arm", "n_prompts", "d_m3", "lo_m3", "hi_m3")}
        moved = []
        for v, _ in ELSE:
            d, lo, hi = fnum(r.get(f"d_{v}")), fnum(r.get(f"lo_{v}")), fnum(r.get(f"hi_{v}"))
            row[f"d_{v}"], row[f"lo_{v}"], row[f"hi_{v}"] = d, lo, hi
            if lo is not None and hi is not None and (lo > 0 or hi < 0):
                moved.append(f"{v}{'+' if lo > 0 else '-'}")
        row["features_with_CI_excluding_0"] = " ".join(moved)
        row["n_features_moved"] = len(moved)
        mv.append(row)
    wr(A / "moves_elsewhere.csv", mv)

    # 3. P1-A: Pareto (D100), training co-movement of RMs (VAL comparisons), per-clip RM correlation (VAL p3)
    pf = {}
    for yk, miny in (("dFAD", True), ("d_kl_passt", True), ("d_clap", False)):
        for cid, fl in pareto(prim, "d_m3", yk, True, miny).items():
            pf.setdefault(cid, {})[f"pareto_m3_vs_{yk}"] = fl
    wr(A / "p1a_pareto_d100.csv", [{**{k: c.get(k, "") for k in ("comp_id", "label", "group", "card", "seed",
                                                                 "generator", "method2", "d_m3", "dFAD", "d_kl_passt",
                                                                 "d_clap", "d_centroid_hz", "GQ")},
                                    **pf.get(c["comp_id"], {})} for c in prim])
    co = [r for r in wide if r["family"] in ("val20", "valtraj") and r["status"] == "ok"
          and not r["key"].endswith("-raw")]
    RMV = ["d_m3", "d_ce", "d_cu", "d_pc", "d_pq", "d_clap", "d_kl_passt", "d_centroid_hz", "d_hf4k_ratio", "d_lufs"]
    wr(A / "p1a_rm_comovement_val.csv", spearman_matrix(co, RMV, "val20+valtraj comparisons", []))
    # prereg section 6: VAL20 per_clip_p3 of the checkpoint evaluations only (P3 "CK" = P3_RAWEMA_*, P3E_CK_*,
    # P3X_RAWEMA_*: base / ema / raw), not the in-training validation rounds
    ck = re.compile(r"^(P3_RAWEMA_|P3E_CK_|P3X_RAWEMA_)")
    clip_rows = [r for r in rd(out / "c2" / "clips.csv") if r["fmt"] == "p3" and r["prompt_set"] == "VAL"
                 and ck.match(r["item"]) and re.match(r"^(base|ema_u\d+|raw_u\d+)$", r["sub"])]
    PCV = ["m3", "ce", "cu", "pc", "pq", "clap", "kl_passt"]
    merged = {}
    for r in clip_rows:
        d = merged.setdefault(r["path"], {})
        for v in PCV:
            if fnum(r.get(v)) is not None:
                d[v] = fnum(r[v])
        f = feats.get(r["path"], {})
        for v in ("centroid_hz", "hf4k_ratio", "lufs", "band_gt6k"):
            if fnum(f.get(v)) is not None:
                d[v] = fnum(f[v])
    clip_cells = [{"comp_id": p, **d} for p, d in merged.items()]
    pid_of = {r["path"]: r["prompt_id"] for r in clip_rows}
    by_pid = defaultdict(lambda: defaultdict(list))
    for p, d in merged.items():
        for v, x in d.items():
            by_pid[pid_of[p]][v].append(x)
    pm_cells = [{"comp_id": pid, **{v: float(np.mean(xs)) for v, xs in d.items()}} for pid, d in by_pid.items()]
    wr(A / "p1a_rm_corr_val_promptmean.csv", spearman_matrix(pm_cells, PCV + ["centroid_hz", "hf4k_ratio", "lufs",
                                                                            "band_gt6k"], "VAL prompt means", []))
    wr(A / "p1a_rm_corr_val_clips.csv", spearman_matrix(clip_cells, PCV + ["centroid_hz", "hf4k_ratio", "lufs",
                                                                          "band_gt6k"], "VAL per clip", [],
                                                         approx_ci=True))
    r03 = [r for r in wide if r["family"] == "val20" and r["status"] == "ok"]
    wr(A / "p1a_r0123_val20.csv", r03, ["comp_id", "group", "key", "reward_arm", "seed", "n_prompts"] +
       [f"{p}_{v}" for v in ("m3", "ce", "pq", "cu", "pc", "clap", "kl_passt", "centroid_hz", "hf4k_ratio", "lufs",
                             "band_gt6k") for p in ("d", "lo", "hi")])

    # 4. P1-B: EMA vs raw summaries (VAL20)
    eb = defaultdict(lambda: defaultdict(list))
    for r in r03:
        mm = re.match(r"^(ema|raw)_u(\d+)(-raw)?$", r["key"])
        if not mm:
            continue
        kind = "ema-raw" if mm.group(3) else f"{mm.group(1)}-base"
        grp = re.sub(r"_s4\d", "", r["group"])
        for v in ("m3", "pq", "ce", "clap", "kl_passt", "centroid_hz", "hf4k_ratio", "lufs"):
            x = fnum(r.get(f"d_{v}"))
            if x is not None:
                eb[(grp, r["reward_arm"], int(mm.group(2)), kind)][v].append(x)
    p1b = []
    for (grp, arm, u, kind), d in sorted(eb.items()):
        row = {"family": grp, "arm": arm, "update": u, "contrast": kind}
        for v, xs in d.items():
            row[f"mean_{v}"] = float(np.mean(xs))
            row[f"n_seeds_{v}"] = len(xs)
            row[f"same_sign_{v}"] = f"{max(sum(x > 0 for x in xs), sum(x < 0 for x in xs))}/{len(xs)}"
        p1b.append(row)
    wr(A / "p1b_ema_raw_val20.csv", p1b)

    # 5. P0-C: v1 vs 1.5 (data side)
    import pairs as PR
    store = PR.Store(out / "c2" / "clips.csv", out / "c2" / "features.csv")
    vars_ = PR.FEAT_VARS + ["m3", "clap", "kl_passt"]
    pc = []
    for name, arm, base, note in (
            ("D100 Base: v1 - 1.5 (5090, same prompts)", store.rows("P2_V1_base_evd", "", "base", 50.0, 1.0),
             store.rows("X01_cfg_1v7", "", "base", 50.0, 1.0), "same card; different generator (all confounders)"),
            ("test100 Base: v1 (5070 Ti ws3) - 1.5 (5090)", store.rows("V1C_TEST_BASE", "V0"),
             store.rows("P3_TEST_B0", "B0"), "DIFFERENT CARDS: descriptive only")):
        res, n = PR.compare(store, arm, base, vars_, SU.N_BOOT, SU.SEED)
        for v, r in res.items():
            pc.append({"comparison": name, "note": note, "var": v, "n_prompts": r["n"], "v1_mean": r["arm_mean"],
                       "v15_mean": r["base_mean"], "delta_v1_minus_v15": r["delta"], "lo": r["lo"], "hi": r["hi"]})
    wr(A / "p0c_base_distributions.csv", pc)
    cs = {r["run"]: r for r in rd(out / "c4" / "curve_summary.csv")}
    pairs_v = [("formal NFT", "P2_V1_nft_formal_s42", "P2_Q4_modern_base_s42"),
               ("formal NFT", "P2_V1_nft_formal_s43", "P2_Q4_high_weak_s43_u200"),
               ("formal NFT", "P2_V1_nft_formal_s44", "P2_Q4_high_weak_s44_u200"),
               ("NFT c=1", "P2_V1_nft_strong_s42", "P2_Q4_modern_highstrong_s42"),
               ("NFT c=1", "P2_V1_nft_strong_s43", "P2_Q4_high_strong_s43_u200"),
               ("NFT c=1", "P2_V1_nft_strong_s44", "P2_Q4_high_strong_s44_u200")]
    tr = []
    for rec, v1, v15 in pairs_v:
        for gen, run in (("v1", v1), ("1.5 Base", v15)):
            s = cs.get(run, {})
            tr.append({"recipe": rec, "generator": gen, "run": run, "card": (man.get(run) or {}).get("card", ""),
                       **{k: s.get(k, "not logged" if s else "run missing") for k in (
                           "reward_mean_early_slope", "reward_mean_final_mean10", "grad_norm_early_median",
                           "grad_norm_final_mean10", "reference_deviation_early_mean", "reference_deviation_last",
                           "not_logged")}})
    wr(A / "p0c_training_v1_vs_15.csv", tr)
    shift = []
    for c in cells:
        if c["group"] in ("v1_nft", "nft_formal", "nft_c1"):
            shift.append({k: c.get(k, "") for k in ("comp_id", "label", "group", "generator", "seed", "card", "d_m3",
                                                     "dFAD", "d_clap", "d_kl_passt", "d_centroid_hz", "d_lufs",
                                                     "d_hf4k_ratio", "d_band_gt6k", "GQ")})
    wr(A / "p0c_d100_shift_v1_vs_15.csv", shift)
    (A / "analysis_main.log").write_text("\n".join(log) + "\n")
    print("analysis main:", "; ".join(log), f"; cells {len(cells)} (primary {len(prim)})")


def logistic_fit(X, y, l2=1.0, iters=500):
    X1 = np.c_[np.ones(len(X)), X]
    w = np.zeros(X1.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X1 @ w))
        g = X1.T @ (p - y) + l2 * np.r_[0, w[1:]]
        H = X1.T @ (X1 * (p * (1 - p))[:, None]) + l2 * np.diag(np.r_[0, np.ones(len(w) - 1)]) + 1e-9 * np.eye(len(w))
        w -= np.linalg.solve(H, g)
    return w


def auroc(scores, y):
    s, y = np.asarray(scores, float), np.asarray(y, int)
    n1, n0 = int((y == 1).sum()), int((y == 0).sum())
    if n1 == 0 or n0 == 0:
        return math.nan
    r = SU.rankdata(s)                         # Mann-Whitney: ties count 1/2
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def recipe_of(group: str, label: str) -> str:
    """P2 leave-one-group-out unit: registry group + label without the seed suffix / legacy T number, so all seeds
    (and same-recipe reruns) of one recipe are held out together (ANALYSIS_PREREG section 8)."""
    lab = re.sub(r"\s*\bs4\d\b.*$", "", label)
    lab = re.sub(r"^T\d+\s*", "", lab)
    return group + "|" + lab


def part_p2(root, out, tdir):
    A = out / "analysis"
    A.mkdir(parents=True, exist_ok=True)
    man = {r["id"]: r for r in rd(out / "c1" / "RUN_MANIFEST.csv")}
    rep = report_deltas(tdir)
    R = __import__("pairs").load_registry(HERE.parents[1])
    cs = {r["run"]: r for r in rd(out / "c4" / "curve_summary.csv")}
    refdev50 = {}
    p = out / "c4" / "curves_wide.csv.gz"
    if p.is_file():
        with gzip.open(p, "rt", newline="") as f:
            for r in csv.DictReader(f):
                k, rr, v = r["run"], fnum(r["round"]), fnum(r.get("reference_deviation"))
                if rr is not None and v is not None and rr <= 50:
                    if k not in refdev50 or rr >= refdev50[k][0]:
                        refdev50[k] = (rr, v)
    vr = {}
    for f in sorted((out / "c2").glob("c2_pairs_wide*.csv")):
        for r in rd(f):
            if r["family"] == "valround" and r["status"] == "ok":
                rnd = fnum(r.get("round"))
                if rnd is not None and rnd <= 50 and r.get("variant") == "val":
                    if r["group"] not in vr or rnd >= vr[r["group"]][0]:
                        vr[r["group"]] = (rnd, r)
    runs = []
    for key, s in R.ARMS.items():
        if s["group"] in R.BASE_GROUPS or s["evd"] not in ("run/evd",) or "raw" in key:
            continue
        rid = s["id"]
        if rid not in cs or key not in rep:
            continue
        d = rep[key]
        if any(d.get(k) is None for k in ("dFAD", "dFAD_hi", "dCLAP_lo", "dKL_hi")):
            continue                                # label NA: not every GQ boundary parsed
        degraded = int(d["dFAD_hi"] > 0.50 or d["dCLAP_lo"] < -0.01 or d["dKL_hi"] > 0.05)
        severe = int(d["dFAD"] > 2.0)
        gq = (d.get("GQ") or "").upper()
        c = cs[rid]
        v = vr.get(rid, (None, {}))[1]
        runs.append({"run": rid, "key": key, "group": recipe_of(s["group"], s["label"]),
                     "generator": (man.get(rid) or {}).get("generator", ""), "phase": "P2" if rid.startswith("P2") else
                     ("legacy_T" if re.match(r"^T\d", rid) else "other"),
                     "DEGRADED": degraded, "SEVERE": severe, "dFAD": d.get("dFAD"), "GQ_table": gq,
                     "degraded_vs_GQ_check": ("ok" if (degraded == 1) == ("FAIL" in gq) else "MISMATCH") if gq else "",
                     "f1_reward_slope": fnum(c.get("reward_mean_early_slope")),
                     "f2_gradnorm_median": fnum(c.get("grad_norm_early_median")),
                     "f3_refdev_u50": refdev50.get(rid, (None, None))[1],
                     "f4_val_dm3_r50": fnum(v.get("d_m3")), "f5_val_dcentroid_r50": fnum(v.get("d_centroid_hz")),
                     "f6_val_dhf4k_r50": fnum(v.get("d_hf4k_ratio")), "f7_val_drolloff85_r50": fnum(v.get("d_rolloff85_hz")),
                     "_val_dclap": fnum(v.get("d_clap"))})
    # f8: standardized dM3 - standardized dCLAP at round 50 (label-free scaling over all runs that have both)
    both = [r for r in runs if r["f4_val_dm3_r50"] is not None and r["_val_dclap"] is not None]
    sm = float(np.std([r["f4_val_dm3_r50"] for r in both])) if len(both) >= 4 else 0.0
    sc = float(np.std([r["_val_dclap"] for r in both])) if len(both) >= 4 else 0.0
    for r in runs:
        ok8 = sm > 0 and sc > 0 and r["f4_val_dm3_r50"] is not None and r["_val_dclap"] is not None
        r["f8_m3_minus_clap"] = (r["f4_val_dm3_r50"] / sm - r["_val_dclap"] / sc) if ok8 else None
    wr(A / "p2_runs.csv", runs)
    FEAT = ["f1_reward_slope", "f2_gradnorm_median", "f3_refdev_u50", "f4_val_dm3_r50", "f5_val_dcentroid_r50",
            "f6_val_dhf4k_r50", "f7_val_drolloff85_r50", "f8_m3_minus_clap"]

    def cluster_boot_auroc(scores, y, groups, n=2000):
        ug = sorted(set(groups))
        gi = {g: np.where(np.array(groups) == g)[0] for g in ug}
        rng = np.random.default_rng(SU.SEED)
        bs = []
        for _ in range(n):
            pick = rng.integers(0, len(ug), len(ug))
            i = np.concatenate([gi[ug[k]] for k in pick])
            v = auroc(scores[i], y[i])
            if np.isfinite(v):
                bs.append(v)
        return (float(np.quantile(bs, .025)), float(np.quantile(bs, .975))) if bs else ("", "")

    res = []
    for label in ("DEGRADED", "SEVERE"):
        for feat in FEAT:
            rows = [r for r in runs if r[feat] is not None]
            y = np.array([r[label] for r in rows], int)
            groups = [r["group"] for r in rows]
            if len(rows) < 8 or y.sum() < 2 or (1 - y).sum() < 2 or len(set(groups)) < 3:
                res.append({"label": label, "model": feat, "validation": "LOGO (group = recipe, all seeds)",
                            "n_runs": len(rows), "n_pos": int(y.sum()) if len(rows) else 0, "auroc_oos": "",
                            "note": "too few runs/classes/groups"})
                continue
            xall = np.array([r[feat] for r in rows], float)
            oos = np.full(len(rows), np.nan)
            pred = np.full(len(rows), -1)
            skipped = []
            for g in sorted(set(groups)):
                te = np.array([gg == g for gg in groups])
                xtr, ytr = xall[~te], y[~te]
                a_tr = auroc(xtr, ytr)
                if not np.isfinite(a_tr):
                    skipped.append(g)
                    continue
                sgn = 1.0 if a_tr >= 0.5 else -1.0
                oos[te] = sgn * xall[te]
                best, bthr = -1.0, None
                for t in np.unique(sgn * xtr):
                    pr = (sgn * xtr >= t).astype(int)
                    ba = (pr[ytr == 1].mean() + (1 - pr[ytr == 0]).mean()) / 2
                    if ba > best:
                        best, bthr = ba, t
                pred[te] = (oos[te] >= bthr).astype(int)
            ok = np.isfinite(oos)
            yo, po = y[ok], pred[ok]
            lo, hi = cluster_boot_auroc(oos[ok], yo, [g for g, k in zip(groups, ok) if k])
            res.append({"label": label, "model": feat, "validation": "LOGO (group = recipe, all seeds)",
                        "n_runs": int(ok.sum()), "n_groups": len(set(groups)) - len(skipped), "n_pos": int(yo.sum()),
                        "auroc_oos": auroc(oos[ok], yo), "auroc_lo": lo, "auroc_hi": hi,
                        "balanced_acc_oos": (po[yo == 1].mean() + (1 - po[yo == 0]).mean()) / 2
                        if (yo == 1).any() and (yo == 0).any() else "",
                        "dropped_groups": ";".join(skipped),
                        "note": "sign and threshold chosen on training folds only; CI = cluster bootstrap over recipes"})
        # cross-group: train P2 (1.5), test legacy T + v1
        for feat in FEAT:
            trr = [r for r in runs if r["phase"] == "P2" and r["generator"] != "v1" and r[feat] is not None]
            ter = [r for r in runs if (r["phase"] == "legacy_T" or r["generator"] == "v1") and r[feat] is not None]
            ytr, yte = np.array([r[label] for r in trr], int), np.array([r[label] for r in ter], int)
            a_tr = auroc([r[feat] for r in trr], ytr) if len(trr) else math.nan
            if len(trr) < 8 or len(ter) < 4 or not np.isfinite(a_tr) or yte.sum() < 1 or (1 - yte).sum() < 1:
                res.append({"label": label, "model": feat, "validation": "train P2 -> test legacy T + v1",
                            "n_runs": len(ter), "n_pos": int(yte.sum()) if len(ter) else 0, "auroc_oos": "",
                            "note": "too few runs/classes"})
                continue
            sgn = 1.0 if a_tr >= 0.5 else -1.0
            sc_te = np.array([sgn * r[feat] for r in ter])
            lo, hi = cluster_boot_auroc(sc_te, yte, [r["group"] for r in ter])
            res.append({"label": label, "model": feat, "validation": "train P2 -> test legacy T + v1",
                        "n_runs": len(ter), "n_pos": int(yte.sum()), "auroc_oos": auroc(sc_te, yte),
                        "auroc_lo": lo, "auroc_hi": hi, "note": "sign chosen on P2 only"})
        # two-feature L2 logistic, leave-one-group-out, standardization on the training fold only
        for i, fa in enumerate(FEAT):
            for fb in FEAT[i + 1:]:
                rows = [r for r in runs if r[fa] is not None and r[fb] is not None]
                y = np.array([r[label] for r in rows], int)
                groups = [r["group"] for r in rows]
                if len(rows) < 10 or y.sum() < 3 or (1 - y).sum() < 3 or len(set(groups)) < 3:
                    res.append({"label": label, "model": f"logit({fa},{fb})", "validation": "LOGO, L2=1",
                                "n_runs": len(rows), "n_pos": int(y.sum()) if len(rows) else 0, "auroc_oos": "",
                                "note": "too few runs/classes/groups"})
                    continue
                X = np.array([[r[fa], r[fb]] for r in rows], float)
                oos = np.full(len(rows), np.nan)
                skipped = []
                for g in sorted(set(groups)):
                    te = np.array([gg == g for gg in groups])
                    if y[~te].sum() < 2 or (1 - y[~te]).sum() < 2:
                        skipped.append(g)
                        continue
                    mu, sd = X[~te].mean(0), X[~te].std(0) + 1e-12
                    w = logistic_fit((X[~te] - mu) / sd, y[~te], l2=1.0)
                    oos[te] = np.c_[np.ones(te.sum()), (X[te] - mu) / sd] @ w
                ok = np.isfinite(oos)
                lo, hi = cluster_boot_auroc(oos[ok], y[ok], [g for g, k in zip(groups, ok) if k])
                res.append({"label": label, "model": f"logit({fa},{fb})", "validation": "LOGO, L2=1",
                            "n_runs": int(ok.sum()), "n_pos": int(y[ok].sum()), "auroc_oos": auroc(oos[ok], y[ok]),
                            "auroc_lo": lo, "auroc_hi": hi, "dropped_groups": ";".join(skipped),
                            "note": "all 28 pairs listed: exploratory, no selection"})
    wr(A / "p2_early_warning.csv", res)
    print(f"analysis p2: {len(runs)} runs with label and early features")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--part", choices=("main", "p2"), default="main")
    ap.add_argument("--tables")
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out)
    tdir = find_tables(root, a.tables)
    (part_main if a.part == "main" else part_p2)(root, out, tdir)


if __name__ == "__main__":
    main()
