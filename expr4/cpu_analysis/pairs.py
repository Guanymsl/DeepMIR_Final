"""C2 paired comparisons: every arm against its own Base on the same prompt set and card (prompt-paired bootstrap).

    python pairs.py --root <EXPR4_ROOT> --c2 C2DIR --manifest RUN_MANIFEST.csv --out C2DIR

Comparison families (ANALYSIS_PREREG.md section 1):
  d100      D100 arms of the report registry (ext/report_pipeline/code/registry.py) vs their registered same-card Base
            (v1 arms vs v1 Base; 40-step arms vs the 40-step Base).
  within    other D100 / listening listings that hold a Base model and treated models in the SAME listing (same job,
            same card): P3D_EVD, P3EL, X04 learning curve.
  test100   Phase 3 / P3E / V1C test items vs their Base record (P3_TEST_B0, V1C_TEST_BASE/V0); base reruns B1-B3 vs
            B0 (noise floor); the original Expr4 outputs/{ddpo,diffusion_nft} vs outputs/baseline.
  val20     VAL20 checkpoint evaluations with base / ema_uN / raw_uN in one item (P3E_CK, P3X_RAWEMA, P2_RAWEMA):
            ema vs base, raw vs base, ema vs raw.
  valtraj   P3 / P3E training-validation rounds (VAL20, per_clip_p3) vs round 0 of the same run, per variant.
  valround  tier-2 validation audio of train_variant runs (val/round_N) vs round 0 of the same run.
Per comparison and variable: per-prompt means, prompt-paired delta, percentile bootstrap (shared resampling indices
for all variables of one comparison).  Outputs: c2_pairs_long.csv, c2_pairs_wide.csv (delta only), c2_ltas.csv (mean
LTAS delta per 24-band, no CI).
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import features as F  # noqa: E402

FEAT_VARS = ["centroid_hz", "rolloff85_hz", "rolloff95_hz", "hf4k_ratio", "band_lt500", "band_500_2k", "band_2k_6k",
             "band_gt6k", "lufs", "rms_dbfs", "crest_db", "fade2_db", "head2_db", "env_std_db", "env_slope_db_s",
             "flatness"]
REC_VARS = ["m3", "clap", "kl_passt", "ce", "cu", "pc", "pq"]
LT_VARS = [f"lt_b{i:02d}" for i in range(F.N_LT)]
N_BOOT = {"default": 4000, "valtraj": 1000, "valround": 1000}
SEED = 20261222
PROBES = re.compile(r"^(X05_m3probe|P2_A1_matched_lpf|P2_X05_matched_replication)$")


def fnum(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def load_registry(root_code: Path):
    p = root_code / "expr4" / "ext" / "report_pipeline" / "code" / "registry.py"
    spec = importlib.util.spec_from_file_location("e4registry", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class Store:
    def __init__(self, clips_csv, feats_csv):
        self.feat = {}
        with open(feats_csv, newline="") as f:
            for r in csv.DictReader(f):
                if not r["error"]:
                    self.feat[r["path"]] = r
        self.by = defaultdict(list)               # (item, sub, model) -> rows
        with open(clips_csv, newline="") as f:
            for r in csv.DictReader(f):
                self.by[(r["item"], r["sub"], r["model"])].append(r)

    def rows(self, item, sub=None, model=None, steps=None, cfg=None):
        out = []
        for (it, sb, md), rr in self.by.items():
            if it != item or (sub is not None and sb != sub) or (model is not None and md != model):
                continue
            for r in rr:
                if steps is not None and r["steps"] not in ("", None) and fnum(r["steps"]) != steps:
                    continue
                if cfg is not None and r["cfg_scale"] not in ("", None) and fnum(r["cfg_scale"]) != cfg:
                    continue
                out.append(r)
        return out

    def table(self, rows, variables):
        """{prompt: {var: [values]}} merging feature and recorded metrics; a path listed twice counts once per var."""
        t = defaultdict(lambda: defaultdict(list))
        seen = defaultdict(set)
        for r in rows:
            p, path = r["prompt_id"], r["path"]
            fe = self.feat.get(path, {})
            for v in variables:
                if (path, v) in seen[p]:
                    continue
                x = fnum(r.get(v)) if v in REC_VARS else fnum(fe.get(v))
                if x is not None:
                    t[p][v].append(x)
                    seen[p].add((path, v))
        return t


def compare(store, arm_rows, base_rows, variables, n_boot, rng_seed):
    A, B = store.table(arm_rows, variables), store.table(base_rows, variables)
    prompts = sorted(set(A) & set(B))
    res = {}
    if not prompts:
        return res, 0
    D = np.full((len(prompts), len(variables)), np.nan)
    BM = np.full_like(D, np.nan)
    AM = np.full_like(D, np.nan)
    for i, p in enumerate(prompts):
        for j, v in enumerate(variables):
            a, b = A[p].get(v), B[p].get(v)
            if a and b:
                AM[i, j], BM[i, j] = np.mean(a), np.mean(b)
                D[i, j] = AM[i, j] - BM[i, j]
    rng = np.random.default_rng(rng_seed)
    idx = rng.integers(0, len(prompts), (n_boot, len(prompts))) if len(prompts) > 1 else None
    for j, v in enumerate(variables):
        col = D[:, j]
        ok = np.isfinite(col)
        if not ok.any():
            continue
        m = float(np.nanmean(col))
        lo = hi = math.nan
        if idx is not None and ok.sum() > 1:
            bm = np.nanmean(np.where(ok[idx], col[idx], np.nan), axis=1)
            bm = bm[np.isfinite(bm)]
            if bm.size:
                lo, hi = float(np.quantile(bm, 0.025)), float(np.quantile(bm, 0.975))
        res[v] = {"n": int(ok.sum()), "base_mean": float(np.nanmean(BM[ok, j])), "arm_mean": float(np.nanmean(AM[ok, j])),
                  "delta": m, "lo": lo, "hi": hi}
    return res, len(prompts)


def ltas_spread(store, arm_rows, base_rows, n_boot, rng_seed):
    """Cross-prompt diversity proxy: spread of the level-normalised long-term spectrum shape across prompts,
    sqrt(2 * sum_b var_b) = RMS pairwise distance (dB) between per-prompt LTAS shapes (24 log bands, each prompt's
    mean band level removed).  Arm and base on the shared prompts; bootstrap over prompts (same indices for both).
    Returns (arm, base, delta, lo, hi, n).  A proxy only: no embedding-based diversity is computed."""
    A, B = store.table(arm_rows, LT_VARS), store.table(base_rows, LT_VARS)
    prompts = sorted(set(A) & set(B))
    XA = np.array([[np.mean(A[p][v]) if A[p].get(v) else np.nan for v in LT_VARS] for p in prompts]).reshape(-1, len(LT_VARS))
    XB = np.array([[np.mean(B[p][v]) if B[p].get(v) else np.nan for v in LT_VARS] for p in prompts]).reshape(-1, len(LT_VARS))
    band_ok = np.isfinite(XA).mean(0) == 1.0
    band_ok &= np.isfinite(XB).mean(0) == 1.0      # bands finite for every prompt (the lowest band has no FFT bin)
    if len(prompts) < 5 or band_ok.sum() < 12:
        return (math.nan,) * 5 + (len(prompts),)
    XA, XB = XA[:, band_ok], XB[:, band_ok]
    XA -= XA.mean(axis=1, keepdims=True)
    XB -= XB.mean(axis=1, keepdims=True)

    def sp(X):
        return float(np.sqrt(2 * X.var(axis=0, ddof=1).sum()))
    a, b = sp(XA), sp(XB)
    rng = np.random.default_rng(rng_seed)
    bs = []
    for _ in range(n_boot):
        i = rng.integers(0, len(prompts), len(prompts))
        if len(set(i.tolist())) > 2:
            bs.append(sp(XA[i]) - sp(XB[i]))
    return a, b, a - b, float(np.quantile(bs, .025)), float(np.quantile(bs, .975)), len(prompts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--c2", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--families", default="d100,within,test100,val20,valtraj,valround")
    ap.add_argument("--tag", default="", help="suffix for the output file names (e.g. val)")
    a = ap.parse_args()
    c2, out = Path(a.c2), Path(a.out)
    fams = set(a.families.split(","))
    store = Store(c2 / "clips.csv", c2 / "features.csv")
    man = {r["id"]: r for r in csv.DictReader(open(a.manifest, newline=""))}
    R = load_registry(HERE.parents[1])
    comps = []        # dict(comp_id, family, prompt_set, card, arm(item, sub, model, steps, cfg), base(...), labels)

    def add(cid, fam, arm, base, **lab):
        comps.append({"comp_id": cid, "family": fam, "arm": arm, "base": base, **lab})

    def card(item, fallback=""):
        return (man.get(item) or {}).get("card") or fallback

    if "d100" in fams:
        for key, s in R.ARMS.items():
            if s["group"] in R.BASE_GROUPS:
                continue
            c = card(s["id"], s.get("card") or "")
            bkey = s.get("base") or ("base5090" if c in ("5090", R.C90) else "base5070")
            b = R.ARMS[bkey]
            steps = float(s.get("steps") or 50)
            sub = s["evd"]
            m = man.get(s["id"], {})
            add(f"d100:{key}", "d100", (s["id"], sub, s["model"], steps, 1.0),
                (b["id"], b["evd"], b["model"], float(b.get("steps") or 50), 1.0), prompt_set="D100", card=c,
                key=key, group=s["group"], label=s["label"], seed=m.get("seed") or s.get("seed") or "",
                generator="v1" if bkey == "v1base" else (m.get("generator") or "1.5 Base"),
                method=m.get("method", ""), base_key=bkey)
    listings = defaultdict(set)
    for (it, sb, md) in store.by:
        listings[(it, sb)].add(md)
    if "within" in fams:
        reg_ids = {s["id"] for s in R.ARMS.values()}
        for (it, sb), models in sorted(listings.items()):
            if PROBES.match(it) or it in reg_ids or it.startswith(("P3_TEST", "P3X_TEST", "P3E_TEST", "V1C_", "P3E_CK",
                                                                    "P3X_RAWEMA", "P2_RAWEMA", "P3_RAWEMA")) \
                    or it == "expr4_formal":
                continue
            if "/val/" in f"/{sb}/" or sb.endswith("val_raw"):
                continue
            bases = sorted(m for m in models if m == "base" or m.startswith("base") or m in ("B0", "V0"))
            if not bases:
                continue
            b = bases[0]
            for md in sorted(models - {b}):
                rows = store.rows(it, sb, md)
                ps = rows[0]["prompt_set"] if rows else ""
                add(f"within:{it}:{sb}:{md}", "within", (it, sb, md, None, None), (it, sb, b, None, None),
                    prompt_set=ps, card=card(it), key=md, group=it, label=f"{it} {md}", seed="",
                    generator=(man.get(it) or {}).get("generator", ""), method="", base_key=b)
    if "test100" in fams:
        b0 = ("P3_TEST_B0", "B0", None, None, None)
        for (it, sb) in sorted(listings):
            if re.match(r"^(P3_TEST_R\d|P3X_TEST_R\d_s4\d|P3E_TEST50_R3_s4\d)$", it):
                mseed = re.search(r"_s(4\d)", it)
                add(f"test100:{it}:{sb}", "test100", (it, sb, None, None, None), b0, prompt_set="test100",
                    card=card(it, "5090"), key=sb, group=it.split("_s4")[0], label=f"{it} {sb}",
                    seed=mseed.group(1) if mseed else "42", generator="1.5 Base", method="diffusion_nft",
                    base_key="P3_TEST_B0/B0")
            if it == "P3_TEST_B123":         # p3_eval: B1 formal DDPO r200, B2 formal NFT r200, B3 P2 NFT c_ref 1 s42
                meth = {"B1": "ddpo", "B2": "diffusion_nft", "B3": "diffusion_nft"}.get(sb, "")
                lab_ = {"B1": "formal DDPO r200", "B2": "formal NFT r200", "B3": "P2 NFT c_ref=1 s42 r200"}.get(sb, sb)
                add(f"test100:{it}:{sb}", "test100", (it, sb, None, None, None), b0, prompt_set="test100",
                    card=card(it, "5090"), key=sb, group="p3_baselines", label=f"{sb} {lab_}", seed="42",
                    generator="1.5 Base", method=meth, base_key="P3_TEST_B0/B0")
            if re.match(r"^V1C_TEST_(s4\d|DDPO_s4\d)$", it):
                add(f"test100:{it}:{sb}", "test100", (it, sb, None, None, None),
                    ("V1C_TEST_BASE", "V0", None, None, None), prompt_set="test100", card=card(it, "5070Ti"),
                    key=sb, group="V1C", label=f"{it} {sb}", seed=it[-2:], generator="v1",
                    method="ddpo" if "DDPO" in it else "diffusion_nft", base_key="V1C_TEST_BASE/V0")
        for grp in ("ddpo", "diffusion_nft"):
            add(f"test100:expr4_formal:{grp}", "test100", ("expr4_formal", "outputs", grp, None, None),
                ("expr4_formal", "outputs", "baseline", None, None), prompt_set="test100",
                card=(man.get(grp) or {}).get("card", ""), key=grp, group="expr4_formal",
                label=f"Expr4 formal {grp}", seed="42", generator="1.5 Base", method=grp, base_key="outputs/baseline")
    if "val20" in fams:
        for (it, sb) in sorted(listings):
            if not re.match(r"^(P3_RAWEMA_|P3E_CK_|P3X_RAWEMA_|P2_RAWEMA_)", it) or sb == "base":
                continue
            mseed = re.search(r"_s(4\d)", it)
            marm = re.search(r"_(R\d)_", it)
            base = (it, "base", None, None, None)
            add(f"val20:{it}:{sb}", "val20", (it, sb, None, None, None), base, prompt_set="VAL", card=card(it, "5090"),
                key=sb, group=it, label=f"{it} {sb}", seed=mseed.group(1) if mseed else "42",
                generator="1.5 Base", method="diffusion_nft", base_key=f"{it}/base", reward_arm=marm.group(1) if marm else "")
            if sb.startswith("ema_u") and (it, "raw_u" + sb[5:]) in listings:
                add(f"val20:{it}:{sb}-vs-raw", "val20", (it, sb, None, None, None), (it, "raw_u" + sb[5:], None, None,
                    None), prompt_set="VAL", card=card(it, "5090"), key=f"{sb}-raw", group=it,
                    label=f"{it} ema-raw u{sb[5:]}", seed=mseed.group(1) if mseed else "42", generator="1.5 Base",
                    method="diffusion_nft", base_key=f"{it}/raw_u{sb[5:]}", reward_arm=marm.group(1) if marm else "")
    if "valtraj" in fams:
        for (it, sb) in sorted(listings):
            mm = re.match(r"^run/val/round_(\d+)(?:/(ema|raw))?/p3$", sb)
            if not mm or int(mm.group(1)) == 0:
                continue
            base_sb = "run/val/round_000/p3"
            if (it, base_sb) not in listings:
                continue
            add(f"valtraj:{it}:{sb}", "valtraj", (it, sb, None, None, None), (it, base_sb, None, None, None),
                prompt_set="VAL", card=card(it, "5090"), key=f"u{int(mm.group(1))}:{mm.group(2) or 'plain'}",
                group=it, label=f"{it} round {int(mm.group(1))} {mm.group(2) or ''}", seed="",
                generator=(man.get(it) or {}).get("generator", ""), method="diffusion_nft", base_key=base_sb,
                round=int(mm.group(1)), variant=mm.group(2) or "plain")
    if "valround" in fams:
        for (it, sb), models in sorted(listings.items()):
            if not sb.endswith(("/val", "/val_raw")):
                continue
            v = sb.split("/")[-1]
            b = f"{v}:000"
            if b not in models:
                continue
            for md in sorted(models - {b}):
                add(f"valround:{it}:{md}", "valround", (it, sb, md, None, None), (it, sb, b, None, None),
                    prompt_set="VAL", card=card(it), key=md, group=it, label=f"{it} {md}", seed="",
                    generator=(man.get(it) or {}).get("generator", ""), method=(man.get(it) or {}).get("method", ""),
                    base_key=b, round=int(md.split(":")[1]), variant=v)

    variables = FEAT_VARS + REC_VARS
    long_rows, wide_rows, lt_rows = [], [], []
    for ci, c in enumerate(comps):
        ai, asb, am, ast, acf = c["arm"]
        bi, bsb, bm, bst, bcf = c["base"]
        ar, br = store.rows(ai, asb, am, ast, acf), store.rows(bi, bsb, bm, bst, bcf)
        lab = {k: c.get(k, "") for k in ("comp_id", "family", "prompt_set", "card", "key", "group", "label", "seed",
                                         "generator", "method", "base_key", "reward_arm", "round", "variant")}
        if not ar or not br:
            wide_rows.append({**lab, "n_prompts": 0, "n_arm_clips": len(ar), "n_base_clips": len(br),
                              "status": "missing arm" if not ar else "missing base"})
            continue
        res, n = compare(store, ar, br, variables, N_BOOT.get(c["family"], N_BOOT["default"]), SEED + ci)
        w = {**lab, "n_prompts": n, "n_arm_clips": len(ar), "n_base_clips": len(br), "status": "ok" if n else "no shared prompts"}
        for v, r in res.items():
            long_rows.append({**lab, "var": v, **r})
            w[f"d_{v}"] = r["delta"]
            w[f"lo_{v}"], w[f"hi_{v}"] = r["lo"], r["hi"]
        if c["family"] in ("d100", "test100", "within", "val20"):
            sa, sb_, sd, slo, shi, sn = ltas_spread(store, ar, br, 1000, SEED + ci)
            w.update({"div_ltas_arm": sa, "div_ltas_base": sb_, "d_div_ltas": sd, "lo_div_ltas": slo,
                      "hi_div_ltas": shi, "n_div_ltas": sn})
        wide_rows.append(w)
        if c["family"] in ("d100", "test100", "within", "val20"):
            lr_, _ = compare(store, ar, br, LT_VARS, 2, SEED)
            lt_rows.append({**lab, **{v: lr_[v]["delta"] for v in LT_VARS if v in lr_},
                            **{f"base_{v}": lr_[v]["base_mean"] for v in LT_VARS if v in lr_}})
    lab_cols = ["comp_id", "family", "prompt_set", "card", "key", "group", "label", "seed", "generator", "method",
                "base_key", "reward_arm", "round", "variant"]
    sfx = f"_{a.tag}" if a.tag else ""
    with open(out / f"c2_pairs_long{sfx}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, lab_cols + ["var", "n", "base_mean", "arm_mean", "delta", "lo", "hi"])
        w.writeheader()
        w.writerows(long_rows)
    wcols = lab_cols + ["n_prompts", "n_arm_clips", "n_base_clips", "status"] + \
        [f"{p}_{v}" for v in variables for p in ("d", "lo", "hi")] + \
        ["div_ltas_arm", "div_ltas_base", "d_div_ltas", "lo_div_ltas", "hi_div_ltas", "n_div_ltas"]
    with open(out / f"c2_pairs_wide{sfx}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, wcols, extrasaction="ignore")
        w.writeheader()
        w.writerows(wide_rows)
    with open(out / f"c2_ltas{sfx}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, lab_cols + LT_VARS + [f"base_{v}" for v in LT_VARS], extrasaction="ignore")
        w.writeheader()
        w.writerows(lt_rows)
    by = defaultdict(lambda: [0, 0])
    for r in wide_rows:
        by[r["family"]][0 if r["status"] == "ok" else 1] += 1
    print("pairs:", {k: f"{v[0]} ok / {v[1]} missing" for k, v in sorted(by.items())})


if __name__ == "__main__":
    main()
