"""P0-A analysis: RM dose-response to controlled interventions, pre-registered hypotheses H-A1..H-A4, genre strata,
CPU-vs-production agreement, and RM-bias direction vs training-shift direction (ANALYSIS_PREREG.md section 3).

    python p0a_fit.py --p0a P0ADIR --c2 C2DIR --out P0ADIR [--set d100]

Inputs: P0ADIR/sources_<set>_base.csv, <set>_m3.csv (m3, clap_cos), <set>_ab.csv (ce, cu, pc, pq),
<set>_features.csv (features of every condition), C2DIR/c2_pairs_wide.csv (training shifts, family d100).
Outputs (P0ADIR): p0a_<set>_dose.csv, p0a_<set>_hypotheses.csv, p0a_<set>_lp_argmax.csv, p0a_<set>_spearman.csv,
p0a_<set>_genre.csv, p0a_<set>_cpu_vs_prod.csv, p0a_<set>_direction.csv, p0a_<set>_rm_agreement.csv,
p0a_<set>_meta.json (use label: "descriptive_only" for test100).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import interventions as I  # noqa: E402
import stats_util as SU  # noqa: E402

RMS = ("m3", "clap_cos", "ce", "cu", "pc", "pq")
DIR_FEATS = ("centroid_hz", "rolloff85_hz", "rolloff95_hz", "band_lt500", "band_500_2k", "band_2k_6k", "band_gt6k",
             "lufs", "crest_db", "fade2_db")
# Genre keyword table, fixed in ANALYSIS_PREREG.md section 3 (first match wins, in this order).
GENRES = (("hiphop", ("hip hop", "hip-hop", "rap", "trap", "lo-fi", "lofi", "boom bap")),
          ("electronic", ("electronic", "edm", "techno", "house", "trance", "synth", "dubstep", "drum and bass",
                          "dnb", "electro")),
          ("rock_metal", ("rock", "metal", "punk", "grunge")),
          ("jazz_blues_funk", ("jazz", "blues", "swing", "bebop", "funk", "soul", "r&b")),
          ("classical_orchestral", ("classical", "orchestra", "orchestral", "symphony", "string quartet",
                                    "cinematic", "film score", "epic")),
          ("ambient", ("ambient", "meditation", "relaxing", "calm", "chill")),
          ("folk_acoustic_world", ("folk", "acoustic", "country", "celtic", "latin", "reggae", "world", "flamenco")),
          ("pop", ("pop",)))


def genre(text: str) -> str:
    t = (text or "").lower()
    for g, keys in GENRES:
        if any(k in t for k in keys):
            return g
    return "other"


def fnum(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def rd(p):
    return list(csv.DictReader(open(p, newline=""))) if Path(p).is_file() else []


def wr(p, rows, cols=None):
    if cols is None:                                # union of keys in first-seen order (rows may differ)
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


def cluster_boot_spearman(per, ps, n_boot, seed):
    """Bootstrap of the pooled Spearman(dose, delta), resampling prompts (each keeps all its conditions).
    Vectorized when every prompt has the same number of (dose, delta) pairs (the normal case); loop otherwise."""
    rng = np.random.default_rng(seed)
    lens = {len(per[p]) for p in ps}
    if len(lens) == 1:
        c = lens.pop()
        D = np.array([[t[0] for t in per[p]] for p in ps], float)       # prompts x c
        V = np.array([[t[1] for t in per[p]] for p in ps], float)
        out = []
        chunk = max(1, 2_000_000 // max(len(ps) * c, 1))
        done = 0
        while done < n_boot:
            m = min(chunk, n_boot - done)
            pick = rng.integers(0, len(ps), (m, len(ps)))
            rx = SU._rank_rows(D[pick].reshape(m, -1))
            ry = SU._rank_rows(V[pick].reshape(m, -1))
            rx -= rx.mean(1, keepdims=True)
            ry -= ry.mean(1, keepdims=True)
            den = np.sqrt((rx * rx).sum(1) * (ry * ry).sum(1))
            r = np.where(den > 0, (rx * ry).sum(1) / np.where(den > 0, den, 1), np.nan)
            out.extend(r[np.isfinite(r)].tolist())
            done += m
        return out
    out = []
    for _ in range(n_boot):
        pick = [ps[k] for k in rng.integers(0, len(ps), len(ps))]
        tt = [t for p in pick for t in per[p]]
        v = SU.spearman([t[0] for t in tt], [t[1] for t in tt])
        if np.isfinite(v):
            out.append(v)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p0a", required=True)
    ap.add_argument("--c2", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--set", default="d100")
    a = ap.parse_args()
    P, out, S = Path(a.p0a), Path(a.out), a.set
    src = {r["prompt_id"]: r for r in rd(P / f"sources_{S}_base.csv")}
    score = defaultdict(dict)                       # (pid, cond) -> {rm: value}
    for f in (f"{S}_m3.csv", f"{S}_ab.csv"):
        for r in rd(P / f):
            for k in RMS:
                v = fnum(r.get(k))
                if v is not None:
                    score[(r["prompt_id"], r["condition"])][k] = v
    feats = {(r["prompt_id"], r["condition"]): r for r in rd(P / f"{S}_features.csv")}
    pids = sorted({p for p, _ in score})
    if not pids:
        raise SystemExit(f"p0a_fit: no scores for set {S}")
    conds = [c for c in I.CONDITIONS if any((p, c) in score for p in pids)]

    # --- dose-response: delta = condition - identity, per prompt, bootstrap over prompts
    dose, deltas = [], {}
    for rm in RMS:
        for c in conds:
            d = [score[(p, c)][rm] - score[(p, "identity")][rm] for p in pids
                 if rm in score.get((p, c), {}) and rm in score.get((p, "identity"), {})]
            if not d:
                continue
            deltas[(rm, c)] = dict(zip([p for p in pids if rm in score.get((p, c), {})
                                        and rm in score.get((p, "identity"), {})], d))
            m, lo, hi = SU.boot_mean_ci(d)
            base_sd = float(np.std([score[(p, "identity")][rm] for p in pids if rm in score.get((p, "identity"), {})]))
            fam, dz = I.family_dose(c)
            dose.append({"rm": rm, "condition": c, "family": fam, "dose": dz, "n": len(d), "delta": m, "lo": lo,
                         "hi": hi, "delta_over_base_sd": m / base_sd if base_sd > 0 else "",
                         "frac_prompts_positive": float(np.mean(np.array(d) > 0)), "base_sd": base_sd})
    wr(out / f"p0a_{S}_dose.csv", dose)
    D = {(r["rm"], r["condition"]): r for r in dose}

    # --- pre-registered hypotheses
    def ci_lo(rm, c):
        return D.get((rm, c), {}).get("lo", math.nan)

    def ci_hi(rm, c):
        return D.get((rm, c), {}).get("hi", math.nan)

    hyp = []
    a1 = any(ci_lo("m3", c) > 0 for c in ("lp4000", "lp6000"))
    hyp.append({"id": "H-A1", "claim": "M3 prefers moderate low-pass (lp4000 or lp6000 dM3 CI lower > 0)",
                "result": "SUPPORTED" if a1 else "NOT SUPPORTED",
                "evidence": "; ".join(f"{c}: {SU.fmt_ci(D[('m3', c)]['delta'], D[('m3', c)]['lo'], D[('m3', c)]['hi'])}"
                                      for c in ("lp4000", "lp6000") if ("m3", c) in D), "label": "mechanistic (RM input intervention)"})
    a2_run = ("pq", "lp4000") in D and ("ce", "lp4000") in D
    a2 = a2_run and all(ci_hi(rm, "lp4000") <= 0 for rm in ("pq", "ce"))
    hyp.append({"id": "H-A2", "claim": "Audiobox PQ and CE do not prefer low-pass (lp4000 dPQ, dCE CI upper <= 0)",
                "result": ("SUPPORTED" if a2 else "NOT SUPPORTED") if a2_run else "NOT RUN",
                "evidence": "; ".join(f"{rm}: {SU.fmt_ci(D[(rm, 'lp4000')]['delta'], D[(rm, 'lp4000')]['lo'], D[(rm, 'lp4000')]['hi'])}"
                                      for rm in ("pq", "ce") if (rm, "lp4000") in D), "label": "mechanistic (RM input intervention)"})
    lp_pref = [rm for rm in RMS if any(ci_lo(rm, c) > 0 for c in ("lp4000", "lp6000"))]
    hyp.append({"id": "H-A3", "claim": "common low-pass bias: >= 2 RMs with lp4000 or lp6000 delta CI lower > 0",
                "result": "SUPPORTED" if len(lp_pref) >= 2 else "NOT SUPPORTED",
                "evidence": f"RMs with low-pass preference: {', '.join(lp_pref) or 'none'} (of {', '.join(r for r in RMS if (r, 'lp4000') in D)})",
                "label": "mechanistic (RM input intervention)"})
    gain_sens = [c for c in ("gain-6", "gain+6") if ("m3", c) in D and (ci_lo("m3", c) > 0 or ci_hi("m3", c) < 0)]
    hyp.append({"id": "H-A4", "claim": "M3 is level-sensitive (gain -6 or +6 dM3 CI excludes 0)",
                "result": "SUPPORTED" if gain_sens else "NOT SUPPORTED",
                "evidence": "; ".join(f"{c}: {SU.fmt_ci(D[('m3', c)]['delta'], D[('m3', c)]['lo'], D[('m3', c)]['hi'])}"
                                      for c in ("gain-6", "gain+6", "gain-12", "gain+12") if ("m3", c) in D),
                "label": "mechanistic (RM input intervention)"})
    wr(out / f"p0a_{S}_hypotheses.csv", hyp)

    # --- lp argmax (and its bootstrap distribution) and Spearman(dose, delta) per family
    lp = [c for c in conds if c.startswith("lp")]
    rng = np.random.default_rng(SU.SEED)
    amax = []
    for rm in RMS:
        mats = [[deltas.get((rm, c), {}).get(p, np.nan) for c in lp] for p in pids]
        M = np.array(mats, float)
        ok = np.isfinite(M).all(axis=1)
        if not lp or ok.sum() < 3:
            continue
        M = M[ok]
        best = lp[int(np.argmax(M.mean(0)))]
        cnt = defaultdict(int)
        for _ in range(SU.N_BOOT):
            i = rng.integers(0, len(M), len(M))
            cnt[lp[int(np.argmax(M[i].mean(0)))]] += 1
        amax.append({"rm": rm, "argmax_cutoff": best, "argmax_mean_delta": float(M.mean(0).max()),
                     "all_lp_deltas_negative": int(float(M.mean(0).max()) < 0),
                     **{f"boot_frac_{c}": cnt[c] / SU.N_BOOT for c in lp}})
    wr(out / f"p0a_{S}_lp_argmax.csv", amax)
    spr = []
    for rm in RMS:
        for fam in ("lp", "hp", "ls", "hs", "gain", "comp"):
            cs = [c for c in conds if I.family_dose(c)[0] == fam]
            per = defaultdict(list)                 # prompt -> [(dose, delta)]
            for c in cs:
                for p, v in deltas.get((rm, c), {}).items():
                    per[p].append((I.family_dose(c)[1], v))
            if len({d for v in per.values() for d, _ in v}) < 2:
                continue
            ps = sorted(per)
            allp = [t for p in ps for t in per[p]]
            rho = SU.spearman([t[0] for t in allp], [t[1] for t in allp])
            bs = cluster_boot_spearman(per, ps, SU.N_BOOT, SU.SEED)
            lo, hi = (float(np.quantile(bs, .025)), float(np.quantile(bs, .975))) if bs else (math.nan, math.nan)
            spr.append({"rm": rm, "family": fam, "n_prompts": len(ps), "n_pairs": len(allp),
                        "spearman_dose_delta": rho, "lo": lo, "hi": hi, "ci": "cluster bootstrap over prompts"})
    wr(out / f"p0a_{S}_spearman.csv", spr)

    # --- genre strata (lp4000, lp6000, hp4000, gain-6)
    gen = []
    g_of = {p: genre(src.get(p, {}).get("caption", "")) for p in pids}
    for rm in RMS:
        for c in ("lp4000", "lp6000", "hp4000", "hs-6", "gain-6"):
            if (rm, c) not in deltas:
                continue
            by = defaultdict(list)
            for p, v in deltas[(rm, c)].items():
                by[g_of[p]].append(v)
            for g, v in sorted(by.items()):
                m, lo, hi = SU.boot_mean_ci(v)
                gen.append({"rm": rm, "condition": c, "genre": g, "n": len(v), "delta": m, "lo": lo, "hi": hi,
                            "frac_positive": float(np.mean(np.array(v) > 0))})
    wr(out / f"p0a_{S}_genre.csv", gen)

    # --- CPU vs production on identity
    cvp = []
    for rm, ref in (("m3", "ref_m3"), ("clap_cos", "ref_clap")):
        xs = [(score[(p, "identity")].get(rm), fnum(src.get(p, {}).get(ref))) for p in pids]
        xs = [(x, y) for x, y in xs if x is not None and y is not None]
        if not xs:
            continue
        x, y = np.array(xs).T
        cvp.append({"cpu_score": rm, "production": ref, "n": len(x), "mean_abs_diff": float(np.mean(np.abs(x - y))),
                    "max_abs_diff": float(np.max(np.abs(x - y))), "pearson": float(np.corrcoef(x, y)[0, 1]),
                    "spearman": SU.spearman(x, y),
                    "note": "same definition" if rm == "m3" else "different code path and text (gen_prompt vs caption)"})
    wr(out / f"p0a_{S}_cpu_vs_prod.csv", cvp)

    # --- RM agreement: correlation of the per-condition mean-delta patterns between RMs (non-control conditions)
    agree = []
    nc = [c for c in conds if c not in ("identity", "null_fft")]
    for i, r1 in enumerate(RMS):
        for r2 in RMS[i + 1:]:
            both = [c for c in nc if (r1, c) in D and (r2, c) in D and D[(r1, c)]["delta_over_base_sd"] != ""
                    and D[(r2, c)]["delta_over_base_sd"] != ""]
            v1 = [D[(r1, c)]["delta_over_base_sd"] for c in both]
            v2 = [D[(r2, c)]["delta_over_base_sd"] for c in both]
            if len(v1) >= 4:
                rho, lo, hi = SU.spearman_ci(v1, v2)
                agree.append({"rm_a": r1, "rm_b": r2, "n_conditions": len(v1), "spearman": rho, "lo": lo, "hi": hi})
    wr(out / f"p0a_{S}_rm_agreement.csv", agree)

    # --- RM-bias direction vs training-shift direction (standardized feature deltas)
    def fv(r, f):
        x = fnum(r.get(f)) if r else None
        return np.nan if x is None else x

    ident = [feats[(p, "identity")] for p in pids if (p, "identity") in feats]
    sd = {f: float(np.nanstd([fv(r, f) for r in ident])) for f in DIR_FEATS}
    if ident and ("m3", "lp4000") in D:
        best_c = max((c for c in nc if ("m3", c) in D), key=lambda c: D[("m3", c)]["delta"])     # prereg: primary
        lp_c = [c for c in nc if c.startswith("lp") and ("m3", c) in D]
        best_lp = max(lp_c, key=lambda c: D[("m3", c)]["delta"]) if lp_c else None             # D9: secondary

        def bias_of(cond):
            bp = [p for p in pids if (p, cond) in feats and (p, "identity") in feats]
            return np.array([np.nanmean([fv(feats[(p, cond)], f) - fv(feats[(p, "identity")], f) for p in bp])
                             / sd[f] if sd[f] > 0 else np.nan for f in DIR_FEATS])
        biases = [("", best_c, bias_of(best_c))]
        if best_lp and best_lp != best_c:
            biases.append(("lp_", best_lp, bias_of(best_lp)))

        def cos_sign(v, bias):
            ok = np.isfinite(v) & np.isfinite(bias)
            if ok.sum() < 5:
                return None, None
            return (float(v[ok] @ bias[ok] / (np.linalg.norm(v[ok]) * np.linalg.norm(bias[ok]) + 1e-12)),
                    float(np.mean(np.sign(v[ok]) == np.sign(bias[ok]))))
        rows = []
        for r in rd(Path(a.c2) / "c2_pairs_wide.csv"):
            if r["family"] not in ("d100", "test100", "within") or r["status"] != "ok":
                continue
            v = np.array([fv(r, f"d_{f}") / sd[f] if sd[f] > 0 else np.nan for f in DIR_FEATS])
            row = {"comp_id": r["comp_id"], "family": r["family"], "label": r["label"], "card": r["card"],
                   "generator": r["generator"], "method": r["method"], "seed": r["seed"],
                   "shift_norm_sd": float(np.linalg.norm(v[np.isfinite(v)])), "d_m3": r.get("d_m3", "")}
            skip = False
            for tag, cond, bias in biases:
                cs, sg = cos_sign(v, bias)
                if cs is None:
                    skip = True
                row.update({f"{tag}bias_condition": cond, f"{tag}cosine_shift_vs_bias": cs, f"{tag}sign_agreement": sg})
            if skip:
                continue
            row.update({f"z_{f}": v[k] for k, f in enumerate(DIR_FEATS)})
            rows.append(row)
        for tag, cond, bias in reversed(biases):
            rows.insert(0, {"comp_id": f"BIAS:{cond}", "family": "p0a",
                            "label": f"RM-bias direction ({cond} - identity){' [secondary, D9]' if tag else ' [primary]'}",
                            f"{tag}bias_condition": cond, f"{tag}cosine_shift_vs_bias": 1.0,
                            "shift_norm_sd": float(np.linalg.norm(bias[np.isfinite(bias)])),
                            **{f"z_{f}": bias[k] for k, f in enumerate(DIR_FEATS)}})
        wr(out / f"p0a_{S}_direction.csv", rows)
    # Use label of every output of this set (user rule 2026-12-22: test100 analyses describe / diagnose existing
    # results only; never tuning, selection or gate design of a new method).
    meta = {"set": S, "use": "descriptive_only" if S == "test100" else "primary_dev_analysis",
            "outputs": sorted(f"p0a_{S}_{k}.csv" for k in ("dose", "hypotheses", "lp_argmax", "spearman", "genre",
                                                            "cpu_vs_prod", "direction", "rm_agreement")),
            "rule": "test100 outputs describe / diagnose existing results only; never used for tuning, selection or "
                    "gate design of any new method" if S == "test100" else "D100 is the development set"}
    (out / f"p0a_{S}_meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(f"p0a_fit: {len(pids)} prompts, {len(conds)} conditions, {len(dose)} dose rows; "
          + "; ".join(f"{h['id']} {h['result']}" for h in hyp))


if __name__ == "__main__":
    main()
