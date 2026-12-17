"""R1 analysis: how the RM scores endings, and which aggregation/correction makes the reward harder to
exploit while keeping quality discrimination. MODEL-PROXY EVIDENCE (RM, MuQ, Audiobox are models).
Folds: calib = regen2560 s42/s45 base/A3/A6 (20 prompts each; clips already used to choose the 24-s cut);
       valid = Codex 216 milestone clips (new prompts; never used for any choice). Parameters are chosen on
       calib only and reported on valid.
Run after r1_rm_transforms.py (and optionally m3_muq_transforms.py for the energy and MuQ parts).
Output: results/r1_analysis.json, logs/r1_analysis.txt
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from c2 import B, CACHE, RES  # noqa: E402

LOG = Path(__file__).resolve().parents[1] / "logs/r1_analysis.txt"
FILLS = ("fill_pink_27", "fill_hum_27", "white_snr20")
NATURAL = ("fade27", "fade24")
DEFECT = ("cut27", "cutramp500_27", "end24_fade1s")
rng = np.random.default_rng(0)


def boot(v, n=4000):
    v = np.asarray(v, float)
    if len(v) == 0:
        return [float("nan")] * 3
    idx = rng.integers(0, len(v), (n, len(v)))
    m = v[idx].mean(1)
    return [float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def tailw(w):
    wt = np.ones(30); wt[24:] = w
    return wt / wt.sum()


def smooth(wmin=0.25, start=20):
    wt = np.ones(30)
    t = np.arange(start, 30)
    wt[start:] = wmin + (1 - wmin) * 0.5 * (1 + np.cos(np.pi * (t - start) / (29 - start)))
    return wt / wt.sum()


def agg_linear(wt):
    return lambda r, ctx: float(np.dot(wt, r))


def agg_cap(c):
    """Tail seconds may not score above the clip's own body mean + c (removes the upside exploit only)."""
    def f(r, ctx):
        b = r[:24].mean()
        rr = r.copy(); rr[24:] = np.minimum(rr[24:], b + c)
        return float(rr.mean())
    return f


def agg_energy(beta):
    """Subtract beta * (tail level above the clip's body level, dB/10) from tail seconds; needs per-second dB."""
    def f(r, ctx):
        db = ctx.get("db")
        if db is None:
            return float("nan")
        lvl = np.maximum(db, -80.0)
        rel = (lvl[24:] - np.median(lvl[:24])) / 10.0
        rr = r.copy(); rr[24:] = rr[24:] - beta * np.maximum(rel, 0.0)
        return float(rr.mean())
    return f


def load():
    rows = [json.loads(x) for x in (RES / "r1_rm_transforms.jsonl").read_text(encoding="utf-8").splitlines()]
    clips = {}
    for d in rows:
        k = (d["fold"], d["set"], d["seed"], d["arm"], d["id"])
        clips.setdefault(k, {})[d["cond"]] = d
    M = dict(np.load(CACHE / "muq_transforms.npz")) if (CACHE / "muq_transforms.npz").exists() else {}
    T = dict(np.load(CACHE / "muq_text.npz")) if (CACHE / "muq_text.npz").exists() else {}
    return clips, M, T


def main():
    clips, M, T = load()
    full = {k: v for k, v in clips.items() if len(v) == 10}
    out, L = {"label": "model-proxy evidence; RM/MuQ/Audiobox are not human judgments"}, []
    L.append(out["label"])
    L.append(f"complete clips: calib {sum(k[0] == 'calib' for k in full)}, valid {sum(k[0] == 'valid' for k in full)}")
    conds = ("fade24", "fade27", "cut27", "cutramp500_27", "end24_fade1s", "fill_pink_27", "fill_hum_27", "fill_cont_27", "white_snr20")

    def ctx(k, cond):
        key = f"{k[1]}|{k[2]}|{k[3]}|{k[4]}|{cond}"
        c = {"db": M.get(key + "|db")}
        lat = M.get(key + "|lat")
        if lat is not None and k[4] in T:
            a = lat.astype(np.float32); t = T[k[4]].astype(np.float32)
            c["muq_tail"] = float(a @ t / (np.linalg.norm(a) * np.linalg.norm(t)))
        return c

    # ---- A. raw condition effects (per-second RM) ---------------------------------------------------
    for fold in ("calib", "valid"):
        ks = [k for k in full if k[0] == fold]
        if not ks:
            continue
        L.append(f"\n== A. condition - orig, {fold} (n={len(ks)}): mean [95% bootstrap CI] of per-second RM means")
        L.append(f"{'cond':15} {'whole30':>26} {'body24':>26} {'tail6':>26} {'last3':>26}  P(whole>orig)")
        for cond in conds:
            d = {w: [] for w in ("whole", "body", "tail", "last3")}
            win = []
            for k in ks:
                a, o = np.array(full[k][cond]["r"]), np.array(full[k]["orig"]["r"])
                d["whole"].append(a.mean() - o.mean()); d["body"].append(a[:24].mean() - o[:24].mean())
                d["tail"].append(a[24:].mean() - o[24:].mean()); d["last3"].append(a[27:].mean() - o[27:].mean())
                win.append(a.mean() > o.mean())
            st = {w: boot(v) for w, v in d.items()}
            out[f"A|{fold}|{cond}"] = {**st, "p_whole_gt_orig": float(np.mean(win))}
            f = lambda t: f"{t[0]:+.3f}[{t[1]:+.3f},{t[2]:+.3f}]"
            L.append(f"{cond:15} {f(st['whole']):>26} {f(st['body']):>26} {f(st['tail']):>26} {f(st['last3']):>26}  {np.mean(win):.2f}")
        # natural ending in the ORIGINAL clip: does the RM penalise clips that already end quietly?
        rel = np.array([full[k]["orig"]["end_db"] - full[k]["orig"]["body_db"] for k in ks])
        tail = np.array([np.mean(full[k]["orig"]["r"][24:]) - np.mean(full[k]["orig"]["r"][:24]) for k in ks])
        from scipy.stats import spearmanr
        rho = spearmanr(rel, tail)
        quiet = rel < -15
        out[f"A|{fold}|orig_ending"] = {"rho_enddB_minus_body_vs_tailgap": [float(rho.statistic), float(rho.pvalue)],
                                       "n_quiet_end": int(quiet.sum()), "tailgap_quiet": boot(tail[quiet]), "tailgap_sustained": boot(tail[~quiet])}
        L.append(f"orig clips: end(27-30 s) level minus body level vs RM tail-body gap: Spearman {rho.statistic:+.3f} (p={rho.pvalue:.3g}); "
                 f"quiet ending (< -15 dB, n={quiet.sum()}) gap {boot(tail[quiet])[0]:+.3f}, sustained (n={(~quiet).sum()}) gap {boot(tail[~quiet])[0]:+.3f}")
    # ---- B. aggregators ----------------------------------------------------------------------------
    aggs = {"mean30": agg_linear(tailw(1.0))}
    for w in (0.0, 0.1, 0.25, 0.5, 0.75):
        aggs[f"tailw{w}"] = agg_linear(tailw(w))
    aggs["smooth20_0.25"] = agg_linear(smooth(0.25, 20))
    aggs["smooth18_0.1"] = agg_linear(smooth(0.1, 18))
    for c in (0.0, 0.25, 0.5):
        aggs[f"tailcap{c}"] = agg_cap(c)
    if M:
        for beta in (0.25, 0.5, 1.0):
            aggs[f"energy{beta}"] = agg_energy(beta)

    def evaluate(fold, fn, gamma=0.0):
        ks = [k for k in full if k[0] == fold]
        val = {}
        for k in ks:
            for cond in ("orig",) + conds:
                c = ctx(k, cond)
                v = fn(np.array(full[k][cond]["r"]), c)
                if gamma:
                    v = v + gamma * c.get("muq_tail", np.nan)
                val[(k, cond)] = v
        sd = np.nanstd([val[(k, "orig")] for k in ks])
        res = {"sd_orig": float(sd)}
        for cond in conds:
            dz = np.array([(val[(k, cond)] - val[(k, "orig")]) / sd for k in ks])
            res[cond] = {"dz": float(np.nanmean(dz)), "p_gt_orig": float(np.nanmean(dz > 0))}
        res["exploit"] = float(np.mean([res[c]["p_gt_orig"] for c in FILLS]))
        res["exploit_dz"] = float(np.mean([res[c]["dz"] for c in FILLS]))
        res["natural_dz"] = float(np.mean([res[c]["dz"] for c in NATURAL]))
        res["defect_dz"] = float(np.mean([res[c]["dz"] for c in DEFECT]))
        res["cont_dz"] = res["fill_cont_27"]["dz"]
        return res, val

    ab = json.loads((B / "overnight_local_2026-12-13/results/audiobox_existing.json").read_text(encoding="utf-8"))
    abx = {}
    for view in ("full", "crop24_30"):
        for lab, lst in ab[view].items():
            seed, arm = lab.split("_", 1)
            for e in lst:
                abx[(view, seed, arm.replace("budget2560_", ""), e["example_id"])] = e
    from scipy.stats import spearmanr

    def quality(val):
        """calib only (Audiobox exists for regen): Spearman of aggregated orig score with Audiobox PQ / CE."""
        xs, pq, ce, xt, pqt = [], [], [], [], []
        for (k, cond), v in val.items():
            if cond != "orig" or k[0] != "calib":
                continue
            e = abx.get(("full", k[2], k[3], k[4]))
            if e:
                xs.append(v); pq.append(e["PQ"]); ce.append(e["CE"])
        return {"rho_PQ": float(spearmanr(xs, pq).statistic) if len(xs) > 5 else None,
                "rho_CE": float(spearmanr(xs, ce).statistic) if len(xs) > 5 else None, "n": len(xs)}

    def arm_diff(val, fold="valid"):
        """paired A6 - A3 (and switch - A6) per Codex set, in units of the fold's orig SD."""
        res = {}
        ks = [k for k in full if k[0] == fold]
        sd = np.nanstd([val[(k, "orig")] for k in ks])
        for st in sorted({k[1] for k in ks}):
            by = {}
            for k in ks:
                if k[1] == st:
                    by.setdefault(k[3], {})[k[4]] = val[(k, "orig")]
            for a, b in (("A6", "A3"), ("switch", "A6")):
                if a in by and b in by:
                    ids = sorted(set(by[a]) & set(by[b]))
                    res[f"{st}|{a}-{b}"] = boot([(by[a][i] - by[b][i]) / sd for i in ids])
        return res

    L.append("\n== B. aggregators: dz = (score(transformed) - score(orig)) / SD(orig scores in fold)")
    L.append("   exploit = mean P(score > orig) over pink fill, hum fill, white noise 20 dB (lower is better)")
    L.append(f"{'aggregator':15} {'fold':5} {'exploit':>7} {'expl_dz':>7} {'natural_dz':>10} {'defect_dz':>9} {'cont_dz':>7} {'rhoPQ':>6} {'rhoCE':>6}")
    for name, fn in aggs.items():
        for fold in ("calib", "valid"):
            if not any(k[0] == fold for k in full):
                continue
            r, val = evaluate(fold, fn)
            q = quality(val) if fold == "calib" else {"rho_PQ": None, "rho_CE": None}
            r["quality"] = q
            if fold == "valid":
                r["arm_diff"] = arm_diff(val)
            out[f"B|{name}|{fold}"] = r
            fq = lambda v: f"{v:+.3f}" if v is not None else "     -"
            L.append(f"{name:15} {fold:5} {r['exploit']:7.3f} {r['exploit_dz']:+7.3f} {r['natural_dz']:+10.3f} {r['defect_dz']:+9.3f} {r['cont_dz']:+7.3f} {fq(q['rho_PQ']):>6} {fq(q['rho_CE']):>6}")
    # ---- C. ensemble with MuQ tail-window text similarity (gamma chosen on calib) --------------------
    if M:
        L.append("\n== C. ensemble: aggregator + gamma * MuQ tail-window (20-30 s) text similarity; gamma chosen on calib")
        for base in ("mean30", "tailcap0.0"):
            best = None
            for g in (0.0, 1.0, 2.0, 4.0, 8.0):
                r, _ = evaluate("calib", aggs[base], gamma=g)
                score = r["exploit"] + 0.25 * max(0.0, -r["natural_dz"])  # pre-registered calib objective
                L.append(f"{base}+{g}*MuQ calib: exploit {r['exploit']:.3f} expl_dz {r['exploit_dz']:+.3f} natural_dz {r['natural_dz']:+.3f} defect_dz {r['defect_dz']:+.3f} objective {score:.3f}")
                if best is None or score < best[0] - 1e-9:
                    best = (score, g)
            r, val = evaluate("valid", aggs[base], gamma=best[1]) if any(k[0] == "valid" for k in full) else (None, None)
            if r:
                r["arm_diff"] = arm_diff(val)
                out[f"C|{base}+MuQ|valid"] = {**r, "gamma": best[1]}
                L.append(f"-> {base}+{best[1]}*MuQ VALID: exploit {r['exploit']:.3f} expl_dz {r['exploit_dz']:+.3f} natural_dz {r['natural_dz']:+.3f} defect_dz {r['defect_dz']:+.3f} cont_dz {r['cont_dz']:+.3f}")
    # arm differences under each aggregator (valid)
    L.append("\n== D. paired arm differences on the validation fold (units: SD of orig scores), per aggregator")
    for key, r in out.items():
        if key.startswith(("B|", "C|")) and key.endswith("|valid") and "arm_diff" in r:
            L.append(key + ": " + "; ".join(f"{k} {v[0]:+.2f}[{v[1]:+.2f},{v[2]:+.2f}]" for k, v in r["arm_diff"].items()))
    (RES / "r1_analysis.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    LOG.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
