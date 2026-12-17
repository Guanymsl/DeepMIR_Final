"""M2: MuQ-MuLan text-audio alignment analysis on cached embeddings (CPU).

Similarity = mean over the window set of cos(window latent, caption latent) (MuQ itself averages
10-s clip latents, so for 'full' this equals its own long-audio procedure). 'margin' subtracts the
mean similarity of the same audio to all other captions (controls generic audio-side shifts).
Windows (only real 10-s windows, see m1): full=[0,10,20], first18=[0,8], first24=[0,7,14],
center10=[10], pretail=[14] (14-24 s), tail=[20] (20-30 s).
MuQ is another model proxy, not a human quality judgement.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from c2 import AUD, B, CACHE, RES, captions, ci, registry, write  # noqa: E402

ST = (0, 7, 8, 10, 14, 20)
WSET = {"full": (0, 10, 20), "first18": (0, 8), "first24": (0, 7, 14), "center10": (10,), "pretail": (14,), "tail": (20,)}
VOCAL = re.compile(r"\b(vocal|vocals|vocalist|singer|singers|singing|sings|sung|voice|voices|choir|rap|rapper|rapping|chant|chanting|lyrics|humming)\b", re.I)
NONVOC = re.compile(r"\b(instrumental|no vocals|without vocals|no singer|no voice)\b", re.I)
PAIRS = [("regen2560", "s42", "A6", "A3"), ("regen2560", "s42", "A6", "base"), ("regen2560", "s42", "A3", "base"), ("regen2560", "s42", "B1", "A3"),
         ("regen2560", "s45", "A6", "A3"), ("regen2560", "s45", "A6", "base"), ("regen2560", "s45", "A3", "base"),
         ("regen2560", "s45", "A6", "A6_perm"), ("regen2560", "s45", "A6_perm", "A3"),
         ("R0_1280", "s42", "A6", "A3"), ("s50_1280", "s50", "A6", "A3"), ("s50_1280", "s50", "switch", "A6"),
         ("s50_1280", "s50", "switch", "A3"), ("R2_320", "r2", "A6", "A3"), ("R2lr_320", "r2lr", "A6", "A3")]


def main():
    A = np.load(CACHE / "muq_audio.npz")
    Tz = np.load(CACHE / "muq_text.npz")
    tid = list(Tz.files)
    T = np.stack([Tz[k] for k in tid]).astype(np.float32)
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    cap = captions()
    reg = registry()
    rows = {}
    for r in reg:
        key = f"{r['set']}|{r['seed']}|{r['arm']}|{r['id']}"
        j = tid.index(r["id"])
        d = {"set": r["set"], "seed": r["seed"], "arm": r["arm"], "id": r["id"], "rm": r["r"],
             "clap_c10": r.get("clap_c10"), "clap_win": r.get("clap_win"), "lufs": float(A[f"{key}|lufs"][0])}
        for norm in ("orig", "lufs16"):
            L = A[f"{key}|{norm}"].astype(np.float32)
            L /= np.linalg.norm(L, axis=1, keepdims=True)
            S = L @ T.T  # windows x captions
            for w, starts in WSET.items():
                idx = [ST.index(s) for s in starts]
                s = S[idx].mean(0)
                d[f"{norm}_{w}"] = float(s[j])
                d[f"{norm}_{w}_margin"] = float(s[j] - np.delete(s, j).mean())
            d[f"{norm}_tail_minus_pretail"] = d[f"{norm}_tail"] - d[f"{norm}_pretail"]
            d[f"{norm}_tail_minus_pretail_margin"] = d[f"{norm}_tail_margin"] - d[f"{norm}_pretail_margin"]
        c = cap[r["id"]]
        d["vocal"] = "nonvocal" if NONVOC.search(c) else ("vocal" if VOCAL.search(c) else "nonvocal")
        rows[(r["set"], r["seed"], r["arm"], r["id"])] = d
    metrics = [f"{n}_{w}{m}" for n in ("orig", "lufs16") for w in list(WSET) + ["tail_minus_pretail"] for m in ("", "_margin")]
    out = {"note": "MuQ-MuLan proxy; paired bootstrap over prompts; not human judgement", "pairs": {}, "subgroups": {}}

    def paired(s, seed, a, b, subset=None):
        ids = sorted(i for (S, sd, arm, i) in rows if S == s and sd == seed and arm == a and (S, sd, b, i) in rows)
        if subset:
            ids = [i for i in ids if rows[(s, seed, a, i)]["vocal"] == subset]
        res = {"n": len(ids)}
        for m in metrics:
            res[m] = ci([rows[(s, seed, a, i)][m] - rows[(s, seed, b, i)][m] for i in ids]) if len(ids) >= 5 else None
        return res, ids

    for p in PAIRS:
        out["pairs"]["|".join(p)], _ = paired(*p)
    # regen A6-A3 pooled over s42 and s45 (prompt pairs within seed)
    pool = []
    for seed in ("s42", "s45"):
        _, ids = paired("regen2560", seed, "A6", "A3")
        pool += [(seed, i) for i in ids]
    out["pairs"]["regen2560|pooled|A6|A3"] = {"n": len(pool), **{m: ci([rows[("regen2560", sd, "A6", i)][m] - rows[("regen2560", sd, "A3", i)][m] for sd, i in pool]) for m in metrics}}
    for sub in ("vocal", "nonvocal"):
        for p in (("regen2560", "s42", "A6", "A3"), ("regen2560", "s45", "A6", "A3"), ("s50_1280", "s50", "A6", "A3"), ("R0_1280", "s42", "A6", "A3")):
            out["subgroups"][f"{'|'.join(p)}|{sub}"], _ = paired(*p, subset=sub)
    out["vocal_counts"] = {s: int(sum(1 for (S, sd, arm, i), d in rows.items() if arm == "A3" and d["vocal"] == s)) for s in ("vocal", "nonvocal")}
    # correlations
    cor = {}
    allr = list(rows.values())

    def rm_win(d, a, b):
        return float(np.mean(d["rm"][a:b]))

    def sp(x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        ok = np.isfinite(x) & np.isfinite(y)
        rho, pv = spearmanr(x[ok], y[ok])
        return {"rho": float(rho), "p": float(pv), "n": int(ok.sum())}

    for s in ("regen2560", "R0_1280", "s50_1280", "R2_320", "R2lr_320"):
        dd = [d for d in allr if d["set"] == s and d["rm"] is not None]
        cor[f"{s}|muq_full~rm_whole"] = sp([d["orig_full"] for d in dd], [rm_win(d, 0, 30) for d in dd])
        cor[f"{s}|muq_first24~rm_body24"] = sp([d["orig_first24"] for d in dd], [rm_win(d, 0, 24) for d in dd])
        cor[f"{s}|muq_tail~rm_tail6"] = sp([d["orig_tail"] for d in dd], [rm_win(d, 24, 30) for d in dd])
        cor[f"{s}|muq_full_margin~rm_whole"] = sp([d["orig_full_margin"] for d in dd], [rm_win(d, 0, 30) for d in dd])
        cc = [d for d in dd if d["clap_c10"] is not None]
        if cc:
            cor[f"{s}|muq_center10~clap_center10"] = sp([d["orig_center10"] for d in cc], [d["clap_c10"] for d in cc])
            cor[f"{s}|muq_full~clap_windows"] = sp([d["orig_full"] for d in cc], [d["clap_win"] for d in cc])
    # paired-difference agreement A6-A3 (per prompt): MuQ vs RM, MuQ vs CLAP
    for p in [x for x in PAIRS if x[2] == "A6" and x[3] == "A3"]:
        s, seed, a, b = p
        ids = sorted(i for (S, sd, arm, i) in rows if S == s and sd == seed and arm == a and (S, sd, b, i) in rows)
        dm = [rows[(s, seed, a, i)]["orig_full"] - rows[(s, seed, b, i)]["orig_full"] for i in ids]
        dr = [rm_win(rows[(s, seed, a, i)], 0, 30) - rm_win(rows[(s, seed, b, i)], 0, 30) for i in ids]
        drb = [rm_win(rows[(s, seed, a, i)], 0, 24) - rm_win(rows[(s, seed, b, i)], 0, 24) for i in ids]
        cor[f"diff|{'|'.join(p)}|muq_full~rm_whole"] = sp(dm, dr)
        cor[f"diff|{'|'.join(p)}|muq_full~rm_body24"] = sp(dm, drb)
        if rows[(s, seed, a, ids[0])]["clap_c10"] is not None:
            dc_ = [rows[(s, seed, a, i)]["clap_c10"] - rows[(s, seed, b, i)]["clap_c10"] for i in ids]
            dmc = [rows[(s, seed, a, i)]["orig_center10"] - rows[(s, seed, b, i)]["orig_center10"] for i in ids]
            cor[f"diff|{'|'.join(p)}|muq_center10~clap_center10"] = sp(dmc, dc_)
    # Audiobox: regen per-clip absolute scores (full and crop0_24 views)
    ab = json.loads((B / "overnight_local_2026-12-13/results/audiobox_existing.json").read_text(encoding="utf-8"))
    for view, muqw in (("full", "orig_full"), ("crop0_24", "orig_first24")):
        xs, ys = {k: [] for k in ("PQ", "CE", "CU", "PC")}, {k: [] for k in ("PQ", "CE", "CU", "PC")}
        for lab, lst in ab[view].items():
            seed, arm = lab.split("_", 1)
            arm = arm.replace("budget2560_", "")
            for e in lst:
                d = rows.get(("regen2560", seed, arm, e["example_id"]))
                if d is None:
                    continue
                for k in xs:
                    xs[k].append(d[muqw]); ys[k].append(e[k])
        for k in xs:
            cor[f"regen2560|{muqw}~audiobox_{view}_{k}"] = sp(xs[k], ys[k])
    # Codex sets: paired Audiobox deltas (A6-A3, full_raw PQ) vs MuQ deltas
    for s, d_ in (("R0_1280", "R0_existing_1280"), ("R2_320", "R2_existing_320"), ("R2lr_320", "R2_lower_lr_pair_320")):
        f = AUD / d_ / "audiobox_rows.jsonl"
        if not f.exists():
            continue
        seed = {"R0_1280": "s42", "R2_320": "r2", "R2lr_320": "r2lr"}[s]
        xm, yp = [], []
        for line in f.read_text(encoding="utf-8").splitlines():
            e = json.loads(line)
            a6, a3 = rows.get((s, seed, "A6", e["example_id"])), rows.get((s, seed, "A3", e["example_id"]))
            if a6 and a3 and "full_raw" in e["delta"]:
                xm.append(a6["orig_full"] - a3["orig_full"]); yp.append(e["delta"]["full_raw"]["PQ"])
        if xm:
            cor[f"diff|{s}|muq_full~audiobox_full_PQ"] = sp(xm, yp)
    out["correlations"] = cor
    out["lufs_mean_by_set_arm"] = {f"{s}|{a}": float(np.mean([d["lufs"] for d in allr if d["set"] == s and d["arm"] == a]))
                                   for s, a in sorted({(d["set"], d["arm"]) for d in allr})}
    write(RES / "m2_muq_analysis.json", out)
    show = ["orig_full", "orig_first24", "orig_center10", "orig_tail", "orig_tail_minus_pretail", "lufs16_full", "orig_full_margin"]
    for k, v in out["pairs"].items():
        print(f"{k:32s} n={v['n']:3d} " + " ".join(f"{m.replace('orig_','')}={v[m][0]:+.4f}[{v[m][1]:+.3f},{v[m][2]:+.3f}]" for m in show))
    print("vocal counts", out["vocal_counts"])
    for k, v in out["subgroups"].items():
        if v.get("orig_full"):
            print(f"{k:40s} n={v['n']:3d} full={v['orig_full'][0]:+.4f}[{v['orig_full'][1]:+.3f},{v['orig_full'][2]:+.3f}]")
    for k, v in cor.items():
        print(f"{k:55s} rho={v['rho']:+.3f} p={v['p']:.3g} n={v['n']}")


if __name__ == "__main__":
    main()
