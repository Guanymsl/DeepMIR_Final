"""XM NFT arm (P2_XM_nft_c4428em6_s42/43/44): the preregistered descriptive comparison. Report only, no verdict.

Rules: PHASE2X_W26F_PREREG.md section B, PHASE2X_W26J_PREREG.md (Analysis), XM_EPS_PREREG_AMENDMENT_1.md A3.3 and A4.
Estimator = the report pipeline's stage_stats.py: rng 42, 4000 prompt resamples, the first 1000 for FAD.
D100 dev set only; test100 is not used.
Usage: OPENBLAS_NUM_THREADS=1 python -X utf8 xm_nft_arm.py <data_dir> <out.json>
<data_dir>: xm_s4x, formal_s4x, base_ws4, base5090, ws2_X01b (per_clip.csv + _features.npz), reference.{json,npz}, expr4lib/
"""
import json, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
D = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(D / "expr4lib"))
import numpy as np
from ext import phase2_paired_results as P, score as S

SEEDS = (42, 43, 44)
ARMS = {"base_ws4": ("base_ws4", "base"), "base5090": ("base5090", "base"), "base5070": ("ws2_X01b", "base"),
        "formal5070_s42": ("ws2_X01b", "nft_u200"),
        **{f"xm_s{s}": (f"xm_s{s}", None) for s in SEEDS}, **{f"formal_s{s}": (f"formal_s{s}", None) for s in SEEDS}}


def load():
    arms, ids = {}, None
    for k, (d, model) in ARMS.items():
        i, m, f = P.load_arm(D / d, model)
        ids = ids or i
        assert i == ids, k
        arms[k] = (m, f)
    return arms, ids


def fad_vector(k):
    arms, ids = load()
    draws = np.random.default_rng(42).integers(len(ids), size=(4000, len(ids)))
    index = {p: i for i, p in enumerate(json.loads((D / "reference.json").read_text("utf-8-sig"))["ids"])}
    with np.load(D / "reference.npz", allow_pickle=False) as c:
        ref = c["vggish"][[index[p] for p in ids]].astype(np.float64)
    ev = S.E(); r, a = ev.ClipStats(list(ref)), ev.ClipStats(list(arms[k][1]))
    return k, np.array([ev.frechet_distance(*a.stats(p), *r.stats(p)) for p in np.vstack([np.arange(len(ids)), draws[:1000]])])


def main():
    arms, ids = load()
    draws = np.random.default_rng(42).integers(len(ids), size=(4000, len(ids)))
    with ProcessPoolExecutor(min(5, os.cpu_count() // 2)) as ex:
        fad = dict(ex.map(fad_vector, ARMS))

    def contrast(var):
        r = {}
        for m in P.METRICS:
            v = sum(c * arms[a][0][m] for a, c in var.items())
            r[m] = [float(v.mean()), *np.quantile(v[draws].mean(1), [.025, .975]).tolist()]
        v = sum(c * fad[a] for a, c in var.items())
        r["fad"] = [float(v[0]), *np.quantile(v[1:], [.025, .975]).tolist()]
        return r

    def gq(r):
        ok = r["clap"][1] >= -.01 and r["fad"][2] <= .5 and r["kl_passt"][2] <= .05
        better = r["clap"][1] > 0 or r["fad"][2] < 0 or r["kl_passt"][2] < 0
        return ("PASS" if better else "NONINF") if ok else "FAIL"

    out = {"what": "XM NFT arm, c_ref 4.428e-3 vs formal c_ref 1e-4; descriptive, report only", "set": "D100",
           "cards": {"xm": "trained and generated on an RTX 5070 Ti (ws4)", "formal": "trained and generated on an RTX 5090"},
           "abs": {k: {**{m: float(v[0][m].mean()) for m in P.METRICS}, "fad": float(fad[k][0])} for k, v in arms.items()},
           "xm_vs_base": {}, "formal_vs_base": {}, "xm_minus_formal_raw": {}, "xm_minus_formal_did": {}, "sensitivity_s42": {}}
    for s in SEEDS:
        x, f = f"xm_s{s}", f"formal_s{s}"
        for name, var in (("xm_vs_base", {x: 1, "base_ws4": -1}), ("formal_vs_base", {f: 1, "base5090": -1}),
                          ("xm_minus_formal_raw", {x: 1, f: -1}),
                          ("xm_minus_formal_did", {x: 1, "base_ws4": -1, f: -1, "base5090": 1})):
            r = contrast(var)
            if name.endswith("base"): r["gq"] = gq(r)
            out[name][f"s{s}"] = r
    t = out["sensitivity_s42"]
    t["formal5070_vs_base5070"] = contrast({"formal5070_s42": 1, "base5070": -1})
    t["xm_minus_formal5070_did"] = contrast({"xm_s42": 1, "base_ws4": -1, "formal5070_s42": -1, "base5070": 1})
    out["across_seeds"] = {n: {m: {"mean": float(np.mean([out[n][f"s{s}"][m][0] for s in SEEDS])),
                                   "k_positive_of_3": sum(out[n][f"s{s}"][m][0] > 0 for s in SEEDS)}
                               for m in (*P.METRICS, "fad")} for n in ("xm_vs_base", "xm_minus_formal_raw", "xm_minus_formal_did")}
    Path(sys.argv[2]).write_text(json.dumps(out, indent=1), "utf-8")
    for n in ("xm_vs_base", "formal_vs_base", "xm_minus_formal_raw", "xm_minus_formal_did", "sensitivity_s42"):
        for k, r in out[n].items():
            print(f"{n:20s} {k:24s}", " ".join(f"{m}={r[m][0]:+.3f}[{r[m][1]:+.3f},{r[m][2]:+.3f}]" for m in ("m3", "clap", "kl_passt", "fad", "centroid_hz")), r.get("gq", ""))
    print(json.dumps(out["across_seeds"])[:900])


if __name__ == "__main__":
    main()
