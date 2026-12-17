"""Is the A6 - A3 embedding shift common to all prompts?  (REAL; MuQ clip embeddings from the cache; RB8 check)
For a contrast X - Y on the same prompts, d_c = u_X,c - u_Y,c with unit-normalised MuQ embeddings u.
  common fraction f = ||mean_c d_c||^2 / mean_c ||d_c||^2   (1 = every prompt moves the same way; ~1/n = no common part)
  null: random sign flips of d_c (= label swap within each prompt), 2000 draws -> one-sided p.
Also: cosine between common shifts (A6 - A3 across training seeds; A6 - A3 vs counterfactual edits orig -> edit on base
clips), and across-prompt diversity of the 24-prompt pair sets.  No clip / prompt identifiers in the output.
Writes results/common_shift.json.  usage: python common_shift.py [B]"""
import json, sys
from collections import defaultdict
import numpy as np
import core
import report as rp
from extract import rows


def unit(X):
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def div(X):
    Y = unit(X); n = len(Y)
    return float((1 - Y @ Y.T)[~np.eye(n, dtype=bool)].mean())


def main(B=2000):
    by = defaultdict(dict)
    for r in rows(core.ROOT / "results/manifest.csv"):
        by[(r["set"], r["training_seed"], r["arm"])][r["example_id"]] = r["uid"]
    E = lambda u: rp.emb(u, "muq")
    rng = np.random.default_rng(0)
    out = {"label": "REAL; MuQ clip embeddings; development prompts; RB8 common-shift check", "B": B, "contrasts": {},
           "common_shift_cosines": {}, "pair_set_diversity": {}}
    shifts = {}

    def contrast(name, kx, ky):
        if kx not in by or ky not in by:
            return
        ids = sorted(set(by[kx]) & set(by[ky]))
        if len(ids) < 10 or not all(E(by[kx][i]) is not None and E(by[ky][i]) is not None for i in ids):
            return
        D = unit(np.stack([E(by[kx][i]) for i in ids])) - unit(np.stack([E(by[ky][i]) for i in ids]))
        n = len(ids)
        f = float(np.sum(D.mean(0) ** 2) / np.mean(np.sum(D ** 2, 1)))
        null = [float(np.sum((D * s[:, None]).mean(0) ** 2) / np.mean(np.sum(D ** 2, 1)))
                for s in (rng.choice([-1.0, 1.0], n) for _ in range(B))]
        out["contrasts"][name] = {"n": n, "common_fraction": f, "null_mean": float(np.mean(null)),
                                  "null_q95": float(np.quantile(null, .95)),
                                  "p_one_sided": float((1 + sum(x >= f for x in null)) / (1 + B)),
                                  "mean_shift_norm": float(np.linalg.norm(D.mean(0))),
                                  "rms_shift_norm": float(np.sqrt(np.mean(np.sum(D ** 2, 1))))}
        shifts[name] = D.mean(0)

    for sd, arms in (("42", ("A6", "B1", "A0")), ("45", ("A6", "A6_perm", "A0"))):
        for a in arms:
            contrast(f"regen2560 s{sd} {a} - A3", ("regen2560", sd, a), ("regen2560", sd, "A3"))
    pair_sets = sorted({k[:2] for k in by if k[0].startswith("pair")})
    for st, sd in pair_sets:
        safe = st.replace(":", "/").replace("_320", "@320").replace("_1280", "@1280")
        for a in ("A6", "A6to3_switch"):
            contrast(f"{safe} s{sd} {a} - A3", (st, sd, a), (st, sd, "A3"))
        for a in ("A3", "A6", "A6to3_switch"):
            k = (st, sd, a)
            if k in by and all(E(u) is not None for u in by[k].values()):
                out["pair_set_diversity"][f"{safe} s{sd} {a}"] = {"n": len(by[k]),
                                                                   "div": div(np.stack([E(u) for u in by[k].values()]))}
    tf = sorted({k[2] for k in by if k[0] == "cf" and k[2] != "orig"})
    for t in tf:
        for sd in ("42", "45"):
            contrast(f"cf s{sd} {t} - orig", ("cf", sd, t), ("cf", sd, "orig"))
    cos = lambda a, b: float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))
    names = list(shifts)
    a6 = [n for n in names if n.startswith("regen2560") and " A6 - " in n]
    if len(a6) == 2:
        out["common_shift_cosines"]["A6-A3 s42 vs s45"] = cos(shifts[a6[0]], shifts[a6[1]])
    for n in a6 + [x for x in names if x.startswith(("regen2560 s42 B1", "regen2560 s45 A6_perm"))]:
        for t in tf:
            c = [cos(shifts[n], shifts[f"cf s{sd} {t} - orig"]) for sd in ("42", "45") if f"cf s{sd} {t} - orig" in shifts]
            if c:
                out["common_shift_cosines"][f"{n} vs edit {t}"] = float(np.mean(c))
    json.dump(out, open(core.ROOT / "results/common_shift.json", "w"), indent=1)
    for k, v in out["contrasts"].items():
        print(f"{k}: f={v['common_fraction']:.3f} null={v['null_mean']:.3f} q95={v['null_q95']:.3f} p={v['p_one_sided']:.4f} "
              f"|mean|={v['mean_shift_norm']:.3f} rms={v['rms_shift_norm']:.3f}")
    for k, v in out["common_shift_cosines"].items():
        print("COS", k, round(v, 3))
    for k, v in out["pair_set_diversity"].items():
        print("DIV", k, round(v["div"], 3))


if __name__ == "__main__":
    main(*map(int, sys.argv[1:2]))
