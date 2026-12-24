"""Prompt-bootstrap CI and paired permutation p for the across-prompt diversity difference (REAL; regenerated 2560-sample
models, development prompts).  Diversity = mean pairwise cosine distance between MuQ clip embeddings of one arm (one clip
per prompt), as in report.py.  The difference arm - A3 (same training seed) is resampled over prompts (bootstrap of the
prompt set, pairs i != j only) and tested by a paired label swap within each prompt.  Also per 10 s window (MuQ window
embeddings 0-10 / 10-20 / 20-30 s), to see whether the drop is only at the ending.  Writes results/diversity_ci.json.
usage: python diversity_ci.py [B]"""
import json, sys
from collections import defaultdict
import numpy as np
import core
import report as rp
from extract import rows


def div(E, idx):
    X = E[idx] / np.linalg.norm(E[idx], axis=1, keepdims=True)
    S = X @ X.T
    n = len(idx)
    same = idx[:, None] == idx[None, :]          # bootstrap duplicates are not distinct prompt pairs
    return float((1 - S)[~same].mean()) if (~same).any() else float("nan")


def main(B=2000):
    by = defaultdict(dict)
    for r in rows(core.ROOT / "results/manifest.csv"):
        by[(r["set"], r["training_seed"], r["arm"])][r["example_id"]] = r["uid"]
    rng = np.random.default_rng(0)
    out = {"label": "REAL: regenerated 2560-sample models, development prompts; MuQ across-prompt diversity", "B": B}
    def win(uid, w):
        return np.load(core.ROOT / "cache" / "muq" / f"{uid}.npz")["win"][w]
    for view in ("full", "win0", "win1", "win2"):
      for seed, arms in (("42", ("A0", "A6", "B1")), ("45", ("A0", "A6", "A6_perm"))):
        ref = by[("regen2560", seed, "A3")]
        for arm in arms:
            d = by[("regen2560", seed, arm)]
            keys = sorted(set(d) & set(ref))
            f = (lambda u: rp.emb(u, "muq")) if view == "full" else (lambda u, w=int(view[-1]): win(u, w))
            Ea = np.stack([f(d[k]) for k in keys]); Er = np.stack([f(ref[k]) for k in keys])
            n = len(keys); full = np.arange(n)
            obs = div(Ea, full) - div(Er, full)
            boots = [div(Ea, i) - div(Er, i) for i in (rng.integers(0, n, n) for _ in range(B))]
            perm = []
            for _ in range(B):
                sw = rng.random(n) < 0.5
                X, Y = np.where(sw[:, None], Er, Ea), np.where(sw[:, None], Ea, Er)
                perm.append(div(X, full) - div(Y, full))
            perm = np.abs(np.array(perm))
            tag = f"s{seed}_{arm}_minus_A3" + ("" if view == "full" else f"_{view}")
            out[tag] = {"div_arm": div(Ea, full), "div_A3": div(Er, full), "n_prompts": n, "diff": obs, "ci95": [float(np.quantile(boots, .025)),
                                              float(np.quantile(boots, .975))],
                                              "perm_p_two_sided": float((1 + (perm >= abs(obs)).sum()) / (1 + B))}
            print(tag, json.dumps(out[tag]))
    json.dump(out, open(core.ROOT / "results/diversity_ci.json", "w"), indent=1)


if __name__ == "__main__":
    main(*map(int, sys.argv[1:2]))
