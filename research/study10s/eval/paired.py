"""Paired differences between two arms on the same (example_id, k), with a paired prompt bootstrap.

  python paired.py --a <armA>/per_clip.csv --b <armB>/per_clip.csv --out paired.json [--metrics m1,m2] [--B 10000]

For each metric: d(e, k) = B - A on every (example_id, k) present in both files with finite values. The point estimate
is the mean over prompts of the per-prompt mean difference (every prompt weighs the same, whatever its number of k).
95% CI: percentile bootstrap over prompts (resample example_ids with replacement, B = 10000 by default, seed 0); the
k-level differences of a drawn prompt stay together (paired prompt / cluster bootstrap). Rows without a partner are
counted and reported, never imputed; rows whose seeds differ between A and B are excluded and counted. With very
few prompts (e.g. 20) the percentile CI is slightly too narrow; with one prompt it has zero width.
"""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

ID_COLS = {"example_id", "k", "seed", "seed_matches_rule", "arm", "wav", "wav_sha256", "duration_s", "gen_gpu",
           "ref_ytid", "ref_found"}


def read(path):
    out = {}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            key = (r["example_id"], int(r["k"]))
            if key in out:
                raise ValueError(f"{path}: duplicate row for {key}")
            out[key] = r
    if not out:
        raise ValueError(f"{path}: no rows")
    return out


def num(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return math.nan
    return x


def prompt_bootstrap(diffs_by_prompt, B=10000, seed=0, alpha=.05):
    """diffs_by_prompt: list of 1-d arrays (the k-level B - A differences of each prompt)."""
    m = np.array([np.mean(d) for d in diffs_by_prompt], np.float64)
    n = len(m)
    if n == 0:
        return None
    rng = np.random.default_rng(seed)
    boot = m[rng.integers(0, n, (B, n))].mean(1)
    return {"mean_diff": float(m.mean()), "ci95": [float(np.quantile(boot, alpha / 2)), float(np.quantile(boot, 1 - alpha / 2))],
            "n_prompts": n, "n_pairs": int(sum(len(d) for d in diffs_by_prompt)), "B": B, "seed": seed}


def paired(a, b, metrics=None, B=10000, seed=0):
    both = sorted(set(a) & set(b))
    mismatch = [k for k in both if str(a[k].get("seed", "")) != str(b[k].get("seed", ""))]
    common = [k for k in both if k not in set(mismatch)]  # a pair must share the generation seed; others are excluded
    cols = metrics or [c for c in next(iter(a.values())) if c not in ID_COLS]
    out = {"n_common": len(common), "only_in_a": len(set(a) - set(b)), "only_in_b": len(set(b) - set(a)),
           "seed_mismatch_excluded": len(mismatch), "metrics": {}}
    for c in cols:
        by_p = {}
        for key in common:
            x, y = num(a[key].get(c)), num(b[key].get(c))
            if math.isfinite(x) and math.isfinite(y):
                by_p.setdefault(key[0], []).append(y - x)
        r = prompt_bootstrap([np.array(v) for v in by_p.values()], B=B, seed=seed)
        out["metrics"][c] = r if r else {"mean_diff": None, "n_prompts": 0, "note": "no finite pairs"}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--metrics")
    ap.add_argument("--B", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    x = ap.parse_args(argv)
    res = paired(read(x.a), read(x.b), x.metrics.split(",") if x.metrics else None, x.B, x.seed)
    res.update(a=str(Path(x.a).resolve()), b=str(Path(x.b).resolve()), difference="B - A",
               method="paired prompt bootstrap, percentile 95% CI")
    Path(x.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    if res["seed_mismatch_excluded"]:
        print(f"WARNING: {res['seed_mismatch_excluded']} (example_id, k) rows have different seeds in A and B; excluded")
    return res


if __name__ == "__main__":
    main()
