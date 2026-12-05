"""Paired differences between two test sets on identical (prompt, seed) pairs (notes/night3_data, notes/lc_data).

Usage (CPU only):
  CUDA_VISIBLE_DEVICES= $PY scripts/pairs.py --report-json report/report.json --out report/pairs.json X:Y ...
report.json comes from make_report.py (it names the rm_dragon heads used for rescoring).
Each X / Y is an eval tag; its dir is runs/eval/<tag>_test ("base" -> base_test).
Loads clips with make_report's own loader, so rm_dragon(_so) are rescored exactly as in the report.
Bootstrap resamples prompts (each prompt = a cluster of its seeds), 10000 reps, 95% percentile CI.
"""
import argparse, json, os, sys

import numpy as np

B = (os.environ.get("DEEPMIR_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root (README: layout)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch  # noqa: E402
import make_report as mr  # noqa: E402

METRICS = ["rm_ab", "rm_dragon", "rm_dragon_so", "clap_text", "PQ", "CE", "CU", "PC", "rms_db", "silence_frac"]

ap = argparse.ArgumentParser()
ap.add_argument("--report-json", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("pairs", nargs="+")
a = ap.parse_args()

info = json.load(open(a.report_json))["cross_rm_heads"]
heads = {}
for name, v in info.items():
    if "path" in v:
        dk = torch.load(v["path"], map_location="cpu", weights_only=True)
        heads[name] = (dk["Z"].float(), dk["alpha"].float(), float(dk["config"]["gamma"]))
cache = {}


def get(tag):
    if tag not in cache:
        cache[tag] = mr.load_gen(f"{B}/runs/eval/{tag}_test", heads)
    return cache[tag]


rng = np.random.default_rng(0)
res = {}
for pr in a.pairs:
    x, y = pr.split(":")
    A, Bb = get(x), get(y)
    if not A or not Bb:
        print(f"{x} - {y}: MISSING ({'x' if not A else 'y'})")
        res[pr] = None
        continue
    keys = sorted(set(A) & set(Bb))
    out = {"pairs": len(keys)}
    line = [f"{x} - {y} (pairs {len(keys)})"]
    for m in METRICS:
        by_p = {}
        for kk in keys:
            va, vb = A[kk].get(m), Bb[kk].get(m)
            if isinstance(va, (int, float)) and isinstance(vb, (int, float)) and va == va and vb == vb:
                by_p.setdefault(kk[0], []).append(va - vb)
        if not by_p:
            continue
        s = np.array([sum(v) for v in by_p.values()]); c = np.array([len(v) for v in by_p.values()])
        mean = s.sum() / c.sum()
        idx = rng.integers(0, len(s), size=(10000, len(s)))
        boots = s[idx].sum(1) / c[idx].sum(1)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        win = float(np.mean([d > 0 for v in by_p.values() for d in v]))
        sig = bool(lo > 0 or hi < 0)
        out[m] = {"mean": float(mean), "lo": float(lo), "hi": float(hi), "win": win, "n": int(c.sum()), "sig": sig}
        line.append(f"{m} {mean:+.4f}{'*' if sig else ''}")
    res[pr] = out
    print("  ".join(line), flush=True)
json.dump(res, open(a.out, "w"), indent=1)
print("wrote", a.out)
