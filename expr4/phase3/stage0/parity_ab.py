"""Audiobox cross-device parity on identical files (same sha256): cluster CPU vs local GPU (or any two score CSVs).

  python parity_ab.py --a <cpu scores csv(s)> --b <gpu scores csv> --out parity_audiobox.json [--tol 1e-3]
Pass = max |a - b| <= tol for CE and PQ (the two axes used by Stage 0). CU / PC are reported only.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s0common as S  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", nargs="+", required=True)
    ap.add_argument("--b", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tol", type=float, default=1e-3)
    a = ap.parse_args()
    A = {(r["clip_id"], r["sha256"]): r for f in a.a for r in S.read_csv(f)}
    B = {(r["clip_id"], r["sha256"]): r for f in a.b for r in S.read_csv(f)}
    keys = sorted(set(A) & set(B))
    res = {"n_common_files": len(keys), "tolerance": a.tol,
           "device_a": sorted({A[k]["device_name"] for k in keys}), "device_b": sorted({B[k]["device_name"] for k in keys}),
           "torch_a": sorted({A[k]["torch"] for k in keys}), "torch_b": sorted({B[k]["torch"] for k in keys}),
           "variants": sorted({k[0].split("|")[1] for k in keys}), "axes": {}}
    for ax in ("ce", "pq", "cu", "pc"):
        x = np.array([float(A[k][ax]) for k in keys])
        y = np.array([float(B[k][ax]) for k in keys])
        d = np.abs(x - y)
        res["axes"][ax] = {"max_abs_diff": float(d.max()), "mean_abs_diff": float(d.mean()),
                           "mean_signed_a_minus_b": float((x - y).mean()), "pearson": float(np.corrcoef(x, y)[0, 1])}
    res["pass"] = bool(len(keys) >= 50 and all(res["axes"][ax]["max_abs_diff"] <= a.tol for ax in ("ce", "pq")))
    S.write_json(a.out, res)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
