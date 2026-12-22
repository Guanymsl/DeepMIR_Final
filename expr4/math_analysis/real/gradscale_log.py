"""Extract the per-round gradient norm (and lr) from training_log.csv of the eps_probe runs (read-only, stdlib only).

Usage: python3 gradscale_log.py --root <EXPR4_ROOT> --out <OUT_DIR>
Writes <OUT_DIR>/gradscale_log.json: {run: {"round": [...], "grad_norm": [...], "lr": [...]}} for rounds 1-200.
The run list is the one of eps_probe.py (XM / REG excluded).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    src = (Path(__file__).resolve().parent / "eps_probe.py").read_text(encoding="utf-8")
    ns = {}
    start = src.index("RUNS = {")
    end = src.index("}\n", start) + 1
    exec(src[start:end], ns)                     # only the RUNS literal; torch is not needed here
    res = {}
    for label, rel in ns["RUNS"].items():
        p = Path(a.root) / rel / "training_log.csv"
        if not p.exists():
            res[label] = None
            continue
        rows = list(csv.DictReader(open(p, encoding="utf-8")))
        out = {"round": [], "grad_norm": [], "lr": []}
        for r in rows:
            try:
                rd = int(float(r["round"]))
            except (KeyError, ValueError):
                continue
            if rd > 200:
                continue
            out["round"].append(rd)
            out["grad_norm"].append(float(r["grad_norm"]) if r.get("grad_norm") not in (None, "") else None)
            out["lr"].append(float(r["lr"]) if r.get("lr") not in (None, "") else None)
        res[label] = out
    Path(a.out).mkdir(parents=True, exist_ok=True)
    json.dump(res, open(Path(a.out) / "gradscale_log.json", "w"), indent=0)
    print("wrote", sum(v is not None for v in res.values()), "runs")


if __name__ == "__main__":
    main()
