"""Features (features.py) of every P0-A intervention condition of every source clip, in memory (nothing written).

    python p0a_features.py --sources SRC.csv --out OUT.csv [--conditions ...]
Gives the feature-space direction of each intervention (for the RM-bias vs training-shift comparison).
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import features as F  # noqa: E402
import interventions as I  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--conditions", default=",".join(I.CONDITIONS))
    a = ap.parse_args()
    conds = a.conditions.split(",")
    src = list(csv.DictReader(open(a.sources, newline="")))
    with open(a.out, "w", newline="") as fo:
        w = csv.DictWriter(fo, ["prompt_id", "condition", "family", "dose"] + list(F.FEATURES))
        w.writeheader()
        for r in src:
            x, sr = F.load(r["path"])
            for c in conds:
                fam, dose = I.family_dose(c)
                w.writerow({"prompt_id": r["prompt_id"], "condition": c, "family": fam, "dose": dose,
                            **F.features(I.apply(x, sr, c), sr)})
    print(f"p0a features: {len(src)} sources x {len(conds)} conditions -> {a.out}")


if __name__ == "__main__":
    main()
