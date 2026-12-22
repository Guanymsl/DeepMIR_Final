"""Index of every test100-derived CPU-analysis output, each labelled "use": "descriptive_only".

    python test100_index.py --results RESULTS_DIR [--out RESULTS_DIR/test100_outputs.json]

User rule (2026-12-22): a CPU analysis derived from test100 describes / diagnoses existing results only.  It is never
used for tuning, selection or gate design of any new method.  The index lists (a) whole files that are test100-only
(p0a_test100_*), and (b) mixed tables with the row filter that selects their test100 rows (family / prompt_set ==
"test100", or a comp_id starting with "test100:") and the number of such rows.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

RULE = ("test100 outputs describe / diagnose existing results only; never used for tuning, selection or gate design "
        "of any new method (user rule 2026-12-22)")


def test100_rows(path: Path) -> tuple[int, str]:
    n, how = 0, ""
    with open(path, newline="", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        cols = rd.fieldnames or []
        for r in rd:
            hit = False
            for c in ("family", "prompt_set"):
                if c in cols and (r.get(c) or "").lower() == "test100":
                    hit, how = True, f'{c} == "test100"'
            if not hit and "comp_id" in cols and (r.get("comp_id") or "").startswith("test100:"):
                hit, how = True, 'comp_id starts with "test100:"'
            n += hit
    return n, how


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out")
    a = ap.parse_args()
    res = Path(a.results)
    entries = []
    for p in sorted(res.glob("*.csv")):
        if p.name.startswith("p0a_test100_"):
            entries.append({"file": p.name, "scope": "whole file (test100 Base, P0-A replication)",
                            "use": "descriptive_only"})
            continue
        n, how = test100_rows(p)
        if n:
            entries.append({"file": p.name, "scope": "rows", "row_filter": how, "rows_test100": n,
                            "use": "descriptive_only"})
    for p in sorted(res.glob("p0a_test100_*.json")):
        entries.append({"file": p.name, "scope": "whole file", "use": "descriptive_only"})
    out = Path(a.out) if a.out else res / "test100_outputs.json"
    out.write_text(json.dumps({"use": "descriptive_only", "rule": RULE, "entries": entries}, indent=1) + "\n")
    print(f"test100_index: {len(entries)} entries -> {out}")


if __name__ == "__main__":
    main()
