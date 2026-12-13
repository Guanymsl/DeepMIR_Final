"""Markdown tables from scripts/credit_toy.py output: tuned gain (fraction of the way to the optimum)."""
import json
import sys

FRAMEWORKS = ("SF", "NFT", "AWM", "AWMc")


def table(path, scenario, extra=False):
    rows = [r for r in json.load(open(path))["results"] if r["scenario"] == scenario]
    configs = list(dict.fromkeys(r["credit"] for r in rows))
    by = {(r["framework"], r["credit"]): r for r in rows}
    head = "| credit | " + " | ".join(FRAMEWORKS) + (" | SF noise/signal | SF cos |" if extra else " |")
    out = [head, "|" + "---|" * (len(FRAMEWORKS) + 1 + 2 * extra)]
    for c in configs:
        cells = []
        for f in FRAMEWORKS:
            r = by.get((f, c))
            cells.append("—" if r is None or r.get("diverged") else f"{r['gain']:.3f} ± {r['se']:.3f}")
        if extra:
            r = by[("SF", c)]
            cells += ["—", "—"] if r.get("diverged") else [f"{r['noise_to_signal']:.0f}", f"{r['cos']:.2f}"]
        out.append(f"| {c} | " + " | ".join(cells) + " |")
    return "\n".join(out)


if __name__ == "__main__":
    path = sys.argv[1]
    for scenario in sys.argv[2:]:
        print(f"\n**{scenario}**\n")
        print(table(path, scenario, extra=True))
