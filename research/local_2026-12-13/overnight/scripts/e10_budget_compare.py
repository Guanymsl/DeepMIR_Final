"""E10: early-stopped A6 (1280 samples, update 320) vs A3 / A6 at 2560, from SAVED validation scores
(Codex takeover quality1280/, seed 42, 24 validation prompts x generation seeds). No generation.
Bootstrap over the 24 prompt pairs (one training seed: it says nothing about seed-to-seed spread)."""
import json
import random
from statistics import mean

from common import B, RES, write

Q = B / "codex_independent_audit/takeover_2026-12-12/quality1280"
SRC = {("A3", 1280): Q / "A3/scores.json", ("A6", 1280): Q / "A6/scores.json",
       ("A3", 2560): Q / "validation2560/A3/scores.json", ("A6", 2560): Q / "validation2560/A6/scores.json"}
METRICS = ("R", "body24_r", "tail6_r", "CLAP_center10s", "CLAP_windows", "bottom10", "trailing_silent_seconds", "rms")


def main():
    d = {k: {(r["example_id"], r["generation_seed"]): r for r in json.loads(p.read_text(encoding="utf-8"))["rows"]}
         for k, p in SRC.items()}
    for rows in d.values():
        for r in rows.values():
            r["body24_r"] = sum(r["r"][:24]) / 24
            r["tail6_r"] = sum(r["r"][24:]) / 6
    keys = sorted(d[("A3", 1280)])
    assert all(sorted(v) == keys for v in d.values()) and len(keys) == 24
    rng = random.Random(5)
    draws = [rng.choices(range(len(keys)), k=len(keys)) for _ in range(8192)]
    out = {"pairs": len(keys), "training_seed": 42, "contrasts": {}}
    for a, b in ((("A6", 1280), ("A3", 2560)), (("A6", 1280), ("A6", 2560)), (("A3", 2560), ("A3", 1280)),
                 (("A6", 1280), ("A3", 1280)), (("A6", 2560), ("A3", 2560))):
        name = f"{a[0]}@{a[1]}-{b[0]}@{b[1]}"
        out["contrasts"][name] = {}
        for m in METRICS:
            v = [d[a][k][m] - d[b][k][m] for k in keys]
            e = sorted(mean(v[i] for i in dr) for dr in draws)
            out["contrasts"][name][m] = {"mean": mean(v), "ci95": [e[204], e[7987]], "positive": sum(x > 0 for x in v)}
    write(RES / "e10_budget_compare.json", out)
    for n, v in out["contrasts"].items():
        print(n, {m: (round(x["mean"], 3), [round(c, 3) for c in x["ci95"]]) for m, x in v.items()})


if __name__ == "__main__":
    main()
