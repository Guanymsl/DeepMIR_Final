"""C8 (exploratory, no verdict): how much every scorer pays for a known edit of the same clip.
Written before any score of c8_audiobox_edits.py was read; the reading rule is in the header of that script.
    S[h, c] = mean over 100 clips of (score(edit c) - score(identity)) / SD[h]
SD[h] = pooled within-prompt SD of scorer h in the Base pool; 95 % intervals: prompt bootstrap (one clip per prompt), SD fixed.
"pays" / "punishes" = the interval lies above / below 0.
    python c8_analyze.py ab_edits.csv s2_probe_scores.csv s3_pool_scores.csv ab_pool.csv OUT.json OUT.md"""
import csv, json, sys
import numpy as np
EDITS = "lp2000,lp4000,lp6000,lp8000,hs-6,hs+6,gain-6,gain+6,comp4,wn30,wn20".split(",")
AB, TJ = ("ce", "cu", "pc", "pq"), ("m0", "m1", "m2", "m3", "clap_cos")


def read(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def panel(rows, cols):
    """{head: array(condition, prompt)} for the identity and all edits; every prompt must have every condition once."""
    ids, conds = sorted({r["prompt_id"] for r in rows}), ["identity", *EDITS]
    at = {(r["condition"], r["prompt_id"]): r for r in rows}
    if len(ids) != 100 or len(at) != len(rows) or any((c, i) not in at for c in conds for i in ids):
        raise SystemExit(f"incomplete edit table: {len(ids)} prompts, {len(rows)} rows")
    return ids, {h: np.array([[float(at[c, i][h]) for i in ids] for c in conds]) for h in cols}


def pooled_sd(rows, h):
    groups = {}
    for r in rows:
        groups.setdefault(r["prompt_id"], []).append(float(r[h]))
    v = [np.asarray(g) for g in groups.values()]
    return float(np.sqrt(sum(((g - g.mean()) ** 2).sum() for g in v) / sum(len(g) - 1 for g in v))), len(v), sum(map(len, v))


def main(argv):
    ids_a, A = panel(read(argv[0]), AB)
    ids_t, T = panel(read(argv[1]), TJ)
    if ids_a != ids_t:
        raise SystemExit("the two tables hold different prompts")
    pools = {**{h: read(argv[2]) for h in TJ}, **{h: read(argv[3]) for h in AB}}
    draws = np.random.default_rng(42).integers(100, size=(4000, 100))
    out = {"edits": EDITS, "sd": {}, "S": {}}
    for h, x in {**T, **A}.items():
        sd, n_prompts, n = pooled_sd(pools[h], h)
        d = (x[1:] - x[:1]) / sd
        b = d[:, draws].mean(2)
        out["sd"][h] = {"sd": sd, "prompts": n_prompts, "clips": n}
        out["S"][h] = {c: [float(d[k].mean()), *map(float, np.quantile(b[k], [.025, .975])), float((d[k] > 0).mean())]
                       for k, c in enumerate(EDITS)}
    json.dump(out, open(argv[4], "w", encoding="utf-8"), indent=1)
    lines = ["| scorer | " + " | ".join(EDITS) + " |", "|---" * (len(EDITS) + 1) + "|"]
    for h, row in out["S"].items():
        lines.append(f"| {h} | " + " | ".join(f"{m:+.2f}{'*' if lo > 0 or hi < 0 else ''}" for m, lo, hi, _ in row.values()) + " |")
    text = "\n".join(lines) + "\n\nUnits: within-prompt SD of the scorer in the Base pool. * = 95 % interval excludes 0.\n"
    open(argv[5], "w", encoding="utf-8", newline="\n").write(text)
    print(text)


if __name__ == "__main__":
    main(sys.argv[1:])
