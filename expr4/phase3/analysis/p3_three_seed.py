"""Phase 3 cross-seed aggregation (PHASE3_PREREG.md Amendment A4 reporting rule).

Inputs: the three per-seed test-statistics files (P3_TEST_STATS = seed 42, P3X_TEST_STATS_s43, P3X_TEST_STATS_s44).
Rule (A4): seed 42 is the primary result; s43/s44 are reported per seed and pooled descriptively (mean and range of
the per-seed paired deltas vs B0). An arm difference is "replicated" only if its sign matches in all three seeds AND
the seed-42 CI excludes 0. Test results never select checkpoints, extensions or further runs.
Usage: python p3_three_seed.py <dir with the three json files> <out.csv> <out.md>
"""
import csv, json, re, sys
from pathlib import Path

SEEDS = {42: "P3_TEST_STATS.json", 43: "P3X_TEST_STATS_s43.json", 44: "P3X_TEST_STATS_s44.json"}
METRICS = ["m3", "z_ab", "clap", "kl_passt", "fad", "ce", "pq", "centroid_hz", "rolloff85_hz"]
INDEPENDENT = {"clap", "kl_passt", "fad", "centroid_hz", "rolloff85_hz"}       # not optimized by any arm


def kind(cmp_name):
    a, b = cmp_name.split("__vs__")
    m = re.match(r"(R[0-2])_(ema_u50|raw_u50|valsel_ema_u\d+)$", a)
    if not m:
        return None
    k = "valsel" if m.group(2).startswith("valsel") else m.group(2)
    if b == "B0":
        return (m.group(1), k, "B0", m.group(2))
    if b == "R0_ema_u50" and m.group(1) != "R0" and k == "ema_u50":
        return (m.group(1), k, "R0_ema_u50", m.group(2))
    return None


def cell(c, metric):
    if metric == "fad":
        f = c.get("fad_delta") or {}
        return (f.get("diff"), (f.get("ci95") or [None, None]))
    x = c.get(metric)
    return (x["mean"], x["ci95"]) if isinstance(x, dict) else (None, [None, None])


def main(src, out_csv, out_md):
    data = {s: json.load(open(Path(src) / f, encoding="utf-8"))["comparisons"] for s, f in SEEDS.items()}
    rows = []
    keys = {}
    for s, comps in data.items():
        for name, c in comps.items():
            k = kind(name)
            if k:
                keys.setdefault(k[:3], {})[s] = (k[3], c)
    for (arm, k, ref), per in sorted(keys.items()):
        for metric in METRICS:
            vals = {s: cell(per[s][1], metric) for s in per}
            means = [vals[s][0] for s in sorted(vals) if vals[s][0] is not None]
            if len(means) < 3:
                continue
            lo42, hi42 = vals[42][1]
            excl42 = lo42 is not None and (lo42 > 0 or hi42 < 0)
            same_sign = all(m > 0 for m in means) or all(m < 0 for m in means)
            gq = {s: (per[s][1].get("gq") or {}).get("gq") for s in per}
            rows.append({
                "arm": arm, "weights": k, "vs": ref, "metric": metric, "independent": metric in INDEPENDENT,
                **{f"s{s}_ckpt": per[s][0] for s in sorted(per)},
                **{f"s{s}_mean": round(vals[s][0], 5) for s in sorted(vals)},
                **{f"s{s}_ci": f"[{vals[s][1][0]:+.4f}, {vals[s][1][1]:+.4f}]" if vals[s][1][0] is not None else "" for s in sorted(vals)},
                "pooled_mean": round(sum(means) / 3, 5), "range": f"[{min(means):+.4f}, {max(means):+.4f}]",
                "sign_3of3": same_sign, "s42_ci_excludes_0": excl42, "replicated_A4": same_sign and excl42,
                **({f"s{s}_gq": gq[s] for s in sorted(gq)} if ref == "B0" else {}),
            })
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)
    # compact markdown for the headline metrics
    md = ["| arm | weights | vs | metric | s42 | s43 | s44 | pooled mean [range] | sign 3/3 | s42 CI∌0 | replicated (A4) | GQ s42/s43/s44 |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if r["metric"] not in ("m3", "z_ab", "clap", "kl_passt", "fad"):
            continue
        g = "/".join(str(r.get(f"s{s}_gq", "")) for s in (42, 43, 44)) if r["vs"] == "B0" else ""
        md.append(f"| {r['arm']} | {r['weights']} | {r['vs']} | {r['metric']} | {r['s42_mean']:+.4f} {r['s42_ci']} | "
                  f"{r['s43_mean']:+.4f} | {r['s44_mean']:+.4f} | {r['pooled_mean']:+.4f} {r['range']} | "
                  f"{'yes' if r['sign_3of3'] else 'no'} | {'yes' if r['s42_ci_excludes_0'] else 'no'} | "
                  f"{'**yes**' if r['replicated_A4'] else 'no'} | {g} |")
    Path(out_md).write_text("\n".join(md) + "\n", encoding="utf-8")
    print(len(rows), "rows;", sum(r["replicated_A4"] for r in rows), "replicated")


if __name__ == "__main__":
    main(*sys.argv[1:4])
