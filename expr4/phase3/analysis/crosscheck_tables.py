"""Cross-check the Phase 3 tables against their sources (reads the sources again; does not import build_tables).

  python expr4/phase3/analysis/crosscheck_tables.py <root> <tables_dir>

Checks (tolerance 1e-9 unless stated):
  C1 table05 delta / CI / n == the p3_test_stats.json comparison it names (every row), and every comparison x metric
     of the three stats files appears in table05 (coverage).
  C2 table05 == tables/p3_three_seed_summary.csv for every arm / weights / comparator / metric / seed it holds. That
     file rounds means to 5 decimals and CIs to 4, so the tolerance is the rounding half-unit (5e-6 / 5e-5); its GQ
     labels must match exactly.
  C3 every test record: means recomputed from per_clip_p3.csv == summary_p3.json; table04 / 04b / 04c and
     test_metrics.csv == summary_p3.json; per_sample_scores.csv holds 100 rows per record whose means == table04.
  C4 table03 (in-chain validation) == each run's p3_val_summary.json round means.
  C5 table04b checkpoint update == p3_val_summary.json selection_final round (prereg section 7 rule).
  C6 training_stability.csv: 50 updates per arm / seed, counters = (update, 16 update, 64 update), no zero-signal skip;
     table06 counts = 50 / 800 / 3200 and training + reward hours == the logged per-update seconds.
Writes <tables_dir>/crosscheck_results.json and exits 1 on any failure.
"""
from __future__ import annotations

import csv
import json
import math
import re
import sys
from pathlib import Path

TOL = 1e-9


def rj(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def rc(p):
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def f(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return math.nan
    return x


def close(a, b, tol=TOL):
    a, b = f(a), f(b)
    if math.isnan(a) and math.isnan(b):
        return True
    return abs(a - b) <= tol


STATS = {42: "ext/P3_TEST_STATS/p3_test_stats.json", 43: "ext/P3X_TEST_STATS_s43/p3_test_stats.json",
         44: "ext/P3X_TEST_STATS_s44/p3_test_stats.json"}
KEY = {"ab_z": "z_ab", "r1": "R1", "r2": "R2", "spectral_centroid_hz": "centroid_hz",
       "spectral_rolloff_hz": "rolloff85_hz"}


def main(root, tables):
    root, tables = Path(root), Path(tables)
    res = {}
    # ---------------------------------------------------------------- C1
    stats = {s: rj(root / p)["comparisons"] for s, p in STATS.items()}
    t5 = rc(tables / "table05_paired_deltas.csv")
    bad, seen = [], set()
    for r in t5:
        s = int(r["seed"])
        ref = "B0" if r["comparator"] == "Base" else "R0_ema_u50"
        name = f"{r['checkpoint']}__vs__{ref}"
        c = stats[s].get(name)
        if c is None:
            bad.append(f"{name} s{s}: not in stats file")
            continue
        seen.add((s, name, r["metric"]))
        if r["metric"] == "fad":
            fd = c["fad_delta"]
            exp = (fd["diff"], fd["ci95"][0], fd["ci95"][1], fd["n_prompts"])
        else:
            x = c[KEY.get(r["metric"], r["metric"])]
            exp = (x["mean"], x["ci95"][0], x["ci95"][1], x["n"])
        got = (r["delta"], r["ci_low"], r["ci_high"], r["n_prompts"])
        if not all(close(g, e) for g, e in zip(got, exp)):
            bad.append(f"{name} s{s} {r['metric']}: table {got} != stats {exp}")
        if ref == "B0" and r["gq_vs_base"] != (c.get("gq") or {}).get("gq"):
            bad.append(f"{name} s{s}: GQ {r['gq_vs_base']} != {(c.get('gq') or {}).get('gq')}")
    n_metrics = 12
    expected = sum(len(v) for v in stats.values()) * n_metrics
    res["C1_table05_vs_stats_json"] = {"rows": len(t5), "expected_rows": expected, "rows_checked": len(seen),
                                       "failures": bad[:20], "n_failures": len(bad),
                                       "pass": not bad and len(seen) == expected == len(t5)}
    # ---------------------------------------------------------------- C2
    summ = rc(tables / "p3_three_seed_summary.csv")
    idx = {(int(r["seed"]), r["checkpoint"], r["comparator"], r["metric"]): r for r in t5}
    mmap = {"z_ab": "ab_z", "centroid_hz": "spectral_centroid_hz", "rolloff85_hz": "spectral_rolloff_hz"}
    bad, n = [], 0
    for r in summ:
        comp = "Base" if r["vs"] == "B0" else "R0"
        for s in (42, 43, 44):
            ck = r[f"s{s}_ckpt"]
            name = ck if ck.startswith(r["arm"]) else f"{r['arm']}_{ck}"
            t = idx.get((s, name, comp, mmap.get(r["metric"], r["metric"])))
            if t is None:
                bad.append(f"{r['arm']} {r['weights']} vs {r['vs']} {r['metric']} s{s}: missing in table05")
                continue
            n += 1
            if not close(t["delta"], r[f"s{s}_mean"], 5e-6 + 1e-12):
                bad.append(f"{name} s{s} {r['metric']}: {t['delta']} vs summary {r[f's{s}_mean']}")
            m = re.match(r"\[([-+0-9.e]+), ([-+0-9.e]+)\]", r[f"s{s}_ci"] or "")
            if m and not (close(t["ci_low"], m.group(1), 5e-5 + 1e-12) and close(t["ci_high"], m.group(2), 5e-5 + 1e-12)):
                bad.append(f"{name} s{s} {r['metric']}: CI [{t['ci_low']}, {t['ci_high']}] vs summary {r[f's{s}_ci']}")
            if r["vs"] == "B0" and r.get(f"s{s}_gq") and r[f"s{s}_gq"] != t["gq_vs_base"]:
                bad.append(f"{name} s{s}: GQ {t['gq_vs_base']} vs summary {r[f's{s}_gq']}")
    res["C2_table05_vs_three_seed_summary"] = {"cells_checked": n, "tolerance": "5e-6 (means, 5-decimal rounding), "
                                               "5e-5 (CIs, 4-decimal rounding)", "failures": bad[:20],
                                               "n_failures": len(bad), "pass": not bad and n > 0}
    # ---------------------------------------------------------------- C3
    per_metrics = ["m3", "ce", "pq", "z_m3", "z_ab", "R1", "R2", "clap", "kl_passt", "centroid_hz", "rolloff85_hz"]
    col = {"z_ab": "ab_z", "R1": "r1", "R2": "r2", "centroid_hz": "spectral_centroid_hz",
           "rolloff85_hz": "spectral_rolloff_hz"}
    tabs = {}
    for t in ("table04_final_test_metrics", "table04b_valsel", "table04c_raw", "test_metrics"):
        for r in rc(tables / f"{t}.csv"):
            tabs.setdefault(r["record"], {})[t] = r
    ps = {}
    for r in rc(tables / "per_sample_scores.csv"):
        ps.setdefault(r["record"], []).append(r)
    bad, nrec, max_dev = [], 0, 0.0
    for rec, ts in tabs.items():
        d = root / rec
        per = rc(d / "per_clip_p3.csv")
        sm = rj(d / "summary_p3.json")["means"]
        nrec += 1
        if len(per) != 100 or len(ps.get(rec, [])) != 100:
            bad.append(f"{rec}: {len(per)} per-clip rows, {len(ps.get(rec, []))} per-sample rows")
        for k in per_metrics:
            v = [f(x[k]) for x in per if x[k] not in ("", "nan", "NA")]
            mean = sum(v) / len(v)
            max_dev = max(max_dev, abs(mean - sm[k]))
            if not close(mean, sm[k]):
                bad.append(f"{rec} {k}: per-clip mean {mean} != summary {sm[k]}")
            for tname, row in ts.items():
                if col.get(k, k) in row and not close(row[col.get(k, k)], sm[k]):
                    bad.append(f"{rec} {k}: {tname} {row[col.get(k, k)]} != summary {sm[k]}")
            pv = [f(x[col.get(k, k)]) for x in ps.get(rec, []) if x[col.get(k, k)] != "NA"]
            if pv and not close(sum(pv) / len(pv), sm[k]):
                bad.append(f"{rec} {k}: per_sample_scores mean != summary")
    res["C3_test_means_vs_per_clip"] = {"records": nrec, "max_abs_dev_per_clip_vs_summary": max_dev,
                                        "failures": bad[:20], "n_failures": len(bad), "pass": not bad and nrec == 31}
    # ---------------------------------------------------------------- C4 / C5
    t3 = rc(tables / "table03_validation_metrics.csv")
    t4b = rc(tables / "table04b_valsel.csv")
    bad, n, sel = [], 0, []
    for arm in ("R0", "R1", "R2"):
        for s in (42, 43, 44):
            rd = root / "ext" / (f"P3_{arm}_run" if s == 42 else f"P3_{arm}_s{s}_run") / "run"
            vs = rj(rd / "p3_val_summary.json")
            for u, w in vs["rounds"].items():
                for wt, x in w.items():
                    row = next((r for r in t3 if r["arm"] == arm and r["seed"] == str(s) and r["update"] == str(int(u))
                                and r["checkpoint_type"] == wt), None)
                    if row is None:
                        bad.append(f"{arm} s{s} u{u} {wt}: not in table03")
                        continue
                    for k in ("m3", "ce", "pq", "z_ab", "R1", "R2", "clap", "kl_passt", "centroid_hz", "rolloff85_hz"):
                        n += 1
                        if not close(row[col.get(k, k)], x["means"][k]):
                            bad.append(f"{arm} s{s} u{u} {wt} {k}: {row[col.get(k, k)]} != {x['means'][k]}")
                    if not close(row["fad"], x["fad"]["fad"]):
                        bad.append(f"{arm} s{s} u{u} {wt} fad")
            fin = vs["selection_final"]["round"]
            row = next((r for r in t4b if r["arm"] == arm and r["seed"] == str(s)), None)
            ok = row is not None and int(row["checkpoint_update"]) == int(fin)
            sel.append(f"{arm} s{s}: val-selected u{fin}, table04b u{row['checkpoint_update'] if row else 'NA'}"
                       f" {'ok' if ok else 'MISMATCH'}")
    res["C4_table03_vs_p3_val_summary"] = {"cells_checked": n, "failures": bad[:20], "n_failures": len(bad),
                                           "pass": not bad and n > 0}
    res["C5_valsel_rule"] = {"checks": sel, "pass": all(x.endswith("ok") for x in sel)}
    # ---------------------------------------------------------------- C6
    st = rc(tables / "training_stability.csv")
    t6 = rc(tables / "table06_compute_budget.csv")
    bad = []
    for arm in ("R0", "R1", "R2"):
        for s in (42, 43, 44):
            rows = sorted((r for r in st if r["arm"] == arm and r["seed"] == str(s)), key=lambda r: int(r["update"]))
            if [int(r["update"]) for r in rows] != list(range(1, 51)):
                bad.append(f"{arm} s{s}: updates not 1..50")
            for r in rows:
                u = int(r["update"])
                if (int(r["optimizer_steps_cum"]), int(r["rollouts_cum"]), int(r["terms_cum"])) != (u, 16 * u, 64 * u):
                    bad.append(f"{arm} s{s} u{u}: counters")
                if int(r["zero_signal_skipped"]) != 0:
                    bad.append(f"{arm} s{s} u{u}: zero-signal skip")
            b = next(r for r in t6 if r["arm"] == arm and r["seed"] == str(s))
            if (b["optimizer_updates"], b["rollouts"], b["sample_timestep_terms"]) != ("50", "800", "3200"):
                bad.append(f"{arm} s{s}: table06 counts {b['optimizer_updates']}/{b['rollouts']}/{b['sample_timestep_terms']}")
            secs = sum(f(r["seconds"]) for r in rows) / 3600
            if not close(f(b["training_wall_hours"]) + f(b["reward_inference_hours"]), secs, 1e-9):
                bad.append(f"{arm} s{s}: training + reward hours != logged seconds")
    res["C6_stability_and_budget"] = {"failures": bad[:20], "n_failures": len(bad), "pass": not bad}
    res["all_pass"] = all(v["pass"] for v in res.values() if isinstance(v, dict))
    (tables / "crosscheck_results.json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8",
                                                    newline="\n")
    for k, v in res.items():
        if isinstance(v, dict):
            print(k, "PASS" if v["pass"] else f"FAIL ({v.get('n_failures')})",
                  {x: y for x, y in v.items() if x not in ("failures", "pass", "checks")})
            for x in v.get("failures", [])[:5]:
                print("   ", x)
    print("ALL PASS" if res["all_pass"] else "SOME CHECKS FAILED")
    return 0 if res["all_pass"] else 1


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1], sys.argv[2]))
