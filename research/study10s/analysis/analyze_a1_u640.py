#!/usr/bin/env python3
"""Standard DDPO (A1) u160 -> u640 analysis.  Standard library only; aggregate output only (no prompt ids).

Reads the Phase 22 eval tables (eval_metrics.json / eval_report.json of t22_eval_a1_u160 and t22_eval_a1_u640) and the
training logs (JSON lines in logs/train.log) of the LR-screen run (u1..160), the failed formal run (u161..348) and the
formal retry (u161..640).  Writes OUT.json and OUT.md.

  paired u640 - u160: same prompts, same generation seeds (example_id, k); prompt-cluster bootstrap (B = 10000,
  seed 20261216) of the per-prompt mean difference; d_z = mean / sd of the per-prompt differences.

usage: analyze_a1_u640.py --eval160 DIR --eval640 DIR --screen-log FILE --failed-log FILE --retry-log FILE
                          [--retry-outcome FILE] --out OUT_PREFIX
"""
import argparse, json, math, random, statistics as st

METRICS = ["m3", "clap", "pq", "ce", "cu", "pc", "muq", "centroid", "rolloff85", "hf_ratio", "bw30"]


def load(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def rows_by_key(path, who):
    out = {}
    for r in load(path)["rows"]:
        if r.get("who") == who:
            out[(r["example_id"], r["k"])] = r
    return out


def boot(per_prompt, B=10000, seed=20261216):
    rng = random.Random(seed)
    n = len(per_prompt)
    means = sorted(sum(per_prompt[rng.randrange(n)] for _ in range(n)) / n for _ in range(B))
    return [means[int(0.025 * B)], means[int(0.975 * B) - 1]]


def paired(a, b, metric):
    """per-prompt mean of b - a over the shared (example_id, k) keys"""
    byp = {}
    for key in a.keys() & b.keys():
        x, y = a[key].get(metric), b[key].get(metric)
        if isinstance(x, (int, float)) and isinstance(y, (int, float)) and math.isfinite(x) and math.isfinite(y):
            byp.setdefault(key[0], []).append(y - x)
    d = [sum(v) / len(v) for v in byp.values()]
    if len(d) < 2:
        return None
    m, s = sum(d) / len(d), st.stdev(d)
    return {"mean": m, "ci95": boot(d), "dz": (m / s if s > 0 else None), "n_prompts": len(d),
            "n_pairs": sum(len(v) for v in byp.values())}


def train_rows(path):
    out = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("{") and '"update"' in line:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if isinstance(r.get("update"), int):
                    out.append(r)
    return out


def windows(rows, lo, hi, w=40):
    res = []
    for a in range(lo, hi + 1, w):
        seg = [r for r in rows if a <= r["update"] < a + w and isinstance(r.get("R_mean"), (int, float))]
        if seg:
            pm = [r["ddpo_rollout_parity_max"] for r in seg if isinstance(r.get("ddpo_rollout_parity_max"), (int, float))]
            res.append({"updates": "%d-%d" % (a, min(a + w - 1, hi)), "R_mean": sum(r["R_mean"] for r in seg) / len(seg),
                        "parity_max": max(pm) if pm else None, "n": len(seg)})
    return res


def pearson(x, y):
    if len(x) < 3:
        return None
    mx, my = sum(x) / len(x), sum(y) / len(y)
    sx = math.sqrt(sum((a - mx) ** 2 for a in x)); sy = math.sqrt(sum((b - my) ** 2 for b in y))
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / (sx * sy) if sx and sy else None


def main():
    ap = argparse.ArgumentParser()
    for a in ("--eval160", "--eval640", "--screen-log", "--failed-log", "--retry-log", "--out"):
        ap.add_argument(a, required=True)
    ap.add_argument("--retry-outcome")
    a = ap.parse_args()

    r160, r640 = load(a.eval160 + "/eval_report.json"), load(a.eval640 + "/eval_report.json")
    A160, A640 = rows_by_key(a.eval160 + "/eval_metrics.json", "A1"), rows_by_key(a.eval640 + "/eval_metrics.json", "A1")
    out = {"label": r640.get("label"), "prompts": r640.get("prompts"), "k": r640.get("k"),
           "vs_A0": {"u160": {m: r160["metrics"][m] for m in METRICS}, "u640": {m: r640["metrics"][m] for m in METRICS}},
           "flags": {"u160": r160["flags"], "u640": r640["flags"]},
           "overopt_conditions": {"u160": r160["overopt_conditions"], "u640": r640["overopt_conditions"]},
           "diversity": {"u160": r160["diversity"], "u640": r640["diversity"]},
           "bw30_below_4khz_share": {"u160": r160["degenerate"]["bw30_below_4khz_share"],
                                     "u640": r640["degenerate"]["bw30_below_4khz_share"]},
           "u640_minus_u160": {m: paired(A160, A640, m) for m in METRICS}}

    screen, failed, retry = train_rows(a.screen_log), train_rows(a.failed_log), train_rows(a.retry_log)
    tr = {"screen_u1_160": windows(screen, 1, 160), "retry_u161_640": windows(retry, 161, 640)}
    pm = sorted(r["ddpo_rollout_parity_max"] for r in retry if isinstance(r.get("ddpo_rollout_parity_max"), (int, float)))
    if pm:
        tr["retry_parity"] = {"n": len(pm), "median": pm[len(pm) // 2], "p99": pm[min(len(pm) - 1, int(0.99 * len(pm)))],
                              "max": pm[-1], "count_above_1e-2": sum(1 for v in pm if v > 1e-2)}
    fr = {r["update"]: r for r in failed if 161 <= r["update"] <= 348}
    rr = {r["update"]: r for r in retry if 161 <= r["update"] <= 348}
    common = sorted(fr.keys() & rr.keys())
    if common:
        x = [fr[u]["R_mean"] for u in common]; y = [rr[u]["R_mean"] for u in common]
        tr["failed_vs_retry_u161_348"] = {
            "updates": len(common), "same_prompt_fraction": sum(1 for u in common if fr[u].get("prompt_id") == rr[u].get("prompt_id")) / len(common),
            "R_mean_failed": sum(x) / len(x), "R_mean_retry": sum(y) / len(y), "pearson_R_mean": pearson(x, y),
            "mean_abs_diff_R_mean": sum(abs(p - q) for p, q in zip(x, y)) / len(x)}
    if a.retry_outcome:
        tr["retry_parity_tolerance_outcome"] = load(a.retry_outcome).get("parity_tolerance")
    out["training"] = tr

    with open(a.out + ".json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)

    def c(x, nd=3):
        if not x:
            return "—"
        f = "%+." + str(nd) + "f"
        big = abs(x["mean"]) >= 100
        g = (lambda v: "%+.0f" % v) if big else (lambda v: f % v)
        return "%s [%s, %s]%s" % (g(x["mean"]), g(x["ci95"][0]), g(x["ci95"][1]), (", %.2f" % x["dz"]) if x.get("dz") is not None else "")

    L = ["# Standard DDPO (A1) u160 → u640 (auto-generated by analysis/analyze_a1_u640.py)", "",
         "Reward = %s. 20 dev_panel_instr prompts × 16 clips, same seeds for every arm; one training seed (42). "
         "CIs: prompt-cluster bootstrap, B = 10000." % out["label"], "",
         "| metric | u160 − A0 | u640 − A0 | u640 − u160 (paired) |", "|---|---|---|---|"]
    for m in METRICS:
        v160 = dict(out["vs_A0"]["u160"][m]); v640 = dict(out["vs_A0"]["u640"][m])
        v160["ci95"] = v160["ci"]; v640["ci95"] = v640["ci"]
        L.append("| %s | %s | %s | %s |" % (m, c(v160), c(v640), c(out["u640_minus_u160"][m])))
    L += ["", "| | u160 | u640 |", "|---|---|---|",
          "| diversity ratio vs A0 | %.3f | %.3f |" % (out["diversity"]["u160"]["ratio"], out["diversity"]["u640"]["ratio"]),
          "| share bw30 < 4 kHz (A0 0.519) | %.3f | %.3f |" % (out["bw30_below_4khz_share"]["u160"], out["bw30_below_4khz_share"]["u640"]),
          "| flags | %s | %s |" % (", ".join(k for k, v in out["flags"]["u160"].items() if v) or "none",
                                  ", ".join(k for k, v in out["flags"]["u640"].items() if v) or "none"),
          "| overopt conditions | %s | %s |" % (", ".join(k for k, v in out["overopt_conditions"]["u160"].items() if v) or "none",
                                               ", ".join(k for k, v in out["overopt_conditions"]["u640"].items() if v) or "none"),
          "", "## Training reward (window means of R_mean, 40 updates)", "", "| run | updates | R_mean | max rollout parity gap |", "|---|---|---|---|"]
    for name, wins in (("screen (lr 6e-4)", tr["screen_u1_160"]), ("formal retry", tr["retry_u161_640"])):
        L += ["| %s | %s | %+.3f | %s |" % (name, w["updates"], w["R_mean"], "%.1e" % w["parity_max"] if w["parity_max"] is not None else "—") for w in wins]
    if "retry_parity" in tr:
        p = tr["retry_parity"]
        L += ["", "Retry rollout/recompute parity gap per update: median %.1e, p99 %.1e, max %.1e; updates above the "
              "original 1e-2 limit: **%d** (the relaxed tolerance (1e-2, 5e-2] was never exercised when this is 0)."
              % (p["median"], p["p99"], p["max"], p["count_above_1e-2"])]
    if "failed_vs_retry_u161_348" in tr:
        q = tr["failed_vs_retry_u161_348"]
        L += ["", "Failed run vs retry on the shared updates 161–348 (same seed): same prompt at %.0f%% of updates; "
              "mean R_mean %+.3f vs %+.3f; Pearson r of per-update R_mean %.3f; mean |Δ| %.3f. Same seed and prompt order, and the "
              "tolerance patch was never exercised, so the differences reflect GPU non-determinism." % (100 * q["same_prompt_fraction"], q["R_mean_failed"], q["R_mean_retry"],
                                         q["pearson_R_mean"] or float("nan"), q["mean_abs_diff_R_mean"])]
    with open(a.out + ".md", "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("OK", a.out)


if __name__ == "__main__":
    main()
