"""C4: training curves from every training_log.csv and validation record listed in RUN_MANIFEST.csv (read only).

    python curves.py --root <EXPR4_ROOT> --manifest RUN_MANIFEST.csv --out OUTDIR

Outputs (OUTDIR):
  curves_wide.csv.gz  one row per (run, logged update): every numeric per-update column of the log, except the
                      per-sample columns (raw_reward_i, advantage_i, loss_input_i); columns absent in a log stay empty.
  curve_summary.csv   one row per run: early (first 25 % of updates) and final statistics of the standard quantities,
                      and `not_logged` = the standard quantities that the log does not contain (never estimated).
  val_long.csv        validation records: val_m3.csv (mean M3 per round and variant) and p3_val_summary.json
                      (flattened numeric leaves), one row per (run, round, variant, metric).
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import re
from pathlib import Path

import numpy as np

STANDARD = ("reward_mean", "reward_std", "loss", "grad_norm", "lr", "reference_deviation", "ddpo_kl",
            "ddpo_clip_fraction", "ddpo_ratio_outside_fraction")
PER_SAMPLE = re.compile(r"^(raw_reward|advantage|loss_input)_\d+$")


def fnum(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def slope(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3:
        return math.nan
    return float(np.polyfit(x[ok], y[ok], 1)[0])


def flatten(obj, prefix=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from flatten(v, f"{prefix}.{k}" if prefix else str(k))
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        yield prefix, float(obj)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    man = list(csv.DictReader(open(a.manifest, newline="")))
    wide_rows, cols, summ, val = [], ["run", "round"], [], []
    for m in man:
        run = m["id"]
        if m["training_log"]:
            rows = list(csv.DictReader(open(root / m["training_log"], newline="")))
            if rows:
                numeric = [c for c in rows[0] if not PER_SAMPLE.match(c) and c not in ("round",)
                           and any(fnum(r.get(c)) is not None for r in rows[: min(len(rows), 50)])]
                for c in numeric:
                    if c not in cols:
                        cols.append(c)
                rr = [fnum(r.get("round")) for r in rows]
                for r, k in zip(rows, rr):
                    d = {"run": run, "round": k}
                    d.update({c: fnum(r.get(c)) for c in numeric})
                    wide_rows.append(d)
                n = len(rows)
                rmax = max([x for x in rr if x is not None] or [n])
                early = [i for i, x in enumerate(rr) if x is not None and x <= max(1, 0.25 * rmax)]
                s = {"run": run, "method": m["method"], "generator": m["generator"], "n_updates_logged": n,
                     "max_round": rmax, "early_rounds": len(early)}
                missing = []
                for q in STANDARD:
                    v = [fnum(r.get(q)) for r in rows]
                    if all(x is None for x in v):
                        missing.append(q)
                        continue
                    arr = np.array([np.nan if x is None else x for x in v])
                    ea = arr[early] if early else arr[:0]
                    s[f"{q}_early_mean"] = float(np.nanmean(ea)) if np.isfinite(ea).any() else ""
                    s[f"{q}_early_median"] = float(np.nanmedian(ea)) if np.isfinite(ea).any() else ""
                    s[f"{q}_final_mean10"] = float(np.nanmean(arr[-10:])) if np.isfinite(arr[-10:]).any() else ""
                    s[f"{q}_early_slope"] = slope(np.array(rr, float)[early], ea) if early else ""
                    s[f"{q}_last"] = float(arr[np.isfinite(arr)][-1]) if np.isfinite(arr).any() else ""
                s["not_logged"] = ";".join(missing)
                s["other_logged"] = ";".join(c for c in numeric if c not in STANDARD)[:2000]
                summ.append(s)
        base = root / "ext" / run if m["root"] == "ext" else root / "runs" / run
        rundir = base / "run" if (base / "run").is_dir() else base
        for vm in sorted(rundir.glob("val*/round_*/val_m3.csv")) + sorted(rundir.glob("val_m3.csv")):
            per = {}
            for r in csv.DictReader(open(vm, newline="")):
                key = (r.get("round") or (vm.parent.name[6:] if vm.parent.name.startswith("round_") else ""),
                       vm.parent.parent.name if vm.parent.name.startswith("round_") else "val")
                v = fnum(r.get("m3"))
                if v is not None:
                    per.setdefault(key, []).append(v)
            for (rd, var), v in per.items():
                val.append({"run": run, "round": int(float(rd)) if rd not in ("", None) else "", "variant": var,
                            "metric": "m3", "mean": float(np.mean(v)), "n": len(v), "source": "val_m3.csv"})
        js = rundir / "p3_val_summary.json"
        if js.is_file():
            try:
                J = json.load(open(js))
            except Exception:  # noqa: BLE001
                J = {}
            for k, v in flatten(J):
                mm = re.search(r"round_?(\d+)", k)
                val.append({"run": run, "round": int(mm.group(1)) if mm else "", "variant": k, "metric": k.split(".")[-1],
                            "mean": v, "n": "", "source": "p3_val_summary.json"})
    with gzip.open(out / "curves_wide.csv.gz", "wt", newline="") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        w.writerows(wide_rows)
    keys = []
    for s in summ:
        for k in s:
            if k not in keys:
                keys.append(k)
    with open(out / "curve_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(summ)
    with open(out / "val_long.csv", "w", newline="") as f:
        w = csv.DictWriter(f, ["run", "round", "variant", "metric", "mean", "n", "source"])
        w.writeheader()
        w.writerows(val)
    print(f"curves: {len(summ)} logs, {len(wide_rows)} update rows, {len(cols) - 2} numeric columns; "
          f"{len(val)} validation rows")


if __name__ == "__main__":
    main()
