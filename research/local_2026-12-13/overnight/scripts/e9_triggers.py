"""E9: causal annealing triggers vs the A6 body peak, with thresholds fixed on two seeds
(s45, s46, already inspected) and evaluated on the remaining eight paired seeds.

Body peak (target): per seed, the update where the 80-update moving average of the paired
A6-A3 body24 training reward is largest. Triggers only use information available online in
the A6 run itself (no A3 information, no future):
  dev_x4   reference_deviation EMA(0.95) > 4 x its mean over updates 0-79
  gn_x2    gradient_norm EMA(0.95) > 2 x its mean over updates 0-79
  gap_0.3  EMA(0.95) of batch tail-minus-body reward > its update-40 value + 0.3
Also reported for A3 and A6_perm runs: a trigger that fires there would anneal a healthy run.
"""
import json

import numpy as np

from common import RES, write

TUNE = (45, 46)


def ema(v, a=0.95):
    out, m = np.empty_like(v), v[0]
    for i, x in enumerate(v):
        m = a * m + (1 - a) * x
        out[i] = m
    return out


def first(cond, start):
    idx = np.where(cond[start:])[0]
    return int(idx[0] + start) if len(idx) else None


def triggers(r, dev, gn, k_dev=4.0, k_gn=2.0, k_gap=0.3):
    gap = r[:, :, 24:].mean((1, 2)) - r[:, :, :24].mean((1, 2))
    e_dev, e_gn, e_gap = ema(dev), ema(gn), ema(gap)
    return {"dev_x4": first(e_dev > k_dev * dev[:80].mean(), 80),
            "gn_x2": first(e_gn > k_gn * gn[:80].mean(), 80),
            "gap_0.3": first(e_gap > e_gap[40] + k_gap, 41)}


def main():
    R = json.loads((RES / "all_logs_budget2560.json").read_text(encoding="utf-8"))
    D = json.loads((RES / "all_dev_budget2560.json").read_text(encoding="utf-8"))
    runs = {}
    for k, v in R.items():
        if not v["done"] or k not in D:
            continue
        arm = k.split("_budget2560_")[1].rsplit("_s", 1)[0]
        seed = int(k.rsplit("_s", 1)[1].split("_")[0])
        dd = np.array([[x[1] if x[1] is not None else np.nan, x[2] if x[2] is not None else np.nan] for x in D[k][:640]], float)
        runs[(arm, seed)] = (np.array(v["r"][:640]), dd[:, 0], dd[:, 1])
    out = {"tune_seeds": TUNE, "per_seed": {}, "false_alarms": {}}
    for (arm, s), (r, dev, gn) in sorted(runs.items()):
        if np.isnan(dev).any() or np.isnan(gn).any():
            continue
        t = triggers(r, dev, gn)
        if arm == "A6" and ("A3", s) in runs:
            body_d = r[:, :, :24].mean((1, 2)) - runs[("A3", s)][0][:, :, :24].mean((1, 2))
            ma = np.convolve(body_d, np.ones(80) / 80, mode="valid")  # index i = updates i..i+79
            peak = int(ma.argmax() + 40)
            neg = first(ma < 0, int(ma.argmax()))
            out["per_seed"][s] = {"split": "tune" if s in TUNE else "test", "body_peak_update": peak,
                                  "body_adv_turns_negative_update": None if neg is None else neg + 40,
                                  "peak_value": float(ma.max()), "triggers": t,
                                  "lead_updates": {k: (None if v is None else peak - v) for k, v in t.items()}}
        elif arm in ("A3", "A6_perm"):
            out["false_alarms"][f"{arm}_s{s}"] = t
    test = [v for v in out["per_seed"].values() if v["split"] == "test"]
    summ = {}
    for k in ("dev_x4", "gn_x2", "gap_0.3"):
        leads = [v["lead_updates"][k] for v in test if v["lead_updates"][k] is not None]
        fired = [v["triggers"][k] for v in test if v["triggers"][k] is not None]
        fa = [v[k] for v in out["false_alarms"].values()]
        summ[k] = {"test_seeds": len(test), "fired": len(fired),
                   "fired_before_peak": int(sum(l > 0 for l in leads)),
                   "lead_median": float(np.median(leads)) if leads else None,
                   "lead_min": int(min(leads)) if leads else None, "lead_max": int(max(leads)) if leads else None,
                   "trigger_update_median": float(np.median(fired)) if fired else None,
                   "false_alarm_runs": int(sum(x is not None for x in fa)), "control_runs": len(fa),
                   "false_alarm_updates": sorted(x for x in fa if x is not None)}
    peaks = [v["body_peak_update"] for v in out["per_seed"].values()]
    negs = [v["body_adv_turns_negative_update"] for v in out["per_seed"].values() if v["body_adv_turns_negative_update"]]
    out["summary"] = summ
    out["body_peak_update"] = {"all": peaks, "median": float(np.median(peaks)), "min": min(peaks), "max": max(peaks)}
    out["body_adv_negative_update"] = {"all": negs, "median": float(np.median(negs)) if negs else None}
    write(RES / "e9_triggers.json", out)
    print(json.dumps({"summary": summ, "peaks": out["body_peak_update"], "neg": out["body_adv_negative_update"]}, indent=1))
    for s, v in out["per_seed"].items():
        print(s, v["split"], v["body_peak_update"], v["body_adv_turns_negative_update"], v["triggers"])


if __name__ == "__main__":
    main()
