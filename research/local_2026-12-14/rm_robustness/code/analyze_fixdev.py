"""Pre-registered analysis of the fixed-state reference deviation (MEASUREMENT_PREREG.md section 3C, amended in section 7
before any data: v2 handles runs without a logged statistic and uses three readings for C2 / C4). REAL data.
Pure Python (no NumPy).  Inputs: fixed_state_deviation.json from the measurement job and the training logs of the measured
runs (for the logged rollout-state statistic).  Output: JSON with no clip / example / prompt ids and no host labels.
usage: python analyze_fixdev.py FIXDEV_JSON RESULTS_DIR OUT_JSON"""
import json
import math
import random
import re
import sys
from pathlib import Path
from statistics import mean, stdev

B, RNG_SEED = 10000, 20261214


def public(label):
    """Run labels without host names (host-labelled lane ids become lane1)."""
    return re.sub(r"_ws\d+_", "_lane1_", label)


def logged(results, run, updates):
    """Mean logged reference_deviation over the 20 updates ending at `updates` (on-policy training rollout states).
    None when the run did not log it (the DDPO / A1 trainer has no reference_deviation field; v2 amendment M1)."""
    rows = [json.loads(x) for x in (results / run / "train_log.jsonl").read_text().splitlines()]
    if len(rows) < updates or updates < 20:
        raise ValueError(f"{run}: log shorter than {updates} updates")
    d = [r.get("reference_deviation") for r in rows[:updates]]
    if all(v is None for v in d):
        return None
    if any(v is None for v in d):
        raise ValueError(f"{run}: reference_deviation logged on only some updates")
    return mean(float(v) for v in d[-20:])


def boot_mean(x, rng):
    m = [mean(rng.choices(x, k=len(x))) for _ in range(B)]
    m.sort()
    return mean(x), m[int(0.025 * B)], m[int(0.975 * B) - 1]


def ranks(x):
    order = sorted(range(len(x)), key=lambda i: x[i])
    r = [0.0] * len(x)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and x[order[j + 1]] == x[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def pearson(a, b):
    ma, mb = mean(a), mean(b)
    num = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    den = math.sqrt(sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b))
    return num / den if den > 0 else float("nan")


def spearman(a, b):
    return pearson(ranks(a), ranks(b))


def seed_of(label):
    m = re.search(r"_s(\d+)(?:_|$)", label)
    return int(m.group(1)) if m else None


def main(fix_path, results, out):
    fix = json.loads(Path(fix_path).read_text())
    rng = random.Random(RNG_SEED)
    rows = []
    for c in fix["checkpoints"]:
        upd = int(c["updates"])
        rows.append({"label": public(c["label"]), "run": c["run"], "file": c["file"], "updates": upd,
                     "method": c.get("method"), "placebo": c.get("placebo"), "learning_rate": c.get("learning_rate"),
                     "training_seed": c.get("training_seed"), "D_fixed": c["D_fixed"],
                     "D_fixed_unmasked": c["D_fixed_unmasked"], "D_logged_final20": logged(results, c["run"], upd),
                     "D_fixed_by_timestep_index": c["D_fixed_by_timestep_index"],
                     "D_fixed_by_second": c["D_fixed_by_second"]})
    finals = [r for r in rows if r["file"] == "state.pt"]
    pat = {"A3": re.compile(r"^(monday|weekend)_budget2560_A3_s\d+_lane\d$"),
           "A6": re.compile(r"^monday_budget2560_A6_s\d+_lane\d$"),
           "A6_perm": re.compile(r"^monday_budget2560_A6_perm_s\d+_lane\d$")}
    fam = {k: {} for k in pat}
    for r in finals:
        for k, p in pat.items():
            if p.match(r["run"]):
                s = r["training_seed"]
                if s in fam[k] or s != seed_of(r["run"]):
                    raise ValueError(f"Duplicate or inconsistent seed for {r['run']}")
                fam[k][s] = r
    res = {"scope": "REAL; zero-update measurement; fixed common reference-policy states", "bootstrap": B,
           "rng_seed": RNG_SEED, "n_states": fix["n_states"], "timestep_indices": fix["timestep_indices"],
           "reference_self_deviation_max": fix["reference_self_deviation_max"]}

    def ratio_block(a, b, name):
        seeds = sorted(set(fam[a]) & set(fam[b]))
        if any(fam[x][s]["D_logged_final20"] is None for x in (a, b) for s in seeds):
            raise ValueError("A paired A3 / A6 / A6_perm run without the logged statistic")
        lf = [math.log(fam[b][s]["D_fixed"] / fam[a][s]["D_fixed"]) for s in seeds]
        ll = [math.log(fam[b][s]["D_logged_final20"] / fam[a][s]["D_logged_final20"]) for s in seeds]
        mf, lof, hif = boot_mean(lf, rng)
        ml, lol, hil = boot_mean(ll, rng)
        md, lod, hid = boot_mean([x - y for x, y in zip(lf, ll)], rng)
        # v2 amendment M2: the on-policy logged statistic and D_fixed are different quantities; three readings only.
        if lof > 0:
            reading = "fixed-state ratio > 1 (CI excludes 1): same ordering as the on-policy logged statistic"
        elif hif < 0:
            reading = "fixed-state ratio < 1 (CI excludes 1): fixed-state and on-policy orderings disagree"
        else:
            reading = "inconclusive (fixed-state CI contains 1)"
        return {"comparison": name, "n_seeds": len(seeds), "seeds": seeds,
                "fixed_geomean_ratio": math.exp(mf), "fixed_ratio_ci95": [math.exp(lof), math.exp(hif)],
                "logged_geomean_ratio": math.exp(ml), "logged_ratio_ci95": [math.exp(lol), math.exp(hil)],
                "fixed_minus_logged_log_ratio": {"mean": md, "ci95": [lod, hid]},
                "per_seed": [{"seed": s, "fixed_ratio": math.exp(x), "logged_ratio": math.exp(y)}
                             for s, x, y in zip(seeds, lf, ll)], "reading": reading}

    res["C2_A6_over_A3"] = ratio_block("A3", "A6", "A6 / A3 at 2560 samples")
    res["C4_A6perm_over_A6"] = ratio_block("A6", "A6_perm", "A6_perm / A6 at 2560 samples")
    # C3: rank agreement across all final checkpoints
    both = [r for r in finals if r["D_logged_final20"] is not None]
    lf = [math.log(r["D_fixed"]) for r in both]
    ll = [math.log(r["D_logged_final20"]) for r in both]
    rho = spearman(lf, ll)
    idx = list(range(len(both)))
    bs = []
    for _ in range(B):
        pick = rng.choices(idx, k=len(idx))
        v = spearman([lf[i] for i in pick], [ll[i] for i in pick])
        if math.isfinite(v):
            bs.append(v)
    bs.sort()
    res["C3_spearman_fixed_vs_logged"] = {"n": len(both), "excluded_without_logged_statistic":
                                          [r["label"] for r in finals if r["D_logged_final20"] is None],
                                          "note": "descriptive; checkpoints are not exchangeable samples", "rho": rho,
                                          "ci95": [bs[int(0.025 * len(bs))], bs[int(0.975 * len(bs)) - 1]]}
    # C5: screens, DDPO, A1, milestones (descriptive)
    res["C5_table"] = [{k: r[k] for k in ("label", "updates", "method", "learning_rate", "D_fixed", "D_logged_final20")}
                       for r in rows if not any(p.match(r["run"]) for p in pat.values()) or r["file"] != "state.pt"]
    # C6: per-second profile of A6 - A3 (unmasked per-second means), share in the last 5 seconds
    seeds = sorted(set(fam["A3"]) & set(fam["A6"]))
    bins = len(fam["A3"][seeds[0]]["D_fixed_by_second"])
    diff = [[fam["A6"][s]["D_fixed_by_second"][k] - fam["A3"][s]["D_fixed_by_second"][k] for k in range(bins)]
            for s in seeds]
    prof = [mean(d[k] for d in diff) for k in range(bins)]
    share = [sum(d[-5:]) / sum(d) if sum(d) != 0 else float("nan") for d in diff]
    fin = [x for x in share if math.isfinite(x)]
    m, lo, hi = boot_mean(fin, rng)
    # v2: the per-seed share is a ratio and can be unstable; also report the ratio of means with a seed bootstrap.
    tail = [sum(d[-5:]) for d in diff]
    tot = [sum(d) for d in diff]
    rm_ = sum(tail) / sum(tot)
    rb = []
    for _ in range(B):
        pick = rng.choices(range(len(diff)), k=len(diff))
        den = sum(tot[i] for i in pick)
        if den != 0:
            rb.append(sum(tail[i] for i in pick) / den)
    rb.sort()
    res["C6_per_second"] = {"bins": bins, "mean_A3": [mean(fam["A3"][s]["D_fixed_by_second"][k] for s in seeds)
                                                      for k in range(bins)],
                            "mean_A6": [mean(fam["A6"][s]["D_fixed_by_second"][k] for s in seeds) for k in range(bins)],
                            "mean_A6_minus_A3": prof, "last5s_share_of_difference": {"mean": m, "ci95": [lo, hi],
                                                                                   "uniform_share": 5 / bins},
                            "last5s_share_ratio_of_means": {"value": rm_, "ci95": [rb[int(0.025 * len(rb))],
                                                                                   rb[int(0.975 * len(rb)) - 1]]}}
    res["checkpoints"] = [{k: v for k, v in r.items() if k not in ("run", "file")} for r in rows]
    res["reference"] = fix["reference"]["D_fixed"]
    Path(out).write_text(json.dumps(res, indent=1, allow_nan=False))
    print(json.dumps({k: res[k] for k in ("C2_A6_over_A3", "C3_spearman_fixed_vs_logged")}, indent=1)[:1500])


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]), sys.argv[3])
