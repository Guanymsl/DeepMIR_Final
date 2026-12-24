"""E3: offline screen of reward-aggregation corrections on saved per-second RM scores (CPU).

The RM itself is untouched. Each candidate maps per-second rewards r (30,) -> scalar R'.
Calibrated candidates are fit on one seed's clips and evaluated on the other (2-fold by seed),
so no parameter is chosen and scored on the same clips. Metrics: agreement with Audiobox
(an independent model; not a human judgement), arm contrasts, sensitivity to counterfactual
edits (E1), cross-offset stability (Codex intact offsets 0/2/3/7/8 s), rank preservation on
unmodified base clips, and dynamic range.
"""
import json
from collections import defaultdict

import numpy as np
from scipy.stats import spearmanr

from common import B, RES, recorded_r, write

OFFS = B / "codex_independent_audit/local_audio_checks_2026-12-12/intact_offset_pairs.jsonl"
AES = RES / "audiobox_existing.json"
E1 = RES / "e1_rm_stress.jsonl"
SEEDS = ("s42_30s", "s45_30s")
T = np.arange(30)
SHORT = {"base": "base", "budget2560_A3": "A3", "budget2560_A6": "A6", "budget2560_B1": "B1", "budget2560_A6_perm": "A6perm"}


def w_mean(r, w):
    w = np.asarray(w, float)
    return float((r * w).sum() / w.sum())


def make_candidates(cal):
    """cal: dict with per-position std (from base clips) and per-position offset reliability
    estimated on the OTHER seed."""
    sd, rel = cal["pos_sd"], cal["reliability"]
    c = {
        "mean": lambda r: float(r.mean()),
        "tail_w0.5": lambda r: w_mean(r, np.where(T < 24, 1, .5)),
        "tail_w0.25": lambda r: w_mean(r, np.where(T < 24, 1, .25)),
        "body24_only": lambda r: float(r[:24].mean()),
        "trim10": lambda r: float(np.mean(np.sort(r)[3:-3])),
        "trim20": lambda r: float(np.mean(np.sort(r)[6:-6])),
        "median": lambda r: float(np.median(r)),
        "cvar30_low": lambda r: float(np.mean(np.sort(r)[:9])),
        "pos_invsd": lambda r: w_mean(r, 1 / sd),
        "reliability_w": lambda r: w_mean(r, np.clip(rel, 0.05, None)),
        "tail_cap_body": lambda r: float(np.concatenate([r[:24], np.minimum(r[24:], r[:24].mean())]).mean()),
        "tail_floorcap_body": lambda r: float(np.concatenate(
            [r[:24], np.clip(r[24:], r[:24].mean() - 0.5, r[:24].mean())]).mean()),
        "smooth5_min": lambda r: float(np.convolve(r, np.ones(5) / 5, mode="valid").min()),
    }
    return c


def load():
    rec = recorded_r()
    aes = json.loads(AES.read_text(encoding="utf-8"))
    A = {}
    for view, d in aes.items():
        for key, rows in d.items():
            seed = "s" + key.split("_")[0][1:] + "_30s"
            label = key.split("_", 1)[1]
            for x in rows:
                A[(view, seed, label, x["example_id"])] = x
    offs = {}
    for line in OFFS.read_text(encoding="utf-8").splitlines():
        x = json.loads(line)
        lab = x["label"] if x["label"] == "base" else "budget2560_" + x["label"]
        offs[(x["seed"], lab, x["example_id"])] = np.array(x["scores"])  # 5 x 30
    return rec, A, offs


def calibration(rec, offs, seed):
    base = np.array([v for (s, l, i), v in rec.items() if s == seed and l == "base"])
    pos_sd = base.std(0) + 1e-3
    # per-second reliability: correlation across clips between offset-0 and the mean of other offsets
    keys = [k for k in offs if k[0] == seed]
    M = np.stack([offs[k] for k in keys])  # n x 5 x 30
    rel = np.array([np.corrcoef(M[:, 0, t], M[:, 1:, t].mean(1))[0, 1] for t in range(30)])
    return {"pos_sd": pos_sd, "reliability": rel}


def paired(vals_a, vals_b, rng, n=4000):
    d = np.asarray(vals_a) - np.asarray(vals_b)
    bs = [rng.choice(d, len(d)).mean() for _ in range(n)]
    return {"mean": float(d.mean()), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
            "pos_frac": float((d > 0).mean())}


def main():
    rec, A, offs = load()
    rng = np.random.default_rng(7)
    e1 = defaultdict(dict)
    if E1.exists():
        for line in E1.read_text(encoding="utf-8").splitlines():
            x = json.loads(line)
            e1[(x["seed"], x["arm"], x["id"])][x["cond"]] = np.array(x["r"])
    out = {"candidates": None, "per_seed": {}, "note": "2-fold by seed: calibration from the other seed"}
    for seed in SEEDS:
        other = SEEDS[1 - SEEDS.index(seed)]
        cand = make_candidates(calibration(rec, offs, other))
        out["candidates"] = list(cand)
        res = {}
        labels = sorted({l for (s, l, i) in rec if s == seed})
        ids = sorted({i for (s, l, i) in rec if s == seed})
        for name, f in cand.items():
            R = {(l, i): f(rec[(seed, l, i)]) for l in labels for i in ids}
            m = {}
            # agreement with Audiobox across all clips of this seed (full-clip views)
            for ax in ("PQ", "CE", "CU", "PC"):
                xs = [R[k] for k in R]
                ys = [A[("full", seed, k[0], k[1])][ax] for k in R]
                m[f"spearman_full_{ax}"] = float(spearmanr(xs, ys).correlation)
            # paired sign agreement with Audiobox PQ for A6 vs A3
            dR = [R[("budget2560_A6", i)] - R[("budget2560_A3", i)] for i in ids]
            dP = [A[("full", seed, "budget2560_A6", i)]["PQ"] - A[("full", seed, "budget2560_A3", i)]["PQ"] for i in ids]
            m["A6vsA3_sign_agree_PQ"] = float(np.mean(np.sign(dR) == np.sign(dP)))
            m["A6vsA3_spearman_dR_dPQ"] = float(spearmanr(dR, dP).correlation)
            # arm contrasts
            for a, b in (("budget2560_A6", "budget2560_A3"), ("budget2560_A6", "base"), ("budget2560_A3", "base"),
                         ("budget2560_A6", "budget2560_A6_perm"), ("budget2560_B1", "budget2560_A3")):
                if a in labels and b in labels:
                    m[f"{SHORT[a]}-{SHORT[b]}"] = paired([R[(a, i)] for i in ids], [R[(b, i)] for i in ids], rng)
            # rank preservation on base clips and dynamic range
            base_mean = [rec[(seed, "base", i)].mean() for i in ids]
            base_new = [R[("base", i)] for i in ids]
            m["base_rank_spearman_vs_mean"] = float(spearmanr(base_mean, base_new).correlation)
            m["dynamic_range_ratio"] = float(np.std(list(R.values())) / np.std([rec[(seed, l, i)].mean() for l in labels for i in ids]))
            # cross-offset stability: SD across 5 offsets / SD across clips
            vals = np.array([[f(offs[(seed, l, i)][o]) for o in range(5)] for l in labels for i in ids])
            m["offset_noise_ratio"] = float(vals.std(1).mean() / vals.mean(1).std())
            # sensitivity to E1 counterfactuals (same clip, delta vs orig), if available
            sens = defaultdict(list)
            for (s, arm, i), conds in e1.items():
                if s != seed or "orig" not in conds:
                    continue
                o = f(conds["orig"])
                for cname, r in conds.items():
                    if cname != "orig" and not cname.startswith("I_"):
                        sens[f"{SHORT[arm]}|{cname}"].append(f(r) - o)
            m["e1_sensitivity"] = {k: float(np.mean(v)) for k, v in sens.items()}
            res[name] = m
        out["per_seed"][seed] = res
        print("seed", seed, "done", flush=True)
    write(RES / "e3_reward_correction.json", out)


if __name__ == "__main__":
    main()
