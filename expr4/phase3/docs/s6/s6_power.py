"""How often the S6 labels appear in simulated experiments.   python s6_power.py SEED_INTERVALS.json OUT.json

ASSUMPTION: mean, seed SD and prompt error on the development prompts equal the three-seed TEST estimates. One experiment:
d_i = mean + common + own_i, own_i ~ N(0, seed SD), common ~ N(0, prompt SE) shared by all seeds (what the interval formula assumes).
The estimated seed SD already contains some prompt noise, so the simulated spread is somewhat too large. FAD is treated like the rest.
given_old: seeds 42 to 44 fixed at the values already seen. They carry the same common error (same prompts, same Base clips), so it is
drawn from its distribution given their mean, and then the three new seeds are drawn. This takes the whole prompt error as shared by all
seeds; the part that belongs to each seed's own clips is not shared, so the false rates at a true mean of zero are an upper end.
Old values: development values where the repository's notes give all three (m3, clap, kl_passt), test values as a stand-in for fad and
centroid_hz."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

import s6_analyze as S

N, GROUP = 200_000, "1.5 Base | NFT 1e-4"
SEEN = {"m3": (.242, 1.170, 1.095), "clap": (-.112, -.067, -.015), "kl_passt": (.714, .360, .177)}


def estimates(d: dict) -> dict:
    """In the predicted direction, so that every predicted mean is positive."""
    out = {}
    for m, sign in S.SIGN.items():
        r = d[GROUP][m]
        both, seed = ((r[k][1] - r[k][0]) / 2 for k in ("prompt_seed_ci", "seed_ci"))
        out[m] = {"mean": r["mean"] * sign, "sd": r["seed_sd"], "se": float(np.sqrt(both ** 2 - seed ** 2) / S.Z),
                  "old": [x * sign for x in SEEN.get(m, r["seeds"])]}
    return out


def confirmed(d, se):
    mean, half = S.interval(d, np.full(d.shape, se))
    return mean - half > 0, mean + half < 0


def draw(mean, e, n, rng):
    return mean + e["se"] * rng.normal(size=(N, 1)) + e["sd"] * rng.normal(size=(N, n))


def draw_given_old(mean, e, n, rng):
    """New seeds given the old ones: mean(old) - mean = common + N(0, sd^2 / 3), so common given old is normal with this weight."""
    w = e["se"] ** 2 / (e["se"] ** 2 + e["sd"] ** 2 / len(e["old"]))
    common = w * (np.mean(e["old"]) - mean) + e["se"] * np.sqrt(1 - w) * rng.normal(size=(N, 1))
    return mean + common + e["sd"] * rng.normal(size=(N, n))


def replicated(new, se):
    return float((new - S.Z * se > 0).all(1).mean())


def main(source: Path, target: Path) -> dict:
    est, rng, res = estimates(json.loads(source.read_text(encoding="utf-8"))), np.random.default_rng(20261231), {}
    cond = np.random.default_rng(20261232)
    for m, e in est.items():
        res[m] = {"assumed": {"mean_in_predicted_direction": e["mean"], "seed_sd": e["sd"], "prompt_se": round(e["se"], 5)}}
        for word, f in (("full", 1.), ("half", .5), ("zero", 0.)):
            res[m][word] = {}
            for n in (4, 5, 6):                                                               # 4 and 5: two or one new run stopped
                up, down = confirmed(draw(f * e["mean"], e, n, rng), e["se"])
                res[m][word][f"{n}_seeds"] = {"CONFIRMED": float(up.mean()), "REVERSED": float(down.mean())}
            new = draw(f * e["mean"], e, 3, rng)
            res[m][word]["REPLICATED_IN_NEW_SEEDS"] = replicated(new, e["se"])
            res[m][word]["REPLICATED_with_2_new_seeds"] = replicated(new[:, :2], e["se"])
            new = draw_given_old(f * e["mean"], e, 3, cond)
            res[m][word]["REPLICATED_given_old"] = replicated(new, e["se"])
            res[m][word]["REPLICATED_with_2_new_seeds_given_old"] = replicated(new[:, :2], e["se"])
            res[m][word]["CONFIRMED_given_old"] = float(confirmed(np.hstack([np.tile(e["old"], (N, 1)), new]), e["se"])[0].mean())
    one = lambda get: 1 - float(np.prod([1 - get(res[m]["zero"]) for m in est]))                                            # noqa: E731
    any5 = {"CONFIRMED_5_fresh_seeds": one(lambda r: r["5_seeds"]["CONFIRMED"]),
            "CONFIRMED_6_fresh_seeds": one(lambda r: r["6_seeds"]["CONFIRMED"]),
            "CONFIRMED_6_seeds_given_old": one(lambda r: r["CONFIRMED_given_old"]),
            "REPLICATED_3_new_seeds": one(lambda r: r["REPLICATED_IN_NEW_SEEDS"]),
            "REPLICATED_3_new_seeds_given_old": one(lambda r: r["REPLICATED_given_old"])}
    out = {"assumption": "development prompts behave like the three-seed test estimates", "experiments": N, "metrics": res,
           "at_least_one_false_label_of_five_if_independent": any5}
    target.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    for m, r in res.items():
        print(m, r["assumed"])
        for w in ("full", "half", "zero"):
            print("  ", w, json.dumps(r[w]))
    print(any5)
    return out


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
