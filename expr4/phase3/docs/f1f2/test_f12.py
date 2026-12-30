"""Decision rules of F1 and F2 on made-up numbers, and power / false-positive rates on synthetic panels. No real data.
python test_f12.py"""
import itertools

import numpy as np

import f12_common as F
import f1_matched_size as F1
import f2_sign_flip as F2


def c(d, ci, seed=(-1, 1)):
    return {"seeds": {str(s): {"delta": x, "ci95": [x - 1, x + 1]} for s, x in zip(F.SEEDS, d)}, "mean": float(np.mean(d)),
            "mean_ci95": list(ci), "seed_ci95": list(seed)}


def test_direction():
    assert F.direction(c((1, 2, 3), (.5, 3))) == 1 and F.direction(c((-1, -2, -3), (-3, -.5))) == -1
    assert F.direction(c((1, 2, -.1), (.5, 3))) == 0 and F.direction(c((1, 2, 3), (-.1, 4))) == 0
    assert F.direction(c((0, 2, 3), (.5, 3))) == 0
    assert F.verdict(c((-1, -2, -3), (-3, -.5), (-4, -.1)), 1) == {"verdict": "REVERSED", "seed": "SEED_ROBUST"}
    assert F.verdict(c((1, 2, 3), (.5, 3)), 1) == {"verdict": "SUPPORTED", "seed": "NOT_SEED_ROBUST"}
    assert F.verdict(c((1, 2, -3), (-.5, 3)), 1) == {"verdict": "NOT_SUPPORTED", "seed": None}


def test_summary():
    p, rng = np.array([1., 2., 4.]), np.random.default_rng(0)
    b = p[:, None] + rng.normal(size=(3, 200000)) * .3
    s = F.summary(p, b)
    half = np.sqrt((1.96 * .3 / np.sqrt(3)) ** 2 + (4.303 * p.std(ddof=1) / np.sqrt(3)) ** 2)
    assert abs(s["mean"] - 7 / 3) < 1e-12 and abs(s["seed_ci95"][1] - (7 / 3 + half)) < .01
    assert abs(s["mean_ci95"][0] - (7 / 3 - 1.96 * .3 / np.sqrt(3))) < .01
    for bad in (([1, 2], b), (p, b[:2]), ([1, 2, np.nan], b)):
        try:
            F.summary(*bad)
        except ValueError:
            continue
        raise AssertionError("bad input accepted")


def test_f1_labels():
    V = ("SUPPORTED", "NOT_SUPPORTED", "REVERSED")
    got = {(a, b): F1.label(a, b) for a, b in itertools.product(V, V)}
    assert got["SUPPORTED", "SUPPORTED"] == "DIRECTION" and got["NOT_SUPPORTED", "NOT_SUPPORTED"] == "NOT_SEPARATED"
    assert got["SUPPORTED", "NOT_SUPPORTED"] == "DIRECTION_SMALL_ONLY" and got["NOT_SUPPORTED", "SUPPORTED"] == "DIRECTION_LARGE_ONLY"
    assert all(v == "CONFLICT" for k, v in got.items() if "REVERSED" in k)


def test_f1_scales():
    D = {("inf", 42): 1.3863957669643614, ("inf", 43): 1.8126012889569856, ("inf", 44): 1.4243133023022423,
         ("shuf", 42): 1.0293785071581902, ("shuf", 43): .9286817742199972, ("shuf", 44): 1.2429065454830108}
    assert all(v["ok"] for v in F1.size_check(D).values())
    for (k, s), x in F1.SCALE.items():
        assert x == round(D["shuf" if k == "inf" else "inf", s] / D[k, s], 3)
    assert not F1.size_check({**D, ("shuf", 43): 1.0})["inf_s43"]["ok"]
    r = F1.size_check({**D, ("shuf", 43): "FileNotFoundError: x"})                  # an unreadable adapter fails both of its checks
    assert [k for k, v in r.items() if not v["ok"]] == ["inf_s43", "shuf_s43"] and r["shuf_s43"]["error"].startswith("File")


def panel(effects, noise, rng, n=100):
    """{arm: {metric: (point, draws)}}: arm means = effects, clip noise shared by prompt plus own noise."""
    draws = np.random.default_rng(F.RNG).integers(n, size=(F.N_BOOT, n))
    shared = rng.normal(size=n)
    out = {}
    for arm, per in effects.items():
        out[arm] = {}
        for m in F.METRICS:
            v = per.get(m, 0.) + noise * (shared + rng.normal(size=n))
            k = F.N_FAD if m == "fad" else F.N_BOOT
            out[arm][m] = (v.mean(), v[draws[:k]].mean(axis=1))
    return out


def f1_world(direction, size, rng, seed_sd=0.):
    e = {}
    for s in F.SEEDS:
        q = F1.SCALE["inf", s]
        w = rng.normal() * seed_sd
        for kind, slope in (("inf", direction + size + w), ("shuf", size)):
            full, matched = (1., q) if kind == "inf" else (q, 1.)
            for a, x in (("base", 0.), ("full", full), ("matched", matched)):
                e[f"{kind}_s{s}_{a}"] = {"fad": slope * x, "centroid_hz": -slope * x}
    return e


def test_f1_worlds():
    rng = np.random.default_rng(1)
    r = F1.decide(panel(f1_world(3, 0, rng), .5, rng), True)["labels"]
    assert r["fad"]["label"] == r["centroid_hz"]["label"] == "DIRECTION", r
    r = F1.decide(panel(f1_world(0, 3, rng), .5, rng), True)["labels"]
    assert r["fad"]["size"] == "SIZE_EFFECT_SUPPORTED", r
    assert r["fad"]["informative_small"] == "SUPPORTED", r                           # size alone also raises FAD above Base
    x = F1.decide(panel(f1_world(3, 0, rng), .5, rng), False)                        # C2 failed: numbers yes, words no
    assert x["labels"] == {m: F1.UNRESOLVED for m in F1.EXPECT}
    assert all(set(c_) == {"seeds", "mean", "mean_ci95", "seed_ci95"} for m in x["contrasts"].values() for c_ in m.values())
    r = F1.decide(panel(f1_world(0, 3, rng), .5, rng), True)["labels"]["fad"]
    assert r["label"] in ("NOT_SEPARATED", "DIRECTION_SMALL_ONLY", "DIRECTION_LARGE_ONLY", "CONFLICT")


def test_f1_offset():
    """The informative adapter does nothing and the shuffled one lies below Base: S is supported, V is not."""
    rng, e = np.random.default_rng(4), {}
    for s in F.SEEDS:
        for kind, y in (("inf", 0.), ("shuf", -2.)):
            for a, x in (("base", 0.), ("full", 1.), ("matched", 1.)):
                e[f"{kind}_s{s}_{a}"] = {"fad": y * x, "centroid_hz": -y * x}
    x = F1.decide(panel(e, .5, rng), True)
    assert x["contrasts"]["fad"]["S"]["verdict"] == "SUPPORTED" and x["labels"]["fad"]["informative_small"] != "SUPPORTED", x["labels"]


def arm(rng, lost=()):
    m = {k: rng.normal(size=100) for k in F.PER_CLIP}
    m["centroid_hz"][list(lost)] = np.nan
    return {"ids": [f"p{i:03d}" for i in range(100)], "metrics": m}


def test_lost_prompts():
    rng = np.random.default_rng(5)
    a, b = arm(rng), arm(rng)
    d = F.panel_draws({"a": a, "b": b})                                              # nothing lost: the draws of the finished control
    old = np.random.default_rng(F.RNG).integers(100, size=(F.N_BOOT, 100))
    assert (d["draws"] == old).all() and d["keep"].all() and d["enough"] and d["report"]["prompts_left_out"] == []
    x = F.means(a["metrics"]["m3"], d)
    assert x[0] == a["metrics"]["m3"].mean() and (x[1] == a["metrics"]["m3"][old].mean(axis=1)).all()
    c_ = arm(rng, (3, 50))
    d = F.panel_draws({"a": a, "c": c_})                                             # the prompt leaves every arm
    keep = np.delete(np.arange(100), (3, 50))
    assert d["report"] == {"prompts_left_out": ["p003", "p050"], "clips_without_value": {"c": 2}} and d["enough"]
    assert d["draws"].shape == (F.N_BOOT, 98) and abs(F.means(a["metrics"]["m3"], d)[0] - a["metrics"]["m3"][keep].mean()) < 1e-15
    assert F.panel_draws({"a": a, "c": arm(rng, range(10))})["enough"]
    assert not F.panel_draws({"a": arm(rng, range(6)), "c": arm(rng, range(6, 12))})["enough"]
    assert not F.panel_draws({"a": arm(rng, range(100))})["enough"]
    S = panel({f"{k}_s{s}_{a_}": {} for k in ("inf", "shuf") for s in F.SEEDS for a_ in F1.ARMS}, 1, rng)
    x = F1.decide({k: {"fad": v["fad"]} for k, v in S.items()}, True)                # too many prompts lost: FAD stands, centroid has no word
    assert x["labels"]["centroid_hz"] == F1.UNRESOLVED and x["labels"]["fad"]["label"] != "UNRESOLVED"
    c_, e = {"ids": a["ids"], "metrics": dict(a["metrics"]), "fad": 1.}, {"ids": a["ids"], "metrics": dict(a["metrics"]), "fad": 1.}
    c_["metrics"]["centroid_hz"] = e["metrics"]["centroid_hz"] = np.where(np.arange(100) == 3, np.nan, 1750.)
    assert F1.same_base(c_, e)["ok"] and F1.reproduces(c_, e)["ok"]
    e["metrics"]["centroid_hz"] = np.full(100, 1750.)                                # silent in one Base arm only
    assert not F1.same_base(c_, e)["ok"] and not F1.reproduces(c_, "ValueError: x")["ok"]


def rates(worlds, seed_sd, rng, n=100, k=2):
    """The rule applied to k independent contrasts without any effect, many worlds at once. seed_sd: standard deviation of a
    run-to-run effect, in units of the prompt standard error of one seed."""
    cnt = np.stack([np.bincount(d, minlength=n) for d in np.random.default_rng(F.RNG).integers(n, size=(F.N_FAD, n))]) / n
    hit, robust = np.zeros((worlds, k), bool), np.zeros((worlds, k), bool)
    for c_ in range(k):
        x = rng.normal(size=(worlds, 3, n)) + rng.normal(size=(worlds, 3, 1)) * seed_sd / np.sqrt(n)
        p, m = x.mean(2), np.einsum("bn,wn->wb", cnt, x.mean(1))
        lo, hi = np.quantile(m, [.025, .975], axis=1)
        d = np.where((p.min(1) > 0) & (lo > 0), 1, np.where((p.max(1) < 0) & (hi < 0), -1, 0))
        half = np.sqrt((F.Z * m.std(1, ddof=1)) ** 2 + (F.T2 * p.std(1, ddof=1) / np.sqrt(3)) ** 2)
        hit[:, c_], robust[:, c_] = d != 0, (d != 0) & (np.abs(p.mean(1)) > half)
        for w in range(20):                                  # the fast version and the real rule agree
            s_ = F.summary(p[w], np.einsum("bn,sn->sb", cnt, x[w]))
            assert F.direction(s_) == d[w] and (F.seed_word(s_) == "SEED_ROBUST") == (abs(p[w].mean()) > half[w])
    return hit.mean(), hit.any(1).mean(), robust.mean(), robust.any(1).mean()


def test_error_rates():
    """No effect at all: at most 5 % per contrast and 10 % for any of two. The runs of one kind differ: the plain rule is
    far too generous for a statement about new runs, the interval with seed variance is not."""
    for sd in (0., .7, 1.4, 2.8):
        r = np.mean([rates(1000, sd, np.random.default_rng(10 + i)) for i in range(6)], axis=0)
        print(f"  seed sd {sd} x prompt SE: supported or reversed {r[0]:.1%} per contrast, {r[1]:.1%} any of two; "
              f"and SEED_ROBUST {r[2]:.1%}, {r[3]:.1%}")
        assert r[2] <= .05 and (sd > 0 or (r[0] <= .055 and r[1] <= .10)), r


def test_f1_output_and_repeat():
    rng = np.random.default_rng(3)
    b = {"frames": rng.normal(size=(100, 10, 128)), "metrics": {"centroid_hz": np.full(100, 1750.)}, "fad": 6.77}
    b["ids"] = list(range(100))
    a = {**b, "frames": b["frames"] + .5}
    assert abs(F1.output_distance(a, b) - .5) < 1e-12 and F1.reproduces(a, b)["ok"] and F1.same_base(a, b)["ok"]
    assert not F1.reproduces({**b, "fad": 6.90}, b)["ok"]
    assert not F1.reproduces({**b, "metrics": {"centroid_hz": np.full(100, 1790.)}}, b)["ok"]
    one = np.full(100, 1750.)
    one[7] = 1790.                                           # one clip differs: the mean hides it, C3 must not
    c1 = {**b, "metrics": {"centroid_hz": one}}
    assert F1.reproduces(c1, b)["ok"] and not F1.same_base(c1, b)["ok"]


def test_f1_check_arm():
    row = {"checkpoint_spec": "ext:SHUF_NFT_s43:r125", "checkpoint_sha256": "a", "lora_scale": "1.952"}
    ok = lambda rows, arm: F1.check_arm("x", rows, arm, 1.952, "SHUF_NFT_s43", "a")                          # noqa: E731
    ok([row] * 100, "matched")
    ok([{**row, "lora_scale": "1.0"}] * 100, "full")
    ok([{**row, "checkpoint_spec": "base", "lora_scale": ""}] * 100, "base")
    for rows, arm in (([row] * 99, "matched"), ([row] * 100, "full"), ([row] * 100, "base"),
                      ([row] * 99 + [{**row, "checkpoint_sha256": "b"}], "matched"),
                      ([row] * 99 + [{**row, "lora_scale": "1.0"}], "matched")):
        try:
            ok(rows, arm)
        except ValueError:
            continue
        raise AssertionError((arm, "accepted"))


def f2_world(minus, plus=(-630., .75), m3=-.6):
    e = {"base": {}}
    for s in F.SEEDS:
        e[f"plus_s{s}"] = {"centroid_hz": plus[0], "m3": plus[1]}
        e[f"minus_s{s}"] = {"centroid_hz": minus, "m3": m3}
    return e


def test_f2_labels():
    assert [F2.label(m, 1) for m in (-1, 0, 1)] == ["BRIGHTENS", "NO_MANIPULATION", "NO_MANIPULATION"]
    assert [F2.label(-1, x) for x in (1, 0, -1)] == ["BRIGHTENS", "UNRESOLVED", "DARKENS_ANYWAY"]
    neg, pos, null = c((-1, -2, -3), (-3, -.5)), c((1, 2, 3), (.5, 3)), c((1, -2, 3), (-1, 3))
    v = lambda *a: [x["verdict"] for x in F2.secondary(*a).values()]                                        # noqa: E731
    assert v(neg, pos, True) == ["SUPPORTED", "SUPPORTED"] and v(neg, null, True) == ["SUPPORTED", "NOT_SUPPORTED"]
    assert v(null, pos, True) == ["NOT_SUPPORTED", "NOT_TESTED"] and v(pos, pos, True) == ["REVERSED", "NOT_TESTED"]
    assert v(neg, pos, False) == ["NOT_TESTED", "NOT_TESTED"]


def test_f2_check_run():
    cfg = {"seed": 42, "train": {"ext": {"reward_sign": {"mode": "negate"}, "seed": 43}}}
    row = {"sign_mode": "negate", "raw_rewards": "0.5;-1.25", "sign_reward_used": "-0.5;1.25"}
    F2.check_run(cfg, [row] * 125, 43)
    F2.check_run({"seed": 42, "train": {"ext": {"reward_sign": {"mode": "negate"}}}}, [row] * 125, 42)
    plain = {"seed": 42, "train": {"ext": {"seed": 43}}}
    for a in ((plain, [row] * 125, 43), (cfg, [row] * 125, 42), (cfg, [row] * 124, 43),
              (cfg, [row] * 124 + [{**row, "sign_reward_used": "0.5;-1.25"}], 43), (cfg, [row] * 124 + [{**row, "sign_mode": ""}], 43)):
        try:
            F2.check_run(*a)
        except ValueError:
            continue
        raise AssertionError("a run on +M3 was accepted")


def test_f2_worlds():
    rng = np.random.default_rng(2)

    def run(e):
        p = panel(e, 0, rng)
        q = panel({k: {} for k in e}, 1, rng)                    # noise in units of the metric
        sd = {"centroid_hz": 250., "m3": .4}
        S = {a: {m: (p[a][m][0] + sd.get(m, 1.) * q[a][m][0], p[a][m][1] + sd.get(m, 1.) * q[a][m][1]) for m in F.METRICS} for a in e}
        return F2.decide(S)
    r = run(f2_world(400.))
    assert r["decision"]["label"] == "BRIGHTENS", r["decision"]
    assert r["decision"]["secondary"]["odd_centroid_negative"]["verdict"] == "SUPPORTED", r["decision"]
    assert "even" not in r["contrasts"]["fad"] and "even" in r["contrasts"]["m3"]
    assert run(f2_world(-400.))["decision"]["label"] == "DARKENS_ANYWAY"
    assert run(f2_world(400., m3=.5))["decision"]["label"] == "NO_MANIPULATION"
    x, d = r["contrasts"]["m3"], lambda k, i: r["contrasts"]["m3"][k]["seeds"][str(F.SEEDS[i])]["delta"]
    for i in range(3):
        assert abs(d("odd", i) + d("even", i) - d("plus", i)) < 1e-9 and abs(d("even", i) - d("odd", i) - d("minus", i)) < 1e-9


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k)
