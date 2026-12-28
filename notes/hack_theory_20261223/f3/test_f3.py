"""python test_f3.py   (numpy only, a few seconds)"""
import csv, hashlib, json, math, shutil, tempfile, traceback
from pathlib import Path
import numpy as np
import f3_analyze as A

P = json.loads((A.HERE / "f3_predictions.json").read_text(encoding="utf-8"))
PRO, COM, COV, SD = np.array([P["proportional"][a] for a in A.ARMS]), np.array(P["common"]), np.array(P["seed_cov"]), np.array([P["unit_sd"][f] for f in A.F])
rng = np.random.default_rng(1)


def world(truth, noise=.3, seed=.02):
    return truth[:, None, None] + seed * rng.standard_normal((3, 3, 1, 8)) + noise * rng.standard_normal((3, 3, A.NP, 8))


def test_gain_is_the_difference_of_the_two_errors():
    for _ in range(20):
        X = world(PRO, .5, .2)
        r = A.primary(X, PRO, COM, COV)
        if r["label"] == "NO_RESULT":
            continue
        for n, q in (("common", COM), ("zero", 0 * COM)):
            want = have = 0.
            for a in r["arms_used"]:
                i = A.ARMS.index(a)
                for j, f in enumerate(A.F):
                    if f != A.OWN[a][0]:
                        d = X[i, :, :, j].mean()
                        want += (d - q[j]) ** 2 - (d - PRO[i, j]) ** 2
            have = r[n]["value"]
            assert abs(have - want) < 1e-9 and abs(have - (r[n]["sse_rival"] - r[n]["sse_prediction"])) < 1e-9 and (r[n]["skill"] > 0) == (have > 0)


def test_interval_by_hand():
    x = np.array([[0., 1, 2, 3], [1, 2, 3, 4], [2, 3, 4, 5]])                         # prompt means 1 2 3 4, seed means 1.5 2.5 3.5
    v = A.interval(x, .1)                                                              # own seed variance 1 is larger than .1
    assert math.isclose(v["se"], math.sqrt((5 / 3) / 4 + 1 / 3)) and math.isclose(v["hi"] - v["lo"], 2 * A.T10[0] * v["se"])
    assert math.isclose(A.interval(x, 9.)["se"], math.sqrt((5 / 3) / 4 + 3))


def test_t_quantiles():
    x = np.linspace(0, 1, 200001)
    for q, want in zip(A.T10, (.95, .975)):
        y = (1 + (x * q) ** 2 / 10) ** -5.5 * math.gamma(5.5) / math.gamma(5) / math.sqrt(10 * math.pi) * 2 * q
        assert abs(((y[1:] + y[:-1]) / 2).sum() * (x[1] - x[0]) - want) < 1e-6


def test_seed_variance_of_a_gain_by_hand():
    X = np.broadcast_to(PRO[:, None, None], (3, 3, A.NP, 8)).copy()                    # no scatter at all: only the pooled seed variance is left
    M = rng.standard_normal((8, 8)); cov = M @ M.T / 50
    r = A.primary(X, PRO, COM, cov)
    for n, q in (("common", COM), ("zero", 0 * COM)):
        v = 0.
        for i, a in enumerate(A.ARMS):
            for j in range(8):
                for k in range(8):
                    if A.OWN[a][0] not in (A.F[j], A.F[k]):
                        v += 2 * (PRO[i, j] - q[j]) * 2 * (PRO[i, k] - q[k]) * cov[j, k]
        assert math.isclose(r[n]["se"], math.sqrt(v / 3), rel_tol=1e-9)


def test_labels():
    own = PRO.copy()
    assert A.primary(world(own), PRO, COM, COV)["label"] == "PREDICTS"
    com = np.tile(COM, (3, 1))
    for i, a in enumerate(A.ARMS):
        com[i, A.F.index(A.OWN[a][0])] = .33 * A.OWN[a][1]
    assert A.primary(world(com), PRO, COM, COV)["label"] == "DOES_NOT_PREDICT"
    half = own / 2
    assert A.primary(world(half), PRO, COM, COV)["label"] == "UNRESOLVED"
    assert A.primary(world(-own), PRO, COM, COV)["label"] == "NO_RESULT"
    mid = (own + com) / 2                                                              # beaten by "no drift" only: one rival is enough
    r = A.primary(world(mid, .01, .001), PRO, COM, COV / 100)
    assert r["label"] == "DOES_NOT_PREDICT" and r["worse_than"] == ["zero"]
    one = own.copy(); one[0, 0] = .3; one[1, 3] = .3                                   # one arm left
    assert A.primary(world(one), PRO, COM, COV)["label"] == "NO_RESULT"


def test_every_seed_must_raise_the_own_reward():
    X = world(PRO); X[0, 2, :, 0] += .5                                                # NM3 seed 44 only; the mean over seeds still has the right sign
    assert X[0, :, :, 0].mean() < 0 and A.manipulated(X) == ["NPC", "CLP"]
    X[0, 2] = np.nan
    assert A.manipulated(X) == ["NPC", "CLP"] and A.primary(X, PRO, COM, COV)["label"] in ("PREDICTS", "UNRESOLVED")


def test_no_centroid_test_without_predicts():
    base = np.zeros((A.NP, 8)); T = np.tile(COM, (3, 1))
    for i, a in enumerate(A.ARMS):
        T[i, A.F.index(A.OWN[a][0])] = .33 * A.OWN[a][1]
    for truth, want in ((PRO, True), (T, False)):
        X = world(truth); V = {"base": base, **{f"{a}_s{s}": X[i, k] * SD for i, a in enumerate(A.ARMS) for k, s in enumerate(A.SEEDS)}}
        r = A.analyze(V, P)
        assert ("centroid_tests" in r) is want and (r["primary"]["label"] == "PREDICTS") is want
        if want:
            assert abs(r["descriptive"]["size_ratio"] - 1) < .3 and r["descriptive"]["sse"]["proportional"] < r["descriptive"]["sse"]["common"]
            V = {k: v if k == "base" else 2 * v for k, v in V.items()}
            assert abs(A.analyze(V, P)["descriptive"]["size_ratio"] - 2 * r["descriptive"]["size_ratio"]) < .01

def test_one_arm_out():
    t = PRO.copy(); t[0, 0] = +.3                                                      # NM3: its own reward (-M3) falls
    X = world(t); r = A.primary(X, PRO, COM, COV)
    assert r["arms_used"] == ["NPC", "CLP"] and A.singles(X, COV, r["arms_used"])["NM3"]["label"] == "NOT_TESTED"
    Y = X.copy(); Y[0] = 99.                                                           # nothing of the dropped arm enters
    Y[0, :, :, 0] = 1.
    assert A.primary(Y, PRO, COM, COV)["common"] == r["common"]


def test_own_reward_is_not_a_cell():
    X = world(PRO); Y = X.copy()
    for i, a in enumerate(A.ARMS):
        Y[i, :, :, A.F.index(A.OWN[a][0])] *= 3
    a, b = (A.primary(q, PRO, COM, COV) for q in (X, Y))
    assert a["common"] == b["common"] and a["zero"] == b["zero"] and A.KEEP.sum() == 21


def test_holm():
    j, cov = A.F.index("centroid_hz"), np.zeros((8, 8))
    def c(t0, t1):
        X = np.zeros((3, 3, A.NP, 8)); z = rng.standard_normal(A.NP); z = (z - z.mean()) / z.std(ddof=1) * 10      # se of the mean = 1
        X[0, :, :, j], X[1, :, :, j] = z + t0, z + t1
        s = A.singles(X, cov, A.ARMS)
        return s["NM3"]["label"], s["NPC"]["label"]
    assert c(2.7, -2.3) == ("SUPPORTED", "SUPPORTED")                                  # clearer one > 2.634, other > 2.228
    assert c(2.5, -2.4) == ("NOT_SUPPORTED", "NOT_SUPPORTED")                          # the clearer one fails, so both fail
    X = np.zeros((3, 3, A.NP, 8)); z = np.tile([10., -10.], A.NP // 2); z /= z.std(ddof=1) / 10
    for t, want in ((2.5, "NOT_SUPPORTED"), (2.7, "SUPPORTED")):                       # one arm dropped: the other needs 97.5 %
        X[0, :, :, j] = z + t; s = A.singles(X, cov, ["NM3", "CLP"])
        assert s["NM3"]["label"] == want and s["NPC"] == {"label": "NOT_TESTED"}
    assert c(2.7, -2.1) == ("SUPPORTED", "NOT_SUPPORTED") and c(-2.7, -2.3) == ("REVERSED", "SUPPORTED")


# ------------------------------------------------------------------------------------------------ the whole script on a made-up folder
def wcsv(p, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)


def tree(root):
    item, ab, base = root / "ext/IT", [], rng.standard_normal((A.NP, 8)) * SD + 5
    for arm in ("base", *(f"{a}_s{s}" for a in A.ARMS for s in A.SEEDS)):
        t = 0 if arm == "base" else PRO[A.ARMS.index(arm.split("_")[0])] + .3 * rng.standard_normal((A.NP, 8))
        v = base + t * SD
        ids = [f"x_dev_{i:03d}" for i in range(A.NP)]; sha = [hashlib.sha256(f"{arm}{i}".encode()).hexdigest() for i in ids]
        wcsv(item / f"evd/{arm}/manifest.csv", [{"prompt_id": i, "seed": n, "sha256": h, "path": "x", "checkpoint_sha256": "c" + arm,
             "condition": "base" if arm == "base" else "full", "lora_scale": 1.0,
             "checkpoint_spec": "base" if arm == "base" else f"p3e:P3E_{arm}_S5:raw_u200"} for n, (i, h) in enumerate(zip(ids, sha))])
        wcsv(item / f"evd/{arm}/per_clip.csv", [{"prompt_id": i, **{f: v[n, j] for j, f in enumerate(A.F) if f not in A.AB}} for n, i in enumerate(ids)])
        ab += [{"arm": arm, "prompt_id": i, "sha256": sha[n], **{f: v[n, A.F.index(f)] for f in A.AB}} for n, i in enumerate(ids)]
    wcsv(root / "ab.csv", ab); status(root)


def status(root, **kw):
    out = {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in (root / "ext/IT/evd").rglob("*.csv")}
    (root / "ext/IT/STATUS.json").write_text(json.dumps({"type": "w33_eval", "state": "PASS", "mock_rm": False, "limited": None, "failed": [], "outputs": out, **kw}))


def run(root, *more, name="f3_result.json"):
    q = root / name
    rc = A.main(["--item", str(root / "ext/IT"), "--audiobox", str(root / "ab.csv"), "--out", str(q), *more])
    return rc, (json.loads(q.read_text()) if q.exists() else None)


def edit(p, f):
    rows = A.table(p); f(rows); wcsv(p, rows)


def test_whole_script_and_refusals():
    with tempfile.TemporaryDirectory() as t:
        good = Path(t) / "good"; tree(good)
        rc, r = run(good)
        assert rc == 0 and r["primary"]["label"] == "PREDICTS" and set(r["centroid_tests"]) == {"NM3", "NPC"} and r["primary"]["arms_used"] == list(A.ARMS)
        assert np.allclose(list(r["descriptive"]["drift_sd"].values()), PRO, atol=.08)
        assert run(good)[0] == 2 and run(good, name="again.json") == (2, None)         # a result is written once, under one name
        assert set(r["input_sha256"]) == {"STATUS.json", "ab.csv"} and r["prompts_left_out"] == [] and r["stopped_runs"] == []
        E, first = "ext/IT/evd/", lambda k, v: (lambda rows: rows[0].update({k: v}))
        def every(k, v):
            return lambda rows: [x.update({k: v}) for x in rows]
        bad = {"failed item": lambda q: status(q, state="FAIL"), "mock model": lambda q: status(q, mock_rm=True), "limited": lambda q: status(q, limited={"n": 3}),
               "other item type": lambda q: status(q, type="gen_eval"), "failed check": lambda q: status(q, failed=["S3_base"]),
               "smaller adapter": lambda q: (edit(q / E / "NM3_s42/manifest.csv", every("lora_scale", .5)), status(q)),
               "matched condition": lambda q: (edit(q / E / "NM3_s42/manifest.csv", every("condition", "matched")), status(q)),
               "other prompts": lambda q: ([edit(p, lambda rows: [x.update(prompt_id=x["prompt_id"].replace("dev", "tst")) for x in rows])
                                            for p in [q / "ab.csv", *(q / E).rglob("*.csv")]], status(q)),
               "file changed after acceptance": lambda q: edit(q / E / "NM3_s42/per_clip.csv", first("m3", 0)),
               "missing arm": lambda q: (shutil.rmtree(q / E / "CLP_s44"), edit(q / "ab.csv", lambda r: r.__setitem__(slice(None), [x for x in r if x["arm"] != "CLP_s44"])), status(q)), "missing score file": lambda q: (q / "ab.csv").unlink(),
               "missing prompt": lambda q: (edit(q / E / "NPC_s43/per_clip.csv", lambda r: r.pop()), status(q)),
               "repeated prompt": lambda q: (edit(q / E / "NPC_s43/per_clip.csv", first("prompt_id", "x_dev_005")), status(q)),
               "other generation seed": lambda q: (edit(q / E / "NPC_s43/manifest.csv", first("seed", 77)), status(q)),
               "EMA weights": lambda q: (edit(q / E / "NM3_s42/manifest.csv", every("checkpoint_spec", "p3e:P3E_NM3_s42_S5:ema_u200")), status(q)),
               "another arm's weights": lambda q: (edit(q / E / "NM3_s42/manifest.csv", every("checkpoint_spec", "p3e:P3E_NPC_s42_S5:raw_u200")), status(q)),
               "same weights twice": lambda q: (edit(q / E / "NM3_s42/manifest.csv", every("checkpoint_sha256", "cNM3_s43")), status(q)),
               "Audiobox on another file": lambda q: edit(q / "ab.csv", first("sha256", "0")), "Audiobox row missing": lambda q: edit(q / "ab.csv", lambda r: r.pop()),
               "Audiobox row twice": lambda q: edit(q / "ab.csv", lambda r: r.append(dict(r[0])))}
        for n, f in bad.items():
            q = Path(t) / "bad"; shutil.copytree(good, q); (q / "f3_result.json").unlink(); f(q)
            assert run(q) == (2, None), n
            shutil.rmtree(q)
        # a run ended by a stop rule: only accepted when it is named and really absent; its arm is dropped
        q = Path(t) / "stop"; shutil.copytree(good, q); (q / "f3_result.json").unlink()
        assert run(q, "--stopped", "CLP_s44") == (2, None) and run(q, "--stopped", "R0_s42") == (2, None)
        bad["missing arm"](q)
        rc, r = run(q, "--stopped", "CLP_s44")
        assert rc == 0 and r["primary"]["arms_used"] == ["NM3", "NPC"] and r["stopped_runs"] == ["CLP_s44"] and r["primary"]["label"] == "PREDICTS"
        assert r["descriptive"]["drift_sd_by_run"]["CLP_s44"] == [None] * 8 and None not in r["descriptive"]["drift_sd_by_run"]["CLP_s43"]
        # clips without a finite value: the prompt is left out of every arm, up to 10 prompts
        for n, cell, want in ((1, "", "PREDICTS"), (10, "nan", "PREDICTS"), (11, "", "NO_RESULT")):
            q = Path(t) / f"silent{n}"; shutil.copytree(good, q); (q / "f3_result.json").unlink()
            edit(q / E / "NM3_s42/per_clip.csv", lambda rows: [x.update(centroid_hz=cell) for x in rows[5:5 + n]]); status(q)
            rc, r = run(q)
            assert rc == 0 and r["primary"]["label"] == want and r["prompts_left_out"] == list(range(5, 5 + n))


if __name__ == "__main__":
    bad = 0
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            try:
                f(); print("PASS", n)
            except Exception:
                bad += 1; print("FAIL", n); traceback.print_exc()
    raise SystemExit(bool(bad))
