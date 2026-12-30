"""Tests for S6 with made-up data only.   python test_s6.py"""
import contextlib
import copy
import csv
import hashlib
import io
import json
import re
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np

import s6_analyze as S
import s6_power as P

HERE = Path(__file__).resolve().parent
RULES = (HERE / "S6_MORE_SEEDS_PREREG.md").read_text(encoding="utf-8")
IDS = [f"x_dev_{i:03d}" for i in range(100)]
S.N_FAD = 30                                                                                 # speed only; the rules fix 1000
assert S.N_BOOT == 4000
CK42 = S.CHECKPOINT[42]
GOOD = {"m3": .8, "clap": -.07, "kl_passt": .4, "centroid_hz": -1000.}
SD = {"m3": .5, "clap": .05, "kl_passt": .3, "centroid_hz": 300.}
RNG = np.random.default_rng(0)
REF = RNG.normal(size=(100, *S.FRAMES)).astype(np.float32)
NOISE = RNG.normal(size=(100, *S.FRAMES)).astype(np.float32)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def frames(shift):
    return (NOISE + np.float32(shift)).astype(np.float32)


def fad(f):
    return float(S.fad_draws(f, REF, [np.arange(100)])[0])


def rows(model, effect, seed, cfg=1.0, lost=()):
    r = np.random.default_rng(seed)
    base = {m: np.random.default_rng(7).normal(size=100) * SD[m] for m in S.PER_CLIP}
    out = []
    for i, p in enumerate(IDS):
        v = {m: base[m][i] + effect.get(m, 0.) + r.normal() * SD[m] * .3 for m in S.PER_CLIP}
        out.append({"prompt_id": p, "k": 0, "model": model, "cfg_scale": cfg, "steps": 50, **v, **({"m3": ""} if i in lost else {})})
    return out[::-1]                                                              # the order in the file must not matter


def write_csv(p, rr):
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rr[0]))
        w.writeheader()
        w.writerows(rr)


def status(item, files, **more):
    (item / "STATUS.json").write_text(json.dumps({
        "state": "PASS", "mock_rm": False, "limited": None, "failed": [], "gpu": "NVIDIA GeForce RTX 5090", "code_sha256": "c",
        "outputs": {f"ext/{item.name}/{f}": digest(item / f) for f in files}, **more}), encoding="utf-8")


def make_run(root, name, seed, effect=GOOD, shift=.6, overrides=None, lost=(), registered=True, noise=None):
    item, spec = root / "ext" / name, f"ext:{name}:r200"
    d = item / "run/evd"
    d.mkdir(parents=True)
    write_csv(d / "per_clip.csv", rows(spec, effect, noise or seed, lost=lost))
    f = frames(shift)
    (d / "set_metrics.json").write_text(json.dumps({f"{spec}|cfg1|s50": {"fad": fad(f)}}))
    np.savez(d / "_features.npz", keys=np.array([f"{spec}|cfg1|s50|{p}|k0" for p in IDS]), vggish=f)
    files = ["run/evd/per_clip.csv", "run/evd/set_metrics.json"] + ["run/evd/_features.npz"] * registered
    status(item, files, counts={"rounds": 200, "optimizer_steps": 200}, result={
        "method": "diffusion_nft", "overrides": {"seed": seed} if overrides is None else overrides, "formal_train_fingerprint": "f",
        "train_fingerprint": f"t{seed}", "evd": {"spec": spec, "round": 200, "checkpoint_sha256": S.CHECKPOINT.get(seed, "new"), "gpu": "NVIDIA GeForce RTX 5090",
                "mock_rm": False}})
    if seed in S.NEW:
        put(root, name, history=1, state="RUNNING")


def make_base(root, effect=GOOD, shift=.5):
    item = root / "ext" / S.BASE_ITEM
    item.mkdir(parents=True)
    junk = {m: 1e3 for m in S.PER_CLIP}                                                       # must never be read
    write_csv(item / "per_clip.csv", rows("base", {}, 1) + rows("base", junk, 1, 7.0) + rows("nft_u200", effect, 42)
              + rows("nft_u200", junk, 42, 7.0) + rows("ddpo_u200", junk, 3))
    arms = {("base", 1): frames(0), ("base", 7): frames(9), ("nft_u200", 1): frames(shift), ("nft_u200", 7): frames(9)}
    np.savez(item / "embeddings.npz", keys=np.array([f"{m}|cfg{c}|s50|{p}|k0" for m, c in arms for p in IDS]),
             vggish_frames=np.concatenate(list(arms.values())))
    (item / "set_metrics.json").write_text(json.dumps({f"main|{m}|cfg{c}|s50": {"fad": fad(f)} for (m, c), f in arms.items()}))
    write_csv(item / "manifest.csv", [{"model": "base", "checkpoint_sha256": ""}, {"model": "nft_u200", "checkpoint_sha256": CK42}])
    status(item, ["per_clip.csv", "set_metrics.json", "embeddings.npz", "manifest.csv"])


def world(root, old=GOOD, new=(GOOD,) * 3, shifts=(.6,) * 3, lost=(), sensitivity=True, skip=()):
    make_base(root, old)
    for s in (43, 44):
        make_run(root, S.ITEM.format(s), s, old, .5)
    for s, e, x in zip(S.NEW, new, shifts):
        if s not in skip:
            make_run(root, S.ITEM.format(s), s, e, x, lost=lost if s == 45 else ())
    if sensitivity:
        make_run(root, S.SAME_CARD_42, 42, old, .55, overrides={}, registered=False, noise=99)
    ref = root / "ref"
    ref.mkdir()
    np.savez(ref / "reference.npz", vggish=REF[::-1])
    (ref / "reference.json").write_text(json.dumps({"ids": IDS[::-1]}))
    S.REFERENCE_SHA = digest(ref / "reference.npz")
    return root


@contextlib.contextmanager
def tmp(**k):
    with tempfile.TemporaryDirectory(prefix="s6_test_") as d:
        yield world(Path(d) / "root", **k)


def run(root, *stopped, name="out.json", repeat=()):
    out, text = root / name, io.StringIO()
    with contextlib.redirect_stdout(text):
        code = S.main([str(root), str(root / "ref"), str(out)] + (["--stopped", *stopped] if stopped else [])
                      + (["--repeat", *repeat] if repeat else []))
    text = text.getvalue()
    for s in (text, out.read_text() if out.exists() and code != 2 else ""):
        assert "s6_test_" not in s and not re.search(r"[A-Za-z]:[\\/]", s), s                      # no absolute path anywhere
    return code, json.loads(out.read_text()) if code != 2 else None, text


def labels(out):
    return {m: (r["label"], r.get("new_seeds")) for m, r in out["metrics"].items()}


def near(a, b, tol):
    return np.allclose(a, b, rtol=0, atol=tol)


def test_interval_reproduces_the_published_one():
    d = [.3119, 1.2058, 1.0864]
    S.T[2] = 4.302653
    try:
        for se, ci in ((0, (-.3375, 2.0735)), (.12743, (-.3631, 2.0991))):
            mean, half = S.interval(d, [se] * 3)
            assert near([mean - half, mean + half], ci, 4e-4)
    finally:
        del S.T[2]


def test_rules_and_script_have_the_same_labels_and_sentences():
    assert re.findall(r"^\| ([A-Z_]{6,}) \|", RULES, re.M) == list(S.LABELS) == list(S.SENTENCE)
    for k, s in S.SENTENCE.items():
        assert f'- {k}: "{s}"' in RULES, k
    code = (HERE / "s6_analyze.py").read_text(encoding="utf-8")
    assert set(re.findall(r'(?:"label": |return |else |new_seeds": )"([A-Z_]{6,})"', code)) <= set(S.LABELS)
    assert all(x in RULES for x in S.NAME.values()) and set(S.NAME) == set(S.SIGN)
    assert "no effect" not in " ".join(S.SENTENCE.values()).lower()
    assert len(RULES.splitlines()) <= 200
    for x in (*S.T.values(), S.Z):
        assert str(x) in RULES


def test_power_table_in_the_rules():
    p = json.loads((HERE / "s6_power.json").read_text(encoding="utf-8"))["metrics"]
    names = {"M3": "m3", "CLAP": "clap", "KL-PaSST": "kl_passt", "FAD": "fad", "Centroid": "centroid_hz"}
    for line in re.findall(r"^\| (?:M3|CLAP|KL-PaSST|FAD|Centroid) \|.*$", RULES, re.M):
        c = [x.strip() for x in line.strip("|").split("|")]
        r = p[names.pop(c[0])]
        get = [lambda w, n=n: r[w][f"{n}_seeds"]["CONFIRMED"] for n in (6, 5, 4)] + [
            lambda w: r[w]["REPLICATED_IN_NEW_SEEDS"], lambda w: r[w]["CONFIRMED_given_old"],
            lambda w: r[w]["REPLICATED_given_old"]]
        assert len(c) == len(get) + 1
        for cell, g in zip(c[1:], get):
            for x, w in zip(cell.split(" / "), ("full", "half", "zero")):
                assert abs(float(x) - 100 * g(w)) <= (.0501 if "." in x else .501), (c[0], cell, w, g(w))
        for n in (4, 5, 6):
            assert .0155 <= r["zero"][f"{n}_seeds"]["REVERSED"] <= .0205
    assert not names


def test_two_new_seeds_rate_in_the_rules():
    p = json.loads((HERE / "s6_power.json").read_text(encoding="utf-8"))["metrics"]
    text = " ".join(RULES.split())
    for name, m in (("M3", "m3"), ("CLAP", "clap"), ("KL-PaSST", "kl_passt"), ("FAD", "fad"), ("centroid", "centroid_hz")):
        z = p[m]["zero"]
        a, b = z["REPLICATED_with_2_new_seeds"], z["REPLICATED_with_2_new_seeds_given_old"]
        assert f"{name} {100 * a:.1f} % ({100 * b:.0f} %)" in text, name
        assert z["REPLICATED_IN_NEW_SEEDS"] < .125 and a < .25


def test_any_of_five_in_the_rules():
    p = json.loads((HERE / "s6_power.json").read_text(encoding="utf-8"))["at_least_one_false_label_of_five_if_independent"]
    text = " ".join(RULES.split())
    assert (f"CONFIRMED would appear in about {100 * p['CONFIRMED_6_fresh_seeds']:.0f} % of experiments with six fresh seeds and in about "
            f"{100 * p['CONFIRMED_6_seeds_given_old']:.0f} % with the old seeds fixed") in text
    assert (f"REPLICATED_IN_NEW_SEEDS with three new seeds in about {100 * p['REPLICATED_3_new_seeds']:.0f} % and "
            f"{100 * p['REPLICATED_3_new_seeds_given_old']:.0f} %") in text


def test_conditioning_on_the_old_seeds():
    """The formula against brute force: simulate old and new seeds together and keep the worlds with a mean of the old near the known one."""
    P.N, keep = 400_000, P.N
    e, rng = {"mean": 1., "sd": 1., "se": .8, "old": [1.5, 1., .8]}, np.random.default_rng(5)
    x = P.draw(0., e, 6, rng)
    x = x[abs(x[:, :3].mean(1) - np.mean(e["old"])) < .03][:, 3:]
    y = P.draw_given_old(0., e, 3, rng)
    P.N = keep
    assert len(x) > 5000 and near(x.mean(), y.mean(), .03) and near(np.cov(x.T), np.cov(y.T), .06)


def test_simulated_false_label_rate():
    P.N, keep = 20_000, P.N
    e, rng = {"mean": 1., "sd": 1., "se": .3}, np.random.default_rng(1)
    for n in (5, 6):
        up, down = P.confirmed(P.draw(0., e, n, rng), e["se"])
        assert up.mean() < .03 and down.mean() < .03
    P.N = keep


def test_fad_is_the_textbook_formula():
    from scipy.linalg import sqrtm
    a, b = frames(.3).reshape(-1, 128).astype(float), REF.reshape(-1, 128).astype(float)
    c1, c2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    want = ((a.mean(0) - b.mean(0)) ** 2).sum() + np.trace(c1 + c2 - 2 * np.real(sqrtm(c1 @ c2)))
    assert near(fad(frames(.3)), want, 1e-6)
    p = np.random.default_rng(3).integers(100, size=100)
    assert near(S.fad_draws(frames(.3), REF, [p])[0], S.fad_draws(frames(.3)[p], REF[p], [np.arange(100)])[0], 1e-8)


def test_confirmed_and_replicated():
    with tmp() as root:
        code, out, text = run(root)
        assert code == 0 and set(labels(out).values()) == {("CONFIRMED", "REPLICATED_IN_NEW_SEEDS")}, text
        r = out["metrics"]["m3"]
        assert r["df"] == 5 and list(r["seeds"]) == ["42", "43", "44", "45", "46", "47"] and near(r["mean"], .8, .1)
        x = out["sensitivity_same_card_seed_42"]
        assert "label" not in json.dumps(x) and not any(w in json.dumps(x) for w in S.LABELS)
        assert x["metrics"]["m3"]["seeds"]["42"] != r["seeds"]["42"] and x["metrics"]["m3"]["seeds"]["43"] == r["seeds"]["43"]
        assert out["sha256"]["rules"] == digest(HERE / "S6_MORE_SEEDS_PREREG.md") and out["decided_after_results_of_seeds_42_to_44"]
        for m, r in out["metrics"].items():                                       # both readings and every number are printed
            assert all(s in text for s in r["sentences"]) and f"{r['mean']:+.4g}" in text and len(r["sentences"]) == 2
        before = (root / "out.json").read_bytes()
        assert run(root)[0] == 2 and (root / "out.json").read_bytes() == before                       # written once


def test_reversed_and_not_shown():
    bad = {m: -v for m, v in GOOD.items()}
    with tmp(old=bad, new=(bad,) * 3) as root:
        code, out, _ = run(root)
        got = labels(out)
        assert code == 0 and all(got[m] == ("REVERSED", "NOT_REPLICATED_IN_NEW_SEEDS") for m in S.PER_CLIP), got
    with tmp(new=(bad, GOOD, bad)) as root:
        code, out, _ = run(root)
        got = labels(out)
        assert code == 0 and all(got[m] == ("NOT_SHOWN", "NOT_REPLICATED_IN_NEW_SEEDS") for m in S.PER_CLIP), got
        assert "do not settle the direction" in out["metrics"]["m3"]["sentences"][0]
        assert "Of the 3 finished new seeds (of 3 planned), 1 moved" in out["metrics"]["m3"]["sentences"][1]


def test_fad_down_is_reversed():
    seeds = {s: (-1 - .1 * i, [-1.3, -.7]) for i, s in enumerate(S.OLD + S.NEW)}
    assert S.decide("fad", seeds)["label"] == "REVERSED" and S.decide("clap", seeds)["label"] == "CONFIRMED"
    assert S.hit(.5, (-.1, 1.1), 1) is False and S.hit(-.5, (-1, -.1), 1) is False and S.hit(-.5, (-1, -.1), -1) is True


def test_stopped_runs():
    n = [S.ITEM.format(s) for s in S.NEW]
    with tmp(skip=(46,)) as root:
        guard_stop(root, n[1])
        code, out, _ = run(root, n[1])
        assert code == 0 and out["metrics"]["m3"]["df"] == 4 and out["stopped"] == [n[1]]
        assert out["metrics"]["m3"]["new_seeds"] == "REPLICATED_IN_NEW_SEEDS"
        assert "Each of the 2 finished new seeds (of 3 planned)" in out["metrics"]["m3"]["sentences"][1]
    with tmp(skip=(45, 47)) as root:
        guard_stop(root, n[0])
        guard_stop(root, n[2])
        code, out, _ = run(root, n[0], n[2])
        assert code == 0 and out["metrics"]["m3"]["df"] == 3
        assert {b for _, b in labels(out).values()} == {"NO_REPLICATION_READING"}
    with tmp(skip=S.NEW) as root:
        for x in n:
            guard_stop(root, x)
        code, out, text = run(root, *n)
        assert out["stopped_sentence"] == S.STOPPED and S.STOPPED in text
        assert code == 1 and set(labels(out).values()) == {("NO_RESULT", None)} and "interval" not in json.dumps(out["metrics"])


def put(root, name, history=0, **st):
    d = root / "ext" / name
    d.mkdir(parents=True, exist_ok=True)
    f = d / f"status_history/STATUS_20270101T00000{history}_{st['state']}.json" if history else d / "STATUS.json"
    f.parent.mkdir(exist_ok=True)
    f.write_text(json.dumps(st))


SERVER = "/".join(("", "srv", "someone", "x.pt"))                                                    # a made-up private folder
GUARD = {"state": "FAIL", "force_required": True, "retry_allowed": False, "failed": ["error"], "ended": "2027-01-01T00:00:00+0000",
         "error": "NonRetryableError: collapse: every clip silent for 3 consecutive rounds (round 9)"}
FAULT = {**GUARD, "error": f"NonRetryableError: {SERVER} belongs to a different resolved config (train fingerprint a != b)"}
ODD = {**GUARD, "error": "NonRetryableError: something nobody listed"}
TECHNICAL = {"state": "FAIL", "force_required": False, "retry_allowed": True, "error": "RuntimeError: out of memory"}
SCORER = {**TECHNICAL, "error": "RuntimeError: M3 scoring server error: FloatingPointError: team_m3_robust_rm produced NaN/Inf scores: [nan]"}
RESTART = {"state": "FAIL", "force_required": False, "retry_allowed": False,
           "error": f"SystemExit: diffusion_nft: previous FAIL needs diagnosis ({GUARD['error']}); then rerun with --force-retry"}


def guard_stop(root, name, st=GUARD):
    """The item's record and the trainer's own record, as the runner writes them."""
    put(root, name, **st)
    put(root, name + "/run", **st)


def judged(root, name, want, error=GUARD["error"]):
    """classify, and what the two options do with it: name is the original of an accepted _r2."""
    ext, r = root / "ext", name + "_r2"
    assert S.classify(ext / name)[0] == want, (S.classify(ext / name), want)
    code, out, text = run(root, repeat=[r])
    if want in (S.SETUP, S.TECHNICAL):
        assert code == 0 and out["not_read"][name]["class"] == want and out["replaced_by_technical_repeat"] == {name: r}, text
        assert f"not read: {name} | {want} | state {out['not_read'][name]['state']}" in text and out["stopped_sentence"] is None
        (root / "out.json").unlink()
    else:
        refused((code, out, text), root, "repeat of " + want)
        assert f"{name} must not be repeated: its records say {want}" in text
    (ext / r).rename(ext.parent / "aside")
    code, stopped, text = run(root, name)
    if want == S.STOP:
        assert code == 0 and stopped["not_read"] == {name: {"class": want, "state": "FAIL", "error": error}}, text
        assert stopped["stopped_sentence"] == S.STOPPED and S.STOPPED in text and f'"{S.STOPPED}"' in RULES
        (root / "out.json").unlink()
    else:
        refused((code, stopped, text), root, "stopped although " + want)
        assert f"{name} is named as stopped, but its records say {want}, not {S.STOP}" in text
    (ext.parent / "aside").rename(ext / r)
    return stopped or out


def test_three_classes():
    a = S.ITEM.format(45)
    with tmp(skip=(45,), sensitivity=False) as root:
        d = root / "ext" / a
        make_run(root, a + "_r2", 45)

        def case(want, st=None, trainer=None, old=(), error=GUARD["error"]):
            shutil.rmtree(d, ignore_errors=True)
            if st is not None:
                put(root, a, **st)
            for k, h in enumerate(old):
                put(root, a, history=k + 1, **h)
            if trainer is not None:
                put(root, a + "/run", **trainer)
            return judged(root, a, want, error)

        running, finished = {"state": "RUNNING"}, {"state": "PASS"}
        out = case(S.STOP, GUARD, GUARD, [running])
        r = out["runs"][a]
        assert r["ended"] == GUARD["ended"] and r["files_in_status_history"] == 1 and re.match(r"20\d\d-.*\+00:00$", out["analysis_time_utc"])
        case(S.STOP, RESTART, GUARD, [running, GUARD, running])                              # trap 1: started again without force
        out = case(S.SETUP, FAULT, FAULT, [running])                                               # trap 2: the mark, but a set-up fault
        assert out["not_read"][a]["error"] == "NonRetryableError: PATH belongs to a different resolved config (train fingerprint a != b)"
        case(S.SETUP, FAULT, None, [running])                                                             # before the trainer was started
        assert case(S.TECHNICAL)["not_read"][a] == {"class": S.TECHNICAL, "state": "no folder", "error": None}
        assert case(S.TECHNICAL, running, running)["not_read"][a]["state"] == "RUNNING"                          # killed from outside
        assert case(S.TECHNICAL, TECHNICAL, TECHNICAL, [running])["not_read"][a]["error"] == TECHNICAL["error"]
        case(S.TECHNICAL, {**TECHNICAL, "train_status": "PASS"}, finished, [running])                    # only the evaluation broke
        nan = {**SCORER, "error": "RuntimeError: M3 scoring server error: ValueError: audio contains NaN/Inf"}
        for x in (SCORER, nan):                                                      # the scorer's own errors come without the mark
            case(S.STOP, x, x, [running], x["error"])
        for x in ("died", "timed out", "protocol", "unusable", "failed to start"):
            x = {**TECHNICAL, "error": f"RuntimeError: M3 scoring server {x}"}
            shutil.rmtree(d)
            guard_stop(root, a, x)
            assert S.classify(d)[0] == S.TECHNICAL
        case(S.TECHNICAL, x, x, [running])
        case(S.UNKNOWN, SCORER, finished, [running])                                              # the same score in the evaluation
        case(S.UNKNOWN, {**TECHNICAL, "error": "RuntimeError: EVD per_clip.csv has 99 rows"}, finished, [running])
        case(S.TECHNICAL, {**TECHNICAL, "error": "EvalError: extractor 'clap' failed"}, finished, [running])
        case(S.UNKNOWN, ODD, ODD, [running])
        case(S.UNKNOWN, GUARD, None, [running])                                                # a guard text, no record of the trainer
        case(S.UNKNOWN, GUARD, finished, [running])                                                      # the same from the evaluation
        case(S.UNKNOWN, FAULT, ODD)
        case(S.UNKNOWN, TECHNICAL, None, [ODD])                                                          # the mark only in the history
        case(S.UNKNOWN, {"state": "FAIL", "failed": ["counts"]}, finished)                                       # neither true nor false
        case(S.UNKNOWN, {**GUARD, "force_required": "true"}, None)
        case(S.UNKNOWN, {"state": "REVIEW"})
        case(S.UNKNOWN, running, None, [finished])                                                              # was accepted once
        for x in (SCORER, nan, {**TECHNICAL, "error": GUARD["error"]}):                     # a stop, started again, then a harmless end
            for end in (running, TECHNICAL):
                case(S.UNKNOWN, end, end, [running, x, running])
            case(S.UNKNOWN, FAULT, FAULT, [running, x])
            case(S.UNKNOWN, x, running)
        case(S.TECHNICAL, running, running, [running])
        put(root, a + "/run", history=1, **SCORER)           # killed before the item's own record was written, started again, killed again
        judged(root, a, S.UNKNOWN)
        for f in S.SCORES:                                                                      # ended after the scores were written
            for st in (running, TECHNICAL, FAULT, GUARD):
                shutil.rmtree(d)
                guard_stop(root, a, st)
                (d / f).parent.mkdir()
                (d / f).write_text("x")
                assert S.classify(d)[0] == S.UNKNOWN
            judged(root, a, S.UNKNOWN)
        shutil.rmtree(d)
        d.mkdir()
        judged(root, a, S.UNKNOWN)                                                                       # a folder without any record


def test_every_listed_text():
    """One made-up record per text; the lists of the rules are those of the script."""
    kinds = {S.STOP: S.GUARD_TEXTS, S.SETUP: S.SETUP_TEXTS}
    for want, texts in {**kinds, "GUARD STOP reported by the scorer": S.SCORER_TEXTS, "UNKNOWN in the evaluation": S.EVALUATION_TEXTS}.items():
        block = RULES[RULES.index(f"**{want}"):]
        listed = re.findall(r'^  - "([^"]+)"', block[:block.index("\n- **")], re.M)
        assert listed == [t.strip() for t in texts], (want, listed)
    with tempfile.TemporaryDirectory(prefix="s6_test_") as d:
        for want, texts in kinds.items():
            for k, t in enumerate(texts):
                name = f"{want[:3]}{k}"
                for n in ("7", "163"):
                    guard_stop(Path(d), name, {**GUARD, "error": f"NonRetryableError: {t.replace('N:', n + ':').replace('...', '[1.0, nan]')} 3"})
                    assert S.classify(Path(d) / "ext" / name)[0] == want, t
                guard_stop(Path(d), name, {**TECHNICAL, "error": f"RuntimeError: x: {t.replace('N:', '5:')}"})
                assert S.classify(Path(d) / "ext" / name)[0] == (S.UNKNOWN if want == S.STOP else S.TECHNICAL), t


def test_a_pass_after_any_failure_is_refused():
    a = S.ITEM.format(46)
    with tmp(sensitivity=False) as root:
        code, out, text = run(root)
        assert code == 0 and out["runs"][a]["files_in_status_history"] == 1 and f"{a} 1" in text and "one is normal" in text
        assert out["stopped_sentence"] is None and S.STOPPED not in text and out["not_read"] == {}
        (root / "out.json").unlink()
        for st in (TECHNICAL, FAULT, GUARD, {"state": "FAIL"}):
            put(root, a, history=2, **st)
            code, _, text = run(root)
            refused((code, _, text), root, "a failure before the PASS")
            assert "its status_history holds a FAIL record" in text


def test_a_resumed_pass_is_refused():
    a, b = (S.ITEM.format(s) for s in (45, 46))
    with tmp(skip=(45,), sensitivity=False) as root:
        make_run(root, a + "_r2", 45)
        put(root, a, state="RUNNING")
        for n in (a + "_r2", b):
            put(root, n, history=2, state="RUNNING")                                        # killed, then resumed in place to a PASS
            r = run(root, repeat=[a + "_r2"])
            refused(r, root, "resumed")
            assert f"{n} was accepted, but its status_history holds 2 files" in r[2]
            old = root / "ext" / n / "status_history"
            old.rename(root / "aside")
            r = run(root, repeat=[a + "_r2"])
            refused(r, root, "no history")
            assert f"{n} was accepted, but its status_history holds 0 files" in r[2]
            (root / "aside").rename(old)
            next(old.glob("*2_RUNNING.json")).unlink()
        assert run(root, repeat=[a + "_r2"])[0] == 0


def test_technical_repeat():
    a, b, c = (S.ITEM.format(s) for s in S.NEW)
    with tmp(skip=(45,)) as root:
        put(root, a, **TECHNICAL)
        make_run(root, a + "_r2", 45, {**GOOD, "m3": 2.})
        code, out, text = run(root, repeat=[a + "_r2"])
        m3 = out["metrics"]["m3"]
        assert code == 0 and out["replaced_by_technical_repeat"] == {a: a + "_r2"} and a + "_r2" in text and out["stopped"] == []
        assert m3["df"] == 5 and near(m3["seeds"]["45"]["delta"], 2, .1) and m3["new_seeds"] == "REPLICATED_IN_NEW_SEEDS"
        (root / "out.json").unlink()
        for k, (stop, rep) in {"accepted repeat not named": ((), ()), "original stopped, repeat accepted": ((a,), ()),
                               "in both lists": ((a,), (a + "_r2",)), "repeat in both lists": ((a + "_r2",), (a + "_r2",)),
                               "accepted repeat as stopped": ((a + "_r2",), ()), "original name": ((), (a,)),
                               "third": ((), (a + "_r3",)), "old seed": ((), (S.ITEM.format(43) + "_r2",)),
                               "twice": ((), (a + "_r2", a + "_r2")), "not there": ((), (a + "_r2", b + "_r2"))}.items():
            refused(run(root, *stop, repeat=rep), root, k)
        make_run(root, b + "_r2", 46)
        refused(run(root, repeat=[a + "_r2", b + "_r2"]), root, "the original has a PASS")
        refused(run(root, repeat=[a + "_r2"]), root, "two accepted runs of one seed")
        shutil.rmtree(root / "ext" / (b + "_r2"))
        shutil.rmtree(root / "ext" / (a + "_r2") / "run/evd")
        p = root / "ext" / (a + "_r2") / "STATUS.json"                                              # now the guards stop the repeat
        p.write_text(json.dumps(TECHNICAL))
        refused(run(root, a + "_r2"), root, "a technical failure of the repeat")
        p.write_text(json.dumps(GUARD))
        refused(run(root, a + "_r2"), root, "no record of the trainer")
        guard_stop(root, a + "_r2")
        code, out, _ = run(root, a + "_r2")
        assert {k: v["class"] for k, v in out["not_read"].items()} == {a: S.TECHNICAL, a + "_r2": S.STOP}
        assert code == 0 and out["stopped"] == [a + "_r2"] and out["metrics"]["m3"]["df"] == 4
        (root / "out.json").unlink()
        refused(run(root, repeat=[a + "_r2"]), root, "a repeat without PASS")
        guard_stop(root, a)
        refused(run(root, a + "_r2"), root, "a guard stop that was repeated and stopped again")
        put(root, a, **ODD)
        put(root, a + "/run", **ODD)
        refused(run(root, a + "_r2"), root, "an unknown case that was repeated and stopped")


def test_lost_prompts():
    with tmp(lost=range(10)) as root:
        code, out, _ = run(root)
        assert code == 0 and out["prompts_left_out"] == IDS[:10] and out["clips_without_value"] == {"45": 10}
    with tmp(lost=range(11)) as root:
        code, out, _ = run(root)
        assert code == 1 and set(labels(out).values()) == {("NO_RESULT", None)}


def test_sensitivity_cannot_touch_the_result():
    with tmp() as root:
        ok = run(root)[1]
        shutil.rmtree(root / "ext" / S.SAME_CARD_42)
        code, out, _ = run(root, name="b.json")
        assert code == 0 and out["metrics"] == ok["metrics"] and "not_available" in out["sensitivity_same_card_seed_42"]
        make_run(root, S.SAME_CARD_42, 42, overrides={}, registered=False, lost=range(5))
        out = run(root, name="c.json")[1]
        assert out["metrics"] == ok["metrics"] and len(out["sensitivity_same_card_seed_42"]["prompts_left_out"]) == 5


def test_refusals():
    s43, s45, s46 = (S.ITEM.format(s) for s in (43, 45, 46))
    evd = lambda root, n, f: root / "ext" / n / "run/evd" / f                                                          # noqa: E731

    def st(root, name, change):
        p = root / "ext" / name / "STATUS.json"
        d = json.loads(p.read_text())
        change(d)
        p.write_text(json.dumps(d))

    def sign(root, name, f):
        st(root, name, lambda d: d["outputs"].update({f"ext/{name}/run/evd/{f}": digest(evd(root, name, f))}))

    def rewrite(root, name, change):                                             # changed and registered again
        p = evd(root, name, "per_clip.csv")
        rr = S.table(p)
        change(rr)
        write_csv(p, rr)
        sign(root, name, "per_clip.csv")

    def wrong_fad(root):
        p = evd(root, s45, "set_metrics.json")
        d = json.loads(p.read_text())
        next(iter(d.values()))["fad"] += .01
        p.write_text(json.dumps(d))
        sign(root, s45, "set_metrics.json")

    def u600(root):                                                              # the forbidden item is there, the right one is not
        (root / "ext" / s45).rename(root / "ext/P2_Q4_high_weak_s45_u600")

    def manifest(root):
        item = root / "ext" / S.BASE_ITEM
        write_csv(item / "manifest.csv", [{"model": "nft_u200", "checkpoint_sha256": "other"}])
        st(root, S.BASE_ITEM, lambda d: d["outputs"].update({f"ext/{S.BASE_ITEM}/manifest.csv": digest(item / "manifest.csv")}))

    def reference(root):
        np.savez(root / "ref/reference.npz", vggish=REF + 1)

    cases = {
        "missing": lambda r: shutil.rmtree(r / "ext" / s46), "u600": u600,
        "failed": lambda r: st(r, s45, lambda d: d.update(state="FAILED")),
        "limited": lambda r: st(r, s45, lambda d: d.update(limited=5)),
        "card": lambda r: st(r, s45, lambda d: d.update(gpu="other card")),
        "eval card": lambda r: st(r, s45, lambda d: d["result"]["evd"].update(gpu="other card")),
        "seed": lambda r: st(r, s45, lambda d: d["result"].update(overrides={"seed": 46})),
        "extra override": lambda r: st(r, s45, lambda d: d["result"]["overrides"].update(lr=1)),
        "recipe": lambda r: st(r, s45, lambda d: d["result"].update(formal_train_fingerprint="g")),
        "round": lambda r: st(r, s45, lambda d: d["result"]["evd"].update(round=100)),
        "checkpoint": lambda r: st(r, s43, lambda d: d["result"]["evd"].update(checkpoint_sha256="x")),
        "checkpoint 42": manifest, "reference": reference, "fad": wrong_fad,
        "changed file": lambda r: evd(r, s45, "per_clip.csv").open("a").write("\n"),
        "unregistered": lambda r: st(r, s45, lambda d: d["outputs"].pop(f"ext/{s45}/run/evd/_features.npz")),
        "prompt": lambda r: rewrite(r, s45, lambda x: x[0].update(prompt_id="y_test_000")),
        "duplicate": lambda r: rewrite(r, s45, lambda x: x[0].update(prompt_id=x[1]["prompt_id"])),
        "too few": lambda r: rewrite(r, s45, lambda x: x.pop()),
        "second clip": lambda r: rewrite(r, s45, lambda x: x[0].update(k=1)),
    }
    with tmp(sensitivity=False) as root:
        locked = S.REFERENCE_SHA
        for name, spoil in cases.items():
            bad = root.parent / "bad"
            shutil.copytree(root, bad)
            spoil(bad)
            refused(run(bad), bad, name)
            shutil.rmtree(bad)
        assert S.REFERENCE_SHA == locked
        refused(run(root, s45), root, "stopped but accepted")
        refused(run(root, "P2_Q4_high_weak_s45_u600"), root, "unknown stopped name")
        refused(run(root, s43), root, "an old run named as stopped")
        assert run(root)[0] == 0                                                          # the unspoiled copy is still accepted


def refused(result, root, name):
    code, _, text = result
    assert code == 2 and text.startswith("REFUSED:") and not (root / "out.json").exists(), (name, text)
    assert not any(x in text for x in S.LABELS), (name, text)


def layout(root):
    text, before = io.StringIO(), sorted(root.rglob("*"))
    with contextlib.redirect_stdout(text):
        code = S.main([str(root), str(root / "ref"), "--layout-check"])
    text = text.getvalue()
    assert sorted(root.rglob("*")) == before and not any(x in text for x in S.LABELS)                       # nothing written, no label
    assert "s6_test_" not in text and "mean" not in text and "[" not in text, text                          # structure only
    return code, text


def test_layout_check():
    with tmp(skip=S.NEW, lost=()) as root:
        code, text = layout(root)
        assert code == 0 and text.endswith("LAYOUT_OK\n") and text.count("rows 100 | prompts matched to Base 100") == 5, text
        assert text.count("m3 100, clap 100, kl_passt 100, centroid_hz 100") == text.count("stored FAD reproduced: yes") == 5
        assert text.count("formal_train_fingerprint (compared) f\n") == 3 and "(not compared) t43\n" in text and "hash not required: run/evd/_features.npz" in text
        assert text.count("FAIL in status_history False") == 4 and text.count("STATUS.json state 'PASS'") == 4 and text.count("STATUS.json not there") == 6
        put(root, S.ITEM.format(45), state="REVIEW")
        assert f"{S.ITEM.format(45)}: STATUS.json state 'REVIEW'" in layout(root)[1]
        for f in (S.ITEM.format(43), S.SAME_CARD_42):
            p = root / "ext" / f / "STATUS.json"
            good = p.read_text()
            d = json.loads(good)
            d["result"]["evd"]["round"] = 100
            p.write_text(json.dumps(d))
            code, text = layout(root)
            assert code == 2 and "LAYOUT_OK" not in text and f"LAYOUT_FAILED: {f}: not evaluated at update 200" in text, text
            p.write_text(good)
        p = root / "ext" / S.ITEM.format(44) / "STATUS.json"
        p.write_text(p.read_text().replace('"formal_train_fingerprint": "f"', '"formal_train_fingerprint": "g"'))
        code, text = layout(root)
        assert code == 2 and "(compared) f\n" in text and "(compared) g\n" in text, text


def test_prompts_must_equal_those_of_base():
    a = {"ids": IDS, "values": {m: np.zeros(100) for m in S.PER_CLIP}, "frames": frames(0), "fad": fad(frames(0))}
    b = {**copy.copy(a), "ids": IDS[:-1] + ["z"]}
    try:
        S.differences({"base": a, 42: b}, REF)
    except S.Refused as e:
        assert "differ from those of Base" in str(e)
    else:
        raise AssertionError


def test_no_private_text():
    """All files of the package, this one included: the patterns are put together here so that they do not match themselves."""
    parts = [r"[A-Za-z]:[\\/]\w", r"\w@\w"] + ["".join(x) for x in (("/ho", "me"), ("/mn", "t"), ("[/\\\\]Us", "ers"), ("icc", "id"),
                                                                 ("ss", "h "), ("bache", "lor"), ("Desk", "top"))]
    word, files = re.compile("|".join(parts), re.I), [p for p in HERE.iterdir() if p.is_file()]
    assert Path(__file__).resolve() in files and word.search("/ho" + "me/x") and word.search("C" + ":/x")
    for p in files:
        assert not word.search(p.read_text(encoding="utf-8")), (p.name, word.search(p.read_text(encoding="utf-8")))


if __name__ == "__main__":
    t0, tests = time.time(), [(k, v) for k, v in list(globals().items()) if k.startswith("test_")]
    for k, f in tests:
        f()
        print("ok", k)
    print(f"{len(tests)} tests passed in {time.time() - t0:.0f} s")
