"""Tests of e3_analyze.py on synthetic folders (no real PC-arm data exists when these are written).  python -m pytest -q test_e3_analyze.py"""
import csv, json, shutil
import numpy as np, pytest
import e3_analyze as E

DIM = 24
PIDS = [f"e4_val_{i:03d}" for i in range(20)]
S4 = ["base", "raw_u75", "raw_u100"]
SETS = ["base"] + [f"{w}_u{u}" for w in ("raw", "ema") for u in (175, 200)]                 # real folders also hold 125 and 150


def fix_means(d, q):
    """store the finite means of the clip table as the evaluator does"""
    j, rows = json.loads((d / "p3_ckpt_eval.json").read_text()), list(csv.DictReader(open(d / q / "per_clip_p3.csv", newline="")))
    x = {c: [float(r[c]) for r in rows if r[c] not in ("", "nan", "inf")] for c in ("m3", "centroid_hz", "rolloff85_hz")}
    (j["base"] if q == "base" else j["sets"][q])["means"] = {c: sum(v) / len(v) if v else None for c, v in x.items()}
    (d / "p3_ckpt_eval.json").write_text(json.dumps(j))


def write_folder(ext, arm, s, stage, sets, shift, gpu):
    """shift: dict column -> mean shift of the last raw update (embedding shift = shift['emb'], a vector); earlier updates get a part of it, EMA 40 % of raw.
    The Base of the PC arm differs a little from the controls' Base (another card)."""
    d = ext / f"P3E_CK_{arm}_s{s}_{stage}"
    r = np.random.default_rng([s, sum(map(ord, arm)), len(stage)])
    r0 = np.random.default_rng(5)
    base = {"m3": r0.normal(0, 1, 20), "pc": r0.normal(4, 1, 20), "centroid_hz": r0.normal(2500, 500, 20), "rolloff85_hz": r0.normal(5000, 900, 20)}
    noise = {"m3": .2, "pc": .3, "centroid_hz": 90, "rolloff85_hz": 180}
    eb = np.random.default_rng(6).normal(0, 1, (20, DIM))
    if arm == "RPC":
        base = {c: x + np.random.default_rng([8, s]).normal(o, abs(o) / 4, 20) for (c, x), o in zip(base.items(), (.05, -.1, 45, 80))}
    ev = {"arm": arm, "split": "val", "gpu": gpu, "base": {"n": 20}, "sets": {}}
    for q in sets:
        (d / q / "formal").mkdir(parents=True)
        k = 0.0 if q == "base" else int(q.split("_u")[1]) / int(sets[-1].split("_u")[1]) * (.4 if q.startswith("ema") else 1)
        v = {c: base[c] + k * shift.get(c, 0) + (k > 0) * r.normal(0, noise[c], 20) for c in base}
        with open(d / q / "per_clip_p3.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["prompt_id", "seed", "silent", "m3", "pc", "centroid_hz", "rolloff85_hz"])
            for i, p in enumerate(PIDS):
                w.writerow([p, 1000 + i, 0] + [v[c][i] for c in ("m3", "pc", "centroid_hz", "rolloff85_hz")])
        model = "base" if q == "base" else f"{arm}_{q}"
        e = eb + k * shift.get("emb", np.zeros(DIM)) + (k > 0) * r.normal(0, .15, (20, DIM))
        np.savez(d / q / "formal/_features.npz", keys=np.array([f"{model}|cfg1|s50|{p}|k0" for p in PIDS]), vggish=np.repeat(e[:, None], 3, 1), clap_audio=e, passt_logits=e)
        if q != "base":
            wt, u = q.split("_u")
            ev["sets"][q] = {"n": 20, "model": model, "meta": {"round": int(u), "weights": wt, "sha256": f"{arm}{s}{q}{stage}"}}
    (d / "p3_ckpt_eval.json").write_text(json.dumps(ev))
    for q in sets:
        fix_means(d, q)
    (d / "STATUS.json").write_text(json.dumps({"state": "PASS", "type": E.TYPE[arm], "mock_rm": False, "limited": False, "failed": []}))
    (d / "resolved_config.yaml").write_text(f"# c\nseed: 7\next:\n  arm: {arm}\n  controller:\n    seed: 9\n  seed: {s}\n  source: ext\n  split: val\n  type: {E.TYPE[arm]}\nother:\n  arm: X\n")


@pytest.fixture(scope="session")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("w")
    here, ext = root / "here", root / "ext"
    here.mkdir(), (ext / "X06_bonpool").mkdir(parents=True)
    r = np.random.default_rng(1)
    gm, gc = np.eye(DIM)[0], np.eye(DIM)[1]
    m, c = r.normal(0, .6, (50, 32)), r.normal(4, 1.1, (50, 32))
    e = r.normal(0, 1, (50, 32, DIM)) + m[..., None] * gm + (c - 4)[..., None] * gc
    cen = 2500 + 228 * (c - 4) + r.normal(0, 300, (50, 32))
    keys = [f"base|cfg1|s50|p{p:02d}|k{k}" for p in range(50) for k in range(32)]
    np.savez(ext / "X06_bonpool/_features.npz", keys=np.array(keys), **{s: e.reshape(1600, DIM) for s in E.SPACES})
    with open(here / "e3_pool.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["prompt_id", "k", "m3", "pc", "centroid_hz", "rolloff85_hz"])
        [w.writerow([f"p{p:02d}", k, m[p, k], c[p, k], cen[p, k], 0]) for p in range(50) for k in range(32)]
    for s in E.SEEDS:
        write_folder(ext, "R0", s, "S5", SETS, {"m3": .19, "pc": .23, "centroid_hz": -169, "rolloff85_hz": -354, "emb": .5 * gm}, "A")
        write_folder(ext, "R3", s, "S5", SETS, {"m3": .10, "pc": .5, "centroid_hz": 0, "rolloff85_hz": 0, "emb": .3 * gc}, "A")
        write_folder(ext, "R0", s, "S4", S4, {"pc": .2, "centroid_hz": -140}, "A")
    pins = {str(p.relative_to(ext)).replace("\\", "/"): E.sha(p) for p in ext.glob("P3E_CK_*/*/**/*") if p.name in ("per_clip_p3.csv", "_features.npz")}
    (here / "e3_controls_sha256.json").write_text(json.dumps(pins))
    (here / "E3_PREREG.md").write_text("rules")
    return here, ext, gm, gc


@pytest.fixture
def run(world, tmp_path, monkeypatch):
    here, ext0, gm, gc = world
    ext = tmp_path / "ext"
    shutil.copytree(ext0, ext)
    monkeypatch.setattr(E, "HERE", here)
    for k, v in (("B", 400), ("NPERM", 300), ("SPLITS", 60)):                  # fewer resamples than the real script, for speed only
        monkeypatch.setattr(E, k, v)
    monkeypatch.setattr(E, "PIN", {"pool_csv": E.sha(here / "e3_pool.csv"), "pool_features": E.sha(ext / "X06_bonpool/_features.npz")})

    def arm(seeds=E.SEEDS, **shift):
        shift.setdefault("emb", .6 * gc)
        for s in seeds:
            write_folder(ext, "RPC", s, "S5", SETS, shift, "B")
            train_status(ext, None, f"P3E_RPC_s{s}_S5", "PASS", False)

    def go(*extra):
        out = tmp_path / "r.json"
        out.unlink(missing_ok=True)
        code = E.main(["--ext", str(ext), "--out", str(out), *extra])
        return code, (json.loads(out.read_text()) if out.exists() else None)
    return ext, arm, go


UP, HIGH = {"pc": .75, "centroid_hz": 150, "m3": 0.0, "rolloff85_hz": 300}, {"pc": .75}


@pytest.mark.parametrize("shift,label,gain", [
    (UP, "BRIGHTENS", True), ({"pc": .2, "centroid_hz": 200}, "BRIGHTENS", False), ({**HIGH, "centroid_hz": -200}, "DARKENS", True),
    ({**HIGH, "centroid_hz": 0}, "UNCLEAR", True), ({"pc": .2, "centroid_hz": 0}, "UNTESTABLE", False), ({"pc": .2, "centroid_hz": -200}, "UNTESTABLE", False)])
def test_every_primary_label(run, shift, label, gain):
    ext, arm, go = run
    arm(**shift)
    code, r = go()
    assert code == 0 and r["label"] == label and r["gain_condition"] is gain
    assert bool(r["notes"]) == (not gain and shift["centroid_hz"] != 0)
    if r["notes"]:
        assert r["notes"][0].startswith("BRIGHTENS without" if label == "BRIGHTENS" else "UNTESTABLE although")


def test_full_report_of_a_bright_arm(run, monkeypatch):
    ext, arm, go = run
    for k, v in (("B", 2000), ("NPERM", 1000), ("SPLITS", 200)):
        monkeypatch.setattr(E, k, v)
    arm(**UP)
    _, r = go()
    d = r["secondary_2_direction"]["vggish"]
    assert r["secondary_2_label"] == "SUPPORTED" and d["arm"]["p_PC"] > .8 and d["R0"]["p_M3"] > .8 and d["shift_reliability"] > .8
    assert 150 < r["secondary_1_size"]["pool_slope_hz_per_pc"] < 300 and r["secondary_1_size"]["label"] in ("IN_RANGE", "UNCLEAR")
    assert r["secondary_3_m3"]["d_m3_arm_below_R0"] and r["gpu"]["RPC_s42"] == "B" and "no finished" not in str(r["notes"])
    assert list(r["description_u100"]) == ["not_available"] and "RPC seed 42" in r["description_u100"]["not_available"]


def test_every_interval_equals_an_independent_calculation(run):
    """means and half widths recomputed here from the csv files, clip by clip"""
    ext, arm, go = run
    arm(**UP)
    _, r = go()

    def x(a, s, q, c):
        return np.array([float(w[c]) for w in sorted(csv.DictReader(open(ext / f"P3E_CK_{a}_s{s}_S5" / q / "per_clip_p3.csv", newline="")), key=lambda w: w["prompt_id"])])

    def check(v, c, a, minus=None, q="raw_u200"):
        X = np.array([x(a, s, q, c) - x(a, s, "base", c) - (x(minus, s, q, c) - x(minus, s, "base", c) if minus else 0) for s in (42, 43, 44)])
        h = 2.093024054408263 * np.sqrt(np.var(X.mean(0), ddof=1) / 20 + np.var(X.mean(1), ddof=1) / 3)
        assert np.allclose([v["mean"], v["lo"], v["hi"], *v["per_seed"]], [X.mean(), X.mean() - h, X.mean() + h, *X.mean(1)], rtol=1e-9), (c, a, minus, q)

    p, o = r["primary"], r["report_only"]
    check(p["d_centroid_hz"], "centroid_hz", "RPC"), check(p["d_pc_minus_R0"], "pc", "RPC", "R0")
    check(o["ema_u200"]["d_centroid_hz"], "centroid_hz", "RPC", q="ema_u200"), check(o["ema_u200"]["d_pc_minus_R0"], "pc", "RPC", "R0", q="ema_u200")
    [check(o[f"d_{c}"], c, "RPC") for c in ("pc", "m3", "rolloff85_hz")]
    [check(o[f"d_{c}_minus_{a}"], c, "RPC", a) for c in E.COLS for a in ("R0", "R3")]
    [check(o["controls_already_seen"][a][f"d_{c}"], c, a) for c in E.COLS for a in ("R0", "R3")]
    far = max(np.abs(x("RPC", s, "base", "centroid_hz") - x("R0", 42, "base", "centroid_hz")).max() for s in (42, 43, 44))
    assert far > 0 and np.isclose(r["base_max_abs_difference_to_control_base"]["centroid_hz"], far)


def test_size_uses_the_arms_own_pc_gain_and_not_the_gain_over_r0(run):
    ext, arm, go = run
    arm(**{"pc": .2, "centroid_hz": 80})
    r = go()[1]
    assert not r["gain_condition"] and r["report_only"]["d_pc"]["lo"] > 0 and r["secondary_1_size"]["label"] == "IN_RANGE"


def test_direction_is_not_supported_when_the_arm_moves_like_r0(run, world):
    ext, arm, go = run
    arm(**{**UP, "emb": .6 * world[2]})
    assert go()[1]["secondary_2_label"] == "NOT_SUPPORTED"


def test_a_shift_that_is_only_noise_is_underpowered(run):
    ext, arm, go = run
    arm(**{**UP, "emb": np.zeros(DIM)})
    r = go()[1]
    assert r["secondary_2_label"] == "UNDERPOWERED" and r["secondary_2_direction"]["vggish"]["shift_reliability"] < E.REL_MIN


def test_dissociation_needs_the_interval_and_not_only_the_signs():
    """R0's shift points to M3 only through its mean; prompt by prompt it is noise, so the difference of D is not shown to be positive"""
    r = np.random.default_rng(3)
    gm, gc = np.eye(DIM)[0], np.eye(DIM)[1]
    M, C = r.normal(0, 1, (50, 32)), r.normal(0, 1, (50, 32))
    pool = r.normal(0, 1, (50, 32, DIM)) + 2 * M[..., None] * gm + 2 * C[..., None] * gc
    z = r.normal(0, 3, (20, DIM))
    shift, control = np.tile(.5 * gm + .62 * gc, (20, 1)) + r.normal(0, .02, (20, DIM)), .62 * gm + .5 * gc + z - z.mean(0)
    W = lambda n: np.stack([np.bincount(q, minlength=n) for q in r.integers(0, n, (400, n))]) / n
    a = (pool, M, C, shift, control, W(50), W(20), np.argsort(r.random((300, 50, 32)), axis=2), [r.permutation(20) for _ in range(60)])
    d = E.direction(*a)
    assert d["R0"]["D"] > 0 > d["arm"]["D"] and d["A2_p_PC_above_null"] and not d["B_dissociation"] and d["label"] == "NOT_SUPPORTED"
    assert E.direction(*a[:4], np.tile(gm, (20, 1)), *a[5:])["label"] == "SUPPORTED"
    # a third direction plus noise: a weak shift (reliability above 0 but below one half) is UNDERPOWERED, a clear one is NOT_SUPPORTED
    for k, label, lo, hi in ((1.2, "UNDERPOWERED", .1, .45), (6, "NOT_SUPPORTED", .8, 1)):
        d = E.direction(*a[:3], k * np.eye(DIM)[2] + (z - z.mean(0)) / 3, *a[4:])
        assert d["label"] == label and lo < d["shift_reliability"] < hi, (k, d["shift_reliability"])
    d = E.direction(*a[:3], np.zeros((20, DIM)), *a[4:])
    assert d["label"] == "UNDERPOWERED" and d["shift_reliability"] is None


@pytest.mark.parametrize("case", ["complete", "one seed missing", "control changed", "silent clip", "wrong round", "tables mixed up"])
def test_u100_is_a_description_that_never_touches_the_label(run, case):
    ext, arm, go = run
    arm(**UP)
    for s in E.SEEDS[:2 if case == "one seed missing" else 3]:
        write_folder(ext, "RPC", s, "S4", S4, {"pc": .3, "centroid_hz": 60}, "B")
    d = ext / "P3E_CK_RPC_s43_S4"
    if case == "control changed":
        edit_csv(ext / "P3E_CK_R0_s43_S4/raw_u100/per_clip_p3.csv", lambda r: r[4].__setitem__(4, "1"))
    if case == "silent clip":
        edit_csv(d / "raw_u100/per_clip_p3.csv", lambda r: r[4].__setitem__(2, "1"))
    if case == "tables mixed up":
        shutil.copy(d / "raw_u75/per_clip_p3.csv", d / "raw_u100/per_clip_p3.csv")
    if case == "wrong round":
        edit_json("p3_ckpt_eval.json", lambda j: j["sets"]["raw_u100"]["meta"].update(round=75))(d)
    code, r = go()
    u = r.get("description_u100")
    assert code == 0 and r["label"] == "BRIGHTENS"
    if case == "complete":
        assert abs(u["d_centroid_hz"]["mean"] - 60) < 60 and abs(u["d_pc_minus_R0"]["mean"] - .1) < .2
    else:
        why = {"one seed missing": "RPC seed 44", "control changed": "not pinned", "silent clip": "silent", "wrong round": "is round 75", "tables mixed up": "mean of"}
        assert list(u) == ["not_available"] and why[case] in u["not_available"]


def test_interval_formula():
    X = np.random.default_rng(0).normal(3, 1, (3, 20)) + np.array([[0], [1], [-1]])
    v = E.interval(X, np.full((10, 20), 1 / 20))
    h = 2.093024054408263 * np.sqrt(X.mean(0).var(ddof=1) / 20 + X.mean(1).var(ddof=1) / 3)
    assert np.isclose(v["lo"], X.mean() - h) and np.isclose(v["hi"], X.mean() + h) and np.allclose(v["per_seed"], X.mean(1))


def test_label_boundaries():
    i = lambda lo, hi: {"lo": lo, "hi": hi}
    assert E.primary_label(i(0, 9), i(1, 2)) == "UNCLEAR" and E.primary_label(i(-9, 0), i(1, 2)) == "UNCLEAR"
    assert E.primary_label(i(-9, -1), i(0, 2)) == "UNTESTABLE" and E.primary_label(i(1, 2), i(-1, 1)) == "BRIGHTENS"
    assert [E.q_label(q, c, i(d, 1)) for q, c, d in ((1, (.6, 2), .1), (4, (3.1, 6), .1), (4, (2, 6), .1), (.2, (.1, .4), .1), (1, (.6, 2), -.1))] == \
        ["IN_RANGE", "OUT_OF_RANGE", "UNCLEAR", "OUT_OF_RANGE", "UNCLEAR"]


# ------------------------------------------------------------------------------------------------ results that are not a primary label
def stop_file(ext, name="P3E_RPC_s43_run", sub="run", **kw):
    (ext / name / sub).mkdir(parents=True)
    (ext / name / sub / "P3_STOP.json").write_text(json.dumps({"arm": "RPC", "round": 131, "reason": "non-finite loss", **kw}))
    return f"{name}/{sub}/P3_STOP.json"


def train_status(ext, error, name="P3E_RPC_s43_S5", state="FAIL", force=True, file="STATUS.json", **kw):
    (ext / name / file).parent.mkdir(parents=True, exist_ok=True)
    (ext / name / file).write_text(json.dumps({"state": state, "error": error, "force_required": force, "mock_rm": False, "limited": False, **kw}))
    return f"{name}/{file}"


def test_stopped_seed_gives_not_evaluable(run):
    ext, arm, go = run
    arm(seeds=(42, 44), **UP)
    assert go() == (2, None)                                                   # silently missing: refused
    f = stop_file(ext)
    code, r = go("--stopped", f"43={f}")
    assert code == 0 and r["label"] == "NOT_EVALUABLE" and list(r["descriptive_per_seed_raw_u200"]) == ["s42", "s44"] and "primary" not in r
    assert r["stopped"] == {"43": {"file": f, "reason": "round 131: non-finite loss", "finished_evaluations_not_read": []}}


@pytest.mark.parametrize("seed,name", [(42, "P3E_RPC_run"), (42, "P3E_RPC_base_run"), (43, "P3E_RPC_s43_base_run"), (44, "P3E_RPC_s44_run_r2")])
def test_every_stop_file_name_of_the_training_code_is_accepted(run, seed, name):
    ext, arm, go = run
    arm(seeds=[s for s in E.SEEDS if s != seed], **UP)
    assert go("--stopped", f"{seed}={stop_file(ext, name)}")[1]["label"] == "NOT_EVALUABLE"


NUMERICAL = ["NonRetryableError: non-finite NFT loss at round 88", "NonRetryableError: non-finite NFT gradient norm at round 3",
             "NonRetryableError: generated audio is not finite", "NonRetryableError: collapse: every clip silent for 3 consecutive rounds",
             "NonRetryableError: round 7: rewards [nan] are not 16 finite values", "FloatingPointError: reward pc: 16 values, not all finite",
             "FloatingPointError: M3 returned array([nan], dtype=float32)", "NonRetryableError: need >= 2 finite rewards, got [nan, nan]",
             "NonRetryableError: arm RPC stopped earlier (P3_STOP.json: bookkeeping mismatch); no resume",
             *("NonRetryableError: Phase 3 stop rule (RPC, round 9): " + x for x in (
                 "nonfinite advantage", "|A| = 3.9 > sqrt(12) (implementation error, MATH_CHECKS §5)", "bookkeeping mismatch: [3]", "EMA updates 9 / EMA step 8",
                 "> 8 of 16 rollout clips silent in 3 consecutive updates", "severe validation collapse (prereg §5.5) at round 100: [1]"))]


@pytest.mark.parametrize("error", NUMERICAL)
def test_a_numerical_stop_without_a_stop_file(run, error):
    ext, arm, go = run
    arm(seeds=(42, 44), **UP)
    r = go("--stopped", f"43={train_status(ext, error)}")[1]
    assert r["label"] == "NOT_EVALUABLE" and r["stopped"]["43"]["reason"] == error


STOPS = {                                                                      # every place where the training code leaves a stop record of seed 43
    "stop file": stop_file,
    "stop file of the base run": lambda ext: stop_file(ext, "P3E_RPC_s43_base_run"),
    "stop file of a rerun": lambda ext: stop_file(ext, "P3E_RPC_s43_run_r2"),
    "renamed run folder": lambda ext: stop_file(ext, "P3E_RPC_s43_run.stopped"),
    "run folder with a prefix": lambda ext: stop_file(ext, "old_P3E_RPC_s43_run"),
    "folder set aside inside the run folder": lambda ext: stop_file(ext, "P3E_RPC_s43_run", "run_old"),
    "stop rule in the kept record of the item": lambda ext: train_status(ext, NUMERICAL[-2], file="status_history/STATUS_20261226T010203_FAIL.json"),
    "training item": lambda ext: train_status(ext, NUMERICAL[0], "P3E_RPC_s43_S4"),
    "first attempt of a rerun item": lambda ext: train_status(ext, NUMERICAL[0], "P3E_RPC_s43_S5_r1"),
    "kept record of the item": lambda ext: train_status(ext, NUMERICAL[0], file="status_history/STATUS_20261226T010203_FAIL.json"),
    "record of the run folder": lambda ext: train_status(ext, NUMERICAL[0], "P3E_RPC_s43_run", file="run/STATUS.json"),
    "kept record of the run folder": lambda ext: train_status(ext, NUMERICAL[0], "P3E_RPC_s43_run", file="run/status_history/STATUS_20261226T010203_FAIL.json"),
    "scoring server": lambda ext: train_status(ext, "RuntimeError: M3 scoring server error: scores contain NaN/Inf", "P3E_RPC_s43_S3", force=False),
}


@pytest.mark.parametrize("case", STOPS)
def test_a_stop_record_is_never_ignored(run, case):
    """all three evaluations are finished and would give BRIGHTENS: not declared -> refused; declared -> NOT_EVALUABLE, whatever the evaluation says"""
    ext, arm, go = run
    arm(**UP)
    f = STOPS[case](ext)
    assert go() == (2, None)
    code, r = go("--stopped", f"43={f}")
    assert code == 0 and r["label"] == "NOT_EVALUABLE" and list(r["descriptive_per_seed_raw_u200"]) == ["s42", "s44"] and "primary" not in r
    assert r["stopped"]["43"]["finished_evaluations_not_read"] == ["P3E_CK_RPC_s43_S5"]


def test_a_stop_record_of_seed_42_is_never_ignored(run):
    ext, arm, go = run
    arm(**UP)
    f = stop_file(ext, "P3E_RPC_base_run")
    assert go() == (2, None) and go("--stopped", f"43={f}") == (2, None) and go("--stopped", f"42={f}")[1]["label"] == "NOT_EVALUABLE"


SIGTERM = "Interrupted: SIGTERM (Slurm time limit or cancel)"
NOT_A_STOP = {
    "out of memory": lambda ext: train_status(ext, "OutOfMemoryError: CUDA out of memory", force=False, file="status_history/STATUS_20261226T010203_FAIL.json"),
    "node words without the flag": lambda ext: train_status(ext, "RuntimeError: node collapse", "P3E_RPC_s43_S4", force=False),
    "mock run": lambda ext: train_status(ext, NUMERICAL[0], "P3E_RPC_s43_S1_mock", mock_rm=True),
    "limited run": lambda ext: train_status(ext, NUMERICAL[0], "P3E_RPC_s43_S1_lim", limited=True),
    "stop of a control": lambda ext: stop_file(ext, "P3E_R3_s43_run"),
    "stop of a seed outside the experiment": lambda ext: stop_file(ext, "P3E_RPC_s45_run"),
    "run folder of a mock run": lambda ext: (stop_file(ext, "P3E_RPC_s43_run_mock"), (ext / "P3E_RPC_s43_run_mock/run/PLUMBING.json").write_text("{}")),
    "stopped by the launcher, item": lambda ext: train_status(ext, SIGTERM, force=False, file="status_history/STATUS_20261226T010203_FAIL.json"),
    "stopped by the launcher, run folder of seed 42": lambda ext: train_status(ext, SIGTERM, "P3E_RPC_run", force=False, file="run/STATUS.json"),
    "killed": lambda ext: train_status(ext, None, state="RUNNING", force=False, file="status_history/STATUS_20261226T010203_RUNNING.json"),
    "checkpoint does not fit": lambda ext: train_status(ext, "NonRetryableError: resume refused: code differ from the checkpoint", "P3E_RPC_s43_S4"),
}


@pytest.mark.parametrize("case", NOT_A_STOP)
def test_a_technical_failure_before_the_finished_run_changes_nothing(run, case):
    ext, arm, go = run
    arm(**UP)
    NOT_A_STOP[case](ext)
    assert go()[1]["label"] == "BRIGHTENS"


@pytest.mark.parametrize("case", ["no folder", "failed", "mock", "limited", "only S4"])
def test_an_evaluation_needs_a_finished_training_item(run, case):
    ext, arm, go = run
    arm(**UP)
    d = ext / "P3E_RPC_s43_S5"
    if case == "failed":
        train_status(ext, "OutOfMemoryError: CUDA out of memory", force=False)
    elif case in ("mock", "limited"):
        train_status(ext, None, state="PASS", force=False, **{{"mock": "mock_rm"}.get(case, case): True})
    else:
        shutil.rmtree(d) if case == "no folder" else d.rename(ext / "P3E_RPC_s43_S4")
    assert go() == (2, None)
    train_status(ext, None, "P3E_RPC_s43_S5_r2", "PASS", False)
    assert go()[1]["label"] == "BRIGHTENS"


BAD_STOPS = {
    "a reason in words": lambda ext: "bad luck",
    "file is missing": lambda ext: "P3E_RPC_s43_run/run/P3_STOP.json",
    "out of memory": lambda ext: train_status(ext, "OutOfMemoryError: CUDA out of memory", force=False),
    "disk full": lambda ext: train_status(ext, "OSError: no space left on device", force=False),
    "another check": lambda ext: train_status(ext, "NonRetryableError: frozen weights changed"),
    "words without the flag": lambda ext: train_status(ext, "RuntimeError: node collapse", force=False),
    "mock run": lambda ext: train_status(ext, "non-finite loss", mock_rm=True),
    "limited run": lambda ext: train_status(ext, "non-finite loss", limited=True),
    "status is not a failure": lambda ext: train_status(ext, "non-finite loss", state="PASS"),
    "stop file of another seed": lambda ext: stop_file(ext, "P3E_RPC_s44_run"),
    "stop file of seed 42": lambda ext: stop_file(ext, "P3E_RPC_run"),
    "status of another seed": lambda ext: train_status(ext, "non-finite loss", name="P3E_RPC_s42_S5"),
    "stop file of another arm": lambda ext: stop_file(ext, arm="R3"),
    "stop file without a reason": lambda ext: stop_file(ext, reason=""),
    "stop file of a control": lambda ext: stop_file(ext, "P3E_R3_s43_run"),
}


@pytest.mark.parametrize("case", BAD_STOPS)
def test_stopped_needs_the_evidence_of_a_built_in_stop(run, case):
    ext, arm, go = run
    arm(seeds=(42, 44), **UP)
    assert go("--stopped", f"43={BAD_STOPS[case](ext)}") == (2, None)


def test_seed_42_does_not_accept_the_stop_file_of_seed_43(run):
    ext, arm, go = run
    arm(seeds=(43, 44), **UP)
    assert go("--stopped", f"42={stop_file(ext)}") == (2, None)


def test_a_finished_seed_cannot_be_declared_stopped_without_a_record(run):
    ext, arm, go = run
    arm(**UP)
    assert go("--stopped", "43=P3E_RPC_s43_S5/STATUS.json") == (2, None) and go("--stopped", "43=P3E_RPC_s43_run/run/P3_STOP.json") == (2, None)


@pytest.mark.parametrize("kw", [{"arm": "R3"}, {"reason": ""}])
def test_a_defective_stop_file_is_refused_even_when_nobody_names_it(run, kw):
    ext, arm, go = run
    arm(**UP)
    stop_file(ext, **kw)
    assert go() == (2, None)


def test_unknown_seed_and_smoke_with_stopped_are_refused(run):
    ext, arm, go = run
    arm(**UP)
    f = stop_file(ext)
    assert go("--stopped", f"45={f}") == (2, None) and go("--smoke", "R3", "--stopped", f"43={f}") == (2, None) and go("--stopped", "43") == (2, None)


def test_a_rerun_folder_with_a_suffix_is_found_and_recorded(run):
    ext, arm, go = run
    arm(**UP)
    d = ext / "P3E_CK_RPC_s43_S5"
    shutil.copytree(d, ext / "P3E_CK_RPC_s43_S5_r2")
    assert go() == (2, None)                                                   # two finished evaluations of one seed: refused
    edit_json("STATUS.json", lambda j: j.update(state="FAIL"))(d)
    code, r = go()
    assert code == 0 and r["folders"]["RPC_s43"] == "P3E_CK_RPC_s43_S5_r2" and r["folders"]["RPC_s42"] == "P3E_CK_RPC_s42_S5"


def edit_csv(p, fn):
    rows = list(csv.reader(open(p, newline="")))
    fn(rows)
    csv.writer(open(p, "w", newline="")).writerows(rows)


@pytest.mark.parametrize("q", ["raw_u200", "base"])
@pytest.mark.parametrize("col,val", [(2, "1"), (3, "nan"), (4, ""), (5, "nan"), (6, "inf")])
def test_silent_or_nonfinite_primary_clip_gives_not_evaluable(run, q, col, val):
    ext, arm, go = run
    arm(**UP)
    d = ext / "P3E_CK_RPC_s43_S5"
    edit_csv(d / q / "per_clip_p3.csv", lambda r: r[4].__setitem__(col, val))
    fix_means(d, q)
    code, r = go()
    assert code == 0 and r["label"] == "NOT_EVALUABLE" and r["problems"]


def test_bad_ema_clip_only_removes_the_ema_row(run):
    ext, arm, go = run
    arm(**UP)
    edit_csv(ext / "P3E_CK_RPC_s43_S5/ema_u200/per_clip_p3.csv", lambda r: r[4].__setitem__(4, ""))
    r = go()[1]
    assert r["label"] == "BRIGHTENS" and "ema_u200" not in r["report_only"]


@pytest.mark.parametrize("space,val", [("vggish", np.nan), ("clap_audio", np.nan), ("passt_logits", np.inf)])
def test_nonfinite_embeddings_remove_only_that_space(run, space, val):
    ext, arm, go = run
    arm(**UP)
    set_emb(ext / "P3E_CK_RPC_s43_S5/raw_u200/formal/_features.npz", space, val)
    code, r = go()
    d = r["secondary_2_direction"]
    assert code == 0 and r["label"] == "BRIGHTENS" and [s for s in E.SPACES if d[s]["label"] == "NOT_AVAILABLE"] == [space]
    assert d[space]["non_finite_embeddings"] == ["P3E_CK_RPC_s43_S5/raw_u200"] and r["secondary_2_label"] == d["vggish"]["label"]


def set_emb(p, space, val):
    z = dict(np.load(p))
    z[space][3] = val
    np.savez(p, **z)


# ------------------------------------------------------------------------------------------------ refusals
def edit_json(name, fn):
    def f(d):
        j = json.loads((d / name).read_text())
        fn(j)
        (d / name).write_text(json.dumps(j))
    return f


def edit_cfg(a, b):
    def f(d):
        p = d / "resolved_config.yaml"
        t = p.read_text()
        assert a in t
        p.write_text(t.replace(a, b))
    return f


CASES = {
    "19 rows": lambda d: edit_csv(d / "raw_u200/per_clip_p3.csv", lambda r: r.pop()),
    "21 rows": lambda d: edit_csv(d / "raw_u200/per_clip_p3.csv", lambda r: r.append(r[-1])),
    "repeated prompt": lambda d: edit_csv(d / "raw_u200/per_clip_p3.csv", lambda r: r[3].__setitem__(0, r[4][0])),
    "other generation seed": lambda d: edit_csv(d / "raw_u200/per_clip_p3.csv", lambda r: r[3].__setitem__(1, "7")),
    "no pc column": lambda d: edit_csv(d / "base/per_clip_p3.csv", lambda r: r[0].__setitem__(4, "x")),
    "status fail": edit_json("STATUS.json", lambda j: j.update(state="FAIL")),
    "control item type": edit_json("STATUS.json", lambda j: j.update(type="p3e_ckpt_eval")),
    "control item type in config": edit_cfg("p3e_pc_ckpt_eval", "p3e_ckpt_eval"),
    "generation seed is not a number": lambda d: edit_csv(d / "raw_u200/per_clip_p3.csv", lambda r: r[3].__setitem__(1, "x")),
    "empty archive": lambda d: (d / "raw_u200/formal/_features.npz").write_bytes(b""),
    "table of another update": lambda d: shutil.copy(d / "raw_u175/per_clip_p3.csv", d / "raw_u200/per_clip_p3.csv"),
    "base table as arm": lambda d: shutil.copy(d / "base/per_clip_p3.csv", d / "raw_u200/per_clip_p3.csv"),
    "one rolloff value edited": lambda d: edit_csv(d / "base/per_clip_p3.csv", lambda r: r[4].__setitem__(6, "4000")),
    "broken archive": lambda d: (d / "raw_u200/formal/_features.npz").write_bytes(b"PK"),
    "empty table": lambda d: (d / "raw_u200/per_clip_p3.csv").write_text(""),
    "mock": edit_json("STATUS.json", lambda j: j.update(mock_rm=True)),
    "limited": edit_json("STATUS.json", lambda j: j.update(limited=True)),
    "round 175": edit_json("p3_ckpt_eval.json", lambda j: j["sets"]["raw_u200"]["meta"].update(round=175)),
    "ema as raw": edit_json("p3_ckpt_eval.json", lambda j: j["sets"]["raw_u200"]["meta"].update(weights="ema")),
    "other arm": edit_json("p3_ckpt_eval.json", lambda j: j.update(arm="R0")),
    "test split": edit_json("p3_ckpt_eval.json", lambda j: j.update(split="test")),
    "same weights twice": edit_json("p3_ckpt_eval.json", lambda j: j["sets"]["raw_u200"]["meta"].update(sha256="RPC42raw_u200S5")),
    "config seed": edit_cfg("\n  seed: 43", "\n  seed: 42"),
    "config arm": edit_cfg("  arm: RPC", "  arm: R3"),
    "no embeddings": lambda d: (d / "raw_u200/formal/_features.npz").unlink(),
    "base embeddings as arm": lambda d: shutil.copy(d / "base/formal/_features.npz", d / "raw_u200/formal/_features.npz"),
}


@pytest.mark.parametrize("case", CASES)
def test_refusals(run, case):
    ext, arm, go = run
    arm(**UP)
    CASES[case](ext / "P3E_CK_RPC_s43_S5")
    assert go() == (2, None)


@pytest.mark.parametrize("f", ["P3E_CK_R0_s44_S5/raw_u200/per_clip_p3.csv", "P3E_CK_R3_s42_S5/base/formal/_features.npz", "X06_bonpool/_features.npz"])
def test_changed_control_or_pool_is_refused(run, f):
    ext, arm, go = run
    arm(**UP)
    with open(ext / f, "ab") as h:
        h.write(b"\n")
    assert go() == (2, None)


def test_result_is_written_once_and_smoke_is_marked(run):
    ext, arm, go = run
    code, r = go("--smoke", "R3")
    assert code == 0 and r["label"].startswith("SMOKE_NOT_A_RESULT:") and r["smoke"]
    main = lambda out, smoke: E.main(["--ext", str(ext), "--out", str(out), "--smoke", smoke])
    assert main(ext / "x.json", "R0") == 0 and main(ext / "x.json", "R0") == 2                      # the output exists
    assert main(ext / "y.json", "RPC") == 2 and main(ext / "no_such_folder/y.json", "R3") == 2 and not (ext / "y.json").exists()
