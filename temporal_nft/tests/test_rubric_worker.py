"""Lane-0 Rubric block in the Monday worker (docs/RUBRIC_CALIBRATION.md)."""
import json
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


@pytest.fixture
def lab(tmp_path, monkeypatch):
    import weekend_worker as wk

    monkeypatch.setattr(wk, "ROOT", tmp_path)
    monkeypatch.setattr(wk, "DIR", tmp_path / "results/weekend")
    monkeypatch.setattr(wk, "RUBRIC_DEADLINE", time.time() + 30 * 86400)  # wall-clock independent
    (tmp_path / "configs").mkdir()
    for name in ("standard_nft", "rubric_r1", "rubric_r2"):
        (tmp_path / "configs" / f"{name}.json").write_text((ROOT / "configs" / f"{name}.json").read_text())
    calls = {"train": [], "evaluate": [], "refuse": set(), "order": [], "on_eval": None}

    def train(self, id_, label, seed, updates, *, parent=None, milestones=(), method=None,
              placebo=None, overrides=None, fit_by=None, seconds_per_update=None, **_):
        tag = f"{self.prefix}_{label}_{id_}_s{seed}_lane{self.lane}"
        calls["train"].append(dict(tag=tag, id=id_, label=label, updates=updates, parent=parent,
                                   milestones=tuple(milestones), method=method, placebo=placebo,
                                   overrides=overrides or {}, fit_by=fit_by, rate=seconds_per_update))
        calls["order"].append(("train", tag))
        return None if tag in calls["refuse"] else tmp_path / "results" / tag

    def evaluate(self, seed, items, split="validation", duration=30):
        calls["evaluate"].append(dict(seed=seed, split=split, items=dict(items)))
        calls["order"].append(("evaluate", split, seed, tuple(items)))
        if calls["on_eval"]:
            calls["on_eval"](split, seed, dict(items))

    monkeypatch.setattr(wk.Worker, "train", train)
    monkeypatch.setattr(wk.Worker, "evaluate", evaluate)
    return wk, tmp_path, calls


def done(root, tag):
    (root / "results" / tag).mkdir(parents=True, exist_ok=True)
    (root / "results" / tag / "summary.json").write_text("{}")


def scored(root, split, seed, label, R=0., signed=True):
    fold = root / "results/weekend" / split / f"s{seed}_30s" / label
    fold.mkdir(parents=True, exist_ok=True)
    record = {"paired_delta": {"R": R}, **({"signature_hash": "x"} if signed else {})}
    (fold / "scores.json").write_text(json.dumps(record))


def gates(w):
    return {e["task"]: e["state"] for e in w.events if e["task"].startswith("rubric_gate_")}


def test_rubric_configs_define_r1_and_r2():
    base = json.loads((ROOT / "configs/standard_nft.json").read_text())
    r1 = json.loads((ROOT / "configs/rubric_r1.json").read_text())
    r2 = json.loads((ROOT / "configs/rubric_r2.json").read_text())
    assert (r1["learning_rate"], r1["lora"]["r"], r1["lora"]["alpha"]) == (1e-4, 16, 32)
    assert (r1["steps"], r1["train_timesteps_per_sample"]) == (40, 8)
    assert "prompts_per_update" not in r1 and "reference_coefficient" not in r1  # as R0
    assert (r2["learning_rate"], r2["lora"]["r"], r2["lora"]["alpha"]) == (3e-4, 32, 64)
    assert (r2["prompts_per_update"], r2["steps"], r2["train_timesteps_per_sample"]) == (8, 40, 39)
    assert (r2["reference_coefficient"], r2["batch_std"]) == (1e-3, "raw")
    for cfg in (r1, r2):
        assert cfg["lora"]["target_modules"] == base["lora"]["target_modules"]
        assert cfg["abort_reference_deviation"] == .05
    # Everything else stays R0: G, clip, grad clip, beta, old-policy schedule, duration.
    for key in ("group_size", "adv_clip", "max_grad_norm", "nft_beta", "old_decay_type", "duration"):
        assert key not in r1 and key not in r2


def test_rubric_block_order_and_runs(lab):
    wk, root, calls = lab
    scored(root, "validation", 42, "rubricR2_640_A3", R=.10)
    scored(root, "validation", 42, "rubricR2_640_A6", R=.20)  # A6 >= A3: the placebo runs
    scored(root, "validation", 42, "rubricR2_1280_A3", R=.10)
    scored(root, "validation", 42, "rubricR2_1280_A6", R=.20)
    scored(root, "validation", 42, "rubricR2_640_A6_perm", R=.0)
    w = wk.Worker(0, "monday")
    w.rubric_insert()
    trains = calls["train"]
    tags = [c["tag"] for c in trains]
    # The DDPO smoke waits for the valid-block first-pass gate.
    assert {"task": "ddpo_smoke", "status": "skipped_until_valid_block_gate"}.items() <= \
        next(e for e in w.events if e["task"] == "ddpo_smoke").items()
    assert not [c for c in trains if "ddpo" in (c["method"] or "")]
    # R2 A3 then A6 at 640 samples = 20 rounds of 8 x 4.
    r2 = [c for c in trains if c["label"] == "rubricR2_640"]
    assert [c["id"] for c in r2] == ["A3", "A6", "A6_perm"]
    assert all(c["updates"] == 20 and c["overrides"]["prompts_per_update"] == 8 for c in r2)
    assert [c["method"] for c in r2] == ["standard", "double_centered", "double_centered"]
    assert [c["placebo"] for c in r2] == ["none", "none", "temporal_permutation"]
    # R1 only when R2 is blocked; the A8 pilot (when the snapshot has it) comes after all R2 runs.
    assert not [c for c in trains if c["label"].startswith("rubricR1")]
    a8 = [i for i, c in enumerate(trains) if c["id"] == "A8"]
    assert all(i > max(j for j, c in enumerate(trains) if "rubricR2" in c["label"]) for i in a8)
    assert all(c["fit_by"] == wk.RUBRIC_DEADLINE for c in trains)  # patched in the fixture
    ext = {c["tag"]: c for c in trains if c["parent"]}
    assert ext["monday_rubricR2_1280_A6_s42_lane0"]["parent"] == "monday_rubricR2_640_A6_s42_lane0"
    assert ext["monday_rubricR2_2560_A3_s42_lane0"]["parent"] == "monday_rubricR2_1280_A3_s42_lane0"
    assert ext["monday_rubricR2_1280_A6_perm_s42_lane0"]["updates"] == 40
    assert tags.index("monday_rubricR2_1280_A6_s42_lane0") < tags.index("monday_rubricR2_640_A6_perm_s42_lane0") \
        < tags.index("monday_rubricR2_2560_A3_s42_lane0")
    val = set().union(*(e["items"] for e in calls["evaluate"] if e["split"] == "validation"))
    assert {"rubricR2_320_A3", "rubricR2_640_A6", "rubricR2_1280_A3", "rubricR2_640_A6_perm",
            "rubricR2_1280_A6_perm", "rubricR2_1920_A6", "rubricR2_2560_A3"} <= val
    test = [e for e in calls["evaluate"] if e["split"] == "test"]
    # A6_perm stops at 1280, so A3 and A6 at 1280 join the test fold (common budget).
    assert len(test) == 1 and set(test[0]["items"]) == {"rubricR2_2560_A3", "rubricR2_2560_A6",
                                                       "rubricR2_1280_A6_perm", "rubricR2_1280_A3",
                                                       "rubricR2_1280_A6"}
    assert gates(w)["rubric_gate_rubricR2_640_A3"] == "PASS"
    assert all(e["seed"] == 42 for e in calls["evaluate"])


def test_placebo_waits_for_a6_ahead(lab):
    wk, root, calls = lab
    scored(root, "validation", 42, "rubricR2_640_A3", R=.20)
    scored(root, "validation", 42, "rubricR2_640_A6", R=.10)
    wk.Worker(0, "monday").rubric_insert()
    assert not [c for c in calls["train"] if c["id"] == "A6_perm"]


def test_rubric_collapse_and_blocked_r2(lab):
    wk, root, calls = lab
    scored(root, "validation", 42, "rubricR2_640_A3", R=-.5)  # collapsed
    calls["refuse"].add("monday_rubricR2_640_A6_s42_lane0")    # aborted, crashed or out of time
    wk.Worker(0, "monday").rubric_insert()
    tags = [c["tag"] for c in calls["train"]]
    assert not [t for t in tags if "rubricR2_1280" in t or "rubricR2_2560" in t or "A6_perm" in t]
    r1 = [c for c in calls["train"] if c["label"] == "rubricR1_640"]
    assert [c["id"] for c in r1] == ["A3", "A6"] and all(c["updates"] == 160 for c in r1)
    assert r1[0]["overrides"]["learning_rate"] == 1e-4
    assert [e for e in calls["evaluate"] if e["split"] == "test"][0]["items"] == {}


def test_rubric_block_runs_between_phase_b_seeds_once(lab):
    wk, root, calls = lab
    w = wk.Worker(0, "monday")
    first = w.monday_seeds()[0]
    # The first seed is fully trained (resubmission during its test scoring): it finishes first.
    for tag in (f"weekend_confirm640_A3_s{first}_lane0", f"monday_budget2560_A3_s{first}_lane0",
                f"monday_confirm640_A6_s{first}_lane0", f"monday_budget2560_A6_s{first}_lane0",
                f"monday_confirm640_A6_perm_s{first}_lane0", f"monday_budget2560_A6_perm_s{first}_lane0"):
        done(root, tag)
    w.train_deadline = w.eval_deadline = time.time() + 30 * 86400
    w.monday_seeds_round()
    order = calls["order"]
    first_test = order.index(("evaluate", "test", first, ("A3", "budget2560_A3", "confirm640_A6",
                                                          "budget2560_A6", "budget2560_A6_perm")))
    rubric = [i for i, o in enumerate(order) if o[0] == "train" and "_s42_" in o[1]]
    second = [i for i, o in enumerate(order) if o[0] == "train" and f"_s{w.monday_seeds()[1]}_" in o[1]]
    assert rubric and second and first_test < rubric[0] and rubric[-1] < second[0]
    assert sum(1 for e in w.events if e["task"] == "rubric_start") == 1  # once


@pytest.mark.parametrize("lane", (1, 2))
def test_other_lanes_never_run_the_rubric_block(lab, lane):
    wk, root, calls = lab
    w = wk.Worker(lane, "monday")
    w.train_deadline = w.eval_deadline = time.time() + 30 * 86400
    w.monday_seeds_round()
    assert not [c for c in calls["train"] if "rubric" in c["tag"] or "ddpo_smoke" in c["tag"]]


def test_a8_pilot_runs_only_when_snapshot_has_it(lab, monkeypatch):
    wk, root, calls = lab
    import research_matrix
    monkeypatch.setattr(research_matrix, "GATED",
                        {"A8": research_matrix.arm("A8", "double_centered", mapping="joint")}, raising=False)
    wk.Worker(0, "monday").rubric_insert()
    a8 = [c for c in calls["train"] if c["id"] == "A8"]
    assert len(a8) == 1 and a8[0]["updates"] == 160 and a8[0]["overrides"] == {"mapping": "joint"}
    assert a8[0]["method"] == "double_centered" and a8[0]["parent"] is None
    monkeypatch.setattr(research_matrix, "GATED", {}, raising=False)
    calls["train"].clear()
    wk.Worker(0, "monday").rubric_insert()
    assert not [c for c in calls["train"] if c["id"] == "A8"]


def test_real_train_honours_abort_deadline_and_rate(tmp_path, monkeypatch):
    """Worker.train itself: abort marker, block deadline, and Phase B rate calibration."""
    import weekend_worker as wk

    monkeypatch.setattr(wk, "ROOT", tmp_path)
    monkeypatch.setattr(wk, "DIR", tmp_path / "results/weekend")
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/standard_nft.json").write_text((ROOT / "configs/standard_nft.json").read_text())
    runs = []

    class Done:
        returncode = 0

    def fake_run(cmd, check=False):
        tag = cmd[cmd.index("--tag") + 1]
        runs.append(cmd)
        done(tmp_path, tag)
        return Done()

    monkeypatch.setattr(wk.subprocess, "run", fake_run)
    w = wk.Worker(0, "monday")
    w.train_deadline = time.time() + 30 * 86400
    # An aborted run is never resumed.
    out = tmp_path / "results/monday_x_A3_s42_lane0"
    out.mkdir(parents=True)
    (out / "abort.json").write_text(json.dumps({"update": 7}))
    assert w.train("A3", "x", 42, 20) is None and not runs
    assert w.events[-1]["status"] == "aborted"
    # A run whose estimate ends after the block deadline is skipped.
    assert w.train("A3", "y", 42, 20, fit_by=time.time() + 60, seconds_per_update=300.) is None
    assert w.events[-1]["status"] == "skipped_deadline" and not runs
    # Short or non-R0 runs never change the Phase B rate; R0-shaped long runs do.
    rate = w.last_rate
    w.train("A2", "ddpo_smoke", 42, 4, method="local_ddpo")
    w.train("A3", "r2", 42, 20, overrides={"prompts_per_update": 8, "steps": 40,
                                            "train_timesteps_per_sample": 39})
    assert w.last_rate == rate and len(runs) == 2
    assert "segment_ddpo" not in runs[0] and "local_ddpo" in runs[0]


def test_missing_validation_never_extends_and_retries_once(lab):
    """Timeout (or failed scoring): one retry at the same budget, then deferred; a resubmitted
    worker does not retry again."""
    wk, root, calls = lab
    for id_ in ("A3", "A6"):
        ms = root / "results" / f"monday_rubricR2_640_{id_}_s42_lane0" / "milestones"
        ms.mkdir(parents=True)
        (ms / "update_0020.pt").write_text("x")
    w = wk.Worker(0, "monday")
    w.rubric_insert()
    retries = [e for e in calls["evaluate"] if list(e["items"]) in (["rubricR2_640_A3"], ["rubricR2_640_A6"])]
    assert [list(e["items"]) for e in retries] == [["rubricR2_640_A3"], ["rubricR2_640_A6"]]
    assert gates(w) == {"rubric_gate_rubricR2_640_A3": "MISSING", "rubric_gate_rubricR2_640_A6": "MISSING"}
    assert all(e.get("action") == "deferred" for e in w.events if e["task"].startswith("rubric_gate_"))
    assert not [c for c in calls["train"] if "1280" in c["label"] or "2560" in c["label"] or c["id"] == "A6_perm"]
    assert not [c for c in calls["train"] if c["label"].startswith("rubricR1")]  # not blocked
    calls["evaluate"].clear()
    w2 = wk.Worker(0, "monday")
    w2.rubric_insert()  # resume
    assert not [e for e in calls["evaluate"] if list(e["items"]) in (["rubricR2_640_A3"], ["rubricR2_640_A6"])]
    assert set(gates(w2).values()) == {"MISSING"}


def test_retry_that_scores_lets_the_arms_go_on(lab):
    wk, root, calls = lab
    for id_ in ("A3", "A6"):
        ms = root / "results" / f"monday_rubricR2_640_{id_}_s42_lane0" / "milestones"
        ms.mkdir(parents=True)
        (ms / "update_0020.pt").write_text("x")

    def on_eval(split, seed, items):
        if list(items) in (["rubricR2_640_A3"], ["rubricR2_640_A6"]):  # the gate retry
            scored(root, split, seed, next(iter(items)), R=.1)
    calls["on_eval"] = on_eval
    w = wk.Worker(0, "monday")
    w.rubric_insert()
    assert gates(w)["rubric_gate_rubricR2_640_A3"] == "PASS"
    assert [c["id"] for c in calls["train"] if c["label"] == "rubricR2_1280"] == ["A3", "A6"]
    # 1280 has checkpoints nowhere on disk: MISSING without retry, so 2560 never starts.
    assert not [c for c in calls["train"] if c["label"] == "rubricR2_2560"]


def test_unsigned_or_unreadable_scores_are_missing(lab):
    wk, root, calls = lab
    scored(root, "validation", 42, "rubricR2_640_A3", R=.1, signed=False)  # legacy, unsigned
    scored(root, "validation", 42, "rubricR2_640_A6", R=.1)
    (root / "results/weekend/validation/s42_30s/rubricR2_640_A6/scores.json").write_text("{trunc")
    w = wk.Worker(0, "monday")
    w.rubric_insert()
    assert set(gates(w).values()) == {"MISSING"}
    assert not [c for c in calls["train"] if c["label"].startswith("rubric") and c["label"] != "rubricR2_640"]


def test_aborted_arm_is_a_failure_not_a_blocked_run(lab):
    wk, root, calls = lab
    tag = "monday_rubricR2_640_A6_s42_lane0"
    calls["refuse"].add(tag)
    (root / "results" / tag).mkdir(parents=True)
    (root / "results" / tag / "abort.json").write_text(json.dumps({"update": 9}))
    scored(root, "validation", 42, "rubricR2_640_A3", R=.1)
    w = wk.Worker(0, "monday")
    w.rubric_insert()
    assert not [c for c in calls["train"] if c["label"].startswith("rubricR1")]
    assert not [c for c in calls["train"] if c["label"].startswith("rubric") and c["label"] != "rubricR2_640"]
    stop = next(e for e in w.events if e["task"] == "rubric_stop")
    assert stop["gates"] == {"A3": "PASS", "A6": "FAIL"} and stop["before"] == 1280


def test_only_one_arm_done_is_never_extended_alone(lab):
    wk, root, calls = lab
    calls["refuse"].add("monday_rubricR2_640_A6_s42_lane0")  # out of time, no abort marker
    scored(root, "validation", 42, "rubricR2_640_A3", R=.3)
    wk.Worker(0, "monday").rubric_insert()
    assert [c["id"] for c in calls["train"] if c["label"] == "rubricR1_640"] == ["A3", "A6"]
    assert not [c for c in calls["train"] if c["label"] in ("rubricR2_1280", "rubricR2_2560")]
    assert not [c for c in calls["train"] if c["id"] == "A6_perm"]


def test_train_resume_skips_half_written_log_line(tmp_path, monkeypatch):
    """Worker.train reads the last complete train_log row when the tail line is cut."""
    import weekend_worker as wk

    monkeypatch.setattr(wk, "ROOT", tmp_path)
    monkeypatch.setattr(wk, "DIR", tmp_path / "results/weekend")
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/standard_nft.json").write_text((ROOT / "configs/standard_nft.json").read_text())
    out = tmp_path / "results/monday_x_A3_s42_lane0"
    out.mkdir(parents=True)
    (out / "train_log.jsonl").write_text(json.dumps({"update": 5}) + "\n" + '{"update": 6, "lo')

    class Done:
        returncode = 0

    monkeypatch.setattr(wk.subprocess, "run", lambda cmd, check=False: (done(tmp_path, out.name), Done())[1])
    w = wk.Worker(0, "monday")
    w.train_deadline = time.time() + 30 * 86400
    assert w.train("A3", "x", 42, 20) == out


def test_longer_budget_only_when_both_arms_fit(lab, monkeypatch):
    """At the measured rate, 1280 fits for the pair but 2560 does not: stop at 1280 (no unpaired run)."""
    wk, root, calls = lab
    for budget in (640, 1280):
        scored(root, "validation", 42, f"rubricR2_{budget}_A3", R=.2)
        scored(root, "validation", 42, f"rubricR2_{budget}_A6", R=.1)  # A6 behind: no placebo
    rate = 416.
    now = time.time()
    # Pair at 1280 needs 2*(1.15*416*20+600) = 20,336 s; at 2560 2*(1.15*416*40+600) = 39,472 s.
    monkeypatch.setattr(wk, "RUBRIC_DEADLINE", now + 30000)
    monkeypatch.setattr(wk.Worker, "rubric_rate", lambda self, config: rate)
    w = wk.Worker(0, "monday")
    w.rubric_insert()
    labels = [c["label"] for c in calls["train"] if c["label"].startswith("rubricR2")]
    assert labels == ["rubricR2_640", "rubricR2_640", "rubricR2_1280", "rubricR2_1280"]
    stop = next(e for e in w.events if e["task"] == "rubric_stop")
    assert stop["before"] == 2560 and stop["reason"] == "pair_does_not_fit"
    # Not even the pair at 1280 fits: stop before 1280.
    calls["train"].clear()
    monkeypatch.setattr(wk, "RUBRIC_DEADLINE", time.time() + 15000)
    w = wk.Worker(0, "monday")
    w.rubric_insert()
    assert not [c for c in calls["train"] if c["label"] in ("rubricR2_1280", "rubricR2_2560")]
    assert next(e for e in w.events if e["task"] == "rubric_stop")["before"] == 1280


def test_rubric_rate_uses_measured_640_runs(lab):
    wk, root, calls = lab
    w = wk.Worker(0, "monday")
    assert w.rubric_rate("r2") == wk.RUBRIC_RATE["r2"]
    log = root / "results/monday_rubricR2_640_A3_s42_lane0/train_log.jsonl"
    log.parent.mkdir(parents=True)
    log.write_text("".join(json.dumps({"update": i, "update_seconds": 416.}) + "\n" for i in range(1, 4)))
    assert w.rubric_rate("r2") == 416.


def test_pair_estimate_counts_only_rounds_left(lab, monkeypatch):
    """Resubmitted mid-1280: A3 1280 complete, A6 1280 at round 30 -> only 10 rounds are left."""
    wk, root, calls = lab
    for id_ in ("A3", "A6"):
        scored(root, "validation", 42, f"rubricR2_640_{id_}", R=.1)
    done(root, "monday_rubricR2_1280_A3_s42_lane0")
    log = root / "results/monday_rubricR2_1280_A6_s42_lane0/train_log.jsonl"
    log.parent.mkdir(parents=True)
    log.write_text("".join(json.dumps({"update": i}) + "\n" for i in range(21, 31)) + '{"upd')
    w = wk.Worker(0, "monday")
    assert w.rubric_left("A3", "rubricR2_1280", 40, 20) == 0
    assert w.rubric_left("A6", "rubricR2_1280", 40, 20) == 10
    assert w.rubric_left("A3", "rubricR2_2560", 80, 40) == 40
    monkeypatch.setattr(wk.Worker, "rubric_rate", lambda self, config: 416.)
    # 1.15*416*10+600 = 5,384 s fits in 6,000 s; a from-scratch pair (20,336 s) would not.
    monkeypatch.setattr(wk, "RUBRIC_DEADLINE", time.time() + 6000)
    w.rubric_insert()
    assert [c["id"] for c in calls["train"] if c["label"] == "rubricR2_1280"] == ["A3", "A6"]


class FakePilot:
    """subprocess.Popen stand-in for the matched pilot: exits with code, or hangs (timeout)."""
    started = []

    def __init__(self, cmd, start_new_session=False, code=0, hang=False):
        assert start_new_session and cmd[0] == "bash"
        self.cmd, self.pid, self.code, self.hang = cmd, 4242, code, hang
        FakePilot.started.append(self)

    def wait(self, timeout=None):
        if self.hang and timeout is not None:
            self.hang -= 1  # True = one timed-out wait; 2 = SIGTERM is ignored too
            raise __import__("subprocess").TimeoutExpired(self.cmd, timeout)
        return self.code


def pilot_script(root):
    script = root / "gradient_v2/run_matched_pilot.sh"
    script.parent.mkdir(parents=True, exist_ok=True)
    script.write_text("true\n")
    return script


def test_matched_pilot_runs_once_after_r2_640_before_1280(lab, monkeypatch):
    wk, root, calls = lab
    for budget in (640, 1280):
        scored(root, "validation", 42, f"rubricR2_{budget}_A3", R=.2)
        scored(root, "validation", 42, f"rubricR2_{budget}_A6", R=.1)
    script = pilot_script(root)
    FakePilot.started.clear()
    monkeypatch.setattr(wk.os, "killpg", lambda pid, sig: None)  # never signal a real process group
    monkeypatch.setattr(wk.subprocess, "Popen", lambda cmd, **kw: (calls["order"].append(("pilot",)), FakePilot(cmd, **kw))[1])
    w = wk.Worker(0, "monday")
    w.rubric_insert()
    assert [p.cmd for p in FakePilot.started] == [["bash", str(script)]]
    order = calls["order"]
    pilot = order.index(("pilot",))
    assert max(i for i, o in enumerate(order) if o[0] == "train" and "rubricR2_640" in o[1]) < pilot
    assert pilot < min(i for i, o in enumerate(order) if o[0] == "train" and "rubricR2_1280" in o[1])
    assert next(e for e in w.events if e["task"] == "matched_pilot")["status"] == "complete"
    assert json.loads((root / "results/weekend/operations/matched_pilot.json").read_text())["status"] == "complete"
    w2 = wk.Worker(0, "monday")  # resubmitted worker: never a second attempt
    w2.rubric_insert()
    assert len(FakePilot.started) == 1
    assert next(e for e in w2.events if e["task"] == "matched_pilot")["status"] == "already_attempted"


def test_matched_pilot_timeout_or_failure_never_blocks_r2(lab, monkeypatch):
    wk, root, calls = lab
    for id_ in ("A3", "A6"):
        scored(root, "validation", 42, f"rubricR2_640_{id_}", R=.1)
    pilot_script(root)
    killed = []
    monkeypatch.setattr(wk.os, "killpg", lambda pid, sig: killed.append((pid, sig)))
    monkeypatch.setattr(wk.subprocess, "Popen", lambda cmd, **kw: FakePilot(cmd, hang=True, **kw))
    w = wk.Worker(0, "monday")
    w.rubric_insert()
    ev = next(e for e in w.events if e["task"] == "matched_pilot")
    assert ev["status"] == "timeout" and ev["exit_code"] is None
    assert killed[0] == (4242, wk.signal.SIGTERM)  # the whole process group, then stragglers
    assert all(pid == 4242 for pid, sig in killed)
    assert [c["id"] for c in calls["train"] if c["label"] == "rubricR2_1280"] == ["A3", "A6"]
    # A failing pilot (nonzero exit) is recorded the same way and R2 goes on.
    (root / "results/weekend/operations/matched_pilot.json").unlink()
    calls["train"].clear()
    monkeypatch.setattr(wk.subprocess, "Popen", lambda cmd, **kw: FakePilot(cmd, code=3, **kw))
    w = wk.Worker(0, "monday")
    w.rubric_insert()
    assert next(e for e in w.events if e["task"] == "matched_pilot")["status"] == "failed"
    assert [c["id"] for c in calls["train"] if c["label"] == "rubricR2_1280"] == ["A3", "A6"]


def test_matched_pilot_skipped_without_script_or_time(lab, monkeypatch):
    wk, root, calls = lab
    w = wk.Worker(0, "monday")
    w.rubric_insert()
    assert next(e for e in w.events if e["task"] == "matched_pilot")["status"] == "skipped_missing_script"
    pilot_script(root)
    monkeypatch.setattr(wk, "RUBRIC_DEADLINE", time.time() + 1000)
    w = wk.Worker(0, "monday")
    w.rubric_insert()
    assert next(e for e in w.events if e["task"] == "matched_pilot")["status"] == "skipped_deadline"


def test_matched_pilot_survives_exited_group_and_launch_failure(lab, monkeypatch):
    wk, root, calls = lab
    for id_ in ("A3", "A6"):
        scored(root, "validation", 42, f"rubricR2_640_{id_}", R=.1)
    pilot_script(root)

    def gone(pid, sig):
        raise ProcessLookupError
    monkeypatch.setattr(wk.os, "killpg", gone)
    monkeypatch.setattr(wk.subprocess, "Popen", lambda cmd, **kw: FakePilot(cmd, hang=True, **kw))
    w = wk.Worker(0, "monday")
    w.rubric_insert()
    assert next(e for e in w.events if e["task"] == "matched_pilot")["status"] == "timeout"
    (root / "results/weekend/operations/matched_pilot.json").unlink()

    def no_bash(cmd, **kw):
        raise FileNotFoundError("bash")
    monkeypatch.setattr(wk.subprocess, "Popen", no_bash)
    calls["train"].clear()
    w = wk.Worker(0, "monday")
    w.rubric_insert()
    assert next(e for e in w.events if e["task"] == "matched_pilot")["status"].startswith("failed_to_start")
    assert [c["id"] for c in calls["train"] if c["label"] == "rubricR2_1280"] == ["A3", "A6"]


def test_matched_pilot_sigkill_when_sigterm_is_ignored(lab, monkeypatch):
    wk, root, calls = lab
    pilot_script(root)
    killed = []
    monkeypatch.setattr(wk.os, "killpg", lambda pid, sig: killed.append(sig))
    monkeypatch.setattr(wk.subprocess, "Popen", lambda cmd, **kw: FakePilot(cmd, hang=2, **kw))
    w = wk.Worker(0, "monday")
    w.matched_pilot()
    assert killed[:2] == [wk.signal.SIGTERM, wk.signal.SIGKILL]
    assert next(e for e in w.events if e["task"] == "matched_pilot")["status"] == "timeout"
