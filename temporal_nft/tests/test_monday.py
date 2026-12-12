import json
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


@pytest.fixture
def lab(tmp_path, monkeypatch):
    """Worker module pointed at a temporary results tree, with train/evaluate recorded."""
    import weekend_worker as wk

    monkeypatch.setattr(wk, "ROOT", tmp_path)
    monkeypatch.setattr(wk, "DIR", tmp_path / "results/weekend")
    calls = {"train": [], "evaluate": [], "refuse": set()}

    def train(self, id_, label, seed, updates, *, parent=None, milestones=(), method=None,
              placebo=None, overrides=None, **_):
        tag = f"{self.prefix}_{label}_{id_}_s{seed}_lane{self.lane}"
        calls["train"].append(dict(tag=tag, id=id_, updates=updates, parent=parent,
                                   milestones=tuple(milestones), method=method, placebo=placebo,
                                   overrides=overrides))
        return None if tag in calls["refuse"] else tmp_path / "results" / tag

    def evaluate(self, seed, items, split="validation", duration=30):
        calls["evaluate"].append(dict(seed=seed, split=split, items=dict(items)))

    monkeypatch.setattr(wk.Worker, "train", train)
    monkeypatch.setattr(wk.Worker, "evaluate", evaluate)
    return wk, tmp_path, calls


def done(root, tag):
    (root / "results" / tag).mkdir(parents=True, exist_ok=True)
    (root / "results" / tag / "summary.json").write_text("{}")


def scored(root, split, seed, label, R=0.):
    fold = root / "results/weekend" / split / f"s{seed}_30s" / label
    fold.mkdir(parents=True, exist_ok=True)
    (fold / "scores.json").write_text(json.dumps({"paired_delta": {"R": R}}))


def test_monday_worker_prefix_and_deadlines():
    from weekend_worker import (BLITZ_TRAIN_DEADLINE, EVAL_DEADLINE, MONDAY_EVAL_DEADLINE,
                                MONDAY_TRAIN_DEADLINE, TRAIN_DEADLINE, Worker)

    w = Worker(1, "monday")
    assert w.prefix == "monday" and w.identity == "lane1_monday"
    assert (w.train_deadline, w.eval_deadline) == (MONDAY_TRAIN_DEADLINE, MONDAY_EVAL_DEADLINE)
    assert TRAIN_DEADLINE < MONDAY_TRAIN_DEADLINE < MONDAY_EVAL_DEADLINE < BLITZ_TRAIN_DEADLINE
    assert Worker(1, "fill").eval_deadline == EVAL_DEADLINE and Worker(0, "blitz").prefix == "blitz"


def test_phase_a_extends_formal_runs_and_keeps_fill_labels_free(lab):
    wk, root, calls = lab
    for id_ in ("A1", "A5", "A6"):
        done(root, f"formal_{id_}_s42_lane0")
    for id_ in wk.MAIN:
        done(root, f"weekend_budget2560_{id_}_s42_lane0")
    wk.Worker(0, "monday").monday_long()

    trains = {c["tag"]: c for c in calls["train"]}
    for id_ in ("A6", "A5"):
        c = trains[f"monday_budget2560_{id_}_s42_lane0"]
        assert (c["parent"], c["updates"], c["milestones"]) == (f"formal_{id_}_s42_lane0", 640, (320, 640))
    assert not [c for c in calls["train"] if "decay2" in c["tag"]]  # lane 0 keeps its DDPO slot
    rates = {c["overrides"]["learning_rate"] for c in calls["train"] if c["id"] == "A1"}
    assert rates == {1e-4, 3e-4}
    assert all(c["updates"] == 160 and c["parent"] is None for c in calls["train"] if c["id"] == "A1")

    validation = [e for e in calls["evaluate"] if e["split"] == "validation"]
    labels = set().union(*(e["items"] for e in validation))
    assert {"budget1280_A6", "budget2560_A6", "budget1280_A5", "budget2560_A5", "formal640_A1",
            "ddpo_lr1e-4_A1", "ddpo_lr3e-4_A1"} == labels
    milestone = validation[0]["items"]["budget1280_A6"]
    assert milestone.parts[-2:] == ("milestones", "update_0320.pt")

    (test,) = [e for e in calls["evaluate"] if e["split"] == "test"]
    assert set(test["items"]) == {"budget2560_A3", "budget2560_A7", "budget2560_B1",
                                  "budget2560_A5", "budget2560_A6"}
    assert test["items"]["budget2560_A3"].parent.name == "weekend_budget2560_A3_s42_lane0"


def test_phase_a_other_lanes_add_official_decay_schedule(lab):
    wk, root, calls = lab
    done(root, "formal_A6_s43_lane1")
    wk.Worker(1, "monday").monday_long()
    assert [c["tag"] for c in calls["train"]] == [
        "monday_budget2560_A6_s43_lane1", "monday_decay2_640_A3_s43_lane1", "monday_decay2_640_A6_s43_lane1"]
    for c in calls["train"][1:]:
        assert (c["updates"], c["parent"], c["overrides"]) == (160, None, {"old_decay_type": 2})
        assert c["milestones"] == (40, 80, 120, 160) and c["method"] is None
    assert [e["split"] for e in calls["evaluate"]] == ["validation", "validation", "test"]
    decay = calls["evaluate"][1]["items"]
    assert set(decay) == {"formal640_A6", "decay2_640_A3", "decay2_640_A6"}
    assert decay["formal640_A6"].parent.name == "formal_A6_s43_lane1"
    assert decay["decay2_640_A6"].parent.name == "monday_decay2_640_A6_s43_lane1"
    labels = [label for e in calls["evaluate"] if e["split"] == "validation" for label in e["items"]]
    assert len(labels) == len(set(labels))


def test_phase_b_pairs_arms_per_seed(lab, monkeypatch):
    wk, root, calls = lab
    monkeypatch.setattr(wk, "FILL_SEEDS", (47, 48, 49, 50))
    for seed in (45, 47):  # seed 50 never ran in the fill, so its 640-sample A3 is trained here
        done(root, f"weekend_confirm640_A3_s{seed}_lane0")
    worker = wk.Worker(0, "monday")
    worker.train_deadline = worker.eval_deadline = time.time() + 1e7
    assert worker.monday_seeds() == [45, 47, 50]
    worker.monday_seeds_round()

    trains = {c["tag"]: c for c in calls["train"]}
    assert len(calls["train"]) == len(trains) == 5 + 5 + 6
    assert "monday_confirm640_A3_s47_lane0" not in trains
    assert trains["monday_budget2560_A3_s47_lane0"]["parent"] == "weekend_confirm640_A3_s47_lane0"
    fresh = trains["monday_confirm640_A3_s50_lane0"]
    assert (fresh["updates"], fresh["parent"], fresh["milestones"]) == (160, None, (40, 80, 120, 160))
    assert trains["monday_budget2560_A3_s50_lane0"]["parent"] == "monday_confirm640_A3_s50_lane0"
    short = trains["monday_confirm640_A6_s47_lane0"]
    assert (short["updates"], short["parent"], short["method"], short["placebo"]) == (
        160, None, "double_centered", "none")
    long = trains["monday_budget2560_A6_perm_s47_lane0"]
    assert long["parent"] == "monday_confirm640_A6_perm_s47_lane0"
    assert (long["method"], long["placebo"], long["updates"]) == ("double_centered", "temporal_permutation", 640)
    tests = {e["seed"]: e["items"] for e in calls["evaluate"] if e["split"] == "test"}
    assert list(tests) == [45, 47, 50]
    for items in tests.values():
        assert set(items) == {"A3", "confirm640_A6", "budget2560_A3", "budget2560_A6", "budget2560_A6_perm"}
        assert not {"A6", "A7", "B1"} & set(items)
    assert tests[47]["A3"].parent.name == "weekend_confirm640_A3_s47_lane0"
    assert tests[50]["A3"].parent.name == "monday_confirm640_A3_s50_lane0"
    assert tests[47]["confirm640_A6"].parent.name == "monday_confirm640_A6_s47_lane0"


def test_phase_b_skips_a6_arms_when_a3_cannot_extend(lab, monkeypatch):
    wk, root, calls = lab
    monkeypatch.setattr(wk, "FILL_SEEDS", (47, 48, 49, 50))
    for seed in (45, 47):
        done(root, f"weekend_confirm640_A3_s{seed}_lane0")
    calls["refuse"].add("monday_budget2560_A3_s45_lane0")  # e.g. a refused fork
    worker = wk.Worker(0, "monday")
    worker.train_deadline = worker.eval_deadline = time.time() + 1e7
    worker.monday_seeds_round()
    s45 = [c["tag"] for c in calls["train"] if "_s45_" in c["tag"]]
    assert s45 == ["monday_budget2560_A3_s45_lane0"]
    assert [e["seed"] for e in calls["evaluate"]] == [47, 50]


def test_seed_cost_counts_only_unfinished_runs_and_unscored_labels(lab):
    wk, root, _ = lab
    worker = wk.Worker(1, "monday")
    rate = 1.15 * worker.last_rate
    arms = ("A3", "A6", "A6_perm")
    train, score = worker.monday_seed_cost(57, arms, reuse=False)
    assert train == pytest.approx(rate * (160 + 480 + 2 * 640))
    assert score == pytest.approx(rate * wk.MONDAY_TEST_LABEL_UPDATES * 6)
    train, score = worker.monday_seed_cost(48, arms, reuse=True)
    assert train == pytest.approx(rate * (480 + 2 * 640))
    for tag in ("budget2560_A3", "confirm640_A6", "budget2560_A6", "confirm640_A6_perm", "budget2560_A6_perm"):
        label, id_ = tag.split("_", 1)
        done(root, f"monday_{label}_{id_}_s48_lane1")
    for label in ("base", "A3", "budget2560_A3", "budget2560_A6", "budget2560_A6_perm", "confirm640_A6"):
        scored(root, "test", 48, label)
    assert worker.monday_seed_cost(48, arms, reuse=True) == (0, 0)


def test_finished_seed_is_still_scored_close_to_the_deadline(lab, monkeypatch):
    wk, root, calls = lab
    monkeypatch.setattr(wk, "FILL_SEEDS", (47, 48, 49))
    done(root, "weekend_confirm640_A3_s49_lane2")
    for tag in ("budget2560_A3", "confirm640_A6", "budget2560_A6", "confirm640_A6_perm", "budget2560_A6_perm"):
        label, id_ = tag.split("_", 1)
        done(root, f"monday_{label}_{id_}_s49_lane2")
    worker = wk.Worker(2, "monday")
    worker.train_deadline = worker.eval_deadline = time.time() + 60
    worker.monday_seeds_round()
    (test,) = calls["evaluate"]
    assert test["seed"] == 49 and len(test["items"]) == 5


def test_phase_b_drops_a6_after_collapse_evidence(lab, monkeypatch):
    wk, root, calls = lab
    monkeypatch.setattr(wk, "FILL_SEEDS", (47, 48, 49))
    done(root, "weekend_confirm640_A3_s49_lane2")
    worker = wk.Worker(2, "monday")
    worker.train_deadline = worker.eval_deadline = time.time() + 1e7
    assert worker.a6_collapse() == []

    scored(root, "validation", 43, "budget2560_A6", R=-.5)
    assert worker.a6_collapse() == [{"seed": 43, "validation_R": -.5}]
    worker.monday_seeds_round()
    assert [c["tag"] for c in calls["train"]] == ["monday_budget2560_A3_s49_lane2"]


def test_collapse_reads_reference_deviation_of_extension_updates(lab):
    wk, root, _ = lab
    run = root / "results/monday_budget2560_A6_s42_lane0"
    run.mkdir(parents=True)
    early = [{"update": u, "reference_deviation": 1.} for u in range(1, 161)]
    calm = [{"update": u, "reference_deviation": 2e-4} for u in range(161, 300)]
    (run / "train_log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in early + calm) + '{"upd')
    assert wk.Worker.a6_collapse() == []  # pre-extension rows and a partial line are ignored
    blown = [{"update": u, "reference_deviation": .3} for u in range(300, 400)]
    (run / "train_log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in calm + blown))
    (reason,) = wk.Worker.a6_collapse()
    assert reason["run"] == run.name and reason["reference_deviation"] > wk.MONDAY_COLLAPSE_DEVIATION


def test_phase_b_skips_a_seed_that_cannot_finish(lab):
    wk, root, calls = lab
    done(root, "weekend_confirm640_A3_s45_lane0")
    worker = wk.Worker(0, "monday")
    worker.train_deadline = time.time() + 3600
    worker.monday_seeds_round()
    assert calls["train"] == [] and calls["evaluate"] == []


def _record(**hashes):
    return {"gpu": "RTX", "torch": "2", "config": {}, "git_provenance": {"commit": "f" * 40},
            "source_hashes": {"scripts/train.py": "t", "tnft/credit.py": "c", "tnft/ddpo.py": "d", **hashes}}


def test_fork_check_ignores_ddpo_source_only_for_nft():
    from train import fork_mismatch

    current = _record()
    formal = _record(**{"scripts/train.py": "old", "tnft/ddpo.py": "old"})
    formal["git_provenance"]["commit"] = "12f754f1f209" + "0" * 28
    args = ({}, {}, 160, 160, 640)
    assert fork_mismatch(formal, current, *args, "formal_A6_s42_lane0", "double_centered") is None
    assert fork_mismatch(formal, current, *args, "formal_A1_s42_lane0", "ddpo") == "source hashes"
    fill = _record(**{"tnft/ddpo.py": "old"})
    fill["git_provenance"]["commit"] = "2a038514901c" + "0" * 28
    assert fork_mismatch(fill, current, *args, "weekend_confirm640_A3_s47_lane0", "standard") is None
    first = _record(**{"tnft/ddpo.py": "old"})
    first["git_provenance"]["commit"] = "85fe719dc45a" + "0" * 28
    assert fork_mismatch(first, current, *args, "weekend_confirm640_A3_s45_lane0", "standard") is None
    unknown = _record(**{"scripts/train.py": "old", "tnft/ddpo.py": "old"})
    unknown["git_provenance"]["commit"] = "38b0e22c9ff2" + "0" * 28
    assert fork_mismatch(unknown, current, *args, "weekend_x", "standard") == "source revision"
    assert fork_mismatch(fill, current, *args, "monday_confirm640_A6_s47_lane0", "standard") == "source revision"
    credit = _record(**{"tnft/credit.py": "old"})
    credit["git_provenance"]["commit"] = fill["git_provenance"]["commit"]
    assert fork_mismatch(credit, current, *args, "weekend_confirm640_A3_s47_lane0", "standard") == "source hashes"
    same = _record()
    assert fork_mismatch(same, current, *args, "monday_confirm640_A6_s47_lane0", "double_centered") is None
    assert fork_mismatch(same, current, {"seed": 1}, {"seed": 2}, 160, 160, 640, "x", "standard") == "config"
    assert fork_mismatch(same, current, {}, {}, 160, 160, 160, "x", "standard") == "budget"
    assert fork_mismatch(same, dict(current, gpu="other"), *args, "x", "standard") == "run record"
