import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from lambda_schedule import dev_trigger_update, lambda_from_history  # noqa: E402

RES = Path(__file__).resolve().parents[1] / "results"


def test_none_spec_is_identity():
    assert lambda_from_history(500, [1e-4] * 500, None, 1.0) == 1.0


def test_switch_and_linear():
    s = {"kind": "switch", "at": 320, "after": 0.0}
    assert lambda_from_history(319, [], s, 1.0) == 1.0
    assert lambda_from_history(320, [], s, 1.0) == 0.0
    l = {"kind": "linear", "start": 320, "span": 80, "after": 0.0}
    assert lambda_from_history(300, [], l, 1.0) == 1.0
    assert lambda_from_history(360, [], l, 1.0) == pytest.approx(0.5)
    assert lambda_from_history(400, [], l, 1.0) == 0.0
    assert lambda_from_history(600, [], l, 1.0) == 0.0


def test_dev_trigger_is_causal_and_resume_safe():
    dev = [1e-4] * 200 + [1e-3] * 440
    spec = {"kind": "dev_trigger", "k": 4.0, "span": 80, "after": 0.0}
    t = dev_trigger_update(dev)
    assert t is not None and 200 < t < 260
    # the lambda for update u must not depend on deviations logged at or after u
    for u in (150, t - 1, t, t + 40, 639):
        a = lambda_from_history(u, dev, spec, 1.0)
        b = lambda_from_history(u, dev[:u] + [9.9] * (640 - u), spec, 1.0)
        assert a == b
    assert lambda_from_history(t - 1, dev, spec, 1.0) == 1.0
    assert lambda_from_history(t + 40, dev, spec, 1.0) == pytest.approx(0.5)
    assert lambda_from_history(t + 80, dev, spec, 1.0) == 0.0


def test_flat_deviation_never_triggers_and_none_entries_are_skipped():
    assert dev_trigger_update([2e-4] * 640) is None
    dev = [2e-4] * 640
    dev[100] = None
    assert dev_trigger_update(dev) is None


def test_max_at_forces_trigger():
    spec = {"kind": "dev_trigger", "k": 4.0, "span": 0, "after": 0.0, "max_at": 320}
    assert lambda_from_history(319, [2e-4] * 319, spec, 1.0) == 1.0
    assert lambda_from_history(320, [2e-4] * 320, spec, 1.0) == 0.0


@pytest.mark.skipif(not (RES / "all_dev_budget2560.json").exists(), reason="overnight logs not present")
def test_matches_offline_e9_on_real_logs():
    """The patch must reproduce the offline E9 trigger (EMA convention, baseline window)."""
    D = json.loads((RES / "all_dev_budget2560.json").read_text())
    E9 = json.loads((RES / "e9_triggers.json").read_text())
    for seed, v in E9["per_seed"].items():
        run = next(k for k in D if k.startswith("monday_budget2560_A6_s%s_" % seed))
        dev = [row[1] for row in D[run][:640]]
        t = dev_trigger_update(dev)
        # E9 indexes updates from 0; train_log 'update' is 1-based
        assert t - 1 == v["triggers"]["dev_x4"], (seed, t, v["triggers"]["dev_x4"])
