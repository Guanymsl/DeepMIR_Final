"""Tests: the streaming monitor equals the offline T1 rule on every logged 2560 run, and resume is exact.
Run: python patches/test_drift_trigger_monitor.py"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "scripts"))
from drift_trigger_monitor import DriftTrigger, tail_body_gap  # noqa: E402
import t1_trigger_cv as T  # noqa: E402

CFG = (0.9, 40, 2, 25, "dev_and_gap0.3")


def stream(dev, gap, cut=None):
    mon, first = DriftTrigger(), None
    for u in range(len(dev)):
        if cut is not None and u == cut:  # simulate checkpoint + resume through JSON
            mon = DriftTrigger.from_state(json.loads(json.dumps(mon.state())))
        out = mon.update(u, dev[u], gap[u])
        if out["fire"] and first is None:
            first = u
    assert first == mon.fired_at
    return first


def main():
    runs, _ = T.load()
    n = fired = 0
    for (arm, seed), v in sorted(runs.items()):
        dev, _, gap = v["sig"]
        ref = T.fire((dev, None, gap), CFG)
        got = stream(dev, gap)
        assert got == ref, (arm, seed, got, ref)
        assert stream(dev, gap, cut=137) == ref and stream(dev, gap, cut=41) == ref
        g0 = tail_body_gap(v["r"][0])
        assert abs(g0 - gap[0]) < 1e-9
        n += 1; fired += ref is not None
    try:
        DriftTrigger().update(1, 0.0, 0.0); raise SystemExit("accepted a skipped update")
    except ValueError:
        pass
    print(f"ok: streaming == offline rule on {n} runs ({fired} fire), resume exact at u=41 and u=137")
    print("ALL PASSED")


if __name__ == "__main__":
    main()
