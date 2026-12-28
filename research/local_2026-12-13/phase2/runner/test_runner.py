"""Tests for runner.py: success, failure isolation, timeout, stale heartbeat, retry, dependency
blocking, PID-based waiting despite a same-script decoy, runner interruption (adopt live child /
rerun dead child), skip of completed jobs, GPU deferral when the lock belongs to someone else.
Run: python runner/test_runner.py   (about 40 s; uses a temp dir, never the real lock file)."""
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import psutil

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import runner as R  # noqa: E402

PY = sys.executable
JOB = """
import os, sys, time
sys.path.insert(0, r'%s')
from jobkit import hb, finish
mode, secs = sys.argv[1], float(sys.argv[2])
if mode == 'counter':
    c = __import__('pathlib').Path(sys.argv[3]); n = int(c.read_text()) + 1 if c.exists() else 1
    c.write_text(str(n))
    if n == 1: sys.exit(5)
t0 = time.time()
while time.time() - t0 < secs:
    if mode != 'silent': hb('tick', every=0.2)
    time.sleep(0.1)
if mode == 'fail': sys.exit(3)
finish()
""" % HERE


def setup(tmp, jobs):
    s = Path(tmp) / "job.py"
    s.write_text(JOB, encoding="utf-8")
    q = Path(tmp) / "queue.json"
    for j in jobs:
        j["cmd"] = [PY, str(s)] + j.pop("args")
        j.setdefault("timeout_s", 30)
    q.write_text(json.dumps({"jobs": jobs}), encoding="utf-8")
    return q


def st(tmp, name):
    return json.loads((Path(tmp) / "state" / f"{name}.json").read_text(encoding="utf-8"))


def main():
    R.LOCK = Path(tempfile.mkdtemp()) / "lock.json"  # never touch the real lock in tests
    passed = []

    with tempfile.TemporaryDirectory() as tmp:
        cnt = str(Path(tmp) / "cnt")
        q = setup(tmp, [
            {"name": "ok", "args": ["run", "0.3"]},
            {"name": "fail", "args": ["fail", "0.2"]},
            {"name": "after_fail", "args": ["run", "0.1"], "after": ["fail"]},
            {"name": "timeout", "args": ["run", "30"], "timeout_s": 2},
            {"name": "stale", "args": ["silent", "30"], "heartbeat_s": 2},
            {"name": "retry", "args": ["counter", "0.1", cnt], "retries": 1},
            {"name": "after_ok", "args": ["run", "0.1"], "after": ["ok"]},
        ])
        t0 = time.time()
        summary = R.Runner(q, Path(tmp) / "state", 0.1).loop()
        el = time.time() - t0
        assert summary == {"ok": "ok", "fail": "failed", "after_fail": "blocked", "timeout": "timeout",
                           "stale": "stale", "retry": "ok", "after_ok": "ok"}, summary
        assert st(tmp, "fail")["exit_code"] == 3
        assert st(tmp, "retry")["attempts"] == 2
        for n in ("timeout", "stale"):
            s = st(tmp, n)
            assert not R.alive(s["pid"], s["ctime"]), f"{n} not killed"
        assert el < 15, el
        passed.append(f"isolation/timeout/stale/retry/deps ({el:.1f}s)")
        # rerun: completed jobs are skipped, failed ones retried
        summary2 = R.Runner(q, Path(tmp) / "state", 0.1).loop()
        assert st(tmp, "ok")["attempts"] == 1 and summary2["ok"] == "ok"
        passed.append("skip completed on rerun")

    with tempfile.TemporaryDirectory() as tmp:  # PID waiting with a decoy running the same script
        q = setup(tmp, [{"name": "real", "args": ["run", "1"]}])
        script = json.loads(q.read_text())["jobs"][0]["cmd"][1]
        decoy = subprocess.Popen([PY, script, "silent", "20"])
        t0 = time.time()
        R.Runner(q, Path(tmp) / "state", 0.1).loop()
        el = time.time() - t0
        decoy.kill()
        assert st(tmp, "real")["status"] == "ok" and el < 6, el
        passed.append(f"PID wait ignores same-script decoy ({el:.1f}s)")

    for kill_child in (False, True):  # runner killed mid-job
        with tempfile.TemporaryDirectory() as tmp:
            q = setup(tmp, [{"name": "long", "args": ["run", "4"]}, {"name": "next", "args": ["run", "0.1"]}])
            r = subprocess.Popen([PY, str(HERE / "runner.py"), str(q), "--poll", "0.1"],
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            time.sleep(1.5)
            s = st(tmp, "long")
            assert s["status"] == "running"
            if kill_child:
                R.kill_tree(r.pid, psutil.Process(r.pid).create_time())
            else:
                r.kill()
            r.wait()
            time.sleep(0.3)
            assert R.alive(s["pid"], s["ctime"]) != kill_child
            summary = R.Runner(q, Path(tmp) / "state", 0.1).loop()
            assert summary == {"long": "ok", "next": "ok"}, summary
            a = st(tmp, "long")["attempts"]
            assert a == (2 if kill_child else 1), a
            passed.append("interrupted runner: " + ("dead child rerun" if kill_child else "live child adopted"))

    with tempfile.TemporaryDirectory() as tmp:  # GPU job deferred when Codex holds the lock
        R.LOCK.write_text(json.dumps({"owner": "codex"}))
        q = setup(tmp, [{"name": "gpu", "args": ["run", "0.1"], "gpu": True}, {"name": "cpu", "args": ["run", "0.1"]}])
        summary = R.Runner(q, Path(tmp) / "state", 0.1).loop()
        assert summary == {"gpu": "deferred", "cpu": "ok"}, summary
        assert json.loads(R.LOCK.read_text())["owner"] == "codex"
        R.LOCK.write_text(json.dumps({"owner": "none"}))
        summary = R.Runner(q, Path(tmp) / "state", 0.1).loop()
        assert summary["gpu"] == "ok" and json.loads(R.LOCK.read_text())["owner"] == "none"
        passed.append("GPU deferral + lock take/release")

    print("ALL PASSED:", *passed, sep="\n  ")


if __name__ == "__main__":
    main()
