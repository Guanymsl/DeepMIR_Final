"""Tests of the fix-verification notes (FIX_VERIFICATION.md N1-N6) and of the XM-scoring-off mode. Fake Slurm,
synthetic trees; Linux (fcntl). NOT results."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
AUTO = HERE.parent
sys.path.insert(0, str(AUTO))
sys.path.insert(0, str(HERE))

import runner as RN                              # noqa: E402
import test_review_fixes as RF                   # noqa: E402  (module import: its classes are not re-collected)


class NoSlurm:
    """Any Slurm call is a test failure."""

    def __getattr__(self, name):
        raise AssertionError(f"Slurm call {name} made with XM scoring off")


class TestXMOff(RF.XMBase):
    def test_default_off_makes_no_slurm_call(self):
        env = {k: v for k, v in self.env.items() if k != "E4AUTO_XM_SCORING"}
        cfg = RN.Config(env)
        self.assertFalse(cfg.xm_scoring)
        r = RN.Runner(cfg, slurm=NoSlurm(), clock=lambda: self.now[0], sleep=self._sleep)
        self.sft_pair()
        for _ in range(3):
            r.tick()
            self.advance(10 ** 5)
        t = self.task()
        self.assertEqual(t["status"], "OFF")
        self.assertIn("no Slurm call", t["reason"])
        self.assertEqual(self.index()["tasks"]["pairing_audit"]["status"], "DONE")    # the audit still runs
        self.assertFalse(RN.Config(dict(env, E4AUTO_XM_SCORING="yes")).xm_scoring)   # only "1" turns it on

    def test_switched_off_with_a_recorded_job_watches_but_never_submits(self):
        r = self.runner()
        r.tick()
        jid = self.task()["job"]["id"]
        r2 = self.runner(E4AUTO_XM_SCORING="0")
        self.finish(1)
        r2.tick()                                                         # collected, then OFF
        r2.tick()
        self.assertEqual(self.slurm.n("sbatch"), 1)
        self.assertEqual(self.task()["status"], "OFF")
        self.assertNotIn(jid, self.slurm.jobs)


class TestNotes(RF.XMBase):
    def test_n1_retry_file_that_cannot_be_removed_clears_nothing(self):
        r = self.runner()
        for _ in range(RN.MAX_ATTEMPTS):
            r.tick()
            self.finish(97)
            r.tick()
        self.assertEqual(self.task()["status"], "BLOCKED")
        (self.base / "RETRY_XM").mkdir()                                  # unlink fails (a directory)
        for _ in range(10):
            self.advance(10 ** 5)
            r.tick()
        t = self.task()
        self.assertEqual(t["status"], "BLOCKED")
        self.assertIn("cannot be removed", t["reason"])
        self.assertEqual(self.slurm.n("sbatch"), RN.MAX_ATTEMPTS)
        self.assertEqual(sum(t["attempts"].values()), RN.MAX_ATTEMPTS)    # counters kept
        (self.base / "RETRY_XM").rmdir()
        (self.base / "RETRY_XM").write_text("")
        r.tick()
        self.assertEqual(self.slurm.n("sbatch"), RN.MAX_ATTEMPTS + 1)     # a removable file clears once
        self.assertFalse((self.base / "RETRY_XM").exists())

    def test_n3_poll_floor(self):
        for v in ("0", "-5", "10"):
            self.assertEqual(RN.Config(dict(self.env, E4AUTO_POLL_S=v)).poll, RN.MIN_POLL_S)
        self.assertEqual(RN.Config(dict(self.env, E4AUTO_POLL_S="900")).poll, 900)

    def test_n4a_malformed_pending_line_blocks_submission(self):
        s = RN.Slurm("u")
        s._run = lambda args: "5|ctl|nodeA|8|48G|gres/gpu:1|Resources\ngarbage-line\n"
        pend = s.pending_on_node("nodeA")
        self.assertEqual(len(pend), 2)
        self.assertIsNone(pend[1]["cpus"])
        self.slurm.other_pending = pend
        ok, why = self.runner().node_ready()
        self.assertFalse(ok)
        self.assertIn("could not parse", why)

    def running(self):
        r = self.runner()
        r.tick()
        self.assertEqual(self.task()["status"], "RUNNING")
        return r

    def test_n4b_unparsable_pending_job_while_running_yields(self):
        r = self.running()
        self.slurm.other_pending = [{"id": "?", "name": "", "cpus": None, "mem_mb": None, "gpu": True,
                                     "pinned": False, "reason": "", "malformed": "garbage"}]
        r.xm_check()
        self.assertEqual(self.slurm.n("scancel"), 1)
        self.assertIn("fail safe", self.task()["reason"])

    def test_n4b_unparsable_gres_while_running_yields(self):
        r = self.running()
        self.slurm.node = dict(self.slurm.node, gres_ok=False)
        self.slurm.other_pending = [{"id": "8", "name": "ctl", "cpus": 1, "mem_mb": 1, "gpu": True, "pinned": True,
                                     "reason": "Resources"}]
        r.xm_check()
        self.assertEqual(self.slurm.n("scancel"), 1)
        self.assertIn("Gres", self.task()["reason"])
        s = RN.Slurm("u")
        s._run = lambda args: "CPUAlloc=0 CPUTot=4 RealMemory=1000 AllocMem=0 State=IDLE Gres=gpu:weird\n"
        self.assertFalse(s.node_info("n")["gres_ok"])

    def test_n4b_repeated_slurm_failures_while_running_yield(self):
        r = self.running()
        self.slurm.fail.add("scontrol")                                   # node_info fails
        r.xm_check()
        self.assertEqual(self.slurm.n("scancel"), 0)                      # one failure: wait
        r.xm_check()
        self.assertEqual(self.slurm.n("scancel"), 1)                      # two in a row: cancel our job
        self.slurm.fail.discard("scontrol")
        r.xm_check()                                                      # gone, no receipt: transient, not a failure
        t = self.task()
        self.assertFalse(t.get("attempts"))
        self.assertEqual(t["last_result"]["status"], "YIELDED")

    def test_n4b_squeue_failures_on_our_job_cancel_it(self):
        r = self.running()
        self.slurm.fail.add("jobstate")
        r.xm_check()
        r.xm_check()
        self.assertEqual(self.slurm.n("scancel"), 1)

    def test_n2_hold_still_watches_and_loop_end_cancels(self):
        r = self.running()
        (self.base / "HOLD").write_text("")
        self.slurm.node = {"state": "MIXED", "cpus_free": 3, "mem_free_mb": 60000, "gpus": 1, "partitions": []}
        self.slurm.other_pending = [{"id": "77", "name": "ctl", "cpus": 4, "mem_mb": 8000, "gpu": False,
                                     "pinned": True, "reason": "Resources"}]
        r.tick()                                                          # HOLD: tasks skipped, the job still watched
        self.assertEqual(self.index()["tasks"]["runner"]["status"], "HOLD")
        self.assertEqual(self.slurm.n("scancel"), 1)
        (self.base / "HOLD").unlink()
        self.slurm.other_pending = []
        r2 = self.runner()
        n = {"tick": 0}
        real = r2.tick

        def tick():
            n["tick"] += 1
            return real() if n["tick"] <= 3 else False
        r2.tick = tick
        self.advance(10 ** 5)
        r2.loop()                                                         # collects, resubmits, then ends
        self.assertEqual(self.slurm.n("sbatch"), 2)
        self.assertEqual(self.slurm.n("scancel"), 2)                      # the loop's end cancelled its own job
        self.assertEqual(self.slurm.jobs, {})
        self.assertIn("the loop ended", self.task()["job"]["yielded"])

    @unittest.skipUnless(shutil.which("ionice") and Path("/usr/bin/python3").exists(), "needs ionice + python3")
    def test_n5_job_rechecks_the_scorer(self):
        ran = {}

        def run_job(jid, args):
            (self.code / RN.XM_SCORER_REL).write_text("# swapped after submission\n")
            env = dict(os.environ, SLURM_JOB_ID=jid, PATH="/usr/bin:/bin")
            ran["rc"] = subprocess.run(["bash", args[-1]], env=env, capture_output=True, text=True, timeout=120)
            self.slurm.jobs.pop(jid, None)
        self.slurm.on_submit = run_job
        r = self.runner()
        r.tick()
        self.assertEqual(ran["rc"].returncode, 0, ran["rc"].stderr)
        r.tick()
        t = self.task()
        self.assertEqual(t["last_result"]["status"], "FAILED")
        self.assertIn("scorer differs", t["last_result"]["why"])
        self.assertEqual(sum(t["attempts"].values()), 1)

    def test_n6_uninstall_reads_the_job_after_stop(self):
        td = self.base.parent / "fakebin"
        td.mkdir()
        canc = self.base.parent / "scancel.txt"
        (td / "crontab").write_text("#!/bin/sh\n[ \"$1\" = -l ] && exit 1\nexit 0\n")
        (td / "scancel").write_text('#!/bin/sh\necho "$@" >> "$FAKE_SCANCEL"\n')
        for f in ("crontab", "scancel"):
            (td / f).chmod(0o755)
        (self.base / "out").mkdir(parents=True, exist_ok=True)
        (self.base / "out" / "INDEX.json").write_text(json.dumps({"tasks": {"xm_score": {"job": {"id": "321"}}}}))
        env = dict(os.environ, PATH=f"{td}:/usr/bin:/bin", FAKE_SCANCEL=str(canc), E4AUTO_BASE=str(self.base),
                   USER="tester")
        r = subprocess.run(["bash", str(AUTO / "uninstall.sh"), "--yes"], env=env, capture_output=True, text=True,
                           timeout=120)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        out = r.stdout
        self.assertLess(out.index("no instance file"), out.index("cancelled own XM job 321"))
        self.assertEqual(canc.read_text().split(), ["--name=e4auto-xm", "--user=tester", "321"])
        self.assertEqual(RN.main.__code__.co_argcount, 1)
        with unittest.mock.patch.dict(os.environ, {"E4AUTO_BASE": str(self.base), "EXPR4_ROOT": str(self.t.root)}):
            self.assertEqual(RN.main(["probe-lock"]), 3)                  # DONE written by uninstall
            self.assertEqual(RN.main(["probe-lock", "any"]), 0)           # the lock alone


import unittest.mock                             # noqa: E402

if __name__ == "__main__":
    unittest.main()
