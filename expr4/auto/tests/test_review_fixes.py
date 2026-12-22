"""Tests of the fixes from the independent review (B1 bounded resubmission, M1 scorer pin, M2 loop survival, M3 yield,
headroom conditions, minors m4-m14). Fake Slurm, synthetic trees, fake crontab / scancel; Linux (fcntl). NOT results."""
from __future__ import annotations

import json
import os
import signal
import stat
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
AUTO = HERE.parent
sys.path.insert(0, str(AUTO))
sys.path.insert(0, str(HERE))

import runner as RN                              # noqa: E402
import test_runner as TR                         # noqa: E402  (module import: its test classes are not re-collected)


class XMBase(TR.RunnerBase):
    def setUp(self):
        super().setUp()
        self.xm_items()
        self.xm_setup()
        self._sig = (signal.getsignal(signal.SIGTERM), signal.getsignal(signal.SIGINT))

    def tearDown(self):
        signal.signal(signal.SIGTERM, self._sig[0])
        signal.signal(signal.SIGINT, self._sig[1])
        super().tearDown()

    def task(self):
        return self.index()["tasks"]["xm_score"]

    def finish(self, rc=None):
        """Our recorded job leaves the queue, with a receipt carrying rc (None: no receipt)."""
        job = self.task()["job"]
        if rc is not None:
            out = Path(job["outdir"] + ".tmp")
            out.mkdir(parents=True, exist_ok=True)
            (out / "RECEIPT.json").write_text(json.dumps({"rc": rc}))
        self.slurm.jobs.pop(job["id"], None)

    def advance(self, s):
        self.now[0] += s


# ------------------------------------------------------------------------------------------------ B1
class TestBoundedResubmission(XMBase):
    def test_rc97_counts_as_failed_run(self):
        r = self.runner()
        for i in range(RN.MAX_ATTEMPTS):
            r.tick()
            self.finish(97)
            r.tick()                                                   # collected: no resubmission in this pass
            self.assertEqual(self.slurm.n("sbatch"), i + 1)
        self.assertEqual(self.task()["status"], "BLOCKED")
        self.assertIn("RSS", self.task()["reason"])
        for _ in range(5):
            self.advance(10 ** 5)
            r.tick()
        self.assertEqual(self.slurm.n("sbatch"), RN.MAX_ATTEMPTS)

    def test_rc98_transient_backoff_then_blocked_after_six_submissions(self):
        r = self.runner()
        r.tick()
        self.finish(98)
        r.tick()
        t = self.task()
        self.assertEqual(t["status"], "WAITING")
        self.assertIn("next try in 1200 s", t["reason"])                # poll 600 x 2**1
        self.assertFalse(t.get("attempts"))                             # transient: not a failed run
        r.tick()
        self.assertEqual(self.slurm.n("sbatch"), 1)                     # still backing off
        self.assertIn("backing off", self.task()["reason"])
        self.advance(1201)
        r.tick()
        self.assertEqual(self.slurm.n("sbatch"), 2)
        while self.slurm.n("sbatch") < RN.MAX_SUBMITS:
            self.finish(98)
            r.tick()
            self.advance(10 ** 5)
            r.tick()
        self.finish(98)
        r.tick()
        for _ in range(6):
            self.advance(10 ** 5)
            r.tick()
        self.assertEqual(self.slurm.n("sbatch"), RN.MAX_SUBMITS)
        self.assertEqual(self.task()["status"], "BLOCKED")
        self.assertIn(f"{RN.MAX_SUBMITS} submissions", self.task()["reason"])

    def test_pending_cancel_is_transient_and_bounded(self):
        self.slurm.submit_state = "PENDING"
        r = self.runner()
        self.assertEqual(r.pending_wait(), 75.0)                        # 2.5 x default bf_interval 30 s
        t0 = self.now[0]
        r.tick()
        self.assertGreaterEqual(self.now[0] - t0, 75)
        self.assertEqual([c[0] for c in self.slurm.calls], ["sbatch", "scancel"])
        self.assertEqual(self.task()["status"], "WAITING")
        r.tick()
        self.assertEqual(self.slurm.n("sbatch"), 1)
        for _ in range(20):
            self.advance(10 ** 5)
            r.tick()
        self.assertEqual(self.slurm.n("sbatch"), RN.MAX_SUBMITS)
        self.assertEqual(self.slurm.n("scancel"), RN.MAX_SUBMITS)
        self.assertEqual(self.task()["status"], "BLOCKED")
        self.assertEqual(self.slurm.jobs, {})                           # no pending job of ours left

    def test_non_transient_pending_reason_blocks_at_once_and_retry_file(self):
        self.slurm.submit_state = "PENDING"
        self.slurm.reasons = {"100": "InvalidAccount"}
        r = self.runner()
        r.tick()
        t = self.task()
        self.assertEqual(t["status"], "BLOCKED")
        self.assertIn("InvalidAccount", t["reason"])
        for _ in range(4):
            self.advance(10 ** 5)
            r.tick()
        self.assertEqual(self.slurm.n("sbatch"), 1)
        (self.base / "RETRY_XM").write_text("")
        r.tick()
        self.assertEqual(self.slurm.n("sbatch"), 2)                     # counters cleared once
        self.assertFalse((self.base / "RETRY_XM").exists())
        self.assertIn("RETRY_XM", (self.base / "logs" / "runner.log").read_text())

    def test_sbatch_failure_counts(self):
        self.slurm.fail.add("sbatch")
        r = self.runner()
        for _ in range(12):
            r.tick()
            self.advance(10 ** 5)
        self.assertEqual(self.slurm.n("sbatch"), RN.MAX_SUBMITS)
        self.assertEqual(self.task()["status"], "BLOCKED")

    def test_prune_leftovers(self):
        r = self.runner()
        xd = self.base / "out" / "xm"
        (xd / "jobs").mkdir(parents=True, exist_ok=True)
        for i in range(6):
            d = xd / f"2026122{i}T000000Z_{i:08x}.tmp"
            d.mkdir()
            os.utime(d, (1000 + i, 1000 + i))
        other = xd / "keepme.tmp"
        other.mkdir()
        for i in range(25):
            for pat in ("xm_2026{i:04d}.sbatch", "slurm-{i}.out"):
                f = xd / "jobs" / pat.format(i=i)
                f.write_text("x")
                os.utime(f, (1000 + i, 1000 + i))
        r._xm_prune()
        self.assertEqual(sorted(p.name for p in xd.glob("2026*.tmp")),
                         [f"2026122{i}T000000Z_{i:08x}.tmp" for i in (3, 4, 5)])
        self.assertTrue(other.is_dir())                                  # not an output dir name of ours
        self.assertEqual(len(list((xd / "jobs").glob("*.sbatch"))), RN.KEEP_JOB_FILES)
        self.assertEqual(len(list((xd / "jobs").glob("slurm-*.out"))), RN.KEEP_JOB_FILES)
        self.assertFalse((xd / "jobs" / "slurm-0.out").exists())
        self.assertTrue((xd / "jobs" / "slurm-24.out").exists())


# ------------------------------------------------------------------------------------------------ M1
class TestScorerPin(XMBase):
    def test_pin_value_and_mismatch_skips(self):
        self.assertEqual(self._pin[1], "b7dd1208da1aa6cbe1a445622e5bf0f51a0e5963b39384ba88bcc9c6f0138b97")
        RN.XM_SCORER_SHA256 = "0" * 64
        r = self.runner(E4AUTO_XM_SCORER="/elsewhere/xm_score.py")
        self.assertEqual(r.cfg.xm_scorer, (self.code / RN.XM_SCORER_REL).resolve())   # no override any more
        r.tick()
        self.assertEqual(self.task()["status"], "SKIPPED")
        self.assertIn("pinned scorer", self.task()["reason"])
        self.assertEqual(self.slurm.calls, [])


# ------------------------------------------------------------------------------------------------ M2
class TestLoopSurvives(XMBase):
    def test_tick_errors_do_not_end_the_loop(self):
        r = self.runner()
        n = {"tick": 0}

        def flaky():
            n["tick"] += 1
            if n["tick"] <= 3:
                raise OSError(116, "Stale file handle")
            return False
        r.tick = flaky
        self.assertEqual(r.loop(), 0)
        self.assertEqual(n["tick"], 4)
        self.assertIn("TICK ERROR (3/12)", (self.base / "logs" / "runner.log").read_text())

    def test_gives_up_after_twelve(self):
        r = self.runner()
        n = {"tick": 0}

        def broken():
            n["tick"] += 1
            raise OSError(5, "Input/output error")
        r.tick = broken
        self.assertEqual(r.loop(), 1)
        self.assertEqual(n["tick"], RN.MAX_TICK_FAILURES)
        hb = json.loads((self.base / "state" / "heartbeat.json").read_text())
        self.assertEqual(hb["phase"], "failed")

    def test_malformed_manifest_line_is_a_mismatch(self):
        (self.code / "MANIFEST.sha256").write_text("garbage-without-hash\n")
        r = self.runner(E4AUTO_REQUIRE_MANIFEST="1")
        r.tick()
        idx = self.index()["tasks"]["runner"]
        self.assertEqual(idx["status"], "CODE_MISMATCH")
        self.assertIn("malformed", idx["reason"])


# ------------------------------------------------------------------------------------------------ M3
class TestYield(XMBase):
    def running_job(self):
        r = self.runner()
        r.tick()
        self.assertEqual(self.task()["status"], "RUNNING")
        return r

    def test_yield_to_a_cpu_job_we_block(self):
        r = self.running_job()
        self.slurm.node = {"state": "MIXED", "cpus_free": 3, "mem_free_mb": 60000, "gpus": 1, "partitions": []}
        self.slurm.other_pending = [{"id": "77", "name": "ctl", "cpus": 4, "mem_mb": 8000, "gpu": False,
                                     "pinned": True, "reason": "Resources"}]
        r.xm_check()
        self.assertEqual(self.slurm.calls[-1], ("scancel", "100", "e4auto-xm"))
        self.assertIn("yield", self.task()["reason"])
        r.xm_check()                                                    # left the queue without a receipt
        t = self.task()
        self.assertEqual(t["status"], "WAITING")
        self.assertFalse(t.get("attempts"))                             # a yield is not a failed run
        self.assertEqual(t["last_result"]["status"], "YIELDED")

    def test_no_yield_when_we_are_not_the_blocker(self):
        r = self.running_job()
        self.slurm.node = {"state": "MIXED", "cpus_free": 10, "mem_free_mb": 60000, "gpus": 1, "partitions": []}
        self.slurm.other_pending = [
            {"id": "71", "name": "a", "cpus": 4, "mem_mb": 8000, "gpu": False, "pinned": True, "reason": "Priority"},
            {"id": "72", "name": "b", "cpus": 11, "mem_mb": 8000, "gpu": True, "pinned": True, "reason": "Resources"},
            {"id": "73", "name": "c", "cpus": 20, "mem_mb": 8000, "gpu": False, "pinned": True, "reason": "Resources"},
            {"id": "74", "name": "e4auto-other", "cpus": 11, "mem_mb": 1, "gpu": False, "pinned": True, "reason": ""}]
        for _ in range(3):
            self.advance(61)
            r.xm_check()
        self.assertEqual(self.slurm.n("scancel"), 0)                    # fits now / waits for the busy GPU / too big
        self.assertEqual(self.task()["status"], "RUNNING")

    def test_yield_when_gpu_free_and_pinned_gpu_job_waits(self):
        r = self.running_job()
        self.slurm.running = []
        self.slurm.node = {"state": "MIXED", "cpus_free": 12, "mem_free_mb": 100000, "gpus": 1, "gpus_used": 0,
                           "partitions": []}
        big = {"id": "80", "name": "ctl", "cpus": 16, "mem_mb": 8000, "gpu": True, "pinned": True,
               "reason": "InvalidAccount"}
        self.slurm.other_pending = [big]
        r.xm_check()
        self.advance(61)
        r.xm_check()
        self.assertEqual(self.slurm.n("scancel"), 0)                    # not waiting for resources: no yield
        big["reason"] = "Resources"
        r.xm_check()
        self.assertEqual(self.slurm.n("scancel"), 1)
        self.assertIn("GPU free", self.task()["reason"])

    def test_loop_checks_every_60s_while_our_job_is_queued(self):
        r = self.runner()
        n = {"tick": 0, "xm": 0}
        real_tick, real_xm = r.tick, r.xm_check

        def tick():
            n["tick"] += 1
            return real_tick() if n["tick"] == 1 else False

        def xm():
            n["xm"] += 1
            real_xm()
        r.tick, r.xm_check = tick, xm
        r.loop()
        self.assertGreaterEqual(n["xm"], 9)                             # 600 s poll / 60 s


# ------------------------------------------------------------------------------------------------ headroom conditions
class TestHeadroom(XMBase):
    def test_node_info_memspeclimit_and_gresused(self):
        s = RN.Slurm("u")
        seen = []
        s._run = lambda args: seen.append(args) or (
            "NodeName=n1 CPUAlloc=8 CPUEfctv=16 CPUTot=20 RealMemory=110000 AllocMem=49152 MemSpecLimit=2048 "
            "State=MIXED Partitions=gpu Gres=gpu:1 GresUsed=gpu:0(IDX:N/A)\n")
        info = s.node_info("n1")
        self.assertEqual(seen[0][:3], ["scontrol", "-d", "show"])
        self.assertEqual(info["mem_free_mb"], 110000 - 2048 - 49152)
        self.assertEqual(info["cpus_free"], 8)
        self.assertEqual((info["gpus"], info["gpus_used"]), (1, 0))
        self.assertEqual(RN.gres_gpus("gpu:(null):1(IDX:0)", strict=True), 1)
        self.assertEqual(RN.gres_gpus("gpu:a100:1(IDX:0),gpu:t4:0(IDX:N/A)", strict=True), 1)
        self.assertIsNone(RN.gres_gpus("gpu:weird", strict=True))        # unparsable: fall back to running jobs
        self.assertEqual(RN.gres_gpus("(null)", strict=True), 0)

    def test_release_credit_only_for_gpu_jobs(self):
        self.slurm.node = {"state": "MIXED", "cpus_free": 12, "mem_free_mb": 60848, "gpus": 1, "partitions": []}
        self.slurm.other_pending = [{"id": "90", "name": "cpu", "cpus": 2, "mem_mb": 60000, "gpu": False}]
        ok, why = self.runner().node_ready()
        self.assertFalse(ok)                                            # 60848 - 4096 < 60000; no credit for CPU job
        self.assertIn("pending 90", why)
        self.slurm.other_pending[0]["gpu"] = True
        self.assertTrue(self.runner().node_ready()[0])                  # waits for the busy GPU: + 49152 released
        self.slurm.node["gpus_used"] = 0                                # GresUsed says the GPU is free: no credit
        self.assertFalse(self.runner().node_ready()[0])

    def test_pending_wait_from_bf_interval(self):
        self.slurm.bf = 60
        self.assertEqual(self.runner().pending_wait(), 150.0)
        self.assertEqual(self.runner(E4AUTO_PENDING_WAIT_S="10").pending_wait(), 10.0)
        s = RN.Slurm("u")
        s._run = lambda args: "SchedulerParameters     = bf_interval=45,bf_window=60\n"
        self.assertEqual(s.bf_interval(), 45)
        s._run = lambda args: "SchedulerType = sched/backfill\n"
        self.assertIsNone(s.bf_interval())


# ------------------------------------------------------------------------------------------------ minors
class TestMinors(XMBase):
    def test_m4_hostlist(self):
        self.assertEqual(RN.expand_hostlist("a,gn[2-3,5]x,n[01-02]"), ["a", "gn2x", "gn3x", "gn5x", "n01", "n02"])
        self.assertEqual(RN.expand_hostlist("(null)"), [])
        s = RN.Slurm("u")
        s._run = lambda args: "5|ctl|nodeA[1-2]|8|48G|gres/gpu:1|Resources\n6|ctl|nodeB|8|48G|gres/gpu:1|Priority\n"
        pend = s.pending_on_node("nodeA2")
        self.assertEqual([p["id"] for p in pend], ["5"])
        self.assertTrue(pend[0]["pinned"])
        self.assertEqual(pend[0]["reason"], "Resources")

    def test_m5_watch_follows_audit_coverage(self):
        self.assertTrue(RN.watched("P3E_TEST50_R3_s42"))
        self.assertFalse(bool(RN.AUDIT_WATCH.search("P3E_TEST50_R3_s42")))
        self.assertTrue(RN.watched("SFT_TEST_R1_s43"))
        self.assertTrue(RN.watched("P3_TEST_STATS"))

    def test_m6_hash_classes_and_verdict_in_reason(self):
        r = self.runner()
        f = {"scorer_sha256": "s", "prereg_sha256": "p"}
        h = lambda st: r._xm_hash({"a": {"state": st, "ended": None}}, f)   # noqa: E731
        self.assertEqual(h("WAITING"), h("RUNNING"))
        self.assertEqual(h("RUNNING"), r._xm_hash({}, f))                   # unfinished items do not count
        self.assertNotEqual(h("RUNNING"), h("FAIL"))
        self.assertNotEqual(h("RUNNING"), h("PASS"))
        r.tick()
        job = self.task()["job"]
        out = Path(job["outdir"] + ".tmp")
        out.mkdir(parents=True, exist_ok=True)
        (out / "xm_eps_verdict.json").write_text(json.dumps({"verdict": {"verdict": "PENDING", "final": False,
                                                                       "n_seeds": 1}}))
        (out / "RECEIPT.json").write_text(json.dumps({"rc": 0}))
        self.slurm.jobs.pop(job["id"])
        r.tick()
        why = self.task()["reason"]
        self.assertIn("verdict PENDING (final False, n_seeds 1)", why)
        self.assertIn("verdict PENDING (final False, n_seeds 1)", (self.base / "out" / "xm" / "LATEST.txt").read_text())
        self.t.status("P2_XM_ddpo_e9_s44", "RUNNING", "train_variant")      # an unfinished item: no rerun
        r.tick()
        self.assertEqual(self.slurm.n("sbatch"), 1)
        self.assertIn("verdict PENDING", self.task()["reason"])

    def test_m7_audit_deferred_when_login_node_memory_low(self):
        self.sft_pair()
        r = self.runner()
        r.meminfo = lambda: (1000, 100)
        r.tick()
        t = self.index()["tasks"]["pairing_audit"]
        self.assertEqual(t["status"], "WAITING")
        self.assertIn("deferred", t["reason"])
        self.assertFalse((self.base / "out" / "pairing" / "history").exists())
        r.meminfo = lambda: (1000, 900)
        r.tick()
        self.assertEqual(self.index()["tasks"]["pairing_audit"]["status"], "DONE")   # child ran under RLIMIT_AS

    def test_m8_unlisted_code_and_config_env(self):
        import hashlib
        y = self.code / "expr4" / "ext" / "experiments"
        lines = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(self.code).as_posix()}"
                 for p in sorted(self.code.rglob("*")) if p.is_file()]
        (self.code / "MANIFEST.sha256").write_text("\n".join(lines) + "\n")
        (self.base / "config.env").write_text("E4AUTO_POLL_S=600\n")
        r = self.runner(E4AUTO_REQUIRE_MANIFEST="1")
        r.tick()
        self.assertEqual(self.index()["tasks"]["runner"]["status"], "OK")
        sha1 = self.index()["config_env_sha256"]
        self.assertEqual(sha1, hashlib.sha256(b"E4AUTO_POLL_S=600\n").hexdigest())
        (self.code / "expr4" / "auto").mkdir(parents=True, exist_ok=True)
        (self.code / "expr4" / "auto" / "json.py").write_text("raise SystemExit\n")    # a stray module on sys.path
        r.tick()
        t = self.index()["tasks"]["runner"]
        self.assertEqual(t["status"], "CODE_MISMATCH")
        self.assertIn("unlisted expr4/auto/json.py", t["reason"])
        (self.code / "expr4" / "auto" / "json.py").unlink()
        (self.base / "config.env").write_text("E4AUTO_POLL_S=60\n")
        r.tick()
        self.assertEqual(self.index()["tasks"]["runner"]["status"], "OK")
        self.assertNotEqual(self.index()["config_env_sha256"], sha1)
        self.assertIn("config.env changed", (self.base / "logs" / "runner.log").read_text())
        self.assertTrue(y.is_dir())

    def test_m9_config_error_rc4(self):
        bad = {"E4AUTO_BASE": str(self.t.root / "auto"), "EXPR4_ROOT": str(self.t.root)}
        with mock.patch.dict(os.environ, bad):
            self.assertEqual(RN.main(["probe-lock"]), 4)
        r = subprocess.run(["bash", str(AUTO / "expr4_auto.sh"), "ensure"], env=dict(os.environ, **bad),
                           capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 4, r.stdout + r.stderr)
        self.assertIn("configuration error", r.stdout + r.stderr)

    def test_m10_scancel_filters(self):
        s = RN.Slurm("u")
        seen = []
        s._run = lambda args: seen.append(args) or ""
        s.scancel("100", "e4auto-xm")
        self.assertEqual(seen[0], ["scancel", "--name=e4auto-xm", "--user=u", "100"])

    def test_job_state_terminal_means_gone(self):
        s = RN.Slurm("u")
        s._run = lambda args: "COMPLETED\n"
        self.assertEqual(s.job_state("5"), "")
        s._run = lambda args: "RUNNING\n"
        self.assertEqual(s.job_state("5"), "RUNNING")

    def test_m11_m12_cron_install_uninstall(self):
        td = self.base.parent / "cronfake"
        (td / "bin").mkdir(parents=True)
        cron, canc = td / "crontab.txt", td / "scancel.txt"
        (td / "bin" / "crontab").write_text(
            '#!/bin/sh\nF="$FAKE_CRON"\ncase "$1" in\n -l) [ -f "$F" ] && cat "$F" || { echo "no crontab" >&2; exit 1; } ;;\n'
            ' -r) rm -f "$F" ;;\n -) cat > "$F" ;;\n *) cat "$1" > "$F" ;;\nesac\n')
        (td / "bin" / "scancel").write_text('#!/bin/sh\necho "$@" >> "$FAKE_SCANCEL"\n')
        for f in ("crontab", "scancel"):
            (td / "bin" / f).chmod(0o755)
        original = 'MAILTO=""\n\n# keep this comment\n*/5 * * * * /bin/true\n\n\n0 1 * * * /bin/false\n\n'
        cron.write_text(original)
        env = dict(os.environ, PATH=f"{td / 'bin'}:/usr/bin:/bin", FAKE_CRON=str(cron), FAKE_SCANCEL=str(canc),
                   E4AUTO_BASE=str(self.base), USER="tester")
        run = lambda *a: subprocess.run(["bash", str(AUTO / a[0])] + list(a[1:]), env=env, capture_output=True,  # noqa
                                        text=True, timeout=60)
        r = run("install_cron.sh")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(cron.read_text(), original)                    # dry run
        r = run("install_cron.sh", "--yes")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        new = cron.read_text()
        self.assertTrue(new.startswith(original))                       # every line kept, blank lines included
        added = new[len(original):].splitlines()
        self.assertEqual(len(added), 2)
        self.assertTrue(all(x.endswith("# expr4_auto") for x in added))
        (self.base / "out").mkdir(parents=True, exist_ok=True)
        (self.base / "out" / "INDEX.json").write_text(json.dumps({"tasks": {"xm_score": {"job": {"id": "123"}}}}))
        r = run("uninstall.sh")
        self.assertIn("own XM job to cancel: 123", r.stdout)
        self.assertFalse(canc.exists())                                 # dry run
        r = run("uninstall.sh", "--yes")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(cron.read_text(), original)                    # byte-identical after removal
        self.assertEqual(canc.read_text().split(), ["--name=e4auto-xm", "--user=tester", "123"])
        self.assertTrue((self.base / "DONE").exists())

    def test_m13_hard_flag_set_change_is_an_event(self):
        r = self.runner()
        r.meminfo = lambda: None
        md = "# Pairing audit\n\n## Family pairs\n| x |\n"

        def rep(hard):
            return {"generated_utc": "x", "verdict": "UNMATCHED_UPDATE", "counts": {"hard_flags": len(hard), "unknown": 0},
                    "hard_flags": hard, "unknown": [], "inputs": {"sha256": "0" * 64}}
        fam = {"where": "family", "family": "sft", "seed": 42, "pick": "ema", "arm_a": "R0", "arm_b": "R1",
               "level": "UNMATCHED_UPDATE", "detail": "R0 u200 vs R1 u100"}
        formal = {"where": "P3_TEST_STATS", "key": "R1__vs__R0", "level": "UNMATCHED_UPDATE", "detail": "gq"}
        reps = [rep([fam]), rep([fam, formal])]
        r._run_audit_child = lambda: (reps.pop(0), md)
        r.task_pairing()
        t = r.index["tasks"]["pairing_audit"]
        self.assertEqual((t["hard_formal"], t["hard_family"]), (0, 1))
        alert = self.base / "out" / "ALERT_PAIRING.txt"
        self.assertIn("0 on formal comparisons / stats items, 1 family-level", alert.read_text())
        t["input_hash"] = "an input changed"
        r.task_pairing()
        log = (self.base / "logs" / "runner.log").read_text()
        self.assertIn("hard-flag set changed: +['P3_TEST_STATS|R1__vs__R0']", log)
        self.assertIn("1 on formal comparisons", alert.read_text())

    def test_m14_rerun_w29_item_is_no_longer_read(self):
        d = self.t.status("W29_GATE_ANY_s42", "PASS", "w29_gate")
        (d / "w29_gate.json").write_text(json.dumps({"arm": "ANY", "any_of": {}, "pass": False}))
        r = self.runner()
        r.tick()
        self.assertEqual(self.index()["tasks"]["w29_gates"]["status"], "DONE")
        self.t.status("W29_GATE_ANY_s42", "RUNNING", "w29_gate")
        r.tick()
        w = self.index()["tasks"]["w29_gates"]
        self.assertEqual(w["status"], "WAITING")
        self.assertIn("0/1", w["reason"])
        self.assertIn("| W29_GATE_ANY_s42 | RUNNING |  |", (self.base / "out" / "w29" / "W29_READOUT.md").read_text())


if __name__ == "__main__":
    unittest.main()
