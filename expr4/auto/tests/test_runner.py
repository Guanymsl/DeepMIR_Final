"""Tests of expr4/auto/runner.py with a fake Slurm and synthetic result trees (no real Slurm, no lab access).
Linux (fcntl); stdlib + PyYAML. NOT results."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
AUTO = HERE.parent
REPO_EXPR4 = AUTO.parent
sys.path.insert(0, str(AUTO))
sys.path.insert(0, str(HERE))

import runner as RN                              # noqa: E402
from synth_records import BASE_META, Tree, sft_meta   # noqa: E402
from test_pairing_audit import SFT_CORE, tree_digest  # noqa: E402


class FakeSlurm:
    def __init__(self):
        self.jobs = {}              # id -> state ("PENDING", "RUNNING"); absent = left the queue
        self.names = {}
        self.calls = []
        self.node = {"state": "IDLE", "cpus_free": 32, "mem_free_mb": 110000, "partitions": ["partX", "partY"],
                     "gpus": 1}
        self.running = [{"id": "9", "gpu": True, "cpus": 8, "mem_mb": 49152}]     # a GPU job on the node
        self.other_pending = []
        self.fail = set()
        self.next_id = 100
        self.submit_state = "RUNNING"
        self.on_submit = None
        self.reasons = {}           # job id -> pending reason (default Resources)
        self.bf = None              # bf_interval (None = not in the config: 30 s)

    def own_jobs(self):
        if "squeue" in self.fail:
            return None
        return [{"id": j, "name": self.names[j], "state": s, "nodes": ""} for j, s in self.jobs.items()]

    def pending_on_node(self, node):
        return None if "squeue" in self.fail else list(self.other_pending)

    def running_on_node(self, node):
        return [dict(r) for r in self.running]

    def node_info(self, node):
        return None if "scontrol" in self.fail else dict(self.node)

    def bf_interval(self):
        return self.bf

    def pending_reason(self, jid):
        return self.reasons.get(jid, "Resources")

    def sbatch(self, args):
        self.calls.append(("sbatch", list(args)))
        if "sbatch" in self.fail:
            return None
        jid = str(self.next_id)
        self.next_id += 1
        self.jobs[jid] = self.submit_state
        self.names[jid] = args[args.index("-J") + 1]
        if self.on_submit:
            self.on_submit(jid, args)
        return jid

    def job_state(self, jid):
        return None if "jobstate" in self.fail else self.jobs.get(jid, "")

    def scancel(self, jid, name):
        self.calls.append(("scancel", jid, name))
        if self.names.get(jid) == name:
            self.jobs.pop(jid, None)
        return True

    def n(self, kind):
        return len([c for c in self.calls if c[0] == kind])


class RunnerBase(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        td = Path(self._td.name)
        self.shared = td / "shared"
        self.t = Tree(self.shared)                        # <shared>/expr4 (results) + <shared>/code/.../experiments
        self.base = self.shared / "expr4_auto"
        self.code = self.base / "code"
        (self.code / "expr4" / "ext").mkdir(parents=True)
        shutil.copytree(self.t.exp, self.code / "expr4" / "ext" / "experiments")
        self.slurm = FakeSlurm()
        self.now = [1_800_000_000.0]
        self.env = {"E4AUTO_BASE": str(self.base), "EXPR4_ROOT": str(self.t.root), "E4AUTO_REQUIRE_MANIFEST": "0",
                    "E4AUTO_UNTIL": "2099-01-01T00:00:00Z", "E4AUTO_POLL_S": "600",
                    "E4AUTO_XM_SCORING": "1"}
        self._pin = (RN.XM_PREREG_SHA256, RN.XM_SCORER_SHA256)

    def tearDown(self):
        RN.XM_PREREG_SHA256, RN.XM_SCORER_SHA256 = self._pin
        self._td.cleanup()

    def sync_yaml(self):
        dst = self.code / "expr4" / "ext" / "experiments"
        for p in self.t.exp.glob("*.yaml"):
            shutil.copy2(p, dst / p.name)

    def runner(self, **env):
        e = dict(self.env, **env)
        return RN.Runner(RN.Config(e), slurm=self.slurm, clock=lambda: self.now[0], sleep=self._sleep)

    def _sleep(self, s):
        self.now[0] += s

    def index(self):
        return json.loads((self.base / "out" / "INDEX.json").read_text())

    def sft_pair(self, r1_round=200):
        self.t.test_item("SFT_TEST_BASE", {"S0": BASE_META})
        for arm, rnd in (("R0", 200), ("R1", r1_round)):
            self.t.test_item(f"SFT_TEST_{arm}_s42",
                             {f"{arm}e_s42": sft_meta(arm, 42, "ema_final", rnd, rnd),
                              f"{arm}r_s42": sft_meta(arm, 42, "raw_final", rnd, rnd)})
        self.sync_yaml()

    # XM helpers
    def xm_setup(self, scorer_text="import argparse\np=argparse.ArgumentParser();p.add_argument('--root');"
                                   "p.add_argument('--out')\n", prereg=b"prereg v1\n", node="nodeA"):
        if scorer_text is not None:
            s = self.code / RN.XM_SCORER_REL
            s.parent.mkdir(parents=True, exist_ok=True)
            s.write_text(scorer_text)
            RN.XM_SCORER_SHA256 = hashlib.sha256(scorer_text.encode()).hexdigest()   # the test's pinned scorer
        if prereg is not None:
            p = self.code / RN.XM_PREREG_REL
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(prereg)
            RN.XM_PREREG_SHA256 = hashlib.sha256(b"prereg v1\n").hexdigest()     # the pin the test treats as pushed
        g = self.code / RN.GUARD_REL
        g.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO_EXPR4 / "cpu_analysis" / "guard.py", g)
        py = self.base.parent / "venv_python"
        py.write_text("#!/bin/sh\nexec /usr/bin/python3 \"$@\"\n")
        py.chmod(py.stat().st_mode | stat.S_IXUSR)
        self.env.update(E4AUTO_NODE=node or "", E4AUTO_JOB_PY=str(py))

    def xm_items(self, states=("PASS",)):
        for i, s in enumerate(states):
            self.t.status(f"P2_XM_ddpo_e{i}_s42", s, "train_variant")


class TestPairingTask(RunnerBase):
    def test_runs_once_reruns_on_change_and_never_writes_results(self):
        self.sft_pair()
        before = tree_digest(self.t.root)
        r = self.runner()
        r.tick()
        idx = self.index()
        t = idx["tasks"]["pairing_audit"]
        self.assertEqual(t["status"], "DONE")
        self.assertEqual(t["verdict"], "PASS")
        self.assertTrue((self.base / "out" / "pairing" / "PAIRING_AUDIT.md").is_file())
        hist = list((self.base / "out" / "pairing" / "history").iterdir())
        self.assertEqual(len(hist), 1)
        r.tick()                                                   # unchanged inputs: no re-run
        self.assertEqual(len(list((self.base / "out" / "pairing" / "history").iterdir())), 1)
        # partner FAIL lowers R1 to u100 -> new run, hard flag, alert file
        self.t.test_item("SFT_TEST_R1_s42", {"R1e_s42": sft_meta("R1", 42, "ema_final", 100, 100),
                                             "R1r_s42": sft_meta("R1", 42, "raw_final", 100, 100)})
        os.utime(self.t.root / "ext" / "SFT_TEST_R1_s42" / "STATUS.json", ns=(1, 1))
        before = tree_digest(self.t.root)
        r.tick()
        t = self.index()["tasks"]["pairing_audit"]
        self.assertEqual(t["verdict"], "UNMATCHED_UPDATE")
        self.assertTrue(t["hard_flags"])
        self.assertIn("UNMATCHED_UPDATE", (self.base / "out" / "ALERT_PAIRING.txt").read_text())
        self.assertEqual(tree_digest(self.t.root), before)          # results tree untouched
        self.assertIn("verdict changed", (self.base / "logs" / "runner.log").read_text())

    def test_hold_done_and_until(self):
        self.sft_pair()
        (self.base).mkdir(parents=True, exist_ok=True)
        (self.base / "HOLD").write_text("")
        r = self.runner()
        self.assertTrue(r.tick())
        self.assertEqual(self.index()["tasks"]["runner"]["status"], "HOLD")
        self.assertNotIn("pairing_audit", self.index()["tasks"])
        (self.base / "HOLD").unlink()
        (self.base / "DONE").write_text("")
        self.assertFalse(r.tick())
        (self.base / "DONE").unlink()
        self.assertFalse(self.runner(E4AUTO_UNTIL="2020-01-01T00:00:00Z").tick())

    def test_manifest_mismatch_skips_tasks(self):
        self.sft_pair()
        f = self.code / "expr4" / "ext" / "experiments" / "SFT_TEST_BASE.yaml"
        (self.code / "MANIFEST.sha256").write_text(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  "
                                                   "expr4/ext/experiments/SFT_TEST_BASE.yaml\n")
        r = self.runner(E4AUTO_REQUIRE_MANIFEST="1")
        r.tick()
        self.assertEqual(self.index()["tasks"]["runner"]["status"], "OK")
        f.write_text(f.read_text() + "# edited\n")
        r.tick()
        self.assertEqual(self.index()["tasks"]["runner"]["status"], "CODE_MISMATCH")
        (self.code / "MANIFEST.sha256").unlink()
        r.tick()
        self.assertEqual(self.index()["tasks"]["runner"]["status"], "CODE_MISMATCH")   # required and absent

    def test_write_guard(self):
        r = self.runner()
        with self.assertRaises(RuntimeError):
            r._w(self.t.root / "ext" / "x.txt", "no")
        with self.assertRaises(SystemExit):
            RN.Config(dict(self.env, E4AUTO_BASE=str(self.t.root / "auto")))


class TestXM(RunnerBase):
    def reason(self):
        t = self.index()["tasks"]["xm_score"]
        return t["status"], t["reason"]

    def test_skip_reasons(self):
        r = self.runner()
        r.tick()
        self.assertEqual(self.reason()[0], "WAITING")                           # no XM item
        self.xm_items(("RUNNING",))
        r.tick()
        self.assertEqual(self.reason()[0], "WAITING")
        self.xm_items(("PASS",))
        r.tick()
        st, why = self.reason()
        self.assertEqual(st, "SKIPPED")
        self.assertIn("absent", why)
        self.xm_setup(scorer_text="print('no interface')\n")
        r = self.runner()
        r.tick()
        self.assertIn("--root / --out", self.reason()[1])
        self.xm_setup(prereg=b"prereg EDITED\n")
        r = self.runner()
        r.tick()
        self.assertIn("pre-registration", self.reason()[1])
        self.xm_setup(node="")
        r = self.runner()
        r.tick()
        self.assertIn("E4AUTO_NODE", self.reason()[1])
        self.assertEqual(self.slurm.calls, [])                                   # never submitted

    def test_node_courtesy_checks(self):
        self.xm_items()
        self.xm_setup()
        # strict policy: any own pending job that could land on the node blocks the submission
        self.slurm.other_pending = [{"id": "55", "name": "ctl", "cpus": 8, "mem_mb": 49152, "gpu": True}]
        self.runner(E4AUTO_PENDING_POLICY="strict").tick()
        self.assertIn("pending", self.reason()[1])
        # headroom policy (default): the pending GPU job needs the node's only GPU, busy now; when the running GPU
        # job ends, 32 - 2 + 8 CPUs and 110000 - 4096 + 49152 MB are left for it: allowed
        self.slurm.node = {"state": "MIXED", "cpus_free": 12, "mem_free_mb": 60848, "gpus": 1, "partitions": []}
        self.assertTrue(self.runner().node_ready()[0])
        # a pending job larger than what would be left blocks it
        self.slurm.other_pending = [{"id": "56", "name": "ctl", "cpus": 8, "mem_mb": 120000, "gpu": True}]
        ok, why = self.runner().node_ready()
        self.assertFalse(ok)
        self.assertIn("too little", why)
        # two GPUs, one free: nothing comes back, the free slot can start a GPU job now
        self.slurm.other_pending = []
        self.slurm.node = {"state": "MIXED", "cpus_free": 12, "mem_free_mb": 60848, "gpus": 2, "partitions": []}
        ok, why = self.runner().node_ready()
        self.assertFalse(ok)                                                     # 60848 - 4096 < 65536
        self.assertIn("too little", why)
        self.slurm.node = {"state": "MIXED+DRAIN", "cpus_free": 32, "mem_free_mb": 100000, "gpus": 1}
        self.runner().tick()
        self.assertIn("node state", self.reason()[1])
        self.slurm.node = {"state": "MIXED", "cpus_free": 1, "mem_free_mb": 100000, "gpus": 1}
        self.runner().tick()
        self.assertIn("lacks", self.reason()[1])
        self.slurm.node = {"state": "IDLE", "cpus_free": 9, "mem_free_mb": 100000, "gpus": 1}
        self.slurm.running = []                                                  # keep room for a GPU job
        self.runner().tick()
        self.assertIn("too little", self.reason()[1])
        self.slurm.fail.add("squeue")
        self.runner().tick()
        self.assertIn("fail closed", self.reason()[1])
        self.assertEqual(self.slurm.calls, [])

    def test_pending_job_is_cancelled(self):
        self.xm_items()
        self.xm_setup()
        self.slurm.submit_state = "PENDING"
        r = self.runner()
        r.tick()
        kinds = [c[0] for c in self.slurm.calls]
        self.assertEqual(kinds, ["sbatch", "scancel"])
        self.assertEqual(self.slurm.jobs, {})
        st, why = self.reason()
        self.assertEqual(st, "WAITING")
        self.assertIn("cancelled", why)
        args = self.slurm.calls[0][1]
        self.assertIn("--cpus-per-task=2", args)
        self.assertIn("--mem=4096M", args)
        self.assertEqual(args[args.index("-w") + 1], "nodeA")
        self.assertEqual(args[args.index("-p") + 1], "partX")                     # first partition of the node
        self.assertFalse(any("gres" in a or "gpu" in a.lower() for a in args))
        self.assertTrue(args[args.index("-J") + 1].startswith(RN.JOB_PREFIX))
        self.assertIn("--nice=10000", args)
        self.assertEqual(self.slurm.calls[1], ("scancel", "100", "e4auto-xm"))       # id + name filter
        job = Path(args[-1]).read_text()
        self.assertIn('CUDA_VISIBLE_DEVICES=""', job)
        self.assertIn("OMP_NUM_THREADS=2", job)
        self.assertIn("TOT_KB / 4", job)                                          # 25 % of MemTotal
        self.assertIn("--formal-check", job)
        self.assertNotIn("--formal-check", self.runner(E4AUTO_XM_FORMAL_CHECK="0")._xm_job_script(
            self.base / "out" / "xm" / "x", "h", {"scorer_sha256": "s", "prereg_sha256": "p"}))
        self.assertIn(str(self.base), job)

    def test_cpus_capped_at_two(self):
        self.assertEqual(RN.Config(dict(self.env, E4AUTO_JOB_CPUS="8")).job_cpus, 2)

    def test_one_job_only_and_completion(self):
        self.xm_items()
        self.xm_setup()
        r = self.runner()
        r.tick()
        self.assertEqual(self.reason()[0], "RUNNING")
        jid = self.index()["tasks"]["xm_score"]["job"]["id"]
        r.tick()
        self.assertEqual(len([c for c in self.slurm.calls if c[0] == "sbatch"]), 1)   # no second job
        # the job writes its receipt and leaves the queue
        out = Path(self.index()["tasks"]["xm_score"]["job"]["outdir"] + ".tmp")
        out.mkdir(parents=True, exist_ok=True)
        (out / "xm_eps_verdict.json").write_text(json.dumps({"verdict": {"verdict": "H_EPS_SUPPORTED", "final": False,
                                                                       "n_seeds": 1, "reading": "x"},
                                                           "seeds": {"42": {"status": "PASS", "counted": True}}}))
        (out / "RECEIPT.json").write_text(json.dumps({"rc": 0}))
        del self.slurm.jobs[jid]
        r.tick()
        t = self.index()["tasks"]["xm_score"]
        self.assertEqual(t["status"], "DONE", t)
        self.assertEqual(t["last_result"]["reading"]["verdict"], "H_EPS_SUPPORTED")
        self.assertIs(t["last_result"]["reading"]["final"], False)
        self.assertTrue((self.base / "out" / "xm" / "LATEST.txt").is_file())
        r.tick()                                                                   # same inputs: nothing new
        self.assertEqual(len([c for c in self.slurm.calls if c[0] == "sbatch"]), 1)
        self.xm_items(("PASS", "PASS"))                                            # a second XM item ends
        r.tick()
        self.assertEqual(len([c for c in self.slurm.calls if c[0] == "sbatch"]), 2)

    def test_retries_bounded(self):
        self.xm_items()
        self.xm_setup()
        r = self.runner()
        for _ in range(RN.MAX_ATTEMPTS):
            r.tick()
            jid = self.index()["tasks"]["xm_score"]["job"]["id"]
            del self.slurm.jobs[jid]                                               # no receipt: crash / OOM
            r.tick()                                                               # collected; no resubmit this pass
            self.assertNotIn("job", self.index()["tasks"]["xm_score"])
        r.tick()
        self.assertEqual(self.reason()[0], "BLOCKED")
        self.assertEqual(self.slurm.n("sbatch"), RN.MAX_ATTEMPTS)

    @unittest.skipUnless(shutil.which("ionice") and Path("/usr/bin/python3").exists(), "needs ionice + python3")
    def test_job_script_end_to_end(self):
        """Run the generated sbatch body with bash (guard.py real, scorer a stub): receipt, output, publish."""
        self.xm_items()
        self.xm_setup(scorer_text="import argparse, json, pathlib\np=argparse.ArgumentParser()\n"
                                  "p.add_argument('--root');p.add_argument('--out')\n"
                                  "p.add_argument('--formal-check', action='store_true')\na=p.parse_args()\n"
                                  "pathlib.Path(a.out, 'xm_eps_verdict.json').write_text(json.dumps("
                                  "{'verdict': {'verdict': 'PENDING', 'final': False, 'n_seeds': 0}}))\n")
        ran = {}

        def run_job(jid, args):
            env = dict(os.environ, SLURM_JOB_ID=jid, PATH="/usr/bin:/bin")
            ran["rc"] = subprocess.run(["bash", args[-1]], env=env, capture_output=True, text=True, timeout=120)
            self.slurm.jobs.pop(jid, None)                                         # finished before the first poll
        self.slurm.on_submit = run_job
        r = self.runner()
        r.tick()
        self.assertEqual(ran["rc"].returncode, 0, ran["rc"].stderr)
        r.tick()
        t = self.index()["tasks"]["xm_score"]
        self.assertEqual(t["status"], "DONE", (t, list((self.base / "out" / "xm").rglob("*"))))
        final = self.base / t["last_result"]["outdir"]
        rec = json.loads((final / "RECEIPT.json").read_text())
        self.assertEqual(rec["rc"], 0)
        self.assertEqual(rec["prereg_sha256"], RN.XM_PREREG_SHA256)
        self.assertTrue((final / "guard.jsonl").is_file())
        self.assertGreater(float(rec["min_avail_gib"]), 0)


class TestSlurmParsing(unittest.TestCase):
    def test_fields(self):
        self.assertEqual(RN.mem_mb("48G"), 49152)
        self.assertEqual(RN.mem_mb("16384M"), 16384)
        self.assertEqual(RN.mem_mb("4000"), 4000)
        self.assertIsNone(RN.mem_mb("4G?"))
        self.assertEqual(RN.gres_gpus("gpu:1"), 1)
        self.assertEqual(RN.gres_gpus("gpu:rtx:2(S:0)"), 2)
        self.assertEqual(RN.gres_gpus("(null)"), 0)

    def test_squeue_parsing(self):
        s = RN.Slurm("u")
        s._run = lambda args: ("2301|ctl_a|nodeA|8|48G|gres/gpu:1\n2300|ctl_b|nodeB|6|40G|gres/gpu:1\n"
                               "2302|cpu_c||2|4G|N/A\n") if "PD" in args else "2287|gres/gpu:1|8|48G\n"
        pend = s.pending_on_node("nodeA")
        self.assertEqual([p["id"] for p in pend], ["2301", "2302"])             # pinned here, and unpinned
        self.assertEqual(pend[0]["mem_mb"], 49152)
        self.assertTrue(pend[0]["gpu"])
        self.assertFalse(pend[1]["gpu"])
        self.assertEqual(s.running_on_node("nodeA"), [{"id": "2287", "gpu": True, "cpus": 8, "mem_mb": 49152}])


class TestW29(RunnerBase):
    CRIT = {"lufs_margin": 1.0, "crest_margin": 1.0, "hf_rel_margin": 0.05, "fade_rel_margin": 0.10,
            "div_rel_margin": 0.10, "max_flags": 1, "fad_margin": 0.5, "kl_margin": 0.05, "ab_margin": 0.1}

    def gate(self, item, flags, lower, upper, reasons, primary_pass=True, h_disp_supported=False, div_src="muq",
             pass_=False):
        d = self.t.status(item, "PASS" if pass_ else "FAIL", "w29_gate")
        st = {"point": {"improvement": 0.4, "dm3_x": 0.3}, "lower": dict(lower, improvement=0.1), "upper": upper,
              "stops": [], "primary": {"improvement_lower_gt_0": True}, "primary_pass": primary_pass,
              "noninf": {"fad": True}, "noninf_pass": True, "flags": flags, "n_flags": sum(flags.values()),
              "h_disp": {"lufs": {"supported": h_disp_supported}}, "h_disp_supported": h_disp_supported}
        (d / "w29_gate.json").write_text(json.dumps({"id": item, "arm": "LAG", "seed": 42, "pass": pass_,
                                                     "reasons": reasons, "criteria": self.CRIT, "statistics": st,
                                                     "secondary": {"diversity_source": div_src}}))

    def test_labels(self):
        nof = {"lufs": False, "crest": False, "fade5": False, "hf_rolloff": False, "diversity": False}
        okb = {"d_lufs": 0.0, "d_crest_db": 0.0, "fade_rel": 0.0, "hf_rel": 0.0, "roll_rel": 0.0, "div_rel": 0.0}
        # anti-hack only: quieter (LUFS lower bound below -margin) and more crest (upper above +margin)
        self.gate("W29_GATE_LAG_s42", dict(nof, lufs=True, crest=True), dict(okb, d_lufs=-1.6),
                  dict(okb, d_crest_db=1.4), ["flags_2:lufs,crest"])
        # hack direction: louder + darker
        self.gate("W29_GATE_LAG_s43", dict(nof, lufs=True, hf_rolloff=True), dict(okb, hf_rel=-0.09),
                  dict(okb, d_lufs=1.5), ["flags_2:lufs,hf_rolloff"])
        # displacement: primary passes, H_disp supported, diversity forced (unavailable)
        self.gate("W29_GATE_LAG_s44", dict(nof, diversity=True), okb, okb, [], h_disp_supported=True,
                  div_src="unavailable", pass_=True)
        d = self.t.status("W29_GATE_ANY_s42", "PASS", "w29_gate")
        (d / "w29_gate.json").write_text(json.dumps({"arm": "ANY", "any_of": {"W29_GATE_LAG_s42": False}, "pass": False}))
        self.t.status("W29_GATE_FOA_s42", "RUNNING", "w29_gate")
        before = tree_digest(self.t.root)
        r = self.runner()
        r.tick()
        rd = lambda i: json.loads((self.base / "out" / "w29" / f"{i}.json").read_text())   # noqa: E731
        a = rd("W29_GATE_LAG_s42")
        self.assertEqual(a["flags_anti_hack"], ["lufs", "crest"])
        self.assertEqual(a["flags_hack"], [])
        self.assertEqual(a["reading"], "gate FAIL by anti-hack flags (partial reversal of the hack)")
        b = rd("W29_GATE_LAG_s43")
        self.assertEqual(sorted(b["flags_hack"]), ["hf_rolloff", "lufs"])
        self.assertTrue(b["reading"].startswith("gate FAIL: flags_2"))
        c = rd("W29_GATE_LAG_s44")
        self.assertEqual(c["flags"]["diversity"]["direction"], "forced (diversity unavailable)")
        self.assertIn("displacement", c["reading"])
        self.assertEqual(rd("W29_GATE_ANY_s42")["reading"], "no listed gate passed")
        self.assertFalse((self.base / "out" / "w29" / "W29_GATE_FOA_s42.json").exists())
        md = (self.base / "out" / "w29" / "W29_READOUT.md").read_text()
        self.assertIn("W29_GATE_FOA_s42 | RUNNING", md)
        self.assertEqual(self.index()["tasks"]["w29_gates"]["status"], "WAITING")
        self.assertEqual(tree_digest(self.t.root), before)

    def test_both_sides_and_missing_file(self):
        f = RN.flag_direction("lufs", True, {"d_lufs": -1.5}, {"d_lufs": 1.5}, {}, self.CRIT)
        self.assertTrue(f["direction"].startswith("both sides"))
        f = RN.flag_direction("crest", True, {"d_crest_db": float("nan")}, {"d_crest_db": 0.1}, {}, self.CRIT)
        self.assertTrue(f["direction"].startswith("undetermined"))
        self.t.status("W29_GATE_LAG_s42", "FAIL", "w29_gate")
        self.runner().tick()
        ro = json.loads((self.base / "out" / "w29" / "W29_GATE_LAG_s42.json").read_text())
        self.assertIsNone(ro["pass"])
        self.assertIn("no readable", ro["reading"])


class TestLock(RunnerBase):
    def test_single_instance(self):
        lk = RN.Lock(self.base / "run" / "runner.lock")
        self.assertTrue(lk.acquire())
        other = RN.Lock(self.base / "run" / "runner.lock")
        self.assertFalse(other.acquire())
        lk.release()
        self.assertTrue(other.acquire())
        other.release()

    def test_pidfile_fallback(self):
        lk = RN.Lock(self.base / "run" / "runner.lock")
        self.assertTrue(lk._pidfile())
        self.assertFalse(RN.Lock(self.base / "run" / "runner.lock")._pidfile())
        lk.release()
        p = self.base / "run" / "runner.pid"
        p.write_text(f"{os.uname().nodename} 999999999\n")                         # stale pid
        lk2 = RN.Lock(self.base / "run" / "runner.lock")
        self.assertTrue(lk2._pidfile())
        lk2.release()

    def test_other_host_heartbeat(self):
        cfg = RN.Config(self.env)
        (self.base / "state").mkdir(parents=True, exist_ok=True)
        import time
        (self.base / "state" / "heartbeat.json").write_text(json.dumps({"host": "elsewhere", "epoch": time.time(),
                                                                        "phase": "idle"}))
        self.assertIn("another host", RN.other_host_alive(cfg))
        (self.base / "state" / "heartbeat.json").write_text(json.dumps({"host": "elsewhere", "epoch": 1,
                                                                        "phase": "idle"}))
        self.assertIsNone(RN.other_host_alive(cfg))


if __name__ == "__main__":
    unittest.main()
