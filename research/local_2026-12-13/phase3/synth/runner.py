"""Recoverable sequential job runner for local experiments (replaces the overnight shell pipeline).

Design (the overnight bug waited on a command-line substring and matched itself for 4 h):
- A job is tracked only by the PID the runner itself started (plus psutil create_time, so a
  recycled PID is never mistaken for the job). No process-name or command-line matching anywhere.
- Each job has a wall-clock timeout and an optional heartbeat timeout; on either, the whole
  process tree is killed and the runner moves on. A failed/timed-out job never blocks later jobs
  except those that declare it in `after`.
- Success = exit code 0 AND the job's own completion marker (state/<name>.complete) when
  `marker` is true. Jobs write the marker last (scripts/c2.py: finish()).
- State lives in state/<name>.json (atomic writes). If the runner itself is killed, a restart
  adopts a still-running job by PID+create_time, or marks it interrupted and reruns it
  (jobs must be resumable/idempotent). Completed jobs are skipped.
- The queue file is re-read before every job, so jobs can be appended while it runs.
- GPU jobs take the laptop lock (owner 'claude-phase2') only if it is free or already ours;
  if Codex holds it the job is deferred and CPU jobs continue.

Usage: python runner/runner.py QUEUE.json [--state DIR] [--poll 1.0]
Queue: {"jobs": [{"name", "cmd": [...], "cwd"?, "timeout_s", "heartbeat_s"?, "retries"?,
                  "gpu"?, "after"?: [names], "marker"?: true, "env"?: {}}]}
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import psutil

LOCK = Path(__file__).resolve().parents[2] / "LAPTOP_GPU_LOCK.json"
OWNER = "claude-phase3"


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def atomic_write(p, obj):
    p = Path(p)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, p)


def load(p, default=None):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def alive(pid, ctime):
    try:
        p = psutil.Process(pid)
        return abs(p.create_time() - ctime) < 1e-3 and p.status() != psutil.STATUS_ZOMBIE
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return False


def kill_tree(pid, ctime):
    if not alive(pid, ctime):
        return
    try:
        root = psutil.Process(pid)
        procs = root.children(recursive=True) + [root]
    except psutil.NoSuchProcess:
        return
    for p in procs:
        try:
            p.kill()
        except psutil.NoSuchProcess:
            pass
    psutil.wait_procs(procs, timeout=10)


def lock_take(log):
    d = load(LOCK, {}) or {}
    if d.get("owner") not in (None, "none", "released", OWNER):
        return False
    if d.get("owner") != OWNER:
        d.update(owner=OWNER, since_taiwan=now(), note="Claude local Phase III experiments (runner).")
        atomic_write(LOCK, d)
        log(f"lock taken")
    return True


def lock_release(log):
    d = load(LOCK, {}) or {}
    if d.get("owner") == OWNER:
        d.update(owner="none", released_taiwan=now(), note="Released by Claude Phase III runner.")
        atomic_write(LOCK, d)
        log("lock released")


class Runner:
    def __init__(self, queue, state, poll):
        self.queue, self.state, self.poll = Path(queue), Path(state), poll
        self.state.mkdir(parents=True, exist_ok=True)
        self.logf = self.state / "runner.log"

    def log(self, msg):
        line = f"{now()} {msg}"
        print(line, flush=True)
        with open(self.logf, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def st(self, name):
        return load(self.state / f"{name}.json", {}) or {}

    def put(self, name, **kw):
        s = self.st(name)
        s.update(kw)
        atomic_write(self.state / f"{name}.json", s)
        return s

    def beat(self, current):
        atomic_write(self.state / "runner.json", {"pid": os.getpid(), "time": now(), "current": current})

    def ok(self, job):
        return self.st(job["name"]).get("status") == "ok"

    def marker(self, job):
        return self.state / f"{job['name']}.complete"

    def success(self, job, code):
        return code == 0 and (not job.get("marker", True) or self.marker(job).exists())

    def watch(self, job, pid, ctime, proc=None):
        """Wait for pid; enforce timeout and heartbeat. Returns (status, exit_code)."""
        name, t0 = job["name"], self.st(job["name"]).get("start_epoch", time.time())
        hb = self.state / f"{name}.heartbeat"
        while True:
            self.beat(name)
            code = proc.poll() if proc is not None else (None if alive(pid, ctime) else "gone")
            if code is not None:
                if code == "gone":  # adopted process: exit code unknown, rely on the marker
                    return ("ok" if self.marker(job).exists() else "failed"), None
                return ("ok" if self.success(job, code) else "failed"), code
            el = time.time() - t0
            if el > job["timeout_s"]:
                kill_tree(pid, ctime)
                return "timeout", None
            hs = job.get("heartbeat_s")
            if hs:
                last = hb.stat().st_mtime if hb.exists() else t0
                if time.time() - last > hs:
                    kill_tree(pid, ctime)
                    return "stale", None
            time.sleep(self.poll)

    def run_job(self, job):
        name = job["name"]
        s = self.st(name)
        if s.get("status") == "running" and s.get("pid"):
            if alive(s["pid"], s["ctime"]):
                self.log(f"{name}: adopting live pid {s['pid']}")
                status, code = self.watch(job, s["pid"], s["ctime"])
                return self.put(name, status=status, exit_code=code, end=now())
            self.log(f"{name}: previous attempt interrupted (pid {s['pid']} gone)")
            self.put(name, status="interrupted", end=now())
        attempts = self.st(name).get("attempts", 0)
        for _ in range(job.get("retries", 0) + 1):
            attempts += 1
            self.marker(job).unlink(missing_ok=True)
            out = open(self.state / f"{name}.out", "a", encoding="utf-8")
            out.write(f"\n===== attempt {attempts} {now()} =====\n"); out.flush()
            env = {**os.environ, **job.get("env", {}), "PYTHONUNBUFFERED": "1",
                   "JOB_HEARTBEAT": str(self.state / f"{name}.heartbeat"),
                   "JOB_MARKER": str(self.marker(job)), "JOB_NAME": name}
            proc = subprocess.Popen(job["cmd"], cwd=job.get("cwd"), stdout=out, stderr=subprocess.STDOUT, env=env)
            ctime = psutil.Process(proc.pid).create_time()
            self.put(name, status="running", pid=proc.pid, ctime=ctime, attempts=attempts,
                     start=now(), start_epoch=time.time(), cmd=job["cmd"])
            self.log(f"{name}: start pid {proc.pid} (attempt {attempts})")
            status, code = self.watch(job, proc.pid, ctime, proc)
            out.close()
            s = self.put(name, status=status, exit_code=code, end=now())
            self.log(f"{name}: {status} exit={code}")
            if status == "ok":
                return s
        return s

    def loop(self):
        self.log(f"runner start pid {os.getpid()} queue {self.queue}")
        tried, used_gpu = set(), False
        try:
            while True:
                jobs = (load(self.queue, {}) or {}).get("jobs", [])
                byname = {j["name"]: j for j in jobs}
                nxt = None
                for j in jobs:
                    if j["name"] in tried or self.ok(j):
                        continue
                    deps = [byname.get(d) for d in j.get("after", [])]
                    if any(d is None or not self.ok(d) for d in deps):
                        if all(d is not None and (d["name"] in tried or self.ok(d)) for d in deps):
                            self.put(j["name"], status="blocked", end=now())
                            self.log(f"{j['name']}: blocked by {j.get('after')}")
                            tried.add(j["name"])
                        continue
                    nxt = j
                    break
                if nxt is None:
                    break
                tried.add(nxt["name"])
                if nxt.get("gpu"):
                    if not lock_take(self.log):
                        self.put(nxt["name"], status="deferred", end=now())
                        self.log(f"{nxt['name']}: GPU lock held by someone else; deferred")
                        continue
                    used_gpu = True
                elif used_gpu:
                    lock_release(self.log); used_gpu = False
                self.run_job(nxt)
        finally:
            if used_gpu:
                lock_release(self.log)
            self.beat(None)
        summary = {j["name"]: self.st(j["name"]).get("status") for j in (load(self.queue, {}) or {}).get("jobs", [])}
        self.log(f"runner done: {summary}")
        return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("queue")
    ap.add_argument("--state", default=None)
    ap.add_argument("--poll", type=float, default=1.0)
    a = ap.parse_args()
    st = a.state or str(Path(a.queue).resolve().parent / "state")
    summary = Runner(a.queue, st, a.poll).loop()
    sys.exit(0 if all(v == "ok" for v in summary.values()) else 1)
