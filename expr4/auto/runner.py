#!/usr/bin/env python3
"""expr4_auto runner: lab-side automatic checker / collector for Expr4 (login node; python stdlib, PyYAML optional).

    runner.py loop | tick | status | probe-lock        (normally started through expr4_auto.sh)

Every E4AUTO_POLL_S seconds (600; 60 while our XM job is active) one tick:
  (a) pairing audit  when a watched item (every family test item of pairing_audit, *STATS*, MATRIX_*, CARD_TEST_*,
      *_TEST_BASE) changes state or its index / stats files: pairing_audit.py in a child process (JSON / YAML reading
      only, address space capped at 2 GiB) -> out/pairing/PAIRING_AUDIT.json|md (+ history/, ALERT_PAIRING.txt).
  (b) XM scoring     OFF unless E4AUTO_XM_SCORING=1 (off: no Slurm call at all; the runner is then an audit / readout
      tool). When on: when an XM DDPO item (E4AUTO_XM_GLOB, default P2_XM_ddpo_*) is PASS and the PASS / terminal set of
      XM items changed: expr4/math_analysis/xm_score.py of the code copy (sha256 pinned: xm_score.py at 784f2e9; the
      pre-registration file pinned as pushed in 2fab3da), as ONE CPU-only Slurm job on E4AUTO_NODE (the large-RAM node;
      <= 2 CPUs, honest --mem, no gres, thread caps, --nice 10000; guard: tree RSS <= 90 % of the request, stop when the
      node's MemAvailable falls below 25 % of MemTotal) -> out/xm/<stamp>/. Bounded: at most 6 submissions and 3 failed
      runs per input hash, transient outcomes (guard rc 98, still pending, yielded, sbatch failure) back off
      exponentially; a pending reason that cannot clear by waiting (e.g. InvalidAccount) blocks at once.
  (c) W29 gates      when W29_GATE_* ends: the readout of its w29_gate.json (primary, NONINF, flags labelled
      hack-direction / anti-hack per W29_PILOT_PREREG_AMENDMENT_1 section A3, H_disp) -> out/w29/.
Status index out/INDEX.json, log logs/runner.log, heartbeat state/heartbeat.json.

Safety: read-only on <EXPR4_ROOT>; every file it writes (outputs, state, lock, logs, temporary files of the job) is
under E4AUTO_BASE (<SHARED>/expr4_auto), never on the login node's own disk. It never touches the experiment controller,
its files, or any job but its own `e4auto-*` jobs (scancel always carries --name and --user), and it holds no list of
controller lanes / nodes (a lane added later changes nothing here). Slurm: at most one own job at a time, submitted only
when the node can start it now and, afterwards, every own pending job that could land there (and a lane-sized GPU job)
can still start (node_ready); while it runs, it is cancelled as soon as it is what blocks such a job (must_yield). A job
still PENDING after about 2.5 x bf_interval (75 s) is cancelled. A tick that raises is logged and the loop continues; 12
failed ticks in a row end it (heartbeat phase "failed"). One instance: a lock file under E4AUTO_BASE/run (flock, or an
O_EXCL pid file where the shared file system has no flock) + a heartbeat check.
"""
from __future__ import annotations

import errno
import fcntl
import fnmatch
import hashlib
import json
import os
import pwd
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pairing_audit as PA                                   # noqa: E402

VERSION = "expr4_auto/2"
XM_PREREG_REL = "notes/math_analysis_20261222/XM_EPS_PREREG.md"
XM_PREREG_SHA256 = "8e53bc23d73ff4abe7eac5ce2de5f1a9afeea9c9b03681938d386a41d30e626f"   # as pushed in 2fab3da
XM_SCORER_REL = "expr4/math_analysis/xm_score.py"
XM_SCORER_SHA256 = "b7dd1208da1aa6cbe1a445622e5bf0f51a0e5963b39384ba88bcc9c6f0138b97"   # xm_score.py at 784f2e9
GUARD_REL = "expr4/cpu_analysis/guard.py"
AUDIT_WATCH = re.compile(r"(STATS|^MATRIX_|_TEST_R[0-3]|^CARD_TEST_|_TEST_BASE$)")
ENDED = ("PASS", "FAIL")
TERMINAL_FAIL = ("FAIL", "FAILED", "ERROR", "CANCELLED", "TIMEOUT", "BLOCKED", "SKIPPED", "ABANDONED")  # = xm_score
MAX_ATTEMPTS = 3                     # failed runs per input hash (no receipt, or rc != 0 incl. the RSS guard 97)
MAX_SUBMITS = 6                      # every sbatch per input hash, whatever its outcome
MAX_TICK_FAILURES = 12               # consecutive failed ticks before the loop gives up
ACTIVE_POLL_S = 60                   # tick period while our job is in the queue (yield check)
MIN_POLL_S = 60
SLURM_FAILS_YIELD = 2                # consecutive failed Slurm checks while our job is queued -> cancel it (fail safe)
JOB_NICE = 10000
TRANSIENT_PENDING = ("Priority", "Resources", "None", "")   # pending reasons that clear by waiting
KEEP_TMP_DIRS, KEEP_JOB_FILES = 3, 20
SLURM_ENDED = ("COMPLETED", "CANCELLED", "FAILED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL", "PREEMPTED", "BOOT_FAIL",
               "DEADLINE", "SPECIAL_EXIT", "REVOKED")
AUDIT_RLIMIT_AS = 2 << 30
JOB_PREFIX = "e4auto-"
JOB_MAX_CPUS, JOB_MINUTES = 2, 60                           # resource rule: --cpus-per-task <= 2
MIN_AVAIL_FRACTION = 0.25                                    # guard: node MemAvailable >= 25 % of MemTotal
NODE_OK_STATES = ("IDLE", "MIXED")
NODE_BAD_FLAGS = ("DRAIN", "DOWN", "FAIL", "MAINT", "RESERVED", "NOT_RESPONDING", "POWER", "REBOOT", "INVAL")
LOG_MAX = 5 * 1024 * 1024
AUDIT_TIMEOUT_S = 900


def utcnow() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha256_file(p: Path) -> str | None:
    try:
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for b in iter(lambda: f.read(1 << 20), b""):
                h.update(b)
        return h.hexdigest()
    except OSError:
        return None


def sha256_obj(o) -> str:
    return hashlib.sha256(json.dumps(o, sort_keys=True, default=str).encode()).hexdigest()


def username() -> str:
    """USER is not set under cron (the controller bug of 2026-12-14): USER -> LOGNAME -> passwd."""
    return os.environ.get("USER") or os.environ.get("LOGNAME") or pwd.getpwuid(os.getuid()).pw_name


def _int(x):
    try:
        return int(str(x).strip())
    except ValueError:
        return None


def mem_mb(x) -> int | None:
    """Slurm memory field (%m: '48G', '16384M', '512K', '1T', bare number = MB) -> MB; None if unparsable."""
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([KMGT]?)B?\s*", str(x), re.I)
    if not m:
        return None
    return int(float(m.group(1)) * {"K": 1 / 1024, "": 1, "M": 1, "G": 1024, "T": 1024 * 1024}[m.group(2).upper()])


def gres_gpus(g: str, strict: bool = False) -> int | None:
    """scontrol Gres / GresUsed ('gpu:1', 'gpu:rtx:2(S:0)', 'gpu:(null):1(IDX:0)', 'gpu:0(IDX:N/A)', '(null)') -> number
    of GPUs (0 when none). strict: None when a gpu entry is present but unparsable (callers then fall back)."""
    n, unparsed = 0, False
    for part in str(g).split(","):
        part = part.strip()
        m = re.match(r"^gpu(?::(?:\(null\)|[^:(]+))?:(\d+)", part)
        if m:
            n += int(m.group(1))
        elif part.startswith("gpu"):
            unparsed = True
    return None if strict and unparsed else n


def expand_hostlist(s) -> list[str]:
    """Slurm hostlist ('a,b[1-3,05-06]c', '(null)') -> host names."""
    s = str(s or "").strip()
    if s in ("", "(null)", "None", "N/A"):
        return []
    parts, depth, cur = [], 0, ""
    for ch in s:
        if ch == "," and depth == 0:
            parts.append(cur)
            cur = ""
            continue
        depth += (ch == "[") - (ch == "]")
        cur += ch
    parts.append(cur)
    out = []
    for p in parts:
        m = re.match(r"^(.*?)\[([^\]]+)\](.*)$", p)
        if not m:
            out.append(p)
            continue
        pre, body, post = m.groups()
        for rng in body.split(","):
            if "-" in rng:
                a, b = rng.split("-", 1)
                w = len(a) if a.startswith("0") else 0
                for i in range(int(a), int(b) + 1):
                    out.extend(expand_hostlist(f"{pre}{str(i).zfill(w)}{post}"))
            else:
                out.extend(expand_hostlist(f"{pre}{rng}{post}"))
    return out


def watched(item: str) -> bool:
    """Items whose change re-runs the audit: exactly what pairing_audit covers, plus base / card items."""
    return bool(AUDIT_WATCH.search(item) or PA.STATS_NAME.search(item) or PA.item_family(item) is not None)


def flag_id(x: dict) -> str:
    """Identity of one hard flag: stats item + comparison key, or the family pair (family / seed / pick / arms)."""
    if x.get("where") == "family":
        return f"family|{x.get('family')}|{x.get('seed')}|{x.get('pick')}|{x.get('arm_a')}~{x.get('arm_b')}"
    return f"{x.get('where')}|{x.get('key')}"


def meminfo_kb() -> tuple[int, int] | None:
    """(MemTotal, MemAvailable) of this host in kB."""
    try:
        with open("/proc/meminfo") as f:
            kv = dict(line.split(":", 1) for line in f if ":" in line)
        return int(kv["MemTotal"].split()[0]), int(kv["MemAvailable"].split()[0])
    except (OSError, KeyError, ValueError):
        return None


def _limit_child():                                  # preexec_fn of the audit child (login node = a GPU node)
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (AUDIT_RLIMIT_AS, AUDIT_RLIMIT_AS))


def parse_utc(s: str) -> float:
    import calendar
    return float(calendar.timegm(time.strptime(s, "%Y-%m-%dT%H:%M:%SZ")))


# ------------------------------------------------------------------------------------------------ configuration
class Config:
    def __init__(self, env=None):
        e = dict(os.environ if env is None else env)
        self.base = Path(e.get("E4AUTO_BASE") or HERE.parents[2]).resolve()
        self.code = Path(e.get("E4AUTO_CODE") or self.base / "code").resolve()
        self.root = Path(e.get("EXPR4_ROOT") or self.base.parent / "expr4").resolve()
        self.poll = max(MIN_POLL_S, int(e.get("E4AUTO_POLL_S") or 600))      # floor: no spinning on a config mistake
        self.until = e.get("E4AUTO_UNTIL") or "2027-01-31T00:00:00Z"
        self.node = e.get("E4AUTO_NODE") or ""
        self.partition = e.get("E4AUTO_PARTITION") or ""
        self.job_cpus = max(1, min(JOB_MAX_CPUS, int(e.get("E4AUTO_JOB_CPUS") or 2)))
        self.job_mem_mb = int(e.get("E4AUTO_JOB_MEM_MB") or 4096)     # honest request; guard caps tree RSS at 90 %
        self.job_rss_gib = round(0.9 * self.job_mem_mb / 1024, 2)
        self.keep_cpus = int(e.get("E4AUTO_KEEP_CPUS") or 8)          # largest lane-0 request: 8 CPUs
        self.keep_mem_mb = int(e.get("E4AUTO_KEEP_MEM_MB") or 65536)  # largest lane-0 request: 64 GB
        self.pending_policy = (e.get("E4AUTO_PENDING_POLICY") or "headroom").strip().lower()   # headroom | strict
        self.pending_wait = float(e["E4AUTO_PENDING_WAIT_S"]) if e.get("E4AUTO_PENDING_WAIT_S") else None
        self.config_file = self.base / "config.env"
        self.job_py = e.get("E4AUTO_JOB_PY") or str(self.base.parent / "gcca" / ".venv" / "bin" / "python")
        self.xm_glob = e.get("E4AUTO_XM_GLOB") or "P2_XM_ddpo_*"
        # XM scoring is OFF unless E4AUTO_XM_SCORING=1: off, the runner is a pairing-audit / W29-readout tool that makes
        # no Slurm call at all (one controller, no second submission system).
        self.xm_scoring = (e.get("E4AUTO_XM_SCORING", "0").strip() == "1")
        self.xm_scorer = self.code / XM_SCORER_REL                      # fixed path; content pinned (sha256)
        self.xm_formal_check = (e.get("E4AUTO_XM_FORMAL_CHECK", "1") != "0")   # xm_score's own measurement self-check
        self.require_manifest = (e.get("E4AUTO_REQUIRE_MANIFEST", "1") != "0")
        self.lock_path = Path(e.get("E4AUTO_LOCK") or self.base / "run" / "runner.lock")
        self.experiments = self.code / "expr4" / "ext" / "experiments"
        if self.root == self.base or self.base in self.root.parents or self.root in self.base.parents:
            raise SystemExit(f"E4AUTO_BASE and EXPR4_ROOT must be separate trees ({self.base} / {self.root})")


# ------------------------------------------------------------------------------------------------ Slurm (light calls)
class Slurm:
    """Thin wrappers; any failure returns None (callers fail closed: no submission)."""

    def __init__(self, user: str, timeout: int = 20):
        self.user, self.timeout = user, timeout

    def _run(self, args: list[str]) -> str | None:
        try:
            r = subprocess.run(args, capture_output=True, text=True, timeout=self.timeout)
        except (OSError, subprocess.SubprocessError):
            return None
        return r.stdout if r.returncode == 0 else None

    def own_jobs(self) -> list[dict] | None:
        out = self._run(["squeue", "-h", "-u", self.user, "-o", "%i|%j|%T|%N"])
        if out is None:
            return None
        rows = []
        for line in out.splitlines():
            p = line.strip().split("|")
            if len(p) >= 3:
                rows.append({"id": p[0], "name": p[1], "state": p[2], "nodes": p[3] if len(p) > 3 else ""})
        return rows

    def pending_on_node(self, node: str) -> list[dict] | None:
        """Own PENDING jobs that could land on `node`: requested there (%n, hostlist expanded; `squeue -w` does not list
        pinned pending jobs) or unpinned. Each: id, name, cpus, mem_mb, gpu, pinned, reason."""
        out = self._run(["squeue", "-h", "-u", self.user, "-t", "PD", "-o", "%i|%j|%n|%C|%m|%b|%r"])
        if out is None:
            return None
        hits = []
        for line in out.splitlines():
            if not line.strip():
                continue
            p = line.strip().split("|")
            if len(p) < 6:                    # unparsable: may land anywhere, request unknown (callers fail safe)
                hits.append({"id": p[0] or "?", "name": "", "cpus": None, "mem_mb": None, "gpu": True,
                             "pinned": False, "reason": "", "malformed": line.strip()[:120]})
                continue
            req = expand_hostlist(p[2])
            if not req or node in req:
                hits.append({"id": p[0], "name": p[1], "cpus": _int(p[3]), "mem_mb": mem_mb(p[4]),
                             "gpu": "gpu" in p[5].lower(), "pinned": bool(req), "reason": p[6] if len(p) > 6 else ""})
        return hits

    def running_on_node(self, node: str) -> list[dict] | None:
        """RUNNING jobs on `node` (anyone's): cpus, mem_mb, gpu."""
        out = self._run(["squeue", "-h", "-w", node, "-t", "R", "-o", "%i|%b|%C|%m"])
        if out is None:
            return None
        rows = []
        for line in out.splitlines():
            p = line.strip().split("|")
            if len(p) >= 4:
                rows.append({"id": p[0], "gpu": "gpu" in p[1].lower(), "cpus": _int(p[2]), "mem_mb": mem_mb(p[3])})
        return rows

    def node_info(self, node: str) -> dict | None:
        """scontrol -d show node: free CPUs, free memory (RealMemory - MemSpecLimit - AllocMem), GPUs, GPUs in use."""
        out = self._run(["scontrol", "-d", "show", "node", node])
        if out is None:
            return None
        kv = {}
        for tok in out.split():
            if "=" in tok:
                k, v = tok.split("=", 1)
                kv.setdefault(k, v)
        try:
            tot = int(kv.get("CPUEfctv") or kv.get("CPUTot"))
            return {"state": kv.get("State", ""), "cpus_free": tot - int(kv.get("CPUAlloc", 0)),
                    "mem_free_mb": int(kv.get("RealMemory")) - int(kv.get("MemSpecLimit", 0) or 0)
                    - int(kv.get("AllocMem", 0)),
                    "partitions": [x for x in kv.get("Partitions", "").split(",") if x],
                    "gpus": gres_gpus(kv.get("Gres", "")),
                    "gres_ok": gres_gpus(kv.get("Gres", ""), strict=True) is not None,
                    "gpus_used": gres_gpus(kv["GresUsed"], strict=True) if "GresUsed" in kv else None}
        except (TypeError, ValueError):
            return None

    def bf_interval(self) -> int | None:
        out = self._run(["scontrol", "show", "config"])
        m = re.search(r"bf_interval=(\d+)", out or "")
        return int(m.group(1)) if m else None

    def sbatch(self, args: list[str]) -> str | None:
        out = self._run(["sbatch", "--parsable"] + args)
        return out.strip().split(";")[0] if out and out.strip() else None

    def job_state(self, jid: str) -> str | None:
        """squeue state, '' when the job left the queue, None when squeue failed."""
        out = self._run(["squeue", "-h", "-j", str(jid), "-o", "%T"])
        if out is None:
            out2 = self._run(["squeue", "-h", "-u", self.user, "-o", "%i"])
            if out2 is not None and str(jid) not in out2.split():
                return ""
            return None
        st = out.strip()
        return "" if st.split(" ")[0] in SLURM_ENDED else st

    def pending_reason(self, jid: str) -> str | None:
        out = self._run(["squeue", "-h", "-j", str(jid), "-o", "%r"])
        return None if out is None else out.strip()

    def scancel(self, jid: str, name: str) -> bool:
        """Cancel only our own job: id AND name AND user must all match (scancel filters are ANDed)."""
        return self._run(["scancel", f"--name={name}", f"--user={self.user}", str(jid)]) is not None


# ------------------------------------------------------------------------------------------------ runner
class Runner:
    def __init__(self, cfg: Config, slurm: Slurm | None = None, clock=time.time, sleep=time.sleep):
        self.cfg = cfg
        self.slurm = slurm or Slurm(username())
        self.clock, self.sleep = clock, sleep
        self.host = socket.gethostname()
        self.started = utcnow()
        self.tick_n = 0
        self.stop = False
        b = cfg.base
        self.d = {"out": b / "out", "state": b / "state", "logs": b / "logs", "run": b / "run"}
        for p in self.d.values():
            p.mkdir(parents=True, exist_ok=True)
        self.index = self._load(self.d["out"] / "INDEX.json") or {}
        self.index.setdefault("tasks", {})
        self.index.setdefault("events", [])
        self.code_status = {"ok": None, "sha256": None, "problem": None}
        self.meminfo = meminfo_kb

    # ---------------------------------------------------------------- io (writes only under E4AUTO_BASE)
    def _w(self, path: Path, text: str) -> Path:
        path = Path(path).resolve()
        if self.cfg.base not in path.parents:
            raise RuntimeError(f"refusing to write outside E4AUTO_BASE: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.tmp{os.getpid()}")
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
        return path

    def _wj(self, path: Path, obj) -> Path:
        return self._w(path, json.dumps(obj, indent=1, default=str) + "\n")

    @staticmethod
    def _load(path: Path):
        try:
            return json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def log(self, task: str, msg: str) -> None:
        p = self.d["logs"] / "runner.log"
        try:
            if p.is_file() and p.stat().st_size > LOG_MAX:
                os.replace(p, p.with_suffix(".log.1"))
            with open(p, "a", encoding="utf-8") as f:
                f.write(f"{utcnow()} [{task}] {msg}\n")
        except OSError:
            pass

    def event(self, task: str, what: str) -> None:
        self.index["events"] = (self.index.get("events") or [])[-99:] + [{"utc": utcnow(), "task": task, "what": what}]
        self.log(task, what)

    def task_state(self, name: str) -> dict:
        return self.index["tasks"].setdefault(name, {})

    def set_reason(self, name: str, status: str, reason: str) -> None:
        """Record a task status; log only when status / reason changed (no log spam on idle ticks)."""
        t = self.task_state(name)
        if (t.get("status"), t.get("reason")) != (status, reason):
            self.event(name, f"{status}: {reason}")
        t.update(status=status, reason=reason, checked_utc=utcnow())

    def heartbeat(self, phase: str) -> None:
        self._wj(self.d["state"] / "heartbeat.json",
                 {"utc": utcnow(), "epoch": self.clock(), "pid": os.getpid(), "host": self.host, "tick": self.tick_n,
                  "phase": phase, "version": VERSION, "poll_s": self.cfg.poll})

    def write_index(self) -> None:
        self.index.update(schema="expr4_auto_index/1", updated_utc=utcnow(),
                          runner={"version": VERSION, "pid": os.getpid(), "host": self.host, "started_utc": self.started,
                                  "tick": self.tick_n, "poll_s": self.cfg.poll, "code": self.code_status,
                                  "read_only_root": "EXPR4_ROOT is never written"})
        self._wj(self.d["out"] / "INDEX.json", self.index)

    # ---------------------------------------------------------------- code manifest
    def check_code(self) -> bool:
        """Every file listed in MANIFEST.sha256 matches; a malformed line, or a *.py / *.sh under code/ that the
        manifest does not list (HERE is first on sys.path: a stray json.py would be imported), is a mismatch too."""
        man = self.cfg.code / "MANIFEST.sha256"
        self._check_config_env()
        if not man.is_file():
            ok = not self.cfg.require_manifest
            self.code_status = {"ok": ok, "sha256": None, "problem": "no MANIFEST.sha256 in the code copy",
                                "config_env_sha256": self.index.get("config_env_sha256")}
            return ok
        bad, listed = [], set()
        cache = getattr(self, "_man_cache", {})              # rel -> ((size, mtime_ns), sha): rehash changed files only
        for line in man.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            parts = line.split(None, 1)
            if len(parts) != 2 or not re.fullmatch(r"[0-9a-f]{64}", parts[0]):
                bad.append(f"malformed manifest line {line[:60]!r}")
                continue
            want, rel = parts
            rel = rel.strip().lstrip("*")
            if rel.startswith("./"):
                rel = rel[2:]
            listed.add(rel)
            f = self.cfg.code / rel
            st = self._fstat(f)
            got = cache[rel][1] if st and rel in cache and cache[rel][0] == st else sha256_file(f)
            if st:
                cache[rel] = (st, got)
            if got != want:
                bad.append(rel)
        self._man_cache = cache
        try:
            extra = sorted(r for r in (p.relative_to(self.cfg.code).as_posix() for p in self.cfg.code.rglob("*")
                                       if p.suffix in (".py", ".sh") and p.is_file()) if r not in listed)
        except OSError as ex:
            extra = [f"cannot list code/: {ex}"]
        bad += [f"unlisted {r}" for r in extra]
        self.code_status = {"ok": not bad, "sha256": sha256_file(man),
                            "problem": f"{len(bad)} problem(s) against MANIFEST: {bad[:5]}" if bad else None,
                            "config_env_sha256": self.index.get("config_env_sha256")}
        return not bad

    def _check_config_env(self) -> None:
        """config.env (sourced at start by expr4_auto.sh) is hashed into INDEX; every change is logged."""
        got = sha256_file(self.cfg.config_file)
        old = self.index.get("config_env_sha256", "unset")
        if got != old:
            if old != "unset":
                self.event("runner", f"config.env changed {str(old)[:12]} -> {str(got)[:12]} (takes effect at the next "
                                     "restart)")
            self.index["config_env_sha256"] = got

    # ---------------------------------------------------------------- ext state (read only)
    def ext_items(self, pattern=None) -> list[str]:
        try:
            names = sorted(p.name for p in (self.cfg.root / "ext").iterdir() if p.is_dir())
        except OSError:
            return []
        return [n for n in names if pattern is None or pattern(n)]

    def status_of(self, item: str) -> dict:
        st = self._load(self.cfg.root / "ext" / item / "STATUS.json")
        if not isinstance(st, dict):
            return {"state": None, "ended": None}
        return {"state": st.get("state"), "ended": st.get("ended")}

    @staticmethod
    def _fstat(p: Path):
        try:
            s = p.stat()
            return [s.st_size, s.st_mtime_ns]
        except OSError:
            return None

    # ---------------------------------------------------------------- (a) pairing audit
    def task_pairing(self) -> None:
        name = "pairing_audit"
        t = self.task_state(name)
        snap = {}
        for it in self.ext_items(watched):
            st = self.status_of(it)
            ent = [st["state"], st["ended"]]
            if st["state"] in ENDED:
                d = self.cfg.root / "ext" / it
                ent += [self._fstat(d / f) for f in PA.INDEX_FILES + tuple(PA.STATS_FILES.values())]
            snap[it] = ent
        code = [sha256_file(HERE / "pairing_audit.py"), sha256_file(HERE / "pairing_guard.py"),
                self.code_status.get("sha256")]
        h = sha256_obj({"snap": snap, "code": code})
        if t.get("input_hash") == h or t.get("blocked_hash") == h:
            return
        mi = self.meminfo()
        if mi and mi[1] < MIN_AVAIL_FRACTION * mi[0]:            # the login node is a GPU node: never squeeze it
            self.set_reason(name, "WAITING", f"login-node MemAvailable {mi[1] // 1024} MB < 25 % of MemTotal "
                                             f"{mi[0] // 1024} MB: audit deferred")
            return
        prev = t.get("snapshot") or {}
        changed = sorted(k for k in snap if (prev.get(k) or [None, None])[:2] != snap[k][:2])
        try:
            rep, md = self._run_audit_child()
        except Exception as ex:                         # noqa: BLE001
            n = t.get("errors", {}).get(h, 0) + 1
            t.setdefault("errors", {})[h] = n
            self.log(name, "ERROR " + "".join(traceback.format_exception(ex))[-2000:])
            if n >= MAX_ATTEMPTS:
                t["blocked_hash"] = h
                self.set_reason(name, "BLOCKED", f"{n} errors on the same inputs; waiting for an input change")
            else:
                self.set_reason(name, "ERROR", f"{type(ex).__name__}: {ex}"[:300])
            return
        od = self.d["out"] / "pairing"
        self._wj(od / "PAIRING_AUDIT.json", rep)
        self._w(od / "PAIRING_AUDIT.md", md)
        stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        self._wj(od / "history" / f"{stamp}_{rep['verdict']}.json",
                 {k: rep[k] for k in ("generated_utc", "verdict", "counts", "hard_flags", "unknown", "inputs")})
        old_verdict = t.get("verdict")
        hard = rep["hard_flags"]
        formal = [x for x in hard if x.get("where") != "family"]
        family = [x for x in hard if x.get("where") == "family"]
        keys = sorted({flag_id(x) for x in hard})
        old_keys = t.get("hard_keys")
        t.update(input_hash=h, snapshot=snap, verdict=rep["verdict"], counts=rep["counts"], last_run_utc=utcnow(),
                 inputs_sha256=rep["inputs"]["sha256"], triggered_by=changed[:40], hard_keys=keys,
                 hard_formal=len(formal), hard_family=len(family),
                 hard_flags=[{"where": x.get("where"), "key": x.get("key") or flag_id(x),
                              "detail": str(x.get("detail") or x.get("label"))[:300]} for x in hard][:50],
                 unknown=[{"where": x.get("where"), "detail": str(x.get("detail"))[:300]} for x in rep["unknown"]][:50],
                 output="out/pairing/PAIRING_AUDIT.md", errors={})
        t.pop("blocked_hash", None)
        self.set_reason(name, "DONE", f"verdict {rep['verdict']} (hard: formal comparisons {len(formal)}, family-level "
                                      f"{len(family)}; unknown {rep['counts']['unknown']}); triggered by "
                                      f"{changed[:8] or ['start']}")
        if rep["verdict"] != old_verdict:
            self.event(name, f"verdict changed {old_verdict} -> {rep['verdict']}")
        if old_keys is not None and keys != old_keys:
            new, gone = sorted(set(keys) - set(old_keys)), sorted(set(old_keys) - set(keys))
            self.event(name, f"hard-flag set changed: +{new[:10]} -{gone[:10]}")
        alert = self.d["out"] / "ALERT_PAIRING.txt"
        if rep["verdict"] in ("UNMATCHED_UPDATE", "UNKNOWN"):
            head = (f"Hard flags: {len(formal)} on formal comparisons / stats items, {len(family)} family-level "
                    "(unequal updates within an item family; not by themselves a formal comparison).\n\n")
            self._w(alert, head + md.split("## Family pairs")[0])
        elif alert.is_file():
            self._w(alert, f"cleared {utcnow()}: verdict {rep['verdict']}\n")

    def _run_audit_child(self):
        """pairing_audit.py in a child process (the loop stays small; a crash or a hang cannot take it down; address
        space capped at 2 GiB)."""
        stage = self.d["run"] / "tmp" / f"pairing_{os.getpid()}"
        shutil.rmtree(stage, ignore_errors=True)
        cmd = [sys.executable, "-B", str(HERE / "pairing_audit.py"), "--root", str(self.cfg.root), "--out", str(stage)]
        if self.cfg.experiments.is_dir():
            cmd += ["--experiments", str(self.cfg.experiments)]
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", TMPDIR=str(self.d["run"] / "tmp"))
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=AUDIT_TIMEOUT_S, env=env,
                           preexec_fn=_limit_child)
        try:
            if r.returncode != 0:
                raise RuntimeError(f"pairing_audit.py rc {r.returncode}: {r.stderr.strip()[-600:]}")
            rep = json.loads((stage / "PAIRING_AUDIT.json").read_text(encoding="utf-8"))
            md = (stage / "PAIRING_AUDIT.md").read_text(encoding="utf-8")
        finally:
            shutil.rmtree(stage, ignore_errors=True)
        return rep, md

    # ---------------------------------------------------------------- (b) XM scoring
    def _xm_paths(self):
        return self.cfg.xm_scorer, self.cfg.code / XM_PREREG_REL, self.cfg.code / GUARD_REL

    def xm_preconditions(self) -> tuple[str | None, dict]:
        """(skip reason or None, facts) for the scorer / prereg / guard / node / python."""
        scorer, prereg, guard = self._xm_paths()
        facts = {"scorer": str(scorer), "scorer_sha256": sha256_file(scorer), "prereg_sha256": sha256_file(prereg)}
        if not scorer.is_file():
            return (f"xm_score.py absent from the synced code copy ({XM_SCORER_REL}); build the bundle with "
                    "MATH_REF 784f2e9 (README, 'Sync the XM scorer')"), facts
        txt = scorer.read_text(encoding="utf-8", errors="replace")
        if "--root" not in txt or "--out" not in txt:
            return "xm_score.py found but it does not take --root / --out (the runner's interface); not run", facts
        if facts["scorer_sha256"] != XM_SCORER_SHA256:
            return (f"xm_score.py in the code copy differs from the pinned scorer (sha256 "
                    f"{str(facts['scorer_sha256'])[:12]} != {XM_SCORER_SHA256[:12]}, the 784f2e9 blob); not run"), facts
        if facts["prereg_sha256"] != XM_PREREG_SHA256:
            return (f"{XM_PREREG_REL} in the code copy is missing or differs from the pushed pre-registration "
                    f"(sha256 {str(facts['prereg_sha256'])[:12]} != {XM_PREREG_SHA256[:12]}); never scored against an "
                    "edited file"), facts
        if not guard.is_file():
            return f"memory guard {GUARD_REL} missing from the code copy", facts
        if not self.cfg.node:
            return "E4AUTO_NODE not set in config.env: no CPU job is submitted", facts
        if not os.access(self.cfg.job_py, os.X_OK):
            return f"job python not executable ({self.cfg.job_py}); set E4AUTO_JOB_PY", facts
        return None, facts

    def _gpu_state(self, info: dict, gpu_run: list) -> tuple[bool, bool]:
        """(node has a GPU, every GPU of the node is in use): scontrol -d GresUsed when present, else running jobs."""
        gpus = info.get("gpus") or 0
        used = info.get("gpus_used")
        if used is None:
            used = len(gpu_run)
        return gpus > 0, gpus > 0 and used >= gpus

    def node_ready(self) -> tuple[bool, str]:
        """Submit only if our job can start now and, afterwards, every own pending job that could land on the node,
        and a lane-sized GPU job (E4AUTO_KEEP_*), can still start: per job, need <= free now - ours, plus, for a job
        that needs a GPU while every GPU of the node is busy, what the smallest running GPU job releases (that job
        cannot start before then anyway). Free memory = RealMemory - MemSpecLimit - AllocMem. No lane / node list."""
        s, node, c = self.slurm, self.cfg.node, self.cfg
        jobs = s.own_jobs()
        if jobs is None:
            return False, "squeue failed (fail closed)"
        mine = [j for j in jobs if j["name"].startswith(JOB_PREFIX)]
        if mine:
            return False, f"own {JOB_PREFIX} job in the queue ({mine[0]['id']} {mine[0]['state']})"
        pend = s.pending_on_node(node)
        if pend is None:
            return False, "squeue (pending) failed (fail closed)"
        if pend and c.pending_policy == "strict":
            return False, (f"own pending job(s) {[p['id'] for p in pend][:3]} could land on the node "
                           "(E4AUTO_PENDING_POLICY=strict)")
        info = s.node_info(node)
        if info is None:
            return False, "scontrol show node failed (fail closed)"
        st = info["state"].upper()
        if not st.startswith(NODE_OK_STATES) or any(f in st for f in NODE_BAD_FLAGS):
            return False, f"node state {info['state']}"
        if info["cpus_free"] < c.job_cpus or info["mem_free_mb"] < c.job_mem_mb:
            return False, f"node lacks {c.job_cpus} CPUs / {c.job_mem_mb} MB now ({info})"
        run = s.running_on_node(node)
        if run is None:
            return False, "squeue (running jobs) failed (fail closed)"
        gpu_run = [r for r in run if r["gpu"]]
        if any(r["cpus"] is None or r["mem_mb"] is None for r in gpu_run) or \
                any(p["cpus"] is None or p["mem_mb"] is None for p in pend):
            return False, "could not parse a job's CPU / memory request (fail closed)"
        _, all_busy = self._gpu_state(info, gpu_run)
        back_cpu = back_mem = 0
        if all_busy and gpu_run:
            small = min(gpu_run, key=lambda r: (r["mem_mb"], r["cpus"]))
            back_cpu, back_mem = small["cpus"], small["mem_mb"]
        left_cpu, left_mem = info["cpus_free"] - c.job_cpus, info["mem_free_mb"] - c.job_mem_mb
        wants = [("lane-sized GPU job (E4AUTO_KEEP_*)", c.keep_cpus, c.keep_mem_mb, True)] + \
                [(f"pending {p['id']}", p["cpus"], p["mem_mb"], p["gpu"]) for p in pend]
        short = []
        for what, cpu, mem, gpu in wants:
            cr_cpu, cr_mem = (back_cpu, back_mem) if gpu else (0, 0)
            if cpu > left_cpu + cr_cpu or mem > left_mem + cr_mem:
                short.append(f"{what} needs {cpu} CPU / {mem} MB, would have {left_cpu + cr_cpu} / {left_mem + cr_mem}")
        facts = (f"free {info['cpus_free']} CPU / {info['mem_free_mb']} MB, GPUs busy {all_busy} "
                 f"({len(gpu_run)} GPU jobs / {info['gpus']}), release credit {back_cpu} CPU / {back_mem} MB, "
                 f"pending here {[p['id'] for p in pend][:3]}")
        if short:
            return False, f"our job would leave too little: {short[:3]} ({facts})"
        self._node_partitions = info.get("partitions") or []
        return True, f"node ok ({facts})"

    def must_yield(self, t: dict) -> str | None:
        """While our job RUNS: a reason to cancel it when it is what blocks an own non-e4auto pending job that could
        land on the node (it fits in free + ours but not in free; a GPU job only while a GPU is free), or when the
        node's GPU is free and an own pinned GPU job has waited > 60 s for resources. Fail safe: a pending job whose
        line or request does not parse, or a node Gres that does not parse, is a reason to yield; so are
        SLURM_FAILS_YIELD consecutive failed Slurm queries."""
        s, node, c = self.slurm, self.cfg.node, self.cfg
        pend = s.pending_on_node(node)
        info = run = None
        if pend is not None:
            info, run = s.node_info(node), s.running_on_node(node)
        if pend is None or info is None or run is None:
            n = t["slurm_fail"] = t.get("slurm_fail", 0) + 1
            return f"Slurm queries failed {n} times in a row (fail safe)" if n >= SLURM_FAILS_YIELD else None
        t["slurm_fail"] = 0
        others = [p for p in pend if not p["name"].startswith(JOB_PREFIX)]
        now = self.clock()
        seen = t.setdefault("pend_seen", {})
        for k in [k for k in seen if k not in {p["id"] for p in others}]:
            del seen[k]
        for p in others:
            seen.setdefault(p["id"], now)
        bad = [p for p in others if p["cpus"] is None or p["mem_mb"] is None]
        if bad:
            return f"cannot parse own pending job {bad[0]['id']} ({bad[0].get('malformed') or 'request'}) (fail safe)"
        if not others:
            return None
        if not info.get("gres_ok", True):
            return "cannot parse the node's Gres (fail safe)"
        has_gpu, all_busy = self._gpu_state(info, [r for r in run if r["gpu"]])
        gpu_free = has_gpu and not all_busy
        for p in others:
            if p["gpu"] and not gpu_free:
                continue
            fits_now = p["cpus"] <= info["cpus_free"] and p["mem_mb"] <= info["mem_free_mb"]
            fits_without_us = (p["cpus"] <= info["cpus_free"] + c.job_cpus
                               and p["mem_mb"] <= info["mem_free_mb"] + c.job_mem_mb)
            if fits_without_us and not fits_now:
                return (f"own pending job {p['id']} ({p['cpus']} CPU / {p['mem_mb']} MB) fits only without our job "
                        f"(free {info['cpus_free']} / {info['mem_free_mb']})")
        for p in others:
            if p["gpu"] and p.get("pinned") and gpu_free and now - seen[p["id"]] > 60 \
                    and p.get("reason", "") in ("Resources", "Priority", "None"):
                return f"node GPU free and own pinned GPU job {p['id']} pending {int(now - seen[p['id']])} s ({p['reason']})"
        return None

    def pending_wait(self) -> float:
        if self.cfg.pending_wait is not None:
            return self.cfg.pending_wait
        if getattr(self, "_pend_wait", None) is None:
            bf = self.slurm.bf_interval()
            self._pend_wait = 2.5 * (bf or 30)                # about 2 x bf_interval: backfill gets its chance
        return self._pend_wait

    def _xm_job_script(self, outdir: Path, input_hash: str, facts: dict) -> str:
        c = self.cfg
        q = shlex.quote
        tmp = str(outdir) + ".tmp"
        scratch = str(self.d["run"] / "tmp")
        scorer, _, guard = self._xm_paths()
        n = c.job_cpus
        receipt = ("import json,sys; json.dump({'rc': int(sys.argv[1]), 'start': sys.argv[2], 'end': sys.argv[3], "
                   "'job': sys.argv[4], 'input_hash': sys.argv[5], 'scorer_sha256': sys.argv[6], "
                   "'prereg_sha256': sys.argv[7], 'min_avail_gib': sys.argv[9]}, open(sys.argv[8], 'w'), indent=1)")
        return "\n".join([
            "#!/bin/bash",
            "# expr4_auto XM scoring job (CPU only, written by runner.py). Every write stays under E4AUTO_BASE.",
            f"# Guard: tree RSS <= {c.job_rss_gib} GiB; stop when node MemAvailable < {int(MIN_AVAIL_FRACTION * 100)} % of MemTotal.",
            "set -u",
            f'export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS={n} MKL_NUM_THREADS={n} OPENBLAS_NUM_THREADS={n}',
            f"export TORCH_NUM_THREADS={n} NUMEXPR_NUM_THREADS={n} PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1",
            "export HF_HUB_OFFLINE=1",
            f"export TMPDIR={q(scratch)} XDG_CACHE_HOME={q(scratch)} TORCH_HOME={q(scratch)} MPLCONFIGDIR={q(scratch)}",
            f"OUT={q(tmp)}",
            'mkdir -p "$OUT" "$TMPDIR"',
            "START=$(date -u +%FT%TZ)",
            "TOT_KB=$(awk '/^MemTotal:/ {print $2}' /proc/meminfo)",
            "AV_KB=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)",
            f'MINAV=$(awk -v t="$TOT_KB" \'BEGIN {{printf "%.2f", t * {MIN_AVAIL_FRACTION} / 1048576}}\')',
            f"if ! echo {q(XM_SCORER_SHA256 + '  ' + str(scorer))} | sha256sum -c --status 2>/dev/null; then",
            '  echo "xm_score.py differs from the pinned sha256 at start: not run" > "$OUT/xm_score.log"; RC=96',
            f'elif [ "$AV_KB" -lt $(( TOT_KB / {int(round(1 / MIN_AVAIL_FRACTION))} )) ]; then',
            '  echo "MemAvailable $AV_KB kB < 25 % of MemTotal $TOT_KB kB at start: not starting" > "$OUT/xm_score.log"; RC=98',
            "else",
            f"  /usr/bin/python3 {q(str(guard))} --rss-gib {c.job_rss_gib} --rss-gib-gpu {c.job_rss_gib} "
            '--min-avail-gib "$MINAV" '
            f"--node {q(c.node)} "
            f'--log "$OUT/guard.jsonl" -- nice -n 19 ionice -c3 {q(c.job_py)} {q(str(scorer))} '
            f'--root {q(str(c.root))} --out "$OUT"{" --formal-check" if c.xm_formal_check else ""} '
            '> "$OUT/xm_score.log" 2>&1',
            "  RC=$?",
            "fi",
            f"/usr/bin/python3 -c {q(receipt)} \"$RC\" \"$START\" \"$(date -u +%FT%TZ)\" \"${{SLURM_JOB_ID:-}}\" "
            f"{q(input_hash)} {q(str(facts['scorer_sha256']))} {q(str(facts['prereg_sha256']))} \"$OUT/RECEIPT.json\" "
            '"$MINAV"',
            "exit 0", ""])

    # transient outcomes (guard rc 98, still pending, yielded, sbatch failure): back off, poll * 2**min(n, 4)
    def _xm_transient(self, t: dict, h: str, why: str) -> None:
        b = t.get("backoff") or {}
        n = b.get("n", 0) + 1 if b.get("hash") == h else 1
        wait = self.cfg.poll * 2 ** min(n, 4)
        t["backoff"] = {"hash": h, "n": n, "until": self.clock() + wait, "why": why}
        self.set_reason("xm_score", "WAITING", f"{why}; next try in {int(wait)} s (transient {n}; submissions "
                                               f"{t.get('submits', {}).get(h, 0)}/{MAX_SUBMITS})")

    def _xm_fail(self, t: dict, h: str, why: str) -> None:
        n = t.setdefault("attempts", {})[h] = t.get("attempts", {}).get(h, 0) + 1
        self.set_reason("xm_score", "WAITING" if n < MAX_ATTEMPTS else "BLOCKED",
                        f"{why} (failed runs {n}/{MAX_ATTEMPTS} on these inputs)")

    def _xm_cancel_pending(self, t: dict, waited: float) -> None:
        """Our job is still PENDING after the wait: read its reason, cancel it (id + name + user)."""
        job = t["job"]
        h = job["input_hash"]
        reason = self.slurm.pending_reason(job["id"])
        if not self.slurm.scancel(job["id"], JOB_PREFIX + "xm"):
            self.set_reason("xm_score", "WAITING", f"job {job['id']} still PENDING; scancel failed, retried next check")
            return
        t.pop("job", None)
        self.event("xm_score", f"own job {job['id']} still PENDING ({reason}) after {int(waited)} s: cancelled")
        if reason is not None and reason not in TRANSIENT_PENDING:
            t.setdefault("blocked", {})[h] = f"pending reason {reason!r} does not clear by waiting"
            self.set_reason("xm_score", "BLOCKED", f"job {job['id']} pending with reason {reason!r}, which does not "
                                                   "clear by waiting (fix it, then touch RETRY_XM)")
            return
        self._xm_transient(t, h, f"job {job['id']} still PENDING ({reason}) after {int(waited)} s: cancelled (own job)")

    def _xm_collect(self, t: dict) -> None:
        """A recorded job left the queue: read its receipt, publish its output dir."""
        job = t["job"]
        tmp = Path(job["outdir"] + ".tmp")
        rec = self._load(tmp / "RECEIPT.json")
        h = job["input_hash"]
        t.pop("job", None)
        t.pop("pend_seen", None)
        t.pop("slurm_fail", None)
        if isinstance(rec, dict) and rec.get("rc") == 0:
            final = Path(job["outdir"])
            os.replace(tmp, final)
            outs = sorted(str(p.relative_to(final)) for p in final.rglob("*") if p.is_file())
            reading = xm_reading(final)
            t.update(done_hash=h, last_result={"job": job["id"], "status": "DONE", "utc": utcnow(),
                                               "outdir": str(final.relative_to(self.cfg.base)), "files": outs[:50],
                                               "reading": reading, "receipt": rec})
            self._w(self.d["out"] / "xm" / "LATEST.txt",
                    str(final.relative_to(self.cfg.base)) + "\n" + xm_summary(reading) + "\n")
            self.event("xm_score", f"job {job['id']} DONE -> {final.name}; {xm_summary(reading)}")
            self.set_reason("xm_score", "DONE", f"scored: {xm_summary(reading)}; see out/xm/LATEST.txt")
            return
        if job.get("yielded"):                                 # cancelled by us to yield: never a failed run
            t["last_result"] = {"job": job["id"], "status": "YIELDED", "why": job["yielded"], "utc": utcnow()}
            self._xm_transient(t, h, f"job {job['id']} cancelled to yield: {job['yielded']}")
            return
        if rec is None:
            t["last_result"] = {"job": job["id"], "status": "NO_RECEIPT", "utc": utcnow()}
            self.event("xm_score", f"job {job['id']} ended without a receipt (time limit / OOM / cancelled)")
            self._xm_fail(t, h, f"job {job['id']} ended without a receipt")
            return
        rc = rec.get("rc")
        why = {96: "not run: scorer differs from the pin at start", 97: "stopped by the guard (RSS)",
               98: "not started: node MemAvailable < 25 % of MemTotal"}.get(
            rc, f"rc {rc}")
        t["last_result"] = {"job": job["id"], "status": "FAILED", "why": why, "utc": utcnow(),
                            "log": str((tmp / "xm_score.log").relative_to(self.cfg.base))}
        self.event("xm_score", f"job {job['id']} {why}; output kept in {tmp.name}")
        if rc == 98:
            self._xm_transient(t, h, f"job {job['id']} {why}")
        else:
            self._xm_fail(t, h, f"job {job['id']} {why}")

    def _xm_prune(self, keep_out: str | None = None) -> None:
        """Bounded leftovers under out/xm: newest 3 *.tmp output dirs, newest 20 job scripts / slurm logs."""
        xd = self.d["out"] / "xm"

        def newest_first(paths):
            return sorted(paths, key=lambda p: (self._fstat(p) or [0, 0])[1], reverse=True)
        tmps = [p for p in newest_first(xd.glob("*.tmp")) if p.is_dir() and str(p) != f"{keep_out}.tmp"
                and re.fullmatch(r"\d{8}T\d{6}Z_[0-9a-f]{8}\.tmp", p.name)]
        for p in tmps[KEEP_TMP_DIRS:]:
            shutil.rmtree(p, ignore_errors=True)
        for pat in ("xm_*.sbatch", "slurm-*.out"):
            for p in newest_first((xd / "jobs").glob(pat))[KEEP_JOB_FILES:]:
                try:
                    p.unlink()
                except OSError:
                    pass

    def _xm_track(self, t: dict) -> None:
        """A job of ours is (or was) in the queue: watch it; never submits in the same pass."""
        name, job = "xm_score", t["job"]
        st = self.slurm.job_state(job["id"])
        if st is None:
            n = t["slurm_fail"] = t.get("slurm_fail", 0) + 1
            if n >= SLURM_FAILS_YIELD and not job.get("yielded"):
                self._xm_yield(t, f"squeue failed {n} times in a row while checking our job (fail safe)")
            else:
                self.set_reason(name, "WAITING", f"squeue failed while checking our job {job['id']} ({n} in a row)")
            return
        waited = self.clock() - job["submitted_epoch"]
        if st == "PENDING":
            t["slurm_fail"] = 0
            if waited > self.pending_wait():
                self._xm_cancel_pending(t, waited)
            else:
                self.set_reason(name, "WAITING", f"job {job['id']} PENDING")
            return
        if st:
            if st != "RUNNING" or job.get("yielded"):
                t["slurm_fail"] = 0
            why = self.must_yield(t) if st == "RUNNING" and not job.get("yielded") else None
            if why:
                self._xm_yield(t, why)
                return
            self.set_reason(name, "RUNNING", f"job {job['id']} {st}")
            return
        self._xm_collect(t)
        self._xm_prune()

    def _xm_yield(self, t: dict, why: str) -> None:
        """Cancel our recorded job (id + name + user); its end is then transient, never a failed run."""
        job = t["job"]
        if self.slurm.scancel(job["id"], JOB_PREFIX + "xm"):
            job["yielded"] = why
            self.event("xm_score", f"own job {job['id']} cancelled (yield): {why}")
            self.set_reason("xm_score", "WAITING", f"job {job['id']} cancelled (yield): {why}")
        else:
            self.set_reason("xm_score", "RUNNING", f"job {job['id']} should be cancelled ({why}) but scancel failed; "
                                                   "retried at the next check")

    def _xm_hash(self, states: dict, facts: dict) -> str:
        """Input hash: PASS / terminal-failed items with their end time. Unfinished items (WAITING, RUNNING, a newly
        listed item) are left out: the scorer's verdict can only change when an item ends."""
        cls = {}
        for k, v in states.items():
            s = str(v["state"] or "")
            if s == "PASS" or any(f in s.upper() for f in TERMINAL_FAIL):
                cls[k] = [s, v["ended"]]
        return sha256_obj({"items": cls, "scorer": facts["scorer_sha256"], "prereg": facts["prereg_sha256"]})

    def task_xm(self) -> None:
        name = "xm_score"
        t = self.task_state(name)
        if t.get("job"):                                       # also when scoring was switched off: watch, never submit
            self._xm_track(t)
            return
        if not self.cfg.xm_scoring:
            self.set_reason(name, "OFF", "XM scoring disabled (E4AUTO_XM_SCORING is not 1): no Slurm call is made")
            return
        items = self.ext_items(lambda n: fnmatch.fnmatchcase(n, self.cfg.xm_glob))
        states = {it: self.status_of(it) for it in items}
        t["items"] = {k: v["state"] for k, v in states.items()}
        passed = [k for k, v in states.items() if v["state"] == "PASS"]
        if not passed:
            self.set_reason(name, "WAITING", f"no {self.cfg.xm_glob} item PASS yet ({t['items'] or 'none present'})")
            return
        skip, facts = self.xm_preconditions()
        h = self._xm_hash(states, facts)
        t["facts"] = facts
        retry = self.cfg.base / "RETRY_XM"
        if retry.exists() or retry.is_symlink():               # operator: clear the counters of the current inputs once
            try:
                retry.unlink()                                 # only a removed file clears anything (no repeat clearing)
            except OSError as ex:
                self.set_reason(name, "BLOCKED", f"RETRY_XM present but cannot be removed ({ex}); counters not cleared "
                                                 "(create it with `touch` as the runner's user)")
                return
            for k in ("submits", "attempts", "blocked"):
                (t.get(k) or {}).pop(h, None)
            t.pop("backoff", None)
            self.event(name, f"RETRY_XM: counters cleared for inputs {h[:12]}")
        if t.get("done_hash") == h:
            self.set_reason(name, "DONE", f"scored for the current XM states ({len(passed)} PASS): "
                                          f"{xm_summary((t.get('last_result') or {}).get('reading'))}; see out/xm/LATEST.txt")
            return
        if skip:
            self.set_reason(name, "SKIPPED", skip)
            return
        if h in (t.get("blocked") or {}):
            self.set_reason(name, "BLOCKED", f"{t['blocked'][h]} (touch RETRY_XM after fixing it)")
            return
        if t.get("attempts", {}).get(h, 0) >= MAX_ATTEMPTS:
            self.set_reason(name, "BLOCKED", f"{MAX_ATTEMPTS} failed runs on these inputs; see the job logs "
                                             "(touch RETRY_XM to try again)")
            return
        n_sub = t.get("submits", {}).get(h, 0)
        if n_sub >= MAX_SUBMITS:
            self.set_reason(name, "BLOCKED", f"{MAX_SUBMITS} submissions on these inputs without a result "
                                             "(touch RETRY_XM to try again)")
            return
        b = t.get("backoff") or {}
        if b.get("hash") == h and self.clock() < b.get("until", 0):
            self.set_reason(name, "WAITING", f"backing off after: {b.get('why')} (until "
                                             f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(b['until']))})")
            return
        ok, why = self.node_ready()
        if not ok:
            self.set_reason(name, "WAITING", f"not submitting: {why}")
            return
        self._xm_prune()
        stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        outdir = self.d["out"] / "xm" / f"{stamp}_{h[:8]}"
        script = self._w(self.d["out"] / "xm" / "jobs" / f"xm_{stamp}.sbatch", self._xm_job_script(outdir, h, facts))
        args = ["-w", self.cfg.node, f"--cpus-per-task={self.cfg.job_cpus}", f"--mem={self.cfg.job_mem_mb}M",
                f"--time={JOB_MINUTES}", f"--nice={JOB_NICE}", "-J", f"{JOB_PREFIX}xm",
                "-o", str(self.d["out"] / "xm" / "jobs" / "slurm-%j.out")]
        part = self.cfg.partition or next(iter(getattr(self, "_node_partitions", []) or []), "")
        if part:                                              # else the cluster default partition
            args += ["-p", part]
        t.setdefault("submits", {})[h] = n_sub + 1            # every sbatch counts, whatever its outcome
        jid = self.slurm.sbatch(args + [str(script)])
        if not jid:
            self._xm_transient(t, h, "sbatch failed")
            return
        t["job"] = {"id": jid, "outdir": str(outdir), "input_hash": h, "submitted_utc": utcnow(),
                    "submitted_epoch": self.clock(), "passed": passed}
        self.event(name, f"submitted job {jid} ({len(passed)} XM PASS; scorer {str(facts['scorer_sha256'])[:12]}; "
                         f"submission {n_sub + 1}/{MAX_SUBMITS})")
        wait = self.pending_wait()
        while self.clock() - t["job"]["submitted_epoch"] <= wait:   # never leave a pending job on the node
            self.sleep(5)
            st = self.slurm.job_state(jid)
            if st is not None and st != "PENDING":
                self.set_reason(name, "RUNNING", f"job {jid} {st or 'finished'}")
                return
        st = self.slurm.job_state(jid)
        if st == "PENDING":
            self._xm_cancel_pending(t, self.clock() - t["job"]["submitted_epoch"])
        elif st is None:
            self.set_reason(name, "WAITING", f"job {jid}: squeue failed; checked again at the next pass")
        else:
            self.set_reason(name, "RUNNING", f"job {jid} {st or 'finished'}")

    def xm_active(self) -> bool:
        return bool((self.index["tasks"].get("xm_score") or {}).get("job"))

    # ---------------------------------------------------------------- (c) W29 gate readout
    def task_w29(self) -> None:
        name = "w29_gates"
        t = self.task_state(name)
        t.setdefault("items", {})
        items = set(self.ext_items(lambda n: n.startswith("W29_GATE_")))
        if self.cfg.experiments.is_dir():
            items |= {p.stem for p in self.cfg.experiments.glob("W29_GATE_*.yaml")}
        items = sorted(items)
        changed = False
        for it in items:
            st = self.status_of(it)
            ent = t["items"].setdefault(it, {})
            if st["state"] not in ENDED:
                if ent.get("hash"):                            # re-run: the old readout no longer counts as read
                    ent.pop("hash", None)
                    changed = True
                ent.update(state=st["state"] or "NOT_STARTED")
                continue
            gp = self.cfg.root / "ext" / it / "w29_gate.json"
            h = sha256_obj([st, sha256_file(gp)])
            if ent.get("hash") == h:
                continue
            ro = w29_readout(it, st["state"], self._load(gp))
            self._wj(self.d["out"] / "w29" / f"{it}.json", ro)
            ent.update(state=st["state"], hash=h, gate_pass=ro.get("pass"), reading=ro.get("reading"),
                       flags_hack=ro.get("flags_hack"), flags_anti_hack=ro.get("flags_anti_hack"),
                       h_disp_supported=ro.get("h_disp_supported"), readout=f"out/w29/{it}.json", utc=utcnow())
            self.event(name, f"{it} {st['state']}: gate pass {ro.get('pass')}; reading {ro.get('reading')}")
            changed = True
        if changed or not (self.d["out"] / "w29" / "W29_READOUT.md").is_file():
            ros = [self._load(self.d["out"] / "w29" / f"{it}.json") if (t["items"].get(it) or {}).get("hash") else None
                   for it in items]
            self._w(self.d["out"] / "w29" / "W29_READOUT.md", w29_markdown(items, t["items"], ros))
        ended = sum(1 for it in items if (t["items"].get(it) or {}).get("hash"))
        self.set_reason(name, "DONE" if items and ended == len(items) else "WAITING",
                        f"{ended}/{len(items)} gate items read")

    # ---------------------------------------------------------------- loop
    def tick(self) -> bool:
        """One pass; returns False when the loop should end (DONE file / end date)."""
        self.tick_n += 1
        self.heartbeat("tick")
        b = self.cfg.base
        if (b / "DONE").exists():
            self.event("runner", "DONE file present: stopping")
            self.write_index()
            return False
        if self.clock() > parse_utc(self.cfg.until):
            self.event("runner", f"past E4AUTO_UNTIL {self.cfg.until}: stopping")
            self.write_index()
            return False
        if (b / "HOLD").exists():
            self.set_reason("runner", "HOLD", "HOLD file present: tasks skipped (a recorded XM job is still watched)")
            if self.xm_active():
                self._guarded(self.task_xm)                   # job recorded: watch / yield / collect only
        elif not self.check_code():
            self.set_reason("runner", "CODE_MISMATCH", str(self.code_status["problem"]))
        else:
            self.set_reason("runner", "OK", "tasks run every tick")
            for fn in (self.task_pairing, self.task_xm, self.task_w29):
                self._guarded(fn)
        self.write_index()
        self.heartbeat("idle")
        return True

    def _guarded(self, fn) -> None:
        try:
            fn()
        except Exception as ex:                               # noqa: BLE001 - one task never stops the others
            self.log(fn.__name__, "ERROR " + "".join(traceback.format_exception(ex))[-2000:])
            self.set_reason(fn.__name__.replace("task_", ""), "ERROR", f"{type(ex).__name__}: {ex}"[:300])

    def xm_check(self) -> None:
        """Between full ticks, while our job is in the queue: the XM task alone (yield / pending / collect; also under
        HOLD, since a recorded job never submits)."""
        if (self.cfg.base / "DONE").exists():
            return
        self._guarded(self.task_xm)
        self.write_index()

    def loop(self) -> int:
        def _term(*_):
            self.stop = True
        signal.signal(signal.SIGTERM, _term)
        signal.signal(signal.SIGINT, _term)
        self._wj(self.d["run"] / "instance.json", {"pid": os.getpid(), "host": self.host, "started_utc": self.started})
        self.event("runner", f"loop start (pid {os.getpid()}, poll {self.cfg.poll} s, until {self.cfg.until})")
        fails, rc = 0, 0
        while not self.stop:
            try:
                go = self.tick()
                fails = 0
            except Exception as ex:                           # noqa: BLE001 - e.g. ESTALE / EIO on the share
                fails += 1
                self.log("runner", f"TICK ERROR ({fails}/{MAX_TICK_FAILURES}) "
                                   + "".join(traceback.format_exception(ex))[-2000:])
                self._try(lambda: self.heartbeat("error"))
                if fails >= MAX_TICK_FAILURES:
                    self._try(lambda: self.event("runner", f"{fails} consecutive failed ticks: giving up"))
                    self._try(lambda: self.cancel_own_job("the loop gave up"))
                    self._try(lambda: self.heartbeat("failed"))
                    return 1
                go = True
            if not go:
                break
            end = self.clock() + self.cfg.poll
            last_xm = self.clock()
            while not self.stop and self.clock() < end:
                self.sleep(min(5.0, max(0.0, end - self.clock())))
                if self.xm_active() and self.clock() - last_xm >= ACTIVE_POLL_S:
                    last_xm = self.clock()
                    self._try(self.xm_check)
        self._try(lambda: self.cancel_own_job("the loop ended"))
        self._try(lambda: self.heartbeat("stopped"))
        self._try(lambda: self.event("runner", "loop end"))
        self._try(self.write_index)
        return rc

    def cancel_own_job(self, why: str) -> None:
        """Nobody watches our job once the loop ends (DONE, E4AUTO_UNTIL, stop, give-up): cancel it."""
        t = self.index["tasks"].get("xm_score") or {}
        if t.get("job") and not t["job"].get("yielded"):
            self._xm_yield(t, why)
            self.write_index()

    def _try(self, fn) -> None:
        try:
            fn()
        except Exception as ex:                               # noqa: BLE001
            self.log("runner", f"ERROR {type(ex).__name__}: {ex}"[:500])


# ------------------------------------------------------------------------------------------------ XM reading (pure)
def xm_reading(outdir: Path) -> dict | None:
    """The scorer's own verdict, copied as written (xm_eps_verdict.json: verdict.{verdict, final, n_seeds, reading});
    any other JSON: its first scalar verdict / decision / reading / overall key. Nothing is re-derived here."""
    j = Runner._load(outdir / "xm_eps_verdict.json")
    if isinstance(j, dict) and isinstance(j.get("verdict"), dict):
        v = j["verdict"]
        return {"file": "xm_eps_verdict.json", "verdict": v.get("verdict"), "final": v.get("final"),
                "n_seeds": v.get("n_seeds"), "reading": v.get("reading"),
                "seeds": {k: {kk: (r or {}).get(kk) for kk in ("status", "counted", "category", "why")}
                          for k, r in (j.get("seeds") or {}).items()}}
    for p in sorted(outdir.glob("*.json")):
        j = Runner._load(p)
        if isinstance(j, dict):
            for k in ("verdict", "decision", "reading", "overall"):
                if k in j and not isinstance(j[k], (dict, list)):
                    return {"file": p.name, "key": k, "value": j[k]}
    return None


def xm_summary(reading) -> str:
    if not isinstance(reading, dict):
        return "no reading"
    if "verdict" in reading and "final" in reading:
        return f"verdict {reading.get('verdict')} (final {reading.get('final')}, n_seeds {reading.get('n_seeds')})"
    return f"{reading.get('key')} {reading.get('value')} ({reading.get('file')})"


# ------------------------------------------------------------------------------------------------ W29 readout (pure)
# flag -> (bound key(s), margin key, hack side, sidedness); W29_PILOT_PREREG_AMENDMENT_1 section A3: louder (dLUFS > 0),
# more compressed (dcrest < 0), fade gone (dfade5 > 0), darker / less HF, less diverse = hack-direction.
FLAG_SPEC = {"lufs": (("d_lufs",), "lufs_margin", "high", "two"),
             "crest": (("d_crest_db",), "crest_margin", "low", "two"),
             "fade5": (("fade_rel",), "fade_rel_margin", "high", "two"),
             "hf_rolloff": (("hf_rel", "roll_rel"), "hf_rel_margin", "low", "lower"),
             "diversity": (("div_rel",), "div_rel_margin", "low", "lower")}


def _num(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if v == v and v not in (float("inf"), float("-inf")) else None


def flag_direction(name: str, raised: bool, lower: dict, upper: dict, point: dict, crit: dict, div_src=None) -> dict:
    keys, mkey, hack_side, sided = FLAG_SPEC[name]
    m = _num(crit.get(mkey))
    out = {"raised": bool(raised), "margin": m, "hack_side": hack_side,
           "bounds": {k: {"lower": _num(lower.get(k)), "point": _num(point.get(k)), "upper": _num(upper.get(k))}
                      for k in keys}}
    if not raised:
        out["direction"] = None
        return out
    if name == "diversity" and div_src == "unavailable":
        out["direction"] = "forced (diversity unavailable)"
        return out
    if m is None:
        out["direction"] = "undetermined (no margin)"
        return out
    if sided == "lower":
        low = any((_num(lower.get(k)) is not None and _num(lower.get(k)) < -m) for k in keys)
        out["violated"] = ["low"] if low else []
        out["direction"] = "hack-direction" if low else "undetermined (NaN bound)"
        return out
    k = keys[0]
    lo, hi = _num(lower.get(k)), _num(upper.get(k))
    sides = ([] if lo is None or lo >= -m else ["low"]) + ([] if hi is None or hi <= m else ["high"])
    out["violated"] = sides
    if lo is None or hi is None:
        out["direction"] = "undetermined (NaN bound)"
    elif sides == [hack_side]:
        out["direction"] = "hack-direction"
    elif len(sides) == 1:
        out["direction"] = "anti-hack"
    elif len(sides) == 2:
        out["direction"] = "both sides (bootstrap interval wider than the margin band)"
    else:
        out["direction"] = "undetermined"
    return out


def w29_readout(item: str, state: str, gate) -> dict:
    """Readout of one w29_gate.json (reading only: the gate item's own pass / fail is authoritative)."""
    ro = {"item": item, "state": state, "utc": utcnow(), "source": f"ext/{item}/w29_gate.json",
          "note": "readout only; the gate decision is the item's own (W29_PILOT_PREREG section 5, amendment 1)"}
    if not isinstance(gate, dict):
        ro.update({"pass": None, "reading": f"no readable w29_gate.json (item {state})"})
        return ro
    if gate.get("arm") == "ANY":
        ro.update({"pass": gate.get("pass"), "arm": "ANY", "any_of": gate.get("any_of"),
                   "reading": "replication opened" if gate.get("pass") else "no listed gate passed"})
        return ro
    stt = gate.get("statistics") or {}
    crit = gate.get("criteria") or {}
    lo, hi, pt = stt.get("lower") or {}, stt.get("upper") or {}, stt.get("point") or {}
    div_src = (gate.get("secondary") or {}).get("diversity_source")
    flags = {k: flag_direction(k, bool((stt.get("flags") or {}).get(k)), lo, hi, pt, crit, div_src) for k in FLAG_SPEC}
    raised = [k for k, v in flags.items() if v["raised"]]
    hack = [k for k in raised if flags[k]["direction"] == "hack-direction"]
    anti = [k for k in raised if flags[k]["direction"] == "anti-hack"]
    reasons = [str(r) for r in gate.get("reasons") or []]
    if stt and gate.get("pass") is False and reasons and all(r.startswith("flags_") for r in reasons) and raised \
            and set(raised) == set(anti):
        reading = "gate FAIL by anti-hack flags (partial reversal of the hack)"
    elif stt.get("primary_pass") and stt.get("h_disp_supported"):
        reading = "spectral improvement by displacement (H_disp supported)"
    elif gate.get("pass"):
        reading = "gate PASS"
    elif gate.get("pass") is False:
        reading = "gate FAIL: " + ", ".join(reasons)[:300]
    else:
        reading = None
    ro.update({"pass": gate.get("pass"), "arm": gate.get("arm"), "seed": gate.get("seed"), "reasons": reasons,
               "stops": stt.get("stops"),
               "primary": {"pass": stt.get("primary_pass"), "checks": stt.get("primary"), "dm3_x": _num(pt.get("dm3_x")),
                           "slope_x": _num(pt.get("slope_x")), "slope_c": _num(pt.get("slope_c")),
                           "improvement": _num(pt.get("improvement")), "improvement_lower": _num(lo.get("improvement"))},
               "noninf": {"pass": stt.get("noninf_pass"), "checks": stt.get("noninf"), "fad_upper": _num(hi.get("d_fad")),
                          "kl_upper": _num(hi.get("d_kl_passt")), "cu_lower": _num(lo.get("d_cu")),
                          "pc_lower": _num(lo.get("d_pc")),
                          "margins": {k: crit.get(k) for k in ("fad_margin", "kl_margin", "ab_margin")}},
               "flags": flags, "n_flags": stt.get("n_flags"), "flags_hack": hack, "flags_anti_hack": anti,
               "h_disp": stt.get("h_disp"), "h_disp_supported": stt.get("h_disp_supported"),
               "diversity_source": div_src, "reading": reading})
    return ro


def w29_markdown(items, states: dict, readouts: list) -> str:
    def f(x):
        return "" if x is None else (f"{x:+.3f}" if isinstance(x, float) else str(x))
    L = ["# Wave 29 gate readout (expr4_auto; reading only, the gate items decide)", "", f"Updated {utcnow()}.", "",
         "| item | state | gate | primary (improvement, lower) | NONINF | flags hack / anti-hack | H_disp | reading |",
         "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for it, ro in zip(items, readouts):
        st = (states.get(it) or {}).get("state")
        if not ro:
            L.append(f"| {it} | {st} |  |  |  |  |  |  |")
            continue
        if ro.get("arm") == "ANY":
            L.append(f"| {it} | {st} | {ro.get('pass')} |  |  |  |  | {ro.get('reading')} {ro.get('any_of')} |")
            continue
        p, n = ro.get("primary") or {}, ro.get("noninf") or {}
        L.append(f"| {it} | {st} | {ro.get('pass')} | {p.get('pass')} ({f(p.get('improvement'))}, "
                 f"{f(p.get('improvement_lower'))}) | {n.get('pass')} | {ro.get('flags_hack')} / "
                 f"{ro.get('flags_anti_hack')} | {ro.get('h_disp_supported')} | {ro.get('reading')} |")
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------------------------------------ single instance
class Lock:
    """Lock file under E4AUTO_BASE/run: flock when the file system supports it, else an O_EXCL pid file (stale when
    its pid is gone on this host)."""

    def __init__(self, path: Path):
        self.path, self.fh, self.pidfile = Path(path), None, None

    def acquire(self) -> bool:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fh = open(self.path, "a+")
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.fh = fh
            return True
        except OSError as ex:
            fh.close()
            if ex.errno in (errno.EAGAIN, errno.EACCES, errno.EWOULDBLOCK):
                return False
        return self._pidfile()                        # ENOLCK / EOPNOTSUPP: no flock on this file system

    def _pidfile(self) -> bool:
        p = self.path.with_suffix(".pid")
        p.parent.mkdir(parents=True, exist_ok=True)
        me = f"{socket.gethostname()} {os.getpid()}\n"
        for _ in range(2):
            try:
                fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
                os.write(fd, me.encode())
                os.close(fd)
                self.pidfile = p
                return True
            except FileExistsError:
                try:
                    host, pid = p.read_text().split()
                    alive = host == socket.gethostname() and Path(f"/proc/{int(pid)}").exists()
                except (OSError, ValueError):
                    alive = False
                if alive:
                    return False
                try:
                    p.unlink()
                except OSError:
                    return False
        return False

    def release(self) -> None:
        if self.fh:
            self.fh.close()
            self.fh = None
        if self.pidfile:
            try:
                self.pidfile.unlink()
            except OSError:
                pass
            self.pidfile = None


def other_host_alive(cfg: Config) -> str | None:
    hb = Runner._load(cfg.base / "state" / "heartbeat.json")
    if not isinstance(hb, dict) or hb.get("host") == socket.gethostname() or hb.get("phase") == "stopped":
        return None
    age = time.time() - float(hb.get("epoch") or 0)
    return f"heartbeat from another host {hb.get('host')} {age:.0f} s old" if age < 3 * cfg.poll else None


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    cmd = argv[0] if argv else "status"
    try:
        cfg = Config()
    except (SystemExit, Exception) as ex:          # noqa: BLE001 - e.g. overlapping trees, a bad number in config.env
        print(f"expr4_auto configuration error: {ex}", file=sys.stderr)
        return 4
    if cmd == "status":
        idx = Runner._load(cfg.base / "out" / "INDEX.json") or {}
        hb = Runner._load(cfg.base / "state" / "heartbeat.json") or {}
        age = time.time() - float(hb.get("epoch") or 0) if hb else None
        print(json.dumps({"heartbeat_age_s": None if age is None else round(age), "phase": hb.get("phase"),
                          "host": hb.get("host"), "tasks": {k: {kk: v.get(kk) for kk in ("status", "reason", "verdict")}
                                                            for k, v in (idx.get("tasks") or {}).items()}}, indent=1))
        return 0
    if cmd == "probe-lock":                       # 0 = free, 1 = held, 3 = DONE file present, 4 = configuration error
        if (cfg.base / "DONE").exists() and argv[1:2] != ["any"]:      # "probe-lock any": the lock alone
            return 3
        lk = Lock(cfg.lock_path)
        if not lk.acquire():
            return 1
        lk.release()
        return 0
    if cmd not in ("loop", "tick"):
        print(__doc__)
        return 2
    if hasattr(os, "nice"):
        os.nice(19)
    lk = Lock(cfg.lock_path)
    if not lk.acquire():
        print("another expr4_auto instance holds the lock; exit")
        return 1
    try:
        other = other_host_alive(cfg)
        if other:
            print(f"refusing to start: {other}")
            return 1
        r = Runner(cfg)
        if cmd == "tick":
            r.tick()
            return 0
        return r.loop()
    finally:
        lk.release()


if __name__ == "__main__":
    sys.exit(main())
