"""Cron driver for the automated report build (login node, light checks only; the build itself runs in a CPU-only
Slurm job).  Called by driver.sh; run `bash driver.sh --force` to build regardless of the fingerprint.

Order of checks:
  HOLD or DONE file, or UTC date after 2026-12-31          -> exit
  squeue unusable                                          -> exit (never submit blind)
  previous submission left the queue without a ledger line -> record it as a failure (time limit / OOM / killed)
  an `e4report` job is PENDING/RUNNING                     -> exit (idempotent)
  freeze due (>= 2026-12-21T10:00Z, no out/FREEZE_...)     -> submit a freeze build (<= 3 attempts in total)
  BLOCKED_GLOBAL file                                      -> exit
  fingerprint == fingerprint of the last full successful build -> exit
  >= 2 failures for this fingerprint                       -> write BLOCKED_<fp>, exit
  >= 6 consecutive failures                                -> write BLOCKED_GLOBAL, exit
  otherwise                                                -> sbatch job.sh normal <fp>
"""
import calendar
import json
import os
import subprocess
import sys
import time
from pathlib import Path

CODE = Path(__file__).resolve().parent
ROOT = CODE.parent
OUTROOT = ROOT / "out"
STATEDIR = ROOT / "state"
LEDGER = STATEDIR / "builds.jsonl"
INFLIGHT = STATEDIR / "inflight.json"
LOGDIR = ROOT / "logs"
JOB_NAME = "e4report"
# E4R_TEST_* exist only for the isolated freeze test (README "Tests"); cron never sets them.
FREEZE_NAME = os.environ.get("E4R_TEST_FREEZE_NAME") or "FREEZE_20261221_1800TW"
FREEZE_EPOCH = calendar.timegm((2026, 12, 21, 10, 0, 0))
END_EPOCH = calendar.timegm((2027, 1, 1, 0, 0, 0))
MAX_FAIL_PER_FP, MAX_CONSEC_FAIL, MAX_FREEZE_ATTEMPTS = 2, 6, 3
SQUEUE, SBATCH = "/usr/bin/squeue", "/usr/bin/sbatch"


def utc(t=None):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t))


def log(msg):
    print(f"[{utc()}] {msg}", flush=True)


def ledger():
    if not LEDGER.is_file():
        return []
    out = []
    for ln in LEDGER.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(ln))
        except ValueError:
            pass
    return out


def append_ledger(entry):
    with LEDGER.open("a", encoding="utf-8") as h:
        h.write(json.dumps(entry) + "\n")


def user():
    import pwd
    return pwd.getpwuid(os.getuid()).pw_name


def queue():
    """[(jobid, state)] of this user's e4report jobs that are PENDING/RUNNING, or None if squeue failed."""
    try:
        r = subprocess.run([SQUEUE, "-h", "-u", user(), "-n", JOB_NAME, "-t", "PENDING,RUNNING,CONFIGURING,COMPLETING",
                            "-o", "%i %T"], capture_output=True, text=True, timeout=60)
    except Exception as e:
        log(f"squeue failed: {e!r}")
        return None
    if r.returncode != 0:
        log(f"squeue rc {r.returncode}: {r.stderr.strip()[-300:]}")
        return None
    return [tuple(x.split()[:2]) for x in r.stdout.splitlines() if x.strip()]


def reconcile(q, led):
    """A submitted job that is no longer queued and never wrote its ledger line died hard: record the failure."""
    if not INFLIGHT.is_file():
        return
    inf = json.loads(INFLIGHT.read_text(encoding="utf-8"))
    jid = str(inf.get("job_id"))
    if any(j == jid for j, _ in q):
        return
    if not any(str(e.get("job_id")) == jid for e in led):
        tail = ""
        lf = LOGDIR / f"e4report-{jid}.out"
        if lf.is_file():
            tail = lf.read_text(encoding="utf-8", errors="replace")[-1500:]
        entry = {"stamp": time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()), "job_id": jid, "mode": inf.get("mode"),
                 "status": "failure", "fingerprint": None, "fingerprint_submit": inf.get("fingerprint_submit"),
                 "output_dir": None, "error": "job left the queue without writing a receipt (time limit, OOM, node "
                                              "failure or scancel); slurm log tail: " + tail,
                 "recorded_by": "driver", "n_cutoff_excluded": 0}
        append_ledger(entry)
        log(f"job {jid} vanished without receipt -> recorded failure")
    INFLIGHT.unlink()


def submit(mode, fp):
    LOGDIR.mkdir(parents=True, exist_ok=True)
    r = subprocess.run([SBATCH, "--parsable", str(ROOT / "job.sh"), mode, fp or ""], capture_output=True, text=True,
                       timeout=120)
    if r.returncode != 0:
        log(f"sbatch failed rc {r.returncode}: {r.stderr.strip()[-500:]}")
        return None
    jid = r.stdout.strip().split(";")[0]
    tmp = INFLIGHT.with_name("inflight.json.part")
    tmp.write_text(json.dumps({"job_id": jid, "mode": mode, "fingerprint_submit": fp, "submitted_utc": utc()}),
                   encoding="utf-8")
    os.replace(tmp, INFLIGHT)
    log(f"submitted {mode} build: Slurm job {jid} (fingerprint {fp})")
    return jid


def block(name, info):
    p = ROOT / name
    if not p.exists():
        p.write_text(json.dumps(info, indent=1) + "\n", encoding="utf-8")
        log(f"wrote {p}")


def main(argv):
    force = "--force" in argv
    STATEDIR.mkdir(parents=True, exist_ok=True)
    now = float(os.environ.get("E4R_TEST_NOW") or time.time())
    for f in ("HOLD", "DONE"):
        if (ROOT / f).exists():
            log(f"{f} present; exit")
            return 0
    if now >= END_EPOCH:
        log("past 2026-12-31; exit")
        return 0
    q = queue()
    if q is None:
        return 1
    led = ledger()
    reconcile(q, led)
    led = ledger()
    if q:
        log(f"e4report job(s) already queued/running {q}; exit")
        return 0
    # ---- report-data freeze (once, regardless of the fingerprint)
    if now >= FREEZE_EPOCH and not (OUTROOT / FREEZE_NAME).exists():
        attempts = [e for e in led if e.get("mode") == "freeze"]
        if len(attempts) < MAX_FREEZE_ATTEMPTS:
            try:
                import fingerprint
                fp = fingerprint.compute()[0]
            except Exception as e:
                fp = ""
                log(f"fingerprint failed before freeze build ({e!r}); submitting anyway")
            submit("freeze", fp)
            return 0
        block("BLOCKED_FREEZE", {"written_utc": utc(), "freeze_attempts": attempts})
    if (ROOT / "BLOCKED_GLOBAL").exists() and not force:
        log("BLOCKED_GLOBAL present (too many consecutive failures); remove it after fixing; exit")
        return 0
    try:
        import fingerprint
        fp, detail = fingerprint.compute()
    except Exception as e:
        log(f"fingerprint failed: {e!r}; exit without submitting")
        return 1
    full_ok = [e for e in led if e.get("status") == "success" and
               (e.get("mode") != "freeze" or not e.get("n_cutoff_excluded"))]
    last_fp = full_ok[-1].get("fingerprint") if full_ok else None
    if fp == last_fp and not force:
        log(f"fingerprint {fp} unchanged since build {full_ok[-1].get('stamp')}; skip "
            f"(PASS items {detail['n_items_pass']}/{detail['n_registry_items']})")
        return 0
    nfail = sum(1 for e in led if e.get("status") == "failure" and fp in (e.get("fingerprint"), e.get("fingerprint_submit")))
    if nfail >= MAX_FAIL_PER_FP and not force:
        block(f"BLOCKED_{fp}", {"written_utc": utc(), "fingerprint": fp, "failures": nfail,
                                "last_errors": [e.get("error") for e in led if e.get("status") == "failure"][-3:]})
        log(f"fingerprint {fp} failed {nfail} times; not resubmitting")
        return 0
    consec = 0
    for e in reversed(led):
        if e.get("status") != "failure":
            break
        consec += 1
    if consec >= MAX_CONSEC_FAIL and not force:
        block("BLOCKED_GLOBAL", {"written_utc": utc(), "consecutive_failures": consec,
                                 "last_errors": [e.get("error") for e in led[-3:]]})
        return 0
    log(f"fingerprint {fp} (last successful {last_fp}){' [--force]' if force else ''}; parts {detail['parts']}")
    submit("normal", fp)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
