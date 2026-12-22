#!/usr/bin/env python3
"""Memory watchdog for CPU analysis stages (python stdlib only; Linux /proc).

    guard.py [--rss-gib 6] [--rss-gib-gpu 4] [--min-avail-gib 10] [--node NODE] [--log FILE] -- CMD ARGS...

Starts CMD in its own session (process group) and samples every 0.5 s:
  * tree RSS = sum of VmRSS + VmSwap over CMD and all of its descendants;
  * node MemAvailable from /proc/meminfo (never MemFree).
Every 30 s it asks squeue whether a GPU job is RUNNING on NODE; while one is, the RSS cap is --rss-gib-gpu instead of
--rss-gib (fewer resources while our own lane-2 GPU job runs).
Stops CMD (SIGTERM to the group, SIGKILL after 5 s) when tree RSS > cap or MemAvailable < --min-avail-gib.
Exit status: CMD's own status, or 97 = stopped for RSS, 98 = stopped for MemAvailable (the caller may wait and retry).
One JSON line per event is appended to --log (start, peak every 60 s, stop, end).
"""
import json
import os
import signal
import subprocess
import sys
import time

GIB = 1024 ** 3


def meminfo_kb(key: str) -> int:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith(key + ":"):
                return int(line.split()[1])
    raise KeyError(key)


def children_map():
    kids = {}
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            with open(f"/proc/{d}/stat") as f:
                s = f.read()
            ppid = int(s[s.rindex(")") + 2:].split()[1])
        except (OSError, ValueError, IndexError):
            continue
        kids.setdefault(ppid, []).append(int(d))
    return kids


def tree_bytes(root: int) -> int:
    kids, total, stack = children_map(), 0, [root]
    while stack:
        p = stack.pop()
        stack.extend(kids.get(p, []))
        try:
            with open(f"/proc/{p}/status") as f:
                for line in f:
                    if line.startswith(("VmRSS:", "VmSwap:")):
                        total += int(line.split()[1]) * 1024
        except OSError:
            pass
    return total


def gpu_job_running(node: str) -> bool:
    if not node:
        return False
    try:
        out = subprocess.check_output(["squeue", "-h", "-w", node, "-t", "R", "-o", "%b"], text=True, timeout=20)
    except Exception:  # noqa: BLE001 - unknown -> be conservative
        return True
    return any("gpu" in line.lower() for line in out.splitlines())


def main(argv):
    opts = {"--rss-gib": 6.0, "--rss-gib-gpu": 4.0, "--min-avail-gib": 10.0, "--node": "", "--log": ""}
    i = 0
    while i < len(argv) and argv[i] != "--":
        k = argv[i]
        if k not in opts:
            raise SystemExit(f"unknown option {k}")
        opts[k] = type(opts[k])(argv[i + 1]) if not isinstance(opts[k], str) else argv[i + 1]
        i += 2
    cmd = argv[i + 1:]
    if not cmd:
        raise SystemExit("no command")

    def log(ev, **kw):
        if opts["--log"]:
            with open(opts["--log"], "a") as f:
                f.write(json.dumps({"t": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "event": ev, **kw}) + "\n")

    proc = subprocess.Popen(cmd, start_new_session=True)
    log("start", pid=proc.pid, cmd=" ".join(cmd)[:300], opts={k: v for k, v in opts.items() if k != "--log"})
    peak, last_q, last_p, gpu = 0, 0.0, time.time(), False
    reason = None
    while proc.poll() is None:
        now = time.time()
        if now - last_q >= 30:
            gpu, last_q = gpu_job_running(opts["--node"]), now
        cap = (opts["--rss-gib-gpu"] if gpu else opts["--rss-gib"]) * GIB
        rss = tree_bytes(proc.pid)
        avail = meminfo_kb("MemAvailable") * 1024
        peak = max(peak, rss)
        if rss > cap:
            reason = ("rss", rss, cap)
        elif avail < opts["--min-avail-gib"] * GIB:
            reason = ("memavailable", avail, opts["--min-avail-gib"] * GIB)
        if reason:
            log("stop", reason=reason[0], value_gib=round(reason[1] / GIB, 3), limit_gib=round(reason[2] / GIB, 3),
                gpu_job_on_node=gpu)
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            for _ in range(10):
                if proc.poll() is not None:
                    break
                time.sleep(0.5)
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
            break
        if now - last_p >= 60:
            log("sample", rss_gib=round(rss / GIB, 3), peak_gib=round(peak / GIB, 3),
                memavailable_gib=round(avail / GIB, 2), gpu_job_on_node=gpu)
            last_p = now
        time.sleep(0.5)
    rc = proc.wait()
    if reason:
        rc = 97 if reason[0] == "rss" else 98
    log("end", rc=rc, peak_gib=round(peak / GIB, 3))
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
