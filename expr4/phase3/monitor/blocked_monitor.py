#!/usr/bin/env python3
"""Read-only GPU-idle / blocked-item monitor for the Expr4 after10 controller (no numpy; system python3).

Every run (cron) it reads the controller plan + ledger, the Slurm queue and each experiment's STATUS.json, and writes
  <EXPR4_ROOT>/ext/phase3_monitor/BLOCKED_REPORT.json and .md   (current state, overwritten)
  <EXPR4_ROOT>/ext/phase3_monitor/history.log                    (one appended line per run)
A lane is reported BLOCKED when it has no running or pending controller job while some never-started item of that lane
waits on a dependency whose latest attempt ended without an accepted PASS (FAIL / REVIEW / other), so it can only move
after a reviewed retry. Each failed dependency is classified from its error text as environment / scientific gate /
resources / code error / unknown. The monitor never submits, cancels, edits or bypasses anything.

usage: blocked_monitor.py CONTROLLER_DIR EXPR4_ROOT
"""
import datetime
import json
import pathlib
import re
import subprocess
import sys

ENV = re.compile(r"FileNotFoundError|No such file|LocalEntryNotFound|not set|ModuleNotFoundError|ImportError|"
                 r"cannot access|Permission denied|must hold", re.I)
GATE = re.compile(r"gate|NOT_QUALIFIED|NONINF|quality|tolerance|criterion", re.I)
RES = re.compile(r"out of memory|OOM|CUDA error: out|TIMEOUT|time limit|DUE TO TIME|Killed|MemoryError", re.I)
CODE = re.compile(r"Traceback|Error|Exception", re.I)


def classify(text):
    for name, rx in (("environment", ENV), ("resources", RES), ("scientific gate", GATE), ("code error", CODE)):
        if text and rx.search(text):
            return name
    return "unknown"


def chain(dep):
    return [dep] + [f"{dep}_r{k}" for k in range(2, 10)]


def main(cdir, root):
    cdir, root = pathlib.Path(cdir), pathlib.Path(root)
    plan = json.loads((cdir / "plan.json").read_text())
    jobs = json.loads((cdir / "state.json").read_text()).get("jobs", {})
    items = {i["id"]: i for i in plan["items"] if i.get("kind") == "expr4_stage"}
    try:
        q = subprocess.run(["squeue", "-h", "-u", subprocess.run(["id", "-un"], capture_output=True, text=True).stdout.strip(),
                            "-o", "%j|%T"], capture_output=True, text=True, timeout=60).stdout.split("\n")
    except Exception as exc:                      # noqa: BLE001 - report, never crash the cron line
        q, qerr = [], str(exc)
    else:
        qerr = None
    busy = {0: [], 1: []}
    for line in filter(None, q):
        name, st = line.split("|", 1)
        iid = name[len("tnft-post10-"):] if name.startswith("tnft-post10-") else None
        if iid in items:
            busy.setdefault(items[iid]["lane"], []).append(f"{iid}:{st}")

    def latest(dep):
        tried = [j for j in chain(dep) if j in jobs]
        return (tried[-1], jobs[tried[-1]]) if tried else (None, None)

    def passed(dep):
        return any(jobs.get(j, {}).get("state") == "PASS" for j in chain(dep))

    blocked = {0: [], 1: []}
    failed = {}
    for iid, it in items.items():
        if any(j in jobs for j in chain(iid)):
            continue                              # started at least once: not a dependency block
        for dep in it["expr4"].get("after", []):
            if passed(dep):
                continue
            last, rec = latest(dep)
            if rec is None or rec.get("state") in ("RUNNING", "PENDING", "STARTING", None):
                continue                          # dependency still to run / running: normal wait
            exp = items.get(dep, {}).get("expr4", {}).get("argv", [None, None, None])[2]
            st = {}
            if exp:
                f = root / "ext" / exp / "STATUS.json"
                try:
                    st = json.loads(f.read_text())
                except Exception:                 # noqa: BLE001
                    st = {}
            err = str(st.get("error") or rec.get("reason") or "")
            failed[dep] = {"latest_attempt": last, "state": rec.get("state"), "error": err[:300],
                           "class": classify(err), "needs": f"reviewed retry {dep}_r{len([j for j in chain(dep) if j in jobs]) + 1}"}
            blocked.setdefault(it["lane"], []).append({"item": iid, "waits_on": dep})
    idle_blocked = {lane: blocked[lane] for lane in (0, 1) if not busy.get(lane) and blocked.get(lane)}
    now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%MZ")
    state = "BLOCKED" if idle_blocked else "OK"
    rep = {"time": now, "state": state, "lanes_busy": busy, "idle_lanes_with_blocked_items": idle_blocked,
           "failed_dependencies": failed, "squeue_error": qerr}
    out = root / "ext" / "phase3_monitor"
    out.mkdir(parents=True, exist_ok=True)
    (out / "BLOCKED_REPORT.json").write_text(json.dumps(rep, indent=1))
    md = [f"# Controller blocked-item report — {now}: **{state}**", ""]
    for lane in (0, 1):
        md.append(f"- lane {lane}: busy = {busy.get(lane) or 'none'}; blocked never-started items = "
                  f"{len(blocked.get(lane, []))}{'  <-- GPU IDLE WHILE BLOCKED' if lane in idle_blocked else ''}")
    for dep, f in failed.items():
        md.append(f"- failed dependency {dep} ({f['latest_attempt']}: {f['state']}, class **{f['class']}**): {f['error']} "
                  f"-> needs {f['needs']}")
    (out / "BLOCKED_REPORT.md").write_text("\n".join(md) + "\n")
    with open(out / "history.log", "a") as h:
        h.write(f"{now} {state} busy0={len(busy.get(0, []))} busy1={len(busy.get(1, []))} "
                f"blocked0={len(blocked.get(0, []))} blocked1={len(blocked.get(1, []))} failed={sorted(failed)}\n")
    print(state, now)


if __name__ == "__main__":
    main(*sys.argv[1:3])
