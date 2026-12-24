"""Watchdog for the local background research work (evaluation extraction + Phase IV supervisor).

Why: on 2026-12-13/14 the laptop entered sleep at 01:08 (Start-menu initiated) and the Phase III supervisor and the
Phase IV waiter were gone on wake, so 0/50 Phase IV runs started.

What it does
  * Only the services listed in ops/services.json (existing, unfinished research jobs) are ever (re)started.
  * Every POLL seconds, per service: if not done and its pid is dead, relaunch it detached (WMI Win32_Process.Create
    via launch_detached.py) -- but only when no orphan worker of that service is alive (command-line guard), so a
    relaunch can never duplicate a running job. GPU work inside the services still goes through the laptop GPU mutex
    and its temperature guard; services resume from their own checkpoints (extract.py skips cached uids; the Phase IV
    supervisor/pools skip finished outputs and resume .ckpt.pt).
  * Blocks IDLE sleep while work remains (SetThreadExecutionState, per process, released on exit). It changes no power
    setting and never wakes the machine; a user-initiated sleep / lid close still wins.
  * Writes ops/watchdog_heartbeat.json, appends ops/watchdog.log, failures to ops/watchdog_failures.jsonl.

Limits and stop conditions (persistent across reboots in ops/watchdog_state.json)
  * at most MAX_RESTARTS relaunches per service in total; then the service is marked failed and never retried;
  * at most MAX_STARTS_24H watchdog starts per 24 h (crash-loop guard); then it disables its scheduled task;
  * file ops/STOP present -> exit immediately and start nothing (delete the file to re-enable);
  * after EXPIRES it disables its scheduled task and exits;
  * when every service is done or failed it disables its scheduled task and exits.
Scheduled task (user level, no admin): ops/install_task.ps1; removal: ops/uninstall_task.ps1.
usage: python ops/watchdog.py ops/services.json"""
import ctypes, json, os, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASK = "DeepMIR_ResearchWatchdog"
EXPIRES = "2026-12-21 23:59:59"
POLL, STALE, MAX_RESTARTS, MAX_STARTS_24H = 120, 900, 5, 24
ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
NOWIN = 0x08000000  # CREATE_NO_WINDOW for helper subprocesses
STATE, STOP = HERE / "watchdog_state.json", HERE / "STOP"


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def alive(pid):
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return False
    if pid <= 0:
        return False
    h = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)
    if not h:
        return False
    code = ctypes.c_ulong()
    ctypes.windll.kernel32.GetExitCodeProcess(h, ctypes.byref(code))
    ctypes.windll.kernel32.CloseHandle(h)
    return code.value == 259


def is_done(spec):
    t = spec["type"]
    p = Path(spec["file"])
    if not p.exists():
        return False
    try:
        if t == "log_last_line":
            lines = [l for l in p.read_text(encoding="utf-8", errors="replace").splitlines() if l.strip()]
            return bool(lines) and lines[-1].rstrip().endswith(spec["text"])
        if t == "json_true":
            return bool(json.loads(p.read_text(encoding="utf-8")).get(spec["key"]))
    except Exception:
        return False
    raise ValueError(t)


def live_matching(substr):
    """Number of live processes (other than this one) whose command line contains substr (WMI query)."""
    ps = ("@(Get-CimInstance Win32_Process | Where-Object { $_.ProcessId -ne $env:WD_PID -and "
          "$_.CommandLine -and $_.CommandLine.Contains($env:WD_SUB) }).Count")
    out = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", ps], capture_output=True,
                         text=True, timeout=120, creationflags=NOWIN,
                         env={**os.environ, "WD_SUB": substr, "WD_PID": str(os.getpid())})
    return int(out.stdout.strip() or 0)


def launch(svc, log):
    py = Path(sys.executable)
    py = py.with_name("python.exe") if py.name.lower() == "pythonw.exe" else py
    out = subprocess.run([str(py), str(svc["launcher"]), svc["cwd"], *svc["cmd"]],
                         capture_output=True, text=True, timeout=120, creationflags=NOWIN)
    parts = out.stdout.split()
    pid = int(parts[1]) if len(parts) >= 2 and parts[0] == "0" else None
    log(f"relaunch {svc['name']}: {out.stdout.strip()} {out.stderr.strip()[:200]}")
    if pid and svc.get("write_pidfile"):
        Path(svc["pidfile"]).write_text(str(pid))
    return pid


def load_state():
    try:
        return json.loads(STATE.read_text(encoding="utf-8"))
    except Exception:
        return {"restarts": {}, "failed": {}, "starts": []}


def save_state(st):
    tmp = STATE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(st, indent=1), encoding="utf-8")
    os.replace(tmp, STATE)


def disable_task(log, why):
    r = subprocess.run(["schtasks", "/Change", "/TN", TASK, "/DISABLE"], capture_output=True, text=True,
                       creationflags=NOWIN)
    log(f"disable scheduled task ({why}): rc={r.returncode} {r.stdout.strip()[:120]} {r.stderr.strip()[:120]}")


def failure(name, reason):
    with open(HERE / "watchdog_failures.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"time": now(), "service": name, "reason": reason}) + "\n")


def main(cfg_file):
    logf = open(HERE / "watchdog.log", "a", encoding="utf-8", buffering=1)

    def log(m):
        logf.write(f"{now()} {m}\n")

    if STOP.exists():
        log("STOP file present; exit without starting anything")
        return
    if now() > EXPIRES:
        log(f"expired ({EXPIRES}); exit")
        disable_task(log, "expired")
        return
    pidf = HERE / "watchdog.pid"
    if pidf.exists() and alive(pidf.read_text().strip()):
        return  # single instance
    st = load_state()
    t0 = time.time()
    st["starts"] = [t for t in st.get("starts", []) if t0 - t < 86400] + [t0]
    save_state(st)
    if len(st["starts"]) > MAX_STARTS_24H:
        log(f"{len(st['starts'])} watchdog starts in 24 h: crash-loop guard; giving up")
        failure("watchdog", "crash-loop guard")
        disable_task(log, "crash-loop guard")
        return
    pidf.write_text(str(os.getpid()))
    services = json.loads(Path(cfg_file).read_text(encoding="utf-8"))
    log(f"start pid {os.getpid()} services {[s['name'] for s in services]}")
    awake = False
    try:
        while True:
            if STOP.exists():
                log("STOP file appeared; exit")
                break
            state, pending = [], 0
            for s in services:
                name = s["name"]
                try:
                    done = is_done(s["done"])
                    pid = Path(s["pidfile"]).read_text().strip() if Path(s["pidfile"]).exists() else ""
                    up = alive(pid)
                    n = st["restarts"].get(name, 0)
                    note = ""
                    if done:
                        note = "done"
                    elif name in st["failed"]:
                        note = f"failed: {st['failed'][name]}"
                    else:
                        pending += 1
                        if not up:
                            orphans = live_matching(s["guard"]) if s.get("guard") else 0
                            if orphans:
                                note = f"main pid dead but {orphans} worker process(es) alive; waiting"
                                log(f"{name}: {note}")
                            elif n < MAX_RESTARTS:
                                st["restarts"][name] = n + 1
                                save_state(st)
                                launch(s, log)
                                note = f"relaunched ({n + 1}/{MAX_RESTARTS})"
                            else:
                                st["failed"][name] = f"dead after {MAX_RESTARTS} relaunches"
                                save_state(st)
                                failure(name, st["failed"][name])
                                log(f"{name}: restart budget exhausted; marked failed")
                                pending -= 1
                        elif s.get("heartbeat"):
                            hb = Path(s["heartbeat"])
                            if hb.exists() and time.time() - hb.stat().st_mtime > STALE:
                                note = f"heartbeat stale {int(time.time() - hb.stat().st_mtime)} s"
                                log(f"WARN {name} {note}")
                    state.append({"name": name, "done": done, "pid": pid, "alive": up,
                                  "restarts": st["restarts"].get(name, 0), "note": note})
                except Exception as e:  # never let one service kill the watchdog
                    log(f"ERROR {name}: {e!r}")
                    pending += 1
            want_awake = pending > 0
            if want_awake != awake:
                flags = (ES_CONTINUOUS | ES_SYSTEM_REQUIRED) if want_awake else ES_CONTINUOUS
                ctypes.windll.kernel32.SetThreadExecutionState(flags)
                awake = want_awake
                log(f"idle-sleep block {'ON' if awake else 'OFF'}")
            hb = {"time": now(), "pid": os.getpid(), "idle_sleep_blocked": awake, "expires": EXPIRES,
                  "services": state}
            tmp = HERE / "watchdog_heartbeat.json.tmp"
            tmp.write_text(json.dumps(hb, indent=1), encoding="utf-8")
            os.replace(tmp, HERE / "watchdog_heartbeat.json")
            if pending == 0:
                log("every service done or failed; exit")
                disable_task(log, "complete")
                break
            time.sleep(POLL)
    finally:
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS)
        pidf.unlink(missing_ok=True)


if __name__ == "__main__":
    main(sys.argv[1])
