"""usage: python synth/wait_then_supervise.py PLAN [PID ...]
Wait until every listed PID has exited (tasklist; never os.kill, which terminates on Windows), then run the Phase IV
supervisor on PLAN in this process. Log: logs/waiter.log."""
import subprocess, sys, time, runpy
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
log = open(ROOT / "logs" / "waiter.log", "a", buffering=1)
plan, pids = sys.argv[1], [int(p) for p in sys.argv[2:]]
def alive(pid):
    return str(pid) in subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout
log.write(f"{time.ctime()} {plan}: waiting for {pids}\n")
while any(alive(p) for p in pids):
    time.sleep(60)
log.write(f"{time.ctime()} {plan}: starting supervisor\n")
sys.argv = [str(ROOT / "synth" / "supervisor.py"), plan]
runpy.run_path(str(ROOT / "synth" / "supervisor.py"), run_name="__main__")
