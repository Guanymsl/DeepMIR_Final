"""Parallel GPU pool for synthetic runs. Resumable (skips existing outputs). Before each launch:
GPU lock must not be held by another owner (Codex), GPU temp < 84 C, and no foreign process
holding > 300 MiB. Lock owner 'claude-phase4' is taken at start and released at the end."""
import json, os, subprocess, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LOCK = ROOT.parent / "LAPTOP_GPU_LOCK.json"
OWNER = "claude-phase4"

def now(): return time.strftime("%Y-%m-%d %H:%M:%S")
def load(p):
    try: return json.loads(Path(p).read_text(encoding="utf-8"))
    except Exception: return {}
def save(p, d):
    tmp = Path(str(p) + ".tmp"); tmp.write_text(json.dumps(d, indent=1, ensure_ascii=False), encoding="utf-8"); os.replace(tmp, p)

def gpu_ok(my_pids):
    d = load(LOCK)
    if d.get("owner") not in (None, "none", "released", OWNER):
        return False, f"lock owner {d.get('owner')}"
    try:
        t = int(subprocess.check_output(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"], text=True).split()[0])
        apps = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], text=True)
    except Exception as e:
        return False, f"nvidia-smi {e}"
    if t >= 84: return False, f"temp {t}"
    for line in apps.strip().splitlines():
        if not line.strip(): continue
        pid, mem = [x.strip() for x in line.split(",")]
        if pid.isdigit() and int(pid) not in my_pids and mem.isdigit() and int(mem) > 300:
            return False, f"foreign pid {pid} {mem}MiB"
    return True, f"temp {t}"

def main(cfg_file, workers, cache):
    cfgs = json.loads(Path(cfg_file).read_text())
    log = open(ROOT / "logs" / (Path(cfg_file).stem + ".pool.log"), "a", encoding="utf-8")
    def L(m): log.write(f"{now()} {m}\n"); log.flush()
    # atomic mutex shared with the evaluation runner (O_EXCL file) + the owner file; never overrides Codex
    sys.path.insert(0, str(ROOT.parent / "local_eval_2026-12-14" / "eval_std"))
    import core as evcore
    evcore.gpu_acquire(OWNER, "Claude local Phase IV synthetic runs (run_pool).", L)
    L(f"start {len(cfgs)} cfgs, {workers} workers")
    todo = [c for c in cfgs if not Path(c["out"]).exists()]
    running = {}
    while todo or running:
        for k, (proc, c) in list(running.items()):
            if proc.poll() is not None:
                L(f"done {c['out']} rc={proc.returncode}"); del running[k]
        while todo and len(running) < workers:
            ok, why = gpu_ok({p.pid for p, _ in running.values()})
            if not ok:
                L(f"wait: {why}"); break
            c = todo.pop(0)
            Path(c["out"]).parent.mkdir(parents=True, exist_ok=True)
            errf = open(str(c["out"]) + ".log", "w")
            proc = subprocess.Popen([sys.executable, str(HERE / "synth_flow.py"), "--cfg", json.dumps(c["cfg"]), "--out", c["out"], "--cache", cache],
                                    stdout=errf, stderr=subprocess.STDOUT, cwd=str(ROOT))
            running[proc.pid] = (proc, c)
            L(f"launch {c['out']} pid {proc.pid} ({why})")
        time.sleep(2)
    evcore.gpu_release(OWNER)
    L("all done; lock released")

if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3])
