"""Persistent Phase III supervisor. Launch it DETACHED (synth/launch_detached.py) so ending the Claude session
cannot kill it. Single instance (logs/supervisor.pid). Every 30 s:
  * (re)starts each queue's pool (GPU: run_pool.py with the laptop GPU mutex; CPU: cpu_pool.py) while the queue
    still has missing outputs (max 6 restarts per queue); pools skip finished outputs and synth_flow resumes
    unfinished runs from their mid-run checkpoint (<out>.ckpt.pt, saved every eval point);
  * writes logs/heartbeat.json and logs/STATUS.md: done/total, measured seconds per run class, remaining-time
    estimate and ETA.
Exits when every queue is complete. usage: python synth/supervisor.py synth/plan_phase3.json"""
import ctypes, json, os, statistics, subprocess, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "logs"; LOGS.mkdir(exist_ok=True)
PIDF = LOGS / "supervisor.pid"

def alive(pid):
    h = ctypes.windll.kernel32.OpenProcess(0x1000, False, int(pid))
    if not h: return False
    code = ctypes.c_ulong(); ctypes.windll.kernel32.GetExitCodeProcess(h, ctypes.byref(code)); ctypes.windll.kernel32.CloseHandle(h)
    return code.value == 259
def now(): return time.strftime("%Y-%m-%d %H:%M:%S")
def atomic(p, text):
    t = Path(str(p) + ".tmp"); t.write_text(text, encoding="utf-8"); os.replace(t, p)
def gpu_temp():
    try: return int(subprocess.check_output(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"], text=True).split()[0])
    except Exception: return None

def run_class(cfg, kind): return f"{kind}_N{cfg.get('updates', 640)}"

def main(plan_file):
    if PIDF.exists() and alive(PIDF.read_text().strip() or 0):
        print("supervisor already running"); return
    PIDF.write_text(str(os.getpid()))
    plan = json.loads(Path(plan_file).read_text())
    log = open(LOGS / "supervisor.log", "a", encoding="utf-8", buffering=1)
    log.write(f"{now()} start pid {os.getpid()} plan {plan_file}\n")
    procs, restarts, t_start = {}, {q["name"]: 0 for q in plan}, time.time()
    while True:
        status, all_done = [], True
        for q in plan:
            jobs = json.loads((ROOT / q["cfg_file"]).read_text())
            done = [j for j in jobs if (ROOT / j["out"]).exists()]
            todo = [j for j in jobs if not (ROOT / j["out"]).exists()]
            running = [j for j in todo if Path(str(ROOT / j["out"]) + ".ckpt.pt").exists()]
            p = procs.get(q["name"])
            if todo:
                all_done = False
                if (p is None or p.poll() is not None) and restarts[q["name"]] < 6:
                    if p is not None: restarts[q["name"]] += 1
                    script = "run_pool.py" if q["kind"] == "gpu" else "cpu_pool.py"
                    args = [sys.executable, str(ROOT / "synth" / script), q["cfg_file"], str(q["workers"])]
                    if q["kind"] == "cpu": args.append(str(q.get("threads", 2)))
                    args.append(q["cache"])
                    procs[q["name"]] = subprocess.Popen(args, cwd=str(ROOT), stdout=subprocess.DEVNULL, stderr=open(LOGS / f"{q['name']}.pool.err", "a"))
                    log.write(f"{now()} launch pool {q['name']} pid {procs[q['name']].pid} (restart #{restarts[q['name']]}, {len(todo)} todo)\n")
            # timing
            secs = {}
            for j in done:
                try: d = json.loads((ROOT / j["out"]).read_text())
                except Exception: continue
                secs.setdefault(run_class(j["cfg"], q["kind"]), []).append(d.get("seconds", 0.0))
            mean = {k: statistics.mean(v) for k, v in secs.items()}
            def est(j):
                k = run_class(j["cfg"], q["kind"])
                if k in mean: return mean[k]
                per_upd = [mean[c] / int(c.split("_N")[1]) for c in mean]
                return (statistics.mean(per_upd) if per_upd else (0.33 if q["kind"] == "gpu" else 1.0)) * j["cfg"].get("updates", 640)
            remaining = sum(est(j) for j in todo) / max(q["workers"], 1)
            status.append({"queue": q["name"], "kind": q["kind"], "workers": q["workers"], "total": len(jobs), "done": len(done),
                           "in_progress_with_checkpoint": len(running), "todo": len(todo),
                           "pool_pid": procs[q["name"]].pid if q["name"] in procs else None,
                           "pool_alive": bool(q["name"] in procs and procs[q["name"]].poll() is None),
                           "restarts": restarts[q["name"]],
                           "measured_seconds_per_run": {k: [round(mean[k], 1), len(secs[k])] for k in mean},
                           "remaining_hours_est": round(remaining / 3600, 2),
                           "eta": time.strftime("%Y-%m-%d %H:%M", time.localtime(time.time() + remaining))})
        hb = {"time": now(), "supervisor_pid": os.getpid(), "uptime_min": round((time.time() - t_start) / 60, 1),
              "gpu_temp": gpu_temp(), "queues": status, "all_done": all_done}
        atomic(LOGS / "heartbeat.json", json.dumps(hb, indent=1))
        lines = [f"# Phase III 背景運算狀態(自動產生,{hb['time']})", "",
                 f"supervisor pid {os.getpid()},已運行 {hb['uptime_min']} 分鐘,GPU 溫度 {hb['gpu_temp']}。", "",
                 "| 佇列 | 裝置 | 完成 / 總數 | 進行中(有 checkpoint) | 每組實測秒數 [平均, 樣本] | 剩餘估計(小時) | 預計完成 |", "|---|---|---|---|---|---|---|"]
        for s in status:
            lines.append(f"| {s['queue']} | {s['kind']} × {s['workers']} | {s['done']} / {s['total']} | {s['in_progress_with_checkpoint']} | "
                         f"{s['measured_seconds_per_run']} | {s['remaining_hours_est']} | {s['eta']} |")
        atomic(LOGS / "STATUS.md", "\n".join(lines) + "\n")
        if all_done:
            log.write(f"{now()} all queues complete\n"); break
        time.sleep(30)
    PIDF.unlink(missing_ok=True)

if __name__ == "__main__":
    main(sys.argv[1])
