"""Stage-0 driver: runs the whole offline evaluation as cluster CPU jobs, with no laptop in the loop.

  python s0driver.py start        # sources -> corruptions (one job per source) -> first tick
  python s0driver.py tick         # (re)fill free CPU windows with scoring chunks; aggregate when everything is scored
  python s0driver.py status       # counts and jobs
  (interim / final tables + figures: run_job.sh interim | aggregate -> <WORK>/out_interim | <WORK>/out)
Every scoring chunk calls `tick` when it ends, and while work remains one pending 1-CPU heartbeat job re-ticks every
15 minutes, so the chain continues by itself (no laptop needed). Create <WORK>/STOP to halt the chain (running jobs finish their chunk).

Scheduling rules (never a GPU, never touching other jobs):
  * jobs run with `-p <partition> --nice=100` and no --gres; per-node caps on MY concurrent CPU / memory from
    P3S0_NODES = "node:cpus:mem_gb,node:cpus:mem_gb" (site value in <WORK>/env.sh);
  * a chunk's time limit ends 5 minutes before the earliest planned start of any job of another kind on that node
    (`squeue --start`), so the backfill never has to delay a queued controller / other-user job; window cap 180 min;
  * scorers stop cleanly at --budget-min and resume from their CSV caches (work claims avoid duplicates).
"""
from __future__ import annotations

import datetime as dt
import fcntl
import math
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s0common as S  # noqa: E402

PART = os.environ.get("P3S0_PARTITION", "gpu")
NODES = {n.split(":")[0]: (int(n.split(":")[1]), float(n.split(":")[2]))
         for n in os.environ.get("P3S0_NODES", "").split(",") if n}
PREFIX = "p3s0_"
M3_REQ = (2, 6.0)          # cpus, GB  (observed max RSS 4.54 GB, 2.6 s / clip at 2 threads)
AB_REQ = (2, 2.0)          # (observed max RSS 1.30 GB, 1.0 s / clip at 2 threads)
M3_S, AB_S = 2.9, 1.15     # conservative seconds per clip
CAP_MIN, MIN_WINDOW = 180, 15
MAX_TICKS = 400
HORIZON_MIN = 15          # target: remaining work done within ~15 min of chunk time (caps permitting)


def sh(cmd: list[str]) -> str:
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout


def my_jobs() -> list[dict]:
    """My Stage-0 jobs, excluding the job that is running this tick (it is about to end)."""
    out = sh(["squeue", "-h", "-u", os.environ.get("USER", ""), "-o", "%i|%j|%T|%C|%m|%N|%n"])
    jobs = []
    me = os.environ.get("SLURM_JOB_ID")
    for line in out.splitlines():
        i, name, state, cpus, mem, node, req = line.split("|")
        if not name.startswith(PREFIX) or i == me:
            continue
        m = mem.upper()
        gb = float(m[:-1]) / (1024 if m.endswith("M") else 1) if m[-1] in "MG" else float(m) / 1024
        jobs.append(dict(id=i, name=name, state=state, cpus=int(cpus), mem=gb, node=node or req))
    return jobs


def windows() -> dict:
    now = dt.datetime.now()
    w = {n: CAP_MIN for n in NODES}
    out = sh(["squeue", "--start", "-h", "-o", "%j|%S|%Y"])
    for line in out.splitlines():
        name, start, node = line.split("|")
        if name.startswith(PREFIX) or start in ("N/A", "") or node not in w:
            continue
        m = int((dt.datetime.fromisoformat(start) - now).total_seconds() // 60) - 5
        w[node] = min(w[node], m)
    try:
        down = sh(["sinfo", "-h", "-N", "-o", "%N|%t"])
        for line in down.splitlines():
            n, st = line.split("|")
            if n in w and any(x in st for x in ("down", "drain", "fail")):
                w[n] = -1
    except subprocess.CalledProcessError:
        pass
    return w


def remaining() -> dict:
    m3_all = S.clip_table()
    ab_all = S.clip_table(bon=True)
    m3_done = S.done_ids(S.WORK / "scores" / "m3_cpu_main_s0.csv")
    ab_done = S.done_ids(S.WORK / "scores" / "ab_cpu_main_s0.csv")
    n_corr = sum(1 for s in S.SOURCE_KEYS if (S.WORK / "manifests" / f"corrupt_{s}.csv").exists())
    return {"m3": sum((c["clip_id"], c["sha256"]) not in m3_done for c in m3_all), "m3_total": len(m3_all),
            "ab": sum((c["clip_id"], c["sha256"]) not in ab_done for c in ab_all), "ab_total": len(ab_all),
            "corrupt_sources_done": n_corr}


def sbatch(node: str, cpus: int, mem_gb: float, minutes: int, name: str, args: list[str], extra=()) -> str:
    cmd = ["sbatch", "--parsable", "-p", PART, "--nice=100", f"--nodelist={node}", f"--cpus-per-task={cpus}",
           f"--mem={int(mem_gb * 1024)}M", f"--time={minutes}", f"--chdir={S.WORK}",
           f"--output={S.WORK}/logs/%x_%j.out", "-J", PREFIX + name, *extra, "code/run_job.sh", *args]
    j = sh(cmd).strip()
    S.log(f"submitted {j} {name} on {node} ({cpus} cpu, {mem_gb} GB, {minutes} min): {' '.join(args)}",
          S.WORK / "logs" / "driver.log")
    return j


def tick():
    (S.WORK / "logs").mkdir(parents=True, exist_ok=True)
    if (S.WORK / "STOP").exists():
        S.log("STOP file present; not scheduling", S.WORK / "logs" / "driver.log")
        return
    with open(S.WORK / "logs" / "driver.lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        cnt = S.WORK / "logs" / "tick_count"
        n = int(cnt.read_text()) + 1 if cnt.exists() else 1
        cnt.write_text(str(n))
        if n > MAX_TICKS:
            S.log("MAX_TICKS reached; stopping the chain", S.WORK / "logs" / "driver.log")
            return
        fails = S.WORK / "logs" / "chunk_failures"
        if fails.exists() and len(fails.read_text().splitlines()) >= 3:
            S.log("3 or more failed chunks; stopping the chain (see logs/chunk_failures)", S.WORK / "logs" / "driver.log")
            (S.WORK / "STOP").write_text("auto: repeated chunk failures\n")
            return
        rem = remaining()
        jobs = my_jobs()
        S.log(f"tick {n}: remaining {rem}; my jobs {[(j['name'], j['state'], j['node']) for j in jobs]}",
              S.WORK / "logs" / "driver.log")
        if rem["corrupt_sources_done"] < len(S.SOURCE_KEYS):
            S.log("corruptions not complete yet; waiting", S.WORK / "logs" / "driver.log")
            if not any(j["name"].startswith(PREFIX + "corr") for j in jobs):
                _waiter(jobs)
            return
        if rem["m3"] == 0 and rem["ab"] == 0:
            done = (S.WORK / "out" / "AGGREGATE_DONE").exists()
            if not done and not any(j["name"] == PREFIX + "aggregate" for j in jobs):
                win = windows()
                ok = [k for k in NODES if win.get(k, -1) >= 30 and _fits(jobs, k, 1, 3.0)]
                if ok:
                    sbatch(max(ok, key=lambda k: win[k]), 1, 3.0, 30, "aggregate", ["aggregate"])
                else:
                    _waiter(jobs)
            return
        win = windows()
        m3_need, ab_need = rem["m3"], rem["ab"]
        # work the running / pending chunks will cover within HORIZON_MIN; more chunks are added (within the caps)
        # until the remaining work fits that horizon. Surplus chunks are cheap: they exit when nothing is left.
        for j in jobs:
            if j["name"].startswith(PREFIX + "m3"):
                m3_need -= HORIZON_MIN * 60 / M3_S
            if j["name"].startswith(PREFIX + "ab"):
                ab_need -= HORIZON_MIN * 60 / AB_S
        submitted = 0
        for node, (cap_c, cap_m) in NODES.items():
            minutes = min(win.get(node, -1), CAP_MIN)
            if minutes < MIN_WINDOW:
                continue
            used_c = sum(j["cpus"] for j in jobs if j["node"] == node)
            used_m = sum(j["mem"] for j in jobs if j["node"] == node)
            per_job_m3 = min(minutes - 8, HORIZON_MIN) * 60 / M3_S
            per_job_ab = min(minutes - 6, HORIZON_MIN) * 60 / AB_S
            while m3_need > 0 and used_c + M3_REQ[0] <= cap_c and used_m + M3_REQ[1] <= cap_m:
                sbatch(node, *M3_REQ, minutes, "m3", ["chunk", "m3", "--threads", "2", "--tag", "main",
                                                      "--budget-min", str(minutes - 8)])
                used_c, used_m, m3_need, submitted = used_c + M3_REQ[0], used_m + M3_REQ[1], m3_need - per_job_m3, \
                    submitted + 1
            while ab_need > 0 and used_c + AB_REQ[0] <= cap_c and used_m + AB_REQ[1] <= cap_m:
                sbatch(node, *AB_REQ, minutes, "ab", ["chunk", "ab", "--device", "cpu", "--threads", "2", "--tag",
                                                      "main", "--bon", "--budget-min", str(minutes - 6)])
                used_c, used_m, ab_need, submitted = used_c + AB_REQ[0], used_m + AB_REQ[1], ab_need - per_job_ab, \
                    submitted + 1
        _waiter(jobs)          # heartbeat: one pending 1-CPU tick job, 15 min ahead, while work remains


def _fits(jobs, node, cpus, mem_gb):
    cap_c, cap_m = NODES[node]
    return (sum(j["cpus"] for j in jobs if j["node"] == node) + cpus <= cap_c
            and sum(j["mem"] for j in jobs if j["node"] == node) + mem_gb <= cap_m + 1e-9)


def _waiter(jobs):
    """Heartbeat tick 15 min ahead, only where it fits the node budget (pending jobs count against the node they
    will run on). If no node has room, running chunks keep the chain alive: each one ticks when it ends."""
    if any(j["name"] == PREFIX + "wait" for j in jobs):
        return
    win = windows()
    for node in sorted(NODES, key=lambda k: -win.get(k, -1)):
        if win.get(node, -1) >= 6 and _fits(jobs, node, 1, 0.5):
            sbatch(node, 1, 0.5, 5, "wait", ["tick"], extra=["--begin=now+15minutes"])
            return
    S.log("no budget for a heartbeat job now; running chunks will tick", S.WORK / "logs" / "driver.log")


def start():
    for d in ("manifests", "audio", "scores", "logs", "tmp", "out", "meta"):
        (S.WORK / d).mkdir(parents=True, exist_ok=True)
    node = max(NODES, key=lambda k: windows().get(k, -1))
    j = sbatch(node, 1, 2.0, 30, "sources", ["sources"])
    deps = []
    for s in S.SOURCE_KEYS:
        deps.append(sbatch(node, 1, 1.5, 60, f"corr_{s}", ["corrupt", "--source", s],
                           extra=[f"--dependency=afterok:{j}"]))
    sbatch(node, 1, 0.5, 5, "wait", ["tick"], extra=[f"--dependency=afterany:{':'.join(deps)}"])


def status():
    print(remaining())
    for j in my_jobs():
        print(j)
    print(windows())


if __name__ == "__main__":
    {"start": start, "tick": tick, "status": status}[sys.argv[1]]()
