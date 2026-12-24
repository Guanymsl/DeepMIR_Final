"""CPU worker pool for synthetic runs (no GPU, no mutex needed). Resumable: skips existing outputs.
usage: python synth/cpu_pool.py CFG.json WORKERS THREADS CACHE"""
import json, os, subprocess, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
def main(cfg_file, workers, threads, cache):
    jobs = [j for j in json.load(open(cfg_file)) if not (ROOT / j["out"]).exists()]
    log = open(ROOT / "logs" / (Path(cfg_file).stem + ".cpupool.log"), "a", buffering=1)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads))
    running = []
    log.write(f"{time.ctime()} start {len(jobs)} jobs\n")
    while jobs or running:
        while jobs and len(running) < workers:
            j = jobs.pop(0); (ROOT / j["out"]).parent.mkdir(parents=True, exist_ok=True)
            p = subprocess.Popen([sys.executable, str(ROOT / "synth/synth_flow.py"), "--cfg", json.dumps(dict(j["cfg"], cpu=True)), "--out", j["out"], "--cache", cache],
                                 cwd=ROOT, env=env, stdout=open(str(ROOT / j["out"]) + ".log", "w"), stderr=subprocess.STDOUT)
            running.append((p, j)); log.write(f"{time.ctime()} launch {j['out']}\n")
        for p, j in list(running):
            if p.poll() is not None:
                running.remove((p, j)); log.write(f"{time.ctime()} rc={p.returncode} {j['out']}\n")
        time.sleep(5)
    log.write(f"{time.ctime()} all done\n")
if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
