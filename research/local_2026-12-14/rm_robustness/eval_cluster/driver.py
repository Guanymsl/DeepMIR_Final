"""Background driver (no heavy imports). Re-runnable: finished sets (results/<set>.json with complete + musiccaps FD)
are skipped; sets that are not ready (no paired.json / incomplete arms) are skipped and picked up by the next run.

Order: priority sets 1-3 (fact_r0_a6_*_s46, both meas sets) -> MusicCaps reference stats -> remaining sets ->
re-analysis of sets analysed before the reference existed. Audiobox runs as a parallel worker (other venv).
Threads: extract 6 + audiobox 2 = 8 total, nice 19, CUDA hidden. Markers in results/:
  driver.pid, STATUS.json (live), <set>.json (complete per set), ALL_DONE (end of a run), FAILED_<step> on failure.
usage: nohup setsid python driver.py > logs/driver.out 2>&1 &
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

CODE = Path(__file__).resolve().parent
AB_PY = os.environ.get("CLAUDE_EVAL_AB_PY", str(C.GCCA_PY))
ENV = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1",
           TRANSFORMERS_OFFLINE="1", PYTHONPATH=str(C.PYLIB), HF_MODULES_CACHE=str(C.CE / "hf_modules"),
           NUMBA_CACHE_DIR=str(C.CE / "numba_cache"))
log = C.log_to("driver.log")
status = {"started": time.strftime("%F %T"), "pid": os.getpid(), "sets": {}, "steps": []}


def save_status(**kw):
    status.update(kw, updated=time.strftime("%F %T"))
    C.write_json(C.RES / "STATUS.json", status)


def run(cmd, threads, name):
    env = dict(ENV, OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads), OPENBLAS_NUM_THREADS=str(threads))
    t0 = time.time()
    with open(C.LOGS / f"{name}.out", "a") as f:
        rc = subprocess.call(["nice", "-n", "19", *cmd], env=env, stdout=f, stderr=subprocess.STDOUT, cwd=CODE)
    status["steps"].append({"step": name, "rc": rc, "s": round(time.time() - t0)})
    save_status()
    log(f"{name}: rc={rc} in {time.time() - t0:.0f} s")
    return rc


def complete(set_name, need_ref=True):
    p = C.RES / f"{set_name}.json"
    if not p.exists():
        return False
    j = json.loads(p.read_text())
    return j.get("complete") and (j["fd"]["musiccaps_reference_available"] or not need_ref)


def main():
    (C.RES / "driver.pid").write_text(str(os.getpid()))
    for m in C.RES.glob("ALL_DONE"):
        m.unlink()
    sets = C.discover()
    for name, d, ok, why in sets:
        status["sets"][name] = "complete" if complete(name) else ("pending" if ok else f"skipped: {why}")
    save_status()
    todo = [s for s in sets if s[2] and not complete(s[0])]
    log(f"driver start: {len(todo)} sets to process; audiobox python = {AB_PY}")
    # audiobox worker over every ready set, in priority order, in parallel with the main extraction
    ab_cmd = " ; ".join(f"nice -n 19 {AB_PY} audiobox.py --set {n} --threads 2" for n, _, _, _ in todo)
    ab = subprocess.Popen(["bash", "-c", ab_cmd or "true"], cwd=CODE, stdout=open(C.LOGS / "audiobox.out", "a"),
                          stderr=subprocess.STDOUT, env=dict(ENV, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2"))
    ev = str(C.EVAL_PY)
    first, rest = todo[:3], todo[3:]

    def ab_done(n):
        items = C.clips(C.H / "outputs" / n)
        return all(C.emb_path(n, a, w.stem, "audiobox.json").exists() for a, w, _ in items)

    def do_set(n):
        status["sets"][n] = "extracting"
        save_status()
        if run([ev, "extract.py", "--set", n, "--threads", "6"], 6, f"extract_{n}") != 0:
            status["sets"][n] = "FAILED extract"
            (C.RES / f"FAILED_extract_{n}").write_text(time.strftime("%F %T"))
            return
        status["sets"][n] = "waiting for audiobox"
        save_status()
        while not ab_done(n):
            if ab.poll() is not None and not ab_done(n):
                status["sets"][n] = "FAILED audiobox"
                (C.RES / f"FAILED_audiobox_{n}").write_text(time.strftime("%F %T"))
                return
            time.sleep(30)
        rc = run([ev, "analyze.py", "--set", n], 6, f"analyze_{n}")
        status["sets"][n] = ("complete" if complete(n) else "analysed (musiccaps FD pending)") if rc == 0 else "FAILED analyze"
        if rc:
            (C.RES / f"FAILED_analyze_{n}").write_text(time.strftime("%F %T"))
        save_status()

    for n, *_ in first:
        do_set(n)
    status["sets"]["_musiccaps_reference"] = "extracting"
    save_status()
    rc = run([ev, "extract.py", "--ref", "--threads", "6"], 6, "extract_ref")
    status["sets"]["_musiccaps_reference"] = "done" if rc == 0 else "FAILED"
    if rc:
        (C.RES / "FAILED_extract_ref").write_text(time.strftime("%F %T"))
    for n, *_ in first:   # add the musiccaps FD to the sets analysed before the reference existed
        if status["sets"].get(n, "").startswith("analysed"):
            run([ev, "analyze.py", "--set", n], 6, f"analyze_{n}")
            status["sets"][n] = "complete" if complete(n) else status["sets"][n]
    for n, *_ in rest:
        do_set(n)
    ab.wait()
    save_status(finished=time.strftime("%F %T"))
    (C.RES / "ALL_DONE").write_text(time.strftime("%F %T") + "\n" + json.dumps(status["sets"], indent=1))
    log("driver done")


if __name__ == "__main__":
    main()
