"""TeamRM in the TRAINING env (gcca venv: torch 2.10 / transformers 4.57 / numpy 2.3) vs the M3-env adapter.

Pre-declared tolerance (M3_INTEGRATION_NOTES.md, written before this ran):
  primary   max |d| <= 5e-3 against results_private/m3/m3_pool_scores.csv (revision-1 M3-env scores, batch 8)
  subprocess route only: bitwise equality with the revision-2 M3-env scores (v2/pool_scores_r1_r2_m3env.csv, r2_b8)

 --mode overlay     in-process TeamRM, laion_clap & co. from a pip --target overlay on PYTHONPATH (one attempt only)
 --mode subprocess  TeamRMSubprocess -> rm/m3_score_server.py in the M3 venv; plus failure / lifetime tests:
                    F1 scoring error is raised and the server survives; F2 server killed -> next call raises and
                    later calls keep raising; F3 the parent process is SIGKILLed -> the server exits; F3b same, while a
                    forked child of the parent still holds the pipe (no stdin EOF: PDEATHSIG / watchdog path); F4 same
                    GPU; F5 clean close() -> server exit code 0; F6 call timeout -> raises, server killed, client
                    stays unusable.
Audio is read with soundfile exactly like robust_rm.audio.read_wave (float32 [T, C], first 30 s, no padding).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
S10 = HERE.parent
sys.path.insert(0, str(S10 / "rm"))
OUT = S10 / "results_private/m3/v2"
SR = 48000


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def read_wave(path, seconds=30.0):
    with sf.SoundFile(path) as f:
        return f.read(frames=round(f.samplerate * seconds), dtype="float32", always_2d=True), f.samplerate


def pool():
    import m3_run                         # pool definition only (prompt sha256 checks); no robust_rm import
    return m3_run.pool()


def score_pool(rm, P, bs):
    out = []
    for i in range(0, len(P), bs):
        chunk = P[i:i + bs]
        X = np.stack([read_wave(r["path"])[0].T for r in chunk])
        out += rm.score(X, SR, [r["prompt"] for r in chunk]).tolist()
    return np.array(out)


def refs(P):
    rows = list(csv.DictReader(open(S10 / "results_private/m3/m3_pool_scores.csv", encoding="utf-8")))
    assert [(r["example_id"], int(r["k"])) for r in rows] == [(p["eid"], p["k"]) for p in P]
    csv1 = np.array([float(r["m3_reward"]) for r in rows])
    p = OUT / "pool_scores_r1_r2_m3env.csv"
    r2 = None
    if p.is_file():
        rows = list(csv.DictReader(open(p, encoding="utf-8")))
        assert [(r["example_id"], int(r["k"])) for r in rows] == [(q["eid"], q["k"]) for q in P]
        r2 = np.array([float(r["r2_b8"]) for r in rows])
    return csv1, r2


def compare(s, csv1, r2, tol=5e-3):
    d = {"n": len(s), "finite": bool(np.isfinite(s).all()),
         "max_abs_vs_csv_r1_b8": float(np.max(np.abs(s - csv1))),
         "mean_abs_vs_csv_r1_b8": float(np.mean(np.abs(s - csv1))), "tolerance": tol}
    d["within_tolerance"] = bool(d["finite"] and d["max_abs_vs_csv_r1_b8"] <= tol)
    if r2 is not None:
        d["max_abs_vs_m3env_r2"] = float(np.max(np.abs(s - r2)))
        d["bitwise_equal_m3env_r2"] = bool(np.array_equal(s, r2))
        d["n_not_bitwise_equal_m3env_r2"] = int(np.sum(s != r2))
    return d


def run_overlay(P):
    import importlib.metadata as md
    res = {"mode": "overlay", "python": sys.executable, "PYTHONPATH": os.environ.get("PYTHONPATH")}
    try:
        import torch
        import transformers
        res["versions"] = {"torch": torch.__version__, "transformers": transformers.__version__,
                           "numpy": np.__version__, "laion_clap": md.version("laion-clap")}
        import reward_adapter as ra
        rm = ra.TeamRM(device="cuda", repo=os.environ["ROBUST_RM_REPO"])
        res["adapter_version"] = rm.info()["version"]
        res["official_protocol"] = rm.info()["official_protocol"]
        s = score_pool(rm, P, 8)
        res["_scores"] = s.tolist()
        csv1, r2 = refs(P)
        res.update(compare(s, csv1, r2))
        res["status"] = "PASS" if res["within_tolerance"] else "FAIL"
    except Exception as e:  # noqa: BLE001 - the one attempt is recorded, not patched
        res.update(status="ERROR", error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc()[-3000:])
    return res


def child_kill_test(hold_pipe=False):
    """F3 helper (run as a separate process): start the client, print the server pid, then wait to be killed.
    hold_pipe: also fork a sleeper that inherits the client's pipe to the server, so the server sees no EOF."""
    import subprocess
    import reward_adapter as ra
    rm = ra.TeamRMSubprocess()
    out = {"server_pid": rm.server_runtime["pid"]}
    if hold_pipe:
        fds = [rm.proc.stdin.fileno(), rm.proc.stdout.fileno()]
        out["holder_pid"] = subprocess.Popen(["sleep", "300"], pass_fds=fds, start_new_session=True).pid
    print(json.dumps(out), flush=True)
    time.sleep(600)


def alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    st = Path(f"/proc/{pid}/stat")
    return not (st.is_file() and st.read_text().split()[2] == "Z")


def run_subprocess(P):
    import torch
    import reward_adapter as ra
    res = {"mode": "subprocess", "client_python": sys.executable,
           "client_versions": {"torch": torch.__version__, "numpy": np.__version__}, "tests": {}}
    hold = torch.empty(int(256 * 2**20), dtype=torch.uint8, device="cuda")      # the "trainer" uses the GPU too
    t0 = time.monotonic()
    rm = ra.TeamRMSubprocess()
    res["startup_s"] = time.monotonic() - t0
    si = dict(rm.server_info["server"], **rm.server_runtime)
    cp = torch.cuda.get_device_properties(0)
    res["tests"]["F4_same_gpu"] = {"client_gpu_uuid": str(getattr(cp, "uuid", "")), "server_gpu": si["gpu"],
                                   "cuda_visible_devices": [os.environ.get("CUDA_VISIBLE_DEVICES"), si["cuda_visible_devices"]],
                                   "pass": str(getattr(cp, "uuid", "")) == si["gpu"].get("uuid") != ""}
    res["server"] = si
    res["info_version"] = rm.info()["version"]
    rm_b = rm.info()
    res["info_stable_across_servers"] = None              # filled after the second server (F5) starts
    t0 = time.monotonic()
    s = score_pool(rm, P, 8)
    res["seconds_per_clip_b8"] = (time.monotonic() - t0) / len(P)
    res["_scores"] = s.tolist()
    s1 = score_pool(rm, P[:16], 1)
    csv1, r2 = refs(P)
    res.update(compare(s, csv1, r2))
    res["batch1_equals_batch8_first16"] = bool(np.array_equal(s1, s[:16]))
    # F1: a scoring error is raised (never a number) and the server keeps serving
    bad = read_wave(P[0]["path"])[0].T[None].copy()
    bad[0, 0, 100] = np.nan
    try:
        rm.score(bad, SR, [P[0]["prompt"]])
        f1 = {"raised": False}
    except RuntimeError as e:
        f1 = {"raised": True, "message": str(e).splitlines()[0][:160]}
    f1["server_alive_after"] = bool(np.array_equal(score_pool(rm, P[:2], 2), s[:2]))
    f1["pass"] = f1["raised"] and f1["server_alive_after"]
    res["tests"]["F1_scoring_error"] = f1
    # F5 first on a second client: clean close -> exit code 0
    rm2 = ra.TeamRMSubprocess()
    res["info_stable_across_servers"] = rm2.info() == rm_b
    rm2.close()
    res["tests"]["F5_clean_close"] = {"exit_code": rm2.proc.returncode, "pass": rm2.proc.returncode == 0}
    # F2: kill the server -> next call raises, and keeps raising
    os.kill(si["pid"], signal.SIGKILL)
    time.sleep(1)
    msgs = []
    for _ in range(2):
        try:
            rm.score(read_wave(P[0]["path"])[0].T[None], SR, [P[0]["prompt"]])
            msgs.append(None)
        except RuntimeError as e:
            msgs.append(str(e).splitlines()[0][:160])
    res["tests"]["F2_server_killed"] = {"messages": msgs, "pass": all(m is not None for m in msgs)}
    # F3 / F3b: the parent (a training stand-in) is SIGKILLed -> its server must exit on its own
    for key, extra in (("F3_parent_killed", []), ("F3b_parent_killed_pipe_held", ["--hold-pipe"])):
        child = subprocess.Popen([sys.executable, __file__, "--child-kill-test"] + extra, stdout=subprocess.PIPE,
                                 text=True, env=dict(os.environ))
        info = json.loads(child.stdout.readline())
        spid = info["server_pid"]
        was = alive(spid)
        child.send_signal(signal.SIGKILL)
        child.wait()
        t0 = time.monotonic()
        while alive(spid) and time.monotonic() - t0 < 60:
            time.sleep(0.2)
        gone = not alive(spid)
        t = {"server_alive_before": was, "server_gone": gone, "seconds_to_exit": round(time.monotonic() - t0, 1)}
        if "holder_pid" in info:
            t["pipe_holder_alive_during_test"] = alive(info["holder_pid"])
            os.kill(info["holder_pid"], signal.SIGKILL)
        t["pass"] = was and gone and t.get("pipe_holder_alive_during_test", True)
        res["tests"][key] = t
    # F6: a call that exceeds its deadline raises, the server is killed, and the client stays unusable
    rm3 = ra.TeamRMSubprocess(call_timeout_s=0.01)
    spid3 = rm3.server_runtime["pid"]
    x8 = np.stack([read_wave(p["path"])[0].T for p in P[:8]])
    msgs = []
    for _ in range(2):
        try:
            rm3.score(x8, SR, [p["prompt"] for p in P[:8]])
            msgs.append(None)
        except RuntimeError as e:
            msgs.append(str(e).splitlines()[0][:160])
    time.sleep(1)
    res["tests"]["F6_call_timeout"] = {"messages": msgs, "server_gone": not alive(spid3),
                                       "pass": all(m is not None for m in msgs) and "unusable" in (msgs[1] or "")
                                       and not alive(spid3)}
    del hold
    res["status"] = ("PASS" if res.get("bitwise_equal_m3env_r2") and res["within_tolerance"]
                     and res["batch1_equals_batch8_first16"] and all(t["pass"] for t in res["tests"].values())
                     else "FAIL")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["overlay", "subprocess"])
    ap.add_argument("--child-kill-test", action="store_true")
    ap.add_argument("--hold-pipe", action="store_true")
    a = ap.parse_args()
    if a.child_kill_test:
        return child_kill_test(a.hold_pipe)
    P = pool()
    res = run_overlay(P) if a.mode == "overlay" else run_subprocess(P)
    scores = res.pop("_scores", None)
    if scores is not None:                                # exact (repr) scores for offline re-checks
        with open(OUT / f"pool_scores_trainenv_{a.mode}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["example_id", "k", "score"])
            for p, v in zip(P, scores):
                w.writerow([p["eid"], p["k"], repr(float(v))])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"parity_trainenv_{a.mode}.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    log(a.mode, res.get("status"), json.dumps({k: res.get(k) for k in ("max_abs_vs_csv_r1_b8", "max_abs_vs_m3env_r2",
                                                                       "bitwise_equal_m3env_r2", "error")}))


if __name__ == "__main__":
    main()
