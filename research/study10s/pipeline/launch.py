"""STANDALONE PUBLIC COPY (research/study10s/pipeline; ticket JSON is written by standalone.py, no controller).
Phase 22 Track A launcher.  PHASE 22d COPY (bundle study10s_track_a_p22d_v1 = study10s_track_a_v1 d7e13d26 with launch.py,
step.py and t22common.py changed; it runs ONLY t22_formal_a1_r2, t22common.BUNDLE_JOBS).  Original header: (bundle study10s_track_a_v1): 10-s, instrumental-only, ACE-Step 1.5 SFT + LoRA, Standard NFT
(A3, lane 1) and Standard DDPO (A1, lane 2) trained with the frozen team RM M3 (gate NOT_ACCEPTED; licence fields pending;
docs M3_TRAINING_WAIVER_2026-12-16.md).  One launcher for every phase-22 controller job; the job name selects the work
(t22common.JOBS).  run_job.py runs it, then judges the output folder itself (the outcome written here is only a claim).

  t22_m3smoke_a3 / _a1   kind smoke       the phase-20c smoke (F, U + snapshot, rewind, R, abort probe; v2 resume rules)
                                          with the M3 reward instead of the old RM -> results/study10s/smoke/<job>
  t22_a0_screenref       kind t22_a0ref   A0 (untrained base, lora_B == 0) k = 0 on the 78 dev_screen_instr prompts
                                          + 2-prompt reproducibility re-generation, then M3 scores (SCREEN_GUARD_PREREG N4)
  t22_screen_<arm>_<lr>  kind t22_screen  train10 160 updates from the base model, seed 42, milestones 80 / 160, resolved
                                          config checked against prereg/resolved_templates.json BEFORE training; then k = 0
                                          on dev_screen_instr from the final checkpoint (u160 milestone, or state.pt of an
                                          aborted run so that every grid point has 78 paired deltas), then M3 scores
  t22_panel_<arm>_u<N>   kind t22_panel   dev_panel_instr k = 0..15 (N1) from the checkpoint resolved by the controller at
                                          launch (ticket t22.checkpoint, re-hashed here and in run_job; N5)
  t22_formal_<arm>       kind t22_formal  exact extension (train.py --fork-from) of the selected screen run to 640 updates,
                                          milestone 640 (N3), the screen run copied hash-checked into the job's own tree
  t22_formal_a1_r2       kind t22_formal  phase 22d retry of t22_formal_a1 (same spec, fresh folder) with the registry's
                                          parity_upper: step.py --ddpo-parity-upper records DDPO rollout/recompute parity
                                          gaps in (1e-2, 5e-2] instead of raising (DESIGN_P22D.md "Deviation"); the
                                          recorded gaps (update = 160 + train_group call) go to launcher_info.json and the
                                          outcome; run_job re-checks them against the training log
  t22_eval_<arm>_u<N>    kind t22_eval    evalx.py: monitor metrics + flags vs A0 on dev_panel_instr (REWARD_HACKING_MONITOR)
Every job writes only results/study10s/track_a/<job> (smoke: results/study10s/smoke/<job>); results/study10s/A0_dev_panel*
are read only; frozen_candidate_list is never opened (audit hooks in step.py / gen10.py; gcca_view does not link it).
Env pin (t22common.pinned_env / env_problems): TEAM_RM_TRANSPORT=subprocess, ROBUST_RM_REPO, TEAM_RM_SERVER_PATH_PREFIX of the
FREEZE run, M3 server python = the M3 venv, overlay route refused, rm/ hashes = the FREEZE run, ACESTEP_PROJECT_ROOT inside
the job's output folder (nothing writes .cache into this bundle; children run with cwd OUT/work).
Outcome state / exit: COMPLETED / 0, FAIL / 1, TIMEOUT / 75.  Never resumed by the controller.
Written by Claude, to be reviewed by an independent Claude agent; not reviewed by Codex.
usage: launch.py --ticket T --results R --stage S --outcome O --deadline EPOCH [--dry-run]
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))   # also under python -I (deploy dry runs)
import t22common as T  # noqa: E402

TIMEOUT_EXIT = 75
BUNDLE = T.BUNDLE
FREEZE = T.freeze_path()
TEMPLATES = BUNDLE / "pins" / "resolved_templates.public.json"
RUN_FILES = ("state.pt", "summary.json", "train_log.jsonl", "manifest.json")
GCCA_FILES = ("data/manifests/prompts/policy_train.json", "data/manifests/prompts/gradient_eval.json",
              "outputs/checkpoints/rm/rm_head.pt")
# smoke (phase 20c layout, M3 reward)
PROBE_UPDATES, SMOKE_UPDATES, CHECKPOINT_AT = 6, 8, 4
SMOKE_PARTS = (("full", ["--milestones", str(CHECKPOINT_AT)]), ("uninterrupted", []), ("resume", ["--resume"]),
               ("abortprobe", []))
SMOKE_MIN = {"full": 120, "uninterrupted": 120, "resume": 80, "abortprobe": 80}
COMPARE_RESERVE = 60
GEN_SCORE_RESERVE = 600       # seconds kept after a screening run for k = 0 generation (78 x ~1.9 s + load) and M3 scores
MIN_TRAIN = {"t22_screen": 900, "t22_formal": 1800}


class Timeout(Exception):
    pass


def check_ticket(ticket, need_slurm=True):
    job = ticket.get("job")
    spec = T.JOBS.get(job)
    if spec is None or ticket.get("seed") != T.SEED or ticket.get("lane") != spec["lane"] or ticket.get("resume_of") \
            or ticket.get("kind") != spec["kind"]:
        raise ValueError("Unregistered phase-22 allocation (job, seed 42, lane, kind; never resumed)")
    if need_slurm and not os.environ.get("SLURM_JOB_ID"):
        raise ValueError("Requires a Slurm allocation (pass --no-slurm when running without a scheduler)")
    t = ticket.get("t22") if spec["kind"] in ("t22_panel", "t22_eval", "t22_formal") else {}
    if not isinstance(t, dict):
        raise ValueError("ticket lacks the controller-resolved t22 payload")
    if spec["kind"] == "t22_formal" and (t.get("lr") not in T.ARMS[spec["arm"]]["grid"] or
                                         t.get("parent_job") != f"t22_screen_{spec['arm'].lower()}_{T.lr_code(t['lr'])}"
                                         or len(str(t.get("parent_state_sha256", ""))) != 64):
        raise ValueError("formal ticket: lr outside the pre-registered grid or parent is not that lr's screen job")
    if spec["kind"] in ("t22_panel", "t22_eval"):
        rel = t.get("checkpoint")
        if not isinstance(rel, str) or rel.startswith("/") or ".." in rel.split("/") or \
                not rel.startswith("study10s/track_a/t22_") or len(str(t.get("checkpoint_sha256", ""))) != 64:
            raise ValueError("panel / eval ticket: checkpoint path or hash malformed")
    if spec["kind"] == "t22_eval":
        p = t.get("panel_out")
        if p != f"study10s/track_a/t22_panel_{spec['arm'].lower()}_u{spec['update']}/gen/{spec['arm']}":
            raise ValueError("eval ticket: panel folder is not this arm / update's panel job")
    return spec


def out_dir(results, job, spec):
    rel = (T.SMOKE_REL if spec["kind"] == "smoke" else T.TRACK_REL) / job
    for p in (results / "study10s", results / rel.parent):
        if p.is_symlink() or (p.exists() and p.resolve() != p):
            raise ValueError(f"{p} is a link; refusing")
    out = results / rel
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"{out} exists: a previous attempt needs review")
    return out, rel


def run_child(cmd, log, env, out, deadline, floor=30):
    left = deadline - time.time()
    if left < floor:
        raise Timeout(f"{left:.0f} s left before {Path(log).name}")
    t0 = time.time()
    with open(log, "w", encoding="utf-8") as fh:
        try:
            rc = subprocess.run(cmd, cwd=out / "work", env=env, stdout=fh, stderr=subprocess.STDOUT, timeout=left).returncode
        except subprocess.TimeoutExpired as exc:
            raise Timeout(f"{Path(log).name} reached the deadline") from exc
    return rc, round(time.time() - t0, 1)


def step_cmd(mode, record, args, extra=()):
    return [sys.executable, "-X", "utf8", "-B", str(BUNDLE / "step.py"), "--mode", mode, "--record", str(record),
            "--device-name", T.DEVICE, *extra, "--", *args]


def train_args(arm, lr, tag, updates, milestones, tree, out, deadline, fork=None):
    return ["--arm", arm, "--lr", lr, "--rm", "team", "--rm-freeze", str(FREEZE), "--seed", str(T.SEED),
            "--updates", str(updates), "--tag", tag, "--tnft-root", str(tree), "--resolved-dir", str(out / "resolved"),
            "--deadline-epoch", str(deadline), *(["--milestones", *map(str, milestones)] if milestones else []),
            *(["--fork-from", fork] if fork else [])]


def gen_cmd(arm, split, k, out, state=None, repro=0):
    return [sys.executable, "-X", "utf8", "-B", str(T.ROOT / "code" / "gen10.py"), "--arm", arm, "--split", split,
            "--k", str(k), "--out", str(out / "gen"), "--require-gpu", T.DEVICE,
            *(["--state", str(state)] if state else []), *(["--repro", str(repro)] if repro else [])]


def captions(view, split):
    sys.path.insert(0, str(T.ROOT / "code"))
    import splits10
    rows = splits10.build(view, verify=True)[split]
    T.check_split_ids(split, [p["example_id"] for p in rows])
    return {p["example_id"]: p["caption"] for p in rows}


def score_cmd(out, arm, split, caps_path, expect):
    return step_cmd("score", out / "steps" / f"score_{arm}.json",
                    ["--dir", str(out / "gen" / arm), "--rm", "team", "--out", str(out / f"scores_m3_{arm}.json"),
                     "--captions", str(caps_path), "--rm-freeze", str(FREEZE), "--expect-split", expect])


# ------------------------------------------------------------------------------------------------ smoke
def smoke_snapshot(out, arm):
    return out / "checkpoints" / f"SMOKE_{arm}_resume_u{CHECKPOINT_AT}.pt"


def smoke_steps(out, tree, deadline, spec):
    arm, steps = spec["arm"], []
    for part, extra in SMOKE_PARTS:
        tag = {"full": f"SMOKE_{arm}_full", "abortprobe": f"SMOKE_{arm}_abortprobe"}.get(part, f"SMOKE_{arm}_resume")
        args = train_args(arm, spec["lr"], tag, PROBE_UPDATES if part == "abortprobe" else SMOKE_UPDATES, None, tree, out,
                          deadline - COMPARE_RESERVE) + extra
        step_args = {"abortprobe": ["--abort-probe"],
                     "uninterrupted": ["--snapshot-at", str(CHECKPOINT_AT), "--snapshot-to", str(smoke_snapshot(out, arm))]
                     }.get(part, [])
        steps.append({"arm": arm, "part": part, "tag": tag, "args": args, "step_args": step_args,
                      "record_path": str(out / "steps" / f"{len(steps) + 1:02d}_{arm}_{part}.json")})
    return steps


def rewind(tree, out, arm):
    """phase-20c rewind (study10s_smoke10_v2 launch.py), unchanged: archive U, put SMOKE_resume back to U's u4 state."""
    res, arch = tree / "results" / f"SMOKE_{arm}_resume", tree / "results" / f"SMOKE_{arm}_uninterrupted"
    snap = smoke_snapshot(out, arm)
    if arch.exists() or arch.is_symlink() or not snap.is_file() or snap.is_symlink():
        raise ValueError("archive exists or snapshot missing")
    if res.is_symlink() or not res.is_dir() or any(not (res / f).is_file() for f in RUN_FILES) or \
            any((res / f).exists() for f in ("abort.json", "deadline_stop.json", "state.tmp.pt")):
        raise ValueError(f"the uninterrupted run {res.name} is incomplete or stopped early")
    summary = T.read(res / "summary.json")
    rows = [json.loads(x) for x in (res / "train_log.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    if summary.get("complete") is not True or summary.get("updates") != SMOKE_UPDATES or \
            [r.get("update") for r in rows] != list(range(1, SMOKE_UPDATES + 1)):
        raise ValueError(f"the uninterrupted run {res.name} is not a complete {SMOKE_UPDATES}-update run")
    files = sorted(p for p in res.rglob("*") if p.is_file() or p.is_symlink())
    if any(p.is_symlink() for p in files):
        raise ValueError(f"{res.name} holds a symbolic link")
    before = {p.relative_to(res).as_posix(): T.sha(p) for p in files}
    shutil.copytree(res, arch)
    after = {p.relative_to(arch).as_posix(): T.sha(p) for p in sorted(arch.rglob("*")) if p.is_file()}
    if after != before:
        raise ValueError("the archive differs from the uninterrupted run")
    snap_sha = T.sha(snap)
    tmp = res / "state.pt.rewind"
    shutil.copyfile(snap, tmp)
    tmp.replace(res / "state.pt")
    os.replace(res / "summary.json", arch / "summary.json")
    if T.sha(res / "state.pt") != snap_sha or (res / "summary.json").exists():
        raise ValueError("rewind did not leave SMOKE_resume at the snapshot without summary.json")
    return {"ok": True, "archive": arch.name, "archived_sha256": after, "snapshot": snap.name, "snapshot_sha256": snap_sha,
            "resume_state_sha256_after_rewind": snap_sha, "u8_state_sha256": before["state.pt"],
            "summary_moved_to_archive": True, "log_rows_before_resume": len(rows)}


def run_smoke(spec, job, out, tree, env, deadline, info, t_start):
    steps = smoke_steps(out, tree, deadline, spec)
    info["steps"], done = steps, set()
    for n, s in enumerate(steps):
        if s["part"] == "resume" and "rewind" not in done:
            s.update(rc=None, skipped="the uninterrupted run or the rewind did not complete")
            info["failed"] = True
            continue
        try:
            s["rc"], s["wall_seconds"] = run_child(step_cmd("train", s["record_path"], s["args"], s["step_args"]),
                                                   out / "logs" / f"{n + 1:02d}_{s['arm']}_{s['part']}.log", env, out,
                                                   deadline - COMPARE_RESERVE, SMOKE_MIN[s["part"]])
        except Timeout as exc:
            s.update(rc=None, timeout=True, skipped=str(exc))
            info["timed_out"] = True
            break
        if s["rc"] != 0:
            info["failed"] = True
            continue
        if s["part"] == "uninterrupted":
            try:
                info["rewind"] = rewind(tree, out, s["arm"])
                done.add("rewind")
            except (OSError, ValueError) as exc:
                info["rewind"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:1000]}
                info["failed"] = True
    info["elapsed_seconds"] = round(time.time() - t_start, 1)      # phase 22b: as phase 20c, before steps.json
    T.write(out / "steps.json", info)
    left = deadline - time.time()
    if left > 8:
        cmd = [sys.executable, "-B", str(BUNDLE / "smoke_check.py"), "compare", "--out", str(out), "--gcca",
               str(out / "gcca_view"), "--bundle", str(BUNDLE), "--steps", str(out / "steps.json"), "--job", job]
        with open(out / "logs" / "compare.log", "w", encoding="utf-8") as log:
            try:
                info["report_ok"] = subprocess.run(cmd, cwd=out / "work", env=dict(env, CUDA_VISIBLE_DEVICES=""),
                                                   stdout=log, stderr=subprocess.STDOUT, timeout=left - 3).returncode == 0
            except subprocess.TimeoutExpired:
                info["timed_out"] = True
    if not info.get("report_ok"):
        info["failed"] = True


# ------------------------------------------------------------------------------------------------ training kinds
def run_record(rec_path):
    return T.read(rec_path) if Path(rec_path).is_file() else {}


# The trainer's non-finite stops (trainer/scripts/train.py:587,596,702,709; trainer/tnft/ddpo.py:144,157), as step.py
# records them ("<type>: <message>").
NONFINITE_STOPS = ("RuntimeError: Nonfinite NFT loss", "RuntimeError: Nonfinite gradients",
                   "RuntimeError: Nonfinite DDPO loss", "RuntimeError: Nonfinite DDPO gradient")


def nonfinite_stop(rec, run):
    """screen_rules.py:22-23 (v2.1, pinned by the PREREG): a run that a non-finite loss / gradient stopped is ABORTED, the
    same outcome as abort.json: that lr is excluded and selection continues among the others (it is NOT an incomplete
    grid).  When the train step failed with exactly one of the trainer's non-finite stops after >= 1 logged update
    (train.py saves state.pt after every logged update), write the abort marker that screen_rules.summarize_run reads,
    so the run is judged like an abort.json run: clips from the stop-time state.pt, flags ABORTED (excluded).  Anything
    else (no state, no log, another error) is left a failure.  Returns the marker or None."""
    if rec.get("ok") is not False or rec.get("error") not in NONFINITE_STOPS:
        return None
    if (run / "abort.json").exists() or (run / "deadline_stop.json").exists() or not (run / "state.pt").is_file() or \
            not (run / "train_log.jsonl").is_file():
        return None
    rows = [json.loads(x) for x in (run / "train_log.jsonl").read_text().splitlines() if x.strip()]
    if not rows or [r.get("update") for r in rows] != list(range(1, len(rows) + 1)):
        return None
    marker = {"reason": "nonfinite_stop", "update": len(rows), "failed_update": len(rows) + 1, "error": rec["error"],
              "rule": "screen_rules.py:22-23: ABORTED = abort.json exists or a non-finite loss/gradient stopped the run",
              "written_by": "launch.py (phase 22) after the train step failed"}
    T.write(run / "abort.json", marker)
    return marker


def run_screen(spec, job, out, tree, view, env, deadline, info):
    arm, lr = spec["arm"], spec["lr"]
    tag = T.screen_tag(arm, lr)
    rec = out / "steps" / "train.json"
    args = train_args(arm, lr, tag, T.SCREEN_UPDATES, T.SCREEN_MILESTONES, tree, out, deadline - GEN_SCORE_RESERVE)
    rc, sec = run_child(step_cmd("train", rec, args, ["--resolved-template", str(TEMPLATES)]),
                        out / "logs" / "train.log", env, out, deadline - GEN_SCORE_RESERVE, MIN_TRAIN["t22_screen"])
    run = tree / "results" / tag
    info["train"] = {"rc": rc, "wall_seconds": sec, "tag": tag, "record": run_record(rec)}
    if (run / "deadline_stop.json").exists():
        raise Timeout("the screening run reached its deadline before update 160")
    aborted = (run / "abort.json").is_file()
    if not aborted and rc != 0:
        stop = nonfinite_stop(info["train"]["record"], run)
        if stop:
            info["nonfinite_stop"] = stop
            aborted = True
    if aborted:
        ckpt = run / "state.pt"                 # abort-update state: gives this ABORTED grid point its 78 paired deltas
    elif rc == 0 and (run / "milestones" / f"update_{T.SCREEN_UPDATES:04d}.pt").is_file():
        ckpt = run / "milestones" / f"update_{T.SCREEN_UPDATES:04d}.pt"
    else:
        raise RuntimeError(f"screening run ended without u{T.SCREEN_UPDATES} milestone or abort.json (rc {rc})")
    info.update(aborted=aborted, checkpoint=ckpt.relative_to(out).as_posix(), checkpoint_sha256=T.sha(ckpt))
    caps = out / "captions_dev_screen_instr.json"
    T.write(caps, captions(view, "dev_screen_instr"))
    rc, sec = run_child(gen_cmd(arm, "dev_screen_instr", T.SCREEN_K, out, state=ckpt), out / "logs" / "gen.log", env, out,
                        deadline, 150)
    info["gen"] = {"rc": rc, "wall_seconds": sec}
    if rc != 0:
        raise RuntimeError(f"gen10 exit {rc}")
    rc, sec = run_child(score_cmd(out, arm, "dev_screen_instr", caps, "dev_screen_instr_v2"), out / "logs" / "score.log",
                        env, out, deadline, 60)
    info["score"] = {"rc": rc, "wall_seconds": sec, "record": run_record(out / "steps" / f"score_{arm}.json")}
    if rc != 0:
        raise RuntimeError(f"M3 scoring exit {rc}")


def run_a0ref(spec, job, out, tree, view, env, deadline, info):
    caps = out / "captions_dev_screen_instr.json"
    T.write(caps, captions(view, "dev_screen_instr"))
    rc, sec = run_child(gen_cmd("A0", "dev_screen_instr", T.SCREEN_K, out, repro=2), out / "logs" / "gen.log", env, out,
                        deadline, 200)
    info["gen"] = {"rc": rc, "wall_seconds": sec}
    if rc != 0:
        raise RuntimeError(f"gen10 exit {rc}")
    rc, sec = run_child(score_cmd(out, "A0", "dev_screen_instr", caps, "dev_screen_instr_v2"), out / "logs" / "score.log",
                        env, out, deadline, 60)
    info["score"] = {"rc": rc, "wall_seconds": sec, "record": run_record(out / "steps" / "score_A0.json")}
    if rc != 0:
        raise RuntimeError(f"M3 scoring exit {rc}")


def resolved_checkpoint(results, t):
    path = (results / t["checkpoint"]).resolve()
    path.relative_to((results / T.TRACK_REL).resolve())
    if not path.is_file() or T.sha(path) != t["checkpoint_sha256"]:
        raise ValueError("controller-resolved checkpoint missing or changed")
    return path


def run_panel(spec, job, out, tree, view, env, deadline, info, results, t):
    ckpt = resolved_checkpoint(results, t)
    info.update(checkpoint=t["checkpoint"], checkpoint_sha256=t["checkpoint_sha256"])
    rc, sec = run_child(gen_cmd(spec["arm"], "dev_panel_instr", T.PANEL_K, out, state=ckpt), out / "logs" / "gen.log",
                        env, out, deadline, 300)
    info["gen"] = {"rc": rc, "wall_seconds": sec}
    if rc != 0:
        raise RuntimeError(f"gen10 exit {rc}")


def parity_summary(rec, log_path):
    """Phase 22d: the gaps step.py recorded under --ddpo-parity-upper (update = SCREEN_UPDATES + train_group call)."""
    tol = rec.get("ddpo_parity_tolerance") or {}
    rows = tol.get("tolerated") or []
    gaps = [r["gap"] for r in rows]
    logged = [json.loads(x) for x in Path(log_path).read_text().splitlines() if x.strip()] if Path(log_path).is_file() else []
    return {"lower": tol.get("lower"), "upper": tol.get("upper"), "installed": tol.get("installed"),
            "train_group_calls": tol.get("calls"), "count": len(rows), "max": max(gaps) if gaps else None,
            "log_matches_record": logged == rows,
            "tolerated": [dict(r, update=T.SCREEN_UPDATES + r["call"]) for r in rows]}


def run_formal(spec, job, out, tree, view, env, deadline, info, results, t):
    arm, lr = spec["arm"], t["lr"]
    parent_tag, tag = T.screen_tag(arm, lr), T.formal_tag(arm, lr)
    src = results / T.TRACK_REL / t["parent_job"] / "tree" / "results" / parent_tag
    if src.is_symlink() or not src.is_dir() or any(not (src / f).is_file() for f in RUN_FILES) or \
            (src / "abort.json").exists() or T.read(src / "summary.json").get("complete") is not True:
        raise ValueError(f"parent screening run {src} is not a complete, unaborted run")
    files = sorted(p for p in src.rglob("*") if p.is_file() or p.is_symlink())
    if any(p.is_symlink() for p in files):
        raise ValueError("parent run holds a symbolic link")
    before = {p.relative_to(src).as_posix(): T.sha(p) for p in files}
    if before["state.pt"] != t["parent_state_sha256"]:
        raise ValueError("parent state.pt differs from the screen outcome the controller resolved")
    dst = tree / "results" / parent_tag
    shutil.copytree(src, dst)
    if {p.relative_to(dst).as_posix(): T.sha(p) for p in sorted(dst.rglob("*")) if p.is_file()} != before:
        raise ValueError("parent copy differs")
    info["parent"] = {"job": t["parent_job"], "tag": parent_tag, "files_sha256": before}
    rec = out / "steps" / "train.json"
    args = train_args(arm, lr, tag, T.FORMAL_UPDATES, T.FORMAL_MILESTONES, tree, out, deadline - 60, fork=parent_tag)
    extra = ["--resolved-template", str(TEMPLATES)]
    parity_log = out / "steps" / "parity_tolerated.jsonl"
    if spec.get("parity_upper") is not None:      # phase 22d: t22_formal_a1_r2 only (t22common.JOBS)
        extra += ["--ddpo-parity-upper", repr(spec["parity_upper"]), "--ddpo-parity-log", str(parity_log)]
    rc, sec = run_child(step_cmd("train", rec, args, extra), out / "logs" / "train.log", env, out, deadline,
                        MIN_TRAIN["t22_formal"])
    run = tree / "results" / tag
    info["train"] = {"rc": rc, "wall_seconds": sec, "tag": tag, "record": run_record(rec)}
    if spec.get("parity_upper") is not None:
        info["parity_tolerance"] = parity_summary(info["train"]["record"], parity_log)
    if (run / "deadline_stop.json").exists():
        raise Timeout("the formal run reached its deadline before update 640")
    info["aborted"] = (run / "abort.json").is_file()
    ckpt = run / "milestones" / f"update_{T.FORMAL_UPDATES:04d}.pt"
    if rc != 0 or info["aborted"] or not ckpt.is_file():
        raise RuntimeError(f"formal run did not complete (rc {rc}, aborted {info['aborted']})")
    info.update(checkpoint=ckpt.relative_to(out).as_posix(), checkpoint_sha256=T.sha(ckpt))


def run_eval(spec, job, out, tree, view, env, deadline, info, results, t):
    resolved_checkpoint(results, t)
    cmd = [sys.executable, "-X", "utf8", "-B", str(BUNDLE / "evalx.py"), "--out", str(out), "--results", str(results),
           "--panel", t["panel_out"], "--arm", spec["arm"], "--update", str(spec["update"]), "--gcca", str(view),
           "--abort-fired", "1" if t.get("abort_fired") else "0", "--job", job]
    rc, sec = run_child(cmd, out / "logs" / "evalx.log", env, out, deadline, 300)
    info["eval"] = {"rc": rc, "wall_seconds": sec}
    if rc != 0:
        raise RuntimeError(f"evalx exit {rc}")


KINDS = {"t22_a0ref": run_a0ref, "t22_screen": run_screen, "t22_panel": run_panel, "t22_formal": run_formal,
         "t22_eval": run_eval}


def main(args):
    t_start = time.time()
    ticket = json.loads(args.ticket.read_text())
    spec = check_ticket(ticket, need_slurm=not (args.dry_run or args.no_slurm))
    gcca = Path(os.environ.get("GCCA_ROOT", "")).resolve() if os.environ.get("GCCA_ROOT") else None
    if gcca is None or any(not (gcca / f).is_file() for f in GCCA_FILES):
        raise ValueError("GCCA_ROOT is not set or lacks the prompt manifests / RM head (see env/README.md)")
    bad = T.rm_problems()
    if bad:
        raise ValueError("rm/ differs from the pinned public copy: " + "; ".join(bad))
    results, job = args.results.resolve(), ticket["job"]
    out, rel = out_dir(results, job, spec)
    if args.dry_run:
        print(json.dumps({"job": job, "kind": spec["kind"], "out": str(out), "spec": spec,
                          "env_problems_now": T.env_problems(os.environ)}, indent=1))
        return 0
    for d in ("steps", "logs", "checkpoints", "resolved", "work"):
        (out / d).mkdir(parents=True)
    info = {"job": job, "kind": spec["kind"], "arm": spec["arm"], "timed_out": False, "failed": False, "error": None,
            "trainer_pin_ok": False}            # phase 22b: smoke_check.py:529 reads it from steps.json (phase 20c :298/:301)
    try:
        env = T.pinned_env(os.environ, out)
        tree = T.install_tree(out)              # raises unless every reviewed trainer file matches its pinned sha256
        info["trainer_pin_ok"] = True
        view = T.make_gcca_view(gcca, out)
        env.update(TNFT_ROOT=str(tree), GCCA_ROOT=str(view))
        info["env_pin"] = {k: env[k] for k in T.ENV_PIN} | {"ACESTEP_PROJECT_ROOT": env["ACESTEP_PROJECT_ROOT"]}
        if spec["kind"] == "smoke":
            run_smoke(spec, job, out, tree, env, args.deadline, info, t_start)
        elif spec["kind"] in ("t22_a0ref", "t22_screen"):
            KINDS[spec["kind"]](spec, job, out, tree, view, env, args.deadline, info)
        else:
            KINDS[spec["kind"]](spec, job, out, tree, view, env, args.deadline, info, results, ticket["t22"])
    except Timeout as exc:
        info.update(timed_out=True, error=str(exc)[:1000])
    except Exception as exc:  # noqa: BLE001 - recorded; run_job decides from the folder
        info.update(failed=True, error=f"{type(exc).__name__}: {exc}"[:1000])
    info["elapsed_seconds"] = round(time.time() - t_start, 1)
    state = "TIMEOUT" if info["timed_out"] else "FAIL" if info["failed"] else "COMPLETED"
    T.write(out / "launcher_info.json", info)
    claim = {"state": state, "job": job, "kind": spec["kind"], "out_dir": rel.as_posix(),
             "error": info.get("error"), "elapsed_seconds": info["elapsed_seconds"],
             "note": "launcher claims only; run_job's phase-22 acceptance decides PASS / FAIL"}
    if "parity_tolerance" in info:              # phase 22d: count and max of the recorded parity gaps
        claim["parity_tolerance"] = {k: info["parity_tolerance"][k] for k in ("lower", "upper", "count", "max")}
    T.write(args.outcome, claim)
    return TIMEOUT_EXIT if state == "TIMEOUT" else 0 if state == "COMPLETED" else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("ticket", "results", "stage", "outcome"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-slurm", action="store_true", help="run without a Slurm allocation (standalone use)")
    sys.exit(main(parser.parse_args()))
