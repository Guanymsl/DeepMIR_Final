#!/usr/bin/env python3
"""Standalone entry points of the 10-s Track A study: the Phase 22 job logic without the remote job controller.

The controller (tickets, Slurm allocations, acceptance records) is NOT needed.  Every sub-command below writes the same
ticket the controller used to write (job name, seed 42, kind, resolved checkpoint / parent run), then runs the same launcher
code (`launch.py`, `bon_launch.py`) in this process with plain command-line arguments.  Output layout (fixed by the job
code, relative to --results / $T22_RESULTS):

    study10s/A0_dev_panel_instr/A0/                   A0 panel, k = 0..15           (command a0-panel)
    study10s/smoke/<job>/                             M3 smoke                      (smoke)
    study10s/track_a/<job>/                           every other job               (a0-screen, screen, panel, eval, formal)
    study10s/track_a/t22_selection/<ARM>.json         learning-rate selection       (select-lr)
    study10s/track_a_bon/<job>/                       Best-of-N extension           (bon-gen, bon-score)
    study10s/standalone/<tag>/                        free-form training            (train)

Environment (see STANDALONE.md and env/README.md; no value is read from a file in this repository):
    GCCA_ROOT                 checkout of the GCCA project (prompt manifests, ACE-Step interface, rm head)
    ROBUST_RM_REPO            checkout of the official Robust_RM repo at the pinned commit
    TEAM_RM_SERVER_PYTHON     python of the M3 venv
    T22_ACESTEP_PYTHON        python of the ACE-Step venv (evaluation: Audiobox, MuQ)
    T22_AUDIOBOX_DIR, T22_MUQ_VENDOR, T22_MUQ_CACHE, T22_CLAP_CKPT   evaluator weights (env/README.md)
    T22_RESULTS               results root (or --results)
    T22_DEVICE_NAME           CUDA device name required by every GPU step (default "NVIDIA GeForce RTX 5070 Ti")
    T22_BON_DEVICE_NAME       device name of the Best-of-N k = 16..31 extension (default "NVIDIA GeForce RTX 5090")
    T22_TRAINER_SRC           trainer sources (default: temporal_nft/ of this repository)

usage: python pipeline/standalone.py [--results DIR] [--hours H] <command> ...      (python pipeline/standalone.py -h)
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import t22common as T  # noqa: E402

ARMS = tuple(T.ARMS)                                  # A3 (Standard NFT), A1 (Standard DDPO)
BON_TAGS = ("a0", "a3_u160", "a1_u160", "a1_u640")
UPDATE_CHOICES = (T.SCREEN_UPDATES, T.FORMAL_UPDATES)


class Refuse(Exception):
    """A precondition of the pre-registered protocol does not hold; nothing was started."""


# ------------------------------------------------------------------------------------------------ helpers
def results_root(a):
    root = a.results or os.environ.get("T22_RESULTS")
    if not root:
        raise Refuse("give --results DIR or set T22_RESULTS")
    return Path(root).resolve()


def deadline(a):
    return time.time() + 3600.0 * a.hours


def job_dir(results, job):
    return results / T.TRACK_REL / job


def make_ticket(job, extra=None):
    spec = T.JOBS[job]
    ticket = {"job": job, "seed": T.SEED, "lane": spec["lane"], "kind": spec["kind"], "resume_of": None}
    if extra:
        ticket.update(extra)
    return ticket


def run_launcher(module, ticket, results, a, name=None):
    """Write the ticket under results/study10s/_tickets and run module.main() with plain arguments (no Slurm)."""
    results.mkdir(parents=True, exist_ok=True)
    tdir = results / "study10s" / "_tickets"
    tdir.mkdir(parents=True, exist_ok=True)
    stem = name or ticket["job"]
    tpath, opath = tdir / f"{stem}.ticket.json", tdir / f"{stem}.outcome.json"
    if opath.exists():
        raise Refuse(f"{opath} exists: this job was run before; its output folder needs review (move it away to retry)")
    tpath.write_text(json.dumps(ticket, indent=1), encoding="utf-8")
    ns = SimpleNamespace(ticket=tpath, results=results, stage=tdir, outcome=opath, deadline=deadline(a),
                         dry_run=a.dry_run, no_slurm=True)
    rc = module.main(ns)
    if opath.is_file():
        print(json.dumps(json.loads(opath.read_text(encoding="utf-8")), indent=1))
    return rc


def launch_mod():
    import launch
    return launch


def bon_mod():
    import bon_launch
    return bon_launch


def launcher_info(results, job):
    p = job_dir(results, job) / "launcher_info.json"
    if not p.is_file():
        raise Refuse(f"{job} has not been run (no {p.relative_to(results)})")
    info = T.read(p)
    if info.get("failed") or info.get("timed_out") or info.get("error"):
        raise Refuse(f"{job} did not complete: {info.get('error')}")
    return info


def rel_to_results(results, path):
    return Path(path).resolve().relative_to(results.resolve()).as_posix()


def selected_lr(results, arm, lr=None):
    if lr:
        if lr not in T.ARMS[arm]["grid"]:
            raise Refuse(f"lr {lr} is outside the pre-registered grid {T.ARMS[arm]['grid']}")
        return lr
    p = results / T.TRACK_REL / "t22_selection" / f"{arm}.json"
    if not p.is_file():
        raise Refuse(f"no selection for {arm}: run select-lr first (or pass --lr)")
    sel = T.read(p).get("selected")
    if not sel:
        raise Refuse(f"selection of {arm} is null: {T.read(p).get('reason')}")
    return sel


def checkpoint_of(results, arm, update, lr=None, retry=False):
    """(relative path, sha256) of the checkpoint a panel / eval job of this arm and update reads."""
    if update == T.SCREEN_UPDATES:
        sel = selected_lr(results, arm, lr)
        job = f"t22_screen_{arm.lower()}_{T.lr_code(sel)}"
    else:
        job = formal_job(arm, retry)
    info = launcher_info(results, job)
    rel = f"{(T.TRACK_REL / job).as_posix()}/{info['checkpoint']}"
    path = results / rel
    if not path.is_file():
        raise Refuse(f"checkpoint {rel} is missing")
    return rel, T.sha(path), bool(info.get("aborted"))


def formal_job(arm, retry=False):
    job = f"t22_formal_{arm.lower()}" + ("_r2" if retry else "")
    if job not in T.JOBS:
        raise Refuse(f"no registered job {job} (--retry exists only for A1: DDPO parity-tolerant retry)")
    return job


def eval_flags(results, arm, update, job=None):
    job = job or f"t22_eval_{arm.lower()}_u{update}"
    p = job_dir(results, job) / "eval_report.json"
    if not p.is_file():
        raise Refuse(f"{job} has no eval_report.json: run eval first")
    return T.read(p)["flags"]


# ------------------------------------------------------------------------------------------------ commands
def cmd_doctor(a):
    """Static checks only (no GPU, no model load)."""
    problems = T.env_problems({**os.environ, **T.ENV_PIN}) + T.rm_problems()   # the child processes get ENV_PIN (subprocess transport) from pinned_env
    for need in ("GCCA_ROOT",):
        if not os.environ.get(need):
            problems.append(f"{need} is not set")
    gcca = os.environ.get("GCCA_ROOT")
    if gcca:
        for f in ("data/manifests/prompts/policy_train.json", "data/manifests/prompts/gradient_eval.json"):
            if not (Path(gcca) / f).is_file():
                problems.append(f"GCCA_ROOT lacks {f}")
    for f in sorted(T.pins()[0]) + ["configs/standard_nft.json", "VERSION.json"]:
        if not (T.TRAINER_SRC / f).is_file():
            problems.append(f"trainer source {f} missing under {T.TRAINER_SRC}")
    try:
        if not problems:
            T.install_tree(Path(a.scratch or os.environ.get("TMPDIR", ".")) / "_t22_doctor_tree")
    except ValueError as exc:
        problems.append(str(exc))
    for v in ("T22_ACESTEP_PYTHON", "T22_AUDIOBOX_DIR", "T22_MUQ_VENDOR", "T22_MUQ_CACHE"):
        if not os.environ.get(v):
            problems.append(f"{v} is not set (only needed by the eval / bon-score commands)")
    print(json.dumps({"ok": not problems, "problems": problems, "device_required": T.DEVICE,
                      "trainer_src": T.TRAINER_SRC.name}, indent=1))
    return 0 if not problems else 1


def cmd_smoke(a):
    job = f"t22_m3smoke_{a.arm.lower()}" + ("_r2" if a.retry else "")
    return run_launcher(launch_mod(), make_ticket(job), results_root(a), a)


def cmd_a0_screen(a):
    return run_launcher(launch_mod(), make_ticket("t22_a0_screenref"), results_root(a), a)


def cmd_screen(a):
    if a.lr not in T.ARMS[a.arm]["grid"]:
        raise Refuse(f"lr {a.lr} is outside the pre-registered grid {T.ARMS[a.arm]['grid']} (the grid is never extended)")
    job = f"t22_screen_{a.arm.lower()}_{T.lr_code(a.lr)}"
    return run_launcher(launch_mod(), make_ticket(job), results_root(a), a)


def cmd_select_lr(a):
    import select_lr
    results = results_root(a)
    out = results / T.TRACK_REL / "t22_selection" / f"{a.arm}.json"
    if out.exists():
        raise Refuse(f"{out.relative_to(results)} exists (written once, never replaced)")
    result = select_lr.select(a.arm, None, results)
    text = json.dumps(result, sort_keys=True, allow_nan=False, indent=1)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if result.get("selected") else 3


def cmd_panel(a):
    results = results_root(a)
    job = f"t22_panel_{a.arm.lower()}_u{a.update}"
    rel, sha, aborted = checkpoint_of(results, a.arm, a.update, a.lr, a.retry)
    if a.update == T.FORMAL_UPDATES and aborted:
        raise Refuse("the formal run was aborted; no u640 panel")
    return run_launcher(launch_mod(), make_ticket(job, {"t22": {"checkpoint": rel, "checkpoint_sha256": sha}}), results, a)


def cmd_eval(a):
    results = results_root(a)
    job = f"t22_eval_{a.arm.lower()}_u{a.update}" + ("_r2" if a.retry_eval and (a.arm, a.update) == ("A3", 160) else "")
    if job not in T.JOBS:
        raise Refuse(f"no registered eval job {job}")
    rel, sha, aborted = checkpoint_of(results, a.arm, a.update, a.lr, a.retry)
    panel = f"{(T.TRACK_REL / f't22_panel_{a.arm.lower()}_u{a.update}').as_posix()}/gen/{a.arm}"
    t22 = {"checkpoint": rel, "checkpoint_sha256": sha, "panel_out": panel, "abort_fired": aborted}
    return run_launcher(launch_mod(), make_ticket(job, {"t22": t22}), results, a)


def cmd_formal(a):
    results = results_root(a)
    lr = selected_lr(results, a.arm, a.lr)
    if not a.ignore_degenerate:
        if eval_flags(results, a.arm, T.SCREEN_UPDATES).get("DEGENERATE"):
            raise Refuse(f"Arm {a.arm} stopped: u160 checkpoint DEGENERATE (pre-registered: no formal run); "
                         "--ignore-degenerate overrides this and must be reported")
    job = formal_job(a.arm, a.retry)
    parent = f"t22_screen_{a.arm.lower()}_{T.lr_code(lr)}"
    state = results / T.TRACK_REL / parent / "tree" / "results" / T.screen_tag(a.arm, lr) / "state.pt"
    if not state.is_file():
        raise Refuse(f"parent screening state {state.relative_to(results)} is missing")
    t22 = {"lr": lr, "parent_job": parent, "parent_state_sha256": T.sha(state)}
    return run_launcher(launch_mod(), make_ticket(job, {"t22": t22}), results, a)


def bon_ticket(results, tag, kind):
    arm, update = bon_mod().D.ARMS[tag]
    D = bon_mod().D
    job = f"{kind}_{tag}"
    spec = D.JOBS[job]
    t = {"arm": spec["arm"], "update": spec["update"], "base_dirs": D.base_dirs(spec), "checkpoint": None,
         "checkpoint_sha256": None}
    if arm != "A0":
        rel, sha, _ = checkpoint_of(results, arm, update, None, retry=False)
        t.update(checkpoint=rel, checkpoint_sha256=sha)
    if kind == "t22bon_score":
        t.update(gen_job=f"t22bon_gen_{tag}", gen_out=D.gen_out(tag))
    return job, {"job": job, "seed": D.SEED, "lane": D.LANE, "kind": kind, "resume_of": None, "t22bon": t}


def cmd_bon(a, kind):
    results = results_root(a)
    job, ticket = bon_ticket(results, a.tag, kind)
    return run_launcher(bon_mod(), ticket, results, a)


def cmd_bon_analyze(a):
    cmd = [sys.executable, "-B", str(HERE / "analysis" / "bon32.py"), "--out", str(a.out), "--B", str(a.B)]
    results = results_root(a)
    for tag in a.tags:
        cmd += ["--scores", f"{tag}={results / 'study10s' / 'track_a_bon' / f't22bon_score_{tag}' / 'bon_scores.json'}"]
    return subprocess.run(cmd).returncode


def child_env(work, tree=None):
    env = T.pinned_env(os.environ, work)
    gcca = Path(os.environ["GCCA_ROOT"]).resolve()
    tree = tree or T.install_tree(work)
    env.update(TNFT_ROOT=str(tree), GCCA_ROOT=str(T.make_gcca_view(gcca, work)))
    return env, tree


def cmd_gen(a):
    """code/gen10.py from a checkpoint (or the untrained base for A0); dev-panel / screening / Best-of-N generation."""
    results = results_root(a)
    out = Path(a.out) if a.out else results / "study10s" / a.name
    if "study10s" not in out.resolve().parts:
        raise Refuse("gen10 refuses an output folder outside a study10s directory")
    work = results / "study10s" / "_work" / (a.name or "gen")
    work.mkdir(parents=True, exist_ok=True)
    (work / "work").mkdir(exist_ok=True)
    env, _ = child_env(work / f"run_{int(time.time())}")
    cmd = [sys.executable, "-X", "utf8", "-B", str(T.ROOT / "code" / "gen10.py"), "--arm", a.arm, "--split", a.split,
           "--k", str(a.k), "--k-start", str(a.k_start), "--out", str(out), "--require-gpu", T.DEVICE]
    if a.state:
        cmd += ["--state", str(a.state)]
    if a.repro:
        cmd += ["--repro", str(a.repro)]
    if a.max_prompts:
        cmd += ["--max-prompts", str(a.max_prompts)]
    return subprocess.run(cmd, cwd=work / "work", env=env).returncode


def cmd_a0_panel(a):
    a.arm, a.state, a.split, a.k, a.k_start, a.repro, a.max_prompts = "A0", "", "dev_panel_instr", T.PANEL_K, 0, 0, 0
    a.name = "A0_dev_panel_instr"
    a.out = None
    return cmd_gen(a)


def cmd_score(a):
    """M3 scores of a folder of generated clips through the pinned subprocess transport (step.py --mode score)."""
    results = results_root(a)
    work = results / "study10s" / "_work" / f"score_{int(time.time())}"
    (work / "work").mkdir(parents=True)
    (work / "steps").mkdir()
    env, _ = child_env(work)
    sys.path.insert(0, str(T.ROOT / "code"))
    import splits10
    rows = splits10.build(os.environ["GCCA_ROOT"], verify=True)[a.split]
    caps = work / "captions.json"
    T.write(caps, {p["example_id"]: p["caption"] for p in rows})
    cmd = [sys.executable, "-X", "utf8", "-B", str(HERE / "step.py"), "--mode", "score", "--record", str(work / "steps" / "score.json"),
           "--device-name", T.DEVICE, "--", "--dir", str(a.dir), "--rm", "team", "--out", str(a.out), "--captions", str(caps),
           "--rm-freeze", str(T.freeze_path()), "--expect-split", {"dev_screen_instr": "dev_screen_instr_v2"}.get(a.split, a.split)]
    return subprocess.run(cmd, cwd=work / "work", env=env).returncode


def cmd_train(a):
    """train10.py (A3 / A1, M3 reward) in a persistent folder so that --resume works: study10s/standalone/<tag>/."""
    results = results_root(a)
    work = results / "study10s" / "standalone" / a.tag
    work.mkdir(parents=True, exist_ok=True)
    tree = work / "tree"
    if not tree.exists():
        T.install_tree(work)
    elif not a.resume and (tree / "results" / a.tag).exists():
        raise Refuse(f"{tree / 'results' / a.tag} exists: pass --resume to continue it, or choose a new --tag")
    if a.fork_from:   # the parent is the tag of an earlier `train` run: link its run folder into this tree (read-only use)
        parent = results / "study10s" / "standalone" / a.fork_from / "tree" / "results" / a.fork_from
        if not (parent / "state.pt").is_file():
            raise Refuse(f"--fork-from {a.fork_from}: no completed run with a state.pt at {parent}")
        link = tree / "results" / a.fork_from
        if not link.exists():
            link.parent.mkdir(parents=True, exist_ok=True)
            link.symlink_to(parent, target_is_directory=True)
    env, _ = child_env(work, tree)
    for d in ("steps", "logs", "resolved", "work"):
        (work / d).mkdir(exist_ok=True)
    args = ["--arm", a.arm, "--lr", a.lr, "--rm", "team", "--rm-freeze", str(T.freeze_path()), "--seed", str(T.SEED),
            "--updates", str(a.updates), "--tag", a.tag, "--tnft-root", str(tree), "--resolved-dir", str(work / "resolved"),
            "--deadline-epoch", str(deadline(a))]
    if a.milestones:
        args += ["--milestones", *map(str, a.milestones)]
    if a.resume:
        args += ["--resume"]
    if a.fork_from:
        args += ["--fork-from", a.fork_from]
    extra = []
    if a.check_template:
        extra += ["--resolved-template", str(HERE / "pins" / "resolved_templates.public.json")]
    rec = work / "steps" / f"train_{int(time.time())}.json"
    cmd = [sys.executable, "-X", "utf8", "-B", str(HERE / "step.py"), "--mode", "train", "--record", str(rec),
           "--device-name", T.DEVICE, *extra, "--", *args]
    if a.dry_run:
        print(json.dumps({"cmd": cmd, "cwd": str(work / "work")}, indent=1))
        return 0
    return subprocess.run(cmd, cwd=work / "work", env=env).returncode


def cmd_plan(a):
    arm = a.arm.lower()
    lines = ["doctor", "a0-panel", "a0-screen", f"smoke --arm {a.arm}"]
    lines += [f"screen --arm {a.arm} --lr {lr}" for lr in T.ARMS[a.arm]["grid"]]
    lines += [f"select-lr --arm {a.arm}", f"panel --arm {a.arm} --update 160", f"eval --arm {a.arm} --update 160",
              f"formal --arm {a.arm}", f"panel --arm {a.arm} --update 640", f"eval --arm {a.arm} --update 640",
              f"bon-gen --tag a0 | {arm}_u160" + (f" | {arm}_u640" if a.arm == "A1" else ""), "bon-score --tag (same)", "bon-analyze"]
    print("\n".join(f"python pipeline/standalone.py --results $T22_RESULTS {x}" for x in lines))
    return 0


# ------------------------------------------------------------------------------------------------ CLI
def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, help="results root (default $T22_RESULTS)")
    p.add_argument("--hours", type=float, default=48.0, help="wall-clock budget of the launched job (deadline = now + hours)")
    p.add_argument("--dry-run", action="store_true", help="check the ticket and environment, start nothing")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add(name, fn, help_, arm=False, update=False):
        s = sub.add_parser(name, help=help_)
        s.set_defaults(fn=fn)
        if arm:
            s.add_argument("--arm", choices=ARMS, required=True, help="A3 = Standard NFT, A1 = Standard DDPO")
        if update:
            s.add_argument("--update", type=int, choices=UPDATE_CHOICES, required=True, help="160 = screen run, 640 = formal run")
        return s

    s = add("doctor", cmd_doctor, "static environment / pin check")
    s.add_argument("--scratch", help="folder for the throw-away trainer-tree check")
    add("plan", cmd_plan, "print the command sequence of one arm", arm=True)
    add("a0-panel", cmd_a0_panel, "A0 (untrained base) dev_panel_instr, k = 0..15 -> study10s/A0_dev_panel_instr/A0")
    s = add("smoke", cmd_smoke, "M3 smoke: forward determinism, resume parity, rewind, abort probe", arm=True)
    s.add_argument("--retry", action="store_true", help="fresh output folder (the registered _r2 job)")
    add("a0-screen", cmd_a0_screen, "A0 k = 0 on dev_screen_instr + M3 scores (reference of the lr screen)")
    s = add("screen", cmd_screen, "160-update lr screening run + k = 0 on dev_screen_instr + M3 scores", arm=True)
    s.add_argument("--lr", required=True, help="grid value, e.g. 1e-4")
    add("select-lr", cmd_select_lr, "deterministic lr selection from the three finished screens", arm=True)
    for name, fn in (("panel", cmd_panel), ("eval", cmd_eval)):
        s = add(name, fn, "dev_panel_instr k = 0..15 from the checkpoint" if name == "panel" else
                "full objective eval of the panel (M3, CLAP, Audiobox, MuQ, spectral) + flags vs A0", arm=True, update=True)
        s.add_argument("--lr", help="override the selected lr (default: select-lr result)")
        s.add_argument("--retry", action="store_true", help="read the retry formal run (A1 parity-tolerant)")
    s = sub.choices["eval"]
    s.add_argument("--retry-eval", action="store_true", help="fresh output folder for the A3 u160 eval (registered _r2 job)")
    s = add("formal", cmd_formal, "exact fork of the selected screen run to 640 updates", arm=True)
    s.add_argument("--lr")
    s.add_argument("--retry", action="store_true", help="A1 only: parity-tolerant retry (gaps in (1e-2, 5e-2] recorded, above raises)")
    s.add_argument("--ignore-degenerate", action="store_true", help="run even if the u160 eval is DEGENERATE (must be reported)")
    for name, kind in (("bon-gen", "t22bon_gen"), ("bon-score", "t22bon_score")):
        s = add(name, (lambda k: lambda a: cmd_bon(a, k))(kind),
                "Best-of-N k = 16..31 generation" if name == "bon-gen" else "score all 32 candidates of a pool")
        s.add_argument("--tag", choices=BON_TAGS, required=True)
    s = add("bon-analyze", cmd_bon_analyze, "exact Best-of-N analysis (CPU) of the scored pools")
    s.add_argument("--tags", nargs="+", choices=BON_TAGS, default=list(BON_TAGS))
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--B", type=int, default=10000)
    s = add("gen", cmd_gen, "gen10.py: generate clips from a checkpoint (dev-panel generation etc.)")
    s.add_argument("--arm", required=True, help="label written into the rows, e.g. A3, A1, A0")
    s.add_argument("--state", default="", help="state.pt or milestones/update_NNNN.pt (omit for A0)")
    s.add_argument("--split", required=True, choices=("dev_panel_instr", "dev_screen_instr"))
    s.add_argument("--k", type=int, default=T.PANEL_K)
    s.add_argument("--k-start", type=int, default=0)
    s.add_argument("--max-prompts", type=int, default=0)
    s.add_argument("--repro", type=int, default=0)
    s.add_argument("--name", default="gen", help="folder name under study10s/ when --out is not given")
    s.add_argument("--out", help="output folder; its path must contain a 'study10s' directory")
    s = add("score", cmd_score, "M3 scores of a clip folder (subprocess transport, FREEZE-verified)")
    s.add_argument("--dir", type=Path, required=True)
    s.add_argument("--split", required=True, choices=("dev_panel_instr", "dev_screen_instr"))
    s.add_argument("--out", type=Path, required=True)
    s = add("train", cmd_train, "free-form A3 / A1 training with resume / fork (study10s/standalone/<tag>/)", arm=True)
    s.add_argument("--lr", required=True)
    s.add_argument("--updates", type=int, required=True)
    s.add_argument("--tag", required=True)
    s.add_argument("--milestones", type=int, nargs="*", default=[])
    s.add_argument("--resume", action="store_true", help="continue <tag> from its state.pt (same --tag, same folder)")
    s.add_argument("--fork-from", help="tag of a finished run in the same tree to extend (exact extension)")
    s.add_argument("--check-template", action="store_true", help="compare the resolved config with pins/resolved_templates.public.json")
    return p


def main(argv=None):
    a = parser().parse_args(argv)
    try:
        return a.fn(a)
    except Refuse as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
