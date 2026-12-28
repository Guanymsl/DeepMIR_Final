"""One train10.py (mode train) or score_dir.py (mode score) invocation of the phase-22 Track A bundle, in its own
interpreter.  Phase 22 = the phase-20c smoke_step.py (bundle study10s_smoke10_v2) with the M3 reward:
  * the M3 client is built HERE, in the main thread, by t22common.build_m3(): the env pin (TEAM_RM_TRANSPORT=subprocess,
    ROBUST_RM_REPO, TEAM_RM_SERVER_PATH_PREFIX, server python = the M3 venv, no overlay route), the bundle rm/ hashes,
    verify_freeze against rm/FREEZE.json and adapter.info() == FREEZE adapter_info apart from the transport fields
    (microbatch 1, adapter revision 2, preprocessing); the same adapter object is passed to train10.main(argv, adapter)
    or score_dir.main(argv, adapter), so no second, unchecked RM is ever built;
  * mode train additionally requires --rm team and --rm-freeze <bundle>/rm/FREEZE.json in the train10 arguments;
  * the record carries adapter.info() (minus the volatile runtime) and the M3 server's start-up runtime;
  * --resolved-template FILE (screening and formal runs): train10.write_resolved is wrapped IN MEMORY so the resolved
    config is compared with the pre-registered template of this tag (prereg/resolved_templates.json, sha256 in the
    PREREG) BEFORE it is written and before any training; it must be identical apart from reward_adapter.server /
    reward_adapter.transport (runtime fields of the subprocess transport).  train10.py is unchanged.
Everything below is the phase-20c text (snapshot / abort probe / audit hook / tnft import check), unchanged in effect.

  * installs a process-wide audit hook (audit hooks cannot be removed): any open() of a path that contains
    "frozen_candidate_list" raises PermissionError (frozen holdout; train10/train.py never need it); every opened prompt
    manifest (.../data/manifests/prompts/<name>.json) is recorded;
  * refuses unless CUDA device 0 is --device-name (the RTX 5070 Ti of lane 1 or 2);
  * runs train/train10.py main(argv): the reviewed 10-s wrapper, byte-identical to study10s_2026-12-15/train/train10.py,
    which imports the UNMODIFIED scripts/train.py from --tnft-root and checks its source-hash pin (REVIEWED_SOURCES);
  * afterwards checks that tnft was imported from <--tnft-root>/tnft (never from a code snapshot on PYTHONPATH);
  * writes --record: argv, device, wall seconds, torch.cuda.max_memory_allocated / max_memory_reserved of this process
    (GiB), the prompt manifests opened, ok / error.  Numerics are untouched (no determinism flags are set here).
  * --abort-probe (phase 20): before train10.main, train10.load_config is wrapped IN MEMORY so the run config carries
    abort_reference_deviation PROBE_THRESHOLD (0.0) and abort_window_updates PROBE_WINDOW (2); train10.py and train.py
    are unchanged and train.py's own abort rule (train.py:515-522) must fire.  Only for a SMOKE_*_abortprobe tag.
  * --snapshot-at N --snapshot-to PATH (phase 20c; only the uninterrupted run U of a SMOKE_*_resume tag, never with
    --resume / --stop-after / --abort-probe): torch.save is wrapped IN MEMORY.  train.py saves its full state with
    `temp=out/'state.tmp.pt';torch.save(state,temp)` (train.py:485-490); train.py does `import torch` (train.py:15) and
    looks torch.save up at call time, and train10 runs train.py inside this process (train10.py:152-159, 309-314).
    When a save targets <tnft-root>/results/<tag>/state.tmp.pt with a dict whose keys include SNAPSHOT_KEYS and
    `updates == N`, the SAME object is saved once more to PATH (temp file + replace) right after train.py's own save.
    train.py and train10.py are unchanged.  No matching save, or a second one, is a failure.  The record carries the
    snapshot's sha256, keys and update.
  * --ddpo-parity-upper U --ddpo-parity-log PATH (phase 22d; only t22_formal_a1_r2, launch.py passes it from the job
    registry; DESIGN_P22D.md "Deviation"): trainer/tnft/ddpo.py train_group raises when one rollout/recompute parity gap
    exceeds PARITY_LIMIT = 1e-2 (ddpo.py:62,106-107).  train10.import_train is wrapped IN MEMORY: right after train.py is
    loaded and before its main() imports train_group (train.py:407), train_group is re-compiled from the reviewed ddpo.py
    source (sha256 = train10.REVIEWED_SOURCES) with exactly one change, PARITY_RAISE -> PARITY_RECORD: a gap > 1e-2 is
    passed to a recorder that raises the trainer's own message if the gap is not <= U and otherwise appends
    {call, sample, step, gap} to PATH (JSON lines) and to the record.  Gaps <= 1e-2 and NaN gaps take the unchanged path.
    ddpo.py, train.py and train10.py on disk are unchanged (REVIEWED_SOURCES, the fork's source-hash check and the resolved
    template are unaffected); the record (ddpo_parity_tolerance) says the deviation was in force.  U must equal
    t22common.PARITY_UPPER; mode train, A1 (ddpo), --fork-from and --resolved-template only.
usage: python -X utf8 -B step.py --mode train|score --record STEP.json --device-name NAME [--abort-probe]
                                 [--snapshot-at N --snapshot-to PATH] [--ddpo-parity-upper U --ddpo-parity-log PATH]
                                 -- <train10.py | score_dir.py arguments>
Exit 0 only if train10.main / score_dir.main returned normally and every check above held.
"""
import argparse
import hashlib
import importlib
import inspect
import json
import os
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
FROZEN = "frozen_candidate_list"
PROBE_THRESHOLD, PROBE_WINDOW = 0.0, 2
PROMPTS_DIR = "/data/manifests/prompts/"
SNAPSHOT_KEYS = frozenset({"current", "old", "optimizer", "rng", "updates"})   # subset of train.py:486-488 checkpoint()
OPENED = set()
REFUSED = []
# phase 22d: the one in-memory change of tnft/ddpo.py train_group for --ddpo-parity-upper (see the module docstring)
PARITY_SOURCE = "tnft/ddpo.py"
PARITY_LIMIT_REVIEWED = 1e-2
PARITY_RAISE = ('            if gap > PARITY_LIMIT:\n'
                '                raise RuntimeError(f"DDPO rollout/recompute parity failed at step {step}: {gap:.3g}")\n')
PARITY_RECORD = ('            if gap > PARITY_LIMIT:\n'
                 '                _p22d_parity_gap(gap, i, step)\n')


def audit(event, args):
    if event != "open" or not args:
        return
    path = str(args[0])
    if FROZEN in path:
        REFUSED.append(path)
        raise PermissionError(f"{FROZEN} is frozen; the smoke never opens it ({path})")
    norm = path.replace("\\", "/")
    if PROMPTS_DIR in norm:
        OPENED.add(norm.rsplit("/", 1)[-1])


def split_argv(argv):
    if "--" not in argv:
        raise SystemExit("usage: smoke_step.py --record STEP.json --device-name NAME -- <train10.py arguments>")
    i = argv.index("--")
    return argv[:i], argv[i + 1:]


def write(path, value):
    tmp = Path(str(path) + ".next")
    tmp.write_text(json.dumps(value, indent=1, allow_nan=False, default=str), encoding="utf-8")
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def snapshot_problem(own, rest):
    """None if the --snapshot-at / --snapshot-to request is allowed with these train10 arguments, else the reason."""
    if (own.snapshot_at is None) != (own.snapshot_to is None):
        return "--snapshot-at and --snapshot-to go together"
    if own.snapshot_at is None:
        return None
    tag = rest[rest.index("--tag") + 1] if "--tag" in rest[:-1] else ""
    if not (tag.startswith("SMOKE_") and tag.endswith("_resume")):
        return f"--snapshot-at needs a SMOKE_*_resume tag, not {tag!r}"
    if "--resume" in rest or "--stop-after" in rest or own.abort_probe:
        return "--snapshot-at is for the uninterrupted run only (no --resume, --stop-after or --abort-probe)"
    try:
        updates = int(rest[rest.index("--updates") + 1])
    except (ValueError, IndexError):
        return "--snapshot-at needs an explicit --updates"
    if not 1 <= own.snapshot_at < updates:
        return "--snapshot-at must lie strictly inside the run (1 <= N < --updates)"
    if Path(own.snapshot_to).exists() or Path(str(own.snapshot_to) + ".tmp").exists():
        return f"{own.snapshot_to} exists already"
    return None


def install_snapshot(torch_mod, at, to, run_dir, rec):
    """Wrap torch_mod.save in memory (see the module docstring); rec['snapshot'] records what happened."""
    original = torch_mod.save
    to, target = Path(to), Path(os.path.realpath(Path(run_dir) / "state.tmp.pt"))
    rec["snapshot"] = {"at": at, "to": str(to), "source": str(target), "taken": False, "sha256": None, "keys": None,
                       "updates": None}

    def save(obj, f, *args, **kwargs):
        result = original(obj, f, *args, **kwargs)
        if isinstance(f, (str, os.PathLike)) and Path(os.path.realpath(f)) == target and isinstance(obj, dict) and \
                SNAPSHOT_KEYS <= set(obj) and obj.get("updates") == at:
            if rec["snapshot"]["taken"]:
                raise RuntimeError(f"a second full state save at update {at}; the snapshot must be unique")
            tmp = Path(str(to) + ".tmp")
            original(obj, tmp, *args, **kwargs)
            tmp.replace(to)
            rec["snapshot"].update(taken=True, keys=sorted(obj), updates=obj["updates"])
        return result

    save.__wrapped__ = original
    torch_mod.save = save
    return save


def template_problem(cfg, template):
    """None if the resolved config equals the template apart from reward_adapter.server / .transport, else the reason."""
    import t22common
    got = json.loads(json.dumps(cfg, sort_keys=True, default=str))
    ra = got.get("reward_adapter")
    if not isinstance(ra, dict) or not isinstance(template, dict):
        return "resolved config or template malformed"
    got["reward_adapter"] = {k: v for k, v in ra.items() if k not in t22common.RUNTIME_INFO_KEYS + t22common.SITE_INFO_KEYS}
    template = dict(template, reward_adapter={k: v for k, v in template["reward_adapter"].items()
                                              if k not in t22common.SITE_INFO_KEYS})
    bad = sorted(k for k in set(got) | set(template) if got.get(k) != template.get(k))
    return f"resolved config differs from the pre-registered template in {bad}" if bad else None


def install_template_check(train10, path, tag, rec):
    templates = json.loads(Path(path).read_text(encoding="utf-8"))["templates"]
    if tag not in templates:
        raise RuntimeError(f"no pre-registered resolved-config template for tag {tag!r}")
    original = train10.write_resolved

    def checked(cfg, out_path, resume):
        problem = template_problem(cfg, templates[tag])
        rec["resolved_template"] = {"tag": tag, "file_sha256": sha(path), "match": problem is None, "problem": problem}
        if problem:
            raise RuntimeError(problem)
        return original(cfg, out_path, resume)

    train10.write_resolved = checked


def parity_problem(a, rest, upper_allowed):
    """None if --ddpo-parity-upper / --ddpo-parity-log are absent, or allowed with these train10 arguments, else the reason."""
    if a.ddpo_parity_upper is None and a.ddpo_parity_log is None:
        return None
    if a.ddpo_parity_upper is None or a.ddpo_parity_log is None:
        return "--ddpo-parity-upper and --ddpo-parity-log go together"
    if a.mode != "train" or a.abort_probe or a.snapshot_at is not None or a.resolved_template is None:
        return "--ddpo-parity-upper is for mode train with --resolved-template, without --abort-probe / --snapshot-at"
    if a.ddpo_parity_upper != upper_allowed:
        return f"--ddpo-parity-upper must be {upper_allowed!r}"
    if "--arm" not in rest[:-1] or rest[rest.index("--arm") + 1] != "A1" or "--fork-from" not in rest[:-1]:
        return "--ddpo-parity-upper is for the A1 (ddpo) formal fork only"
    if a.ddpo_parity_log.exists():
        return f"{a.ddpo_parity_log} exists"
    return None


def install_parity_tolerance(train10, tnft_root, upper, log_path, rec):
    """Wrap train10.import_train IN MEMORY so that tnft.ddpo.train_group records parity gaps in (1e-2, upper] instead of
    raising; every other line of train_group, ddpo.py, train.py and train10.py is unchanged."""
    path = (tnft_root / PARITY_SOURCE).resolve()
    reviewed = train10.REVIEWED_SOURCES[PARITY_SOURCE]
    if sha(path) != reviewed:
        raise RuntimeError(f"{path} is not the reviewed {PARITY_SOURCE}; parity tolerance refused")
    tol = {"upper": upper, "lower": None, "ddpo_sha256": reviewed, "patched_train_group_sha256": None,
           "installed": False, "calls": 0, "tolerated": [], "log": str(log_path)}
    rec["ddpo_parity_tolerance"] = tol
    original = train10.import_train

    def recorder(gap, i, step):
        if not gap <= upper:                     # the trainer's own failure, message unchanged (ddpo.py:107)
            raise RuntimeError(f"DDPO rollout/recompute parity failed at step {step}: {gap:.3g}")
        entry = {"call": tol["calls"], "sample": int(i), "step": int(step), "gap": float(gap)}
        tol["tolerated"].append(entry)
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")
        print(f"[phase 22d] DDPO parity gap {gap:.4g} recorded (train_group call {entry['call']}, sample {i}, step {step}; "
              f"within ({PARITY_LIMIT_REVIEWED}, {upper}])", file=sys.stderr, flush=True)

    def patched_import(root):
        mod = original(root)
        ddpo = importlib.import_module("tnft.ddpo")        # the module train.py's main() takes train_group from
        if Path(ddpo.__file__).resolve() != path or sha(path) != reviewed:
            raise RuntimeError(f"tnft.ddpo imported from {ddpo.__file__}, not the reviewed {path}")
        ns = vars(ddpo)
        if ns.get("PARITY_LIMIT") != PARITY_LIMIT_REVIEWED or "_p22d_parity_gap" in ns:
            raise RuntimeError("tnft.ddpo.PARITY_LIMIT is not 1e-2, or the module is already patched")
        lines, first = inspect.getsourcelines(ns["train_group"])
        src = "".join(lines)
        if src not in path.read_text(encoding="utf-8") or src.count(PARITY_RAISE) != 1 or \
                not src.startswith("def train_group("):
            raise RuntimeError("train_group source is not the reviewed one with exactly one parity raise")
        new_src = src.replace(PARITY_RAISE, PARITY_RECORD)
        code = compile("\n" * (first - 1) + new_src, str(path), "exec")    # same file name and line numbers
        ns["_p22d_parity_gap"] = recorder
        exec(code, ns)                           # rebinds tnft.ddpo.train_group; globals = the module's own
        patched = ns["train_group"]

        def train_group(*args, **kwargs):
            tol["calls"] += 1                    # one call per DDPO update (train.py:681)
            return patched(*args, **kwargs)

        train_group.__doc__ = patched.__doc__
        ns["train_group"] = train_group
        tol.update(lower=ns["PARITY_LIMIT"], installed=True,
                   patched_train_group_sha256=hashlib.sha256(new_src.encode()).hexdigest())
        return mod

    train10.import_train = patched_import
    return tol


def main(argv=None):
    own, rest = split_argv(list(sys.argv[1:] if argv is None else argv))
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("train", "score"), required=True)
    ap.add_argument("--record", type=Path, required=True)
    ap.add_argument("--device-name", required=True)
    ap.add_argument("--abort-probe", action="store_true")
    ap.add_argument("--snapshot-at", type=int)
    ap.add_argument("--snapshot-to", type=Path)
    ap.add_argument("--resolved-template", type=Path)
    ap.add_argument("--ddpo-parity-upper", type=float)
    ap.add_argument("--ddpo-parity-log", type=Path)
    a = ap.parse_args(own)
    sys.addaudithook(audit)
    rec = {"argv": rest, "ok": False, "error": None, "device": None, "wall_seconds": None,
           "max_memory_allocated_gib": None, "max_memory_reserved_gib": None, "prompt_manifests_opened": [],
           "frozen_candidate_list_refused": []}
    t0 = time.time()
    torch = None
    try:
        problem = snapshot_problem(a, rest)
        if problem:
            raise RuntimeError(problem)
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available")
        rec["device"] = torch.cuda.get_device_name(0)
        if rec["device"] != a.device_name:
            raise RuntimeError(f"device {rec['device']!r} is not {a.device_name!r}")
        sys.path.insert(0, str(HERE))
        import t22common
        problem = parity_problem(a, rest, t22common.PARITY_UPPER)
        if problem:
            raise RuntimeError(problem)
        if a.mode == "score":
            if a.abort_probe or a.snapshot_at is not None:
                raise RuntimeError("--abort-probe / --snapshot-at are for mode train")
            adapter = t22common.build_m3()
            rec["adapter_info"] = adapter.info()
            rec["m3_server_runtime"] = getattr(adapter, "server_runtime", None)
            sys.path.insert(0, str(t22common.ROOT / "train"))
            import score_dir
            if Path(score_dir.__file__).resolve().parent != t22common.ROOT / "train":
                raise RuntimeError(f"score_dir imported from {score_dir.__file__}")
            res = score_dir.main(rest, adapter=adapter)
            rec["scored"] = res.get("n")
            rec["ok"] = True
            return 0
        need = {"--rm": "team", "--rm-freeze": str(t22common.freeze_path())}
        if any(k not in rest[:-1] or rest[rest.index(k) + 1] != v for k, v in need.items()) or "--smoke" in rest:
            raise RuntimeError(f"train10 arguments must carry {need} and no --smoke")
        tnft_root = Path(rest[rest.index("--tnft-root") + 1]).resolve()
        adapter = t22common.build_m3()
        rec["adapter_info"] = adapter.info()
        rec["m3_server_runtime"] = getattr(adapter, "server_runtime", None)
        sys.path.insert(0, str(t22common.ROOT / "train"))
        import train10
        if Path(train10.__file__).resolve().parent != t22common.ROOT / "train":
            raise RuntimeError(f"train10 imported from {train10.__file__}")
        if a.abort_probe:
            tag = rest[rest.index("--tag") + 1]
            if not (tag.startswith("SMOKE_") and tag.endswith("_abortprobe")):
                raise RuntimeError(f"--abort-probe needs a SMOKE_*_abortprobe tag, not {tag!r}")
            original = train10.load_config
            train10.load_config = lambda arm: dict(original(arm), abort_reference_deviation=PROBE_THRESHOLD,
                                                   abort_window_updates=PROBE_WINDOW)
            rec["abort_probe"] = {"threshold": PROBE_THRESHOLD, "window_updates": PROBE_WINDOW}
        if a.snapshot_at is not None:
            install_snapshot(torch, a.snapshot_at, a.snapshot_to,
                             tnft_root / "results" / rest[rest.index("--tag") + 1], rec)
        if a.resolved_template is not None:
            install_template_check(train10, a.resolved_template, rest[rest.index("--tag") + 1], rec)
        tol = None
        if a.ddpo_parity_upper is not None:
            tol = install_parity_tolerance(train10, tnft_root, a.ddpo_parity_upper, a.ddpo_parity_log, rec)
        train10.main(rest, adapter=adapter)
        if tol is not None and (not tol["installed"] or tol["calls"] < 1):
            raise RuntimeError("the parity tolerance was never installed or train_group never ran")
        mod = sys.modules.get("tnft")
        if mod is None or Path(mod.__file__).resolve().parent != tnft_root / "tnft":
            raise RuntimeError(f"tnft imported from {getattr(mod, '__file__', None)}, not {tnft_root / 'tnft'}")
        if a.snapshot_at is not None:
            if not rec["snapshot"]["taken"] or not a.snapshot_to.is_file():
                raise RuntimeError(f"train.py never saved its full state at update {a.snapshot_at}; no snapshot")
            rec["snapshot"]["sha256"] = sha(a.snapshot_to)
        rec["ok"] = True
    except BaseException as exc:  # noqa: BLE001 - SystemExit from train10's refusals is a failure too
        rec["error"] = f"{type(exc).__name__}: {exc}"[:2000]
        rec["traceback"] = traceback.format_exc()[-6000:]
    finally:
        rec["wall_seconds"] = round(time.time() - t0, 2)
        if torch is not None and torch.cuda.is_available() and torch.cuda.is_initialized():
            rec["max_memory_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
            rec["max_memory_reserved_gib"] = torch.cuda.max_memory_reserved() / 2**30
        rec["prompt_manifests_opened"] = sorted(OPENED)
        rec["frozen_candidate_list_refused"] = list(REFUSED)
        write(a.record, rec)
    if not rec["ok"]:
        print(rec["error"], file=sys.stderr)
    return 0 if rec["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
