"""Expr4 single entry point (SPEC section 7).

  python3 run.py                                         full chain (prepare ... plot; human_eval only on request)
  python3 run.py --stage prepare
  python3 run.py --stage smoke --part gen                5090: generation + M3 + eval pipeline on 2 prompts
  python3 run.py --stage smoke --part train              5070 Ti: both trainers 3 rounds, resume, frozen weights, peaks
  python3 run.py --stage train --method ddpo | diffusion_nft
  python3 run.py --stage inference [--model baseline | ddpo | diffusion_nft]   (no --model: all three in turn)
  python3 run.py --stage eval [--part refcache]
  python3 run.py --stage blind_test | plot | human_eval

The data root is --root or $EXPR4_ROOT. Each stage runs under the interpreter named by the env var of its
environment (configs/expr4.yaml envs: EXPR4_PY_TRAIN, EXPR4_PY_DATA, EXPR4_PY_EVAL; unset = this interpreter);
run.py re-executes itself there. Every stage writes STATUS.json (state PASS / FAIL) in its output folder; the exit
code is 0 only for PASS.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import common as C  # noqa: E402

CHAIN = [["--stage", "prepare"], ["--stage", "eval", "--part", "refcache"],
         ["--stage", "smoke", "--part", "gen"], ["--stage", "smoke", "--part", "train"],
         ["--stage", "train", "--method", "ddpo"], ["--stage", "train", "--method", "diffusion_nft"],
         ["--stage", "inference", "--model", "baseline"], ["--stage", "inference", "--model", "ddpo"],
         ["--stage", "inference", "--model", "diffusion_nft"],
         ["--stage", "eval"], ["--stage", "blind_test"], ["--stage", "plot"]]
STATUS_DIR = {"smoke": lambda a: f"smoke/{a.part}", "train": lambda a: f"runs/{a.method}",
              "inference": lambda a: f"outputs/{a.model}", "eval": lambda a: "eval"}


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=C.STAGES)
    ap.add_argument("--method", choices=C.METHODS)
    ap.add_argument("--model", choices=C.MODELS)
    ap.add_argument("--part", choices=["gen", "train", "refcache"])
    ap.add_argument("--config", help="replacement for configs/expr4.yaml (data.yaml / eval.yaml are always merged)")
    ap.add_argument("--root", help="data / output root (default $EXPR4_ROOT)")
    ap.add_argument("--mock-rm", action="store_true", help="smoke / plumbing only: synthetic reward instead of M3")
    ap.add_argument("--force-retry", action="store_true", help="rerun a training whose last FAIL is marked non-retryable")
    ap.add_argument("--dry-run", action="store_true", help="print what would run (interpreter and command) and exit")
    ap.add_argument("--call", help=argparse.SUPPRESS)
    ap.add_argument("--cfg-json", help=argparse.SUPPRESS)
    return ap


def check_args(a) -> None:
    need = {"train": "method"}
    if a.stage in need and getattr(a, need[a.stage]) is None:
        raise SystemExit(f"--stage {a.stage} needs --{need[a.stage]}")
    if a.part and not ((a.stage == "smoke" and a.part in ("gen", "train")) or (a.stage == "eval" and a.part == "refcache")):
        raise SystemExit("--part gen|train belongs to --stage smoke, --part refcache to --stage eval")
    if a.stage == "smoke" and a.part is None:
        raise SystemExit("--stage smoke needs --part gen (5090) or --part train (5070 Ti)")
    if a.mock_rm and a.stage != "smoke":
        raise SystemExit("--mock-rm is only allowed for --stage smoke")
    if a.method and a.stage != "train":
        raise SystemExit("--method belongs to --stage train")
    if a.model and a.stage != "inference":
        raise SystemExit("--model belongs to --stage inference")


def run_stage(cfg: dict, a) -> dict | None:
    """Run one stage in THIS interpreter."""
    s = a.stage
    if s == "prepare":
        import dataset
        return dataset.prepare(cfg)
    if s == "smoke":
        import train
        return train.smoke(cfg, a.part, mock_rm=a.mock_rm)
    if s == "train":
        import train
        return train.train(cfg, a.method, force_retry=a.force_retry)
    if s == "inference":
        import inference
        out = None
        for m in [a.model] if a.model else list(C.MODELS):
            out = inference.generate(cfg, m)
            if out.get("state") != "PASS":
                return out
        return out
    if s == "eval":
        import eval as E
        return E.run_eval(cfg, refcache_only=a.part == "refcache")
    if s == "blind_test":
        import blind_test
        return blind_test.build(cfg)
    if s == "plot":
        import plot
        return plot.make_all(cfg)
    if s == "human_eval":
        import blind_test
        return blind_test.human_eval(cfg)
    raise ValueError(s)


def exit_code(result) -> int:
    return 1 if isinstance(result, dict) and result.get("state") == "FAIL" else 0


def env_report() -> str:
    try:
        import torch
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no CUDA"
        tv = torch.__version__
    except ImportError:
        gpu, tv = "torch not installed", "-"
    return f"python {sys.version.split()[0]} ({sys.executable}), torch {tv}, {gpu}"


def do_call(a) -> int:
    """--call module:function --cfg-json file (used by common.call_in_env across environments)."""
    mod, fn = a.call.split(":")
    cfg = json.loads(Path(a.cfg_json).read_text(encoding="utf-8"))
    import importlib
    try:
        return exit_code(getattr(importlib.import_module(mod), fn)(cfg))
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        return 1


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    a = parser().parse_args(argv)
    if a.call:
        return do_call(a)
    if a.stage is None:
        return chain(a, argv)
    check_args(a)
    cfg = C.load_config(a.config, a.root)
    py = C.python_for(cfg, a.stage)
    here = os.environ.get("EXPR4_CHILD") == "1" or C.same_python(py, sys.executable)
    cmd = [py, str(HERE / "run.py"), *argv]
    if a.dry_run:
        print(f"[dry-run] stage {a.stage}: {'in this interpreter' if here else 're-exec'}: {' '.join(cmd)}; "
              f"root {cfg['root']}; status {STATUS_DIR.get(a.stage, lambda _: '-')(a)}")
        return 0
    if not here:
        print(f"run.py: stage {a.stage} -> {py}", flush=True)
        return subprocess.run(cmd, env=dict(os.environ, EXPR4_CHILD="1")).returncode
    if not cfg["root"]:
        raise SystemExit("set $EXPR4_ROOT or pass --root")
    print(f"run.py: stage {a.stage} {' '.join(argv)} | {env_report()} | root {cfg['root']}", flush=True)
    try:
        result = run_stage(cfg, a)
    except SystemExit:
        raise
    except BaseException:  # noqa: BLE001 - STATUS.json carries the details
        traceback.print_exc()
        return 1
    code = exit_code(result)
    print(f"run.py: stage {a.stage} finished, state {result.get('state') if isinstance(result, dict) else 'done'}",
          flush=True)
    return code


def chain(a, argv) -> int:
    """No --stage: the whole pipeline, one subprocess per step (fresh GPU memory each time); stops at the first
    failure. Every stage is idempotent, so a rerun continues where the chain stopped."""
    base = (["--config", a.config] if a.config else []) + (["--root", a.root] if a.root else [])
    root = C.load_config(a.config, a.root)["root"]
    for step in CHAIN:
        if step[1] == "smoke" and root and \
                (C.read_json(Path(root) / "smoke" / step[3] / "STATUS.json", {}) or {}).get("state") == "PASS":
            print(f"run.py chain: smoke {step[3]} already PASS; skipped", flush=True)
            continue
        cmd = [sys.executable, str(HERE / "run.py"), *step, *base] + (["--dry-run"] if a.dry_run else [])
        print("run.py chain:", " ".join(step), flush=True)
        rc = subprocess.run(cmd).returncode
        if rc != 0:
            print(f"run.py chain: step {' '.join(step)} failed (exit {rc}); fix and rerun `python3 run.py`", flush=True)
            return rc
    return 0


if __name__ == "__main__":
    sys.exit(main())
