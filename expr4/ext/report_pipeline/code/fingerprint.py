"""Input fingerprint of the automated report build.  Standard library only: driver.py runs it with the login node's
/usr/bin/python3 and run_build.py runs it inside the Slurm job, so both compute the same value.

Parts (each hashed, then hashed together):
  arms        for every ext/ item the registry uses (arms + WATCH_IDS: B3 items and 25r gates): STATUS state; for
              PASS items also size+mtime of the evaluation / B3 / gate-decision files (training logs of RUNNING arms are deliberately excluded, so a running arm does not force a
              rebuild every tick; partial learning curves refresh whenever anything else changes)
  controller  all PASS / FAIL records in the controller's after10/state.json (job name, state, Slurm id); read-only
  code        sha256 of code/**/*.py and of the static inputs
"""
import hashlib
import importlib.util
import json
import os
import time
from pathlib import Path

CODE = Path(__file__).resolve().parent
ROOT = CODE.parent
EXT = "<EXPR4_ROOT>/ext"
CONTROLLER_STATE = "<CTRL>/after10/state.json"
EVAL_FILES = ("per_clip.csv", "_features.npz", "set_metrics.json", "run/training_log.csv", "run/val_m3.csv",
              "run/evd/per_clip.csv", "run/evd/_features.npz", "run/evd/set_metrics.json",
              "ddpo_checkpoint_step.json", "checkpoint_step.json", "D100_GATE.json")   # last 3: B3 / gate WATCH_IDS
EVAL_FILES += ("run/evd_raw/per_clip.csv", "run/evd_raw/_features.npz", "run/evd_raw/set_metrics.json",
               "evd/per_clip.csv", "evd/_features.npz", "evd/set_metrics.json", "RUBRIC_GATE.json")  # wave 26i (2026-12-21)


def _h(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def registry_ids():
    spec = importlib.util.spec_from_file_location("e4r_registry_fp", CODE / "registry.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return sorted({a["id"] for a in mod.ARMS.values()} | {v["id"] for v in mod.SPEC_EXTRA.values()}
                  | set(getattr(mod, "WATCH_IDS", ())))      # B3 items + 25r gates (not arms; watched for rebuilds)


def arm_part(ids):
    rows = []
    for i in ids:
        d = os.path.join(EXT, i)
        if not os.path.isdir(d):
            rows.append([i, "ABSENT"])
            continue
        try:
            with open(os.path.join(d, "STATUS.json"), encoding="utf-8") as h:
                state = json.load(h).get("state") or "NOSTATUS"
        except (OSError, ValueError):
            state = "NOSTATUS"
        row = [i, state]
        if state == "PASS":
            for rel in EVAL_FILES:
                p = os.path.join(d, rel)
                if os.path.isfile(p):
                    st = os.stat(p)
                    row.append([rel, st.st_size, int(st.st_mtime)])
        rows.append(row)
    return rows


def controller_records(retries=4):
    err = None
    for k in range(retries):
        try:
            with open(CONTROLLER_STATE, encoding="utf-8") as h:
                s = json.load(h)
            return sorted([str(j), str(v.get("state")), str(v.get("slurm_id"))]
                          for j, v in (s.get("jobs") or {}).items() if v.get("state") in ("PASS", "FAIL"))
        except (OSError, ValueError) as e:      # controller may be rewriting the file: retry briefly
            err = e
            time.sleep(2 + 2 * k)
    raise RuntimeError(f"controller state unreadable: {err!r}")


def code_part():
    h = hashlib.sha256()
    files = sorted(p for p in CODE.rglob("*.py") if "__pycache__" not in p.parts)
    files += sorted(p for p in (ROOT / "static").rglob("*") if p.is_file())
    for p in files:
        h.update(str(p.relative_to(ROOT)).encode() + b"\0" + p.read_bytes() + b"\0")
    return h.hexdigest()


def compute():
    ids = registry_ids()
    arms = arm_part(ids)
    ctrl = controller_records()
    parts = {"arms": _h(arms)[:16], "controller": _h(ctrl)[:16], "code": code_part()[:16]}
    fp = _h(parts)[:16]
    idset = set(ids)
    unregistered = sorted(j[4:] for j, st, _ in ctrl if st == "PASS" and j.startswith("e4x_P2_") and j[4:] not in idset)
    detail = {"parts": parts, "n_registry_items": len(ids), "n_items_pass": sum(r[1] == "PASS" for r in arms),
              "n_items_absent": sum(r[1] == "ABSENT" for r in arms), "n_controller_records": len(ctrl),
              "controller_pass_p2_not_in_registry": unregistered,
              "item_states": {r[0]: r[1] for r in arms}}
    return fp, detail


if __name__ == "__main__":
    fp, d = compute()
    d.pop("item_states")
    print(json.dumps({"fingerprint": fp, **d}, indent=1))
