"""Stage 1 (cluster-side): mirror per-arm small artifacts from ext/ into DATA (read-only on ext/; a file is copied only
when its size/mtime changed) + copy the static inputs.  Stage 2: spectra for arms not yet in DATA/spectra, computed
inline in this CPU-only job by remote_spec.py (numpy only).

Freeze mode ($E4R_CUTOFF_EPOCH set): a PASS item whose evaluation files were written after the cutoff is treated as
pending (state AFTER_FREEZE_CUTOFF) so the frozen snapshot only contains results that existed at the freeze time."""
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np

import paths
from registry import ARMS, SPEC_EXTRA

DATA = paths.DATA
INPUTS = paths.STATIC
STATE = DATA / "_sync_state.json"
SPEC_DIR = DATA / "spectra"
WANT = ("STATUS.json", "per_clip.csv", "_features.npz", "run/training_log.csv", "run/val_m3.csv",
        "run/evd/per_clip.csv", "run/evd/_features.npz", "set_metrics.json", "run/evd/set_metrics.json")
STAT_FILES = ("STATUS.json", "per_clip.csv", "_features.npz", "set_metrics.json", "run/training_log.csv",
              "run/val_m3.csv", "run/evd/per_clip.csv", "run/evd/_features.npz", "run/evd/set_metrics.json")
EVAL_FILES = ("per_clip.csv", "_features.npz", "run/evd/per_clip.csv", "run/evd/_features.npz")
# wave 26i Rubric port (added 2026-12-21): second EVD of EMA items (run/evd_raw/) and the Base EVD items (evd/)
EVD_26I = ("run/evd_raw/per_clip.csv", "run/evd_raw/_features.npz", "evd/per_clip.csv", "evd/_features.npz")
WANT += EVD_26I + ("run/evd_raw/set_metrics.json", "evd/set_metrics.json")
STAT_FILES += EVD_26I + ("run/evd_raw/set_metrics.json", "evd/set_metrics.json")
EVAL_FILES += EVD_26I
LAST_CUTOFF_EXCLUDED = []


def copy_static(log):
    """D100 reference VGGish cache, X05/X06 tables and the B3 json (all final; copied once)."""
    p20 = INPUTS / "paired20"
    pairs = [(p20 / "reference.npz", DATA / "reference.npz"), (p20 / "reference.json", DATA / "reference.json"),
             (p20 / "X05_m3probe" / "per_clip.csv", DATA / "X05_m3probe" / "per_clip.csv"),
             (p20 / "X06_bonpool" / "per_clip.csv", DATA / "X06_bonpool" / "per_clip.csv"),
             (p20 / "P2_X05_matched_replication" / "analysis.json", DATA / "P2_X05_matched_replication" / "analysis.json"),
             (p20 / "P2_A1_matched_lpf" / "per_clip.csv", DATA / "P2_A1_matched_lpf" / "per_clip.csv")]
    for item in ("P2_B3_NFT_exact_s42_v2", "P2_B3_xseed_s43_weak", "P2_B3_xseed_s43_strong", "P2_B3_xseed_s44_weak",
                 "P2_B3_xseed_s44_strong"):
        pairs.append((INPUTS / "b3" / item / "checkpoint_step.json", DATA / "b3" / item / "checkpoint_step.json"))
    for src, dst in pairs:
        if src.is_file() and (not dst.is_file() or dst.stat().st_size != src.stat().st_size):
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            log(f"copied static {src.relative_to(INPUTS)}")


def item_status(i):
    """Same record as the laptop pipeline's cluster.status() (STATUS.json fields + size/mtime of the small files)."""
    d = os.path.join(paths.EXT, i)
    rec = {"id": i, "exists": os.path.isdir(d)}
    if rec["exists"]:
        try:
            with open(os.path.join(d, "STATUS.json"), encoding="utf-8") as h:
                s = json.load(h)
            res = s.get("result") or {}
            ev = res.get("evd") or {}
            rec.update(state=s.get("state"), gpu=s.get("gpu") or s.get("host_gpu"), updated=s.get("updated"),
                       overrides=res.get("overrides"), evd_round=ev.get("round") if isinstance(ev, dict) else None,
                       rounds=(s.get("counts") or {}).get("rounds"))
        except Exception:
            rec.update(state="NOSTATUS")
        files = {}
        for rel in STAT_FILES:
            p = os.path.join(d, rel)
            if os.path.isfile(p):
                st = os.stat(p)
                files[rel] = [st.st_size, int(st.st_mtime)]
        rec["files"] = files
    return rec


def apply_cutoff(st, log):
    late = []
    if paths.CUTOFF is None:
        return late
    for i, rec in st.items():
        if rec.get("state") != "PASS":
            continue
        ev = [mt for rel, (_, mt) in rec.get("files", {}).items() if rel in EVAL_FILES]
        if ev and max(ev) > paths.CUTOFF:
            rec["state"] = "AFTER_FREEZE_CUTOFF"
            rec["state_on_disk"] = "PASS"
            late.append(i)
    log(f"freeze cutoff {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(paths.CUTOFF))}: "
        f"{len(late)} PASS items written after the cutoff treated as pending {late}")
    return late


def _copy_atomic(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    shutil.copy2(src, tmp)           # copy2 keeps the source mtime
    os.replace(tmp, dst)


def sync(log, offline=False):
    global LAST_CUTOFF_EXCLUDED
    DATA.mkdir(parents=True, exist_ok=True)
    copy_static(log)
    state = json.loads(STATE.read_text(encoding="utf-8")) if STATE.is_file() else {"status": {}, "files": {}}
    ids = sorted({a["id"] for a in ARMS.values()} | {v["id"] for v in SPEC_EXTRA.values()})
    st = {i: item_status(i) for i in ids}
    LAST_CUTOFF_EXCLUDED = apply_cutoff(st, log)
    todo = []
    for i, rec in st.items():
        if not rec.get("exists"):
            continue
        for rel, (size, mtime) in rec.get("files", {}).items():
            if rel not in WANT:
                continue
            if rel in ("per_clip.csv", "_features.npz", "set_metrics.json") and i in ("X05_m3probe",):
                continue  # X05 per_clip comes from the static inputs
            # evaluation artifacts only once the item PASSed; training logs also while RUNNING (partial curves)
            if rel != "run/training_log.csv" and rel != "STATUS.json" and rec.get("state") != "PASS":
                continue
            key = f"{i}/{rel}"
            if state["files"].get(key) != [size, mtime] or not (DATA / i / rel).is_file():
                todo.append((key, size, mtime))
    n = 0
    for key, size, mtime in todo:
        try:
            _copy_atomic(os.path.join(paths.EXT, key), DATA / key)
            state["files"][key] = [size, mtime]
            n += 1
        except OSError as e:          # file replaced/removed while copying: retried next build
            log(f"  copy failed {key}: {e}")
    log(f"cluster sync: copied {n}/{len(todo)} changed files ({sum(s for _, s, _ in todo) / 1e6:.1f} MB)"
        if todo else "cluster sync: nothing new")
    state["status"] = st
    state["synced"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    state["cutoff_excluded"] = LAST_CUTOFF_EXCLUDED
    tmp = STATE.with_name(STATE.name + ".part")
    tmp.write_text(json.dumps(state, indent=1), encoding="utf-8")
    os.replace(tmp, STATE)
    return st


# ------------------------------------------------------------------------------------------------ spectra
def spectra_cached():
    keys = set()
    for f in sorted(SPEC_DIR.glob("spec_*.npz")):
        with np.load(f) as z:
            keys |= set(map(str, z["keys"]))
    return keys


def spectra_stage(status, log, submit=True, wait_min=0):
    """Compute mean log-mel spectra for PASS arms that are not cached yet (inline, this job's CPUs)."""
    SPEC_DIR.mkdir(parents=True, exist_ok=True)
    have = spectra_cached()
    rows = []
    specs = dict(ARMS)
    specs.update(SPEC_EXTRA)
    for key, a in specs.items():
        if key in have:
            continue
        rec = status.get(a["id"], {})
        rel = (a["evd"] + "/" if a["evd"] else "") + "per_clip.csv"
        if rec.get("state") != "PASS" or rel not in rec.get("files", {}):
            continue
        rows.append((key, f"{paths.EXT}/{a['id']}/{rel}", a["model"] or "*", paths.E4))
    if not rows:
        log("spectra: all PASS arms cached")
        return {}
    tag = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    man = SPEC_DIR / f"_manifest_{tag}.tsv"
    part = SPEC_DIR / f"_part_{tag}.npz"
    man.write_text("".join("\t".join(r) + "\n" for r in rows), encoding="utf-8")
    try:
        r = subprocess.run([sys.executable, "-B", str(paths.CODE / "remote_spec.py"), str(man), str(part)],
                           capture_output=True, text=True, timeout=1500)
        tail = (r.stdout + r.stderr).strip().splitlines()[-8:]
        n = 0
        if r.returncode == 0 and part.is_file():
            with np.load(part) as z:
                n = len(z["keys"])
            if n:
                os.replace(part, SPEC_DIR / f"spec_{tag}.npz")
        log(f"spectra: {len(rows)} arms requested, {n} computed (rc {r.returncode}); " + " | ".join(tail))
    except Exception as e:   # spectra are optional: keep the cached ones
        log(f"spectra stage failed (continuing with cached spectra): {e!r}")
    finally:
        man.unlink(missing_ok=True)
        part.unlink(missing_ok=True)
    return {}
