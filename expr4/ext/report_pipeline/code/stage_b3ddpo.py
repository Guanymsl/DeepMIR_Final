"""Stage 6 (added 2026-12-20): DDPO B3 (wave 25q, PHASE2_DDPO_B3_PREREG.md) via the pinned analysis
expr4lib/analysis/p2_ddpo_b3.py (byte-identical to expr4/ext/analysis/p2_ddpo_b3.py at commit 5e320d7, which contains
review condition C1: only items whose STATUS is PASS with no failures are read; failed items are listed).

Everything is DESCRIPTIVE; the B3 items run on the RTX 5070 Ti (lane 1).  The analysis reads a per-build view of ext/
(symlinks to STATUS.json and the B3 json of each item; in freeze mode only json files written at or before the cutoff)
and writes into <build>/b3_ddpo/; the view is deleted afterwards.  While no DDPO B3 item has finished the analysis
reports verdict PENDING.  Any failure here is returned as a status string and never fails the build.
"""
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import paths

SCRIPT = paths.EXPR4LIB / "analysis" / "p2_ddpo_b3.py"
PINNED_COMMIT = "5e320d7"


def _items():
    spec = importlib.util.spec_from_file_location("e4r_p2_ddpo_b3", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)          # top level = constants and defs only (no I/O, no heavy imports)
    return list(mod.DDPO_ITEMS) + list(mod.NFT_BANK_ITEMS), list(mod.NFT_ONPOLICY_ITEMS)


def run(log):
    out = paths.OUT / "b3_ddpo"
    out.mkdir(parents=True, exist_ok=True)
    res = {"label": "DESCRIPTIVE", "diagnostic_card": "RTX 5070 Ti", "script": "expr4lib/analysis/p2_ddpo_b3.py",
           "script_commit": PINNED_COMMIT, "script_sha256": hashlib.sha256(SCRIPT.read_bytes()).hexdigest(),
           "out_dir": "b3_ddpo", "rc": None}
    ddpo_bank, onpol = _items()
    view = paths.OUT / ".b3_view"
    after = []
    try:
        view.mkdir(parents=True, exist_ok=True)
        for item in ddpo_bank + onpol:
            src = Path(paths.EXT) / item
            fname = "ddpo_checkpoint_step.json" if item in ddpo_bank else "checkpoint_step.json"
            j = src / fname
            if not j.is_file():
                continue
            if paths.CUTOFF is not None and j.stat().st_mtime > paths.CUTOFF:
                after.append(item)
                continue
            d = view / item
            d.mkdir(parents=True, exist_ok=True)
            os.symlink(j, d / fname)
            if (src / "STATUS.json").is_file():
                os.symlink(src / "STATUS.json", d / "STATUS.json")
        r = subprocess.run([sys.executable, "-B", str(SCRIPT), str(view), str(out)], capture_output=True, text=True,
                           timeout=900, cwd=str(paths.OUT))
        res["rc"] = r.returncode
        res["log_tail"] = (r.stdout + r.stderr).strip().splitlines()[-12:]
    finally:
        shutil.rmtree(view, ignore_errors=True)
    summ = out / "ddpo_vs_nft_b3_summary.json"
    if summ.is_file():
        s = json.loads(summ.read_text(encoding="utf-8"))
        crit = s.get("criteria") or {}
        res.update(verdict=crit.get("verdict"), seeds_evaluated=crit.get("seeds_evaluated"),
                   per_seed=crit.get("per_seed"), failed_items=s.get("failed_items"),
                   missing_items=s.get("missing_items"), n_rows=len(s.get("rows") or []))
        res["status"] = "PENDING" if crit.get("verdict") == "PENDING" else "OK"
        if res["rc"] != 0:
            res["status"] += f" (analysis exited rc {res['rc']} after writing the summary; figures may be missing)"
    else:
        res["status"] = f"STAGE_FAILED (no summary written; rc {res['rc']})"
        res["verdict"] = "PENDING"
    res["after_cutoff_items"] = after
    res["files"] = sorted(p.name for p in out.iterdir())
    (out / "STAGE_SUMMARY.json").write_text(json.dumps(res, indent=1, default=str) + "\n", encoding="utf-8")
    log(f"b3 ddpo: {res['status']}; verdict {res.get('verdict')}; failed {res.get('failed_items')}; "
        f"missing {len(res.get('missing_items') or [])}; after cutoff {after}")
    return res
