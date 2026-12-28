"""Study 5 v2 rerun: MC-dropout uncertainty of the OLD (reference-only) AIME-MERT RM on the full 20-prompt
instrumental A0 10-s panel (results_private/A0_pool_eval/per_clip_instr20.csv, 20 prompts x k 0-15).

The v1 script (s5_mcdropout_oldrm.py, unchanged) covered the 320 clips of data_private/A0_dev_panel/A0 on CPU; its
cache stays as the historical record.  This script:
  * reuses the v1 cache for the 160 instr20 rows that were already scored (matched by (example_id, k) to the
    per_clip.csv row order; ids are used only for the join and are never written out);
  * scores the 160 fill clips in data_private/A0_dev_panel_instr_fill/A0 (new coverage);
  * optionally re-scores the reused rows on the same device as a device-consistency check (--recheck).
Same head, same T, same masked-mean R, same 10-s crop/pad as v1.

GPU: the laptop RTX 4050 is taken through the shared lock exactly as eval10.py / run_battery.py do
(local_eval_2026-12-14/eval_std/core.gpu_acquire -> LAPTOP_GPU_LOCK.json + mutex; waits if held; released in finally).

Output (PRIVATE cache, no ids / captions / file names): _private_cache/mcdropout_oldrm_instr20_v2.json, rows aligned
with per_clip_instr20.csv order.

Usage: python s5_mcdropout_oldrm_v2.py [--T 64] [--device cuda] [--recheck 160] [--limit N]
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
B = STUDY.parents[1]                       # study10s_2026-12-15
P = B.parent                               # course folder
GCCA = P / "gcca_experiment"
CK = GCCA / "outputs/checkpoints/rm/rm_head.pt"
OLD_RM_SHA256 = "cd81ecea103bab88f10d3e153bb6407dca6125f50696178e676dbc0399ecb2a2"
PER_CLIP_ALL = B / "results_private/A0_pool_eval/per_clip.csv"
PER_CLIP_20 = B / "results_private/A0_pool_eval/per_clip_instr20.csv"
WAV_DIRS = (B / "data_private/A0_dev_panel/A0", B / "data_private/A0_dev_panel_instr_fill/A0")
V1_CACHE = STUDY / "_private_cache/mcdropout_oldrm_A0pool.json"
OUT = STUDY / "_private_cache/mcdropout_oldrm_instr20_v2.json"
CORE = P / "local_eval_2026-12-14/eval_std/core.py"
OWNER = "claude-study5-mcdropout-v2"


def plan_rows(rows20, rows_all, v1_rows):
    """Return (reused, todo): reused = {i20: v1 cache entry} for instr20 rows already scored in v1 (joined on
    (example_id, k) through the per_clip.csv order the v1 cache is aligned with); todo = instr20 indices to score."""
    idx_all = {(r["example_id"], str(r["k"])): j for j, r in enumerate(rows_all)}
    by_row = {int(o["row"]): o for o in v1_rows}
    reused, todo = {}, []
    for i, r in enumerate(rows20):
        j = idx_all.get((r["example_id"], str(r["k"])))
        if j is not None and j in by_row:
            reused[i] = by_row[j]
        else:
            todo.append(i)
    return reused, todo


def resolve_wav(name, dirs=WAV_DIRS):
    hits = [d / Path(name).name for d in dirs if (d / Path(name).name).is_file()]
    if len(hits) != 1:
        raise FileNotFoundError(f"expected exactly one wav match, got {len(hits)}")
    return hits[0]


def _load_core():
    spec = importlib.util.spec_from_file_location("study10s_eval_core_lock_s5", CORE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--T", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=20261215)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--recheck", type=int, default=160, help="re-score this many reused rows as a device check")
    a = ap.parse_args(argv)

    rows20 = list(csv.DictReader(open(PER_CLIP_20, encoding="utf-8")))
    rows_all = list(csv.DictReader(open(PER_CLIP_ALL, encoding="utf-8")))
    v1 = json.loads(V1_CACHE.read_text(encoding="utf-8"))
    reused, todo = plan_rows(rows20, rows_all, v1["rows"])
    recheck = sorted(reused)[: a.recheck]
    jobs = [(i, "new") for i in todo] + [(i, "recheck") for i in recheck]
    if a.limit:
        jobs = jobs[: a.limit]
    print(f"instr20 rows {len(rows20)}: reused {len(reused)}, to score {len(todo)}, recheck {len(recheck)}", flush=True)

    import soundfile as sf
    import torch
    torch.set_num_threads(max(1, (os.cpu_count() or 4) - 2))
    sys.path.insert(0, str(GCCA / "src"))
    from gcca.reward_model.scorer import RewardScorer
    from gcca.reward_model.pooling import pool_frames

    core = _load_core() if a.device.startswith("cuda") else None
    if core is not None:
        core.gpu_acquire(OWNER, "study5 v2 MC-dropout old RM on instr20 fill clips (EXPLORATORY)", log=print, poll=60)
    t_start = time.strftime("%Y-%m-%d %H:%M:%S")
    try:
        sc = RewardScorer(CK, device=a.device, expected_sha256=OLD_RM_SHA256)
        g = torch.Generator().manual_seed(a.seed)
        scored = {}
        t0 = time.time()
        for n, (i, kind) in enumerate(jobs):
            r = rows20[i]
            x, sr = sf.read(str(resolve_wav(r["wav"])), dtype="float32", always_2d=True)
            x = x.T
            n10 = int(round(10.0 * sr))
            x = x[:, :n10] if x.shape[1] >= n10 else np.pad(x, ((0, 0), (0, n10 - x.shape[1])))
            x24 = sc.encoder.to_mono_24k(x, sr)
            feats, times, dur = sc.encoder.encode(x24)
            pooled, mask = pool_frames(feats.float(), times, dur)
            pm, mm = pooled[None].to(a.device), mask[None].to(a.device).float()
            with torch.no_grad():
                sc.rm.eval()
                _, R_det = sc.rm(pm, mm)
                sc.rm.train()                     # dropout active; no parameter changes (no optimiser, no grad)
                Rs = []
                for _ in range(a.T):
                    torch.manual_seed(int(torch.randint(0, 2**31 - 1, (1,), generator=g)))
                    Rs.append(float(sc.rm(pm, mm)[1][0]))
                sc.rm.eval()
            Rs = np.array(Rs)
            logged = r.get("gen10_oldRM_mean", "")
            scored[(i, kind)] = {"R_det": float(R_det[0]), "mc_mean": float(Rs.mean()), "mc_sd": float(Rs.std(ddof=1)),
                                 "logged_oldRM": float(logged) if logged not in ("", None) else None}
            if n % 20 == 0:
                print(f"{n+1}/{len(jobs)} {time.time()-t0:.0f}s {kind} R_det={float(R_det[0]):.4f} "
                      f"sd={Rs.std(ddof=1):.4f}", flush=True)
    finally:
        if core is not None:
            core.gpu_release(OWNER)
    t_end = time.strftime("%Y-%m-%d %H:%M:%S")

    out_rows, dev = [], []
    for i in range(len(rows20)):
        if i in reused:
            o = reused[i]
            e = {"row": i, "source": "v1_cache_cpu", "R_det": o["R_det"], "mc_mean": o["mc_mean"], "mc_sd": o["mc_sd"],
                 "logged_oldRM": o["logged_oldRM"]}
            if (i, "recheck") in scored:
                s = scored[(i, "recheck")]
                e["recheck"] = {k: s[k] for k in ("R_det", "mc_mean", "mc_sd")}
                dev.append((o["R_det"] - s["R_det"], o["mc_sd"], s["mc_sd"]))
        elif (i, "new") in scored:
            e = {"row": i, "source": f"v2_new_{a.device}", **scored[(i, "new")]}
        else:
            e = {"row": i, "source": "missing"}
        out_rows.append(e)
    new = [e for e in out_rows if e["source"].startswith("v2_new")]
    diffs = [abs(e["R_det"] - e["logged_oldRM"]) for e in new if e.get("logged_oldRM") is not None]
    meta = {"T": a.T, "seed": a.seed, "device": a.device, "n_rows": len(out_rows), "n_reused_v1": len(reused),
            "n_new": len(new), "n_missing": sum(e["source"] == "missing" for e in out_rows),
            "checkpoint_sha256": OLD_RM_SHA256, "run_start": t_start, "run_end": t_end,
            "new_sanity_max_abs_diff_vs_logged": float(max(diffs)) if diffs else None,
            "new_sanity_median_abs_diff_vs_logged": float(np.median(diffs)) if diffs else None,
            "device_check": None if not dev else {
                "n": len(dev), "max_abs_dR_det_v1cpu_minus_device": float(np.max(np.abs([d[0] for d in dev]))),
                "mean_mc_sd_v1cpu": float(np.mean([d[1] for d in dev])),
                "mean_mc_sd_device": float(np.mean([d[2] for d in dev])),
                "corr_mc_sd_v1cpu_vs_device": float(np.corrcoef([d[1] for d in dev], [d[2] for d in dev])[0, 1])},
            "note": "PRIVATE cache: rows aligned with results_private/A0_pool_eval/per_clip_instr20.csv order; no ids"}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"meta": meta, "rows": out_rows}, indent=1), encoding="utf-8")
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
