"""Stage 0: M3 (team Robust_RM, commit 087c9469, M3_best.pt sha256 07e44165...) per clip on CPU, resumable, sharded.

Runs in the M3 venv with the reviewed adapter research/study10s/rm/reward_adapter.py (TeamRM revision 2, microbatch 1,
in-process: the same object the training-side subprocess server runs) and the OFFICIAL Robust_RM objects
(score.scorer / Encoders.encode / Encoders.text / TuneJury head). Text = the D100 gen_prompt (as in EVD). Nothing is
substituted. Only the device differs from the training/EVD path: on CPU, MERT runs in float32 (on CUDA the official code
uses fp16 autocast), which the official protocol records as mert_dtype; parity vs the GPU EVD scores is measured, not
assumed.

  python score_m3.py --threads 2 --shard 0 --nshards 3 --tag main [--sources ...] [--variants ...] [--bon]
Env: P3S0_M3_REPO (Robust_RM checkout; a private overlay so the CPU feature/text cache is written under P3S0_WORK),
     P3S0_M3_ADAPTER (dir with the reviewed reward_adapter.py), P3S0_SHARED, P3S0_WORK.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s0common as S  # noqa: E402

JOB = os.environ.get("SLURM_JOB_ID", "local")

M3_SHA256 = "07e44165321f00bb3d8dfe221d4ee342739929268a2a42504bde9294c9a070aa"
M3_COMMIT = "087c9469983385c6066f32139e672bbfa43f5a62"
FIELDS = ["clip_id", "sha256", "text_sha256", "m3", "device", "torch", "threads", "seconds"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--sources", nargs="*")
    ap.add_argument("--variants", nargs="*")
    ap.add_argument("--bon", action="store_true")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--budget-min", type=float, default=0, help="stop cleanly after this many minutes (0 = none)")
    ap.add_argument("--no-claims", action="store_true")
    a = ap.parse_args()
    os.environ["TEAM_RM_TRANSPORT"] = "inprocess"
    texts = S.dev_prompts()
    clips = S.clip_table(a.sources, a.variants, a.bon)[a.shard::a.nshards]
    out_dir = S.WORK / "scores"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"m3_cpu_{a.tag}_s{a.shard}j{JOB}.csv"
    logf = out_dir / f"m3_cpu_{a.tag}_s{a.shard}j{JOB}.log"
    done = S.done_ids(out)
    todo = [c for c in clips if (c["clip_id"], c["sha256"]) not in done][:a.limit]
    S.log(f"m3 cpu: {len(todo)} to do of {len(clips)}", logf)
    if not todo:
        return
    sys.path.insert(0, os.environ["P3S0_M3_ADAPTER"])
    import torch
    import reward_adapter as ra
    rm = ra.build_adapter("team", device="cpu", repo=os.environ["P3S0_M3_REPO"])
    torch.set_num_threads(a.threads)          # official scorer() sets TORCH_THREADS = 2; keep one fixed count
    info = rm.info()
    problems = [k for k, ok in (("weights_sha256", info.get("weights_sha256") == M3_SHA256),
                                ("repo_commit", info.get("repo_commit") == M3_COMMIT),
                                ("version", info.get("version") == ra.TeamRM.version),
                                ("revision", info.get("team_adapter_revision") == 2),
                                ("microbatch", info.get("microbatch") == 1),
                                ("device", info.get("device") == "cpu")) if not ok]
    if problems:
        raise RuntimeError(f"M3 identity check failed: {problems}")
    S.write_json(out_dir / f"m3_cpu_{a.tag}_s{a.shard}j{JOB}_info.json",
                 {"adapter_info": info, "adapter_sha256": S.sha256_file(Path(os.environ["P3S0_M3_ADAPTER"]) /
                                                                       "reward_adapter.py"),
                  "torch": torch.__version__, "threads": a.threads})
    t0 = time.time()
    n_done = 0
    for i, c in enumerate(todo):
        if a.budget_min and time.time() - t0 > a.budget_min * 60:
            S.log(f"m3 cpu: budget reached after {n_done} clips", logf)
            break
        if not a.no_claims and not S.claim("m3_cpu_" + a.tag, c["clip_id"], c["sha256"]):
            continue
        t1 = time.time()
        if S.sha256_file(c["path"]) != c["sha256"]:
            raise RuntimeError(f"sha mismatch {c['path']}")
        x, sr = S.load_wave(c["path"])
        text = texts[c["prompt_id"]]
        s = np.asarray(rm.score(x[None], sr, [text], strict=True), np.float64).reshape(-1)
        if s.shape != (1,) or not np.isfinite(s).all():
            raise FloatingPointError(f"M3 returned {s!r} for {c['clip_id']}")
        S.append_csv(out, dict(clip_id=c["clip_id"], sha256=c["sha256"], text_sha256=S.sha256_text(text),
                               m3=float(s[0]), device="cpu", torch=torch.__version__, threads=a.threads,
                               seconds=round(time.time() - t1, 3)), FIELDS)
        n_done += 1
        if n_done % 25 == 0 or n_done == 3:
            S.log(f"m3 cpu: {n_done} scored (pos {i + 1}/{len(todo)}, {(time.time() - t0) / n_done:.2f} s/clip, "
                  f"maxrss {S.rss_gb():.2f} GB)", logf)
    S.log(f"m3 cpu: scored {n_done} in {time.time() - t0:.0f} s, maxrss {S.rss_gb():.2f} GB", logf)
    close = getattr(rm, "close", None)
    if close:
        close()


if __name__ == "__main__":
    main()
