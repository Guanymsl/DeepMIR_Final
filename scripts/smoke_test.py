#!/usr/bin/env python3
"""ACE-Step 1.5 DiT-only smoke test (no 5Hz LM).

Generates short instrumental clips from MusicCaps-style captions over a grid of
(inference_steps, duration, batch_size) and logs wall time + peak VRAM per run
to <out>/results.jsonl. The first run is a warm-up and is excluded from the
summary.
"""
import argparse
import itertools
import json
import os
import sys
import time

# MusicCaps-style captions (written for this test, not taken from the dataset).
CAPTIONS = [
    "A mellow lo-fi hip hop beat with a dusty drum loop, warm Rhodes piano chords "
    "and a soft upright bass. The mood is relaxed and nostalgic.",
    "An energetic rock instrumental with distorted electric guitars, punchy live "
    "drums and a driving bass line. The tempo is fast and the mood is rebellious.",
    "A calm ambient piece with sustained string pads, gentle piano arpeggios and "
    "subtle reverb. It sounds dreamy and peaceful, suitable for meditation.",
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="ACE-Step-1.5 checkout")
    ap.add_argument("--config", default="acestep-v15-sft")
    ap.add_argument("--steps", type=int, nargs="+", default=[50])
    ap.add_argument("--duration", type=float, nargs="+", default=[10.0])
    ap.add_argument("--batch", type=int, nargs="+", default=[1])
    ap.add_argument("--guidance", type=float, default=7.0)
    ap.add_argument("--shift", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    sys.path.insert(0, args.repo)
    import torch
    from acestep.handler import AceStepHandler
    from acestep.inference import GenerationConfig, GenerationParams, generate_music

    os.makedirs(args.out, exist_ok=True)
    results_path = os.path.join(args.out, "results.jsonl")
    print(f"torch {torch.__version__} cuda {torch.version.cuda} "
          f"gpu {torch.cuda.get_device_name(0)}", flush=True)

    t0 = time.time()
    dit = AceStepHandler()
    msg, ok = dit.initialize_service(
        project_root=args.repo, config_path=args.config, device="cuda",
    )
    load_s = time.time() - t0
    print(f"[init] ok={ok} load={load_s:.1f}s :: {msg}", flush=True)
    if not ok:
        return 1
    torch.cuda.synchronize()
    static_gb = torch.cuda.memory_allocated() / 2**30
    print(f"[init] weights resident: {static_gb:.2f} GiB", flush=True)

    grid = list(itertools.product(args.steps, args.duration, args.batch))
    grid = [grid[0]] + grid  # first entry repeated as warm-up
    failures = 0
    for i, (steps, dur, bs) in enumerate(grid):
        warmup = i == 0
        caption = CAPTIONS[i % len(CAPTIONS)]
        params = GenerationParams(
            task_type="text2music",
            caption=caption,
            lyrics="[Instrumental]",
            instrumental=True,
            duration=dur,
            inference_steps=steps,
            guidance_scale=args.guidance,
            shift=args.shift,
            seed=args.seed + i,
            thinking=False,
            use_cot_metas=False,
            use_cot_caption=False,
            use_cot_language=False,
        )
        config = GenerationConfig(
            batch_size=bs,
            use_random_seed=False,
            seeds=[args.seed + i * 10 + k for k in range(bs)],
            audio_format="wav",
        )
        run_dir = os.path.join(args.out, f"run{i:02d}_s{steps}_d{int(dur)}_b{bs}")
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t = time.time()
        res = generate_music(dit, None, params, config, save_dir=run_dir)
        torch.cuda.synchronize()
        wall = time.time() - t
        peak_gb = torch.cuda.max_memory_allocated() / 2**30
        rec = {
            "config": args.config, "steps": steps, "duration": dur, "batch": bs,
            "warmup": warmup, "ok": bool(res.success), "wall_s": round(wall, 2),
            "s_per_clip": round(wall / bs, 2), "peak_alloc_gib": round(peak_gb, 2),
            "files": [a.get("path") for a in (res.audios or [])],
            "error": None if res.success else str(res.error),
        }
        failures += 0 if res.success else 1
        print(json.dumps(rec), flush=True)
        with open(results_path, "a") as f:
            f.write(json.dumps(rec) + "\n")

    print(f"[done] load={load_s:.1f}s failures={failures} results={results_path}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
