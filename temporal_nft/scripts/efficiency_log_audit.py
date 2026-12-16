"""Read existing training phase timers and measure inter-round wall-time overhead."""

import argparse
import json
from pathlib import Path
from statistics import mean, median


PHASES = ("rollout", "reward", "credit", "forward_backward", "optimizer")
# The two baseline configurations target the same projections; the runtime log
# confirms 5,505,024 masters at rank 8 and 22,020,096 masters at rank 32.
LORA_FP32_BYTES_PER_RANK = 5_505_024 * 4 // 8


def read_rows(path):
    rows, missing_tail = [], False
    raw = path.read_bytes()
    lines = raw.splitlines()
    for i, line in enumerate(lines):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if i != len(lines) - 1 or raw.endswith(b"\n"):
                raise
            missing_tail = True
    return rows, missing_tail


def describe(path, window):
    cfg = json.loads((path / "manifest.json").read_bytes())["config"]
    rows, missing_tail = read_rows(path / "train_log.jsonl")
    recent = rows[-window:]
    focus = [r for r in recent if r.get("update_seconds") is not None]
    count = cfg.get("prompts_per_update", 1) * cfg["group_size"]
    times = cfg.get("train_timesteps_per_sample")
    seconds = median(r["update_seconds"] for r in focus)
    timed = [r for r in focus if all(f"time_{phase}" in r for phase in PHASES)]
    per_phase = {phase: mean(r[f"time_{phase}"] for r in timed) for phase in PHASES} if timed else {}
    elapsed_gaps = [b["elapsed_seconds"] - a["elapsed_seconds"] - b["update_seconds"]
                    for a, b in zip(focus, focus[1:]) if b["update"] == a["update"] + 1]
    payload = (None if times is None else
               count * times * 2 * 3 * LORA_FP32_BYTES_PER_RANK * cfg["lora"]["r"])
    return {
        "run": path.name, "prompt_batch": count // cfg["group_size"], "songs_per_update": count,
        "generation_steps": cfg["steps"], "training_timesteps_per_song": times,
        "updates_observed": len(focus), "timed_updates": len(timed),
        "latest_update": focus[-1]["update"], "latest_generated": focus[-1]["generated_samples"],
        "median_update_s": seconds, "songs_per_hour_at_median": count * 3600 / seconds,
        "peak_allocated_gib": max(r.get("peak_vram_gib", 0.) for r in recent),
        "mean_phase_s": per_phase,
        "median_gap_outside_update_s": median(elapsed_gaps) if elapsed_gaps else None,
        "checkpoint_bytes": (path / "state.pt").stat().st_size,
        "nominal_state_swap_payload_gb_per_update": payload / 1e9 if payload is not None else None,
        "skipped_incomplete_tail": missing_tail,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--window", default=20, type=int)
    args = parser.parse_args()
    named = {}
    for lane in range(3):
        active = [p for p in args.root.glob(f"monday_*_lane{lane}/train_log.jsonl")
                  if p.stat().st_size and p.parent.joinpath("state.pt").is_file()]
        path = max(active, key=lambda p: p.stat().st_mtime).parent
        named[f"active_lane_{lane}"] = describe(path, args.window)
    for arm in ("A3", "A6"):
        path = args.root / f"codex_rubric_p0_320_r2lr_{arm}_s42"
        named[f"low_lr_R2_{arm}"] = describe(path, args.window)
    print(json.dumps(named, indent=2, allow_nan=False))
