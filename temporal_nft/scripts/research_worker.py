"""One restartable Slurm worker per lane. Individual run failures stay visible."""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tnft.runtime import ROOT, json_write
from research_matrix import matrix, training_config


def run_worker(stage, lane, selected=None, revision=""):
    rows, seed, budget = matrix(stage, lane)
    subset = ("_ddpo" if set(selected) <= {"A1","A2"} else "_nft") if selected else ""
    manifest = ROOT / "results/research" / f"{stage}_lane{lane}{subset}{revision}.json"
    outcomes = []
    for row in rows:
        id_, method = row["id"], row["method"]
        if selected is not None and id_ not in selected:
            continue
        budget_tag = f"{stage}_{id_}_s{seed}_lane{lane}{revision}"
        out = ROOT / "results" / budget_tag
        config = training_config(row, seed, budget)
        config_path = ROOT / "results/research/configs" / f"{budget_tag}.json"
        json_write(config_path, config)
        start = time.time()
        cmd = [sys.executable, str(ROOT / "scripts/train.py"), "--config", str(config_path),
               "--method", method, "--placebo", row["placebo"], "--tag", budget_tag,
               "--validation-prompts", "10" if stage == "screen" else "0"]
        if (out / "state.pt").is_file():
            cmd.append("--resume")
        train_status = 0 if (out / "summary.json").is_file() else subprocess.run(cmd).returncode
        finished = (out / "summary.json").is_file()
        if stage == "screen" and finished:
            eval_status = 0 if (out / "independent_validation.json").is_file() else subprocess.run(
                [sys.executable, str(ROOT / "scripts/evaluate_validation.py"), "--tag", budget_tag]).returncode
        else:
            eval_status = None
        previous = out / "timing.json"
        previous_seconds = json.loads(previous.read_text())["worker_seconds"] if previous.is_file() else 0
        elapsed = time.time() - start + previous_seconds
        if elapsed - previous_seconds > .5:
            json_write(previous, {"worker_seconds": elapsed})
        outcomes.append({"id": id_, "tag": budget_tag, "updates": config["updates"],
                         "sample_budget": budget, "train_exit": train_status,
                         "complete": finished, "evaluation_exit": eval_status})
        json_write(manifest, outcomes)
        print(json.dumps(outcomes[-1]), flush=True)
    if any(not row["complete"] or row["evaluation_exit"] not in (None, 0) for row in outcomes):
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("screen", "formal"), required=True)
    parser.add_argument("--lane", type=int, choices=(0, 1, 2), required=True)
    parser.add_argument("--only", nargs="+")
    parser.add_argument("--revision", default="")
    args = parser.parse_args()
    run_worker(args.stage, args.lane, args.only, args.revision)
