"""Tests of e2b_sources.py on fake folders in a temporary directory.  python test_e2b_sources.py"""
import csv
import subprocess
import sys
import tempfile
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent / "e2b_sources.py"
PIDS = ["p02", "p00", "p01"]


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def clips(folder, model, m3, k=0, pids=PIDS):
    return [{"prompt_id": p, "k": k, "model": model, "path": f"{folder}/{model}_{p}_k{k}.wav", "m3": f"{m3}{p[1:]}"}
            for p in pids]


def run(root, base="base_run", arm="arm_run", extra=("--no-exist-check",)):
    out = root / "out" / "src.csv"
    if out.is_file():
        out.unlink()
    res = subprocess.run([sys.executable, str(SCRIPT), str(root), str(root / "p0a.csv"), str(out), str(base), str(arm),
                          *extra], capture_output=True, text=True)
    return res, out


def blocked(root, needle, **kw):
    res, out = run(root, **kw)
    assert res.returncode != 0, (needle, res.stdout)
    assert needle in res.stderr, (needle, res.stderr)
    assert not out.exists() and not list(root.glob("out/*")), needle


def main():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        caps = [{"prompt_id": p, "caption": f"caption, {p}"} for p in PIDS]
        base = clips("base_run", "base", "1.") + clips("base_run", "base", "9.", k=1) + clips("base_run", "other", "8.")
        arm = clips("arm_run", "base", "7.") + clips("arm_run", "nft", "2.") + clips("arm_run", "nft", "9.", k=1)

        def reset():
            write(root / "p0a.csv", caps)
            write(root / "base_run" / "per_clip.csv", base)
            write(root / "arm_run" / "per_clip.csv", arm)

        reset()
        want = [{"key": f"{tag}|{p}", "prompt_id": p, "path": str(root / f"{d}/{m}_{p}_k0.wav"),
                 "caption": f"caption, {p}", "ref_m3": f"{v}{p[1:]}"}
                for tag, d, m, v in (("base", "base_run", "base", "1."), ("rl", "arm_run", "nft", "2."))
                for p in sorted(PIDS)]
        for kw in ({}, {"base": root / "base_run", "arm": root / "arm_run"}):   # relative and absolute folders
            res, out = run(root, **kw)
            assert res.returncode == 0, res.stderr
            assert "base rows 3" in res.stdout and "rl rows 3 (model nft)" in res.stdout, res.stdout
            with open(out, newline="") as f:
                reader = csv.DictReader(f)
                assert reader.fieldnames == ["key", "prompt_id", "path", "caption", "ref_m3"]
                assert list(reader) == want
            out.unlink()

        # existence check: blocks while any file is missing, passes once all are there
        blocked(root, "audio file not found", extra=())
        for r in want:
            Path(r["path"]).touch()
        res, out = run(root, extra=())
        assert res.returncode == 0, res.stderr
        Path(want[-1]["path"]).unlink()
        blocked(root, "audio file not found", extra=())
        out.unlink(missing_ok=True)

        write(root / "arm_run" / "per_clip.csv", [r for r in arm if not (r["model"] == "nft" and r["prompt_id"] == "p01")])
        blocked(root, "different prompts")
        reset()
        write(root / "arm_run" / "per_clip.csv", arm + clips("arm_run", "nft", "3.", pids=["p01"]))
        blocked(root, "more than one row")
        reset()
        write(root / "p0a.csv", caps[1:])
        blocked(root, "no caption")
        reset()
        write(root / "arm_run" / "per_clip.csv", arm + clips("arm_run", "ddpo", "4."))
        blocked(root, "exactly one non-base model")
        res, out = run(root, extra=("--no-exist-check", "--arm-model", "ddpo"))
        assert res.returncode == 0 and "model ddpo" in res.stdout, res.stderr
        out.unlink()
        reset()
        write(root / "base_run" / "per_clip.csv", [r for r in base if r["model"] != "base"])
        blocked(root, "no rows with k = 0 and model = base")
    print("e2b_sources: all checks passed")


if __name__ == "__main__":
    main()
