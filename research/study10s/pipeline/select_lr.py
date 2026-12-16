"""STANDALONE PUBLIC COPY: the controller outcome files are replaced by outcome_of(), which derives the same fields
(rows_digest, scores_sha256, log_sha256, aborted) from the job folders; usage: python -B select_lr.py --arm A3 --results RESULTS_DIR.
Deterministic learning-rate selection of one arm (FAIR_COMPARISON_SPEC.md:109-131; train/screen_rules.py v2.1, unchanged;
guard = guard.py = SCREEN_GUARD_PREREG_2026-12-16.md).  Pure CPU; runs in the gcca venv (numpy).  Called twice with the same
inputs (SCREEN_GUARD_PREREG N8): by the controller tick (advance.collect_t22_selection, which stores stdout once as
t22_selection/<arm>.json) and by run_job before the formal job, which requires byte-identical output.

Inputs, all read-only and hash-checked against the controller's accepted outcomes (after10/results/<job>.json, written by
run_job's phase-22 acceptance): the three screening jobs of the arm and the A0 reference job t22_a0_screenref.
  flags  = screen_rules.summarize_run(<screen tree>/results/<tag>, arm, planned_updates=160)  (train_log + abort.json)
  delta  = per prompt (pinned dev_screen_instr order, prereg/split_ids.json) M3(run, k=0) - M3(A0, k=0)
  guard  = guard.guard(run gen10 rows, A0 gen10 rows, ids)
  result = screen_rules.select_lr({lr: {flags, delta, guard_ok}})   (lr keys = the grid strings "1e-5", ...)
N9: if any screening job or the A0 reference is not PASS, the output is selected = null with reason
"screen grid incomplete" and nothing is computed from a partial grid.
usage: python -B select_lr.py --arm A3 --controller AFTER10_DIR --results RESULTS_DIR
Output: one JSON object on stdout (sorted keys, no timestamps), exit 0; exit 2 on an input that fails its hash check.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "train")]
import guard as G  # noqa: E402
import t22common as T  # noqa: E402

A0_JOB = "t22_a0_screenref"
INCOMPLETE = "screen grid incomplete"


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def rows_digest(folder, arm, ids):
    """sha256 over the k = 0 gen10 rows of the pinned ids, in id order (the same function as run_job.t22_rows_digest)."""
    h = hashlib.sha256()
    for ident in ids:
        h.update((Path(folder) / arm / f"{ident}_k0.json").read_bytes())
    return h.hexdigest()


def load_side(results, outcome, arm, ids):
    out = results / outcome["out"]
    rows_dir = out / "gen"
    if rows_digest(rows_dir, arm, ids) != outcome["rows_digest"]:
        raise ValueError(f"{outcome['out']}: gen10 rows changed since acceptance")
    scores_path = out / f"scores_m3_{arm}.json"
    if T.sha(scores_path) != outcome["scores_sha256"]:
        raise ValueError(f"{outcome['out']}: M3 scores changed since acceptance")
    scores = {r["example_id"]: r["score"] for r in T.read(scores_path)["rows"] if r["k"] == 0}
    rows = {i: T.read(rows_dir / arm / f"{i}_k0.json") for i in ids}
    return scores, rows


def sorted_ids_of(results):
    """dev_screen_instr ids in pinned order: read from the first complete screening/A0 folder (gen10 rows), hash-checked."""
    base = results / T.TRACK_REL / A0_JOB / "gen" / "A0"
    ids = sorted({p.name.rsplit("_k", 1)[0] for p in base.glob("*_k0.json")})
    # pinned order = order of splits10.build(...)["dev_screen_instr"]; stored by the launcher in captions_dev_screen_instr.json
    caps = results / T.TRACK_REL / A0_JOB / "captions_dev_screen_instr.json"
    order = list(T.read(caps)) if caps.is_file() else ids
    T.check_split_ids("dev_screen_instr", order)
    return order


def outcome_of(results, job, side, ids):
    """The controller's accepted-outcome fields, computed from the job folder (state PASS = launcher COMPLETED and files present)."""
    rel = (T.TRACK_REL / job).as_posix()
    out = results / rel
    info = T.read(out / "launcher_info.json") if (out / "launcher_info.json").is_file() else {}
    scores = out / f"scores_m3_{side}.json"
    if info.get("failed") or info.get("timed_out") or info.get("error") or not scores.is_file():
        return {}
    o = {"state": "PASS", "out": rel, "scores_sha256": T.sha(scores), "rows_digest": rows_digest(out / "gen", side, ids)}
    if side != "A0":
        log = out / "tree" / "results" / T.screen_tag(side, job.rsplit("_lr", 1)[1].replace("m", "-")) / "train_log.jsonl"
        o.update(log_sha256=T.sha(log), aborted=bool(info.get("aborted")))
    return o


def select(arm, controller, results):
    ids = sorted_ids_of(results)
    jobs = T.screen_jobs(arm)
    outs = {j: outcome_of(results, j, arm if j != A0_JOB else "A0", ids) for j in jobs + [A0_JOB]}
    states = {j: o.get("state") for j, o in outs.items()}
    base = {"arm": arm, "grid": list(T.ARMS[arm]["grid"]), "states": states, "a0_job": A0_JOB, "screen_jobs": jobs,
            "guard_prereg_sha256": G.PREREG_SHA256, "screen_rules_sha256": T.sha(HERE.parent / "train" / "screen_rules.py"),
            "guard_sha256": T.sha(HERE / "guard.py"), "ids_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest()}
    if any(s != "PASS" for s in states.values()):
        return dict(base, selected=None, reason=INCOMPLETE)
    import screen_rules
    a0_scores, a0_rows = load_side(results, outs[A0_JOB], "A0", ids)
    runs, detail = {}, {}
    for lr, job in zip(T.ARMS[arm]["grid"], jobs):
        o = outs[job]
        run_dir = results / o["out"] / "tree" / "results" / T.screen_tag(arm, lr)
        if T.sha(run_dir / "train_log.jsonl") != o["log_sha256"] or (run_dir / "abort.json").is_file() != o["aborted"]:
            raise ValueError(f"{job}: training log or abort marker changed since acceptance")
        scores, rows = load_side(results, o, arm, ids)
        delta = [scores[i] - a0_scores[i] for i in ids]
        flags = screen_rules.summarize_run(run_dir, arm, planned_updates=T.SCREEN_UPDATES)
        g = G.guard(rows, a0_rows, ids)
        runs[lr] = {"flags": flags["flags"], "delta": delta, "guard_ok": g["guard_ok"]}
        detail[lr] = {"job": job, "flags": flags, "guard": g, "delta_mean": sum(delta) / len(delta), "n": len(delta),
                      "outcome_digest": digest(o)}
    result = screen_rules.select_lr(runs)
    sel = result.get("selected")
    grid = list(T.ARMS[arm]["grid"])
    return dict(base, selected=sel, reason=result.get("reason"), select_lr=result, runs=detail,
                a0_outcome_digest=digest(outs[A0_JOB]),
                grid_edge=(sel is not None and sel in (grid[0], grid[-1])),
                note="FAIR_COMPARISON_SPEC.md:99-104: a selection at a grid edge is reported, the grid is never extended")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", choices=sorted(T.ARMS), required=True)
    ap.add_argument("--controller", type=Path, default=None, help=argparse.SUPPRESS)   # unused: kept for the old CLI
    ap.add_argument("--results", type=Path, required=True)
    a = ap.parse_args(argv)
    try:
        text = json.dumps(select(a.arm, a.controller, a.results.resolve()), sort_keys=True, allow_nan=False)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(json.dumps({"error": f"{type(exc).__name__}: {exc}"[:500]}))
        return 2
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
