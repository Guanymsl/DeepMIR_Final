"""RD1: the check between the first training (RD_A_s42) and the other eleven (phase3/docs/W33_MECHANISM_PREREG.md, section 13).

The frozen request asks to see, before the next run starts, that the three rd1_* files of the first finished run are registered in
`outputs` of its STATUS.json (run_ext drops a file that does not exist without a word). This item looks at that, and lets the
frozen extractor and the frozen analysis read the one run with the checks they will apply later: a log that they would refuse is
found after one training and not after twelve. It writes yes or no, names and the texts of the checks; no reward, level or metric
value leaves it, and it labels nothing. FAIL: the controller does not start the other trainings.

exp: run, files [..], package {folder (beside the expr4 root), sha256 (of its SHA256SUMS), timeout_s}.
The package is read in a process of its own (python -I): it has modules with the names of ours (band_reward)."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

MARK = "RD1_FIRST_CHECK "


def read_run(package: Path, root: Path, run: str, want: str) -> dict:
    """The checks of the frozen package on one finished run; {"error": None or text, "deviations": [texts that are only reported]}."""
    import contextlib
    import hashlib
    import io
    sums = package / "SHA256SUMS"
    if not sums.is_file() or hashlib.sha256(sums.read_bytes()).hexdigest() != want:
        return {"error": "the package is missing or has another stamp", "deviations": []}
    sys.path.insert(0, str(package))
    dev, said = [], io.StringIO()
    try:
        with contextlib.redirect_stdout(said):
            import rd1_extract as E
            import rd1_analyze as A             # importing it takes no lock and reads no table: only its main() does
            E.stamped()
            rec, r = E.run_record(root, run)
            p = root / "ext" / run / "run/rd1_training_clips.csv"
            E.X.record(root, run, p)
            rows = E.need(E.X.rd(p), E.LOG, f"{run} rd1_training_clips.csv")
            E.in_run(root, run, run, [x["prompt_id"] for x in E.base_rows(root)[0]], r["checkpoints"]["125"])
            dev = list(A.check_run(run, rec, r, rows, E.first_round(root, int(run[-2:])))) + list(rec["notes"])
            if E.displacement(root, run) is None:
                dev.append(f"{run}: the adapter displacement cannot be read")
    except (Exception, SystemExit) as e:        # the package stops with SystemExit(text)
        return {"error": f"{type(e).__name__}: {e}"[:600], "deviations": dev}
    return {"error": None, "deviations": dev + [x for x in said.getvalue().splitlines() if x.strip()]}


def run(cfg: dict, exp: dict, out: Path, log) -> dict:
    import subprocess

    import common as C
    from ext import check, result
    out, root, it, pk, failed = Path(out), C.root(cfg), exp["run"], exp["package"], []
    if not re.fullmatch("[0-9a-f]{64}", str(pk.get("sha256"))):
        raise ValueError("package.sha256 must be the full sha256 of its SHA256SUMS")
    st = C.read_json(root / "ext" / it / "STATUS.json", {}) or {}
    check(failed, f"{it}_is_PASS", st.get("state") == "PASS")
    for f in exp["files"]:
        check(failed, f"in_outputs:{f}", f"ext/{it}/{f}" in (st.get("outputs") or {}))
    package, ans = root.parent / pk["folder"], {"error": "not read: " + ", ".join(failed), "deviations": []}
    if not failed:
        cmd = [sys.executable, "-I", "-B", "-X", "utf8", str(Path(__file__).resolve()), str(package), str(root), it, pk["sha256"]]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", timeout=float(pk.get("timeout_s", 300)))
            line = [x for x in r.stdout.splitlines() if x.startswith(MARK)]
            ans = json.loads(line[-1][len(MARK):]) if r.returncode == 0 and line else {
                "error": f"the reading process ended with exit code {r.returncode}: {r.stderr[-400:]}", "deviations": []}
        except subprocess.TimeoutExpired:
            ans = {"error": "the reading process timed out", "deviations": []}
        check(failed, "readable_by_the_frozen_package", ans["error"] is None)
    notes = ([ans["error"]] if ans["error"] else []) + ans["deviations"]
    C.write_json(out / "rd1_first_check.json", {"id": exp["id"], "run": it, "pass": not failed, "failed": failed, "files": exp["files"],
                                                "package_sha256": pk["sha256"], "notes": notes})
    log(f"{it}: {'PASS' if not failed else 'FAIL'} {failed} {notes}")
    return result({"gate_pass": int(not failed)}, {"gate_pass": 1}, failed, notes, [out / "rd1_first_check.json"])


if __name__ == "__main__":
    print(MARK + json.dumps(read_run(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4])))
