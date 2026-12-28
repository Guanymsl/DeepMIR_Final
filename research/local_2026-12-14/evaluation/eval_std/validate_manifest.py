"""Validate an evaluation manifest before extraction (run on the cluster before eval_std/extract.py).

Checks: required columns; (set, uid) unique; example_id non-empty (except set=cf transforms are keyed by base
clip) and unique within (set, training_seed, arm, transform); the same prompt has the same generation_seed across
arms (paired comparisons pair on example_id; M4); uid == sha1(path|transform)[:16]; transform known; every example_id is in
the allowed development-id list (one id per line; the caller supplies the first 300 candidates ONLY - this script never
reads the candidate list itself, so it cannot touch the frozen confirmation prompts); optional --check-audio verifies
48 kHz / 30 s / stereo / finite for every distinct path.
usage: python eval_std/validate_manifest.py MANIFEST.csv --allowed-ids dev_ids.txt [--check-audio]"""
import argparse, csv, hashlib, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core  # noqa: E402

REQUIRED = ["uid", "set", "budget", "arm", "training_seed", "example_id", "generation_seed", "transform", "caption", "path"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest")
    ap.add_argument("--allowed-ids", required=True)
    ap.add_argument("--check-audio", action="store_true")
    a = ap.parse_args(argv)
    allowed = {l.strip() for l in Path(a.allowed_ids).read_text(encoding="utf-8").splitlines() if l.strip()}
    rows = list(csv.DictReader(open(a.manifest, encoding="utf-8", newline="")))
    errs = []
    if not rows:
        errs.append("empty manifest")
    miss = [c for c in REQUIRED if rows and c not in rows[0]]
    if miss:
        errs.append(f"missing columns {miss}")
        print("\n".join(errs)); return 1
    seen = set()
    for i, r in enumerate(rows):
        key = (r["set"], r["uid"])
        if key in seen:
            errs.append(f"row {i}: duplicate (set, uid) {key}")
        seen.add(key)
        if r["uid"] != core.uid(r["path"], r["transform"]):
            errs.append(f"row {i}: uid mismatch")
        if r["transform"] not in core.TRANSFORMS:
            errs.append(f"row {i}: unknown transform {r['transform']}")
        if r["example_id"] and r["example_id"] not in allowed:
            errs.append(f"row {i}: example_id not in the allowed development list")
    by = {}
    for i, r in enumerate(rows):
        if not r["example_id"]:
            errs.append(f"row {i}: empty example_id (cannot be paired)")
            continue
        cell = (r["set"], r["training_seed"], r["arm"], r["transform"])
        if r["example_id"] in by.setdefault(cell, {}):
            errs.append(f"row {i}: duplicate example_id within {cell}")
        by[cell][r["example_id"]] = r["generation_seed"]
    for (st, sd, arm, tr), ids in by.items():
        for (st2, sd2, arm2, tr2), ids2 in by.items():
            if (st, sd, tr) == (st2, sd2, tr2) and arm < arm2:
                for e in set(ids) & set(ids2):
                    if ids[e] != ids2[e]:
                        errs.append(f"generation_seed differs across arms {arm}/{arm2} for one prompt in {st}/s{sd}")
    if a.check_audio:
        for p in sorted({r["path"] for r in rows}):
            try:
                core.load(core.BASE / p if not Path(p).is_absolute() else Path(p))
            except Exception as e:
                errs.append(f"audio {p}: {e}")
    print(f"{len(rows)} rows, {len(seen)} unique (set, uid); {len(errs)} problems")
    for e in errs[:50]:
        print(" ", e)
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main())
