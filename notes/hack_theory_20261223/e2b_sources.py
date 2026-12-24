"""E2b source list for c4_multihead.py: the Base clips and the trained-arm clips of one seed (k = 0), read-only.

python e2b_sources.py EXPR4_ROOT P0A_SOURCES OUT_CSV BASE_DIR ARM_DIR [--base-model base] [--arm-model MODEL]
                      [--no-exist-check]
BASE_DIR / ARM_DIR hold per_clip.csv (relative to EXPR4_ROOT, or absolute).  key = base|<prompt_id> or rl|<prompt_id>.
Any inconsistency ends with a non-zero code before OUT_CSV is written.
"""
import argparse
import csv
import os
import sys
from pathlib import Path

COLS = ["key", "prompt_id", "path", "caption", "ref_m3"]


def fail(msg):
    sys.exit(f"e2b_sources: ERROR: {msg}")


def read_csv(path, need):
    try:
        with open(path, newline="") as f:
            reader = csv.DictReader(f)
            missing = [c for c in need if c not in (reader.fieldnames or [])]
            if missing:
                fail(f"{path}: missing column(s) {missing}")
            rows = list(reader)
    except (OSError, UnicodeError, csv.Error) as e:
        fail(f"cannot read {path}: {e}")
    for n, r in enumerate(rows, 2):
        if any(r[c] is None for c in need):
            fail(f"{path}: line {n} is truncated")
    return rows


def rows_k0(path):
    rows = read_csv(path, ["prompt_id", "k", "model", "path", "m3"])
    try:
        return [r for r in rows if int(r["k"]) == 0]
    except ValueError as e:
        fail(f"{path}: k is not an integer ({e})")


def by_prompt(rows, where):
    out = {}
    for r in rows:
        if r["prompt_id"] in out:
            fail(f"{where}: prompt {r['prompt_id']} has more than one row at k = 0")
        out[r["prompt_id"]] = r
    return out


def main():
    ap = argparse.ArgumentParser()
    for name in ("expr4_root", "p0a_sources", "out_csv", "base_dir", "arm_dir"):
        ap.add_argument(name)
    ap.add_argument("--base-model", default="base")
    ap.add_argument("--arm-model")
    ap.add_argument("--no-exist-check", action="store_true")
    a = ap.parse_args()
    root = Path(a.expr4_root).absolute()
    base_csv, arm_csv = root / a.base_dir / "per_clip.csv", root / a.arm_dir / "per_clip.csv"

    base = [r for r in rows_k0(base_csv) if r["model"] == a.base_model]
    if not base:
        fail(f"{base_csv}: no rows with k = 0 and model = {a.base_model}")
    arm_all = rows_k0(arm_csv)
    model = a.arm_model
    if model is None:
        found = sorted({r["model"] for r in arm_all} - {a.base_model})
        if len(found) != 1:
            fail(f"{arm_csv}: expected exactly one non-base model at k = 0, found {found} (give --arm-model)")
        model = found[0]
    arm = [r for r in arm_all if r["model"] == model]
    if not arm:
        fail(f"{arm_csv}: no rows with k = 0 and model = {model}")
    if model == a.base_model and base_csv.resolve() == arm_csv.resolve():
        fail(f"both arms are model {model} of {base_csv}")

    base, arm = by_prompt(base, base_csv), by_prompt(arm, arm_csv)
    if set(base) != set(arm):
        fail(f"the two arms hold different prompts: {len(set(base) - set(arm))} only in base "
             f"{sorted(set(base) - set(arm))[:5]}, {len(set(arm) - set(base))} only in the trained arm "
             f"{sorted(set(arm) - set(base))[:5]}")
    cap = {r["prompt_id"]: r["caption"] for r in read_csv(a.p0a_sources, ["prompt_id", "caption"])}
    nocap = sorted(p for p in base if not cap.get(p))
    if nocap:
        fail(f"{a.p0a_sources}: no caption for {len(nocap)} prompt(s) {nocap[:5]}")

    out = []
    for tag, rows in (("base", base), ("rl", arm)):
        for pid in sorted(rows):
            r = rows[pid]
            if not r["path"]:
                fail(f"{tag} arm, prompt {pid}: empty path")
            path = root / r["path"]
            if not a.no_exist_check and not path.is_file():
                fail(f"{tag} arm, prompt {pid}: audio file not found: {path}")
            out.append({"key": f"{tag}|{pid}", "prompt_id": pid, "path": str(path), "caption": cap[pid],
                        "ref_m3": r["m3"]})

    dst = Path(a.out_csv)
    tmp = dst.with_name(dst.name + ".tmp")
    try:
        dst.parent.mkdir(parents=True, exist_ok=True)
        with open(tmp, "w", newline="") as f:
            w = csv.DictWriter(f, COLS)
            w.writeheader()
            w.writerows(out)
        os.replace(tmp, dst)
    except (OSError, UnicodeError) as e:
        if tmp.is_file():
            tmp.unlink()
        fail(f"cannot write {dst}: {e}")
    print(f"e2b_sources: base rows {len(base)} (model {a.base_model}), rl rows {len(arm)} (model {model}) -> {dst}")


if __name__ == "__main__":
    main()
