"""Source lists for P0-A scoring (existing Base clips only; nothing is generated).

    python make_sources.py --root <EXPR4_ROOT> --set d100_base --out SRC.csv
    python make_sources.py --root <EXPR4_ROOT> --set test100_base --out SRC.csv

d100_base: the X05_m3probe 'base:identity' clips = X01_cfg_1v7 base, CFG 1, 50 steps, k 0, RTX 5090 (one per D100
           prompt, float32 copies sha-recorded by X05).  ref_m3 / ref_clap = X05's production scores of those clips.
test100_base: P3_TEST_B0 base clips (RTX 5090, formal test100).  Used only to replicate the D100 dose-response; never
           to choose a setting.
Captions: gen_prompt (the text the generator and M3 receive), from <EXPR4_ROOT>/ext/data/dev.csv for D100.
"""
from __future__ import annotations

import argparse
import csv
import glob
import os


def rd(p):
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def resolve(root, path, csv_dir):
    if os.path.isabs(path) and os.path.exists(path):
        return path
    for base in (root, csv_dir):
        q = os.path.join(base, path)
        if os.path.exists(q):
            return q
    return None


def d100_base(root):
    dev = {r["sample_id"]: r for r in rd(os.path.join(root, "ext", "data", "dev.csv"))}
    pc = os.path.join(root, "ext", "X05_m3probe", "per_clip.csv")
    out = []
    for r in rd(pc):
        if r["model"] != "base:identity":
            continue
        p = resolve(root, r["path"], os.path.dirname(pc))
        if p is None:
            raise SystemExit(f"missing clip {r['path']}")
        out.append({"prompt_id": r["prompt_id"], "path": p, "caption": dev[r["prompt_id"]]["gen_prompt"],
                    "ref_m3": r.get("m3", ""), "ref_clap": r.get("clap", ""), "sha256": r.get("sha256", "")})
    return sorted(out, key=lambda r: r["prompt_id"])


def test100_base(root):
    files = sorted(glob.glob(os.path.join(root, "ext", "P3_TEST_B0", "B0", "per_clip_p3.csv")))
    if not files:
        raise SystemExit("P3_TEST_B0/B0/per_clip_p3.csv not found")
    caps = {}
    tcsv = os.path.join(root, "data", "test.csv")            # dataset.prepare: sample_id e4_test_NNN, gen_prompt
    if os.path.isfile(tcsv):
        for r in rd(tcsv):
            if r.get("sample_id") and r.get("gen_prompt"):
                caps[r["sample_id"]] = r["gen_prompt"]
    for f in glob.glob(os.path.join(root, "ext", "P3_TEST_B0", "**", "*.csv"), recursive=True):
        try:
            rows = rd(f)
        except Exception:  # noqa: BLE001
            continue
        if rows and "gen_prompt" in rows[0] and "prompt_id" in rows[0]:
            for r in rows:
                caps.setdefault(r["prompt_id"], r["gen_prompt"])
    out = []
    for r in rd(files[0]):
        p = resolve(root, r["path"], os.path.dirname(files[0]))
        if p is None or r["prompt_id"] not in caps:
            continue
        out.append({"prompt_id": r["prompt_id"], "path": p, "caption": caps[r["prompt_id"]],
                    "ref_m3": r.get("m3", ""), "ref_clap": r.get("clap", ""), "sha256": r.get("sha256", "")})
    return sorted(out, key=lambda r: r["prompt_id"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--set", choices=("d100_base", "test100_base"), required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = d100_base(a.root) if a.set == "d100_base" else test100_base(a.root)
    if not rows:
        raise SystemExit(f"{a.set}: 0 sources (captions or clips not found)")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, ["prompt_id", "path", "caption", "ref_m3", "ref_clap", "sha256"])
        w.writeheader()
        w.writerows(rows)
    print(f"{a.set}: {len(rows)} sources -> {a.out}")


if __name__ == "__main__":
    main()
