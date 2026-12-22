"""C2 clip universe: every generated clip that an existing evaluation scored, plus training-validation audio (read only).

    python collect.py --root <EXPR4_ROOT> --out OUTDIR        -> OUTDIR/clips.csv

tier 1 = clips listed in any per_clip.csv / per_clip_p3.csv under ext/ (eval views, caches, smokes and the large
         grids X02 / X03 / BoN pool excluded) + the original Expr4 test100 folders outputs/<group>/ and data/references.
tier 2 = training-validation audio ext/<ID>/run/val[_raw]/round_NNN/*.wav and runs/<method>/val/round_NNN/*.wav.
One row per (listing, clip); the same WAV may appear in several listings (e.g. formal/per_clip.csv and per_clip_p3.csv);
features are computed once per path.  Recorded production metrics are copied as they are.
"""
from __future__ import annotations

import argparse
import csv
import os
import re
from pathlib import Path

SKIP_ITEMS = re.compile(r"^(XS_|X02_|X03_|X0\d_bon|X06|.*smoke.*|.*SMOKE.*)")
METRICS = ("m3", "clap", "kl_passt", "ce", "cu", "pc", "pq", "centroid_hz", "rolloff85_hz", "hf_ratio")
COLS = (["path", "tier", "item", "sub", "listing", "fmt", "model", "prompt_id", "k", "cfg_scale", "steps",
         "prompt_set", "round", "variant"] + list(METRICS))


def prompt_set(pid: str) -> str:
    p = pid.lower()
    for key, name in (("test", "test100"), ("dev", "D100"), ("val", "VAL"), ("train", "TRAIN")):
        if key in p:
            return name
    return "other"


def resolve(root: Path, rel: str, csv_dir: Path):
    for base in (root, csv_dir):
        q = (base / rel) if not os.path.isabs(rel) else Path(rel)
        if q.is_file():
            return os.path.relpath(q, root)
    return None


def from_per_clip(root: Path, f: Path):
    item = f.relative_to(root / "ext").parts[0]
    sub = "/".join(f.parent.relative_to(root / "ext" / item).parts)
    sub = re.sub(r"/?formal$", "", sub)
    fmt = "p3" if f.name.startswith("per_clip_p3") else "score"
    with open(f, newline="") as fh:
        for r in csv.DictReader(fh):
            p = resolve(root, r.get("path", ""), f.parent)
            if p is None:
                continue
            pid = r.get("prompt_id", "")
            yield {"path": p, "tier": 1, "item": item, "sub": sub, "listing": os.path.relpath(f, root), "fmt": fmt,
                   "model": r.get("model", "") or (sub.split("/")[-1] if sub else ""), "prompt_id": pid,
                   "k": r.get("k", r.get("seed", "")), "cfg_scale": r.get("cfg_scale", ""), "steps": r.get("steps", ""),
                   "prompt_set": prompt_set(pid), "round": "", "variant": "",
                   **{m: r.get(m, "") for m in METRICS}}


def val_parse(stem: str, m3: dict):
    """(prompt_id, k, m3) of a validation wav.  Validation audio is <sample_id>.wav (e.g. e4_val_007.wav); the seed
    is seed_for("expr4_val", sample_id) and is recorded in val_m3.csv, not in the name.  Only an explicit _s<N> /
    _seed<N> suffix is split off (other layouts)."""
    if stem in m3:
        return stem, m3[stem][0], m3[stem][1]
    mm = re.match(r"^(.+)_(?:s|seed)(\d+)$", stem)
    if mm and mm.group(1) in m3:
        return mm.group(1), mm.group(2), m3[mm.group(1)][1]
    if mm:
        return mm.group(1), mm.group(2), ""
    return stem, "", ""


def val_rounds(root: Path, run: Path, item: str):
    for vname in ("val", "val_raw"):
        vd = run / vname
        if not vd.is_dir():
            continue
        for rd in sorted(vd.glob("round_*")):
            m3 = {}                                   # sample_id -> (seed, m3); train.py writes <sample_id>.wav
            vm = rd / "val_m3.csv"
            if vm.is_file():
                with open(vm, newline="") as fh:
                    for r in csv.DictReader(fh):
                        m3[r.get("sample_id", "")] = (str(r.get("seed", "")), r.get("m3", ""))
            for w in sorted(rd.glob("*.wav")):
                pid, k, mval = val_parse(w.stem, m3)
                yield {"path": os.path.relpath(w, root), "tier": 2, "item": item, "sub": f"{run.name}/{vname}",
                       "listing": os.path.relpath(rd, root), "fmt": "val", "model": f"{vname}:{rd.name[6:]}",
                       "prompt_id": pid, "k": k, "cfg_scale": "", "steps": "", "prompt_set": prompt_set(pid),
                       "round": int(rd.name[6:]), "variant": vname,
                       **{x: (mval if x == "m3" else "") for x in METRICS}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for d in sorted((root / "ext").iterdir()):
        if not d.is_dir() or d.name in ("cache", "data", "analysis") or SKIP_ITEMS.match(d.name):
            continue
        for f in sorted(d.rglob("per_clip*.csv")):
            if "evalview" in f.parts or "cache" in f.parts:
                continue
            rows.extend(from_per_clip(root, f))
        run = d / "run" if (d / "run").is_dir() else None
        if run is not None:
            rows.extend(val_rounds(root, run, d.name))
    for grp in ("baseline", "ddpo", "diffusion_nft"):
        for w in sorted((root / "outputs" / grp).glob("*.wav")):
            rows.append({"path": os.path.relpath(w, root), "tier": 1, "item": "expr4_formal", "sub": "outputs",
                         "listing": f"outputs/{grp}", "fmt": "formal", "model": grp, "prompt_id": w.stem, "k": "0",
                         "cfg_scale": "", "steps": "", "prompt_set": prompt_set(w.stem), "round": "", "variant": "",
                         **{m: "" for m in METRICS}})
    for w in sorted((root / "data" / "references").glob("*.wav")):
        rows.append({"path": os.path.relpath(w, root), "tier": 1, "item": "expr4_formal", "sub": "references",
                     "listing": "data/references", "fmt": "formal", "model": "reference", "prompt_id": w.stem,
                     "k": "0", "cfg_scale": "", "steps": "", "prompt_set": prompt_set(w.stem), "round": "",
                     "variant": "", **{m: "" for m in METRICS}})
    for m in ("ddpo", "diffusion_nft"):
        run = root / "runs" / m
        if run.is_dir():
            rows.extend(val_rounds(root, run, f"expr4_{m}"))
    with open(out / "clips.csv", "w", newline="") as f:
        w = csv.DictWriter(f, COLS)
        w.writeheader()
        w.writerows(rows)
    paths = {}
    for r in rows:
        paths.setdefault(r["tier"], set()).add(r["path"])
    print(f"clips.csv: {len(rows)} rows; unique paths tier1 {len(paths.get(1, ()))}, tier2 {len(paths.get(2, ()))}")


if __name__ == "__main__":
    main()
