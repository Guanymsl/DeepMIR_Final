"""Anonymised numeric export of per-clip RM rewards + quality for the A12 study (runs on the lab cluster).

Reads the per-clip JSONs ($H/outputs/<set>/<ARM>/*.json) and ~/claude_eval/results/perclip/<set>.perclip.json, and writes
one JSON with, per clip: family (training seed), arm label, anonymised prompt index sha256(salt + example_id)[:10]
(random salt, never stored or printed), r[30] and the quality metrics. No example ids, captions, paths or host names.
Duplicated copies (same checkpoint, bit-identical r) are verified and dropped; quality differences between copies are
reported as integrity numbers only.  Pure stdlib.  usage: python3 export_anon.py OUTPUT_JSON
"""
import glob
import hashlib
import json
import math
import os
import secrets
import sys

H = os.path.expanduser("~/tnft_r2_microbatch_v1_20261213/outputs")
PC = os.path.expanduser("~/claude_eval/results/perclip")
QUAL = ("PQ", "CE", "CU", "PC", "MuQ_text_sim", "fade_cancel", "last1_rel_db")
R0A6 = sorted(glob.glob(os.path.join(H, "fact_r0_a6_*_s46")))
assert len(R0A6) == 1, "expected exactly one fact_r0_a6 set"
R0A6 = os.path.basename(R0A6[0])
# (set, folder) -> (family, arm label, role); role: keep / replicate / dup:<label>
PLAN = [
    ("meas_a0_fixdev_lane1_s46", "A0", "F46", "A0", "keep"),
    ("meas_a0_fixdev_lane1_s46", "A3", "F46", "A3", "keep"),
    ("meas_a0_fixdev_lane1_s46", "A6", "F46", "A6", "keep"),
    ("fact_r0_a3_lane1_s46", "R0A3", "F46", "R0A3", "keep"),
    (R0A6, "R0A6", "F46", "R0A6", "keep"),
    ("dm_pd_lane1_s46", "PDA6", "F46", "PDA6", "keep"),
    ("dm_lr_lane1_s46", "DMA6", "F46", "DMA6", "keep"),
    ("meas_a0_fixdev_lane1_s42", "A0", "F42", "A0", "keep"),
    ("meas_a0_fixdev_lane1_s42", "A3", "F42", "A3", "keep"),
    ("meas_a0_fixdev_lane1_s42", "A6", "F42", "A6", "keep"),
    ("fair_a1_lr3e4_s42_2560", "A3", "F42", "A3rep", "replicate"),
    ("fair_a1_lr3e4_s42_2560", "A6", "F42", "DDPO_lr3e4_2560", "keep"),
    ("fair_ddpo_lr1e4_1280_s42_eval", "A3", "F42", "A3u320", "keep"),
    ("fair_ddpo_lr1e4_1280_s42_eval", "A6", "F42", "DDPO_lr1e4_1280", "keep"),
    ("fair_ddpo_lr6e4_1280_s42_eval", "A6", "F42", "DDPO_lr6e4_1280", "keep"),
    ("fair_lr_nft_high_s42_retry1", "A3", "F42", "A3hi", "keep"),
    ("fair_lr_nft_high_s42_retry1", "A6", "F42", "A6hi", "keep"),
    ("fair_long_pair_5090_s43", "A3", "F43", "A3", "keep"),
    ("fair_long_pair_5090_s43", "A6", "F43", "A6", "keep"),
    ("fair_long_pair_5090_s44", "A3", "F44", "A3", "keep"),
    ("fair_long_pair_5090_s44", "A6", "F44", "A6", "keep"),
]
DUPS = [  # copies that must be bit-identical (r) to the kept copy: (set, folder, family, label)
    *[(s, a, "F46", a) for s in ("fact_r0_a3_lane1_s46", R0A6, "dm_pd_lane1_s46", "dm_lr_lane1_s46") for a in ("A3", "A6")],
    ("fair_ddpo_lr6e4_1280_s42_eval", "A3", "F42", "A3u320"),
]


def load(setname, folder):
    clips = {}
    for f in sorted(glob.glob(os.path.join(H, setname, folder, "*.json"))):
        d = json.load(open(f))
        r = [float(v) for v in d["r"]]
        if len(r) != 30 or not all(math.isfinite(v) for v in r):
            raise ValueError("bad r")
        clips[(d["example_id"], int(d["generation_seed"]))] = {"r": r, "ckpt": d["checkpoint"]}
    rows = json.load(open(os.path.join(PC, f"{setname}.perclip.json")))["rows"]
    q = {}
    for row in rows:
        if row["arm"] == folder:
            k = (row["example_id"], int(row["generation_seed"]))
            if k in q:
                raise ValueError("duplicate perclip row")
            q[k] = {m: float(row[m]) for m in QUAL}
    if set(q) != set(clips) or len(clips) != 24:
        raise ValueError(f"join mismatch {len(clips)} clips vs {len(q)} rows")
    for k in clips:
        if not all(math.isfinite(v) for v in q[k].values()):
            raise ValueError("nonfinite quality")
        clips[k].update(q[k])
    return clips


def main(out):
    salt = secrets.token_hex(32)
    anon = lambda ex: hashlib.sha256((salt + ex).encode()).hexdigest()[:10]
    kept, out_rows, integrity = {}, [], {"duplicates": [], "families": {}}
    for setname, folder, fam, label, role in PLAN:
        c = load(setname, folder)
        kept[(fam, label)] = c
        for (ex, seed), v in sorted(c.items()):
            out_rows.append({"family": fam, "arm": label, "prompt": anon(ex), "replicate": role == "replicate",
                             "r": v["r"], **{m: v[m] for m in QUAL}})
    for setname, folder, fam, label in DUPS:
        c, ref = load(setname, folder), kept[(fam, label)]
        same_r = set(c) == set(ref) and all(c[k]["r"] == ref[k]["r"] for k in c)
        same_ck = all(c[k]["ckpt"] == ref[k]["ckpt"] for k in c)
        if not (same_r and same_ck):
            raise ValueError("duplicate copy differs; refusing to drop it")
        integrity["duplicates"].append({"family": fam, "arm": label, "r_identical": True, "same_checkpoint": True,
                                        "max_abs_diff": {m: max(abs(c[k][m] - ref[k][m]) for k in c) for m in QUAL}})
    # replicate (same checkpoint, regenerated): checkpoint identity check only
    rep, ref = load("fair_a1_lr3e4_s42_2560", "A3"), kept[("F42", "A3")]
    integrity["replicate_same_checkpoint"] = all(rep[k]["ckpt"] == ref[k]["ckpt"] for k in rep) and set(rep) == set(ref)
    integrity["replicate_r_identical_fraction"] = sum(rep[k]["r"] == ref[k]["r"] for k in rep) / len(rep)
    prompts_by_fam = {}
    for row in out_rows:
        prompts_by_fam.setdefault(row["family"], {}).setdefault(row["arm"], set()).add(row["prompt"])
    allp = None
    for fam, arms in sorted(prompts_by_fam.items()):
        ps = list(arms.values())
        if any(p != ps[0] for p in ps):
            raise ValueError("prompt sets differ within family")
        allp = ps[0] if allp is None else allp
        integrity["families"][fam] = {"arms": sorted(arms), "n_prompts": len(ps[0]),
                                      "same_prompts_as_other_families": ps[0] == allp}
    doc = {"meta": {"description": "Anonymised per-clip RM per-second rewards and quality metrics, 24 development prompts. "
                                   "prompt = sha256(random unsaved salt + id)[:10]. family = training seed.",
                    "quality_fields": list(QUAL), "n_clips": len(out_rows),
                    "seconds": "r[0..29] = seconds 1..30; body = 1..24, tail = 25..30"},
           "integrity": integrity, "clips": out_rows}
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(doc, f)
    print("clips", len(out_rows))
    print(json.dumps(integrity, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
