"""S6: do the evaluation clips of the new seeds belong to the same prompts, captions and generation seeds as those of Base?  Prints no score.
usage: python3 pair_s6.py EXT_ROOT [item ...]     reads only manifest.csv, STATUS.json and run/STATUS.json; exit code 1 if anything differs"""
import csv, json, sys
from pathlib import Path
E = Path(sys.argv[1]); items = sys.argv[2:] or [f"P2_Q4_high_weak_s{s}_u200" for s in range(43, 48)]
R = lambda p: list(csv.DictReader(open(p, encoding="utf-8")))
KEYS = ("caption_sha256", "k", "seed", "cfg_scale", "steps")          # every one of them must be there: a missing column is a failure, not a match
base = {x["prompt_id"]: x for x in R(E/"X01_cfg_1v7/manifest.csv") if x["model"] == "base" and float(x["cfg_scale"]) == 1}
bad = 0 if len(base) == 100 else 1; print("Base prompts", len(base))
for i in items:
    p = E/i/"run/evd/manifest.csv"
    if not p.is_file(): print(i, "no manifest"); bad += 1; continue
    rows = R(p); a = {x["prompt_id"]: x for x in rows}; there = all(x.get(k) not in (None, "") for k in KEYS for x in rows + list(base.values()))
    same = {k: there and a.keys() == base.keys() and all(a[q][k] == base[q][k] or (k != "caption_sha256" and float(a[q][k]) == float(base[q][k])) for q in a) for k in KEYS}
    st = json.loads((E/i/"STATUS.json").read_text()); run = json.loads((E/i/"run/STATUS.json").read_text())
    ok = len(rows) == len(a) == 100 and all(same.values()) and st["state"] == "PASS"; bad += not ok
    print("ok " if ok else "BAD", i, st["state"], "clips", len(rows), "columns there", there, "same", same, "different captions", len({x["caption_sha256"] for x in rows}), "checkpoints", len({x["checkpoint_sha256"] for x in rows}), {k: str(v)[:12] for k, v in run.items() if "fingerprint" in k})
print("PAIRING", "PASS" if not bad else f"FAIL ({bad})"); sys.exit(bool(bad))
