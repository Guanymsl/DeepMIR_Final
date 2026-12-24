"""C4 source lists (read-only on <EXPR4_ROOT> and the CPU track's P0-A list).  python c4_sources.py EXPR4_ROOT P0A_SOURCES OUT_DIR"""
import csv
import sys
from pathlib import Path

ROOT, P0A, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
OUT.mkdir(parents=True, exist_ok=True)
probe = list(csv.DictReader(open(P0A, newline="")))
cap = {r["prompt_id"]: r["caption"] for r in probe}
COLS = ["key", "prompt_id", "path", "caption", "ref_m3"]


def write(name, rows):
    with open(OUT / name, "w", newline="") as f:
        w = csv.DictWriter(f, COLS)
        w.writeheader()
        w.writerows(rows)
    print(name, len(rows))


def per_clip(d):
    return list(csv.DictReader(open(ROOT / d / "per_clip.csv", newline="")))


s1 = []
for arm, d in (("base", "ext/P2_Q4_modern_base_s42/run/evd"), ("nft_s43", "ext/P2_Q4_high_weak_s43_u200/run/evd"),
               ("nft_s44", "ext/P2_Q4_high_weak_s44_u200/run/evd")):
    rows = [r for r in per_clip(d) if int(r["k"]) == 0]
    assert len(rows) == 100 and all(r["prompt_id"] in cap for r in rows), (arm, len(rows))
    s1 += [{"key": f"{arm}|{r['prompt_id']}", "prompt_id": r["prompt_id"], "path": str(ROOT / r["path"]),
            "caption": cap[r["prompt_id"]], "ref_m3": r["m3"]} for r in sorted(rows, key=lambda r: r["prompt_id"])]
write("s1_transfer.csv", s1)
write("s2_probe.csv", [{"key": f"probe|{r['prompt_id']}", "prompt_id": r["prompt_id"], "path": r["path"],
                        "caption": r["caption"], "ref_m3": r.get("ref_m3", "")} for r in probe])
pool = [r for r in per_clip("ext/X06_bonpool") if r["model"] == "base" and int(r["k"]) < 16]
assert len(pool) == 800, len(pool)
write("s3_pool.csv", [{"key": f"pool|{r['prompt_id']}|k{int(r['k'])}", "prompt_id": r["prompt_id"],
                       "path": str(ROOT / r["path"]), "caption": cap[r["prompt_id"]], "ref_m3": r["m3"]}
                      for r in sorted(pool, key=lambda r: (int(r["k"]), r["prompt_id"]))])
