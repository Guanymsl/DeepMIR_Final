"""LIST.csv (key,path) of the 2,500 stored clips; every file must match the sha256 recorded when it was made.  python make_list.py EXPR4_ROOT LIST.csv"""
import csv, hashlib, sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
R = Path(sys.argv[1]); rd = lambda p: csv.DictReader(open(R / "ext" / p, newline="", encoding="utf-8"))
L = [(f"pool|{r['prompt_id']}|{r['k']}", r["path"], r["sha256"]) for r in rd("X06_bonpool/per_clip.csv") if r["model"] == "base"]
for a in ("R0", "R1", "R2", "R3", "RPC"):
    for s in (42, 43, 44):
        for m in ("base", "raw_u200", "ema_u200"): L += [(f"run|{a}|{s}|{m}|{r['prompt_id']}", r["path"], r["sha256"]) for r in rd(f"P3E_CK_{a}_s{s}_S5/{m}/per_clip_p3.csv")]
assert len(L) == len({k for k, _, _ in L}) == 2500, len(L)
with ThreadPoolExecutor(2) as ex: bad = [x[0] for x, ok in zip(L, ex.map(lambda x: hashlib.sha256((R / x[1]).read_bytes()).hexdigest() == x[2], L)) if not ok]
assert not bad, bad[:5]
w = csv.writer(open(sys.argv[2], "w", newline="")); w.writerow(("key", "path")); w.writerows(x[:2] for x in L); print("list ok", len(L), flush=True)
