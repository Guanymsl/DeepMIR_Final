"""Join the two halves of the Audiobox table and refuse anything that is not 7 items x 100 prompts with finite values."""
import csv, math, sys                                 # noqa: E401
out, *parts = sys.argv[1:]
ITEMS = ["P2_WS2_recover_X01b"] + [f"{n}_s{s}" for n in ("P2_RSF_base", "FLIP_NFT") for s in (42, 43, 44)]
rows = [r for p in parts for r in csv.DictReader(open(p, newline="", encoding="utf-8"))]
ids = {i: [r["prompt_id"] for r in rows if r["item"] == i] for i in ITEMS}
ok = len(rows) == 700 and all(len(v) == 100 and set(v) == set(ids[ITEMS[0]]) for v in ids.values())
ok = ok and all(math.isfinite(float(r[a])) and 0 < float(r[a]) < 11 for r in rows for a in ("ce", "cu", "pc", "pq"))
if not ok:
    raise SystemExit("the Audiobox table is not complete")
with open(out, "x", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)      # noqa: E702
print("audiobox table ok: 700 rows")
