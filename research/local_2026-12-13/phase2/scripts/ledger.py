"""Append/replace an entry in LOCAL_PHASE2_LEDGER.json. python scripts/ledger.py '<json entry>'"""
import json, sys, time
from pathlib import Path
P = Path(__file__).resolve().parents[1] / "LOCAL_PHASE2_LEDGER.json"
def put(e):
    L = json.loads(P.read_text(encoding="utf-8")) if P.exists() else {"note": "Claude local Phase II ledger; offline replay / proxy metrics / synthetic are labelled per entry", "entries": []}
    e.setdefault("recorded", time.strftime("%Y-%m-%d %H:%M:%S"))
    L["entries"] = [x for x in L["entries"] if x["id"] != e["id"]] + [e]
    P.write_text(json.dumps(L, ensure_ascii=False, indent=1), encoding="utf-8")
if __name__ == "__main__":
    put(json.loads(sys.argv[1]))
