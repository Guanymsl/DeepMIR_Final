"""Negative / positive tests of the wave-27h p24 hold_set option (stdlib; run from phase24_candidate/)."""
import copy, hashlib, json, sys, io, contextlib
from pathlib import Path
CAND = Path(__file__).resolve().parent
sys.path.insert(0, str(CAND))
import p24
SPEC = json.loads((CAND/"p25_spec_27h.json").read_text(encoding="utf-8"))
BASE = (CAND/"base/27h/plan.json").read_bytes()
H = sorted(SPEC["hold_set"])
results = []

def run(name, spec_mut=None, base_mut=None, expect_die=True, check=None):
    s = copy.deepcopy(SPEC)
    if spec_mut: spec_mut(s)
    f = CAND/"_neg_spec.json"
    f.write_text(json.dumps(s, ensure_ascii=False), encoding="utf-8")
    base = BASE
    if base_mut:
        b = json.loads(BASE); base_mut(b); base = p24.serialize(b, p24.plan_format(BASE))
    err = io.StringIO(); died = False; out = None
    try:
        with contextlib.redirect_stdout(err), contextlib.redirect_stderr(err):
            p24.S = p24.load_spec(f)
            out = p24.make_plan(base, [])
    except SystemExit:
        died = True
    finally:
        f.unlink()
    ok = died == expect_die and (check is None or died or check(json.loads(out)))
    results.append((name, ok, err.getvalue().strip().splitlines()[-1:] if err.getvalue().strip() else ""))

def hs(v):
    def m(s): s["hold_set"][H[0]] = v
    return m
run("hold new is an int", hs([None, 5]))
run("hold new is empty", hs([None, ""]))
run("hold new has surrounding blanks", hs([None, " x"]))
run("hold old == new (both null)", hs([None, None]))
run("hold reason > 300 chars", hs([None, "x" * 301]))
run("hold_set not a dict", lambda s: s.__setitem__("hold_set", [H[0]]))
run("hold_set id without the e4x prefix", lambda s: s["hold_set"].__setitem__("P2_RSL_lr2e4_s44", [None, "x"]))
run("hold_set id not in the plan", lambda s: s["hold_set"].__setitem__("e4x_NOPE_s42", [None, "x"]))
run("old hold given, base has none", hs(["other", "x"]))
run("old null, base already holds", None, lambda b: [i.__setitem__("hold", "prior") for i in b["items"] if i["id"] == H[0]])
run("old null, base hold empty string", None, lambda b: [i.__setitem__("hold", "") for i in b["items"] if i["id"] == H[0]])
run("non-expr4 item", lambda s: s["hold_set"].__setitem__("fair_long_pair_s43", [None, "x"]) if False else s["hold_set"].__setitem__("e4x_X", [None, "x"]),
    lambda b: b["items"].append({"id": "e4x_X", "gate": "other", "lane": 0, "priority": 1}))
run("positive: release an existing hold", lambda s: s.update(hold_set={H[0]: ["prior", None]}, priority_set={}),
    lambda b: [i.__setitem__("hold", "prior") for i in b["items"] if i["id"] == H[0]], expect_die=False,
    check=lambda p: all("hold" not in i for i in p["items"] if i["id"] == H[0]))
run("positive: the 27h spec", None, None, expect_die=False,
    check=lambda p: sum(1 for i in p["items"] if i.get("hold") == SPEC["hold_set"].get(i["id"], [0, 1])[1]) == 42
    and len(p["items"]) == len(json.loads(BASE)["items"]))
run("positive: empty hold_set + priority_set leaves the plan byte-identical", lambda s: s.update(hold_set={}, priority_set={}),
    None, expect_die=False, check=lambda p: p24.serialize(p, p24.plan_format(BASE)) == BASE)
for n, ok, e in results:
    print(("PASS " if ok else "FAIL ") + n, e)
print(f"{sum(ok for _, ok, _ in results)}/{len(results)}")
