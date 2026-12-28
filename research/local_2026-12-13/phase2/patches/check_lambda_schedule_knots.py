"""Extract parse_lambda_schedule / lambda_at_update from TNFT HEAD train.py (AST, no heavy imports)
and check the proposed knots. Run: python patches/check_lambda_schedule_knots.py"""
import ast, math, subprocess
from pathlib import Path
src = subprocess.run(["git", "show", "HEAD:scripts/train.py"], cwd=Path(__file__).resolve().parents[2] / "TemporalDiffusionNFT",
                     capture_output=True, text=True, encoding="utf-8").stdout
mod = ast.parse(src)
ns = {"math": math}
for node in mod.body:
    if isinstance(node, ast.FunctionDef) and node.name in ("parse_lambda_schedule", "lambda_at_update"):
        exec(compile(ast.Module([node], []), "train.py", "exec"), ns)
cases = {"A6_anneal_lin": ({"mode": "linear", "knots": [[260, 1.0], [340, 0.0]]}, {0: 1, 259: 1, 260: 1, 300: .5, 339: 1 / 80, 340: 0, 639: 0}),
         "A6_switch_1280": ({"mode": "step", "knots": [[320, 0.0]]}, {319: 1, 320: 0, 639: 0}),
         "A6_floor_0.25": ({"mode": "linear", "knots": [[260, 1.0], [340, 0.25]]}, {300: .625, 340: .25, 639: .25})}
for name, (spec, want) in cases.items():
    sch = ns["parse_lambda_schedule"]({"lambda_local": 1.0, "lambda_schedule": spec})
    got = {u: ns["lambda_at_update"](1.0, sch, u) for u in want}
    assert all(abs(got[u] - want[u]) < 1e-12 for u in want), (name, got)
    print("ok", name, got)
for bad in ({"mode": "linear", "knots": [[260, 0.5], [340, 0.0]]}, {"mode": "step", "knots": [[320, 1.5]]}):
    try:
        ns["parse_lambda_schedule"]({"lambda_local": 1.0, "lambda_schedule": bad}); raise SystemExit(f"accepted {bad}")
    except ValueError:
        print("rejected as expected", bad)
# property checks on random valid schedules
import random
rnd = random.Random(0)
lam, sch_ = ns["lambda_at_update"], ns["parse_lambda_schedule"]
for trial in range(2000):
    mode = rnd.choice(["step", "linear"]); base = rnd.choice([1.0, 0.5, 2.0])
    steps = sorted(rnd.sample(range(0, 700), rnd.randint(1, 4)))
    vals = sorted([round(rnd.uniform(0, base), 3) for _ in steps], reverse=True)
    if mode == "linear": vals[0] = base
    sch = sch_({"lambda_local": base, "lambda_schedule": {"mode": mode, "knots": [[a, b] for a, b in zip(steps, vals)]}})
    seq = [lam(base, sch, u) for u in range(720)]
    assert all(x >= y - 1e-12 for x, y in zip(seq, seq[1:])), "non-increasing"
    assert all(seq[u] == base for u in range(steps[0])), "base before first knot"
    assert all(abs(seq[k] - v) < 1e-12 for k, v in zip(steps, vals)), "value at each knot"
    assert seq[-1] == vals[-1]
    if mode == "linear":
        assert max(abs(x - y) for x, y in zip(seq, seq[1:])) <= base + 1e-12
print("ok property checks on 2000 random schedules (monotone, exact at knots, base before first knot)")
# budget footgun: a schedule whose first knot is >= the run budget is accepted and never acts
sch = sch_({"lambda_local": 1.0, "lambda_schedule": {"mode": "step", "knots": [[700, 0.0]]}})
print("NOTE knot beyond a 640-update budget accepted:", sch, "-> lambda at u=639:", lam(1.0, sch, 639))
print("ALL PASSED")
