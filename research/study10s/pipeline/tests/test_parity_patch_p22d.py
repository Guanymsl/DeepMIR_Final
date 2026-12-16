"""Phase 22d: the in-memory parity tolerance of step.py (t22_formal_a1_r2) against the REAL reviewed trainer/tnft/ddpo.py.
CPU only; run with the gcca venv and PYTHONPATH=$GCCA/src (ddpo.py imports gcca.ace_step.policy).
usage: python test_parity_patch_p22d.py WORK_DIR [FAILED_STEP_RECORD]   (WORK_DIR must not exist; the record is optional)
  STANDALONE PUBLIC COPY: the pipeline folder is the bundle; the trainer tree is installed from temporal_nft/ by t22common.install_tree"""
import argparse
import hashlib
import importlib
import inspect
import json
import math
import shutil
import sys
import types
from pathlib import Path

import torch

B, W = Path(__file__).resolve().parents[1], Path(sys.argv[1]).resolve()
FAILED = Path(sys.argv[2]) if len(sys.argv) > 2 else None
import os
for _k, _v in (("ROBUST_RM_REPO", "/unused"), ("TEAM_RM_SERVER_PYTHON", "/unused/python")):
    os.environ.setdefault(_k, _v)
W.mkdir(parents=True, exist_ok=False)
N = {"pass": 0, "fail": 0}
PINNED_PATCHED = "8cda92a7282120f72230a36d7bbab1ec2efc519505ff9a994ddd168eb516b078"   # run_job.T22_PARITY_PATCHED_SHA256


def ok(cond, msg):
    N["pass" if cond else "fail"] += 1
    print(("PASS " if cond else "FAIL ") + msg, flush=True)


def raises(fn, exc, text=None):
    try:
        fn()
    except exc as e:
        return text is None or text in str(e), str(e)
    except BaseException as e:   # noqa: BLE001
        return False, f"{type(e).__name__}: {e}"
    return False, "no exception"


sys.path.insert(0, str(B))
import step  # noqa: E402
sys.path.insert(0, str(B.parent / "train"))
import train10  # noqa: E402

import t22common  # noqa: E402
root = t22common.install_tree(W)
DDPO = root / "tnft" / "ddpo.py"
REVIEWED = train10.REVIEWED_SOURCES["tnft/ddpo.py"]
ok(hashlib.sha256(DDPO.read_bytes()).hexdigest() == REVIEWED == "7d946044045e47d03937e99f36747a944d0dfce4ba7d7892b2d407735acf92d2",
   "installed trainer tnft/ddpo.py is the reviewed file (train10.REVIEWED_SOURCES)")
txt = DDPO.read_text(encoding="utf-8")
ok(txt.count(step.PARITY_RAISE) == 1 and "PARITY_LIMIT = 1e-2\n" in txt, "ddpo.py holds exactly one PARITY_RAISE block and PARITY_LIMIT = 1e-2")
sys.path.insert(0, str(root))


class Stop(Exception):
    """Raised by opt.zero_grad: train_group got past the rollout/recompute parity loop."""


class Opt:
    def zero_grad(self, set_to_none=True):
        raise Stop()


class Gen:
    device = "cpu"
    reference_state = object()

    def __init__(self, gaps):
        self.gaps = gaps                  # {(sample, step): gap}; frames * channels = 1, so joint = gap

    class _Ctx:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def use_state(self, state):
        return Gen._Ctx()

    def log_probability(self, tr, step):
        g = self.gaps.get((tr.i, step), 0.0)
        return torch.zeros(1, 1), torch.tensor([g], dtype=torch.float64), torch.zeros(1), None


def trajs_for(gaps, n=2, steps=(5, 36)):
    out = []
    for i in range(n):
        out.append(types.SimpleNamespace(i=i, xs=torch.zeros(1, 1, 1), logp_joint={s: torch.tensor(0.0, dtype=torch.float64)
                                                                                    for s in steps}, bounds=[(0, 1)]))
    return out, [list(steps) for _ in range(n)]


def call(tg, gaps):
    trajs, ts = trajs_for(gaps)
    stats = {"global_advantage": torch.zeros(len(trajs)), "local_advantage": torch.zeros(len(trajs), 1)}
    tg(Gen(gaps), Opt(), trajs, ts, stats, {"adv_clip": 5.0, "lambda_local": 0.0}, "ddpo")


# ---------------------------------------------------------------- the unpatched trainer
ddpo = importlib.import_module("tnft.ddpo")
ok(Path(ddpo.__file__).resolve() == DDPO.resolve(), "tnft.ddpo imported from the copied reviewed tree")
orig_tg = ddpo.train_group
good, why = raises(lambda: call(orig_tg, {(0, 36): 0.0128}), RuntimeError, "DDPO rollout/recompute parity failed at step 36: 0.0128")
ok(good, f"unpatched train_group raises the job-1534 error on a 0.0128 gap ({why})")
good, why = raises(lambda: call(orig_tg, {(0, 36): 0.009}), Stop)
ok(good, f"unpatched train_group passes a 0.009 gap (fake harness reaches the PPO pass) ({why})")

# ---------------------------------------------------------------- install (fake train10 around the real module)
logp = W / "parity_tolerated.jsonl"
rec = {}
fake = types.SimpleNamespace(REVIEWED_SOURCES=dict(train10.REVIEWED_SOURCES), import_train=lambda r: types.SimpleNamespace(root=r))
tol = step.install_parity_tolerance(fake, root, 0.05, logp, rec)
ok(rec["ddpo_parity_tolerance"] is tol and tol["installed"] is False and tol["calls"] == 0, "record written before the import")
fake.import_train(root)
ok(tol["installed"] is True and tol["lower"] == 1e-2 and tol["upper"] == 0.05 and tol["ddpo_sha256"] == REVIEWED,
   "installed: lower 1e-2 (ddpo.PARITY_LIMIT), upper 0.05, reviewed ddpo sha")
ok(tol["patched_train_group_sha256"] == PINNED_PATCHED,
   f"patched train_group source sha {tol['patched_train_group_sha256'][:12]} == run_job pin {PINNED_PATCHED[:12]}")
src = "".join(inspect.getsourcelines(orig_tg)[0])
new = src.replace(step.PARITY_RAISE, step.PARITY_RECORD)
diff = [(a, b) for a, b in zip(src.splitlines(), new.splitlines()) if a != b]
ok(len(src.splitlines()) == len(new.splitlines()) and len(diff) == 1 and "raise RuntimeError" in diff[0][0] and
   "_p22d_parity_gap(gap, i, step)" in diff[0][1], "exactly one line differs: the raise -> the recorder call")
ok(ddpo.PARITY_LIMIT == 1e-2 and ddpo.DDPO_DEFAULTS == {"ddpo_passes": 2, "ddpo_clip": 1e-4, "ddpo_kl_beta": .04},
   "PARITY_LIMIT and DDPO_DEFAULTS untouched")
tg = ddpo.train_group
inner = tg.__closure__ and [c.cell_contents for c in tg.__closure__ if callable(getattr(c, "cell_contents", None))
                            and getattr(c.cell_contents, "__name__", "") == "train_group"]
pt = inner[0] if inner else None
ok(pt is not None and pt.__code__.co_filename == str(DDPO.resolve()) and
   pt.__code__.co_firstlineno == orig_tg.__code__.co_firstlineno and pt.__globals__ is vars(ddpo),
   f"patched function: same file name and first line ({orig_tg.__code__.co_firstlineno}) and the module's own globals")
from tnft.ddpo import train_group as imported  # noqa: E402  (what train.py:407 does at call time)
ok(imported is tg, "`from tnft.ddpo import train_group` (train.py:407) gets the counting wrapper")

# ---------------------------------------------------------------- behaviour
good, why = raises(lambda: call(tg, {(0, 36): 0.0128, (1, 5): 0.03}), Stop)
ok(good and tol["calls"] == 1 and tol["tolerated"] == [{"call": 1, "sample": 0, "step": 36, "gap": 0.0128},
                                                      {"call": 1, "sample": 1, "step": 5, "gap": 0.03}],
   f"0.0128 and 0.03 recorded with call / sample / step / gap, then the PPO pass starts ({why}; {tol['tolerated']})")
lines = [json.loads(x) for x in logp.read_text().splitlines()]
ok(lines == tol["tolerated"], "JSONL log == record entries")
good, why = raises(lambda: call(tg, {(0, 5): 0.05}), Stop)
ok(good and tol["calls"] == 2 and tol["tolerated"][-1] == {"call": 2, "sample": 0, "step": 5, "gap": 0.05},
   "a gap of exactly 0.05 is recorded (upper bound inclusive)")
good, why = raises(lambda: call(tg, {(1, 36): 0.06}), RuntimeError, "DDPO rollout/recompute parity failed at step 36: 0.06")
ok(good and tol["calls"] == 3 and len(tol["tolerated"]) == 3, f"0.06 raises the trainer's own message, nothing recorded ({why})")
good, why = raises(lambda: call(tg, {(0, 5): 0.0500001}), RuntimeError, "parity failed at step 5")
ok(good and len(tol["tolerated"]) == 3, f"0.0500001 > upper raises ({why})")
good, why = raises(lambda: call(tg, {(0, 5): float("nan")}), Stop)
ok(good and len(tol["tolerated"]) == 3, "NaN gap: unchanged trainer behaviour (no raise in the parity loop, nothing recorded)")
good, why = raises(lambda: call(tg, {(0, 5): 0.01, (1, 36): 0.0099}), Stop)
ok(good and len(tol["tolerated"]) == 3, "gaps <= 1e-2 are not recorded (1e-2 itself included)")
good, why = raises(lambda: call(tg, {(0, 5): float("inf")}), RuntimeError, "parity failed")
ok(good and len(tol["tolerated"]) == 3, "an infinite gap raises")
ok(tol["calls"] == 7, "counter = number of train_group calls (one per DDPO update)")
good, why = raises(lambda: fake.import_train(root), RuntimeError, "already patched")
ok(good, f"a second install on the patched module is refused ({why})")

# ---------------------------------------------------------------- refusals
bad_root = W / "trainer_modified"
shutil.copytree(root, bad_root)
(bad_root / "tnft" / "ddpo.py").write_text(txt + "\n# changed\n", encoding="utf-8")
good, why = raises(lambda: step.install_parity_tolerance(fake, bad_root, 0.05, W / "x.jsonl", {}), RuntimeError, "not the reviewed")
ok(good, f"a modified ddpo.py is refused before any import ({why})")


def ns(**kw):
    d = dict(ddpo_parity_upper=None, ddpo_parity_log=None, mode="train", abort_probe=False, snapshot_at=None,
             resolved_template=Path("/x/t.json"))
    d.update(kw)
    return argparse.Namespace(**d)


import t22common  # noqa: E402  (the bundle's)
rest = ["--arm", "A1", "--lr", "6e-4", "--fork-from", "/x/state.pt", "--tag", "s10_A1_lr6e-4_s42_u640"]
if FAILED is not None and FAILED.is_file():
    argv = json.loads(FAILED.read_text())["argv"]
    ok("--fork-from" in argv and argv[argv.index("--arm") + 1] == "A1", "the failed formal's own train10 argv is an A1 fork")
    rest = argv
fresh = W / "fresh.jsonl"
ok(t22common.PARITY_UPPER == 0.05 and step.parity_problem(ns(ddpo_parity_upper=0.05, ddpo_parity_log=fresh), rest, 0.05) is None,
   "parity_problem accepts upper 0.05 (t22common.PARITY_UPPER) for the A1 fork")
for label, a, r in (("upper alone", ns(ddpo_parity_upper=0.05), rest),
                    ("another upper", ns(ddpo_parity_upper=0.1, ddpo_parity_log=fresh), rest),
                    ("mode score", ns(ddpo_parity_upper=0.05, ddpo_parity_log=fresh, mode="score"), rest),
                    ("abort probe", ns(ddpo_parity_upper=0.05, ddpo_parity_log=fresh, abort_probe=True), rest),
                    ("no template", ns(ddpo_parity_upper=0.05, ddpo_parity_log=fresh, resolved_template=None), rest),
                    ("arm A3", ns(ddpo_parity_upper=0.05, ddpo_parity_log=fresh), [x if x != "A1" else "A3" for x in rest]),
                    ("no fork", ns(ddpo_parity_upper=0.05, ddpo_parity_log=fresh),
                     [x for j, x in enumerate(rest) if x != "--fork-from" and (j == 0 or rest[j - 1] != "--fork-from")]),
                    ("existing log", ns(ddpo_parity_upper=0.05, ddpo_parity_log=logp), rest)):
    ok(step.parity_problem(a, r, 0.05) is not None, f"parity_problem refuses: {label}")
ok(step.parity_problem(ns(), rest, 0.05) is None, "without the flags nothing changes (every other job)")
print(f"{N['pass']} passed, {N['fail']} failed")
sys.exit(1 if N["fail"] else 0)
