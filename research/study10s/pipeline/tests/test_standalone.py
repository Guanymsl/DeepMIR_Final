"""Tests of the standalone pipeline (CPU, no GPU, no model weights, no GCCA checkout needed).

Run:  python research/study10s/pipeline/tests/test_standalone.py        (or: python -m pytest <this file>)
Covers: job registry, public pins, ticket construction against the launcher's own checks, refusals of the protocol,
select-lr on a synthetic screen folder, dry runs of every sub-command, the resolved-config template check, and a privacy
scan of the pipeline sources.  Symlink-based checks are skipped on Windows.
"""
import hashlib
import json
import os
import re
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PIPE = HERE.parent
ROOT = PIPE.parent
os.environ.setdefault("ROBUST_RM_REPO", "/unused/robust_rm")
os.environ.setdefault("TEAM_RM_SERVER_PYTHON", "/unused/m3_venv/bin/python")
os.environ["T22_ALLOW_PIN_DRIFT"] = "0"
sys.path.insert(0, str(PIPE))
sys.dont_write_bytecode = True

import t22common as T  # noqa: E402
import standalone as S  # noqa: E402
import launch  # noqa: E402
import bon_launch  # noqa: E402

RESULTS = []


def check(cond, msg):
    RESULTS.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + msg, flush=True)
    assert cond, msg


def write(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj) if not isinstance(obj, str) else obj, encoding="utf-8")


# ---------------------------------------------------------------------------------------------- registry and pins
def test_registry():
    check(len(T.JOBS) == 23, f"23 registered jobs, got {len(T.JOBS)}")
    for arm, a in T.ARMS.items():
        check(len(a["grid"]) == 3 and all(f"t22_screen_{arm.lower()}_{T.lr_code(lr)}" in T.JOBS for lr in a["grid"]),
              f"{arm}: three grid screens registered")
    check(T.ARMS["A3"]["grid"] == ("1e-5", "4e-5", "1e-4") and T.ARMS["A1"]["grid"] == ("1e-4", "3e-4", "6e-4"), "pre-registered grids")
    check((T.SCREEN_UPDATES, T.FORMAL_UPDATES, T.SEED, T.PANEL_K) == (160, 640, 42, 16), "160 / 640 updates, seed 42, k 0..15")
    check(T.JOBS["t22_formal_a1_r2"].get("parity_upper") == 5e-2 and "parity_upper" not in T.JOBS["t22_formal_a1"], "parity retry is A1-only")
    check(T.BUNDLE_JOBS == tuple(T.JOBS), "every registered job may run (no controller restriction)")


def test_templates_cover_all_tags():
    tpl = T.read(PIPE / "pins" / "resolved_templates.public.json")["templates"]
    want = {T.screen_tag(a, lr) for a in T.ARMS for lr in T.ARMS[a]["grid"]} | \
           {T.formal_tag(a, lr) for a in T.ARMS for lr in T.ARMS[a]["grid"]}
    check(set(tpl) == want, f"resolved templates = screen + formal tags of both grids ({len(want)})")
    check(all("/shared" not in json.dumps(v) for v in tpl.values()), "no site path in the templates")
    for tag, v in tpl.items():
        check(v["group_size"] == 4 and v["lora"] == {"alpha": 8, "dropout": 0.0, "r": 8,
              "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"]} and v["duration"] == 10.0 and v["instrumental"] is True,
              f"{tag}: G = 4, LoRA r8 alpha8 q/k/v/o, 10 s, instrumental")
        break


def test_public_pins_match_files():
    check(T.rm_problems() == [], f"rm/ sources match pins/public_pins.json {T.rm_problems()}")
    fr = T.read(PIPE / "pins" / "FREEZE.public.json")
    check(fr["weights_sha256"] == "07e44165321f00bb3d8dfe221d4ee342739929268a2a42504bde9294c9a070aa", "M3 weights sha256 pinned")
    check(fr["evaluator_version"]["reward_adapter.py"] == T.sha(ROOT / "rm" / "reward_adapter.py") and
          fr["evaluator_version"]["rm_validation.py"] == T.sha(ROOT / "rm" / "rm_validation.py"), "FREEZE evaluator_version = committed files")
    check(fr["adapter_info"]["microbatch"] == 1 and fr["adapter_info"]["team_adapter_revision"] == 2, "microbatch 1, adapter revision 2")
    check(T.split_pin("dev_panel_instr") == "054ff506e154c39a7052ddf87aa618c730dcee70903f0c12eec28a2fc8512a16", "public split hash pin")


def test_env_problems():
    good = {"TEAM_RM_TRANSPORT": "subprocess", "ROBUST_RM_REPO": "/r", "TEAM_RM_SERVER_PYTHON": "/p"}
    check([p for p in T.env_problems(good) if "ROBUST_RM_REPO" in p and "required" in p] in ([], [p for p in T.env_problems(good) if "required" in p]),
          "env pin evaluated")
    check(any("TEAM_RM_TRANSPORT" in p for p in T.env_problems({**good, "TEAM_RM_TRANSPORT": "overlay"})), "non-subprocess transport refused")
    check(any("TEAM_RM_SERVER_PYTHON" in p for p in T.env_problems({"TEAM_RM_TRANSPORT": "subprocess", "ROBUST_RM_REPO": "/r"})),
          "missing M3 python refused")
    check(any(T.OVERLAY in p for p in T.env_problems({**good, "PYTHONPATH": "/x/m3_rm_overlay"})), "overlay route refused")


# ---------------------------------------------------------------------------------------------- tickets
def payload(job, spec):
    k = spec["kind"]
    if k in ("t22_panel", "t22_eval"):
        rel = f"study10s/track_a/t22_screen_{spec['arm'].lower()}_{T.lr_code(T.ARMS[spec['arm']]['grid'][0])}/x.pt"
        t = {"checkpoint": rel, "checkpoint_sha256": "a" * 64}
        if k == "t22_eval":
            t["panel_out"] = f"study10s/track_a/t22_panel_{spec['arm'].lower()}_u{spec['update']}/gen/{spec['arm']}"
        return {"t22": t}
    if k == "t22_formal":
        lr = T.ARMS[spec["arm"]]["grid"][0]
        return {"t22": {"lr": lr, "parent_job": f"t22_screen_{spec['arm'].lower()}_{T.lr_code(lr)}", "parent_state_sha256": "b" * 64}}
    return {}


def test_tickets_pass_the_launcher_checks():
    for job, spec in T.JOBS.items():
        ticket = S.make_ticket(job, payload(job, spec))
        got = launch.check_ticket(ticket, need_slurm=False)
        check(got is spec, f"{job}: ticket accepted by launch.check_ticket")
    bad = S.make_ticket("t22_formal_a3", {"t22": {"lr": "2e-5", "parent_job": "t22_screen_a3_lr2em5", "parent_state_sha256": "b" * 64}})
    try:
        launch.check_ticket(bad, need_slurm=False)
        check(False, "lr outside the grid must be refused")
    except ValueError:
        check(True, "formal ticket with lr outside the grid refused")
    try:
        launch.check_ticket(dict(S.make_ticket("t22_screen_a3_lr1em4"), seed=7), need_slurm=False)
        check(False, "seed != 42 must be refused")
    except ValueError:
        check(True, "seed != 42 refused")


def test_bon_tickets():
    D = bon_launch.D
    check(len(D.JOBS) == 8 and D.K_BASE == 16 and D.K_ALL == 32 and D.N_PROMPTS == 20, "Best-of-N registry: 4 pools x (gen, score), k 16..31")
    with tempfile.TemporaryDirectory() as d:
        res = Path(d)
        for tag, (arm, update) in D.ARMS.items():
            job = f"t22bon_gen_{tag}"
            spec = D.JOBS[job]
            t = {"arm": spec["arm"], "update": spec["update"], "base_dirs": D.base_dirs(spec), "checkpoint": None, "checkpoint_sha256": None}
            if arm != "A0":
                t.update(checkpoint=f"study10s/track_a/t22_x/{tag}.pt", checkpoint_sha256="c" * 64)
            ticket = {"job": job, "seed": D.SEED, "lane": D.LANE, "kind": spec["kind"], "resume_of": None, "t22bon": t}
            got, _ = bon_launch.check_ticket(ticket, need_slurm=False)
            check(got is spec, f"{job}: ticket accepted by bon_launch.check_ticket")
        check(D.base_dirs(D.JOBS["t22bon_gen_a0"]) == list(T.A0_PANEL_DIRS), "A0 pool folder = the a0-panel output folder")


# ---------------------------------------------------------------------------------------------- refusals and selection
def fake_screen(res, arm, lr, delta_mean, a0_scores, ids, moving=True, aborted=False, updates=160):
    job = f"t22_screen_{arm.lower()}_{T.lr_code(lr)}"
    out = res / T.TRACK_REL / job
    write(out / "launcher_info.json", {"job": job, "failed": False, "timed_out": False, "error": None, "aborted": aborted})
    for n, i in enumerate(ids):
        write(out / "gen" / arm / f"{i}_k0.json", {"example_id": i, "k": 0, "trailing_silent_seconds": 0.1, "silence_fraction": 0.01,
                                                     "clipping_ratio": 0.0})
    scores = [{"example_id": i, "k": 0, "score": a0_scores[n] + delta_mean + 0.002 * (n % 5)} for n, i in enumerate(ids)]
    write(out / f"scores_m3_{arm}.json", {"rows": scores})
    tag = T.screen_tag(arm, lr)
    rows = []
    for u in range(1, updates + 1):
        base = 0.001 if u <= 21 else (0.002 if moving else 0.0011)
        rows.append({"update": u, "R_mean": 0.1, "gradient_norm": 1.0, "reference_deviation": base, "saturation_ratio": 0.1})
    write(out / "tree" / "results" / tag / "train_log.jsonl", "\n".join(json.dumps(r) for r in rows) + "\n")
    if aborted:
        write(out / "tree" / "results" / tag / "abort.json", {"reason": "test"})


def synthetic_ids():
    return [f"syn_{n:02d}" for n in range(78)]


def test_select_lr_on_synthetic_folder():
    ids = synthetic_ids()
    pin = hashlib.sha256("\n".join(ids).encode()).hexdigest()
    saved = T.split_pin
    T.split_pin = lambda split: pin
    try:
        with tempfile.TemporaryDirectory() as d:
            res = Path(d)
            a0 = [0.5 + 0.001 * n for n in range(78)]
            a0job = res / T.TRACK_REL / "t22_a0_screenref"
            write(a0job / "launcher_info.json", {"failed": False, "timed_out": False, "error": None})
            write(a0job / "captions_dev_screen_instr.json", {i: "caption" for i in ids})
            for i in ids:
                write(a0job / "gen" / "A0" / f"{i}_k0.json", {"example_id": i, "k": 0, "trailing_silent_seconds": 0.1,
                                                                "silence_fraction": 0.01, "clipping_ratio": 0.0})
            write(a0job / "scores_m3_A0.json", {"rows": [{"example_id": i, "k": 0, "score": a0[n]} for n, i in enumerate(ids)]})
            # incomplete grid: only two screens -> selection null, nothing computed from a partial grid
            for lr, dm in (("1e-5", 0.05), ("4e-5", 0.30)):
                fake_screen(res, "A3", lr, dm, a0, ids)
            sel = __import__("select_lr").select("A3", None, res)
            check(sel["selected"] is None and sel["reason"] == "screen grid incomplete", "partial grid -> selected null (N9)")
            fake_screen(res, "A3", "1e-4", 0.10, a0, ids)
            sel = __import__("select_lr").select("A3", None, res)
            check(sel["selected"] == "4e-5" and sel["grid_edge"] is False, f"full grid -> best paired delta selected ({sel['selected']})")
            check(all(sel["runs"][lr]["guard"]["guard_ok"] for lr in ("1e-5", "4e-5", "1e-4")), "collapse guard passes on clean rows")
            # byte-identical second derivation (SCREEN_GUARD_PREREG N8)
            again = __import__("select_lr").select("A3", None, res)
            check(json.dumps(sel, sort_keys=True) == json.dumps(again, sort_keys=True), "selection is deterministic")
            # a not-moving run is never selected even with the best delta
            fake_screen(res, "A1", "1e-4", 0.01, a0, ids)
            fake_screen(res, "A1", "3e-4", 0.02, a0, ids)
            fake_screen(res, "A1", "6e-4", 0.90, a0, ids, moving=False)
            for lr in ("1e-4", "3e-4", "6e-4"):                    # A1 reads KL / clip columns
                tag = T.screen_tag("A1", lr)
                rows = [{"update": u, "R_mean": 0.1, "gradient_norm": 1.0, "ddpo_reference_transition_kl": 1e-3 if lr != "6e-4" else 1e-5,
                         "ddpo_clip_fraction": 0.0, "ddpo_ratio_outside_fraction": 0.0} for u in range(1, 161)]
                write(res / T.TRACK_REL / f"t22_screen_a1_{T.lr_code(lr)}" / "tree" / "results" / tag / "train_log.jsonl",
                      "\n".join(json.dumps(r) for r in rows) + "\n")
            sel1 = __import__("select_lr").select("A1", None, res)
            check(sel1["selected"] in ("3e-4",), f"A1: NOT_MOVING lr never selected, best moving wins ({sel1['selected']})")
            # CLI: written once, never replaced
            ns = S.parser().parse_args(["--results", str(res), "select-lr", "--arm", "A3"])
            check(S.main(["--results", str(res), "select-lr", "--arm", "A3"]) == 0, "select-lr command writes the selection")
            check(S.main(["--results", str(res), "select-lr", "--arm", "A3"]) == 2, "second select-lr is refused (written once)")
            check(S.selected_lr(res, "A3") == "4e-5", "panel / formal read the stored selection")
    finally:
        T.split_pin = saved


def test_refusals():
    with tempfile.TemporaryDirectory() as d:
        res = Path(d)
        check(S.main(["--results", str(res), "screen", "--arm", "A3", "--lr", "2e-5"]) == 2, "lr outside the grid -> refused, nothing started")
        check(S.main(["--results", str(res), "formal", "--arm", "A3"]) == 2, "formal without a selection -> refused")
        check(S.main(["--results", str(res), "panel", "--arm", "A1", "--update", "640"]) == 2, "u640 panel without a formal run -> refused")
        check(S.main(["--results", str(res), "formal", "--arm", "A3", "--retry"]) == 2, "--retry exists only for A1")
        write(res / T.TRACK_REL / "t22_selection" / "A3.json", {"selected": "4e-5"})
        write(res / T.TRACK_REL / "t22_eval_a3_u160" / "eval_report.json", {"flags": {"DEGENERATE": True}})
        check(S.main(["--results", str(res), "formal", "--arm", "A3"]) == 2, "u160 eval DEGENERATE -> no formal run (pre-registered stop)")
    try:
        S.main(["--results", "x", "bon-gen", "--tag", "bogus"])
        check(False, "unknown BoN tag must be rejected")
    except SystemExit:
        check(True, "unknown BoN tag rejected by the parser")


def test_dry_run_of_each_command():
    """--dry-run builds the same ticket and stops inside the launcher after its static checks (needs no GPU / symlink)."""
    with tempfile.TemporaryDirectory() as d:
        res = Path(d) / "res"
        gcca = Path(d) / "gcca"
        for f in T_GCCA_FILES:
            write(gcca / f, "[]")
        os.environ["GCCA_ROOT"] = str(gcca)
        os.environ["T22_ALLOW_PIN_DRIFT"] = "0"
        for argv in (["smoke", "--arm", "A3"], ["smoke", "--arm", "A1", "--retry"], ["a0-screen"], ["screen", "--arm", "A1", "--lr", "6e-4"]):
            check(S.main(["--results", str(res), "--dry-run", *argv]) == 0, f"dry run: {' '.join(argv)}")
        # panel / eval / formal need finished parents: fake them
        sel = res / T.TRACK_REL / "t22_selection" / "A3.json"
        write(sel, {"selected": "4e-5"})
        job = "t22_screen_a3_lr4em5"
        ck = res / T.TRACK_REL / job / "tree" / "results" / T.screen_tag("A3", "4e-5") / "milestones" / "update_0160.pt"
        write(ck, "x")
        write(res / T.TRACK_REL / job / "tree" / "results" / T.screen_tag("A3", "4e-5") / "state.pt", "state")
        write(res / T.TRACK_REL / job / "launcher_info.json",
              {"failed": False, "timed_out": False, "error": None, "aborted": False,
               "checkpoint": "tree/results/" + T.screen_tag("A3", "4e-5") + "/milestones/update_0160.pt"})
        for argv in (["panel", "--arm", "A3", "--update", "160"], ["eval", "--arm", "A3", "--update", "160"]):
            check(S.main(["--results", str(res), "--dry-run", *argv]) == 0, f"dry run: {' '.join(argv)}")
        write(res / T.TRACK_REL / "t22_eval_a3_u160" / "eval_report.json", {"flags": {"DEGENERATE": False}})   # (after the eval dry run)
        check(S.main(["--results", str(res), "--dry-run", "formal", "--arm", "A3"]) == 0, "dry run: formal --arm A3")
        check(S.main(["--results", str(res), "--dry-run", "bon-gen", "--tag", "a0"]) in (0, 1), "dry run: bon-gen --tag a0 (reaches the launcher)")
        check(S.main(["plan", "--arm", "A1"]) == 0, "plan prints")


T_GCCA_FILES = launch.GCCA_FILES


# ---------------------------------------------------------------------------------------------- step.py pieces
def test_template_problem_ignores_site_fields_only():
    sys.path.insert(0, str(PIPE))
    import step
    tpl = T.read(PIPE / "pins" / "resolved_templates.public.json")["templates"]
    tag = T.screen_tag("A3", "4e-5")
    cfg = json.loads(json.dumps(tpl[tag]))
    cfg["reward_adapter"]["weights_path"] = "/somewhere/else/M3_best.pt"
    cfg["reward_adapter"]["server"] = {"pid": 1}
    cfg["reward_adapter"]["transport"] = {"kind": "subprocess"}
    check(step.template_problem(cfg, tpl[tag]) is None, "resolved config == template apart from server / transport / weights_path")
    cfg2 = json.loads(json.dumps(cfg))
    cfg2["learning_rate"] = 2e-4
    check("learning_rate" in (step.template_problem(cfg2, tpl[tag]) or ""), "a changed learning rate is detected")
    cfg3 = json.loads(json.dumps(cfg))
    cfg3["reward_adapter"]["weights_sha256"] = "0" * 64
    check("reward_adapter" in (step.template_problem(cfg3, tpl[tag]) or ""), "a changed M3 weights hash is detected")


def test_info_problems_uses_site_server_python():
    fr = T.read(PIPE / "pins" / "FREEZE.public.json")
    info = dict(fr["adapter_info"], weights_path="/mine/M3_best.pt")
    info["transport"] = {"kind": "subprocess", "server_python": os.environ["TEAM_RM_SERVER_PYTHON"]}
    info["server"] = {}
    check(T.info_problems(info, fr) == [], "adapter info equals FREEZE except site fields")
    info2 = dict(info, microbatch=8)
    check(T.info_problems(info2, fr) != [], "microbatch 8 differs from the frozen microbatch 1")


# ---------------------------------------------------------------------------------------------- privacy
# Generic patterns only.  Site-specific names (account, host, node, IP prefix, the frozen holdout's real file name) are
# kept out of this public file: list them one regex per line in a private file named by EXTRA_PATTERNS_FILE.
FORBIDDEN = [r"/sha" + r"red/", r"/ho" + r"me/", r"(?<![A-Za-z0-9_-])[A-Za-z0-9_-]{11}_\d+(?![A-Za-z0-9])",
             r"[A-Za-z]:\\Us" + "ers", r"/mn" + "t/c/"]
if os.environ.get("EXTRA_PATTERNS_FILE"):
    FORBIDDEN += [l.strip() for l in open(os.environ["EXTRA_PATTERNS_FILE"], encoding="utf-8")
                  if l.strip() and not l.startswith("#")]


def test_pipeline_sources_are_public_safe():
    bad = []
    for p in sorted(PIPE.rglob("*")):
        if not p.is_file() or "__pycache__" in p.parts or p.suffix not in (".py", ".json", ".md", ".txt"):
            continue
        text = p.read_text(encoding="utf-8")
        for pat in FORBIDDEN:
            for m in re.finditer(pat, text):
                bad.append((p.relative_to(PIPE).as_posix(), pat, m.group(0)[:40]))
    check(not bad, f"no site names, absolute paths or id-like tokens in pipeline/: {bad[:5]}")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
    print(f"{sum(RESULTS)} PASS, {len(RESULTS) - sum(RESULTS)} FAIL")
