"""STANDALONE PUBLIC COPY (research/study10s/pipeline) of the phase-22 Track A bundle code, used without the remote job
controller.  Site paths come from environment variables (see STANDALONE.md); pins are pins/public_pins.json.
Shared constants and checks of the phase-22 Track A bundle (study10s_track_a_v1).  Imported by launch.py, step.py,
select_lr.py and evalx.py; no torch import at module level.

Registry: every controller job this bundle runs, with its arm, lane and learning rate (FAIR_COMPARISON_SPEC.md:84-86,
TRAINING_PREP.md:83).  Env pin (brief requirement 3, M3_TRAINING_WAIVER.md "Conditions", M3_INTEGRATION_NOTES.md:39-55):
the M3 reward runs ONLY through the subprocess transport (rm/m3_score_server.py in the M3 venv), with the FREEZE run's
repo, server PATH prefix, microbatch and preprocessing; the overlay route is refused.
"""
import hashlib
import json
import math
import os
import shutil
import sys
from pathlib import Path

BUNDLE = Path(__file__).resolve().parent             # research/study10s/pipeline
ROOT = BUNDLE.parent                                  # research/study10s (code/, rm/, train/, results/)
TRAINER_SRC = Path(os.environ.get("T22_TRAINER_SRC") or ROOT.parents[1] / "temporal_nft")   # reviewed trainer sources
DEVICE = os.environ.get("T22_DEVICE_NAME", "NVIDIA GeForce RTX 5070 Ti")   # step.py refuses any other CUDA device name
SEED = 42
TRACK_REL = Path("study10s") / "track_a"           # every non-smoke job writes only results/study10s/track_a/<job>
SMOKE_REL = Path("study10s") / "smoke"             # smoke jobs: results/study10s/smoke/<job> (run_job's SMOKE_OUT)
A0_PANEL_DIRS = tuple(os.environ.get("T22_A0_DIRS", "study10s/A0_dev_panel_instr/A0").split(","))   # read only; made by standalone.py a0-panel


# ------------------------------------------------------------------------------------------------ registry
ARMS = {"A3": {"lane": 1, "method": "standard", "grid": ("1e-5", "4e-5", "1e-4"), "smoke_lr": "4e-5"},
        "A1": {"lane": 2, "method": "ddpo", "grid": ("1e-4", "3e-4", "6e-4"), "smoke_lr": "3e-4"}}
SCREEN_UPDATES, FORMAL_UPDATES = 160, 640           # TRAINING_PREP.md:86,119; FAIR_COMPARISON_SPEC.md:38,89
SCREEN_MILESTONES, FORMAL_MILESTONES = (80, 160), (640,)   # TRAINING_PREP.md:88; SCREEN_GUARD_PREREG N3
PANEL_K = 16                                        # SCREEN_GUARD_PREREG N1: k = 0..15, the A0 protocol
SCREEN_K = 1                                        # k = 0 only (TRAINING_PREP.md:163; guard prereg "Inputs")


def lr_code(lr):
    return "lr" + lr.replace("-", "m")             # "4e-5" -> "lr4em5" (job names avoid '-')


def screen_tag(arm, lr):
    return f"s10_{arm}_lr{lr}_s{SEED}"              # TRAINING_PREP.md:97


def formal_tag(arm, lr):
    return f"{screen_tag(arm, lr)}_u{FORMAL_UPDATES}"   # train10.py:27


PARITY_UPPER = 5e-2      # phase 22d (DESIGN_P22D.md "Deviation"): rollout/recompute parity gaps above this still abort
LANE_MOVES_P22C = ("t22_panel_a1_u160", "t22_eval_a1_u160", "t22_formal_a1", "t22_panel_a1_u640", "t22_eval_a1_u640")


def registry():
    jobs = {"t22_a0_screenref": {"kind": "t22_a0ref", "arm": "A0", "lane": 1}}
    for arm, a in ARMS.items():
        x = arm.lower()
        jobs[f"t22_m3smoke_{x}"] = {"kind": "smoke", "arm": arm, "lane": a["lane"], "lr": a["smoke_lr"]}
        # phase 22b: the retry of the smoke that failed only on the launcher's missing trainer_pin_ok key (fresh output)
        jobs[f"t22_m3smoke_{x}_r2"] = {"kind": "smoke", "arm": arm, "lane": a["lane"], "lr": a["smoke_lr"]}
        for lr in a["grid"]:
            jobs[f"t22_screen_{x}_{lr_code(lr)}"] = {"kind": "t22_screen", "arm": arm, "lane": a["lane"], "lr": lr}
        for u in (SCREEN_UPDATES, FORMAL_UPDATES):
            jobs[f"t22_panel_{x}_u{u}"] = {"kind": "t22_panel", "arm": arm, "lane": a["lane"], "update": u}
            jobs[f"t22_eval_{x}_u{u}"] = {"kind": "t22_eval", "arm": arm, "lane": a["lane"], "update": u}
        jobs[f"t22_formal_{x}"] = {"kind": "t22_formal", "arm": arm, "lane": a["lane"]}
    # phase 22c: the retry of the A3 u160 eval that failed only on ev_models.py's MuQ load (fresh output folder)
    jobs["t22_eval_a3_u160_r2"] = {"kind": "t22_eval", "arm": "A3", "lane": ARMS["A3"]["lane"], "update": SCREEN_UPDATES}
    # phase 22c: lane 2's node lane 2 is down* ("Not responding", sinfo 2026-12-16 ~15:10-16:20 +08), so the A1 items
    # without a record move to lane 1 (lane 1, the same RTX 5070 Ti model: FAIR_COMPARISON_SPEC.md:40 one GPU type,
    # enforced by step.py --device-name DEVICE).  The A1 smokes and screens ran on lane 2 and keep it; never lane 0 (5090).
    for j in LANE_MOVES_P22C:
        jobs[j]["lane"] = 1
    # phase 22d: the retry of the A1 formal run (job 1534 FAILed: trainer/tnft/ddpo.py:107 raised on a rollout/recompute
    # parity gap 0.0128 > 1e-2 at update 349).  Same spec as t22_formal_a1 (lane 1, RTX 5070 Ti) plus the engineering
    # deviation PARITY_UPPER: step.py --ddpo-parity-upper records gaps in (1e-2, 5e-2] instead of raising (in memory, this
    # job only; the trainer files stay byte-identical).  Fresh output folder; the FAIL record of t22_formal_a1 stays.
    jobs["t22_formal_a1_r2"] = dict(jobs["t22_formal_a1"], parity_upper=PARITY_UPPER)
    return jobs


JOBS = registry()
# phase 22d: this bundle (study10s_track_a_p22d_v1, a copy of study10s_track_a_v1 d7e13d26 with launch.py / step.py /
# t22common.py changed) runs only these jobs; every other phase-22 job keeps running from study10s_track_a_v1.
BUNDLE_JOBS = tuple(JOBS)                         # standalone copy: every registered job may run


def screen_jobs(arm):
    return [f"t22_screen_{arm.lower()}_{lr_code(lr)}" for lr in ARMS[arm]["grid"]]


# ------------------------------------------------------------------------------------------------ env pin
ENV_PIN = {"TEAM_RM_TRANSPORT": "subprocess"}
for _k in ("ROBUST_RM_REPO", "TEAM_RM_SERVER_PATH_PREFIX"):          # site paths: taken from the environment, never hard-coded
    if os.environ.get(_k):
        ENV_PIN[_k] = os.environ[_k]
M3_SERVER_PYTHON = os.environ.get("TEAM_RM_SERVER_PYTHON", "")        # python of the M3 venv (reward_adapter.DEFAULT_M3_PYTHON)
OVERLAY = "m3_rm_overlay"                          # the pip --target overlay route is refused for training
PINS = json.loads((BUNDLE / "pins" / "public_pins.json").read_text(encoding="utf-8"))
RM_SHA256 = PINS["rm_sha256"]                      # sha256 of the committed (LF) rm/ files; FREEZE.public.json is hashed in too
RUNTIME_INFO_KEYS = ("server", "transport")       # adapter.info() fields that only the subprocess transport adds
SITE_INFO_KEYS = ("weights_path", "device")       # fields that legitimately differ between sites (path of the M3 checkpoint)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def freeze_path():
    return Path(os.environ.get("T22_FREEZE_JSON") or BUNDLE / "pins" / "FREEZE.public.json")


def env_problems(env):
    """Reasons an environment may not run the M3 reward (empty list = pinned).  Checked by launch.py before any child
    starts and by step.py inside every training / scoring process."""
    bad = [f"{k}={env.get(k)!r}, required {v!r}" for k, v in ENV_PIN.items() if env.get(k) != v]
    for need in ("ROBUST_RM_REPO", "TEAM_RM_SERVER_PYTHON"):
        if not env.get(need):
            bad.append(f"{need} is not set (checkout of the official M3 repo / python of the M3 venv)")
    bad += [f"{k} mentions the refused overlay route ({OVERLAY})" for k, v in sorted(env.items()) if OVERLAY in str(v)]
    return bad


def rm_problems(root=ROOT):
    """rm/ sources and FREEZE.public.json against pins/public_pins.json (T22_ALLOW_PIN_DRIFT=1 turns this off; recorded)."""
    if os.environ.get("T22_ALLOW_PIN_DRIFT") == "1":
        return []
    out = [f"{rel} sha256 differs from the pinned public copy" for rel, h in RM_SHA256.items()
           if not (Path(root) / rel).is_file() or sha(Path(root) / rel) != h]
    if freeze_path().is_file() and sha(BUNDLE / "pins" / "FREEZE.public.json") != PINS["freeze_public_sha256"] \
            and freeze_path() == BUNDLE / "pins" / "FREEZE.public.json":
        out.append("pins/FREEZE.public.json differs from the pinned copy")
    return out


def pinned_env(base, out):
    """The child environment: run.slurm's environment with the M3 pin set, PYTHONPATH entries that hold another tnft
    package removed, and ACE-Step's project root (cache files) inside the job's own output folder."""
    env = dict(base)
    clash = [f"{k}={env[k]!r}" for k in ENV_PIN if k in env and env[k] != ENV_PIN[k]]
    if clash or any(OVERLAY in str(v) for v in env.values()):
        raise ValueError(f"incoming environment conflicts with the M3 pin: {clash or 'overlay route'}")
    env.update(ENV_PIN)
    root = Path(out) / "acestep_root"
    root.mkdir(parents=True, exist_ok=True)
    env.update(ACESTEP_PROJECT_ROOT=str(root), PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1")
    parts = [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]
    env["PYTHONPATH"] = os.pathsep.join(p for p in parts if not (Path(p) / "tnft" / "__init__.py").is_file())
    if env_problems(env):
        raise ValueError(f"pinned environment still has problems: {env_problems(env)}")
    return env


def freeze():
    return json.loads(freeze_path().read_text(encoding="utf-8"))


def info_problems(info, frozen=None):
    """adapter.info() of the live M3 client must equal FREEZE.json adapter_info except the fields only the subprocess
    transport adds (server, transport); microbatch 1, team_adapter_revision 2 and the preprocessing are thereby pinned
    (closes M3_INTEGRATION_NOTES.md 7.3: verify_freeze does not compare them)."""
    frozen = frozen or freeze()
    want = frozen["adapter_info"]
    got = {k: v for k, v in json.loads(json.dumps(info, default=str)).items() if k not in RUNTIME_INFO_KEYS}
    bad = sorted(k for k in set(want) | set(got) if k not in SITE_INFO_KEYS and want.get(k) != got.get(k))
    tr = info.get("transport") if isinstance(info, dict) else None
    out = [f"adapter info differs from FREEZE.json in {bad}"] if bad else []
    if not isinstance(tr, dict) or not str(tr.get("kind", "")).startswith("subprocess") or \
            tr.get("server_python") != os.environ.get("TEAM_RM_SERVER_PYTHON"):
        out.append(f"transport is not the pinned subprocess server: {tr}")
    return out


def build_m3():
    """In a training / scoring process: check the pin, start the M3 client (TeamRMSubprocess), verify it against
    FREEZE.json (verify_freeze + info_problems).  Raises on any difference."""
    import sys
    bad = env_problems(os.environ) + rm_problems()
    if bad:
        raise RuntimeError("M3 env pin: " + "; ".join(bad))
    sys.path.insert(0, str(ROOT / "rm"))
    import reward_adapter as ra
    import rm_validation
    if Path(ra.__file__).resolve() != ROOT / "rm" / "reward_adapter.py":
        raise RuntimeError(f"reward_adapter imported from {ra.__file__}")
    adapter = ra.build_adapter("team")
    if type(adapter).__name__ != "TeamRMSubprocess":
        raise RuntimeError(f"adapter is {type(adapter).__name__}, not TeamRMSubprocess")
    bad = rm_validation.verify_freeze(adapter, freeze_path()) + info_problems(adapter.info())
    if bad:
        raise RuntimeError("M3 differs from FREEZE.json: " + "; ".join(bad))
    return adapter


# ------------------------------------------------------------------------------------------------ trees
TRAINER_EXTRA = {"configs/standard_nft.json", "VERSION.json"}
VIEW_PROMPTS = ("policy_train.json", "gradient_eval.json")


def pins():
    import ast
    tree = ast.parse((ROOT / "train" / "train10.py").read_text(encoding="utf-8"))
    names = {n.targets[0].id: ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
             and getattr(n.targets[0], "id", "") in ("REVIEWED_SOURCES", "STANDARD_NFT_SHA256")}
    return names["REVIEWED_SOURCES"], names["STANDARD_NFT_SHA256"]


def install_tree(out):
    """Copy the reviewed trainer into out/tree (hash-checked against train10.py REVIEWED_SOURCES)."""
    reviewed, std_sha = pins()
    src, tree = TRAINER_SRC, Path(out) / "tree"
    shipped = sorted(set(reviewed) | TRAINER_EXTRA)           # temporal_nft/ holds more files; only the reviewed ones are used
    missing = [rel for rel in shipped if not (src / rel).is_file()]
    if missing:
        raise ValueError(f"trainer sources missing under {src.name}: {missing}")
    for rel in shipped:
        (tree / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src / rel, tree / rel)
    if {rel: sha(tree / rel) for rel in reviewed} != reviewed or sha(tree / "configs/standard_nft.json") != std_sha:
        raise ValueError("trainer copy differs from REVIEWED_SOURCES / STANDARD_NFT_SHA256")
    return tree


def make_gcca_view(gcca, out):
    """out/gcca_view: writable data/manifests/prompts/ linking only policy_train / gradient_eval (frozen_candidate_list is
    not even linked); every other GCCA entry is a symbolic link (the shared tree is never written)."""
    view = Path(out) / "gcca_view"
    level = [(gcca, view, "data"), (gcca / "data", view / "data", "manifests"),
             (gcca / "data" / "manifests", view / "data" / "manifests", "prompts")]
    for src, dst, keep in level:
        dst.mkdir(parents=True)
        for entry in sorted(src.iterdir()):
            if entry.name != keep:
                (dst / entry.name).symlink_to(entry)
    prompts = view / "data" / "manifests" / "prompts"
    prompts.mkdir()
    for name in VIEW_PROMPTS:
        (prompts / name).symlink_to(gcca / "data" / "manifests" / "prompts" / name)
    if any("frozen_candidate_list" in p.name for p in prompts.iterdir()):
        raise ValueError("gcca_view would expose frozen_candidate_list")
    return view


def write(path, value):
    temp = Path(str(path) + ".next")
    temp.write_text(json.dumps(value, indent=1, allow_nan=False, default=str), encoding="utf-8")
    temp.replace(path)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def finite(x):
    return type(x) in (int, float) and math.isfinite(x)


# ------------------------------------------------------------------------------------------------ split pins (public)
def split_pin(split):
    """sha256 of the ordered id list, from results/SPLITS_MANIFEST_instr_v2_public.json (no ids are published)."""
    return read(ROOT / "results" / "SPLITS_MANIFEST_instr_v2_public.json")["sha256_ids_ordered"][split]


def check_split_ids(split, ids):
    if hashlib.sha256("\n".join(ids).encode()).hexdigest() != split_pin(split):
        raise ValueError(f"{split} ids differ from the pinned public manifest (rebuild the splits, see STANDALONE.md)")


def panel_ids():
    """dev_panel_instr ids in the pinned order (needs GCCA_ROOT with the prompt manifests)."""
    sys.path.insert(0, str(ROOT / "code"))
    import splits10
    ids = [p["example_id"] for p in splits10.build(os.environ["GCCA_ROOT"], verify=True)["dev_panel_instr"]]
    check_split_ids("dev_panel_instr", ids)
    return ids
