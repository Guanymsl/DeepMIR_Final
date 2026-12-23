"""Wave 28 (phase3/docs/SFT_PREREG.md): ACE-Step 1.5 SFT as a third generator, every training and evaluation setting
mirroring the matching ACE-Step 1.5 Base item; only the DiT checkpoint differs. NOT a result by itself.

Generator override (top-level YAML key `generator: acestep_v15_sft`, applied by ext/run_ext.resolve before anything
else, like `backend: acestep_v1`): cfg.train.acestep.model_config = acestep-v15-sft and cfg.train.acestep.weights_sha256
= the sha256 of <ACESTEP_CHECKPOINTS_DIR>/acestep-v15-sft/model.safetensors (both inside the train fingerprint).
train_variant.policy_config_problems refuses a policy whose model_config / checkpoint sha256 differ, the formal shared
round 0 (1.5 Base clips) is never reused (ExtTrainer / P3 trainers generate their own SFT round 0), and the checkpoint
loaders (p3_eval.ext_state, gen.resolve_model) refuse an SFT LoRA on another generator and vice versa.

Item types (run_ext.HANDLERS):
  sft_calibration (SFT_CAL)  the Phase 3 reward calibration (ext/p3_calib.run_calibration, unchanged) on the SFT Base
      (initial LoRA, B = 0): the first 200 TRAIN prompts, one clip each, seed seed_for("expr4_p3_cal", sample_id), CFG 1,
      50 steps, 10 s, scored by P3Scorer.raw; population mean / std (ddof 0) of M3, CE, PQ, AB_raw. The clips are made
      first, the generator is released, then the scorers are loaded (ws3 memory; the scores are the same functions of
      the same clips). On PASS it writes FROZEN.json (the frozen normalisation: calibration sha256 + the four mean / std
      pairs), recorded with its sha256 in SFT_CAL/STATUS.json. VAL / TEST prompts are never used.
  sft_p3_train (SFT_SMK_p3, SFT_R0/R1/R2_s4X)  the P3E recipe (LR 4e-5, c_ref 1, EMA .99, 4 x 4, 4 timesteps, batch-std
      advantages, zero-signal skip) with the EXTENDED P3E config (rounds 200, the formal prompt order cycled,
      checkpoints / validation at the union of the Phase 3 and P3E rounds), run 0 -> 200 in ONE job in ext/<ID>/run.
      P3E_PREREG section 3 / test_fork_continue_equals_uninterrupted: the staged Base path (S1-S3, fork, S4, S5) gives the
      same raw weights, EMA, AdamW state, RNG and counters as one uninterrupted run with the extended config, so the
      single job equals the staged one. The mechanical P3E gates are applied POST HOC from the run folders (final_info):
      entry gate (u50) -> final 50 if closed, S5 gate (u100) -> final 100 if closed, else 200; the voting arms are R0 and
      R1 (R2 follows, never votes); seeds 43 / 44 also need the seed-42 gates (as in P3E). Reward normalisation: the
      frozen SFT_CAL (frozen_calibration: STATUS PASS, FROZEN.json and calibration.json sha256 == the STATUS records,
      train split, the first 200 train ids, disjoint from VAL / TEST, SFT generator); refused otherwise.
  v1p3_train (V1_SMK_p3, V1_R0/R1_s4X; SFT_PREREG F3 / F4)  the same single-job P3E recipe on ACE-Step v1 (top-level
      `backend: acestep_v1`, applied by run_ext.resolve as for the v1 tests): the P3E overrides on the v1 train section
      (algorithms/v1_config.v1_train_section; LoRA r 8 / alpha 8 on the v1 attention projections), train.ext.backend =
      acestep_v1 (as every v1 training run; policy_v1 checks its own time grid), the frozen V1E_CAL normalisation
      (ext/v1e.resolve_reward checks: STATUS PASS, sha256 == the STATUS record, train split, first 200 train ids), own
      round 0 (v1 Base clips). The P3E code paths were validated on the 1.5 policy only; V1_SMK_p3 (2 real rounds with a
      resume, 5090) gates the v1 arms.
  Evaluation: p3_test items with `generator:` (SFT) or `backend: acestep_v1` (v1) and baselines `init` (the generator's
      Base), `ext:<ID>:r200` (train_variant runs) and `sftp3:<ID>:ema_final|raw_final|valsel` (resolve_sftp3: a single-job
      P3E-recipe run of this wave on either generator; the post-hoc final update, the P3E pick rules); gen_eval listening
      items with `sftp3:<ID>:ema_final` style specs.
"""
from __future__ import annotations

import fnmatch
import hashlib
import json
import math
import re
from pathlib import Path

import common as C
from ext import result

FORMAL_MODEL = "acestep-v15-base"
GENERATOR = "acestep_v15_sft"
GENERATORS = {GENERATOR: {"model_config": "acestep-v15-sft",
                          # sha256 of <ACESTEP_CHECKPOINTS_DIR>/acestep-v15-sft/model.safetensors (4,787,825,604 bytes),
                          # computed on the lab host 2026-12-22 (sha256sum; equals its model.safetensors.sha256.json)
                          "weights_sha256": "d4dd3a93870f06720027965b90771f529ab02094b3d29e2518f1d5e097e1af7e"}}
MODEL_CONFIG = GENERATORS[GENERATOR]["model_config"]
WEIGHTS_SHA256 = GENERATORS[GENERATOR]["weights_sha256"]
GENERATOR_TYPES = ("train_variant", "gen_eval", "p3_test", "sft_calibration", "sft_p3_train",
                   "v1e_train")                           # v1e_train: F2, the MEANO reward on the SFT DiT
CAL_ITEM = "SFT_CAL"
CAL_PATH = f"ext/{CAL_ITEM}/calibration.json"
FROZEN_PATH = f"ext/{CAL_ITEM}/FROZEN.json"
CAL_N = 200
SMOKE_ITEM = "SFT_SMK_p3"                                  # the real SFT P3 arms refuse to start unless this is PASS
STAT_KEYS = ("m3", "ce", "pq", "ab_raw")
ARMS = ("R0", "R1", "R2")
VOTING = ("R0", "R1")                                     # post-hoc gates: R2 follows the pair's decision
CAL_KEYS = {"id", "type", "question", "generator", "split", "n_prompts", "batch", "minutes_estimate", "controller",
            "expected", "notes"}
P3_KEYS = {"id", "type", "question", "generator", "backend", "arm", "seed", "calibration", "val_refs", "smoke_rounds",
           "resume_after", "minutes_estimate", "controller", "expected", "notes"}
V1_CAL_PATH = "ext/V1E_CAL/calibration.json"                # = ext/v1e.CAL_PATH (checked in profile_of)
# single-job P3E-recipe runs of this wave: item type -> generator profile (item names <prefix>_<arm>_s<seed>)
PROFILES = {"sft_p3_train": {"generator": GENERATOR, "prefix": "SFT", "calibration": CAL_PATH, "smoke": "SFT_SMK_p3",
                             "v1": False, "arms": ARMS},
            "v1p3_train": {"generator": "acestep_v1", "prefix": "V1", "calibration": V1_CAL_PATH, "smoke": "V1_SMK_p3",
                           "v1": True, "arms": VOTING}}
SPEC = re.compile(r"sftp3:([A-Za-z0-9_]+):(ema_final|raw_final|valsel|ema_u\d{3}|raw_u\d{3})$")


# ---------------------------------------------------------------------------------------------------- generator
def apply_generator(cfg: dict, name) -> dict:
    """cfg with the generator's DiT folder and weights sha256 in train.acestep (in place; returns cfg)."""
    if name not in GENERATORS:
        raise ValueError(f"generator {name!r} unknown (known: {sorted(GENERATORS)})")
    a = cfg["train"]["acestep"]
    if a.get("model_config") != FORMAL_MODEL or "weights_sha256" in a:
        raise ValueError(f"generator {name}: the config is not the formal {FORMAL_MODEL} train section")
    g = GENERATORS[name]
    cfg["train"] = dict(cfg["train"], acestep=dict(a, model_config=g["model_config"], weights_sha256=g["weights_sha256"]))
    return cfg


def without_generator(cfg: dict) -> dict:
    """cfg with a pinned generator of GENERATORS put back to the formal DiT (the inverse of apply_generator), for the
    comparison with the formal run only.  Only the exact (model_config, weights_sha256) pair of GENERATORS is put back;
    every other config is returned as it is, so any other difference stays visible.  cfg itself is never changed."""
    a = (cfg.get("train") or {}).get("acestep") or {}
    pair = {"model_config": a.get("model_config"), "weights_sha256": a.get("weights_sha256")}
    if pair not in GENERATORS.values():
        return cfg
    formal = {k: v for k, v in a.items() if k != "weights_sha256"}
    formal["model_config"] = FORMAL_MODEL
    return dict(cfg, train=dict(cfg["train"], acestep=formal))


def model_config(cfg: dict) -> str | None:
    return ((cfg.get("train") or {}).get("acestep") or {}).get("model_config")


def is_sft(cfg: dict) -> bool:
    return model_config(cfg) == MODEL_CONFIG


def check_same_generator(want: str | None, got: str | None, what: str) -> None:
    """An SFT LoRA is never loaded into another generator, nor another generator's LoRA into SFT."""
    if (want == MODEL_CONFIG or got == MODEL_CONFIG) and want != got:
        raise RuntimeError(f"{what}: trained on generator {got!r}, evaluated on {want!r} (generator mismatch)")


def run_model_config(run_dir: Path) -> str | None:
    """train.acestep.model_config of a run folder's resolved_config.yaml (None if the file is missing)."""
    import yaml
    p = Path(run_dir) / "resolved_config.yaml"
    if not p.is_file():
        return None
    rc = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    return model_config(rc)


# ---------------------------------------------------------------------------------------------------- calibration
class _GenerateOnly(Exception):
    """Raised by _NoScore.raw: the first pass of the calibration stops after the clips are written."""


class _NoScore:
    def raw(self, *a, **k):
        raise _GenerateOnly()

    def info(self):
        return None

    def close(self):
        pass


def _stats(cal: dict) -> dict:
    return {k: {"mean": float(cal["stats"][k]["mean"]), "std": float(cal["stats"][k]["std"])} for k in STAT_KEYS}


def run_calibration(cfg: dict, exp: dict, out, log=None, *, policy=None, scorer=None) -> dict:
    from ext import p3_calib as PC
    from ext import p3_eval as PE
    from ext import train_variant as TV
    from ext import v1e as V1E
    bad = sorted(set(exp) - CAL_KEYS)
    if bad:
        raise ValueError(f"{exp.get('id')}: unknown keys {bad}")
    if exp.get("generator") != GENERATOR or exp.get("split") != "train":
        raise ValueError(f"{exp.get('id')}: the SFT calibration needs generator {GENERATOR} and split train")
    out = Path(out)
    log = log or C.Log(out / "p3_calibration.log")
    base = TV.formal_base(cfg)
    if not is_sft(base):
        raise RuntimeError("sft_calibration: the resolved train section is not ACE-Step 1.5 SFT (run_ext generator)")
    flags = TV.run_flags(cfg, exp)
    n = int(exp.get("n_prompts", CAL_N))
    lp = flags["limit_prompts"]
    n_eff = min(n, int(lp)) if lp is not None else n
    ids = V1E.train_ids(base, n_eff)
    overlap = sorted(set(ids) & V1E.held_out_ids(base))
    if overlap:
        raise RuntimeError(f"calibration train ids overlap VAL / TEST: {overlap[:5]}")
    sub = {k: v for k, v in exp.items() if k not in ("generator", "split")}
    extra = {"what": "SFT reward calibration (SFT_PREREG.md): ACE-Step 1.5 SFT Base clips of the TRAIN prompts",
             "generator": GENERATOR, "model_config": MODEL_CONFIG, "weights_sha256": WEIGHTS_SHA256,
             "item": str(exp.get("id")), "ids_sha256": V1E.ids_sha256(ids), "held_out_disjoint": True,
             "generator_released_before_scoring": True}
    cdir = out / "calibration"
    rows = C.train_sequence(C.load_split(base, "train"))[:n_eff]
    have = {r["sample_id"]: r for r in (C.read_csv(cdir / "scores.csv") if (cdir / "scores.csv").is_file() else [])}
    need = [r for r in rows if not PC._clip_ok(base, have.get(r["sample_id"]), r)]
    gpu = None
    if need:                                              # pass 1: clips only, then the generator is released
        own_policy = policy is None
        if own_policy:
            from algorithms.policy import build_policy
            policy = build_policy(base)
        gpu = policy.gpu_name()
        try:
            PC.run_calibration(cfg, sub, out, log, policy=policy, scorer=_NoScore(), base=base, record_extra=extra)
        except _GenerateOnly:
            pass
        if own_policy:
            box, policy = [policy], None
            PE.release_generator(box, log)
        log(f"SFT calibration: {len(need)} clips generated on {gpu}; generator released before scoring")
    res = PC.run_calibration(cfg, sub, out, log, policy=None, scorer=scorer, base=base,
                             record_extra=dict(extra, gpu=gpu or C.gpu_name()))
    if res.get("failed") or res["counts"] != res["expected"]:
        return res
    cal_file = out / "calibration.json"
    cal = json.loads(cal_file.read_text(encoding="utf-8"))
    full = None
    if not cal.get("mock_rm"):                               # review P28 L7: the policy's pin check uses GCCA's cached
        full = file_sha256(weights_file())                    # sha (size / mtime sidecar); one full read here
        res["extra"]["weights_sha256_full"] = full
        if full != WEIGHTS_SHA256:
            res["failed"] = list(res.get("failed") or []) + ["weights_sha256_full"]
            log(f"SFT calibration: full sha256 of the DiT weights {str(full)[:12]} != pinned {WEIGHTS_SHA256[:12]}; "
                "FROZEN.json not written")
            return res
    frozen = {"version": 1, "item": str(exp.get("id")), "calibration": CAL_PATH,
              "calibration_sha256": C.sha256_file(cal_file), "n": int(cal["n"]), "split": "train",
              "ids_sha256": V1E.ids_sha256(cal["ids"]), "stats": _stats(cal), "generator": GENERATOR,
              "model_config": MODEL_CONFIG, "weights_sha256": WEIGHTS_SHA256, "weights_sha256_full": full,
              "effective_weights_R1": V1E.effective_weights(_stats(cal)),
              "mock_rm": bool(cal.get("mock_rm")), "limited": bool(cal.get("limited")),
              "rule": "frozen before any SFT training: every SFT R0 / R1 / R2 run resolves exactly this file and this "
                      "calibration.json (sha256 recorded in SFT_CAL/STATUS.json) and refuses to run without them"}
    C.write_json(out / "FROZEN.json", frozen)
    res["outputs"] = list(res["outputs"]) + [out / "FROZEN.json"]
    res["extra"]["frozen"] = {"calibration_sha256": frozen["calibration_sha256"], "stats": frozen["stats"]}
    res["extra"]["effective_weights"] = frozen["effective_weights_R1"]
    return res


def weights_file() -> Path:
    """<ACESTEP_CHECKPOINTS_DIR>/acestep-v15-sft/model.safetensors, resolved as algorithms.policy.Expr4Policy does."""
    import os
    ck = os.environ.get("ACESTEP_CHECKPOINTS_DIR")
    if not ck:
        from algorithms.policy import GCCA
        ck = GCCA / "checkpoints"
    return Path(ck) / MODEL_CONFIG / "model.safetensors"


def file_sha256(path: Path, chunk: int = 1 << 23) -> str | None:
    """Full streaming sha256 of a file (no cache); None when the file is missing."""
    path = Path(path)
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def frozen_calibration(base: dict, mock: bool = False) -> dict:
    """The frozen SFT normalisation for training / test resolution (refuses anything else)."""
    from ext import p3_reward as PR
    from ext import v1e as V1E
    root = C.root(base)
    st = C.read_json(root / "ext" / CAL_ITEM / "STATUS.json", {}) or {}
    if st.get("state") != "PASS":
        raise RuntimeError(f"ext/{CAL_ITEM} is not PASS (SFT R0 / R1 / R2 need the frozen SFT normalisation)")
    if not mock and (bool(st.get("mock_rm")) or bool(st.get("limited"))):
        raise RuntimeError(f"ext/{CAL_ITEM} is a mock / limited plumbing run: not a calibration for a real run")
    outs = st.get("outputs") or {}
    want_cal, want_frz = outs.get(CAL_PATH), outs.get(FROZEN_PATH)
    if not want_cal or not want_frz:
        raise RuntimeError(f"ext/{CAL_ITEM}/STATUS.json does not record {CAL_PATH} and {FROZEN_PATH}")
    fp = root / FROZEN_PATH
    if not fp.is_file() or C.sha256_file(fp) != want_frz:
        raise RuntimeError(f"{FROZEN_PATH} missing or not the file recorded in ext/{CAL_ITEM}/STATUS.json")
    frz = json.loads(fp.read_text(encoding="utf-8"))
    cal = PR.load_calibration(root / CAL_PATH, want_cal)
    if frz.get("calibration_sha256") != cal["_sha256"]:
        raise RuntimeError(f"{FROZEN_PATH} freezes another calibration.json")
    if cal.get("split") != "train" or cal.get("item") != CAL_ITEM or cal.get("generator") != GENERATOR or \
            cal.get("weights_sha256") != WEIGHTS_SHA256:
        raise RuntimeError(f"{CAL_PATH}: not an SFT TRAIN-split calibration of {CAL_ITEM}")
    if frz.get("stats") != _stats(cal):
        raise RuntimeError(f"{FROZEN_PATH}: stats differ from {CAL_PATH}")
    n = int(cal.get("n") or 0)
    if not mock and n != CAL_N:
        raise RuntimeError(f"{CAL_PATH}: n = {n}, the pre-registered calibration has {CAL_N} train prompts")
    ids = list(cal.get("ids") or [])
    if ids != V1E.train_ids(base, n):
        raise RuntimeError(f"{CAL_PATH}: its ids are not the first {n} train prompts")
    if set(ids) & V1E.held_out_ids(base):
        raise RuntimeError(f"{CAL_PATH}: calibration ids overlap VAL / TEST")
    if not mock and (bool(cal.get("mock_rm")) or bool(cal.get("limited"))):
        raise RuntimeError(f"{CAL_PATH}: mock / limited calibration in a real run")
    return cal


# ---------------------------------------------------------------------------------------------------- P3 training
def item_name(arm: str, seed: int, prefix: str = "SFT") -> str:
    return f"{prefix}_{arm}_s{int(seed)}"


def profile_of(exp: dict) -> dict:
    """The generator profile of a single-job P3E-recipe item (sft_p3_train / v1p3_train) with its YAML checks."""
    if exp.get("type") not in PROFILES:
        raise ValueError(f"{exp.get('id')}: type {exp.get('type')!r} is not a single-job P3E-recipe item {sorted(PROFILES)}")
    pr = PROFILES[exp["type"]]
    if pr["v1"]:
        from ext import v1e as V1E
        if V1E.CAL_PATH != V1_CAL_PATH:
            raise RuntimeError("V1_CAL_PATH differs from ext/v1e.CAL_PATH")
        if exp.get("backend") != "acestep_v1" or "generator" in exp:
            raise ValueError(f"{exp.get('id')}: v1p3_train needs top-level backend acestep_v1 (no generator)")
    elif exp.get("generator") != GENERATOR or "backend" in exp:
        raise ValueError(f"{exp.get('id')}: sft_p3_train needs generator {GENERATOR} (no backend)")
    if exp.get("arm") not in pr["arms"] or exp.get("calibration") != pr["calibration"]:
        raise ValueError(f"{exp.get('id')}: needs arm in {pr['arms']} and calibration {pr['calibration']}")
    return pr


def _is_profile_cfg(base: dict, pr: dict) -> bool:
    from algorithms import v1_config as V1
    return V1.is_v1(base) if pr["v1"] else is_sft(base)


def p3_calibration(cfg: dict, pr: dict, mock: bool) -> dict:
    """The frozen normalisation of the profile: SFT_CAL (frozen_calibration) or V1E_CAL (ext/v1e checks)."""
    from ext import train_variant as TV
    if not pr["v1"]:
        return frozen_calibration(TV.formal_base(cfg), mock=mock)
    from ext import v1e as V1E
    flags = {"mock_rm": bool(mock), "limit_prompts": None, "limit_rounds": None}
    return V1E.resolve_reward(cfg, {"calibration": V1E.CAL_PATH}, flags, backend="acestep_v1")[1]


def run_dir(root: Path, item: str) -> Path:
    return Path(root) / "ext" / item / "run"


def resolve_p3(base: dict, arm: str, cal: dict, n_train=200, seed=42, smoke=None) -> dict:
    """The P3E extended config on the generator's base (`smoke` = (rounds, resume_after): a short config with checkpoints
    and EMA + raw validation at resume_after and rounds, the prompt order cycled as in the extended config). v1 base
    (acestep backend acestep_v1): train.ext.backend = acestep_v1 as in every v1 training run (inside the fingerprint)."""
    from algorithms import v1_config as V1
    from ext import p3e as X
    if arm not in ARMS:
        raise ValueError(f"arm must be one of {ARMS}")
    if smoke:
        rounds, k = (int(x) for x in smoke)
        tcfg = X._resolve(base, arm, cal, n_train, seed, rounds, [k, rounds], [k, rounds], [k, rounds], repeat=True)
    else:
        tcfg = X.resolve_ext(base, arm, cal, n_train, seed)
    if V1.is_v1(base):
        tcfg["train"]["ext"]["backend"] = "acestep_v1"
    return tcfg


def _trainer_cls():
    from ext import p3e as X

    class SFTP3Trainer(X.P3ETrainer):
        """P3ETrainer on the SFT generator: round 0 (SFT Base, B = 0) is always generated in this run (the formal
        shared round 0 holds 1.5 Base clips); ext/sft.py joins the code record."""

        def _round0(self) -> None:
            if (Path(self.rt["round0_dir"]) / "COMPLETE.json").exists():
                raise RuntimeError("SFT run: a shared round 0 must never be reused")
            return super()._round0()

        def _code_record(self) -> dict:
            rec = super()._code_record()
            p = Path(__file__).resolve()
            rec[C._code_name(p)] = hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            return rec
    return SFTP3Trainer


def plan_p3(cfg: dict, exp: dict, out: Path, cal: dict | None = None) -> dict:
    from ext import train_variant as TV
    bad = sorted(set(exp) - P3_KEYS)
    if bad:
        raise ValueError(f"{exp.get('id')}: unknown keys {bad}")
    pr = profile_of(exp)
    flags = TV.run_flags(cfg, exp)
    if flags["limit_rounds"] is not None or flags["limit_prompts"] is not None:
        raise ValueError("single-job P3E-recipe arms do not accept --limit-* (the smoke is a YAML with smoke_rounds)")
    base = TV.formal_base(cfg)
    if not _is_profile_cfg(base, pr):
        raise RuntimeError(f"{exp['type']}: the resolved train section is not the {pr['generator']} generator")
    root = C.root(base)
    if exp.get("smoke_rounds"):
        if exp["id"] != pr["smoke"]:
            raise ValueError(f"{exp['id']}: the smoke of {exp['type']} is {pr['smoke']}")
    elif exp["id"] != item_name(exp["arm"], int(exp.get("seed", 42)), pr["prefix"]):
        want = item_name(exp["arm"], int(exp.get("seed", 42)), pr["prefix"])
        raise ValueError(f"{exp['id']}: {exp['type']} items are named {want}")
    if not exp.get("smoke_rounds") and not flags["mock_rm"]:
        sst = C.read_json(root / "ext" / pr["smoke"] / "STATUS.json", {}) or {}
        if sst.get("state") != "PASS":
            from algorithms import NonRetryableError
            raise NonRetryableError(f"{exp['id']}: ext/{pr['smoke']} is {sst.get('state')!r}, not PASS (the smoke gates "
                                    "every real run of this generator)")
    if cal is None:
        try:
            cal = p3_calibration(cfg, pr, flags["mock_rm"])
        except (RuntimeError, ValueError) as e:            # a missing / unfrozen normalisation is not retried
            from algorithms import NonRetryableError
            raise NonRetryableError(f"{exp['id']}: frozen calibration refused: {e}") from e
    n_train = len(C.load_split(base, "train"))
    seed, arm = int(exp.get("seed", 42)), exp["arm"]
    smoke = (int(exp["smoke_rounds"]), int(exp.get("resume_after", 1))) if exp.get("smoke_rounds") else None
    if smoke and not 1 <= smoke[1] < smoke[0]:
        raise ValueError("resume_after must be in [1, smoke_rounds)")
    tcfg = resolve_p3(base, arm, cal, n_train, seed, smoke)
    until = int(tcfg["train"]["rounds"])
    rd = Path(out) / "run"
    tcfg["_run_dir"] = str(rd)
    formal_fp = C.train_fingerprint(base)
    tcfg["_ext"] = {"id": exp["id"], "formal_train_fingerprint": formal_fp, "mock_rm": flags["mock_rm"],
                    "limited": False, "recovery": f"python3 ext/run_ext.py --exp {exp['id']}",
                    "round0_dir": str(rd / "_sft_no_shared_round0")}
    tcfg["_p3"] = {"arm": arm, "stage": "SFT", "until": until, "diagnostics": True,
                   "val_refs": str(root / exp["val_refs"]) if exp.get("val_refs") else None,
                   "calibration_path": str(root / pr["calibration"])}
    save = list(tcfg["train"]["ext"]["p3"]["save_rounds"])
    return {"id": exp["id"], "cfg": tcfg, "base": base, "arm": arm, "stage": "SFT", "until": until, "out": Path(out),
            "run_dir": rd, "cal": cal, "mock_rm": flags["mock_rm"], "seed": seed, "smoke": smoke,
            "train_fingerprint": C.train_fingerprint(tcfg), "formal_train_fingerprint": formal_fp,
            "previous_until": 0, "floor": 0, "save_rounds": save, "ext_stage": False, "profile": pr}


def run_train(cfg: dict, exp: dict, out, log=None, *, policy=None, reward=None) -> dict:
    """One SFT arm-seed, 0 -> 200 (or the smoke: 0 -> resume_after, then a resumed second call to smoke_rounds)."""
    import time
    import numpy as np
    import train as T
    from ext import p3e as X
    from ext import train_variant as TV
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    log = log or C.Log(out / "sft_p3_train.log")
    p = plan_p3(cfg, exp, out)
    rd = p["run_dir"]
    rd.mkdir(parents=True, exist_ok=True)
    if p["mock_rm"] and not (rd / "PLUMBING.json").is_file():
        if (rd / "checkpoints").is_dir() and any((rd / "checkpoints").glob("round_*")):
            raise RuntimeError(f"{rd} holds a real run; --mock-rm needs another item")
        C.write_json(rd / "PLUMBING.json", {"mock_rm": True, "note": "plumbing run (not a result)"})
    if not p["mock_rm"] and (rd / "PLUMBING.json").is_file():
        raise RuntimeError(f"{rd} holds a plumbing run; move it away before the real run")
    if policy is None:
        from algorithms.policy_v1 import build_policy_any       # v1 profile -> ExprV1Policy, else Expr4Policy (SFT DiT)
        policy = build_policy_any(p["cfg"])
    TV.reset_policy(policy, p["cfg"], int(p["cfg"]["train"]["lora"]["init_seed"]))
    own = reward is None
    if own:
        from ext import p3_reward as PR
        reward = PR.build_scorer(p["cfg"], p["cal"], mock=p["mock_rm"])
    t0 = time.time()
    notes = []
    cls = _trainer_cls()
    try:
        log(f"{exp['id']}: {p['profile']['generator']} arm {p['arm']} seed {p['seed']} -> round {p['until']} in "
            f"{C.rel(p['base'], rd)} "
            f"(fingerprint {p['train_fingerprint'][:12]}, frozen calibration {str(p['cal'].get('_sha256'))[:12]})")
        legs = [p["smoke"][1], p["until"]] if p["smoke"] else [p["until"]]
        for until in legs:                                   # smoke: the second leg resumes from the checkpoint
            T.train(p["cfg"], "diffusion_nft", mock_rm=p["mock_rm"], policy=policy, reward=reward, log=log,
                    trainer_cls=cls, until=until)
    finally:
        if own:
            reward.close()
    counts, failed = X.verify(p)
    expected = X.expected_counts_e(p["until"], counts.get("optimizer_steps"), p["save_rounds"], 0)
    rows = C.read_csv(rd / "training_log.csv")
    skipped = sum(int(x.get("zero_signal_skipped") or 0) for x in rows)
    if counts["optimizer_steps"] != p["until"] - skipped:
        failed.append("optimizer_steps_vs_skips")
    if p["smoke"]:
        resumed = [ln for ln in (rd / "train.log").read_text(encoding="utf-8", errors="replace").splitlines()
                   if "resum" in ln.lower()] if (rd / "train.log").is_file() else []
        if not resumed:
            notes.append("smoke: no resume line in run/train.log (informational)")
    outputs = [f for f in (rd / "training_log.csv", rd / "p3_checkpoints.csv", rd / "p3_val_summary.json",
                           rd / "resources.csv") if f.is_file()]
    secs = [float(x["seconds"]) for x in rows if x.get("seconds")]
    vram = [float(x["peak_vram_gb"]) for x in rows if x.get("peak_vram_gb")]
    extra = {"arm": p["arm"], "seed": p["seed"], "until": p["until"], "run_dir": C.rel(p["base"], rd),
             "generator": p["profile"]["generator"],
             "weights_sha256": None if p["profile"]["v1"] else WEIGHTS_SHA256,
             "train_fingerprint": p["train_fingerprint"], "calibration_sha256": p["cal"].get("_sha256"),
             "zero_signal_skips": skipped, "seconds_per_update_mean": float(np.mean(secs)) if secs else None,
             "peak_vram_gb_max": max(vram) if vram else None, "wall_s": time.time() - t0,
             "minutes_estimate": exp.get("minutes_estimate"), "smoke": bool(p["smoke"])}
    return result(counts, expected, failed, notes, outputs, **extra)


# ---------------------------------------------------------------------------------------------------- post-hoc gates
def _stop_round(run: Path) -> int | None:
    s = C.read_json(Path(run) / "P3_STOP.json")
    if not s:
        return None
    try:
        return int(s.get("round"))
    except (TypeError, ValueError):
        return 0


def _stopped_by(run: Path, rnd: int) -> bool:
    s = _stop_round(run)
    return s is not None and s <= int(rnd)


def entry_evidence(run: Path) -> dict:
    """P3E _arm_evidence_entry at update 50 of a single-job run (selection at 50 = selection_by_final["50"])."""
    from ext import p3e as X
    ck = lambda r: X._csv_row(Path(run) / "p3_checkpoints.csv", r) or {}          # noqa: E731
    summ = C.read_json(Path(run) / "p3_val_summary.json") or {}
    sel50 = (summ.get("selection_by_final") or {}).get("50")
    ready = bool(sel50 is not None and X._f(ck(40).get("gd_cos")) is not None and
                 X._f(ck(50).get("gd_cos")) is not None and X._f(ck(30).get("drift_raw")) is not None)
    return {"stopped": _stopped_by(run, 50), "have50": X._has_ckpt(Path(run), 50), "diag_ready": ready}


def s5_evidence(run: Path) -> dict:
    from ext import p3e as X
    run = Path(run)
    return {"stopped": _stopped_by(run, 100), "have100": X._has_ckpt(run, 100),
            "drift75": X._f((X._csv_row(run / "p3_checkpoints.csv", 75) or {}).get("drift_raw")),
            "drift100": X._f((X._csv_row(run / "p3_checkpoints.csv", 100) or {}).get("drift_raw")),
            "m3_raw50": X._raw_m3(run, 50), "m3_raw100": X._raw_m3(run, 100)}


ENDED = ("PASS", "FAIL")


def require_ended(root: Path, items) -> None:
    """Post-hoc gates read complete run folders only: every listed training item must have ENDED (STATUS.json state
    PASS or FAIL, the file run_ext.check_requires reads). A run still training (RUNNING / no STATUS yet) would look like
    a run without u50 / u100 evidence and close a gate that the finished run opens (review P28 B1)."""
    from algorithms import NonRetryableError
    bad = []
    for x in items:
        st = (C.read_json(Path(root) / "ext" / x / "STATUS.json", {}) or {}).get("state")
        if st not in ENDED:
            bad.append(f"{x} (status {st!r})")
    if bad:
        raise NonRetryableError(f"post-hoc gate needs {', '.join(bad)} ended (PASS or FAIL); the evaluating item must "
                                "list it in controller.after_ended (SFT_PREREG section 5)")


def gates(root: Path, seed: int, prefix: str = "SFT") -> dict:
    """The P3E entry and S5 gates of one seed, recomputed from the single-job run folders of the voting arms (both
    must have ended: require_ended; for seeds 43 / 44 the seed-42 call checks the seed-42 arms)."""
    from ext import p3e as X
    root = Path(root)
    seed = int(seed)
    require_ended(root, [item_name(a, seed, prefix) for a in VOTING])
    runs = {a: run_dir(root, item_name(a, seed, prefix)) for a in VOTING}
    seed_ok = None
    g42 = None
    if seed != 42:
        g42 = gates(root, 42, prefix)
        # staged P3E: a seed-43 / 44 entry needs S4(42) completed, and S4(42) ran only behind an open entry(42) gate;
        # the single job always trains to u200, so the closed entry(42) decision is carried explicitly (review P28 M1)
        seed_ok = g42["entry"]["open"] and all(X._has_ckpt(run_dir(root, item_name(a, 42, prefix)), 100) and
                                               not _stopped_by(run_dir(root, item_name(a, 42, prefix)), 100)
                                               for a in VOTING)
    ent = X.entry_gate({a: entry_evidence(r) for a, r in runs.items()}, None, None, False, seed_ok)
    s5 = X.s5_gate({a: s5_evidence(r) for a, r in runs.items()})
    if seed != 42 and not (g42["entry"]["open"] and g42["s5"]["open"]):
        s5["open"] = False
        s5["reasons"].append("seed-42 S5 gate closed (or its entry gate closed)")
    final = 50 if not ent["open"] else (100 if not s5["open"] else 200)
    return {"seed": seed, "prefix": prefix, "entry": ent, "s5": s5, "final_gate": final, "voting": list(VOTING),
            "rule": "P3E entry / S5 gates applied post hoc to the single-job runs (SFT_PREREG section 4)"}


def final_info(root: Path, seed: int, arm: str, prefix: str = "SFT") -> dict:
    """The update of the arm's test record under the staged protocol: the gate's final (50 / 100 / 200), lowered to
    the highest candidate with a complete checkpoint (P3E reached_final); None when the arm stopped at or before
    that update (a stop after it could not have happened in the staged protocol) or no candidate exists."""
    from ext import p3e as X
    g = gates(root, seed, prefix)
    if arm not in VOTING:                                     # R2: its own run must have ended too
        require_ended(root, [item_name(arm, seed, prefix)])
    run = run_dir(root, item_name(arm, seed, prefix))
    F = g["final_gate"]
    cands = (50,) if F == 50 else tuple(c for c in (100, 200) if c <= F)
    if _stopped_by(run, F):
        return {"final": None, "reason": f"arm {arm} stopped at round {_stop_round(run)} (<= {F})", "gates": g}
    got = [c for c in cands if X._has_ckpt(run, c)]
    if not got:
        return {"final": None, "reason": f"arm {arm}: no complete checkpoint at {list(cands)}", "gates": g}
    return {"final": max(got), "reason": None, "gates": g}


def resolve_sftp3(cfg: dict, spec: str, policy=None, *, allow_none: bool = False):
    """sftp3:<ID>:<pick> -> {spec, kind, round, state, ...} of an SFT P3 single-job run (read-only). Picks: ema_final /
    raw_final (the post-hoc final update), valsel (the EMA checkpoint the validation selected up to that update,
    selection_by_final[F]; skipped when NA or equal to the final update, as in P3E run_test), ema_uNNN / raw_uNNN (only when NNN is the final update). With allow_none
    a stopped / NA pick returns {"skip": reason} instead of raising (p3_test notes it; gen_eval refuses)."""
    import train as T
    from ext import p3_eval as PE
    from ext import run_ext as R
    from ext import train_variant as TV
    m = SPEC.match(spec)
    if not m:
        raise ValueError(f"model spec {spec!r} is not sftp3:<ID>:ema_final|raw_final|valsel|ema_uNNN|raw_uNNN")
    item, pick = m.group(1), m.group(2)
    exp = R.load_experiment(item)
    if exp["type"] not in PROFILES or exp.get("smoke_rounds"):
        raise ValueError(f"model spec {spec!r}: {item} is not a single-job P3E-recipe training item")
    pr = profile_of(exp)
    base = TV.formal_base(cfg)
    if not _is_profile_cfg(base, pr):
        raise RuntimeError(f"model spec {spec!r}: the evaluating config is not the {pr['generator']} generator")
    root = C.root(base)
    arm, seed = exp["arm"], int(exp.get("seed", 42))
    if item != item_name(arm, seed, pr["prefix"]):
        raise ValueError(f"{item}: {exp['type']} items are named {item_name(arm, seed, pr['prefix'])}")
    fin = final_info(root, seed, arm, pr["prefix"])

    def skip(why):
        if allow_none:
            return {"spec": spec, "skip": why, "gates": fin["gates"]}
        raise RuntimeError(f"model {spec}: {why}")
    if fin["final"] is None:
        return skip(fin["reason"])
    F = int(fin["final"])
    run = run_dir(root, item)
    if pick in ("ema_final", "raw_final"):
        r, tag = F, pick[:3]
    elif pick == "valsel":
        sel = ((C.read_json(run / "p3_val_summary.json") or {}).get("selection_by_final") or {}).get(str(F))
        if not sel or sel.get("round") is None:
            return skip(f"validation-selected checkpoint NA up to u{F}")
        if int(sel["round"]) == F:                       # P3E run_test: the record is shared with ema_final
            return skip(f"validation-selected = EMA u{F} (record shared with ema_final)")
        r, tag = int(sel["round"]), "ema"
    else:
        r, tag = int(pick[5:]), pick[:3]
        if r != F:
            return skip(f"u{r} requested, the arm's final update under the gates is u{F}")
    mock = bool((cfg.get("ext_run") or {}).get("mock_rm"))
    cal = p3_calibration(cfg, pr, mock)
    tcfg = resolve_p3(base, arm, cal, n_train=len(C.load_split(base, "train")), seed=seed)
    fp = C.train_fingerprint(tcfg)
    check_same_generator(model_config(base), run_model_config(run), f"model {spec}")
    state, wmeta = PE.checkpoint_weights(run, r, tag, fp)
    d = run / "checkpoints" / T.ckpt_name(r)
    lc = tcfg["train"]["lora"]
    w = C.read_json(d / "WEIGHTS.json") or {}
    ranks = {int(v.shape[0]) for k, v in state.items() if "lora_A" in k}
    if ranks != {int(lc["r"])} or w.get("lora_scale") is None or \
            abs(float(w["lora_scale"]) - int(lc["alpha"]) / int(lc["r"])) > 1e-12:
        raise RuntimeError(f"model {spec}: LoRA rank / scaling differ from the trained r / alpha")
    out = {"spec": spec, "kind": "sftp3", "generator": pr["generator"], "method": "diffusion_nft", "round": r, "final": F,
           "dir": C.rel(cfg, d),
           "state_sha256": wmeta["sha256"], "label": f"{C.rel(cfg, d)}/lora_{tag}.pt", "item": item, "arm": arm,
           "seed": seed, "pick": pick, "gates": fin["gates"]}
    if policy is not None:
        mine = policy.capture()
        if set(state) != set(mine) or any(tuple(state[k].shape) != tuple(mine[k].shape) for k in mine):
            raise RuntimeError(f"model {spec}: checkpoint LoRA layout differs from the policy")
        bad = TV.policy_config_problems(policy, tcfg)
        if bad:
            raise RuntimeError(f"model {spec}: the policy does not match the arm's training config: {bad}")
        rec = w.get(f"lora_{tag}_state_sha256")
        if rec and policy.lora_sha256(state) != rec:
            raise RuntimeError(f"model {spec}: lora_{tag}.pt tensors differ from the WEIGHTS.json state record")
        out["state"] = state
    return out


# ---------------------------------------------------------------------------------------------------- misc (pure)
def match_one(names, pattern: str) -> str | None:
    """The single record name matching a shell pattern (None if none / several)."""
    hits = [n for n in names if fnmatch.fnmatchcase(n, pattern)]
    return hits[0] if len(hits) == 1 else None


def finite(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None

