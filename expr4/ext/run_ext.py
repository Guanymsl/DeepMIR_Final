"""Expr4 extension runner (ext/docs/INTERFACE_EXT.md).

    python3 ext/run_ext.py --exp <ID> [--root $EXPR4_ROOT] [--mock-rm] [--limit-prompts N] [--limit-rounds N]

Reads ext/experiments/<ID>.yaml (id, type, fields), merges it with common.load_config() as cfg["ext"] (cfg["ext_run"]
holds the run flags; both are top-level dicts, so the formal train fingerprint is unchanged), writes
$EXPR4_ROOT/ext/<ID>/resolved_config.yaml + its sha256 and calls HANDLERS[type].run(cfg, exp, out, log).

STATUS.json ($EXPR4_ROOT/ext/<ID>/STATUS.json) is ALWAYS rewritten before the process exits (also on errors, SIGTERM
and the idempotent path), atomically (common.write_status). PASS needs counts == expected and no failed check.
Idempotent path: a previous PASS with the same resolved-config sha256 and code sha256 is re-verified (every recorded
output file and every wav of a recorded manifest against its sha256); if all agree, STATUS.json is rewritten with
a fresh `ended` and nothing is recomputed, otherwise the handler runs again (handlers are restartable and reuse every
verified clip / score).

Handlers (run(cfg, exp, out, log) -> dict, see ext/__init__.py): devset (X00), gen_eval (X01-X04), m3_probe (X05),
bon_pool (X06), m3_uncert (X07), smoke (XS_smoke); train_variant and grad_bank belong to the trainer and are imported
lazily (ext.train_variant.run, ext.gradbank.run). nft_checkpoint_step / ddpo_checkpoint_step: the B3 one-step
checkpoint diagnostics (ext/nft_checkpoint_step.py, ext/ddpo_checkpoint_step.py). v1_smoke (P2_V1_smoke_*): ext.v1_smoke.run.
refdev_unified / b3_linearity_replay (wave 25s numerics audit): ext/num_refdev_unified.py, ext/num_b3_linearity.py. A gen_eval YAML may set
`backend: acestep_v1` (cfg["train"] -> algorithms/policy_v1.v1_train_section before anything else; PHASE2_V1_IMPL.md).
reg_ckpt_diag (PHASE2X_REG_PREREG.md): ext/reg_ckpt_diag.py. A train_variant experiment with an overrides.reference_term
(also inside `variants`) adds ext/reg_match.py to its code_sha256 (optional_code), a gen_eval experiment with
p3:<ID>:<pick> models adds P3_GEN_CODE (the Phase 3 checkpoint loader); every other experiment keeps the file list
CODE_FILES + TRAINER_CODE[type].
Wave 27a: a p3_test YAML may also set `backend: acestep_v1` (V1C, phase3/docs/V1C_PREREG.md); a gen_eval experiment with
p3e:<ID>:<pick> models (the P3E u100 / u200 EMA / raw LoRA, ext/gen.resolve_p3e) adds P3E_GEN_CODE; a gen_eval check
`sha_vs` {item, model, prompts} records (informational) whether this run's clips of those prompts have the same wav
sha256 as the clips of another item.
Wave 27b (phase3/docs/V1E_PREREG.md): v1e_calibration (V1E_CAL; top-level `backend: acestep_v1`) and v1e_train
(V1E_smoke, V1E_nft_mean_*): ext/v1e.py; figs_report (FIGS_*: read-only figures of finished statistics): ext/figs27b.py.
Wave 28 (phase3/docs/SFT_PREREG.md): a top-level `generator: acestep_v15_sft` (types sft.GENERATOR_TYPES) swaps the DiT
folder + pinned weights sha256 into cfg.train.acestep before anything else (ext/sft.apply_generator; train fingerprint);
sft_calibration (SFT_CAL) / sft_p3_train (SFT_R0/R1/R2_*, SFT_SMK_p3): ext/sft.py; p3_test / gen_eval accept
sftp3:<ID>:<pick> (and p3_test p3e:<ID>:<pick>) specs; xgen_report (MATRIX_*: cross-generator statistics, figures and
local blind packs): ext/xgen.py. An experiment with `generator` adds ext/sft.py to its code_sha256. v1p3_train (V1_R0/R1_*,
V1_SMK_p3; top-level `backend: acestep_v1`): the same single-job P3E recipe on ACE-Step v1 (ext/sft.py profiles).
v1e_train also trains the 1.5 Base / SFT DiT with the MEANO reward (ext/v1e.py, SFT_PREREG F1 / F2).
`requires_pass: [<ID>, ...]` (any type): the job refuses to start (NonRetryableError, nothing computed) unless every
listed item's STATUS.json is a real PASS (not --mock-rm / --limit-*); used with controller after_ended chains so a
failed prerequisite ends its dependants quickly instead of stopping the chain.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import itertools
import os
import shutil
import signal
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ext  # noqa: E402,F401  (puts expr4/ on sys.path)
import common as C  # noqa: E402
from ext import check, is_limited, limit_rows, result  # noqa: E402

EXT = Path(__file__).resolve().parent
EXPERIMENTS = EXT / "experiments"
HANDLERS = {
    "collect": "ext.collect:run",
    "devset": "ext.devset:run",
    "gen_eval": "ext.run_ext:gen_eval",
    "m3_probe": "ext.probe:run",
    "matched_filter_probe": "ext.matched_filter_probe:run",
    "bon_pool": "ext.bon:run",
    "m3_uncert": "ext.uncert:run",
    "train_variant": "ext.train_variant:run",
    "grad_bank": "ext.gradbank:run",
    "nft_checkpoint_step": "ext.nft_checkpoint_step:run",
    "ddpo_checkpoint_step": "ext.ddpo_checkpoint_step:run",
    "smoke": "ext.run_ext:smoke",
    "v1_smoke": "ext.v1_smoke:run",
    "refdev_unified": "ext.num_refdev_unified:run",              # wave 25s A (PHASE2_W25S_NUMERICS_PREREG.md)
    "b3_linearity_replay": "ext.num_b3_linearity:run",           # wave 25s B
    "p3_calibration": "ext.p3_calib:run_calibration",            # Phase 3 (phase3/docs/IMPLEMENTATION_P3.md)
    "p3_val_refs": "ext.p3_calib:run_val_refs",
    "p3_train": "ext.p3_train:run",
    "p3_ckpt_eval": "ext.p3_eval:run_ckpt_eval",
    "p3_test": "ext.p3_eval:run_test",
    "p3_test_stats": "ext.p3_eval:run_test_stats",
    "reg_ckpt_diag": "ext.reg_ckpt_diag:run",                    # PHASE2X_REG_PREREG.md (matched regularization)
    "rubric_variant": "ext.rubric_variant:run",                  # Rubric port (ext/docs/PHASE2X_RUBRIC_IMPL.md)
    "rubric_base_evd": "ext.rubric_variant:run_base_evd",
    "rubric_pilot_gate": "ext.rubric_gate:run",
    "p3e_train": "ext.p3e:run_train",                            # Phase 3 Extension (phase3/docs/P3E_PREREG.md)
    "p3e_fork": "ext.p3e:run_fork",
    "p3e_gate": "ext.p3e:run_gate",
    "p3e_ckpt_eval": "ext.p3e:run_ckpt_eval",
    "p3e_test": "ext.p3e:run_test",
    "p3e_test_stats": "ext.p3e:run_test_stats",
    "p3e_matched": "ext.p3e_matched:run",
    "v1e_calibration": "ext.v1e:run_calibration",                # wave 27b V1E (phase3/docs/V1E_PREREG.md)
    "v1e_train": "ext.v1e:run_train",
    "figs_report": "ext.figs27b:run",                            # wave 27b: read-only figures of finished statistics
    "sft_calibration": "ext.sft:run_calibration",                # wave 28 SFT (phase3/docs/SFT_PREREG.md)
    "sft_p3_train": "ext.sft:run_train",
    "v1p3_train": "ext.sft:run_train",                           # wave 28 F3 / F4: the same recipe on ACE-Step v1
    "xgen_report": "ext.xgen:run",                               # wave 28: cross-generator statistics / figures
    "w29_base_features": "ext.w29:run_base_features",            # wave 29 method pilots (phase3/docs/W29_PILOT_PREREG.md)
    "w29_gate": "ext.w29:run_gate",
    "w29_probe": "ext.w29:run_probe",
    "w33_checks": "ext.w33:run_checks",                          # wave 33 noise-level gating (phase3/docs/W33_MECHANISM_PREREG.md)
    "w33_eval": "ext.w33:run_eval",
    "w33_map": "ext.w33:run_map",
    "w33_e1_gate": "ext.w33:run_e1_gate",
    "w33_g1b": "ext.g1b:run",                                 # wave 33d branching audit (untrained Base, ext/docs/g1b)
    "p3e_pc_train": "ext.p3e_pc:run_train",                      # wave 33 E3: Audiobox PC as the only reward
    "p3e_pc_fork": "ext.p3e_pc:run_fork",
    "p3e_pc_ckpt_eval": "ext.p3e_pc:run_ckpt_eval",
    "rd1_first_check": "ext.rd1_gate:run",                       # RD1: between its first training and the others
}
CODE_FILES = ["ext/__init__.py", "ext/run_ext.py", "ext/gen.py", "ext/score.py", "ext/devset.py", "ext/probe.py",
              "ext/bon.py", "ext/uncert.py", "common.py", "eval.py", "eval_common.py", "inference.py", "reward.py",
              "train.py", "dataset.py", "algorithms/policy.py", "algorithms/policy_v1.py",
              "algorithms/v1_config.py"]
TRAINER_CODE = {"train_variant": ["ext/train_variant.py"], "grad_bank": ["ext/gradbank.py"],
                "nft_checkpoint_step": ["ext/nft_checkpoint_step.py", "ext/train_variant.py", "algorithms/diffusion_nft.py"],
                "ddpo_checkpoint_step": ["ext/ddpo_checkpoint_step.py", "ext/nft_checkpoint_step.py", "ext/train_variant.py",
                                         "algorithms/ddpo.py", "algorithms/diffusion_nft.py"],
                "matched_filter_probe": ["ext/matched_filter_probe.py", "ext/phase2_reward_audit.py"],
                "collect": ["ext/collect.py"],
                "v1_smoke": ["ext/v1_smoke.py", "ext/train_variant.py", "algorithms/diffusion_nft.py"],
                "refdev_unified": ["ext/num_refdev_unified.py", "ext/ddpo_checkpoint_step.py", "ext/nft_checkpoint_step.py",
                                   "ext/train_variant.py", "algorithms/diffusion_nft.py"],
                "b3_linearity_replay": ["ext/num_b3_linearity.py", "ext/ddpo_checkpoint_step.py",
                                        "ext/nft_checkpoint_step.py", "ext/train_variant.py", "algorithms/ddpo.py",
                                        "algorithms/diffusion_nft.py"]}
_P3_COMMON = ["ext/p3_math.py", "ext/p3_reward.py", "ext/p3_metrics.py", "ext/estimators.py", "ext/train_variant.py",
              "ext/num_refdev_unified.py"]
TRAINER_CODE.update({"p3_calibration": ["ext/p3_calib.py"] + _P3_COMMON,
                     "p3_val_refs": ["ext/p3_calib.py"] + _P3_COMMON,
                     "p3_train": ["ext/p3_train.py", "algorithms/diffusion_nft.py"] + _P3_COMMON,
                     "p3_ckpt_eval": ["ext/p3_eval.py", "ext/p3_train.py"] + _P3_COMMON,
                     "p3_test": ["ext/p3_eval.py", "ext/p3_train.py"] + _P3_COMMON,
                     "p3_test_stats": ["ext/p3_eval.py", "ext/p3_train.py"] + _P3_COMMON})
TRAINER_CODE["reg_ckpt_diag"] = ["ext/reg_ckpt_diag.py", "ext/reg_match.py", "ext/ddpo_checkpoint_step.py",
                                 "ext/nft_checkpoint_step.py", "ext/train_variant.py", "algorithms/ddpo.py",
                                 "algorithms/diffusion_nft.py"]
OPTIONAL_TRAINER_CODE = {"reference_term": ["ext/reg_match.py"],     # train_variant override -> extra code file(s)
                         "spectral_constraint": ["ext/w29.py"],         # wave 29 (a key only wave-29 items use)
                         "reward_shuffle": ["ext/reward_shuffle.py"],   # shuffled-reward control (its own key)
                         "reward_sign": ["ext/reward_sign.py"],         # reversed reward (its own key)
                         "band_reward": ["ext/rd1.py", "ext/band_reward.py"],     # RD1 (its own key)
                         "reward_head": ["ext/reward_head.py", "ext/reward_head_server/m3_score_server.py"]}   # wave 33b
_RUBRIC = ["ext/rubric_variant.py", "algorithms/policy_rubric.py", "ext/train_variant.py", "ext/estimators.py",
           "ext/sampling.py", "algorithms/diffusion_nft.py"]
TRAINER_CODE.update({"rubric_variant": _RUBRIC, "rubric_base_evd": _RUBRIC,
                     "rubric_pilot_gate": ["ext/rubric_gate.py", "ext/phase2_quality_gate.py"] + _RUBRIC})
_P3E = ["ext/p3e.py", "ext/p3_eval.py", "ext/p3_train.py"] + _P3_COMMON      # P3E code is recorded only for P3E item types
TRAINER_CODE.update({"p3e_train": _P3E + ["algorithms/diffusion_nft.py"], "p3e_fork": _P3E,
                     "p3e_gate": ["ext/p3e.py"], "p3e_ckpt_eval": _P3E, "p3e_test": _P3E,
                     "p3e_test_stats": _P3E, "p3e_matched": ["ext/p3e_matched.py", "ext/p3_math.py"]})
# gen_eval with a Phase 3 model spec p3:<ID>:<pick> (ext/gen.resolve_p3, P3D_EVD_*): the Phase 3 loader code it runs,
# the same file list as the p3_test items (optional_code; every other gen_eval item keeps CODE_FILES alone)
P3_GEN_CODE = ["ext/p3_eval.py", "ext/p3_train.py"] + _P3_COMMON
# wave 27a: gen_eval with a P3E model spec p3e:<ID>:<pick> (ext/gen.resolve_p3e, P3EL_*): the P3E loader code it runs
P3E_GEN_CODE = ["ext/p3e.py"] + P3_GEN_CODE
# wave 27b: V1E (ext/v1e.py; the calibration runs the p3_calib / p3_eval code, training the train_variant code + reward)
TRAINER_CODE.update({"v1e_calibration": ["ext/v1e.py", "ext/p3_calib.py", "ext/p3_eval.py", "ext/p3_train.py"] + _P3_COMMON,
                     "v1e_train": ["ext/v1e.py", "algorithms/diffusion_nft.py"] + _P3_COMMON,
                     "figs_report": ["ext/figs27b.py"]})
# wave 28: SFT (the P3E recipe code + ext/sft.py; xgen reads finished records only)
TRAINER_CODE.update({"sft_calibration": ["ext/sft.py", "ext/v1e.py", "ext/p3_calib.py", "ext/p3_eval.py",
                                         "ext/p3_train.py"] + _P3_COMMON,
                     "sft_p3_train": ["ext/sft.py"] + _P3E + ["ext/v1e.py", "algorithms/diffusion_nft.py"],
                     "v1p3_train": ["ext/sft.py"] + _P3E + ["ext/v1e.py", "algorithms/diffusion_nft.py"],
                     "xgen_report": ["ext/xgen.py", "ext/figs27b.py", "ext/p3_eval.py", "ext/p3_metrics.py",
                                     "ext/p3_math.py"]})
SFT_CODE = ["ext/sft.py"] + P3E_GEN_CODE + ["ext/v1e.py"]          # generator override / sftp3 / p3e loaders
# wave 29: the method-pilot items (the trainings are train_variant + OPTIONAL_TRAINER_CODE["spectral_constraint"])
_W29_FEAT = ["cpu_analysis/features.py", "cpu_analysis/bs1770.py"]
TRAINER_CODE.update({"w29_base_features": ["ext/w29.py", "ext/train_variant.py"],
                     "w29_gate": ["ext/w29.py", "ext/w29_muq.py", "ext/p3_reward.py", "ext/p3_math.py"] + _W29_FEAT,
                     "w29_probe": ["ext/w29.py", "ext/p3_metrics.py", "ext/train_variant.py",
                                   "ext/num_refdev_unified.py", "algorithms/diffusion_nft.py"]})
# wave 33: the gating items (compositions of gen.py / score.py; no existing item type imports these files)
TRAINER_CODE.update({t: ["ext/w33.py", "ext/lora_gate.py"] for t in ("w33_checks", "w33_eval", "w33_map", "w33_e1_gate")})
TRAINER_CODE["w33_g1b"] = ["ext/g1b.py", "ext/w33.py", "ext/lora_gate.py"]      # w33.py: the atomic file writer only
TRAINER_CODE.update({"p3e_pc_train": ["ext/p3e_pc.py"] + _P3E + ["algorithms/diffusion_nft.py"],
                     "p3e_pc_fork": ["ext/p3e_pc.py"] + _P3E, "p3e_pc_ckpt_eval": ["ext/p3e_pc.py"] + _P3E})
TRAINER_CODE["rd1_first_check"] = ["ext/rd1_gate.py"]
BACKEND_TYPES = ("gen_eval", "p3_test", "v1e_calibration", "v1p3_train")  # types that accept a top-level `backend:`
#    (train_variant: overrides.backend); p3_test since wave 27a (V1C), v1e_calibration since 27b, v1p3_train since 28
REQUIRES_KEY = "requires_pass"                     # wave 28: see the module docstring (run_experiment, check_requires)


def handler(kind: str):
    if kind not in HANDLERS:
        raise ValueError(f"unknown experiment type {kind!r}; known: {sorted(HANDLERS)}")
    mod, fn = HANDLERS[kind].split(":")
    return getattr(importlib.import_module(mod), fn)


def load_experiment(exp_id: str) -> dict:
    import yaml
    p = EXPERIMENTS / f"{exp_id}.yaml"
    if not p.is_file():
        raise FileNotFoundError(f"no experiment config ext/experiments/{exp_id}.yaml")
    exp = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    if exp.get("id") != exp_id:
        raise ValueError(f"{p.name}: id {exp.get('id')!r} != {exp_id!r}")
    if exp.get("type") not in HANDLERS:
        raise ValueError(f"{p.name}: type {exp.get('type')!r} not in {sorted(HANDLERS)}")
    return exp


def p3_gen_models(exp: dict | None) -> list[str]:
    """The p3:<ID>:<pick> model specs of a gen_eval experiment's grid ([] for every other experiment)."""
    if not exp or exp.get("type") != "gen_eval":
        return []
    return [m for g in exp.get("grid") or [] for m in g.get("models") or [] if str(m).startswith("p3:")]


def p3e_gen_models(exp: dict | None) -> list[str]:
    """The p3e:<ID>:<pick> model specs of a gen_eval experiment's grid (wave 27a; [] for every other experiment)."""
    if not exp or exp.get("type") != "gen_eval":
        return []
    return [m for g in exp.get("grid") or [] for m in g.get("models") or [] if str(m).startswith("p3e:")]


def optional_code(exp: dict | None) -> list[str]:
    """Extra code files of a train_variant experiment whose overrides (or any variant's) use an opt-in module
    (OPTIONAL_TRAINER_CODE), of a gen_eval experiment with p3:<ID>:<pick> models (P3_GEN_CODE) or with
    p3e:<ID>:<pick> models (P3E_GEN_CODE, wave 27a); wave 28: plus SFT_CODE for any experiment with a top-level
    `generator`, a p3e: / sftp3: spec among its p3_test baselines or an sftp3: gen_eval model; [] otherwise."""
    base = _optional_code_pre28(exp)
    if not exp:
        return base
    sftp3_models = [m for g in exp.get("grid") or [] for m in g.get("models") or []
                    if str(m).startswith("sftp3:")] if exp.get("type") == "gen_eval" else []
    loaders = [v for v in (exp.get("baselines") or {}).values()
               if str(v).startswith(("sftp3:", "p3e:"))] if exp.get("type") == "p3_test" else []
    if exp.get("generator") or sftp3_models or loaders:
        return base + [f for f in SFT_CODE if f not in base]
    return base


def _optional_code_pre28(exp: dict | None) -> list[str]:
    if p3e_gen_models(exp):
        return list(P3E_GEN_CODE)
    if p3_gen_models(exp):
        return list(P3_GEN_CODE)
    if not exp or exp.get("type") != "train_variant":
        return []
    keys = set(exp.get("overrides") or {})
    for v in exp.get("variants") or []:
        keys |= set(v.get("overrides") or {})
    return [f for k in sorted(OPTIONAL_TRAINER_CODE) if k in keys for f in OPTIONAL_TRAINER_CODE[k]]


def code_sha256(kind: str | None = None, extra=()) -> str:
    here = EXT.parent
    files = CODE_FILES + TRAINER_CODE.get(kind or "", []) + [f for f in extra if f not in TRAINER_CODE.get(kind or "", [])]
    h = hashlib.sha256()
    for f in files:
        p = here / f
        h.update(f.encode() + b"\0" + (C.sha256_file(p).encode() if p.is_file() else b"missing") + b"\n")
    return h.hexdigest()


def resolve(exp_id: str, root=None, mock_rm=False, limit_prompts=None, limit_rounds=None) -> tuple[dict, dict]:
    exp = load_experiment(exp_id)
    cfg = C.load_config(root=root)
    if not cfg.get("root"):
        raise RuntimeError("data root unknown: pass --root or set $EXPR4_ROOT")
    if "generator" in exp:                     # wave 28: ACE-Step 1.5 SFT (ext/sft.py, SFT_PREREG.md)
        from ext import sft as SFT
        if exp["type"] not in SFT.GENERATOR_TYPES or "backend" in exp:
            raise ValueError(f"{exp_id}: top-level generator is accepted for {SFT.GENERATOR_TYPES} (not with backend)")
        if exp["type"] in ("train_variant", "v1e_train") and any("backend" in (v.get("overrides") or {}) for v in
                                                                [exp] + list(exp.get("variants") or [])):
            raise ValueError(f"{exp_id}: generator and overrides.backend exclude each other")
        SFT.apply_generator(cfg, exp["generator"])
    if "backend" in exp:                       # ACE-Step v1 generation / evaluation (PHASE2_V1_IMPL.md)
        if exp["type"] not in BACKEND_TYPES or exp["backend"] != "acestep_v1":
            raise ValueError(f"{exp_id}: top-level backend {exp['backend']!r} is only accepted as acestep_v1 for "
                             f"{BACKEND_TYPES} (training: overrides.backend)")
        from algorithms import v1_config as V1
        cfg["train"] = V1.v1_train_section(cfg["train"])
    cfg["ext"] = exp
    cfg["ext_run"] = {"mock_rm": bool(mock_rm), "limit_prompts": limit_prompts, "limit_rounds": limit_rounds,
                      "limited": limit_prompts is not None or limit_rounds is not None}
    return cfg, exp


def resolved_text(cfg: dict) -> str:
    import yaml
    body = yaml.safe_dump(C._public(cfg), sort_keys=True, allow_unicode=True)
    return (f"# resolved Expr4 extension config ({cfg['ext']['id']}); train fingerprint = {C.train_fingerprint(cfg)}\n"
            + body)


def write_resolved(cfg: dict, out: Path) -> tuple[str, bool]:
    """resolved_config.yaml (a different earlier copy is archived to status_history/) -> (sha256, changed)."""
    text = resolved_text(cfg)
    p = out / "resolved_config.yaml"
    changed = False
    if p.is_file() and p.read_text(encoding="utf-8") != text:
        dst = out / "status_history" / f"resolved_config_{time.strftime('%Y%m%dT%H%M%S')}.yaml"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, dst)
        changed = True
    C.atomic_write_text(p, text)
    return C.sha256_text(text), changed


# ---------------------------------------------------------------------------------------------------- verification
def output_record(cfg: dict, paths) -> dict:
    """{root-relative path: sha256} of the result files a handler reports."""
    rec = {}
    for p in paths or []:
        p = Path(p)
        if p.is_file():
            rec[C.rel(cfg, p)] = C.sha256_file(p)
    return rec


def verify_outputs(cfg: dict, prev: dict) -> tuple[bool, list[str], int]:
    """Re-verify a previous PASS: every recorded output and every wav listed in a recorded manifest."""
    problems, n = [], 0
    outs = prev.get("outputs") or {}
    if not outs:
        return False, ["no recorded outputs"], 0
    for rel, sha in outs.items():
        p = C.root(cfg) / rel
        n += 1
        if not p.is_file() or C.sha256_file(p) != sha:
            problems.append(rel)
            continue
        if p.name.endswith("manifest.csv"):
            for r in C.read_csv(p):
                if not r.get("path"):
                    continue
                n += 1
                q = C.root(cfg) / r["path"]
                if not q.is_file() or C.sha256_file(q) != r.get("sha256"):
                    problems.append(r["path"])
                    if len(problems) > 20:
                        return False, problems, n
    return not problems, problems, n


# ---------------------------------------------------------------------------------------------------- main
def check_requires(root, exp: dict) -> None:
    """requires_pass: every listed item has a real PASS STATUS.json (else NonRetryableError before any work)."""
    from algorithms import NonRetryableError
    req = exp.get(REQUIRES_KEY)
    if req is None:
        return
    if not isinstance(req, list) or not req or not all(isinstance(x, str) and x and "/" not in x for x in req):
        raise ValueError(f"{exp.get('id')}: {REQUIRES_KEY} must be a non-empty list of experiment ids")
    bad = []
    for x in req:
        st = C.read_json(Path(root) / "ext" / x / "STATUS.json", {}) or {}
        if st.get("state") != "PASS" or st.get("mock_rm") or st.get("limited"):
            bad.append(f"{x}: {st.get('state')!r}" + (" (plumbing run)" if st.get("mock_rm") or st.get("limited") else ""))
    if bad:
        raise NonRetryableError(f"{exp.get('id')}: prerequisite(s) not a real PASS: {'; '.join(bad)} "
                                f"({REQUIRES_KEY}; nothing was computed)")


def _peaks(mon) -> dict:
    tp = C.torch_peaks(reset=False)
    pk = mon.stop() if mon else {}
    vals = [v for v in (tp.get("peak_vram_gb"), pk.get("gpu_used_gb") or None) if v]
    return {"peak_vram_gb": max(vals) if vals else None, "peak_vram_torch_gb": tp.get("peak_vram_gb"),
            "peak_gpu_used_gb": pk.get("gpu_used_gb") or None, "peak_rss_gb": pk.get("rss_gb") or C.rss_gb()}


def run_experiment(exp_id: str, root=None, mock_rm=False, limit_prompts=None, limit_rounds=None, force=False) -> dict:
    started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    t0 = time.time()
    root = root or os.environ.get("EXPR4_ROOT")
    if not root:
        raise SystemExit("data root unknown: pass --root or set $EXPR4_ROOT")
    out = Path(root).resolve() / "ext" / exp_id
    out.mkdir(parents=True, exist_ok=True)
    limited = limit_prompts is not None or limit_rounds is not None
    base = {"experiment": exp_id, "type": None, "started": started, "mock_rm": bool(mock_rm), "limited": limited,
            "limit_prompts": limit_prompts, "limit_rounds": limit_rounds, "failed": [], "counts": {}, "expected": {},
            "notes": [], "resolved_config_sha256": None, "code_sha256": None, "gpu": None}
    stage = f"ext:{exp_id}"
    log = C.Log(out / "run_ext.log")
    mon = None
    old_term = None
    state, extra = "FAIL", {}
    try:
        import train as T
        if hasattr(signal, "SIGTERM"):
            old_term = signal.signal(signal.SIGTERM, T._sigterm)
        cfg, exp = resolve(exp_id, root, mock_rm, limit_prompts, limit_rounds)
        base["type"] = exp["type"]
        sha, changed = write_resolved(cfg, out)
        base["resolved_config_sha256"] = sha
        base["code_sha256"] = code_sha256(exp["type"], optional_code(exp))
        base["gpu"] = C.gpu_name()
        if changed:
            base["notes"].append("resolved config differs from the previous run (old copy in status_history/)")
        prev = C.read_json(out / "STATUS.json", {}) or {}
        if (not force and exp["type"] != "collect" and prev.get("state") == "PASS" and prev.get("resolved_config_sha256") == sha
                and prev.get("code_sha256") == base["code_sha256"]):
            ok, problems, n = verify_outputs(cfg, prev)
            if ok:
                log(f"{exp_id}: previous PASS verified ({n} files); nothing recomputed")
                keep = {k: prev.get(k) for k in ("counts", "expected", "failed", "outputs", "result", "gpu",
                                                 "peak_vram_gb", "peak_rss_gb")}
                state = "PASS"
                extra = {**keep, "notes": list(prev.get("notes") or []) + [f"idempotent: previous PASS re-verified "
                                                                           f"({n} files, sha256)"],
                         "idempotent": True, "verified_files": n, "previous_started": prev.get("started")}
                return C.write_status(out, state, stage, **{**base, **extra, "ended": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                                                            "elapsed_s": round(time.time() - t0, 2)})
            log(f"{exp_id}: previous PASS does not verify ({problems[:3]}); running again")
            base["notes"].append(f"previous PASS did not verify ({len(problems)} problems); rerun")
        C.archive_status(out)
        C.write_status(out, "RUNNING", stage, **base)
        check_requires(root, exp)                      # wave 28: before any GPU / scorer work
        mon = C.ResourceMonitor(every=2.0, gpu_every=15.0).start()
        C.torch_peaks(reset=True)
        fn = handler(exp["type"])
        log(f"{exp_id}: {exp['type']} (mock_rm={mock_rm}, limited={limited})")
        res = fn(cfg, {k: v for k, v in exp.items() if k != REQUIRES_KEY}, out, log) or {}
        counts, expected = dict(res.get("counts") or {}), dict(res.get("expected") or {})
        failed = list(res.get("failed") or [])
        if counts != expected:
            failed.append("counts_differ_from_expected")
        state = "PASS" if not failed else "FAIL"
        extra = {"counts": counts, "expected": expected, "failed": failed,
                 "notes": base["notes"] + list(res.get("notes") or []),
                 "outputs": output_record(cfg, res.get("outputs")), "result": res.get("extra") or {}}
        if limited:
            extra["notes"].append("limited run (--limit-*): not a result of the pre-registered design")
        if mock_rm:
            extra["notes"].append("mock reward (--mock-rm): SYNTHETIC M3, plumbing only")
        status = C.write_status(out, state, stage, **{**base, **extra, **_peaks(mon),
                                                      "ended": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                                                      "elapsed_s": round(time.time() - t0, 2)})
        log(f"{exp_id}: {state} counts={status.get('counts')} failed={status.get('failed')}")
        return status
    except BaseException as e:  # noqa: BLE001 - every exit writes STATUS.json
        state = "FAIL"
        rec = C.fail_record(e)
        reason = "interrupted" if isinstance(e, KeyboardInterrupt) else "error"
        extra = {**rec, "reason": reason, "failed": (base["failed"] or []) + [reason]}
        try:
            log(f"{exp_id}: FAIL ({reason}) {rec['error']}")
        except Exception:  # noqa: BLE001
            pass
        status = C.write_status(out, state, stage, **{**base, **extra, **_peaks(mon),
                                                      "ended": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                                                      "elapsed_s": round(time.time() - t0, 2)})
        if isinstance(e, (KeyboardInterrupt, SystemExit)):
            raise
        return status
    finally:
        if old_term is not None:
            signal.signal(signal.SIGTERM, old_term)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Expr4 extension experiments (ext/docs/INTERFACE_EXT.md)")
    ap.add_argument("--exp", required=True)
    ap.add_argument("--root")
    ap.add_argument("--mock-rm", action="store_true")
    ap.add_argument("--limit-prompts", type=int)
    ap.add_argument("--limit-rounds", type=int)
    ap.add_argument("--force", action="store_true", help="skip the idempotent shortcut (outputs are still reused)")
    a = ap.parse_args(argv)
    try:
        st = run_experiment(a.exp, a.root, a.mock_rm, a.limit_prompts, a.limit_rounds, a.force)
    except KeyboardInterrupt:
        return 130
    return 0 if st.get("state") == "PASS" else 1


# ---------------------------------------------------------------------------------------------------- gen_eval
def grid_items(exp: dict, dev: list[dict], cfg: dict) -> list[dict]:
    items = []
    for g in exp["grid"]:
        rows = limit_rows(cfg, dev, g.get("prompts"))
        for m, c, s, r, k in itertools.product(g["models"], g["cfg_scale"], g["steps"], rows, g["k"]):
            items.append({"model": m, "prompt_id": r["sample_id"], "caption": r["gen_prompt"], "k": int(k),
                          "cfg_scale": float(c), "steps": int(s), "block": g.get("block", "main")})
    return items


def design_count(exp: dict, n_dev: int) -> int:
    n = 0
    for g in exp["grid"]:
        p = min(int(g["prompts"]), n_dev) if g.get("prompts") else n_dev
        n += len(g["models"]) * len(g["cfg_scale"]) * len(g["steps"]) * len(g["k"]) * p
    return n


def _wave(cfg, rel):
    from ext.score import load_wave
    return load_wave(C.root(cfg) / rel)[0]


def _other_group(cfg: dict, spec: str, here_per: list, here_feats, group_by) -> tuple[list, dict | None]:
    """Rows (and features) of a group "key" of this experiment or "<EXP>:key" of another one."""
    from ext import score as S
    if ":" in spec.split("|")[0]:
        eid, key = spec.split(":", 1)
        d = C.path(cfg, "ext", eid)
        if not (d / "per_clip.csv").is_file():
            return [], None
        per = C.read_csv(d / "per_clip.csv")
        feats = S.load_features(d) if (d / "_features.npz").is_file() else None
    else:
        key, per, feats = spec, here_per, here_feats
    return [r for r in per if S.group_key(r, group_by) == key], feats


def compare_groups(cfg, spec_a: str, spec_b: str, per, feats, refs, group_by, bs) -> dict:
    """paired(a, b) per metric + FAD(a) - FAD(b) on shared prompts; groups may come from other experiments."""
    from ext import score as S
    a, fa = _other_group(cfg, spec_a, per, feats, group_by)
    b, fb = _other_group(cfg, spec_b, per, feats, group_by)
    out = {"a": spec_a, "b": spec_b, "n_a": len(a), "n_b": len(b), "metrics": {}}
    if not a or not b:
        out["note"] = "a group is not available (yet); comparison skipped"
        return out
    for m in ("m3", "clap", "kl_passt", "centroid_hz", "rolloff85_hz", "hf_ratio", "bw30_hz", "rms", "gen_seconds"):
        out["metrics"][m] = S.paired(a, b, m, n_boot=int(bs["n"]), seed=int(bs["seed"]))
    if fa is not None and fb is not None and refs is not None:
        ia = {k: i for i, k in enumerate(fa["keys"].tolist())}
        ib = {k: i for i, k in enumerate(fb["keys"].tolist())}
        try:
            out["fad"] = S.fad_paired(fa["vggish"][[ia[S.clip_key(r)] for r in a]], [r["prompt_id"] for r in a],
                                      fb["vggish"][[ib[S.clip_key(r)] for r in b]], [r["prompt_id"] for r in b], refs, bs)
        except KeyError as e:
            out["fad"] = {"note": f"features missing for {e}"}
    if fa is not None and fb is not None and "clap_audio" in fa and "clap_audio" in fb:
        import numpy as np
        ia = {k: i for i, k in enumerate(fa["keys"].tolist())}
        ib = {k: i for i, k in enumerate(fb["keys"].tolist())}
        try:
            da = S.diversity_by_prompt(fa["clap_audio"][[ia[S.clip_key(r)] for r in a]], [r["prompt_id"] for r in a])
            db = S.diversity_by_prompt(fb["clap_audio"][[ib[S.clip_key(r)] for r in b]], [r["prompt_id"] for r in b])
        except KeyError:
            da = db = {}
        shared = [p for p in da if p in db]
        if shared:
            d = np.array([da[p] - db[p] for p in shared])
            out["diversity"] = {"mean_diff": float(d.mean()), "n_prompts": len(shared), "direction": "a - b",
                                "ci95": S.E().boot_mean_ci(d, int(bs["n"]), int(bs["seed"])) if len(d) > 1 else None,
                                "a": float(np.mean([da[p] for p in shared])), "b": float(np.mean([db[p] for p in shared]))}
    return out


def gen_eval(cfg: dict, exp: dict, out: Path, log, policy=None) -> dict:
    """Generate the experiment grid on D100 (gen_set), score it (score_set), run the named checks and comparisons."""
    import numpy as np
    from ext import devset as DV
    from ext import gen as G
    from ext import score as S
    out = Path(out)
    paths = exp.get("_dev_paths") or DV.dev_paths(cfg)
    dev = DV.load_dev(paths)
    n_dev = len(dev)
    items = grid_items(exp, dev, cfg)
    failed, notes = [], []
    if policy is None:
        policy = G._policy(cfg)
    man = G.gen_set(cfg, items, out, policy=policy, log=log)
    rows = G.manifest_rows(man, items)
    gpu = policy.gpu_name()
    ck = exp.get("checks") or {}
    checks = {"gpu": gpu}
    want_gpu = exp.get("gpu_contains")
    if want_gpu:
        check(failed, "gpu_type", want_gpu.lower() in str(gpu).lower())
    if ck.get("dit_calls", True):
        bad = [r for r in rows if not G.dit_ok(r)]
        checks["dit_calls"] = {"clips": len(rows), "bad": len(bad), "examples": [
            {k: r[k] for k in ("model", "cfg_scale", "steps", "dit_calls", "dit_rows", "uncond_null")} for r in bad[:3]]}
        check(failed, "dit_calls", not bad)
    cd = ck.get("cfg_differs")
    if cd:
        res = []
        for m in sorted({r["model"] for r in rows}):
            for a, b in cd["pairs"]:
                for s in sorted({int(r["steps"]) for r in rows}):
                    ra = [r for r in rows if r["model"] == m and G.fmt_cfg(r["cfg_scale"]) == G.fmt_cfg(a)
                          and int(r["steps"]) == s and int(r["k"]) == 0]
                    rb = {r["prompt_id"]: r for r in rows if r["model"] == m and G.fmt_cfg(r["cfg_scale"]) == G.fmt_cfg(b)
                          and int(r["steps"]) == s and int(r["k"]) == 0}
                    for r in ra[: int(cd.get("prompts", 1))]:
                        if r["prompt_id"] in rb:
                            d = float(np.abs(_wave(cfg, r["path"]) - _wave(cfg, rb[r["prompt_id"]]["path"])).max())
                            res.append({"model": m, "a": a, "b": b, "steps": s, "prompt": r["prompt_id"],
                                        "max_abs_diff": d})
        checks["cfg_differs"] = res
        check(failed, "cfg_output_differs", bool(res) and all(x["max_abs_diff"] > 0 for x in res))
    fi = ck.get("formal_identity")
    if fi:
        res = []
        for spec in fi:
            r = next((r for r in rows if r["model"] == spec and G.fmt_cfg(r["cfg_scale"]) == "1"
                      and int(r["steps"]) == 50 and int(r["k"]) == 0), None)
            if r is None:
                res.append({"model": spec, "note": "no CFG-1 50-step clip in this grid"})
                continue
            cap = next(x["gen_prompt"] for x in dev if x["sample_id"] == r["prompt_id"])
            res.append(G.formal_identity(cfg, policy, spec, cap, int(r["seed"]), C.root(cfg) / r["path"]))
        checks["formal_identity"] = res
        check(failed, "formal_identity", bool(res) and all(x.get("identical") for x in res))
    xg = ck.get("cross_gpu")
    if xg:
        other = C.path(cfg, "ext", xg, "manifest.csv")
        info = {"against": xg, "compared": 0, "identical": 0, "max_abs_diff": None, "gpus": None}
        if other.is_file():
            orows = {(r["model"], r["prompt_id"], r["k"], G.fmt_cfg(r["cfg_scale"]), r["steps"]): r
                     for r in C.read_csv(other)}
            diffs, gpus = [], set()
            for r in rows:
                o = orows.get((r["model"], r["prompt_id"], r["k"], G.fmt_cfg(r["cfg_scale"]), r["steps"]))
                if o and (C.root(cfg) / o["path"]).is_file():
                    d = float(np.abs(_wave(cfg, r["path"]) - _wave(cfg, o["path"])).max())
                    diffs.append(d)
                    gpus.add(o.get("gpu"))
            if diffs:
                info.update(compared=len(diffs), identical=int(sum(d == 0 for d in diffs)), max_abs_diff=max(diffs),
                            median_abs_diff=float(np.median(diffs)), gpus=[gpu] + sorted(map(str, gpus)))
        else:
            info["note"] = f"{xg} clips not available; informational check skipped"
        checks["cross_gpu"] = info                     # informational, never a gate
    sv = ck.get("sha_vs")
    if sv:                                             # wave 27a: same wav bytes as another item's clips? (informational)
        checks["sha_vs"] = sha_vs(cfg, rows, sv)
    C.write_json(out / "checks.json", checks)
    sc = exp.get("score") or {}
    group_by = tuple(sc.get("group_by", ("block", "model", "cfg_scale", "steps")))
    metrics = tuple(sc.get("metrics", ("m3", "clap", "kl", "fad", "spectral")))
    refs = DV.ensure_refs(cfg, paths, dev, m3=False, log=log) if ({"kl", "fad"} & set(metrics)) else None
    S.score_set(cfg, man, out, refs=refs, metrics=metrics, embeddings=bool(sc.get("embeddings", False)),
                group_by=group_by, prompts=DV.prompts_of(dev), log=log)
    per = [r for r in C.read_csv(out / "per_clip.csv")]
    feats = S.load_features(out) if (out / "_features.npz").is_file() else None
    bs = S.boot_cfg(cfg)
    comps = [compare_groups(cfg, a, b, per, feats, refs, group_by, bs) for a, b in exp.get("compare", [])]
    C.write_json(out / "comparisons.json", comps)
    design = design_count(exp, n_dev)
    exp_n = (exp.get("expected") or {}).get("clips")
    if exp_n is not None and n_dev >= int(exp.get("dev_n", 100)) and not is_limited(cfg):
        check(failed, "design_matches_prereg", design == int(exp_n))
    elif n_dev < int(exp.get("dev_n", 100)):
        notes.append(f"dev shortfall: {n_dev} prompts; expected counts scaled to the realized dev set")
    expected = {"clips": len(items), "scored": len(items)}
    counts = {"clips": len(rows), "scored": len(per)}
    outputs = [man, out / "per_clip.csv", out / "set_metrics.json", out / "checks.json", out / "comparisons.json"]
    if sc.get("embeddings"):
        outputs.append(out / "embeddings.npz")
    return result(counts, expected, failed, notes, outputs, checks={k: v for k, v in checks.items()
                                                                     if k in ("gpu", "cross_gpu", "sha_vs")},
                  design_clips=design)


def sha_vs(cfg: dict, rows: list[dict], spec: dict) -> dict:
    """Wave 27a (informational, never a gate): for spec["prompts"], whether this run's CFG-1 50-step k0 clip of model
    spec["model"] has the same wav sha256 (recorded and on disk) as the clip of the same model / prompt / k / CFG / steps
    in ext/<spec["item"]>/manifest.csv."""
    from ext import gen as G
    other = C.path(cfg, "ext", spec["item"], "manifest.csv")
    info = {"against": spec["item"], "model": spec["model"], "prompts": {}, "compared": 0, "equal": 0}
    if not other.is_file():
        info["note"] = f"{spec['item']} manifest not available; nothing compared"
        return info
    key = lambda r: (r["model"], r["prompt_id"], str(r["k"]), G.fmt_cfg(r["cfg_scale"]), str(r["steps"]))  # noqa: E731
    orows = {key(r): r for r in C.read_csv(other)}
    mine = {key(r): r for r in rows}
    for pid in spec["prompts"]:
        k = (spec["model"], pid, "0", "1", "50")
        a, b = mine.get(k), orows.get(k)
        ent = {"this": (a or {}).get("sha256"), "other": (b or {}).get("sha256"), "other_gpu": (b or {}).get("gpu")}
        if a and b:
            pa, pb = C.root(cfg) / a["path"], C.root(cfg) / b["path"]
            on_disk = pa.is_file() and pb.is_file() and C.sha256_file(pa) == a["sha256"] and C.sha256_file(pb) == b["sha256"]
            ent.update(equal=bool(on_disk and a["sha256"] == b["sha256"]), verified_on_disk=bool(on_disk))
            info["compared"] += 1
            info["equal"] += int(ent["equal"])
        else:
            ent["note"] = "clip missing in this run" if not a else "clip missing in the other item"
        info["prompts"][pid] = ent
    return info


# ---------------------------------------------------------------------------------------------------- smoke
def smoke(cfg: dict, exp: dict, out: Path, log) -> dict:
    """XS_smoke: every inference-side handler at tiny scale with the real models (real M3 unless --mock-rm)."""
    from ext import bon as B
    from ext import devset as DV
    from ext import gen as G
    from ext import probe as P
    from ext import uncert as U
    out = Path(out)
    s = exp.get("smoke") or {}
    n = int(s.get("prompts", 2))
    paths = DV.dev_paths(cfg, out / "dev", n=n)
    counts, expected, failed, notes, outputs = {}, {}, [], [], []

    def merge(tag, res):
        counts.update({f"{tag}.{k}": v for k, v in res["counts"].items()})
        expected.update({f"{tag}.{k}": v for k, v in res["expected"].items()})
        failed.extend(f"{tag}.{f}" for f in res["failed"])
        notes.extend(f"{tag}: {x}" for x in res["notes"])
        outputs.extend(res["outputs"])

    formal = DV.dev_paths(cfg)
    if formal.lock.is_file():                       # the uploaded D100: verified, its first n prompts (no HTDemucs)
        lock = DV.derive_dev(cfg, formal, paths, log)
    else:
        lock = DV.ensure_dev(cfg, paths, log)
    nd = int(lock["counts"]["dev"])
    refs = DV.ensure_refs(cfg, paths, log=log)
    merge("dev", result({"dev_prompts": nd, "ref_m3": len(refs["m3"])}, {"dev_prompts": n, "ref_m3": n}))
    policy = G._policy(cfg)
    models = list(s.get("models", ["base", "ddpo_u200", "nft_u200"]))
    sub = {"_dev_paths": paths, "dev_n": n,
           "grid": [{"block": "smoke", "models": models, "cfg_scale": s.get("cfg_scale", [1, 7]),
                     "steps": s.get("steps", [10]), "k": [0]},
                    {"block": "smoke50", "models": ["base"], "cfg_scale": [1], "steps": [50], "k": [0]}],
           "checks": {"dit_calls": True, "cfg_differs": {"pairs": [s.get("cfg_scale", [1, 7])[:2]], "prompts": 1},
                      "formal_identity": ["base"]},
           "score": {"metrics": ["m3", "clap", "kl", "fad", "spectral"], "embeddings": True,
                     "group_by": ["block", "model", "cfg_scale", "steps"]},
           "compare": [[f"smoke|base|cfg{G.fmt_cfg(c)}|s{s.get('steps', [10])[0]}",
                        f"smoke|base|cfg1|s{s.get('steps', [10])[0]}"] for c in s.get("cfg_scale", [1, 7])[1:2]]}
    merge("gen", gen_eval(cfg, sub, out / "gen", log, policy=policy))
    merge("probe", P.run(cfg, {"_dev_paths": paths, "conditions": s.get("probes", ["zeros", "lp1000"]),
                               "x01": f"{out.name}/gen"}, out / "probe", log, policy=policy))
    merge("bon", B.run(cfg, {"_dev_paths": paths, "prompts": 1, "k": int(s.get("pool", 2)), "Ns": [1, 2],
                             "models": ["base"]}, out / "bon", log, policy=policy))
    merge("uncert", U.run(cfg, {"_dev_paths": paths, "T": int(s.get("mc_T", 2)), "_allow_unpassed": True,
                                "sources": {"refs": True, "x06": f"{out.name}/bon", "x05": f"{out.name}/probe"}},
                          out / "uncert", log))
    return result(counts, expected, failed, notes, outputs)


if __name__ == "__main__":
    sys.exit(main())
