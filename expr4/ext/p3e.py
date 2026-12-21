"""Expr4 Phase 3 EXTENSION (P3E; phase3/docs/P3E_PREREG.md). An independent study on top of Phase 3. It never writes into
the teammate's original run folders (P3_<arm>[_s<seed>]_run) and never replaces a 50-update result. NOT a result by itself.

What is here (everything new lives in this module; ext/p3_*.py are untouched, so the Phase 3 code digests, train
fingerprints and resume checks of the deployed items do not move):
  * arm R3 = z_Audiobox (z_AB, the calibrated Audiobox composite), an optional fourth arm. `arm_reward` delegates to the
    original `p3_math.arm_reward` for R0-R2 (bit-identical by construction and by test) and `P3ETrainer` is `P3Trainer`
    with R3 added through a scoped patch of `p3_math.arm_reward` (restored in `finally`).
  * `p3e_fork`: copies the u50 state of a finished run into a NEW run folder (raw weights, EMA, AdamW moments, RNG,
    counters, prompt-schedule position, banks, logs) and migrates exactly four config-bound fields of state.pt
    (train fingerprint, code record, the informational checkpoint-round list and the cursor); a content digest over
    EVERYTHING else (tensors, optimizer, RNG, counters) must be identical before and after. The source folder is only
    opened for reading and its whole tree (path, size, sha256, mtime) is compared before and after.
  * `p3e_train`: stages S1-S3 (only arm R3, the ORIGINAL 50-update config, folder P3E_R3[_s<seed>]_base_run) and S4 / S5
    (the forked folder, extended config: rounds 200, prompt order = the formal order cycled, checkpoints / validation at
    75 100 125 150 175 200; every other training setting is the Phase 3 one). S4 and S5 may be closed by a mechanical gate.
  * `p3e_gate`: the mechanical entry / S4->S5 gates (EXTENSION_DESIGN_P3.md section 2; P3E_PREREG.md).
  * `p3e_ckpt_eval` / `p3e_test` / `p3e_test_stats`: raw / EMA validation analysis and the final-checkpoint test on the
    same protocol, card and seed rule as Phase 3, B0 shared with the Phase 3 test.
"""
from __future__ import annotations

import contextlib
import hashlib
import math
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch

import common as C
import train as T
from ext import p3_eval as PE
from ext import p3_math as M
from ext import p3_train as P3
from ext import result
from ext import train_variant as TV

HERE = Path(__file__).resolve().parent
P3E_CODE = ("p3e.py",)
ARMS_E = tuple(M.ARMS) + ("R3",)
BASE_STAGES = ("S1", "S2", "S3")
EXT_STAGES = ("S4", "S5")
STAGES_E = {**M.STAGES, "S4": 100, "S5": 200}
PREVIOUS_E = {"S1": 0, "S2": 5, "S3": 25, "S4": 50, "S5": 100}
NEW_ROUNDS = (75, 100, 125, 150, 175, 200)
SAVE_ROUNDS_E = tuple(M.SAVE_ROUNDS) + NEW_ROUNDS
VAL_ROUNDS_E = tuple(M.VAL_ROUNDS) + NEW_ROUNDS
RAW_VAL_ROUNDS_E = tuple(M.RAW_VAL_ROUNDS) + NEW_ROUNDS          # raw weights are validated in-chain at every new round
SELECT_ROUNDS_E = tuple(M.SELECT_ROUNDS) + NEW_ROUNDS
EXT_FINALS = (100, 200)
FORK_ROUND = 50
S5_GROWTH_MIN = 0.10                                              # EXTENSION_DESIGN_P3 section 2: raw drift growth 75 -> 100
KEYS = P3.KEYS | {"gate", "smoke_rounds", "smoke_src_round"}
FORK_MARKER = "P3E_FORK.json"
FORK_SKIP_TOP = {"STATUS.json", "resolved_config.yaml", "train.log", "p3_train.log", "p3e_train.log", FORK_MARKER,
                 "P3_STOP.json"}
STATE_MIGRATED = (("fingerprint",), ("code_sha256",), ("ext_state", "ckpt_rounds"), ("cursor", "next_prompt"))


# ---------------------------------------------------------------------------------------------------- names
def base_run_name(arm: str, seed: int = 42) -> str:
    """Run folder of the 0-50 training: the teammate's own folder for R0-R2 (read-only here), P3E_R3*_base_run for R3."""
    if arm == "R3":
        return "P3E_R3_base_run" if int(seed) == 42 else f"P3E_R3_s{int(seed)}_base_run"
    return P3.run_name(arm, seed)


def ext_run_name(arm: str, seed: int = 42) -> str:
    return f"P3E_{arm}_run" if int(seed) == 42 else f"P3E_{arm}_s{int(seed)}_run"


# ---------------------------------------------------------------------------------------------------- math
_ORIG_ARM_REWARD = M.arm_reward


def arm_reward(arm: str, comps: dict) -> np.ndarray:
    """R0 / R1 / R2: the original function. R3 = z_AB (calibrated Audiobox composite), per clip, before any advantage."""
    if arm == "R3":
        return np.array(comps["z_ab"], dtype=np.float64)
    return _ORIG_ARM_REWARD(arm, comps)


@contextlib.contextmanager
def _r3_patch():
    """p3_train calls p3_math.arm_reward through the module; swap in the R3-aware function for the call only."""
    M.arm_reward = arm_reward
    try:
        yield
    finally:
        M.arm_reward = _ORIG_ARM_REWARD


def select_checkpoint_e(val: dict, upto: int | None = None) -> dict:
    """prereg section 7 on the extended EMA checkpoint set: candidates SELECT_ROUNDS_E (<= upto) with dCLAP >= -0.01 and
    dKL <= +0.05; highest mean (z_M3 + z_AB) / 2, ties -> earlier; none -> NA. Same arithmetic as p3_math.select_checkpoint."""
    cands = []
    for r in sorted(int(x) for x in val):
        v = val[r] if r in val else val[str(r)]
        if r not in SELECT_ROUNDS_E or (upto is not None and r > int(upto)):
            continue
        ok = all(v.get(k) is not None and math.isfinite(float(v[k])) for k in ("dclap", "dkl", "score")) and \
            float(v["dclap"]) >= M.SELECT["dclap_ge"] and float(v["dkl"]) <= M.SELECT["dkl_le"]
        if ok:
            cands.append((r, float(v["score"])))
    if not cands:
        return {"round": None, "label": "NA", "candidates": []}
    best = max(s for _, s in cands)
    r = min(r for r, s in cands if s == best)
    return {"round": r, "label": f"EMA u{r}", "candidates": [c[0] for c in cands], "score": best}


# ---------------------------------------------------------------------------------------------------- gates (pure)
def s5_gate(per_arm: dict) -> dict:
    """EXTENSION_DESIGN_P3 section 2, applied jointly (all arms are extended together or none): open iff no arm of the
    triplet stopped, every arm has its update-100 checkpoint, AND at least one arm of the triplet is not on a plateau:
    raw cumulative drift grew >= 10 % from update 75 to 100, OR raw validation M3 at 100 > at 50.
    per_arm[arm] = {"stopped", "have100", "drift75", "drift100", "m3_raw50", "m3_raw100"}."""
    ev, reasons, any_progress = {}, [], False
    for arm, a in sorted(per_arm.items()):
        g = None
        if a.get("drift75") and a.get("drift75") > 0 and a.get("drift100") is not None:
            g = a["drift100"] / a["drift75"] - 1.0
        grew = bool(g is not None and g >= S5_GROWTH_MIN)
        up = bool(a.get("m3_raw100") is not None and a.get("m3_raw50") is not None and a["m3_raw100"] > a["m3_raw50"])
        ev[arm] = {**a, "drift_growth_75_100": g, "cond_drift_growth": grew, "cond_m3_up": up, "progress": grew or up}
        if a.get("stopped"):
            reasons.append(f"{arm}: stop rule triggered")
        if not a.get("have100"):
            reasons.append(f"{arm}: no update-100 checkpoint")
        any_progress = any_progress or grew or up
    if not per_arm:
        reasons.append("no arm evidence")
    if not any_progress and not reasons:
        reasons.append("plateau: no arm has raw drift growth >= 10 % (75 -> 100) or raw val M3 (100) > (50)")
    return {"open": not reasons, "reasons": reasons, "evidence": ev, "rule": "EXTENSION_DESIGN_P3 section 2 (joint)"}


def entry_gate(per_arm: dict, consent_ok: bool | None, r0_diag: dict | None = None, require_r0_diag: bool = False,
               seed_ok: bool | None = None) -> dict:
    """Entry of the extension of one seed: every arm of the triplet finished update 50 without a stop rule and has its
    A1.6 evidence (selection_final, the update-40/50 gradient records); consent record (when required); for seeds
    43 / 44 the seed-42 extension S4 must have completed; optional R0 diagnosis (D-STEP or D-EMA; default off)."""
    reasons = []
    for arm, a in sorted(per_arm.items()):
        if a.get("stopped"):
            reasons.append(f"{arm}: stop rule triggered")
        if not a.get("have50"):
            reasons.append(f"{arm}: no update-50 checkpoint")
        if not a.get("diag_ready"):
            reasons.append(f"{arm}: A1.6 evidence incomplete")
    if not per_arm:
        reasons.append("no arm evidence")
    if consent_ok is False:
        reasons.append("no teammate-consent record")
    if seed_ok is False:
        reasons.append("seed-42 extension S4 did not complete")
    if require_r0_diag and not (r0_diag and (r0_diag.get("D-STEP") or r0_diag.get("D-EMA"))):
        reasons.append("R0 has neither D-STEP nor D-EMA (EXTENSION_DESIGN_P3 section 1.3)")
    return {"open": not reasons, "reasons": reasons, "evidence": per_arm, "r0_diag": r0_diag,
            "require_r0_diag": bool(require_r0_diag)}


# ---------------------------------------------------------------------------------------------------- digests
def _feed(h, x, path, exclude) -> None:
    if path in exclude:
        h.update(b"<excluded>")
        return
    if isinstance(x, torch.Tensor):
        t = x.detach().cpu().contiguous()
        h.update(b"T" + str(t.dtype).encode() + repr(tuple(t.shape)).encode())
        if t.numel():
            flat = t.reshape(-1)
            flat = flat.to(torch.uint8) if flat.dtype == torch.bool else flat
            h.update(flat.view(torch.uint8).numpy().tobytes())
    elif isinstance(x, np.ndarray):
        h.update(b"N" + str(x.dtype).encode() + repr(x.shape).encode() + np.ascontiguousarray(x).tobytes())
    elif isinstance(x, dict):
        h.update(b"D%d" % len(x))
        for k in sorted(x, key=lambda k: (type(k).__name__, str(k))):
            h.update(b"K" + repr(k).encode())
            _feed(h, x[k], path + (k,), exclude)
    elif isinstance(x, (list, tuple)):
        h.update(b"L%d" % len(x) + type(x).__name__.encode())
        for i, v in enumerate(x):
            _feed(h, v, path + (i,), exclude)
    elif isinstance(x, np.generic):
        h.update(b"G" + repr(x.item()).encode())
    else:
        h.update(b"V" + type(x).__name__.encode() + repr(x).encode())


def payload_digest(obj, exclude=()) -> str:
    """sha256 over every tensor / array / scalar of a nested state, in sorted-key order, skipping the key paths in
    `exclude` (tuples of keys)."""
    h = hashlib.sha256()
    _feed(h, obj, (), {tuple(e) for e in exclude})
    return h.hexdigest()


def tree_manifest(root: Path, with_hash: bool = True) -> dict:
    """{relative path: [size, mtime_ns, sha256]} of every file under root (read-only: files are only opened 'rb')."""
    out = {}
    root = Path(root)
    for p in sorted(root.rglob("*")):
        if p.is_file():
            st = p.stat()
            out[p.relative_to(root).as_posix()] = [st.st_size, st.st_mtime_ns, C.sha256_file(p) if with_hash else None]
    return out


def full_code_record() -> dict:
    """The code record a P3ETrainer writes into / expects from state.pt (ExtTrainer record + the Phase 3 and P3E files)."""
    rec = TV.ext_code_record()
    for f in P3.P3_CODE:
        p = P3.HERE / f
        rec[C._code_name(p)] = hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() if p.is_file() else None
    for f in P3E_CODE:
        p = HERE / f
        rec[C._code_name(p)] = hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() if p.is_file() else None
    return rec


def code_diff(old: dict, new: dict) -> list[str]:
    return sorted(k for k in set(old) | set(new) if (old or {}).get(k) != (new or {}).get(k))


# ---------------------------------------------------------------------------------------------------- trainer
class P3ETrainer(P3.P3Trainer):
    """P3Trainer + arm R3, the extended selection summary and the P3E module in the code record. For R0-R2 every
    computation is the Phase 3 one."""

    def _code_record(self) -> dict:
        rec = super()._code_record()
        for f in P3E_CODE:
            p = HERE / f
            rec[C._code_name(p)] = hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() if p.is_file() else None
        return rec

    def _batch_rewards(self, r, rows, ros):
        with _r3_patch():
            return super()._batch_rewards(r, rows, ros)

    def _make_gdiag_batch(self):
        with _r3_patch():
            return super()._make_gdiag_batch()

    def _update_summary(self) -> None:
        summ = {}
        for d in sorted((self.dir / "val").glob("round_*")):
            j = C.read_json(d / "p3_val.json")
            if j and int(d.name[6:]) > 0:
                summ[int(d.name[6:])] = {t: {"means": e["means"], "fad": e["fad"], "n_silent": e["n_silent"],
                                             "dclap": e["deltas"]["clap"]["mean"], "dkl": e["deltas"]["kl_passt"]["mean"],
                                             "score": e["means"]["score_sel"], "drift": (e.get("drift") or {}).get("D_mean")}
                                         for t, e in j["weights"].items()}
        ema = {r: v["ema"] for r, v in summ.items() if "ema" in v}
        sel = select_checkpoint_e(ema)
        last = max(self.val_rounds)
        C.write_json(self.dir / "p3_val_summary.json", {
            "arm": self.arm, "rounds": summ, "selection_so_far": sel, "selection_final": sel if last in summ else None,
            "selection_by_final": {str(f): select_checkpoint_e(ema, upto=f) for f in (FORK_ROUND, *EXT_FINALS) if f in summ}})


# ---------------------------------------------------------------------------------------------------- config
def _resolve(base: dict, arm: str, cal: dict, n_train, seed: int, rounds: int, save, val, raw, repeat: bool) -> dict:
    ov = dict(P3.P3_OVERRIDES, rounds=int(rounds))
    if repeat:
        ov["prompt_order"] = "repeat"
    if int(seed) != 42:
        ov["seed"] = int(seed)
    tcfg = TV.apply_overrides(base, "diffusion_nft", ov, n_train=n_train)
    tc = tcfg["train"]
    tc["checkpoint_rounds"] = [0, *[int(x) for x in save]]
    ref = P3.resolve_train(base, arm, cal, n_train=n_train, seed=seed)["train"]["ext"]["p3"]     # same record text / stats
    ref = dict(ref, val_rounds=[int(x) for x in val], raw_val_rounds=[int(x) for x in raw],
               save_rounds=[int(x) for x in save])
    tc["ext"]["p3"] = ref
    return tcfg


def resolve_ext(base, arm, cal, n_train=200, seed=42, smoke=None) -> dict:
    """Extended config (S4 / S5): rounds 200, prompt order = the formal order cycled (rounds 1-50 identical to the
    original), checkpoints / validation at 75 100 125 150 175 200 in addition to the original ones. Everything else is
    the Phase 3 config (LR 4e-5, c_ref 1, EMA .99, 4 x 4, 4 timesteps ...). `smoke` = (src_round, final_round)."""
    if smoke:
        s, f = smoke
        return _resolve(base, arm, cal, n_train, seed, f, [s, f], [s, f], [s, f], repeat=False)
    return _resolve(base, arm, cal, n_train, seed, STAGES_E["S5"], SAVE_ROUNDS_E, VAL_ROUNDS_E, RAW_VAL_ROUNDS_E,
                    repeat=True)


def resolve_base(base, arm, cal, n_train=200, seed=42, smoke_rounds=None) -> dict:
    """The original 50-update config (R3 S1-S3): exactly `p3_train.resolve_train` (so R3 differs from R0-R2 only through
    the arm field of the train record)."""
    if smoke_rounds:
        return _resolve(base, arm, cal, n_train, seed, smoke_rounds, [smoke_rounds], [smoke_rounds], [smoke_rounds],
                        repeat=False)
    return P3.resolve_train(base, arm, cal, n_train=n_train, seed=seed)


def expected_counts_e(until: int, steps_done, save_rounds, floor: int) -> dict:
    s = until if steps_done is None else steps_done
    ck = ([0] if floor == 0 else [floor]) + [r for r in save_rounds if floor < r <= until]
    return {"rounds": until, "optimizer_steps": s, "backward_calls": s * M.TERMS_PER_UPDATE,
            "generated_samples": until * M.P * M.G, "rollouts": until * M.P * M.G, "checkpoints": ck,
            "raw_ema_weights": [r for r in save_rounds if floor <= r <= until] if floor else
            [r for r in save_rounds if r <= until],
            "val_rounds": [0] + [r for r in save_rounds if r <= until]}


def check_keys_e(exp: dict) -> None:
    bad = sorted(set(exp) - KEYS)
    if bad:
        raise ValueError(f"{exp.get('id')}: unknown keys {bad}")
    if exp.get("arm") not in ARMS_E:
        raise ValueError(f"{exp.get('id')}: arm must be one of {ARMS_E}")
    if exp.get("stage") not in STAGES_E:
        raise ValueError(f"{exp.get('id')}: stage must be one of {sorted(STAGES_E)}")
    if exp["stage"] in BASE_STAGES and exp["arm"] != "R3":
        raise ValueError(f"{exp.get('id')}: only R3 is trained from scratch in P3E; R0-R2 are forked from Phase 3")


def plan(cfg: dict, exp: dict, out: Path, cal: dict | None = None) -> dict:
    from ext import p3_reward as PR
    check_keys_e(exp)
    flags = TV.run_flags(cfg, exp)
    if flags["limit_rounds"] is not None or flags["limit_prompts"] is not None:
        raise ValueError("P3E arms do not accept --limit-* (stages are fixed)")
    base = TV.formal_base(cfg)
    root = C.root(base)
    cal_path = root / exp["calibration"]
    cal = cal or PR.load_calibration(cal_path, exp.get("calibration_sha256"))
    n_train = len(C.load_split(base, "train"))
    seed, arm, stage = int(exp.get("seed", 42)), exp["arm"], exp["stage"]
    smoke_rounds = exp.get("smoke_rounds")
    ext_stage = stage in EXT_STAGES
    if smoke_rounds:
        smoke = (int(exp.get("smoke_src_round", 3)), int(smoke_rounds)) if ext_stage else None
        tcfg = resolve_ext(base, arm, cal, n_train, seed, smoke=smoke) if ext_stage else \
            resolve_base(base, arm, cal, n_train, seed, smoke_rounds=int(smoke_rounds))
        until = int(smoke_rounds)
        save = list(tcfg["train"]["ext"]["p3"]["save_rounds"])
        floor = int(exp.get("smoke_src_round", 3)) if ext_stage else 0
        previous = floor if ext_stage else 0
    else:
        tcfg = resolve_ext(base, arm, cal, n_train, seed) if ext_stage else resolve_base(base, arm, cal, n_train, seed)
        until = STAGES_E[stage]
        save = list(SAVE_ROUNDS_E if ext_stage else M.SAVE_ROUNDS)
        floor = FORK_ROUND if ext_stage else 0
        previous = PREVIOUS_E[stage]
    arm_dir = root / "ext" / (exp.get("run_name") or (ext_run_name if ext_stage else base_run_name)(arm, seed))
    tcfg["_run_dir"] = str(arm_dir / "run")
    formal_fp = C.train_fingerprint(base)
    tcfg["_ext"] = {"id": exp["id"], "formal_train_fingerprint": formal_fp, "mock_rm": flags["mock_rm"],
                    "limited": False, "recovery": f"python3 ext/run_ext.py --exp {exp['id']}",
                    "round0_dir": str(C.path(base, "runs", "_shared_round0", "val", "round_000"))}
    tcfg["_p3"] = {"arm": arm, "stage": stage, "until": until, "diagnostics": True,
                   "val_refs": str(root / exp["val_refs"]) if exp.get("val_refs") else None,
                   "calibration_path": str(cal_path)}
    return {"id": exp["id"], "cfg": tcfg, "base": base, "arm": arm, "stage": stage, "until": until, "out": Path(out),
            "arm_dir": arm_dir, "run_dir": arm_dir / "run", "cal": cal, "mock_rm": flags["mock_rm"], "seed": seed,
            "train_fingerprint": C.train_fingerprint(tcfg), "formal_train_fingerprint": formal_fp,
            "previous_until": previous, "floor": floor, "save_rounds": save, "ext_stage": ext_stage}


def verify(p: dict) -> tuple[dict, list[str]]:
    """Counts of the run folder after this stage, re-verified from disk (p3_train.verify with a fork floor: the
    forked folder holds the update-`floor` checkpoint, not the earlier ones)."""
    rd, until, floor, failed = p["run_dir"], p["until"], p["floor"], []
    st = C.read_json(rd / "STATUS.json", {}) or {}
    if st.get("fingerprint") != p["train_fingerprint"]:
        failed.append("train_fingerprint")
    if st.get("state") not in ("PASS", "RUNNING"):
        failed.append(f"train_state_{st.get('state', 'missing')}")
    if (rd / "P3_STOP.json").is_file():
        failed.append("p3_stop_rule")
    rows = C.read_csv(rd / "training_log.csv") if (rd / "training_log.csv").is_file() else []
    if [int(x["round"]) for x in rows] != list(range(1, len(rows) + 1)):
        failed.append("training_log_rounds")
    steps = sum(int(x["optimizer_steps"]) for x in rows)
    cks, weights = [], []
    for d in sorted((rd / "checkpoints").glob("round_*")) if (rd / "checkpoints").is_dir() else []:
        meta = T.complete_checkpoint(d)
        if meta and meta["round"] <= until:
            cks.append(int(meta["round"]))
            w = C.read_json(d / "WEIGHTS.json")
            if meta["round"] > 0 and w and all((d / f"lora_{t}.pt").is_file() and
                                               C.sha256_file(d / f"lora_{t}.pt") == w[f"lora_{t}_sha256"]
                                               for t in ("raw", "ema")):
                weights.append(int(meta["round"]))
    vals = sorted(int(d.name[6:]) for d in (rd / "val").glob("round_*") if (d / "COMPLETE.json").is_file()
                  and int(d.name[6:]) <= until) if (rd / "val").is_dir() else []
    counts = {"rounds": len(rows), "optimizer_steps": steps, "backward_calls": sum(int(x["backward_calls"]) for x in rows),
              "generated_samples": sum(int(x.get("p3_rollouts") or 0) for x in rows),
              "rollouts": sum(int(x.get("p3_rollouts") or 0) for x in rows),
              "checkpoints": sorted(cks), "raw_ema_weights": sorted(weights), "val_rounds": vals}
    if p["arm"] == "R0" and [x for x in rows if x.get("p3_inv_pass") not in ("1", "True", "true")]:
        failed.append("r0_invariance")
    return counts, failed


# ---------------------------------------------------------------------------------------------------- gate IO
def _gate_record(base: dict, item: str) -> dict | None:
    return C.read_json(C.root(base) / "ext" / item / "p3e_gate.json")


def gate_state(base: dict, exp: dict) -> dict | None:
    """None when the item has no gate; otherwise the gate's record ({"open": bool, ...}). A missing record is an error."""
    g = exp.get("gate")
    if not g:
        return None
    rec = _gate_record(base, g)
    if rec is None:
        from algorithms import NonRetryableError
        raise NonRetryableError(f"{exp['id']}: gate item {g} has no record (p3e_gate.json)")
    return {"item": g, "open": bool(rec.get("open")), "reasons": rec.get("reasons", [])}


def _skip_result(exp: dict, out: Path, gate: dict) -> dict:
    out = Path(out)
    C.write_json(out / "p3e_skipped.json", {"id": exp["id"], "skipped_by_gate": True, "gate": gate,
                                            "note": "gate closed: nothing was run; later items see no new checkpoint"})
    return result({"skipped_by_gate": 1}, {"skipped_by_gate": 1}, [],
                  [f"SKIPPED by gate {gate['item']}: {'; '.join(gate['reasons'])}"], [out / "p3e_skipped.json"],
                  skipped_by_gate=True, gate=gate)


# ---------------------------------------------------------------------------------------------------- p3e_train
def run_train(cfg: dict, exp: dict, out, log=None, *, policy=None, reward=None, trainer_cls=None) -> dict:
    from algorithms import NonRetryableError
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    log = log or C.Log(out / "p3e_train.log")
    p = plan(cfg, exp, out)
    gate = gate_state(p["base"], exp)
    if gate is not None and not gate["open"]:
        log(f"{exp['id']}: gate {gate['item']} closed -> skipped ({gate['reasons']})")
        return _skip_result(exp, out, gate)
    rd = p["run_dir"]
    if p["ext_stage"]:
        mk = C.read_json(rd / FORK_MARKER)
        if not mk or not mk.get("verified"):
            raise NonRetryableError(f"{exp['id']}: {rd} is not a verified fork ({FORK_MARKER} missing)")
    have = [int(m["round"]) for m in (T.complete_checkpoint(d) for d in (rd / "checkpoints").glob("*")
                                      if d.is_dir() and not d.name.startswith("_")) if m] \
        if (rd / "checkpoints").is_dir() else []
    if p["previous_until"] and (not have or max(have) < p["previous_until"]):
        raise NonRetryableError(f"{exp['id']}: stage {p['stage']} needs the run folder at round >= "
                                f"{p['previous_until']} (no restart from scratch); found {max(have) if have else None}")
    rd.mkdir(parents=True, exist_ok=True)
    if p["mock_rm"] and not (rd / "PLUMBING.json").is_file():
        if have:
            raise RuntimeError(f"{rd} holds a real run; --mock-rm needs a separate run_name")
        C.write_json(rd / "PLUMBING.json", {"mock_rm": True, "note": "plumbing run (not a result)"})
    if not p["mock_rm"] and (rd / "PLUMBING.json").is_file():
        raise RuntimeError(f"{rd} holds a plumbing run; move it away before the real run")
    if policy is None:
        from algorithms.policy import build_policy
        policy = build_policy(p["cfg"])
    TV.reset_policy(policy, p["cfg"], int(p["cfg"]["train"]["lora"]["init_seed"]))
    own = reward is None
    if own:
        from ext import p3_reward as PR
        reward = PR.build_scorer(p["cfg"], p["cal"], mock=p["mock_rm"])
    t0 = time.time()
    try:
        log(f"{exp['id']}: arm {p['arm']} stage {p['stage']} -> round {p['until']} in {C.rel(p['base'], rd)} "
            f"(fingerprint {p['train_fingerprint'][:12]}, calibration {str(p['cal'].get('_sha256'))[:12]})")
        T.train(p["cfg"], "diffusion_nft", mock_rm=p["mock_rm"], policy=policy, reward=reward, log=log,
                trainer_cls=trainer_cls or P3ETrainer, until=p["until"])
    finally:
        if own:
            reward.close()
    counts, failed = verify(p)
    expected = expected_counts_e(p["until"], counts.get("optimizer_steps"), p["save_rounds"], p["floor"])
    rows = C.read_csv(rd / "training_log.csv")
    skipped = sum(int(x.get("zero_signal_skipped") or 0) for x in rows)
    if counts["optimizer_steps"] != p["until"] - skipped:
        failed.append("optimizer_steps_vs_skips")
    outputs = [f for f in (rd / "training_log.csv", rd / "p3_checkpoints.csv", rd / "p3_val_summary.json",
                           rd / "resources.csv") if f.is_file()]
    new_rows = [x for x in rows if int(x["round"]) > p["floor"]]
    secs = [float(x["seconds"]) for x in new_rows if x.get("seconds")]
    vram = [float(x["peak_vram_gb"]) for x in new_rows if x.get("peak_vram_gb")]
    extra = {"arm": p["arm"], "stage": p["stage"], "until": p["until"], "run_dir": C.rel(p["base"], rd),
             "train_fingerprint": p["train_fingerprint"], "calibration_sha256": p["cal"].get("_sha256"),
             "zero_signal_skips": skipped, "seconds_per_update_mean": float(np.mean(secs)) if secs else None,
             "peak_vram_gb_max": max(vram) if vram else None, "stage_wall_s": time.time() - t0,
             "minutes_estimate": exp.get("minutes_estimate"), "gate": gate}
    return result(counts, expected, failed, [], outputs, **extra)


# ---------------------------------------------------------------------------------------------------- p3e_fork
FORK_KEYS = {"id", "type", "question", "arm", "seed", "source_run", "run_name", "src_round", "calibration",
             "calibration_sha256", "smoke_final_round", "copy_audio", "allow_code_diff", "minutes_estimate",
             "controller", "expected", "notes"}


def migrate_state(sd: dict, new_fp: str, new_code: dict, ckpt_rounds: list[int], next_prompt) -> dict:
    """The four config-bound fields of a Trainer state, replaced; every other entry is the same object."""
    out = dict(sd)
    out["fingerprint"], out["code_sha256"] = new_fp, dict(new_code)
    out["ext_state"] = dict(sd["ext_state"], ckpt_rounds=[int(x) for x in ckpt_rounds])
    out["cursor"] = dict(sd["cursor"], next_prompt=next_prompt)
    return out


def _copy_verified(src: Path, dst: Path) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(src, "rb") as fi, open(dst, "wb") as fo:
        shutil.copyfileobj(fi, fo, 1 << 20)
    a, b = C.sha256_file(src), C.sha256_file(dst)
    if a != b:
        raise RuntimeError(f"copy of {src.name} differs (sha256)")
    return a


def fork_run(src_run: Path, dst_run: Path, *, src_round: int, want_src_fp: str, new_fp: str, new_code: dict,
             new_ckpt_rounds: list[int], next_prompt, allow_code_diff=("ext/p3e.py",), copy_audio: bool = False,
             log=print) -> dict:
    """Fork the `src_round` state of a finished run into `dst_run` (new folder). Raises NonRetryableError on any
    mismatch; the destination is built under `<dst>.forking` and renamed only when every check passed."""
    from algorithms import NonRetryableError
    src_run, dst_run = Path(src_run), Path(dst_run)
    d = src_run / "checkpoints" / T.ckpt_name(src_round)
    meta = T.complete_checkpoint(d)
    if not meta:
        raise NonRetryableError(f"source checkpoint {d} is missing or incomplete")
    if meta.get("fingerprint") != want_src_fp:
        raise NonRetryableError("source checkpoint fingerprint differs from the arm's original resolved config")
    if (src_run / "P3_STOP.json").is_file():
        raise NonRetryableError("source arm hit a stop rule (P3_STOP.json); it is not extended")
    done = dst_run / FORK_MARKER
    before = tree_manifest(src_run)                                    # whole source tree, hashed
    if dst_run.exists():
        mk = C.read_json(done)
        if mk and mk.get("verified") and mk.get("source_tree_sha256") == _tree_sha(before):
            log(f"fork already present and verified: {dst_run}")
            return dict(mk, already=True)
        raise NonRetryableError(f"{dst_run} exists and is not a matching verified fork; refusing to touch it")
    tmp = dst_run.with_name(dst_run.name + ".forking")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    files = {}
    # top-level files (logs, banks, summaries); resolved_config / STATUS are NOT copied (they carry the old fingerprint)
    for f in sorted(src_run.iterdir()):
        if f.is_file() and f.name not in FORK_SKIP_TOP and not f.name.endswith((".lock", ".tmp")):
            files[f.name] = _copy_verified(f, tmp / f.name)
    # validation tree (csv / json always; wav only when asked, otherwise the csv rows keep pointing at the original)
    n_audio = 0
    for f in sorted((src_run / "val").rglob("*")) if (src_run / "val").is_dir() else []:
        if f.is_file():
            if f.suffix.lower() in (".wav", ".flac", ".mp3"):
                n_audio += 1
                if not copy_audio:
                    continue
            rel = f.relative_to(src_run)
            files[rel.as_posix()] = _copy_verified(f, tmp / rel)
    # the checkpoint: weights byte-identical, state migrated
    cdst = tmp / "checkpoints" / T.ckpt_name(src_round)
    w = C.read_json(d / "WEIGHTS.json")
    if not w:
        raise NonRetryableError("source checkpoint has no WEIGHTS.json")
    for name in ("lora_raw.pt", "lora_ema.pt", "WEIGHTS.json"):
        files[f"checkpoints/{T.ckpt_name(src_round)}/{name}"] = _copy_verified(d / name, cdst / name)
    for tag in ("raw", "ema"):
        if files[f"checkpoints/{T.ckpt_name(src_round)}/lora_{tag}.pt"] != w[f"lora_{tag}_sha256"]:
            raise NonRetryableError(f"lora_{tag}.pt differs from WEIGHTS.json")
    sd = torch.load(d / "state.pt", map_location="cpu", weights_only=False)
    diff = code_diff(sd.get("code_sha256") or {}, new_code)
    bad = [k for k in diff if not any(k == a or k.endswith("/" + a) or k.endswith(a) for a in allow_code_diff)]
    if bad:
        raise NonRetryableError(f"code differs from the code that trained the source beyond {list(allow_code_diff)}: {bad}")
    raw_file = torch.load(cdst / "lora_raw.pt", weights_only=False)
    if set(raw_file) != set(sd["lora"]) or not all(torch.equal(sd["lora"][k].float(), raw_file[k].float())
                                                    for k in sd["lora"]):
        raise NonRetryableError("state.pt LoRA differs from lora_raw.pt")
    ema_state = sd["ext_state"]["ema"]
    ema_file = torch.load(cdst / "lora_ema.pt", weights_only=False)
    if not all(torch.equal(ema_state[k].float(), ema_file[k].float()) for k in ema_state):
        raise NonRetryableError("state.pt EMA differs from lora_ema.pt")
    sd2 = migrate_state(sd, new_fp, new_code, new_ckpt_rounds, next_prompt)
    excl = STATE_MIGRATED
    pa, pb = payload_digest(sd, excl), payload_digest(sd2, excl)
    if pa != pb:
        raise NonRetryableError("payload digest changed by the migration (implementation error)")
    torch.save(sd2, cdst / "state.pt")
    back = torch.load(cdst / "state.pt", map_location="cpu", weights_only=False)
    if payload_digest(back, excl) != pa or back["fingerprint"] != new_fp or back["round"] != int(src_round):
        raise NonRetryableError("reloaded forked state differs from the source payload")
    new_meta = {"round": int(src_round), "method": meta["method"], "state_sha256": C.sha256_file(cdst / "state.pt"),
                "lora_sha256": meta["lora_sha256"], "fingerprint": new_fp, "written": time.time(),
                "forked_from_state_sha256": meta["state_sha256"]}
    C.write_json(cdst / "META.json", new_meta)
    # the source tree must be exactly as before
    after = tree_manifest(src_run)
    if after != before:
        raise NonRetryableError("the source run folder changed during the fork (path / size / mtime / sha256)")
    rec = {"verified": True, "source_run": str(src_run.parent.name), "src_round": int(src_round), "source_tree_sha256": _tree_sha(before),
           "source_state_sha256": meta["state_sha256"], "forked_state_sha256": new_meta["state_sha256"],
           "payload_digest": pa, "migrated_fields": [".".join(map(str, e)) for e in STATE_MIGRATED],
           "source_fingerprint": want_src_fp, "forked_fingerprint": new_fp, "code_diff": diff,
           "round": int(src_round), "counters": sd["counters"], "ema_step": int(sd["ext_state"]["ema_step"]),
           "next_prompt": next_prompt, "files": files, "audio_files_seen": n_audio, "audio_copied": bool(copy_audio),
           "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    C.write_json(tmp / FORK_MARKER, rec)
    os.replace(tmp, dst_run)
    log(f"forked {src_run.name} round {src_round} -> {dst_run.name}: payload {pa[:12]}, {len(files)} files")
    return rec


def _tree_sha(man: dict) -> str:
    return hashlib.sha256(C.canonical({k: v[2] for k, v in man.items()})).hexdigest()


def run_fork(cfg: dict, exp: dict, out, log=None) -> dict:
    """CPU item: fork the update-50 (or smoke) state of the arm's finished run into P3E_<arm>[_s<seed>]_run/run."""
    from ext import p3_reward as PR
    bad = sorted(set(exp) - FORK_KEYS)
    if bad:
        raise ValueError(f"{exp.get('id')}: unknown keys {bad}")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    log = log or C.Log(out / "p3e_fork.log")
    base = TV.formal_base(cfg)
    root = C.root(base)
    cal = PR.load_calibration(root / exp["calibration"], exp.get("calibration_sha256"))
    n_train = len(C.load_split(base, "train"))
    arm, seed = exp["arm"], int(exp.get("seed", 42))
    if arm not in ARMS_E:
        raise ValueError(f"arm must be one of {ARMS_E}")
    src_round = int(exp.get("src_round", FORK_ROUND))
    smoke = exp.get("smoke_final_round")
    if smoke:
        src_fp = C.train_fingerprint(resolve_base(base, arm, cal, n_train, seed, smoke_rounds=src_round))
        new_fp = C.train_fingerprint(resolve_ext(base, arm, cal, n_train, seed, smoke=(src_round, int(smoke))))
        save = [src_round, int(smoke)]
        tcfg = resolve_ext(base, arm, cal, n_train, seed, smoke=(src_round, int(smoke)))
    else:
        src_fp = C.train_fingerprint(P3.resolve_train(base, arm, cal, n_train=n_train, seed=seed))
        tcfg = resolve_ext(base, arm, cal, n_train, seed)
        new_fp = C.train_fingerprint(tcfg)
        save = list(SAVE_ROUNDS_E)
    src_run = root / "ext" / (exp.get("source_run") or base_run_name(arm, seed)) / "run"
    dst_run = root / "ext" / (exp.get("run_name") or ext_run_name(arm, seed)) / "run"
    seq = C.train_sequence(C.load_split(base, "train"))
    P = M.P
    # the ExtTrainer cursor: first prompt of the next multi-prompt round, rows cycled when the order is `repeat`
    nxt = seq[(src_round * P) % len(seq)]["sample_id"] if tcfg["train"]["ext"].get("prompt_order") == "repeat" else \
        (seq[src_round * P]["sample_id"] if src_round * P < int(tcfg["train"]["rounds"]) * P else None)
    rec = fork_run(src_run, dst_run, src_round=src_round, want_src_fp=src_fp, new_fp=new_fp, new_code=full_code_record(),
                   new_ckpt_rounds=[0, *save], next_prompt=nxt,
                   allow_code_diff=tuple(exp.get("allow_code_diff") or ("ext/p3e.py",)),
                   copy_audio=bool(exp.get("copy_audio", False)), log=log)
    C.write_json(out / "p3e_fork_manifest.json", rec)
    counts = {"forked": 1, "files": len(rec["files"])}
    return result(counts, {"forked": 1, "files": len(rec["files"])}, [],
                  ["source run folder untouched (tree manifest compared before / after)"],
                  [out / "p3e_fork_manifest.json"], arm=arm, seed=seed, payload_digest=rec["payload_digest"])


# ---------------------------------------------------------------------------------------------------- p3e_gate
GATE_KEYS = {"id", "type", "question", "gate", "seed", "arms", "follow", "consent_file", "require_consent",
             "require_r0_diag", "seed_gate", "minutes_estimate", "controller", "expected", "notes"}


def _csv_row(path: Path, rnd: int) -> dict | None:
    if not path.is_file():
        return None
    for r in C.read_csv(path):
        if int(r["round"]) == int(rnd):
            return r
    return None


def _f(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def _raw_m3(run: Path, rnd: int):
    j = C.read_json(run / "val" / f"round_{rnd:03d}" / "p3_val.json")
    return _f((((j or {}).get("weights") or {}).get("raw") or {}).get("means", {}).get("m3"))


def _has_ckpt(run: Path, rnd: int) -> bool:
    return T.complete_checkpoint(run / "checkpoints" / T.ckpt_name(rnd)) is not None


def _arm_evidence_entry(run: Path) -> dict:
    ck = lambda r: _csv_row(run / "p3_checkpoints.csv", r) or {}          # noqa: E731
    summ = C.read_json(run / "p3_val_summary.json") or {}
    ready = bool(summ.get("selection_final") is not None and _f(ck(40).get("gd_cos")) is not None and
                 _f(ck(50).get("gd_cos")) is not None and _f(ck(30).get("drift_raw")) is not None)
    return {"stopped": (run / "P3_STOP.json").is_file(), "have50": _has_ckpt(run, 50), "diag_ready": ready}


def _r0_diag(run: Path) -> dict | None:
    """A1.6 labels of R0 (EXTENSION_DESIGN_P3 section 1.3) from the run folder's own records."""
    ck = lambda r: _csv_row(run / "p3_checkpoints.csv", r) or {}          # noqa: E731
    j = C.read_json(run / "val" / "round_050" / "p3_val.json") or {}
    w = j.get("weights") or {}
    if "raw" not in w or "ema" not in w:
        return None
    nb = lambda e: M.near_base(e["deltas"]["m3"], e["deltas"]["z_ab"])    # noqa: E731
    try:
        d = M.diagnose(nb(w["raw"]), nb(w["ema"]), _f(ck(50).get("ema_raw_dw_ratio")), _f(ck(30).get("drift_raw")),
                       _f(ck(50).get("drift_raw")), _f(ck(40).get("gd_cos")), _f(ck(50).get("gd_cos")),
                       _f(ck(40).get("gd_ratio_ref_nft")), _f(ck(50).get("gd_ratio_ref_nft")), _raw_m3(run, 25),
                       _raw_m3(run, 50))
    except (TypeError, KeyError):
        return None
    return dict(d["labels"], drift_growth_30_50=d["drift_growth_30_50"])


def run_gate(cfg: dict, exp: dict, out, log=None) -> dict:
    """CPU item. gate: entry | s5 (see s5_gate / entry_gate). Writes p3e_gate.json; the item itself always PASSes when
    its inputs exist (a closed gate is a result, not a failure)."""
    from algorithms import NonRetryableError
    bad = sorted(set(exp) - GATE_KEYS)
    if bad:
        raise ValueError(f"{exp.get('id')}: unknown keys {bad}")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    base = TV.formal_base(cfg)
    root = C.root(base)
    seed = int(exp.get("seed", 42))
    arms = list(exp.get("arms") or ["R0", "R1", "R2"])
    kind = exp["gate"]
    if kind == "entry":
        per = {a: _arm_evidence_entry(root / "ext" / base_run_name(a, seed) / "run") for a in arms}
        consent_ok = None
        if exp.get("require_consent"):
            cf = root / exp["consent_file"] if exp.get("consent_file") else None
            c = C.read_json(cf) if cf else None
            consent_ok = bool(c and c.get("teammate_consent") is True)
        seed_ok = None
        sg = exp.get("seed_gate")
        if sg:
            seed_ok = all(_has_ckpt(root / "ext" / ext_run_name(a, int(sg["seed"])) / "run", 100) and
                          not (root / "ext" / ext_run_name(a, int(sg["seed"])) / "run" / "P3_STOP.json").is_file()
                          for a in arms)
        r0d = _r0_diag(root / "ext" / base_run_name("R0", seed) / "run") if "R0" in arms else None
        rec = entry_gate(per, consent_ok, r0d, bool(exp.get("require_r0_diag")), seed_ok)
    elif kind == "s5":
        per = {}
        for a in arms:
            run = root / "ext" / ext_run_name(a, seed) / "run"
            d75 = _f((_csv_row(run / "p3_checkpoints.csv", 75) or {}).get("drift_raw"))
            d100 = _f((_csv_row(run / "p3_checkpoints.csv", 100) or {}).get("drift_raw"))
            per[a] = {"stopped": (run / "P3_STOP.json").is_file(), "have100": _has_ckpt(run, 100), "drift75": d75,
                      "drift100": d100, "m3_raw50": _raw_m3(run, 50), "m3_raw100": _raw_m3(run, 100)}
        rec = s5_gate(per)
        sg = exp.get("seed_gate")
        if sg:                                              # replicate seeds: the seed-42 S5 gate must have been open
            g42 = _gate_record(base, sg["item"])
            if not g42 or not g42.get("open"):
                rec["open"] = False
                rec["reasons"].append(f"seed-{sg['seed']} S5 gate ({sg['item']}) closed or missing")
        rec["follow"] = list(exp.get("follow") or [])
        rec["note"] = "follow arms (R3) take the triplet's decision and never vote"
    else:
        raise ValueError("gate must be entry or s5")
    rec.update(gate=kind, seed=seed, arms=arms, id=exp["id"], time=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    C.write_json(out / "p3e_gate.json", rec)
    if not arms:
        raise NonRetryableError("gate without arms")
    return result({"gate_evaluated": 1}, {"gate_evaluated": 1}, [], [f"gate {kind} seed {seed}: "
                  f"{'OPEN' if rec['open'] else 'CLOSED: ' + '; '.join(rec['reasons'])}"], [out / "p3e_gate.json"],
                  open=bool(rec["open"]))


# ---------------------------------------------------------------------------------------------------- p3e_ckpt_eval
@contextlib.contextmanager
def _patched_arm_setup(source: str):
    """p3_eval._arm_setup resolves the 50-update config of R0-R2; for P3E it must resolve the run it analyses."""
    orig = PE._arm_setup

    def setup(base, exp, cal):
        arm = exp["arm"]
        if arm not in ARMS_E:
            raise ValueError(f"arm must be one of {ARMS_E}")
        seed = int(exp.get("seed", 42))
        n = len(C.load_split(base, "train"))
        if source == "ext":
            tcfg, name = resolve_ext(base, arm, cal, n, seed), ext_run_name(arm, seed)
        else:
            tcfg = resolve_base(base, arm, cal, n, seed)
            name = base_run_name(arm, seed)
        return arm, C.root(base) / "ext" / (exp.get("run_name") or name) / "run", C.train_fingerprint(tcfg)
    PE._arm_setup = setup
    try:
        yield
    finally:
        PE._arm_setup = orig


CK_EXTRA = {"gate", "source"}


def run_ckpt_eval(cfg: dict, exp: dict, out, log=None, **kw) -> dict:
    """p3_eval.run_ckpt_eval (raw + EMA + same-card Base on the 20 VAL prompts, analysis only) on a P3E run folder.
    `source: ext` (default) or `base` (R3 0-50); a closed gate skips the item."""
    base = TV.formal_base(cfg)
    gate = gate_state(base, exp)
    out = Path(out)
    if gate is not None and not gate["open"]:
        out.mkdir(parents=True, exist_ok=True)
        return _skip_result(exp, out, gate)
    source = exp.get("source", "ext")
    if source not in ("ext", "base"):
        raise ValueError("source must be ext or base")
    e = {k: v for k, v in exp.items() if k not in CK_EXTRA}
    with _patched_arm_setup(source):
        return PE.run_ckpt_eval(cfg, e, out, log, **kw)


# ---------------------------------------------------------------------------------------------------- p3e_test
TEST_KEYS = (PE.TEST_KEYS - {"baselines", "reuse_formal"}) | {"gate", "source", "final"}
TEST_PICKS = ("ema_final", "raw_final", "valsel")


def reached_final(run: Path, candidates=None) -> int | None:
    """The highest candidate update with a complete checkpoint, and no stop rule in the folder."""
    if (run / "P3_STOP.json").is_file():
        return None
    got = [c for c in (candidates or EXT_FINALS) if _has_ckpt(run, c)]
    return max(got) if got else None


def run_test(cfg: dict, exp: dict, out, log=None, *, policy=None, scorer=None, evaluator=None) -> dict:
    """One arm: EMA at the final reached update (100 or 200; `final: 50` for the R3 0-50 run), raw at the same update,
    and the validation-selected EMA checkpoint, on the 100 TEST prompts with the formal test seeds, on this card.
    Record names `<arm>e_<weights>_u<N>` (R3 at 50: `<arm>_<weights>_u50`). B0 is the shared Phase 3 `P3_TEST_B0`."""
    from ext import p3_metrics as PM
    from ext import p3_reward as PR
    bad = sorted(set(exp) - TEST_KEYS)
    if bad:
        raise ValueError(f"{exp.get('id')}: unknown keys {bad}")
    base = _base(cfg)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    gate = gate_state(base, exp)
    if gate is not None and not gate["open"]:
        return _skip_result(exp, out, gate)
    log = log or C.Log(out / "p3e_test.log")
    flags = TV.run_flags(cfg, exp)
    root = C.root(base)
    cal = PR.load_calibration(root / exp["calibration"], exp.get("calibration_sha256"))
    rule = exp.get("seed_rule", "formal_test")
    seed_fn = PE.SEED_RULES[rule]
    rows = C.load_split(base, "test")
    tf = base["train"]["reward"]["text_field"]
    prompts = {r["sample_id"]: {"caption": r["caption"], "gen_prompt": r["gen_prompt"], tf: r[tf]} for r in rows}
    arm, seed = exp["arm"], int(exp.get("seed", 42))
    source = exp.get("source", "ext")
    with _patched_arm_setup(source):
        _, arm_run, fp = PE._arm_setup(base, exp, cal)
    final = exp.get("final", "auto")
    final = reached_final(arm_run) if final == "auto" else (int(final) if _has_ckpt(arm_run, int(final)) and
                                                           not (arm_run / "P3_STOP.json").is_file() else None)
    tag = f"{arm}e" if source == "ext" else arm
    notes, todo = [], []
    if final is None:
        notes.append(f"{arm}: stopped / no checkpoint at the final update -> reported as stopped, no substitute")
        C.write_json(out / "p3e_test_index.json", {"arm": arm, "seed": seed, "stopped": True, "notes": notes})
        return result({"records": 0}, {"records": 0}, [], notes, [out / "p3e_test_index.json"], arm=arm, stopped=True)
    sel = ((C.read_json(arm_run / "p3_val_summary.json") or {}).get("selection_by_final") or {}).get(str(final)) \
        or ((C.read_json(arm_run / "p3_val_summary.json") or {}).get("selection_final") if final == 50 else None)
    picks = list(exp.get("picks") or TEST_PICKS)
    if any(pk not in TEST_PICKS for pk in picks):
        raise ValueError(f"picks must be in {TEST_PICKS}")
    if policy is None:
        from algorithms.policy import build_policy
        policy = build_policy(base)
    TV.reset_policy(policy, base, int(base["train"]["lora"]["init_seed"]))
    gpu = policy.gpu_name()
    for pk in picks:
        if pk == "ema_final":
            todo.append((f"{tag}_ema_u{final}", *PE.checkpoint_weights(arm_run, final, "ema", fp), None))
        elif pk == "raw_final":
            todo.append((f"{tag}_raw_u{final}", *PE.checkpoint_weights(arm_run, final, "raw", fp), None))
        elif not sel or sel.get("round") is None:
            notes.append(f"{arm}: validation-selected checkpoint NA (no candidate)")
        elif int(sel["round"]) == final and "ema_final" in picks:
            notes.append(f"{arm}: validation-selected = EMA u{final} (record shared with ema_final)")
        else:
            st, meta = _weights_any(base, exp, cal, arm_run, fp, source, int(sel["round"]), "ema")
            todo.append((f"{tag}_valsel_ema_u{int(sel['round'])}", st, dict(meta, selection=sel), None))
    if evaluator is None:
        refs = PE.test_refs(base, root / exp["test_refs_dir"] if exp.get("test_refs_dir") else out, rows, prompts, log)
        evaluator = PM.FormalEvaluator(base, refs, log)
    own = scorer is None
    if own:
        scorer = PR.build_scorer(base, cal, mock=flags["mock_rm"])
    test_rows = [{"sample_id": r["sample_id"], "gen_prompt": r["gen_prompt"]} for r in rows]
    index = {"gpu": gpu, "seed_rule": rule, "arm": arm, "seed": seed, "final": final, "source": source,
             "protocol": f"100 TEST prompts, CFG 1, 50 steps, 10 s, seed rule {rule}", "notes": notes, "records": {}}
    try:
        for name, st, meta, clips in todo:
            res = PE._score_set(base, policy, scorer, evaluator, test_rows, prompts, tf, st, out / name, name, seed_fn,
                                log, clips=clips)
            rec = {k: v for k, v in res.items() if k != "per_clip"}
            rec["meta"] = meta
            C.write_json(out / name / "p3_test_record.json", rec)
            index["records"][name] = C.rel(base, out / name / "p3_test_record.json")
            C.write_json(out / "p3e_test_index.json", index)
            log(f"{name}: M3 {res['means']['m3']:.4f} CLAP {res['means']['clap']}")
    finally:
        if own:
            scorer.close()
    C.write_json(out / "p3e_test_index.json", index)
    n = len(todo)
    return result({"records": n, "clips": n * len(rows)}, {"records": n, "clips": n * len(rows)}, [],
                  notes + ["test numbers stay closed until every P3E test item has ended; the 50-update Phase 3 test "
                           "results are never replaced"], [out / "p3e_test_index.json"], gpu=gpu,
                  records=list(index["records"]), final=final)


def _base(cfg: dict) -> dict:
    return TV.formal_base(cfg)


def _weights_any(base, exp, cal, arm_run, fp, source, r, tag):
    """Weights of update r of an extension run. The forked folder holds only the fork-round checkpoint, so an earlier
    validation-selected round is read (read-only) from the 0-50 run folder under that run's own fingerprint."""
    if source == "ext" and not (arm_run / "checkpoints" / T.ckpt_name(r)).is_dir():
        with _patched_arm_setup("base"):
            _, run0, fp0 = PE._arm_setup(base, exp, cal)
        return PE.checkpoint_weights(run0, r, tag, fp0)
    return PE.checkpoint_weights(arm_run, r, tag, fp)


# ---------------------------------------------------------------------------------------------------- p3e_test_stats
STATS_KEYS = {"id", "type", "question", "items", "phase3_items", "references", "test_refs_dir", "minutes_estimate",
              "controller", "expected", "notes"}


def run_test_stats(cfg: dict, exp: dict, out, log=None) -> dict:
    """CPU, analysis of finished test records: paired deltas (prompt bootstrap, 4,000 draws, default_rng(42), FAD with
    1,000 resamples, GQ label vs B0) of every P3E record vs each reference record. `items` are p3e_test items,
    `phase3_items` are read-only Phase 3 items (P3_TEST_B0 and, for the 50-update context, P3_TEST_R*). A reference
    is compared with a record when it is B0 or has the same update number."""
    from ext import p3_metrics as PM
    from ext import score as S
    bad = sorted(set(exp) - STATS_KEYS)
    if bad:
        raise ValueError(f"{exp.get('id')}: unknown keys {bad}")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    log = log or C.Log(out / "p3e_test_stats.log")
    base = _base(cfg)
    root = C.root(base)
    recs, gpus, rules, notes = {}, set(), set(), []

    def load(item, fname):
        idx = C.read_json(root / "ext" / item / fname)
        if not idx:
            notes.append(f"{item}: no test index (item missing / failed / skipped)")
            return
        if idx.get("stopped"):
            notes.append(f"{item}: arm stopped")
            return
        gpus.add(idx["gpu"])
        rules.add(idx.get("seed_rule"))
        for name, rel in idx["records"].items():
            d = (root / rel).parent
            per = C.read_csv(d / "per_clip_p3.csv")
            for x in per:
                for k in list(x):
                    if k not in ("prompt_id", "path", "sha256"):
                        x[k] = float(x[k]) if x[k] not in ("", None) else None
            recs[name] = {"per_clip": per, "dir": d, **C.read_json(root / rel)}
    for it in exp.get("items", []):
        load(it, "p3e_test_index.json")
    for it in exp.get("phase3_items", []):
        load(it, "p3_test_index.json")
    if len(rules) > 1:
        raise RuntimeError(f"test records use several seed rules {sorted(map(str, rules))}")
    if len(gpus) > 1:
        raise RuntimeError(f"test records come from several cards {sorted(gpus)} (one-card rule)")
    rdir = root / (exp.get("test_refs_dir") or f"ext/{(exp.get('phase3_items') or exp['items'])[0]}")
    refs = PM.load_refs(rdir / "test_refs") if (rdir / "test_refs.json").is_file() else None
    if refs is None:
        notes.append("test reference features not found: FAD differences not computed")
    bs = {"seed": 42, "fad_n": 1000}
    comps = {}
    upd = lambda n: n.rsplit("_u", 1)[-1] if "_u" in n else None          # noqa: E731
    for ref_name in exp.get("references", ["B0"]):
        if ref_name not in recs:
            notes.append(f"reference {ref_name} not available")
            continue
        for name, r in recs.items():
            if name == ref_name or (ref_name != "B0" and upd(name) != upd(ref_name)):
                continue
            d = PM.paired_vs(recs[ref_name], r, n_boot=4000, seed=42)
            fa, fb = PE._vggish(r["dir"]), PE._vggish(recs[ref_name]["dir"])
            if refs is not None and fa is not None and fb is not None:
                d["fad_delta"] = S.fad_paired(fa, [x["prompt_id"] for x in r["per_clip"]], fb,
                                              [x["prompt_id"] for x in recs[ref_name]["per_clip"]], refs, bs)
            if ref_name == "B0":
                d["gq"] = M.gq_gate((d.get("clap") or {}).get("ci95"), (d.get("fad_delta") or {}).get("ci95"),
                                    (d.get("kl_passt") or {}).get("ci95"))
            comps[f"{name}__vs__{ref_name}"] = d
    rep = {"gpu": sorted(gpus), "records": sorted(recs), "comparisons": comps, "notes": notes,
           "labels": ["single training seed per record: CIs are prompt uncertainty, not seed variability",
                      "optimised rewards (M3, CE, PQ, AB, R1, R2, R3) are not independent quality evidence",
                      "R3 = Audiobox-only control; P3E is an independent extension study, not the teammate's result"]}
    C.write_json(out / "p3e_test_stats.json", rep)
    return result({"records": len(recs)}, {"records": len(recs)}, [], notes, [out / "p3e_test_stats.json"])
