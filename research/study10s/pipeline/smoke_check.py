"""Checks and smoke_report.json of the phase-22 M3 real-model smoke (CPU only; torch for reading the checkpoints).
Phase 22 = the phase-20c smoke_check.py with the reward changed from the old AIME-MERT RM (REFERENCE_ONLY) to the frozen M3
(MAIN, subprocess transport): the check rm_reference_only became rm_main_m3_frozen (name, MAIN, weights sha256, adapter
info == FREEZE.json adapter_info apart from the transport fields, subprocess transport) and m3_rewards_finite (every
logged R_mean and per-bin reward of every run finite, 10 bins).  Resume test, abort guard, credit-off, holdout, VRAM and
timing checks are the phase-20c ones (v2 rules: A3 8 / A1 16 optimizer steps, grad tol 1 % / 20 %).  Still NOT A RESULT.

usage: python -B smoke_check.py compare --out OUT --gcca GCCA_ROOT --bundle BUNDLE --steps STEPS.json --job JOB
  JOB = t22_m3smoke_a3 (arm A3) or t22_m3smoke_a1 (arm A1); one arm per job.
  OUT = <results>/study10s/smoke/<JOB> (written by launch.py).  Writes OUT/smoke_report.json.
Abort guard: armed = the full / resume run configs carry abort_reference_deviation 0.05 and abort_window_updates 20 and
every logged reference_deviation is finite; fires = the SMOKE_<arm>_abortprobe run (threshold 0.0, window 2, set in
memory by smoke_step --abort-probe) has train.py's abort.json with those values, stopped at abort.json's update (< 6)
with exactly that many finite log rows.

Resume test (per arm; DESIGN_P20C_RESUME_TEST.md section 2 with the section 2a amendments; replaces phase 20's resume_parity).
Runs: F = SMOKE_<arm>_full (0 -> 8); U = the uninterrupted SMOKE_<arm>_resume run (0 -> 8), archived by launch.py as
SMOKE_<arm>_uninterrupted after smoke_step saved train.py's own update-4 state object as checkpoints/SMOKE_<arm>_resume_u4.pt;
R = SMOKE_<arm>_resume resumed from that snapshot in a fresh process (4 -> 8).
EXACT = rollout and reward fields of a log row: prompt_id, R_mean, r, global_advantage, generated_samples, latent_shape
(compared bitwise as JSON text).  All six items must hold:
  1 forward_deterministic_u1   F row 1 and U row 1 agree on every EXACT field (precondition; if it fails the reason is
                               "sampling not deterministic; resume test invalid")
  2 resume_exact_u5            U row 5 and R row 5 agree on every EXACT field (same theta4, old4, RNG and prompt schedule)
  3 rows_1_4_kept              rows 1..4 of SMOKE_<arm>_resume/train_log.jsonl equal U rows 1..4 exactly (every field)
  4 grad_u5_close              |gn_U5 - gn_R5| <= GRAD_TOL[arm] x gn_U5   (A3 1e-2, A1 0.2; section 2a A-B2)
  5 optimizer_continued        every AdamW param-state step of R's final state.pt equals U's and OPT_STEPS[arm]
                               (8 x optimizer steps per update: A3 8, A1 16 since ddpo_passes = 2; section 2a A-B1); every LoRA
                               parameter has an optimizer state
  6 resume_within_rerun_noise  ||theta_U8 - theta_R8||_2 <= ||theta_F8 - theta_U8||_2 (Frobenius norm over all LoRA
                               tensors 'current', float64); if the right side is 0 the left must be bitwise 0
Diagnostics (reported, not gating): phase 20's max-|diff| numbers at u8 (F vs R, with movement scale max |lora_B|) and
u4 (F milestone vs U snapshot), max-|diff| versions of item 6, the 'old'-state and AdamW-moment diffs U vs R at u8, the
first divergent log rows (F vs U, U vs R; timing fields excluded), the u1 and u5 relative gradient-norm spreads.
NaN: every tensor of the three final checkpoints and the snapshot (LoRA, old, AdamW) and every number of every log row
must be finite.
Temporal credit off: temporal_weight_sd and local_advantage_rms are 0 in every row, 10 constant reward bins per clip,
lambda_local 0 in the run record; A1 additionally ddpo_effective_lambda 0 in every row.
NOT A RESULT: an engineering smoke with the real M3 reward, labelled M3_REAL_MODEL_SMOKE.
"""
import argparse
import ast
import hashlib
import json
import math
import pickle
import re
import statistics
import sys
from pathlib import Path

JOBS = {"t22_m3smoke_a3": "A3", "t22_m3smoke_a1": "A1", "t22_m3smoke_a3_r2": "A3", "t22_m3smoke_a1_r2": "A1"}  # 22b retries
ABORT_ARMED = (0.05, 20)                 # study configs: abort_reference_deviation, abort_window_updates
PROBE = {"threshold": 0.0, "window_updates": 2, "updates": 6}
LABEL = "M3_REAL_MODEL_SMOKE"
DEVICE = "NVIDIA GeForce RTX 5070 Ti"
M3_SHA256 = "07e44165321f00bb3d8dfe221d4ee342739929268a2a42504bde9294c9a070aa"   # FREEZE.json weights_sha256
ARMS = {"A3": {"lr": 4e-5, "method": "standard"}, "A1": {"lr": 3e-4, "method": "ddpo"}}
UPDATES, CHECKPOINT_AT = 8, 4
RESUME_ROW = CHECKPOINT_AT + 1           # the first update the resumed process computes (u5)
EXACT = ("prompt_id", "R_mean", "r", "global_advantage", "generated_samples", "latent_shape")   # rollout + reward fields
OPT_STEPS = {"A3": 8, "A1": 16}          # AdamW steps at update 8 = 8 x steps per update (A1: ddpo_passes 2), section 2a A-B1
GRAD_TOL = {"A3": 1e-2, "A1": 0.2}       # item 4 relative tolerance per arm, section 2a A-B2
INVALID = "sampling not deterministic; resume test invalid"
PARITY_TOL_REL = 0.01                    # phase 20's rule, reported as a diagnostic only
PARTS = ["full", "uninterrupted", "resume", "abortprobe"]
LATENT_SHAPE = [1, 250, 64]          # 10 s x 25 latent frames/s, 64 channels
BINS = 10
TIME_KEYS = {"update_seconds", "elapsed_seconds", "peak_vram_gib"}
TRAIN_POOL = "study10s_train_instr_v2"                       # train10 (filter v2): instrumental subset of policy_train
TRAIN_INSTR_IDS_SHA256 = "0999dc1c8184a83f65a98f4c5ec16e1786c296d024acd0ba102e432c2acfdea3"
TRAIN_INSTR_N = 1314
TRAIN_INSTR_FILE_SHA256 = "5b66cee2fbe2e53200f999a55d41dd42155b122b6c2ba10d706a3b5002bace22"   # = train10's pin
# policy_train is read by train10 to derive the pool; gradient_eval only by train.py's leakage assert
ALLOWED_MANIFESTS = {"policy_train.json", "gradient_eval.json", f"{TRAIN_POOL}.json"}
# train10 writes the pool atomically through <pool>.json.<pid>.tmp + os.replace (train10.py:226-228); the audit hook sees
# that open, so exactly this temporary name is allowed as well (review F1)
POOL_TMP = re.compile(rf"^{re.escape(TRAIN_POOL)}\.json\.\d+\.tmp$")
DDPO_PARITY_LIMIT = 1e-2


def tag(arm, kind):
    return f"SMOKE_{arm}_{kind}"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def reviewed_sources(bundle):
    """REVIEWED_SOURCES of the bundle's train10.py, read without importing it."""
    tree = ast.parse((Path(bundle) / "train" / "train10.py").read_text(encoding="utf-8"))
    return next(ast.literal_eval(n.value) for n in tree.body
                if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "REVIEWED_SOURCES")


def rows_of(run):
    path = Path(run) / "train_log.jsonl"
    if not path.is_file():
        return []
    return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines() if s.strip()]


def strip(row):
    return {k: v for k, v in row.items() if k not in TIME_KEYS and not k.startswith("time_")}


def numbers(value):
    if isinstance(value, bool) or value is None:
        return
    if isinstance(value, (int, float)):
        yield float(value)
    elif isinstance(value, dict):
        for v in value.values():
            yield from numbers(v)
    elif isinstance(value, (list, tuple)):
        for v in value:
            yield from numbers(v)


def nonfinite_rows(rows):
    return sum(not math.isfinite(x) for r in rows for x in numbers(r))


def tensors(value):
    import torch
    if torch.is_tensor(value):
        yield value
    elif isinstance(value, dict):
        for v in value.values():
            yield from tensors(v)
    elif isinstance(value, (list, tuple)):
        for v in value:
            yield from tensors(v)


def nonfinite_state(state):
    """Non-finite elements in the LoRA ('current'), 'old' and optimizer tensors of a train.py checkpoint."""
    import torch
    n = 0
    for part in ("current", "old", "optimizer"):
        for t in tensors(state.get(part)):
            if t.is_floating_point():
                n += int((~torch.isfinite(t)).sum())
    return n


def tensor_diff(a, b):
    """(bitwise_equal, max_abs_diff) over two dicts of tensors with identical keys and shapes."""
    import torch
    if set(a) != set(b):
        return False, math.inf
    equal, worst = True, 0.0
    for k in sorted(a):
        x, y = a[k], b[k]
        if x.shape != y.shape or x.dtype != y.dtype:
            return False, math.inf
        if not torch.equal(x, y):
            equal = False
            d = (x.double() - y.double()).abs().max().item()
            worst = max(worst, d if math.isfinite(d) else math.inf)
    return equal, worst


def optimizer_diff(a, b):
    """max |diff| over the AdamW moment tensors of two optimizer state_dicts (inf if their layout differs)."""
    sa, sb = a.get("state", {}), b.get("state", {})
    if set(sa) != set(sb):
        return False, math.inf
    equal, worst = True, 0.0
    for k in sa:
        ta = {n: v for n, v in sa[k].items() if hasattr(v, "shape") and v.dim() > 0}
        tb = {n: v for n, v in sb[k].items() if hasattr(v, "shape") and v.dim() > 0}
        e, w = tensor_diff(ta, tb)
        equal, worst = equal and e, max(worst, w)
    return equal, worst


def movement_scale(current):
    """max |lora_B| (lora_B is initialised to exactly 0), i.e. the largest parameter movement of the run."""
    bs = [v.abs().max().item() for k, v in current.items() if "lora_B" in k]
    if not bs:
        raise ValueError("no lora_B tensors in the checkpoint")
    return max(bs)


def canon(value):
    """JSON text of a value: the bitwise comparison of log values (-0.0 != 0.0, 1 != 1.0)."""
    return json.dumps(value, sort_keys=True)


def row_at(rows, update):
    hit = [r for r in rows if isinstance(r, dict) and r.get("update") == update]
    return hit[0] if len(hit) == 1 else None


def exact_compare(a, b, fields=EXACT):
    """(equal, differing fields, missing fields) of two log rows over the EXACT fields."""
    if not isinstance(a, dict) or not isinstance(b, dict):
        return False, [], list(fields)
    missing = [f for f in fields if f not in a or f not in b]
    differ = [f for f in fields if f in a and f in b and canon(a[f]) != canon(b[f])]
    return not missing and not differ, differ, missing


def step_count(state):
    """The AdamW 'step' shared by every param state of a train.py checkpoint as an int, else None (no state, a missing
    step, differing or non-integral steps); plus the number of param states."""
    import torch
    states = state["optimizer"].get("state", {})
    vals = {float(v["step"].item()) if torch.is_tensor(v.get("step")) else v.get("step") for v in states.values()}
    one = next(iter(vals)) if len(vals) == 1 else None
    ok = type(one) in (int, float) and math.isfinite(one) and float(one).is_integer()
    return (int(one) if ok else None), len(states)


def frobenius(a, b):
    """(||a - b||_2 over every tensor in float64, bitwise_equal); (inf, False) if keys, shapes or dtypes differ."""
    import torch
    if set(a) != set(b):
        return math.inf, False
    total, equal = 0.0, True
    for k in sorted(a):
        x, y = a[k], b[k]
        if x.shape != y.shape or x.dtype != y.dtype:
            return math.inf, False
        if not torch.equal(x, y):
            equal = False
            total += float((x.double() - y.double()).square().sum())
    return (math.sqrt(total) if math.isfinite(total) else math.inf), equal


def rel(a, b):
    """|a - b| / a for a finite positive reference a and a finite b, else None."""
    ok = all(type(x) in (int, float) and math.isfinite(x) for x in (a, b)) and a > 0
    return abs(a - b) / a if ok else None


def resume_test(arm, full, unint, resume, s_full, s_unint, s_res, m4_full, snap4):
    """Items 1-6 (module docstring) and the diagnostics.  full / unint / resume = log rows of F, U (the archive
    SMOKE_<arm>_uninterrupted) and SMOKE_<arm>_resume after R; s_* = their final state.pt (update 8); m4_full = F's
    update-4 milestone; snap4 = U's update-4 snapshot."""
    fin = lambda x: x if x is None or math.isfinite(x) else None  # noqa: E731 - JSON cannot carry inf
    eq1, d1, m1 = exact_compare(row_at(full, 1), row_at(unint, 1))
    u5, r5 = row_at(unint, RESUME_ROW), row_at(resume, RESUME_ROW)
    eq5, d5, m5 = exact_compare(u5, r5)
    head = list(range(1, CHECKPOINT_AT + 1))
    kept = len(unint) >= CHECKPOINT_AT and len(resume) >= CHECKPOINT_AT and \
        [r.get("update") for r in resume[:CHECKPOINT_AT]] == head and [r.get("update") for r in unint[:CHECKPOINT_AT]] == head \
        and [canon(r) for r in resume[:CHECKPOINT_AT]] == [canon(r) for r in unint[:CHECKPOINT_AT]]
    g_u, g_r = (u5 or {}).get("gradient_norm"), (r5 or {}).get("gradient_norm")
    g_rel = rel(g_u, g_r)
    grad_ok = g_rel is not None and g_rel <= GRAD_TOL[arm]
    (n_r, k_r), (n_u, k_u) = step_count(s_res), step_count(s_unint)
    opt_ok = n_r is not None and n_r == n_u == OPT_STEPS[arm] and k_r == k_u == len(s_res["current"]) > 0
    resume_norm, resume_bitwise = frobenius(s_unint["current"], s_res["current"])
    rerun_norm, rerun_bitwise = frobenius(s_full["current"], s_unint["current"])
    norm_ok = math.isfinite(resume_norm) and math.isfinite(rerun_norm) and \
        ((rerun_norm > 0 and resume_norm <= rerun_norm) or (rerun_norm == 0 and resume_bitwise))
    items = {"forward_deterministic_u1": eq1, "resume_exact_u5": eq5, "rows_1_4_kept": kept, "grad_u5_close": grad_ok,
             "optimizer_continued": opt_ok, "resume_within_rerun_noise": norm_ok}
    u8_bitwise, u8_worst = tensor_diff(s_full["current"], s_res["current"])
    scale = movement_scale(s_full["current"])
    u4_bitwise, u4_worst = tensor_diff(m4_full["current"], snap4["current"])
    ur_bitwise, ur_worst = tensor_diff(s_unint["current"], s_res["current"])
    fu_bitwise, fu_worst = tensor_diff(s_full["current"], s_unint["current"])
    old_bitwise, old_worst = tensor_diff(s_unint["old"], s_res["old"])
    opt_bitwise, opt_worst = optimizer_diff(s_unint["optimizer"], s_res["optimizer"])
    g_f1, g_u1 = (row_at(full, 1) or {}).get("gradient_norm"), (row_at(unint, 1) or {}).get("gradient_norm")
    return {"rule": "items 1-6 of DESIGN_P20C_RESUME_TEST.md (2, 2a): EXACT rows u1 F=U and u5 U=R, rows 1..4 kept, "
                    "|gn_U5-gn_R5| <= tol x gn_U5, AdamW steps R = U = 8 x steps/update, ||U8-R8|| <= ||F8-U8||",
            **items, "pass": all(items.values()), "reason": None if eq1 else INVALID,
            "exact_fields": list(EXACT), "u1_differing": d1, "u1_missing": m1, "u5_differing": d5, "u5_missing": m5,
            "optimizer_steps": [n_r, n_u], "optimizer_steps_expected": OPT_STEPS[arm], "optimizer_param_states": [k_r, k_u],
            "lora_tensors": len(s_res["current"]),
            "grad_u5": {"gn_U5": g_u, "gn_R5": g_r, "rel_diff": g_rel, "tolerance_rel": GRAD_TOL[arm], "pass": grad_ok},
            "norms": {"resume_norm": fin(resume_norm), "rerun_norm": fin(rerun_norm), "resume_bitwise": resume_bitwise,
                      "rerun_bitwise": rerun_bitwise, "pass": norm_ok},
            "diagnostics": {
                "u8_full_vs_resume": {"bitwise_equal": u8_bitwise, "max_abs_diff": fin(u8_worst), "movement_scale": fin(scale),
                                      "phase20_rule_pass": bool(u8_bitwise or (math.isfinite(u8_worst) and scale > 0 and
                                                                               u8_worst <= PARITY_TOL_REL * scale))},
                "u4_full_milestone_vs_snapshot": {"bitwise_equal": u4_bitwise, "max_abs_diff": fin(u4_worst),
                                                  "updates": [int(m4_full["updates"]), int(snap4["updates"])]},
                "u8_uninterrupted_vs_resume_max_abs_diff": fin(ur_worst), "u8_uninterrupted_vs_resume_bitwise": ur_bitwise,
                "u8_full_vs_uninterrupted_max_abs_diff": fin(fu_worst), "u8_full_vs_uninterrupted_bitwise": fu_bitwise,
                "old_state_u_vs_r_bitwise": old_bitwise, "old_state_u_vs_r_max_abs_diff": fin(old_worst),
                "adamw_moments_u_vs_r_bitwise": opt_bitwise, "adamw_moments_u_vs_r_max_abs_diff": fin(opt_worst),
                "snapshot_optimizer_steps": step_count(snap4)[0],
                "first_divergent_row_full_vs_uninterrupted": logs_compare(full, unint)["first_divergent_update"],
                "first_divergent_row_uninterrupted_vs_resume": logs_compare(unint, resume)["first_divergent_update"],
                "grad_u1_rel_spread_full_vs_uninterrupted": rel(g_f1, g_u1),
                "grad_u5_rel_spread_uninterrupted_vs_resume": g_rel}}


def logs_compare(full, resume):
    a, b = [strip(r) for r in full], [strip(r) for r in resume]
    first = next((i + 1 for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
    if first is None and len(a) != len(b):
        first = min(len(a), len(b)) + 1
    dr = [abs(x["R_mean"] - y["R_mean"]) for x, y in zip(full, resume) if "R_mean" in x and "R_mean" in y]
    return {"logs_identical": first is None, "first_divergent_update": first, "max_abs_R_mean_diff": max(dr) if dr else None}


def credit(rows, cfg, arm):
    out = {"temporal_weight_sd_max": max((r["temporal_weight_sd"] for r in rows), default=None),
           "local_advantage_rms_max": max((r["local_advantage_rms"] for r in rows), default=None),
           "bins": sorted({len(x) for r in rows for x in r["r"]}),
           "bins_constant": all(len(set(x)) == 1 for r in rows for x in r["r"]),
           "lambda_local": cfg.get("lambda_local"), "method": cfg.get("method"),
           "effective_lambda": sorted({r.get("ddpo_effective_lambda") for r in rows}, key=str) if arm == "A1" else None}
    out["credit_off"] = bool(rows) and out["temporal_weight_sd_max"] == 0 and out["local_advantage_rms_max"] == 0 and \
        out["bins"] == [BINS] and out["bins_constant"] and out["lambda_local"] == 0.0 and \
        out["method"] == ARMS[arm]["method"] and (arm != "A1" or out["effective_lambda"] == [0.0])
    return out


def ddpo(rows):
    kl = [r.get("ddpo_reference_transition_kl") for r in rows]
    clip = [r.get("ddpo_clip_fraction") for r in rows]
    parity_max = max((r.get("ddpo_rollout_parity_max", math.inf) for r in rows), default=math.inf)
    return {"transition_kl": kl, "clip_fraction": clip,
            "transition_kl_max": max(kl) if kl and None not in kl else None,
            "clip_fraction_max": max(clip) if clip and None not in clip else None,
            "rollout_parity_max": parity_max if math.isfinite(parity_max) else None,
            "first_pass_logratio_max": max((r.get("ddpo_first_pass_logratio_max", 0) for r in rows), default=None),
            "kl_in_reference_deviation": bool(rows) and all(r.get("reference_deviation") == r.get("ddpo_reference_transition_kl")
                                                            for r in rows),
            "optimizer_updates": rows[-1].get("optimizer_updates") if rows else None}


def load(path):
    import torch
    return torch.load(path, map_location="cpu", weights_only=False)


def json_of(path):
    p = Path(path)
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}


def snapshot_chain(out, arm, steps, rewind):
    """True if the update-4 snapshot is the one smoke_step saved from the uninterrupted process (its record: taken,
    update 4, sha256), the rewind installed exactly it as SMOKE_<arm>_resume/state.pt, and the archive still holds the
    uninterrupted run's u8 state."""
    snap = Path(out) / "checkpoints" / f"{tag(arm, 'resume')}_u{CHECKPOINT_AT}.pt"
    rec = next((s.get("record", {}) for s in steps if s.get("arm") == arm and s.get("part") == "uninterrupted"), {})
    sn, rw = rec.get("snapshot") or {}, rewind or {}
    arch = Path(out) / "tree" / "results" / tag(arm, "uninterrupted") / "state.pt"
    if not snap.is_file() or not arch.is_file():
        return False
    h = sha(snap)
    return sn.get("taken") is True and sn.get("updates") == CHECKPOINT_AT and sn.get("sha256") == h and \
        rw.get("ok") is True and rw.get("snapshot_sha256") == h and rw.get("resume_state_sha256_after_rewind") == h and \
        rw.get("u8_state_sha256") == sha(arch)


def arm_report(out, arm, steps, sources, rewind=None):
    """Every measurement and check of one arm.  Missing files make the checks fail (they never raise)."""
    tree = Path(out) / "tree" / "results"
    full_dir, un_dir, res_dir = tree / tag(arm, "full"), tree / tag(arm, "uninterrupted"), tree / tag(arm, "resume")
    full, unint, resume = rows_of(full_dir), rows_of(un_dir), rows_of(res_dir)
    rec_full, rec_un, rec_res = (json_of(d / "manifest.json") for d in (full_dir, un_dir, res_dir))
    cfg = rec_full.get("config", {})
    mine = [s for s in steps if s.get("arm") == arm]
    upd = [r["update_seconds"] for r in full]
    vram = [r["peak_vram_gib"] for r in full + unint + resume]
    reserved = [s["record"].get("max_memory_reserved_gib") for s in mine if s.get("record", {}).get("max_memory_reserved_gib")]
    load_est = []
    for s in mine:
        run_rows = {"full": full, "uninterrupted": unint,
                    "resume": [r for r in resume if r.get("update", 0) > CHECKPOINT_AT]}.get(s.get("part"))
        if run_rows is not None and s.get("record", {}).get("ok") and s.get("wall_seconds"):
            load_est.append(round(s["wall_seconds"] - sum(r["update_seconds"] for r in run_rows), 1))
    rep = {"method": ARMS[arm]["method"], "lr": ARMS[arm]["lr"],
           "tags": [tag(arm, "full"), tag(arm, "resume"), tag(arm, "uninterrupted")],
           "updates_full": len(full), "updates_uninterrupted": len(unint), "updates_resume": len(resume),
           "peak_vram_gib": max(vram) if vram else None, "peak_reserved_gib": max(reserved) if reserved else None,
           "seconds_per_update_median": statistics.median(upd) if upd else None,
           "seconds_per_update_mean": statistics.fmean(upd) if upd else None,
           "seconds_per_update_median_excl_first": statistics.median(upd[1:]) if len(upd) > 1 else None,
           "process_seconds": {s["part"]: s.get("wall_seconds") for s in mine},
           "process_overhead_seconds": load_est,
           "latent_shape": full[0]["latent_shape"] if full else None,
           "R_mean_full": [r["R_mean"] for r in full], "reference_deviation_full": [r.get("reference_deviation") for r in full],
           "gradient_norm_full": [r.get("gradient_norm") for r in full],
           "gradient_norm_uninterrupted": [r.get("gradient_norm") for r in unint],
           "gradient_norm_resume": [r.get("gradient_norm") for r in resume],
           "ddpo": ddpo(full) if arm == "A1" else None}
    every = full + unint + resume
    rep["m3_R_mean_range"] = [min((r["R_mean"] for r in every), default=None), max((r["R_mean"] for r in every), default=None)]
    rep["credit"] = credit(every, cfg, arm) if full and unint and resume else {"credit_off": False}
    rep["logs"] = {"full_vs_uninterrupted": logs_compare(full, unint), "uninterrupted_vs_resume": logs_compare(unint, resume)}
    nan = nonfinite_rows(full) + nonfinite_rows(unint) + nonfinite_rows(resume)
    try:
        s_full, s_un, s_res = (load(d / "state.pt") for d in (full_dir, un_dir, res_dir))
        m4 = load(full_dir / "milestones" / f"update_{CHECKPOINT_AT:04d}.pt")
        snap = load(Path(out) / "checkpoints" / f"{tag(arm, 'resume')}_u{CHECKPOINT_AT}.pt")
        rep["resume_test"] = resume_test(arm, full, unint, resume, s_full, s_un, s_res, m4, snap)
        nan += nonfinite_state(s_full) + nonfinite_state(s_un) + nonfinite_state(s_res) + nonfinite_state(snap)
        rep["checkpoint_updates"] = {"full": s_full["updates"], "uninterrupted": s_un["updates"], "resume": s_res["updates"],
                                     "u4_snapshot": snap["updates"], "u4_milestone": m4["updates"]}
    except (OSError, KeyError, ValueError, RuntimeError, EOFError, TypeError, AttributeError, pickle.UnpicklingError) as exc:
        rep["resume_test"] = {"pass": False, "reason": "checkpoints missing or unreadable",
                              "error": f"{type(exc).__name__}: {exc}"[:500]}
        rep["checkpoint_updates"] = None
    rep["nonfinite_count"] = nan
    rep["nan_free"] = nan == 0 and bool(full) and bool(unint) and bool(resume)
    reviewed = {k: v for k, v in sources.items()}
    side = json_of(full_dir / "study10s_reward.json")
    adapter = cfg.get("reward_adapter", {})
    runs = (full_dir, un_dir, res_dir)
    c = {"updates_full_8": len(full) == UPDATES, "updates_uninterrupted_8": len(unint) == UPDATES,
         "updates_resume_8": len(resume) == UPDATES,
         "summary_complete": all(json_of(d / "summary.json").get("complete") is True for d in runs),
         "no_abort": not any((d / "abort.json").exists() for d in runs),
         "checkpoint_at_4_then_resumed": rep["checkpoint_updates"] == {"full": UPDATES, "uninterrupted": UPDATES,
                                                                       "resume": UPDATES, "u4_snapshot": CHECKPOINT_AT,
                                                                       "u4_milestone": CHECKPOINT_AT},
         "resumed_from_uninterrupted_u4_snapshot": snapshot_chain(out, arm, steps, rewind),
         "resume_test": rep["resume_test"].get("pass") is True,
         "nan_free": rep["nan_free"], "credit_off": rep["credit"]["credit_off"] is True,
         "latent_shape_10s": rep["latent_shape"] == LATENT_SHAPE,
         "duration_10_group_4": cfg.get("duration") == 10.0 and cfg.get("group_size") == 4,
         "prompt_pool_train_instr": cfg.get("prompt_pool") == TRAIN_POOL and cfg.get("validation_pool") == "gradient_eval",
         "instrumental_conditioning": cfg.get("instrumental") is True and cfg.get("lyrics") == "[Instrumental]",
         "source_pin": bool(rec_full) and all(r.get("source_hashes") == reviewed for r in (rec_full, rec_un, rec_res))
                       and side.get("wrapper", {}).get("source_drift") == [],
         "rm_main_m3_frozen": adapter.get("name") == "team_m3_robust_rm" and adapter.get("label") == "MAIN"
                              and adapter.get("weights_sha256") == M3_SHA256 and m3_info_ok(adapter, bundle_of(out))
                              and all(r.get("config", {}).get("reward_adapter") == adapter for r in (rec_un, rec_res)),
         "m3_rewards_finite": bool(every) and all(type(r.get("R_mean")) in (int, float) and math.isfinite(r["R_mean"])
                                                  and isinstance(r.get("r"), list) and len(r["r"]) == 4
                                                  and all(isinstance(x, list) and len(x) == BINS and
                                                          all(type(v) in (int, float) and math.isfinite(v) for v in x)
                                                          for x in r["r"]) for r in every),
         "gpu": all(r.get("gpu") == DEVICE for r in (rec_full, rec_un, rec_res)),
         "vram_and_timing_recorded": rep["peak_vram_gib"] is not None and rep["seconds_per_update_median"] is not None}
    if arm == "A1":
        d = rep["ddpo"]
        c["ddpo_rollout_parity"] = d["rollout_parity_max"] is not None and d["rollout_parity_max"] <= DDPO_PARITY_LIMIT
        c["ddpo_kl_logged_as_reference_deviation"] = d["kl_in_reference_deviation"]
        c["ddpo_kl_and_clip_recorded"] = len(d["transition_kl"]) == UPDATES and None not in d["transition_kl"] \
            and None not in d["clip_fraction"]
    rep["abort_guard"] = abort_guard(out, arm, cfg, rec_res.get("config", {}), every)
    c["abort_guard_armed"] = rep["abort_guard"]["armed"]
    c["abort_guard_fires"] = rep["abort_guard"]["fires"]
    rep["checks"] = c
    return rep, [(full, unint, rec_full), ([], resume, rec_res), ([], [], rec_un)]


BUNDLE_OF = {}


def bundle_of(out):
    return BUNDLE_OF.get("bundle")


def m3_info_ok(adapter, bundle):
    """adapter info in the run config == FREEZE.json adapter_info apart from server / transport (t22common.info_problems)."""
    if bundle is None:
        return False
    sys.path.insert(0, str(bundle))
    import t22common
    return not t22common.info_problems(adapter)


def abort_guard(out, arm, cfg_full, cfg_res, rows):
    probe_dir = Path(out) / "tree" / "results" / tag(arm, "abortprobe")
    probe_rows, ab = rows_of(probe_dir), json_of(probe_dir / "abort.json")
    probe_cfg = json_of(probe_dir / "manifest.json").get("config", {})
    devs = [r.get("reference_deviation") for r in rows]
    armed = all((c.get("abort_reference_deviation"), c.get("abort_window_updates")) == ABORT_ARMED for c in (cfg_full, cfg_res)) \
        and bool(devs) and all(type(x) in (int, float) and math.isfinite(x) for x in devs)
    upd = ab.get("update")
    fires = ab.get("reason") == "reference_deviation" and ab.get("threshold") == PROBE["threshold"] and \
        ab.get("window_updates") == PROBE["window_updates"] and type(upd) is int and PROBE["window_updates"] <= upd < PROBE["updates"] \
        and [r.get("update") for r in probe_rows] == list(range(1, upd + 1)) and nonfinite_rows(probe_rows) == 0 and \
        (probe_cfg.get("abort_reference_deviation"), probe_cfg.get("abort_window_updates")) == (PROBE["threshold"], PROBE["window_updates"])
    return {"armed": armed, "fires": fires, "armed_config": list(ABORT_ARMED), "probe": PROBE, "probe_abort": ab,
            "probe_rows": len(probe_rows), "probe_reference_deviation": [r.get("reference_deviation") for r in probe_rows],
            "note": "fires = train.py's own abort rule on the real model with a probe threshold; armed = the study runs carry "
                    "the 0.05 / 20 guard; no claim that a healthy run would or would not abort"}


def holdout(gcca, runs, steps):
    pdir = Path(gcca) / "data" / "manifests" / "prompts"
    train = json.loads((pdir / "policy_train.json").read_text(encoding="utf-8"))
    dev = json.loads((pdir / "gradient_eval.json").read_text(encoding="utf-8"))
    pool_path = pdir / f"{TRAIN_POOL}.json"
    pool = json.loads(pool_path.read_text(encoding="utf-8")) if pool_path.is_file() else []
    pool_ids_sha = hashlib.sha256("\n".join(p["example_id"] for p in pool).encode()).hexdigest()
    train_ids, dev_ids, pool_ids = {p["example_id"] for p in train}, {p["example_id"] for p in dev}, {p["example_id"] for p in pool}
    used = sorted({r["prompt_id"] for full, resume, _ in runs for r in full + resume})
    opened = sorted({m for s in steps for m in s.get("record", {}).get("prompt_manifests_opened", [])})
    refused = [p for s in steps for p in s.get("record", {}).get("frozen_candidate_list_refused", [])]
    psha = sha(pool_path) if pool_path.is_file() else None
    file_pinned = psha == TRAIN_INSTR_FILE_SHA256
    return {"prompt_pool": TRAIN_POOL, "prompt_ids_used": used,
            "train_instr_pool_pinned": pool_ids_sha == TRAIN_INSTR_IDS_SHA256 and len(pool) == TRAIN_INSTR_N
                                       and pool_ids <= train_ids and file_pinned,
            "train_prompts_train_instr_only": bool(used) and set(used) <= pool_ids,
            "train_prompts_disjoint_from_gradient_eval": not (set(used) & dev_ids),
            "record_prompt_sha256_is_train_instr": psha is not None and all(rec.get("prompt_sha256") == psha for _, _, rec in runs),
            "prompt_manifests_opened": opened,
            "manifests_allowed": all(n in ALLOWED_MANIFESTS or POOL_TMP.match(n) for n in opened),
            "frozen_candidate_list_opened": bool(refused) or "frozen_candidate_list.json" in opened,
            "note": "training prompts = study10s_train_instr_v2 (instrumental_filter_v2 subset of policy_train, derived by "
                    "train10 v2 into the run's gcca_view); gradient_eval.json is read only by train.py's prompt-leakage "
                    "assert (train.py:417-419); dev panels / frozen_candidate_list are not touched"}


def build(out, gcca, bundle, steps_info, job):
    arm_of = JOBS[job]
    BUNDLE_OF["bundle"] = Path(bundle)
    sources = reviewed_sources(bundle)
    steps = steps_info.get("steps", [])
    for s in steps:
        s["record"] = json_of(s["record_path"]) if s.get("record_path") else {}
    arms, runs = {}, []
    for arm in (arm_of,):
        arms[arm], run = arm_report(out, arm, steps, sources, steps_info.get("rewind"))
        runs.extend(run)
    h = holdout(gcca, runs, steps)
    checks = {"all_steps_ok": bool(steps) and [s.get("part") for s in steps] == PARTS and
                              all(s.get("rc") == 0 and s.get("record", {}).get("ok") for s in steps),
              "rewind_ok": (steps_info.get("rewind") or {}).get("ok") is True,
              "no_timeout": not steps_info.get("timed_out"),
              "trainer_tree_pinned": steps_info.get("trainer_pin_ok") is True,
              "holdout_train_instr_only": h["train_instr_pool_pinned"] and h["train_prompts_train_instr_only"]
                                          and h["train_prompts_disjoint_from_gradient_eval"]
                                          and h["record_prompt_sha256_is_train_instr"],
              "holdout_manifests_allowed": h["manifests_allowed"] and not h["frozen_candidate_list_opened"]}
    reasons = [f"{arm}: {k}" for arm in (arm_of,) for k, v in arms[arm]["checks"].items() if v is not True] + \
              [k for k, v in checks.items() if v is not True]
    return {"job": job, "arm": arm_of, "label": LABEL, "result": "NOT_A_RESULT",
            "scope": "engineering smoke of the 10-s training wrapper with the M3 reward on the real ACE-Step model; no result",
            "verdict": "SMOKE_PASS" if not reasons else "SMOKE_FAIL", "reasons": reasons,
            "gpu": DEVICE, "duration_s": 10.0, "group_size": 4, "seed": 42, "updates": UPDATES, "checkpoint_at": CHECKPOINT_AT,
            "resume_test_design": "DESIGN_P20C_RESUME_TEST.md sections 2 and 2a", "exact_fields": list(EXACT),
            "optimizer_steps_expected": OPT_STEPS[arm_of], "grad_tolerance_rel": GRAD_TOL[arm_of],
            "rm": {"adapter": "TeamRMSubprocess", "label": "MAIN", "role": LABEL, "weights_sha256": M3_SHA256,
                   "note": "frozen M3 (gate NOT_ACCEPTED; licence fields pending), subprocess transport; smoke only"},
            "trainer_sources": sources, "arms": arms, "holdout": h, "checks": checks,
            "steps": [{k: s.get(k) for k in ("arm", "part", "tag", "rc", "wall_seconds", "timeout", "skipped")} for s in steps],
            "rewind": steps_info.get("rewind"),
            "elapsed_seconds": steps_info.get("elapsed_seconds")}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cmd", choices=["compare"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--gcca", type=Path, required=True)
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--steps", type=Path, required=True)
    ap.add_argument("--job", required=True, choices=sorted(JOBS))
    a = ap.parse_args(argv)
    report = build(a.out, a.gcca, a.bundle, json_of(a.steps), a.job)
    tmp = a.out / "smoke_report.json.next"
    tmp.write_text(json.dumps(report, indent=1, allow_nan=False), encoding="utf-8")
    tmp.replace(a.out / "smoke_report.json")
    print(json.dumps({"verdict": report["verdict"], "reasons": report["reasons"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
