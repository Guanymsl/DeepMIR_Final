"""Expr4 extension generation (owner: inference/eval): gen_set, resolve_model, sampler override.

Generation goes through exactly the formal call, Expr4Policy.generate(caption, seed, state) (inference.py), i.e.
stock ACE-Step generate_music -> generate_audio (Euler ODE, bf16 autocast, float32 WAV). Only two sampler values can
differ from the formal run, and only inside `sampler(policy, cfg_scale, steps)`, which sets and afterwards restores
    policy.gcfg["scale"]   -> GenerationParams.guidance_scale -> generate_audio(diffusion_guidance_scale)
    policy.K               -> GenerationParams.inference_steps
    policy.ts              -> time_grid(steps, shift) (used by rollouts only; kept consistent)
With cfg_scale = 1.0 and steps = 50 the override is the identity (the formal values). What the stock code does for
cfg_scale > 1 (ACE-Step APG with momentum, learned null-condition embedding, one doubled-batch DiT call per step) is
documented with file:line evidence in ext/docs/CFG_PATH.md and checked at run time by DitProbe (below).
ACE-Step v1 backend (algorithms/policy_v1, PHASE2_V1_IMPL.md): the policy brings its own sampler_override (CFG 1 only,
grid from the upstream v1 scheduler) and its DiT call is the nn.Module policy.model.decoder, so DitProbe and dit_ok
apply unchanged (one batch-1 call per step, no null condition).

Seeds: seed_for("expr4x_gen", prompt_id, k), identical across models, CFG scales and step counts (PREREG section 0).
Files: <out>/audio/<model>/cfg<scale>_s<steps>/<prompt_id>_k<k>.wav (float32, train.write_wav: no PEAK chunk, raw
output, no normalisation) and <out>/manifest.csv. A clip whose manifest row matches (seed, sampler, checkpoint
sha256) and whose wav still has the recorded sha256 is not generated again (restartable).
"""
from __future__ import annotations

import re
import time
from contextlib import contextmanager
from pathlib import Path

import common as C

MANIFEST = ["model", "prompt_id", "k", "seed", "cfg_scale", "steps", "path", "sha256", "gen_seconds", "peak", "gpu",
            "block", "checkpoint", "checkpoint_sha256", "caption_sha256", "rms", "silent", "retries", "dit_calls",
            "dit_rows", "uncond_null", "notes"]
SPEC = re.compile(r"^(ddpo|nft)_[ur](\d{3})$")
EXT_SPEC = re.compile(r"^ext:([A-Za-z0-9_\-]+):r(\d{3})$")
# phase 24g (PREREG A1/A2): same-seed formal replicates trained by run.py in their own root ext/<ID> (R01-R04)
REP_SPEC = re.compile(r"^rep:(R0[1-4]_(?:nft|ddpo)_rep50[79]0):(ddpo|nft)_u(\d{3})$")
# Phase 3 EVD: the u50 EMA / raw LoRA of a Phase 3 arm, named by its stage-S3 training item (P3_R0_S3, P3X_R1_s43_S3)
P3_SPEC = re.compile(r"^p3:([A-Za-z0-9_\-]+):(ema_u50|raw_u50)$")
P3_PICKS = {"ema_u50": "ema", "raw_u50": "raw"}
# wave 27a (V1C_PREREG.md §8): the EMA / raw LoRA at the final update of a P3E extension stage item (S4 -> u100,
# S5 -> u200), e.g. p3e:P3E_R1_s42_S5:ema_u200 -> $EXPR4_ROOT/ext/P3E_R1_run/run/checkpoints/round_200
P3E_SPEC = re.compile(r"^p3e:([A-Za-z0-9_\-]+):(ema|raw)_u(\d{3})$")
METHOD_OF = {"ddpo": "ddpo", "nft": "diffusion_nft"}


def gen_seed(prompt_id: str, k: int) -> int:
    return C.seed_for("expr4x_gen", prompt_id, str(int(k)))


def fmt_cfg(x) -> str:
    return f"{float(x):g}"


def clip_rel(model: str, prompt_id: str, k: int, cfg_scale, steps) -> str:
    """Relative path of a clip inside a gen_set folder (':' of ext specs is not used in file names)."""
    return f"audio/{model.replace(':', '_')}/cfg{fmt_cfg(cfg_scale)}_s{int(steps)}/{prompt_id}_k{int(k)}.wav"


# ---------------------------------------------------------------------------------------------------- models
def resolve_model(cfg: dict, spec: str, policy=None) -> dict:
    """Model spec -> {spec, kind, method, round, dir, state_sha256, label} (+ "state" when a policy is given).

    base               the ACE-Step Base model with the initial LoRA (B = 0) = inference.model_state(.., "baseline")
    ddpo_u200 | nft_r050 | ...   runs/<method>/checkpoints/round_XXX of the formal runs (u = updates = rounds)
    ext:<ID>:rXXX      $EXPR4_ROOT/ext/<ID>/run/checkpoints/round_XXX of an extension training variant
    rep:<ID>:nft_u200  $EXPR4_ROOT/ext/<ID>/runs/<method>/checkpoints/round_XXX of a formal replicate (R01-R04);
                       checked like a formal checkpoint (fingerprint, method, LoRA init)
    p3:<ID>:ema_u50 | p3:<ID>:raw_u50   the u50 EMA / raw LoRA of the Phase 3 arm trained by stage-S3 item <ID>
                       (P3_R0_S3 -> $EXPR4_ROOT/ext/P3_R0_run/run), see resolve_p3
    p3e:<ID>:ema_u200 | p3e:<ID>:raw_u200   (wave 27a) the EMA / raw LoRA at the final update of P3E stage item <ID>
                       (S4 -> u100, S5 -> u200; P3E_R1_s42_S5 -> $EXPR4_ROOT/ext/P3E_R1_run/run), see resolve_p3e
    A checkpoint is accepted only when META.json, sha256(state.pt) and the run's STATUS.json record agree; formal
    checkpoints must also carry the formal train fingerprint, the policy's LoRA layout and LoRA init."""
    import train as T
    from ext import sft as SFT                       # wave 28 (SFT_PREREG): sftp3:<ID>:<pick>, generator consistency
    want_w = ((cfg.get("train") or {}).get("acestep") or {}).get("weights_sha256")
    if policy is not None and want_w is not None and getattr(policy, "checkpoint_sha256", want_w) != want_w:
        raise RuntimeError(f"model spec {spec!r}: the policy's DiT weights are not the pinned {want_w[:12]}")
    p3, p3e = P3_SPEC.match(spec), P3E_SPEC.match(spec)
    if (p3 or p3e) and SFT.is_sft(cfg):
        raise ValueError(f"model spec {spec!r}: Phase 3 / P3E runs are ACE-Step 1.5 Base, not the SFT generator")
    if p3:
        return resolve_p3(cfg, spec, p3.group(1), p3.group(2), policy)
    if p3e:
        return resolve_p3e(cfg, spec, p3e.group(1), p3e.group(2), int(p3e.group(3)), policy)
    if spec.startswith("sftp3:"):
        return SFT.resolve_sftp3(cfg, spec, policy)
    if spec == "base":
        out = {"spec": spec, "kind": "base", "method": None, "round": None, "dir": None}
        if policy is not None:
            import inference as I
            state, label, sha = I.model_state(cfg, "baseline", policy)
            out.update(state=state, label=label, state_sha256=f"lora:{policy.lora_sha256(state)}", base_sha256=sha)
        else:
            out.update(label="base + initial LoRA (B = 0)", state_sha256=None)
        return out
    m, e, rp = SPEC.match(spec), EXT_SPEC.match(spec), REP_SPEC.match(spec)
    if m:
        method, r = METHOD_OF[m.group(1)], int(m.group(2))
        run = C.run_dir(cfg, method)
        kind = "formal"
    elif rp:
        if not rp.group(1).split("_")[1] == rp.group(2):
            raise ValueError(f"model spec {spec!r}: replicate {rp.group(1)} did not train {rp.group(2)}")
        method, r = METHOD_OF[rp.group(2)], int(rp.group(3))
        run = C.path(cfg, "ext", rp.group(1), "runs", method)
        kind = "replicate"
    elif e:
        method, r = None, int(e.group(2))
        run = C.path(cfg, "ext", e.group(1), "run")
        kind = "ext"
    else:
        raise ValueError(f"unknown model spec {spec!r} (base | ddpo_u200 | nft_r050 | ext:<ID>:rXXX | rep:<ID>:nft_u200 | "
                         "p3:<ID>:ema_u50 | p3:<ID>:raw_u50 | p3e:<ID>:ema_u200 | p3e:<ID>:raw_u200 | sftp3:<ID>:<pick>)")
    if SFT.is_sft(cfg) and kind != "ext":
        raise ValueError(f"model spec {spec!r}: the formal / replicate runs are ACE-Step 1.5 Base, not the SFT generator")
    if kind == "ext":
        SFT.check_same_generator(SFT.model_config(cfg), SFT.run_model_config(run), f"model {spec}")
    d = run / "checkpoints" / T.ckpt_name(r)
    st = C.read_json(run / "STATUS.json", {})
    problems = []
    if st.get("state") != "PASS":
        problems.append(f"{C.rel(cfg, run)}/STATUS.json is {st.get('state')!r}, not PASS")
    meta = T.complete_checkpoint(d)
    if not meta:
        problems.append(f"{C.rel(cfg, d)} is incomplete (META.json / state.pt sha256)")
    elif int(meta.get("round", -1)) != r:
        problems.append(f"{C.rel(cfg, d)} META round {meta.get('round')} != {r}")
    rec = (st.get("checkpoints") or {}).get(T.ckpt_name(r))
    if meta and rec != meta.get("state_sha256"):
        problems.append(f"STATUS.json records {rec!r} for {T.ckpt_name(r)}, state.pt has {meta.get('state_sha256')!r}")
    if kind in ("formal", "replicate") and meta and meta.get("method") not in (None, method):
        problems.append(f"checkpoint method {meta.get('method')!r} != {method!r}")
    if problems:
        raise RuntimeError(f"model {spec}: " + "; ".join(problems))
    out = {"spec": spec, "kind": kind, "method": method, "round": r, "dir": C.rel(cfg, d),
           "state_sha256": meta["state_sha256"], "label": f"{C.rel(cfg, d)}/state.pt"}
    if policy is not None:
        import torch
        sd = torch.load(d / "state.pt", map_location="cpu", weights_only=False)
        if kind in ("formal", "replicate") and sd.get("fingerprint") != C.train_fingerprint(cfg):
            raise RuntimeError(f"model {spec}: trained under another config (fingerprint differs)")
        mine = policy.capture()
        if set(sd["lora"]) != set(mine) or any(sd["lora"][k].shape != mine[k].shape for k in mine):
            raise RuntimeError(f"model {spec}: checkpoint LoRA layout differs from the policy")
        if kind in ("formal", "replicate") and sd.get("reference_sha256") != policy.lora_sha256(policy.reference_state):
            raise RuntimeError(f"model {spec}: trained from another LoRA init")
        out["state"] = sd["lora"]
    return out


def resolve_p3(cfg: dict, spec: str, item: str, pick: str, policy=None) -> dict:
    """p3:<ID>:<pick> -> the u50 EMA / raw LoRA of the Phase 3 arm trained by stage-S3 item <ID>.

    Loaded by the Phase 3 test path's own loader (ext/p3_eval: _arm_setup -> run folder and resolved training
    fingerprint from the item's arm / seed / calibration; checkpoint_weights -> complete checkpoint, META fingerprint,
    lora_<tag>.pt sha256 == WEIGHTS.json), plus: the item's and the run folder's STATUS.json are PASS, the run STATUS
    records the round-50 state.pt and carries the fingerprint, no P3_STOP.json, the trained LoRA rank (tensor shapes)
    and alpha / r (WEIGHTS.json lora_scale) equal the resolved training config, and with a policy: the LoRA keys and
    shapes, rank and alpha (lora_cfg, live adapter scaling, policy_config_problems) equal the policy's and the tensors
    hash to the WEIGHTS.json state record. A layout match with another alpha is refused."""
    import train as T
    from ext import p3_eval as PE
    from ext import p3_math as M
    from ext import p3_reward as PR
    from ext import p3_train as P3
    from ext import run_ext as R
    from ext import train_variant as TV
    exp = R.load_experiment(item)
    if exp["type"] != "p3_train" or exp.get("stage") != "S3":
        raise ValueError(f"model spec {spec!r}: {item} is not a Phase 3 stage-S3 training item (u50 is written by S3)")
    base = TV.formal_base(cfg)
    root = C.root(base)
    cal = PR.load_calibration(root / exp["calibration"], exp.get("calibration_sha256"))
    arm, arm_run, fp = PE._arm_setup(base, exp, cal)
    tag, r = P3_PICKS[pick], int(M.STAGES["S3"])
    d = arm_run / "checkpoints" / T.ckpt_name(r)
    problems = []
    ist = C.read_json(root / "ext" / item / "STATUS.json", {}) or {}
    if ist.get("state") != "PASS":
        problems.append(f"ext/{item}/STATUS.json is {ist.get('state')!r}, not PASS")
    st = C.read_json(arm_run / "STATUS.json", {}) or {}
    if st.get("state") != "PASS":
        problems.append(f"{C.rel(cfg, arm_run)}/STATUS.json is {st.get('state')!r}, not PASS")
    if st.get("fingerprint") != fp:
        problems.append(f"{C.rel(cfg, arm_run)}/STATUS.json fingerprint differs from the arm's resolved training config")
    if (arm_run / "P3_STOP.json").is_file():
        problems.append(f"arm {arm} stopped (P3_STOP.json)")
    meta = T.complete_checkpoint(d)
    if not meta:
        problems.append(f"{C.rel(cfg, d)} is incomplete (META.json / state.pt sha256)")
    elif (st.get("checkpoints") or {}).get(T.ckpt_name(r)) != meta["state_sha256"]:
        problems.append(f"STATUS.json records {(st.get('checkpoints') or {}).get(T.ckpt_name(r))!r} for "
                        f"{T.ckpt_name(r)}, state.pt has {meta['state_sha256']!r}")
    if problems:
        raise RuntimeError(f"model {spec}: " + "; ".join(problems))
    state, wmeta = PE.checkpoint_weights(arm_run, r, tag, fp)              # the Phase 3 test loader (sha256 checks)
    tcfg = P3.resolve_train(base, arm, cal, n_train=len(C.load_split(base, "train")), seed=int(exp.get("seed", 42)))
    if C.train_fingerprint(tcfg) != fp:
        raise RuntimeError(f"model {spec}: resolved training config differs from the loader's")
    lc = tcfg["train"]["lora"]
    ck_r, ck_alpha = int(lc["r"]), int(lc["alpha"])
    ranks = {int(v.shape[0]) for k, v in state.items() if "lora_A" in k} | \
            {int(v.shape[-1]) for k, v in state.items() if "lora_B" in k}
    w = C.read_json(d / "WEIGHTS.json") or {}
    if ranks != {ck_r}:
        problems.append(f"LoRA rank of the tensors {sorted(ranks)} != trained r {ck_r}")
    if w.get("lora_scale") is None or abs(float(w["lora_scale"]) - ck_alpha / ck_r) > 1e-12:
        problems.append(f"WEIGHTS.json lora_scale {w.get('lora_scale')!r} != trained alpha / r = {ck_alpha}/{ck_r}")
    if problems:
        raise RuntimeError(f"model {spec}: " + "; ".join(problems))
    out = {"spec": spec, "kind": "p3", "method": "diffusion_nft", "round": r, "dir": C.rel(cfg, d),
           "state_sha256": wmeta["sha256"], "label": f"{C.rel(cfg, d)}/lora_{tag}.pt", "item": item, "arm": arm,
           "pick": pick, "lora_r": ck_r, "lora_alpha": ck_alpha}
    if policy is not None:
        mine = policy.capture()
        if set(state) != set(mine) or any(tuple(state[k].shape) != tuple(mine[k].shape) for k in mine):
            raise RuntimeError(f"model {spec}: checkpoint LoRA layout differs from the policy")
        plc = getattr(policy, "lora_cfg", None)
        if not isinstance(plc, dict) or "r" not in plc or "alpha" not in plc:
            raise RuntimeError(f"model {spec}: the policy does not expose its LoRA r / alpha (scaling not checkable)")
        gl = cfg["train"]["lora"]
        for who, rr, aa in (("policy", plc["r"], plc["alpha"]), ("gen_eval config", gl["r"], gl["alpha"])):
            if (int(rr), int(aa)) != (ck_r, ck_alpha):
                raise RuntimeError(f"model {spec}: {who} LoRA r / alpha {rr} / {aa} != trained {ck_r} / {ck_alpha} "
                                   "(the LoRA scaling would differ)")
        live = policy.lora_live_summary() if hasattr(policy, "lora_live_summary") else {}
        for ad, rr, aa, sc in (live or {}).get("adapters") or []:
            if int(rr) != ck_r or float(aa) != float(ck_alpha) or abs(float(sc) - ck_alpha / ck_r) > 1e-12:
                raise RuntimeError(f"model {spec}: live adapter {ad} r / alpha / scaling {rr} / {aa} / {sc} != trained "
                                   f"{ck_r} / {ck_alpha} / {ck_alpha / ck_r}")
        bad = TV.policy_config_problems(policy, tcfg)
        if bad:
            raise RuntimeError(f"model {spec}: the policy does not match the arm's training config: {bad}")
        rec = w.get(f"lora_{tag}_state_sha256")
        if rec and policy.lora_sha256(state) != rec:
            raise RuntimeError(f"model {spec}: lora_{tag}.pt tensors differ from the WEIGHTS.json state record")
        out["state"] = state
    return out


def resolve_p3e(cfg: dict, spec: str, item: str, tag: str, r: int, policy=None) -> dict:
    """Wave 27a: p3e:<ID>:<ema|raw>_u<R> -> the EMA / raw LoRA of the P3E extension run at the final update of stage item
    <ID> (P3E_PREREG §7: S4 ends at u100, S5 at u200; R must be that update).

    The P3E test loader (ext/p3e: run folder and resolved extended training fingerprint from the item's arm / seed /
    calibration via _patched_arm_setup("ext"); p3_eval.checkpoint_weights -> complete checkpoint, META fingerprint,
    lora_<tag>.pt sha256 == WEIGHTS.json), plus: the item's STATUS.json is PASS and not skipped by a gate, no P3_STOP.json,
    the run STATUS (when PASS) records this checkpoint, the LoRA rank / alpha (tensor shapes, WEIGHTS.json lora_scale)
    equal the resolved training config, and with a policy: LoRA keys / shapes, r / alpha (lora_cfg, live adapters,
    policy_config_problems) equal the policy's and the tensors hash to the WEIGHTS.json state record. Read-only."""
    import train as T
    from ext import p3_eval as PE
    from ext import p3_reward as PR
    from ext import p3e as P3E
    from ext import run_ext as R
    from ext import train_variant as TV
    exp = R.load_experiment(item)
    stage = exp.get("stage")
    if exp["type"] != "p3e_train" or stage not in P3E.EXT_STAGES:
        raise ValueError(f"model spec {spec!r}: {item} is not a P3E extension stage item (S4 / S5)")
    if int(r) != int(P3E.STAGES_E[stage]):
        raise ValueError(f"model spec {spec!r}: {item} ({stage}) ends at u{P3E.STAGES_E[stage]}, not u{r}")
    base = TV.formal_base(cfg)
    root = C.root(base)
    cal = PR.load_calibration(root / exp["calibration"], exp.get("calibration_sha256"))
    with P3E._patched_arm_setup("ext"):
        arm, arm_run, fp = PE._arm_setup(base, exp, cal)
    d = arm_run / "checkpoints" / T.ckpt_name(r)
    problems = []
    ist = C.read_json(root / "ext" / item / "STATUS.json", {}) or {}
    if ist.get("state") != "PASS":
        problems.append(f"ext/{item}/STATUS.json is {ist.get('state')!r}, not PASS")
    if (ist.get("result") or {}).get("skipped_by_gate") or (root / "ext" / item / "p3e_skipped.json").is_file():
        problems.append(f"ext/{item} was skipped by its gate (no extension checkpoint)")
    if (arm_run / "P3_STOP.json").is_file():
        problems.append(f"arm {arm} stopped (P3_STOP.json)")
    meta = T.complete_checkpoint(d)
    if not meta:
        problems.append(f"{C.rel(cfg, d)} is incomplete (META.json / state.pt sha256)")
    st = C.read_json(arm_run / "STATUS.json", {}) or {}
    if meta and st.get("state") == "PASS" and (st.get("checkpoints") or {}).get(T.ckpt_name(r)) not in (None, meta["state_sha256"]):
        problems.append(f"run STATUS.json records another state.pt for {T.ckpt_name(r)}")
    if problems:
        raise RuntimeError(f"model {spec}: " + "; ".join(problems))
    state, wmeta = PE.checkpoint_weights(arm_run, r, tag, fp)              # the P3E / Phase 3 test loader (sha256 checks)
    tcfg = P3E.resolve_ext(base, arm, cal, n_train=len(C.load_split(base, "train")), seed=int(exp.get("seed", 42)))
    if C.train_fingerprint(tcfg) != fp:
        raise RuntimeError(f"model {spec}: resolved extended training config differs from the loader's")
    lc = tcfg["train"]["lora"]
    ck_r, ck_alpha = int(lc["r"]), int(lc["alpha"])
    ranks = {int(v.shape[0]) for k, v in state.items() if "lora_A" in k} | \
            {int(v.shape[-1]) for k, v in state.items() if "lora_B" in k}
    w = C.read_json(d / "WEIGHTS.json") or {}
    if ranks != {ck_r}:
        problems.append(f"LoRA rank of the tensors {sorted(ranks)} != trained r {ck_r}")
    if w.get("lora_scale") is None or abs(float(w["lora_scale"]) - ck_alpha / ck_r) > 1e-12:
        problems.append(f"WEIGHTS.json lora_scale {w.get('lora_scale')!r} != trained alpha / r = {ck_alpha}/{ck_r}")
    if problems:
        raise RuntimeError(f"model {spec}: " + "; ".join(problems))
    out = {"spec": spec, "kind": "p3e", "method": "diffusion_nft", "round": r, "dir": C.rel(cfg, d),
           "state_sha256": wmeta["sha256"], "label": f"{C.rel(cfg, d)}/lora_{tag}.pt", "item": item, "arm": arm,
           "pick": f"{tag}_u{r}", "lora_r": ck_r, "lora_alpha": ck_alpha}
    if policy is not None:
        mine = policy.capture()
        if set(state) != set(mine) or any(tuple(state[k].shape) != tuple(mine[k].shape) for k in mine):
            raise RuntimeError(f"model {spec}: checkpoint LoRA layout differs from the policy")
        plc = getattr(policy, "lora_cfg", None)
        if not isinstance(plc, dict) or "r" not in plc or "alpha" not in plc:
            raise RuntimeError(f"model {spec}: the policy does not expose its LoRA r / alpha (scaling not checkable)")
        gl = cfg["train"]["lora"]
        for who, rr, aa in (("policy", plc["r"], plc["alpha"]), ("gen_eval config", gl["r"], gl["alpha"])):
            if (int(rr), int(aa)) != (ck_r, ck_alpha):
                raise RuntimeError(f"model {spec}: {who} LoRA r / alpha {rr} / {aa} != trained {ck_r} / {ck_alpha} "
                                   "(the LoRA scaling would differ)")
        live = policy.lora_live_summary() if hasattr(policy, "lora_live_summary") else {}
        for ad, rr, aa, sc in (live or {}).get("adapters") or []:
            if int(rr) != ck_r or float(aa) != float(ck_alpha) or abs(float(sc) - ck_alpha / ck_r) > 1e-12:
                raise RuntimeError(f"model {spec}: live adapter {ad} r / alpha / scaling {rr} / {aa} / {sc} != trained "
                                   f"{ck_r} / {ck_alpha} / {ck_alpha / ck_r}")
        bad = TV.policy_config_problems(policy, tcfg)
        if bad:
            raise RuntimeError(f"model {spec}: the policy does not match the arm's training config: {bad}")
        rec = w.get(f"lora_{tag}_state_sha256")
        if rec and policy.lora_sha256(state) != rec:
            raise RuntimeError(f"model {spec}: lora_{tag}.pt tensors differ from the WEIGHTS.json state record")
        out["state"] = state
    return out


# ---------------------------------------------------------------------------------------------------- sampler
@contextmanager
def sampler(policy, cfg_scale: float, steps: int):
    """Temporarily set the stock sampler's guidance scale and step count (restored on exit, also on errors)."""
    if hasattr(policy, "sampler_override"):                     # ACE-Step v1 policy (its own scheduler grid)
        with policy.sampler_override(cfg_scale, steps):
            yield policy
        return
    from gcca.ace_step.policy import time_grid
    old = (policy.gcfg["scale"], policy.K, list(policy.ts))
    shift = float(policy.rcfg["shift"])
    policy.gcfg["scale"] = float(cfg_scale)
    policy.K = int(steps)
    policy.ts = time_grid(int(steps), shift)
    try:
        yield policy
    finally:
        policy.gcfg["scale"], policy.K, policy.ts = old[0], old[1], old[2]


class DitProbe:
    """Forward pre-hook on the DiT decoder that counts calls, records the batch rows of each call and, when the batch
    is doubled (CFG), whether the second half of encoder_hidden_states equals the model's null_condition_emb
    (i.e. the unconditional branch is evaluated with the learned null condition). Read-only: changes nothing."""

    def __init__(self, policy):
        self.dec = policy.model.decoder
        self.null = getattr(policy.model, "null_condition_emb", None)
        self.h = None
        self.reset()

    def reset(self):
        self.calls, self.rows, self.null_ok = 0, [], []

    def _hook(self, mod, args, kwargs):
        import torch
        hs = kwargs.get("hidden_states", args[0] if args else None)
        enc = kwargs.get("encoder_hidden_states")
        self.calls += 1
        n = int(hs.shape[0]) if hs is not None else -1
        self.rows.append(n)
        if enc is not None and n >= 2 and n % 2 == 0 and self.null is not None:
            with torch.no_grad():
                u = enc[n // 2:]
                nul = self.null.detach().to(u.device, u.dtype).expand_as(u)
                self.null_ok.append(bool(torch.equal(u, nul)))
        return None

    def __enter__(self):
        self.h = self.dec.register_forward_pre_hook(self._hook, with_kwargs=True)
        return self

    def __exit__(self, *exc):
        if self.h is not None:
            self.h.remove()
            self.h = None
        return False

    def record(self) -> dict:
        rows = sorted(set(self.rows))
        return {"dit_calls": self.calls, "dit_rows": "/".join(map(str, rows)),
                "uncond_null": "" if not self.null_ok else int(all(self.null_ok))}


def dit_expect(cfg_scale: float, steps: int) -> dict:
    """What the stock Euler ODE path must show for one clip: one decoder call per step, batch 2 under CFG."""
    return {"dit_calls": int(steps), "dit_rows": "2" if float(cfg_scale) > 1.0 else "1",
            "uncond_null": 1 if float(cfg_scale) > 1.0 else ""}


def dit_ok(row: dict) -> bool:
    e = dit_expect(float(row["cfg_scale"]), int(row["steps"]))
    un = row.get("uncond_null")
    un = "" if un in ("", None) else int(un)
    return int(row["dit_calls"]) == e["dit_calls"] and str(row["dit_rows"]) == e["dit_rows"] and un == e["uncond_null"]


# ---------------------------------------------------------------------------------------------------- gen_set
def _policy(cfg):
    import inference as I
    if (cfg["train"].get("acestep") or {}).get("backend") == "acestep_v1":     # one v1 policy per process, same cache
        key = C.train_fingerprint(cfg)
        if key not in I._POLICY:
            from algorithms.policy_v1 import build_policy_v1
            I._POLICY.clear()
            I._POLICY[key] = build_policy_v1(cfg)
        return I._POLICY[key]
    return I._policy(cfg)


def generate_one(cfg, policy, caption: str, seed: int, state: dict, cfg_scale, steps, log=print, what=""):
    """(wave, sr, retries, seconds, probe record) through the formal call under the sampler override."""
    import train as T
    with sampler(policy, cfg_scale, steps), DitProbe(policy) as probe:
        t0 = time.perf_counter()

        def once():
            probe.reset()
            return policy.generate(caption, seed, state)
        (wave, sr), retries = T.with_retries(once, int(cfg["train"]["gen_retries"]), log, what)
        secs = time.perf_counter() - t0
    return wave, sr, retries, secs, probe.record()


def gen_set(cfg, items: list[dict], out_dir: Path, *, policy=None, log=None) -> Path:
    """items: {model, prompt_id, caption, k, cfg_scale, steps[, block]} (caption = the generator text, gen_prompt).
    Writes out_dir/audio/... and out_dir/manifest.csv; returns the manifest path. One policy for all items; the LoRA
    state is swapped per model (resolved and sha-checked once per model)."""
    import train as T
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log = log or C.Log(out_dir / "gen.log")
    man = out_dir / "manifest.csv"
    keyf = lambda r: (r["model"], r["prompt_id"], int(r["k"]), fmt_cfg(r["cfg_scale"]), int(r["steps"]))  # noqa: E731
    seen = set()
    for it in items:
        if keyf(it) in seen:
            raise ValueError(f"duplicate generation item {keyf(it)}")
        seen.add(keyf(it))
    have = {keyf(r): r for r in (C.read_csv(man) if man.is_file() else [])}
    order = [keyf(it) for it in items]
    rows: dict = {}
    if policy is None and items:
        policy = _policy(cfg)
    gpu = policy.gpu_name() if policy is not None else None
    models: dict = {}
    sub = cfg["train"]["acestep"]["audio_subtype"]
    silent_peak = float(cfg["train"]["guards"]["silent_peak"])
    t_all = time.time()
    n_new = 0
    for i, it in enumerate(items):
        key = keyf(it)
        if it["model"] not in models:
            models[it["model"]] = resolve_model(cfg, it["model"], policy)
            log(f"model {it['model']}: {models[it['model']]['label']} (state {models[it['model']]['state_sha256']})")
        mdl = models[it["model"]]
        seed = gen_seed(it["prompt_id"], it["k"])
        rel_wav = clip_rel(it["model"], it["prompt_id"], it["k"], it["cfg_scale"], it["steps"])
        wav = out_dir / rel_wav
        prev = have.get(key)
        if prev and wav.is_file() and int(prev["seed"]) == seed and prev.get("checkpoint_sha256") == str(mdl["state_sha256"]) \
                and prev.get("caption_sha256") == C.sha256_text(it["caption"]) and C.sha256_file(wav) == prev["sha256"]:
            rows[key] = prev
            continue
        wave, sr, retries, secs, probe = generate_one(cfg, policy, it["caption"], seed, mdl["state"], it["cfg_scale"],
                                                      it["steps"], log, f"{it['model']} {it['prompt_id']} k{it['k']}")
        a = T.check_audio(wave, sr, cfg)
        notes = []
        if a["peak"] >= 1.0:
            notes.append(f"peak {a['peak']:.3f} >= 1 (kept raw, float WAV)")
        if a["peak"] < silent_peak:
            notes.append("silent output (kept)")
        wav.parent.mkdir(parents=True, exist_ok=True)
        sha = T.write_wav(wav, wave, sr, sub)
        rows[key] = {"model": it["model"], "prompt_id": it["prompt_id"], "k": int(it["k"]), "seed": seed,
                     "cfg_scale": fmt_cfg(it["cfg_scale"]), "steps": int(it["steps"]), "path": C.rel(cfg, wav),
                     "sha256": sha, "gen_seconds": round(secs, 4), "peak": a["peak"], "gpu": gpu,
                     "block": it.get("block", ""), "checkpoint": mdl["label"], "checkpoint_sha256": mdl["state_sha256"],
                     "caption_sha256": C.sha256_text(it["caption"]), "rms": a["rms"],
                     "silent": int(a["peak"] < silent_peak), "retries": retries, **probe, "notes": "; ".join(notes)}
        n_new += 1
        C.write_csv(man, [rows[k] for k in order if k in rows], MANIFEST)
        log(f"{i + 1}/{len(items)} {it['model']} cfg {fmt_cfg(it['cfg_scale'])} s{it['steps']} {it['prompt_id']} "
            f"k{it['k']} seed {seed} {secs:.1f} s peak {a['peak']:.3f} dit {probe['dit_calls']}x{probe['dit_rows']}")
    C.write_csv(man, [rows[k] for k in order if k in rows], MANIFEST)
    log(f"gen_set: {len(items)} items, {n_new} generated, {len(items) - n_new} reused, {time.time() - t_all:.0f} s")
    return man


def manifest_rows(man: Path, items: list[dict] | None = None) -> list[dict]:
    """Rows of a manifest (optionally only those of `items`, in item order)."""
    rows = C.read_csv(man) if Path(man).is_file() else []
    if items is None:
        return rows
    idx = {(r["model"], r["prompt_id"], int(r["k"]), fmt_cfg(r["cfg_scale"]), int(r["steps"])): r for r in rows}
    return [idx[k] for k in ((it["model"], it["prompt_id"], int(it["k"]), fmt_cfg(it["cfg_scale"]), int(it["steps"]))
                             for it in items) if k in idx]


def verify_manifest(cfg, rows: list[dict]) -> list[str]:
    """Paths of manifest rows whose wav is missing or differs from the recorded sha256."""
    bad = []
    for r in rows:
        p = C.root(cfg) / r["path"]
        if not p.is_file() or C.sha256_file(p) != r["sha256"]:
            bad.append(r["path"])
    return bad


def formal_identity(cfg, policy, spec: str, caption: str, seed: int, stored: Path) -> dict:
    """Bit identity of one stored ext clip (CFG 1, 50 steps) with the formal inference.py call: the same prompt and
    seed regenerated through inference.model_state + policy.generate with no override. Returns max |diff|."""
    import numpy as np
    import soundfile as sf
    import inference as I
    formal = {"base": "baseline", "ddpo_u200": "ddpo", "nft_u200": "diffusion_nft"}[spec]
    if policy.gcfg["scale"] != float(cfg["train"]["acestep"]["guidance"]) or policy.K != int(cfg["train"]["acestep"]["steps"]):
        raise RuntimeError("policy sampler differs from the formal config (override leaked)")
    state, label, _ = I.model_state(cfg, formal, policy)
    wave, _ = policy.generate(caption, seed, state)
    new = wave.detach().float().cpu().numpy().T
    old, _ = sf.read(str(stored), dtype="float32", always_2d=True)
    d = float(np.abs(new - old).max()) if new.shape == old.shape else None
    return {"model": spec, "formal_model": formal, "checkpoint": label, "max_abs_diff": d, "identical": d == 0.0}
