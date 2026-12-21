"""Matched-regularization checkpoint diagnostic (`reg_ckpt_diag`, ext/docs/PHASE2X_REG_PREREG.md section 6).
ANALYSIS ONLY: no training. Reads the saved checkpoints of the P2X_REG arms (read-only) and measures, on ONE common
OFF-POLICY trajectory bank, how the two shapes of the reference term (constant weight vs the DDPO KL profile w_j,
matched to the same uniform-grid mean) compete with each arm's policy gradient and change the true AdamW step.

Targets (YAML `targets`): train_variant runs (one method, no variants) whose override keys are within TARGET_OVERRIDES
(plain keys + reference_term). Each is resolved like ext/nft_checkpoint_step.extension_target, except that the empty
override mapping (the same-code formal controls) is allowed: YAML type / method / overrides, accepted run_ext STATUS
(PASS, not mock, not limited, method, training fingerprint, overrides, run folder). Its checkpoint code record must name
exactly the files of the runtime trainer record (train_variant.ext_code_record(), plus ext/reg_match.py for a
reference_term run, as ExtTrainer._code_record writes it) and equal the runtime on every file except ORCHESTRATION
(train.py, ext/train_variant.py, ext/estimators.py, ext/sampling.py; differences are written out). Every other check is
nft_checkpoint_step.checked_checkpoint (PASS + sha256, format, method, round, fingerprint, data lock, reference adapter,
smoke False, LoRA sha256). A target that does not resolve is recorded (`target_unavailable`) and the others still run:
the item then FAILs with partial outputs. All targets must share the LoRA / grid / transition config (one policy, one
reference adapter).

Bank: the first n_prompts prompts of the formal train order, G = group_size Flow-SDE trajectories each under the
REFERENCE adapter (the Base model) with the B3 seeds seed_for("expr4_b3_fixed", sample_id, k), M3 scores and the formal
group advantages (ddpo_checkpoint_step.cohort); NFT forward noise seed_for("expr4_b3_fixed", sample_id, k, j, "noise").
Pair plan: every prompt covers the whole grid once, index j on clip j mod G (K pairs per prompt), so every per-prompt and
pooled coefficient mean equals the uniform-grid mean exactly.

Per pair (clip i, index j) at checkpoint theta (old adapter = the checkpoint's):
  DDPO target  policy  = ppo_loss with old := current (ratio 1: the score-function gradient at theta on Base
                         transitions; ddpo_checkpoint_step's bank convention), clip advantage A_i;
               reg     = MSE_sde(i, j) = mean (v_theta - v_ref)^2 at the SDE state x_j; also KL_j (the formal term) for the
                         gradient parity check; value of MSE_fwd (no gradient).
  NFT target   policy  = tnft nft_loss with c = 0 at x_t = (1 - t_j) x_K + t_j eps (old adapter velocity), weight r_i;
               reg     = MSE_fwd(i, j) at the same x_t; values of MSE_sde and KL_j (no gradient).
Shapes at the target method's matched mean (MATCHED; the arms' own coefficients):
  DDPO  constant  c = 4.428e-3 * MSE_sde            profile  0.04 * w_j * MSE_sde   (= 0.04 KL_j, the formal term)
  NFT   constant  c = 1e-4 * MSE_fwd                profile  1e-4 * w_j / wbar * MSE_fwd
w_j = b_j^2 / (2 sigma_j^2) from the policy's transition (reg_match.kl_weights, checked against the configured grid).
Gradients are plain means over the K pairs of a prompt (clips carry 13/13/12/12 of them; a training round's 1 / (G n)
is the same kind of pair mean); pooled = mean over prompts; 5
t-bands j in [10 b, 10 b + 10) for the pooled split.

Recorded per checkpoint: matched gradient ratios ||g_reg|| / ||g_pol|| per shape (per prompt and pooled), cosines
(policy vs each shape, constant vs profile), the per-band split, the true AdamW step (restored moments, clip, step:
ddpo_checkpoint_step.manual_step) for each prompt with the policy gradient alone and with each shape (displacement
change ||d_s - d_0|| / ||d_0||, analytic AdamW decomposition with its policy / regularizer split), drift (LoRA distance
to the reference, mean MSE_sde, KL, MSE_fwd, by band). Gates (each a named failure): every analytic AdamW error <=
ADAMW_TOLERANCE (1e-3); KL value parity |sum KL - sum w MSE_sde| / |sum w MSE_sde| <= parity_tolerance at every
checkpoint, and for DDPO targets the pooled gradient parity ||sum g_KL - sum w g_MSE_sde|| / ||sum w g_MSE_sde|| <=
parity_tolerance (PARITY_TOLERANCE = 1e-3, pre-registered; a YAML value that differs is refused); counts == expected. Output: reg_ckpt_diag.json and
reg_ckpt_pairs.csv. Smoke (P2X_REG_smoke `reg_ckpt_diag`): smoke() on the smoke sub-runs, same code.
"""
from __future__ import annotations

import math
from pathlib import Path

import torch

import common as C
from ext import ddpo_checkpoint_step as D
from ext import nft_checkpoint_step as B3
from ext import reg_match as RM
from ext import result
from ext.nft_checkpoint_step import exact_gradient, flat, restore_adapter, vector_metrics

TARGET_OVERRIDES = D.PLAIN_OVERRIDES | {"reference_term"}
MATCHED = {"ddpo": {"kl_beta": 0.04, "constant": 4.428e-3},
           "diffusion_nft": {"grid_mean": 1.0e-4, "constant": 1.0e-4}}
MATCH_REL = 1e-5               # |constant / (kl_beta wbar) - 1| for DDPO (4.428e-3 vs 4.42796388e-3: 8.2e-6)
PARITY_TOLERANCE = 1e-3
BANDS = 5
SHAPES = ("constant", "profile")
PAIR_FIELDS = ["target", "round", "sample_id", "clip", "j", "t", "w", "band", "advantage", "policy_loss", "kl",
               "mse_sde", "msefwd", "policy_grad_norm", "reg_grad_norm", "kl_grad_norm"]


# ---------------------------------------------------------------------------------------------------- design
def grid_mean_weight(w) -> float:
    return sum(w) / len(w)


def shape_coefficients(method: str, w, matched=None) -> dict:
    """{'constant': c (scalar), 'profile': beta_eff (c_j = beta_eff w_j)} at the method's matched mean, validated."""
    m = dict(MATCHED[method] if matched is None else matched[method])
    wbar = grid_mean_weight(w)
    if method == "ddpo":
        beta, const = float(m["kl_beta"]), float(m["constant"])
        if abs(const / (beta * wbar) - 1.0) > MATCH_REL:
            raise ValueError(f"DDPO constant {const} is not the uniform-grid mean {beta * wbar:.8g} of kl_beta w_j")
        return {"constant": const, "profile": beta}
    if float(m["constant"]) != float(m["grid_mean"]):
        raise ValueError("NFT constant and profile grid mean must be equal")
    return {"constant": float(m["constant"]), "profile": float(m["grid_mean"]) / wbar}


def pair_plan(group_size: int, K: int) -> list[list[int]]:
    """Grid indices of each clip of a prompt: j on clip j mod G (every index exactly once per prompt)."""
    return [[j for j in range(K) if j % group_size == i] for i in range(group_size)]


def band(j: int, K: int) -> int:
    return j * BANDS // K


def expected_counts(spec: dict, n_ddpo: int, K: int) -> dict:
    n_t, n_r, n_p = len(spec["targets"]), len(spec["rounds"]), int(spec["n_prompts"])
    return {"targets": n_t, "checkpoints": n_t * n_r, "pairs": n_t * n_r * n_p * K,
            "manual_steps": n_t * n_r * n_p * 3, "gradient_parity_checks": n_ddpo * n_r}


# ---------------------------------------------------------------------------------------------------- targets
def runtime_record(reg) -> dict:
    from ext.train_variant import ext_code_record
    rec = ext_code_record()
    if reg is not None:
        rec.update(RM.code_record())
    return rec


def code_rule(runtime: dict):
    def check(record) -> list:
        if not isinstance(record, dict) or not record:
            return ["the checkpoint has no code record"]
        problems = []
        if set(record) != set(runtime):
            problems.append(f"trainer file set differs: {sorted(set(record) ^ set(runtime))}")
        problems += [f"file {n} differs from the runtime" for n in sorted(set(record) & set(runtime))
                     if n not in D.ORCHESTRATION and record[n] != runtime[n]]
        return problems
    return check


def resolve_target(base: dict, run_id: str) -> dict:
    """One arm run -> {id, method, overrides, cfg, run_dir, reg, runtime} after the provenance checks (no GPU work)."""
    from ext import run_ext
    from ext.train_variant import METHOD_ALIASES, apply_overrides

    if not isinstance(run_id, str) or not B3.RUN_ID.fullmatch(run_id):
        raise ValueError(f"Invalid target run id {run_id!r}")
    spec = run_ext.load_experiment(run_id)
    method = METHOD_ALIASES.get(str(spec.get("method")))
    ov = dict(spec.get("overrides") or {})
    if spec.get("type") != "train_variant" or method is None or spec.get("variants"):
        raise ValueError(f"{run_id} is not a single train_variant run")
    if set(ov) - TARGET_OVERRIDES:
        raise ValueError(f"{run_id}: overrides {sorted(set(ov) - TARGET_OVERRIDES)} are outside {sorted(TARGET_OVERRIDES)}")
    cfg = apply_overrides(base, method, ov, n_train=len(C.load_split(base, "train")))
    fp = C.train_fingerprint(cfg)
    status = C.read_json(C.path(base, "ext", run_id, "STATUS.json")) or {}
    rec = status.get("result") or {}
    if (status.get("state") != "PASS" or status.get("experiment") != run_id or status.get("failed")
            or status.get("mock_rm") is not False or status.get("limited") is not False
            or rec.get("method") != method or rec.get("train_fingerprint") != fp or rec.get("overrides") != ov
            or rec.get("run_dir") != f"ext/{run_id}/run"):
        raise ValueError(f"{run_id} has no accepted PASS record for these overrides and training fingerprint")
    reg = (cfg["train"].get("ext") or {}).get("reference_term")
    return {"id": run_id, "method": method, "overrides": ov, "cfg": cfg, "run_dir": C.path(base, "ext", run_id, "run"),
            "reg": reg, "runtime": runtime_record(reg), "train_fingerprint": fp}


def shared_config_problems(targets) -> list:
    keys = [("lora",), ("acestep",), ("ddpo", "transition"), ("ddpo", "noise_level"), ("ddpo", "clip_range"),
            ("advantage",), ("max_grad_norm",), ("group_size",), ("diffusion_nft", "beta")]
    out = []
    for k in keys:
        vals = []
        for t in targets:
            v = t["cfg"]["train"]
            for part in k:
                v = v[part]
            vals.append(v)
        if any(v != vals[0] for v in vals):
            out.append(".".join(k))
    return out


# ---------------------------------------------------------------------------------------------------- per pair
def _ddpo_pair(policy, tr, j, adv, clip, noise_seed, pars):
    from algorithms.ddpo import ppo_loss
    dev = policy.device
    with torch.no_grad(), policy.use_state(policy.reference_state):
        out = policy.log_probability(tr, j)
        ref_mean, ref_v = out[2].detach().float(), out[3].detach().float()
        del out
    old = policy.log_probability(tr, j)[1][0].detach()          # training layout (grad mode), as ddpo_update
    frames, channels = tr.xs.shape[-2:]
    _, joint, mean, v = policy.log_probability(tr, j)
    loss, _, _ = ppo_loss((joint[0] - old) / (frames * channels), adv.to(dev), clip)
    kl = (mean - ref_mean.to(dev)).square().mean() / (2 * tr.stds[j] ** 2)
    mse = (v.float() - ref_v.to(dev)).square().mean()
    g_pol = exact_gradient(loss, pars, retain_graph=True)
    g_kl = exact_gradient(kl, pars, retain_graph=True)
    g_reg = exact_gradient(mse, pars)
    row = {"policy_loss": float(loss.detach()), "kl": float(kl.detach()), "mse_sde": float(mse.detach()),
           "msefwd": _msefwd_value(policy, tr, j, noise_seed)}
    return g_pol, g_reg, g_kl, row


def _forward_state(policy, tr, j, noise_seed):
    dev = policy.device
    x0 = tr.xs[-1][None].to(dev)
    t = torch.tensor([policy.ts[j]], device=dev)
    gen = torch.Generator(device=dev).manual_seed(int(noise_seed))
    xt = (1 - t[:, None, None]) * x0 + t[:, None, None] * torch.randn(x0.shape, generator=gen, device=dev)
    return x0, xt, t


def _msefwd_value(policy, tr, j, noise_seed) -> float:
    _, xt, t = _forward_state(policy, tr, j, noise_seed)
    with torch.no_grad():
        with policy.use_state(policy.reference_state):
            ref = policy.velocity(xt, t, tr.cond).detach()
        return float((policy.velocity(xt, t, tr.cond) - ref).square().mean())


def _nft_pair(policy, tr, j, weight, train, noise_seed, pars):
    from algorithms.diffusion_nft import nft_loss
    x0, xt, t = _forward_state(policy, tr, j, noise_seed)
    with torch.no_grad():
        with policy.use_state(policy.old_state):
            old = policy.velocity(xt, t, tr.cond).detach()
        with policy.use_state(policy.reference_state):
            ref = policy.velocity(xt, t, tr.cond).detach()
    cur = policy.velocity(xt, t, tr.cond)
    loss, _ = nft_loss(cur, old, ref, x0, xt, t, weight.to(policy.device), beta=float(train["diffusion_nft"]["beta"]),
                       adv_clip=float(train["advantage"]["clip"]), reference_coefficient=0.0)
    mse = (cur - ref).square().mean()
    g_pol = exact_gradient(loss, pars, retain_graph=True)
    g_reg = exact_gradient(mse, pars)
    with torch.no_grad():
        with policy.use_state(policy.reference_state):
            out = policy.log_probability(tr, j)
            ref_mean, ref_v = out[2].detach().float(), out[3].detach().float()
            del out
        out = policy.log_probability(tr, j)
        kl = float((out[2].float() - ref_mean).square().mean() / (2 * tr.stds[j] ** 2))
        mse_sde = float((out[3].float() - ref_v).square().mean())
        del out
    return g_pol, g_reg, None, {"policy_loss": float(loss.detach()), "kl": kl, "mse_sde": mse_sde,
                                "msefwd": float(mse.detach())}


# ---------------------------------------------------------------------------------------------------- checkpoint
def _metrics(g_pol, shapes: dict) -> dict:
    pn = float(g_pol.norm())
    out = {"policy_norm": pn, "cos_constant_profile": vector_metrics(shapes["constant"], shapes["profile"])["cosine"]}
    for s, g in shapes.items():
        n = float(g.norm())
        out[s] = {"norm": n, "ratio_to_policy": n / pn if pn else None,
                  "cos_policy": vector_metrics(g_pol, g)["cosine"]}
    return out


def _steps(policy, state, g_pol, shapes: dict, mgn: float, adamw_errors: list) -> dict:
    """True AdamW steps (ddpo_checkpoint_step.manual_step) for g_pol alone and g_pol + each shape."""
    d0, post0, pre0, snap0 = D.manual_step(policy, state, g_pol, mgn)
    rec0, total0 = D.adamw_parts(snap0, post0)
    rec0["analytic_rel_error"] = float((total0 - d0.double()).norm()) / max(float(d0.norm()), 1e-30)
    adamw_errors.append(rec0["analytic_rel_error"])
    out = {"zero": {"pre_clip_norm": pre0, "update_norm": float(d0.norm()), "adamw": rec0}}
    for s, g in shapes.items():
        d, post, pre, snap = D.manual_step(policy, state, g_pol + g, mgn)
        sc = D.clip_scale(pre, mgn)
        rec, total = D.adamw_parts(snap, post, split={"policy": sc * g_pol, "regularizer": sc * g})
        rec["analytic_rel_error"] = float((total - d.double()).norm()) / max(float(d.norm()), 1e-30)
        adamw_errors.append(rec["analytic_rel_error"])
        out[s] = {"pre_clip_norm": pre, "clip_scale": sc, "update_norm": float(d.norm()),
                  "rel_change_vs_zero": float((d - d0).norm()) / max(float(d0.norm()), 1e-30),
                  "change_vs_zero": vector_metrics(d - d0, d0), "adamw": rec}
    return out


def checkpoint(policy, target, rnd, state, sha, bank, plan, w, coefs, spec, log, pair_rows, failures, adamw_errors):
    """Every pair of the bank at one checkpoint -> the checkpoint record (adapter restored before and after)."""
    train, method = target["cfg"]["train"], target["method"]
    K, G = len(w), int(train["group_size"])
    clip, adv_clip, mgn = float(train["ddpo"]["clip_range"]), float(train["advantage"]["clip"]), float(train["max_grad_norm"])
    pars = tuple(policy.lora_params)
    restore_adapter(policy, state)
    n_par = sum(p.numel() for p in pars)
    dev = pars[0].device
    zeros = lambda: torch.zeros(n_par, device=dev)  # noqa: E731
    bands = {k: [zeros() for _ in range(BANDS)] for k in ("pol", "s0", "sw")}
    skl, sums, prompts = zeros(), {"kl": 0.0, "wmse": 0.0}, []
    weights = None
    vals = {k: [[] for _ in range(BANDS)] for k in ("mse_sde", "kl", "msefwd")}
    per_prompt = []
    for item in bank:
        noise = D.noise_seeds(item["sample_id"], G, range(K))
        adv = torch.as_tensor(item["advantages"], dtype=torch.float32).clamp(-adv_clip, adv_clip)
        if method == "diffusion_nft":
            from algorithms.diffusion_nft import nft_weights
            weights = nft_weights(item["advantages"], adv_clip)
        acc = {k: zeros() for k in ("pol", "s0", "sw")}
        for i, tr in enumerate(item["trajs"]):
            for j in plan[i]:
                if method == "ddpo":
                    g_pol, g_reg, g_kl, row = _ddpo_pair(policy, tr, j, adv[i], clip, noise[i][j], pars)
                else:
                    g_pol, g_reg, g_kl, row = _nft_pair(policy, tr, j, weights[i:i + 1], train, noise[i][j], pars)
                if not all(math.isfinite(row[k]) for k in ("policy_loss", "kl", "mse_sde", "msefwd")):
                    raise RuntimeError(f"{target['id']} round {rnd}: non-finite value at clip {i} index {j}")
                b = band(j, K)
                for name, g in (("pol", g_pol), ("s0", g_reg)):
                    acc[name].add_(g)
                    bands[name][b].add_(g)
                acc["sw"].add_(g_reg, alpha=w[j])
                bands["sw"][b].add_(g_reg, alpha=w[j])
                if g_kl is not None:
                    skl.add_(g_kl)
                sums["kl"] += row["kl"]
                sums["wmse"] += w[j] * row["mse_sde"]
                for k in vals:
                    vals[k][b].append(row[k])
                pair_rows.append({"target": target["id"], "round": rnd, "sample_id": item["sample_id"], "clip": i,
                                  "j": j, "t": float(policy.ts[j]), "w": w[j], "band": b,
                                  "advantage": float(adv[i]), **row, "policy_grad_norm": float(g_pol.norm()),
                                  "reg_grad_norm": float(g_reg.norm()),
                                  "kl_grad_norm": None if g_kl is None else float(g_kl.norm())})
                del g_pol, g_reg, g_kl
        n = sum(len(p) for p in plan)
        g_pol = acc["pol"] / n
        shapes = {"constant": coefs["constant"] * acc["s0"] / n, "profile": coefs["profile"] * acc["sw"] / n}
        per_prompt.append((item, g_pol, shapes))
    n_all = len(bank) * sum(len(p) for p in plan)
    pooled_pol = sum(bands["pol"][1:], bands["pol"][0].clone()) / n_all
    pooled = {"constant": coefs["constant"] * sum(bands["s0"][1:], bands["s0"][0].clone()) / n_all,
              "profile": coefs["profile"] * sum(bands["sw"][1:], bands["sw"][0].clone()) / n_all}
    rec = {"round": rnd, "checkpoint_sha256": sha, "lora_sha256": policy.lora_sha256(state["lora"]),
           "optimizer_steps_before": state["round"], "pooled": _metrics(pooled_pol, pooled), "bands": []}
    ref_flat = flat(policy.reference_state[name] for name, _ in policy.lora_named)
    rec["lora_distance_to_reference"] = float((flat(state["lora"][nm] for nm, _ in policy.lora_named) - ref_flat).norm())
    rec["old_distance_to_reference"] = float((flat(state["old_lora"][nm] for nm, _ in policy.lora_named)
                                              - ref_flat).norm())
    tot = {"policy": pooled_pol, **pooled}
    for b in range(BANDS):
        parts = {"policy": bands["pol"][b] / n_all, "constant": coefs["constant"] * bands["s0"][b] / n_all,
                 "profile": coefs["profile"] * bands["sw"][b] / n_all}
        rec["bands"].append({"band": b, "j": [j for j in range(K) if band(j, K) == b],
                             **{f"{k}_norm": float(v.norm()) for k, v in parts.items()},
                             **{f"{k}_share": (float(v.dot(tot[k])) / float(tot[k].dot(tot[k]))
                                               if float(tot[k].norm()) else None) for k, v in parts.items()},
                             **{f"mean_{k}": (sum(vals[k][b]) / len(vals[k][b]) if vals[k][b] else None)
                                for k in vals}})
    every = {k: [x for part in vals[k] for x in part] for k in vals}
    rec["values"] = {f"mean_{k}": sum(v) / len(v) for k, v in every.items()}
    own = target["reg"]
    rec["values"]["own_term_shape"] = ("constant" if (own is None and method == "diffusion_nft")
                                       or (own is not None and own["form"] == "velocity_mse") else "profile")
    rec["values"]["kl_value_parity_rel_error"] = abs(sums["kl"] - sums["wmse"]) / max(abs(sums["wmse"]), 1e-30)
    if not rec["values"]["kl_value_parity_rel_error"] <= PARITY_TOLERANCE:
        failures.append("kl_wmse_value_parity")
    if method == "ddpo":
        sw = sum(bands["sw"][1:], bands["sw"][0].clone())
        err = float((skl - sw).norm()) / max(float(sw.norm()), 1e-30)
        rec["gradient_parity"] = {"rel_error": err, "kl_sum_norm": float(skl.norm()), "wmse_sum_norm": float(sw.norm()),
                                  "cosine": vector_metrics(skl, sw)["cosine"]}
        if not math.isfinite(err) or err > PARITY_TOLERANCE:
            failures.append("kl_wmse_gradient_parity")
    for item, g_pol, shapes in per_prompt:
        p = {"sample_id": item["sample_id"], "zero_variance": item["zero_variance"],
             "advantages": [float(a) for a in item["advantages"]], **_metrics(g_pol, shapes)}
        p["adamw_steps"] = _steps(policy, state, g_pol, shapes, mgn, adamw_errors)
        prompts.append(p)
    restore_adapter(policy, state)
    rec["prompts"] = prompts
    rec["manual_steps"] = 3 * len(prompts)
    log(f"reg_ckpt_diag {target['id']} round {rnd}: pooled ratio constant "
        f"{rec['pooled']['constant']['ratio_to_policy']} profile {rec['pooled']['profile']['ratio_to_policy']}")
    return rec


# ---------------------------------------------------------------------------------------------------- driver
def diagnose(base, targets, unavailable, spec, policy, reward, log, out: Path, *, own_reward: bool) -> dict:
    """Shared by run() and smoke(): bank, every checkpoint of every resolved target, gates, outputs."""
    from ext.train_variant import reset_policy

    out.mkdir(parents=True, exist_ok=True)
    if spec.get("matched") is not None and spec["matched"] != MATCHED:
        raise ValueError(f"matched constants {spec['matched']} differ from the pre-registered {MATCHED}")
    if spec.get("parity_tolerance") is not None and float(spec["parity_tolerance"]) != PARITY_TOLERANCE:
        raise ValueError(f"parity_tolerance {spec['parity_tolerance']} differs from the pre-registered {PARITY_TOLERANCE}")
    failures = ["target_unavailable"] if unavailable else []
    rounds = [int(r) for r in spec["rounds"]]
    if not rounds or any(r <= 0 for r in rounds) or rounds != sorted(set(rounds)):
        raise ValueError("rounds must be increasing checkpoint rounds > 0 (round 0 is the reference adapter)")
    tc0 = (targets[0]["cfg"] if targets else base)["train"]
    K, G, n_prompts = int(tc0["acestep"]["steps"]), int(tc0["group_size"]), int(spec["n_prompts"])
    n_ddpo = sum(1 for t in targets if t["method"] == "ddpo") + sum(1 for u in unavailable if u.get("method") == "ddpo")
    expected = expected_counts(spec, n_ddpo, K)
    if spec.get("expected") is not None and dict(spec["expected"]) != expected:
        raise ValueError(f"YAML expected {spec['expected']} differs from the design {expected}")
    bad = shared_config_problems(targets)
    if bad:
        raise ValueError(f"targets differ in {bad}: one policy / reference adapter cannot serve them")
    pair_rows, adamw_errors, reports, records = [], [], {}, {}
    bank_rec = None
    if targets:
        reset_policy(policy, targets[0]["cfg"], int(tc0["lora"]["init_seed"]))
        w = RM.kl_weights(policy)
        wc = RM.config_weights(tc0)
        if len(w) != K or any(not math.isclose(a, b, rel_tol=1e-12, abs_tol=0.0) for a, b in zip(w, wc)):
            raise ValueError("the policy's transition weights differ from the configured grid")
        frozen = policy.frozen_hashes()
        states = {}
        for t in targets:
            rule = code_rule(t["runtime"])
            cfg_t = dict(t["cfg"], _lock_sha256=base["_lock_sha256"])
            try:
                states[t["id"]] = {r: B3.checked_checkpoint(cfg_t, t["run_dir"], r, policy, rule, method=t["method"])
                                   for r in rounds}
            except ValueError as e:
                unavailable.append({"id": t["id"], "method": t["method"], "reason": str(e)})
                failures.append("target_unavailable")
                continue
            first = states[t["id"]][rounds[0]][0]["code_sha256"]
            records[t["id"]] = {n: {"checkpoint": first[n], "runtime": t["runtime"][n]}
                                for n in sorted(set(first) & set(t["runtime"])) if first[n] != t["runtime"][n]}
        design = C.train_sequence(C.load_split(base, "train"))[:n_prompts]
        if len(design) != n_prompts:
            raise ValueError("not enough train prompts for the bank")
        try:
            bank = D.cohort(base, policy, reward, policy.reference_state, design, log, "reg bank (reference adapter)")
        finally:
            if own_reward:
                reward.close()
        bank_rec = {"prompts": [b["sample_id"] for b in bank], "seeds": [b["seeds"] for b in bank],
                    "scores": [b["scores"] for b in bank], "advantages": [[float(a) for a in b["advantages"]] for b in bank],
                    "zero_variance": [b["zero_variance"] for b in bank], "sha256": [b["sha256"] for b in bank]}
        plan = pair_plan(G, K)
        for t in targets:
            if t["id"] not in states:
                continue
            coefs = shape_coefficients(t["method"], w, spec.get("matched"))
            reports[t["id"]] = {"method": t["method"], "overrides": t["overrides"], "reference_term": t["reg"],
                                "label": RM.label(t["method"], t["reg"]) if t["reg"] else "formal reference term",
                                "train_fingerprint": t["train_fingerprint"], "shape_coefficients": coefs,
                                "code_differences": records[t["id"]], "checkpoints": {}}
            for r in rounds:
                state, sha = states[t["id"]][r]
                reports[t["id"]]["checkpoints"][r] = checkpoint(policy, t, r, state, sha, bank, plan, w, coefs, spec,
                                                                log, pair_rows, failures, adamw_errors)
        if policy.frozen_hashes() != frozen:
            raise RuntimeError("Frozen model weights changed in the diagnostic")
    if adamw_errors and not all(math.isfinite(e) and e <= D.ADAMW_TOLERANCE for e in adamw_errors):
        failures.append("adamw_analytic_decomposition")
    ck = [c for rep in reports.values() for c in rep["checkpoints"].values()]
    counts = {"targets": len(reports), "checkpoints": len(ck), "pairs": len(pair_rows),
              "manual_steps": sum(c["manual_steps"] for c in ck),
              "gradient_parity_checks": sum(1 for c in ck if "gradient_parity" in c)}
    summary = {tid: {r: {"own_shape": c["values"]["own_term_shape"],
                         "pooled_ratio": {s: c["pooled"][s]["ratio_to_policy"] for s in SHAPES},
                         "mean_rel_change": {s: sum(p["adamw_steps"][s]["rel_change_vs_zero"] for p in c["prompts"])
                                             / len(c["prompts"]) for s in SHAPES},
                         "lora_distance_to_reference": c["lora_distance_to_reference"],
                         **{k: c["values"][k] for k in ("mean_mse_sde", "mean_kl", "mean_msefwd")}}
                     for r, c in rep["checkpoints"].items()} for tid, rep in reports.items()}
    pair_csv = out / "reg_ckpt_pairs.csv"
    C.write_csv(pair_csv, pair_rows, PAIR_FIELDS)
    path = out / "reg_ckpt_diag.json"
    body = {"design": "PHASE2X_REG_PREREG.md section 6: ANALYSIS ONLY - matched-regularization gradients and true "
                      "AdamW steps on saved checkpoints; OFF-POLICY Base bank (never the on-policy gradient of a trained "
                      "checkpoint).", "rounds": rounds, "n_prompts": n_prompts, "pair_plan": "index j on clip j mod G",
            "grid_weights": None if not targets else w, "matched": spec.get("matched") or MATCHED,
            "parity_tolerance": PARITY_TOLERANCE,
            "adamw_tolerance": D.ADAMW_TOLERANCE, "max_adamw_analytic_rel_error": max(adamw_errors, default=None),
            "bank": bank_rec, "unavailable": unavailable, "targets": reports, "summary": summary,
            "failures": sorted(set(failures)), "counts": counts, "expected": expected,
            "gpu": policy.gpu_name() if policy is not None else None, "data_lock_sha256": base.get("_lock_sha256")}
    C.write_json(path, body)
    return {"counts": counts, "expected": expected, "failed": sorted(set(failures)), "outputs": [path, pair_csv],
            "extra": {"max_adamw_analytic_rel_error": body["max_adamw_analytic_rel_error"],
                      "unavailable": [u["id"] for u in unavailable], "summary": summary}}


def run(cfg, exp, out, log=print, *, policy=None, reward=None):
    """`reg_ckpt_diag` handler of ext/run_ext.py (real checkpoints, M3; refuses mock / limited runs)."""
    import reward as R
    from algorithms.policy import build_policy
    from ext import is_limited, run_flags
    from ext.train_variant import formal_base

    if is_limited(cfg) or run_flags(cfg)["mock_rm"]:
        raise ValueError("This real-checkpoint diagnostic requires the approved full design and the M3 scorer")
    if exp.get("prior_attempt") is not None:
        raise ValueError("reg_ckpt_diag has no retry lineage")
    base = formal_base(cfg)
    base["_lock_sha256"] = C.verify_lock(base)["sha256"]
    targets, unavailable = [], []
    for tid in exp["targets"]:
        try:
            targets.append(resolve_target(base, tid))
        except (ValueError, FileNotFoundError) as e:
            spec = {}
            try:
                from ext import run_ext
                spec = run_ext.load_experiment(tid)
            except Exception:  # noqa: BLE001 - the reason above is the record
                pass
            from ext.train_variant import METHOD_ALIASES
            unavailable.append({"id": tid, "method": METHOD_ALIASES.get(str(spec.get("method"))), "reason": str(e)})
            log(f"reg_ckpt_diag: target {tid} unavailable: {e}")
    own = reward is None
    if targets:
        if policy is None:
            policy = build_policy(targets[0]["cfg"])
        if reward is None:
            reward = R.build_reward(targets[0]["cfg"], mock=False)
    res = diagnose(base, targets, unavailable, exp, policy, reward, log, Path(out), own_reward=own and targets != [])
    return result(res["counts"], res["expected"], failed=res["failed"], outputs=res["outputs"], **res["extra"])


def smoke(cfg, rspec: dict, plans: dict, out: Path, *, policy, reward, log) -> dict:
    """P2X_REG_smoke: the same diagnostic on the smoke sub-runs (plans from train_variant.run_smoke; their checks are
    run_smoke's). SMOKE - not a result."""
    from ext.train_variant import formal_base

    base = formal_base(cfg)
    base["_lock_sha256"] = C.verify_lock(base)["sha256"]
    names = list(rspec.get("variants") or plans)
    targets = []
    for name in names:
        p = plans[name]
        reg = (p["cfg"]["train"].get("ext") or {}).get("reference_term")
        targets.append({"id": name, "method": p["method"], "overrides": None, "cfg": p["cfg"], "run_dir": p["run_dir"],
                        "reg": reg, "runtime": runtime_record(reg), "train_fingerprint": p["train_fingerprint"]})
    spec = {"targets": names, "rounds": list(rspec["rounds"]), "n_prompts": int(rspec.get("n_prompts", 1)),
            "parity_tolerance": PARITY_TOLERANCE}
    return diagnose(base, targets, [], spec, policy, reward, log, Path(out), own_reward=False)
