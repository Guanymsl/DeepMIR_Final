"""Matched-regularization variants of the reference term (ext/docs/PHASE2X_REG_PREREG.md, section 2 = the math). Extension only, opt-in: NOT used by any formal run or by any YAML that existed before
this module. Only an experiment with `overrides: reference_term: {...}` reaches it (ext/train_variant.apply_overrides
-> ExtTrainer.update); without that key the formal algorithms/ddpo.ddpo_update and algorithms/diffusion_nft.nft_update
run unchanged, and the resolved config, the training fingerprint and the trainer code record are untouched (this file
joins the checkpoint code record only in reference_term runs).

Runtime algebra (gcca GuidedPolicy.transition 'flow_sde'; KL line algorithms/ddpo.py:93-94):
  mean_k(theta) = a_k x_k + b_k v_theta(x_k, t_k),   std_k = sigma_k        (a_k, b_k, sigma_k: grid + noise level only)
  KL_k (code)   = mean_elem (mean_theta - mean_ref)^2 / (2 sigma_k^2) = w_k mean_elem (v_theta - v_ref)^2,
  w_k           = b_k^2 / (2 sigma_k^2)        (x_k is the cached pre-action state: a_k x_k cancels in exact arithmetic)
NFT reference term (temporal_nft/tnft/objective.py:35-36): c_ref * mean_elem (v_theta - v_ref)^2 at the forward-noised
x_t = (1 - t) x_0 + t eps, with ONE constant c_ref for every (clip, t).

`reference_term` forms (one mapping, validated by resolve_reference_term into train.ext["reference_term"]):
  {form: velocity_mse, coefficient: c}   DDPO only, "modified DDPO-MSE" (ablation): beta KL_k is replaced by
                                         c mean_elem (v_theta - v_ref)^2 at the DDPO state x_k, the same c for every k.
                                         Not a KL.
  {form: ddpo_weighted_mse, kl_beta: b}  per-grid-index coefficient c_k = b w_k (the clip's training grid index k).
  {form: ddpo_weighted_mse, grid_mean: m}   c_k = m w_k / wbar, wbar = (1/K) sum_{k<K} w_k (the DDPO profile normalised
                                         to the uniform-grid mean m; equal to kl_beta = m / wbar).
     on DDPO: the formal KL term computed as c_k mean_elem (v_theta - v_ref)^2. With b = train.ddpo.kl_beta it is the
              implementation-equivalence arm (reproduction): it reproduces the formal loss and gradient up to fp32
              rounding (tests/test_reg_match.py), so its run must reproduce the formal DDPO run in distribution.
     on NFT:  "NFT DDPO-shaped weighted MSE" (ablation): c_ref -> c_k on the NFT forward-noised x_t. NOT a policy KL
              (NFT has no transition density; only the coefficient profile is DDPO's).
NFT + constant velocity MSE is the existing term (set nft.reference_coefficient; no new code).
The update functions are copies of the formal ones with only the reference term made pluggable; with reg=None /
coefs=None they are bit-identical to the formal updates (tests/test_reg_match.py).
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
FORMS = {"velocity_mse": ("coefficient",), "ddpo_weighted_mse": ("kl_beta", "grid_mean")}
LABELS = {("ddpo", "velocity_mse"): "modified DDPO-MSE (ablation: constant velocity MSE replaces the KL)",
          ("diffusion_nft", "ddpo_weighted_mse"): "NFT DDPO-shaped weighted MSE (ablation; not a policy KL)",
          ("ddpo", "ddpo_weighted_mse"): "DDPO KL computed as weighted velocity MSE (reproduction / "
                                         "implementation-equivalence check, not a method)"}
REG_FIELDS = ["reference_term_form", "reg_coef_mean", "reg_velocity_mse", "reg_term"]
# overrides a reference_term run may combine with: the plain keys of ext/ddpo_checkpoint_step.PLAIN_OVERRIDES without
# the method's own coefficient (which the reference_term replaces). Everything else (adaptive reference, backend, the
# batch path, EMA, samplers, estimators, reward correction, adaptive G, old decay) was never run together with it and
# is refused.
COMPATIBLE = frozenset({"reference_term", "seed", "learning_rate", "rounds", "prompt_order"})


def code_record() -> dict:
    """{code name: LF-normalised sha256} of this module, as ext/train_variant.ext_code_record records its files."""
    import common as C
    f = HERE / "reg_match.py"
    return {C._code_name(f): hashlib.sha256(f.read_bytes().replace(b"\r\n", b"\n")).hexdigest()}


# ---------------------------------------------------------------------------------------------------- resolution
def _positive(v, what: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) or float(v) <= 0:
        raise ValueError(f"reference_term {what} must be a finite number > 0, got {v!r}")
    return float(v)


def resolve_reference_term(spec, method: str, tc: dict, overrides: dict | None = None) -> dict:
    """Strict validation of the override -> the resolved mapping recorded in train.ext["reference_term"].
    `overrides` = the experiment's whole override mapping (combinations outside COMPATIBLE are refused)."""
    if not isinstance(spec, dict) or "form" not in spec:
        raise ValueError(f"reference_term must be a mapping with `form` ({sorted(FORMS)}), got {spec!r}")
    form = str(spec["form"])
    if form not in FORMS:
        raise ValueError(f"reference_term form {form!r} unknown ({sorted(FORMS)})")
    keys = [k for k in FORMS[form] if k in spec]
    if len(keys) != 1 or set(spec) != {"form", keys[0]}:
        raise ValueError(f"reference_term form {form} needs `form` and exactly one of {list(FORMS[form])}, "
                         f"got {sorted(spec)}")
    if (method, form) not in LABELS:
        raise ValueError(f"reference_term form {form} does not apply to {method}: NFT + constant velocity MSE is the "
                         "existing term (set nft.reference_coefficient)")
    ov = dict(overrides or {})
    clash = sorted(set(ov) - COMPATIBLE)
    if clash:
        raise ValueError(f"reference_term replaces the reference term; not combined with {clash} "
                         f"(allowed: {sorted(COMPATIBLE - {'reference_term'})})")
    if int(tc["prompts_per_round"]) != 1:
        raise ValueError("reference_term needs prompts_per_round = 1")
    if tc["ddpo"]["transition"] != "flow_sde":
        raise ValueError("reference_term weights are defined on the flow_sde transition")
    return {"form": form, keys[0]: _positive(spec[keys[0]], keys[0])}   # the human label stays out: label()


def label(method: str, reg: dict) -> str:
    """Report label of a resolved reference_term (never part of the resolved config / fingerprint)."""
    return LABELS[(method, reg["form"])]


# ---------------------------------------------------------------------------------------------------- algebra
def transition_coefficients(policy, k: int) -> tuple[float, float, float]:
    """(a_k, b_k, sigma_k) with mean = a_k x + b_k v, read off the policy's own `transition` with float64 probes."""
    one, zero = torch.ones(1, dtype=torch.float64), torch.zeros(1, dtype=torch.float64)
    m0, std = policy.transition(zero, zero, k)
    mx, _ = policy.transition(one, zero, k)
    mv, _ = policy.transition(zero, one, k)
    if float(m0) != 0.0:
        raise ValueError("transition mean is not homogeneous-linear in (x, v)")
    return float(mx), float(mv), float(std)


def kl_weights(policy) -> list[float]:
    """w_k = b_k^2 / (2 sigma_k^2) for k = 0..K-1. beta * w_k is the velocity-MSE coefficient equivalent to the formal
    per-element KL term beta * KL_k (same per-element mean over T x C)."""
    out = []
    for k in range(int(policy.K)):
        _, b, s = transition_coefficients(policy, k)
        out.append(b * b / (2.0 * s * s))
    return out


def closed_form_weight(t: float, t_next: float, t1: float, noise_level: float) -> float:
    """Independent simplification of w_k for flow_sde (s^2 = a^2 t / (1 - t), t = 1 -> 1 - t_1):
    t < 1: (1 + a^2/2)^2 (-dt) (1 - t) / (2 a^2 t);   t = 1: (-dt) (1 - t_1) / (2 a^2)."""
    a2, dt = noise_level ** 2, t_next - t
    if t >= 1.0:
        return (-dt) * (1.0 - t1) / (2.0 * a2)
    return (1.0 + a2 / 2.0) ** 2 * (-dt) * (1.0 - t) / (2.0 * a2 * t)


def coefficients(reg: dict, w: list[float]) -> list[float]:
    """Per-grid-index reference coefficient c_k of a resolved reference_term (w = kl_weights)."""
    K = len(w)
    if reg["form"] == "velocity_mse":
        return [float(reg["coefficient"])] * K
    if "kl_beta" in reg:
        b = float(reg["kl_beta"])
        return [b * wk for wk in w]
    wbar = sum(w) / K
    m = float(reg["grid_mean"])
    return [m * wk / wbar for wk in w]


def effective_kl_beta(reg: dict, w: list[float]) -> float | None:
    """The beta with c_k = beta w_k (ddpo_weighted_mse), None for the constant form."""
    if reg["form"] != "ddpo_weighted_mse":
        return None
    return float(reg["kl_beta"]) if "kl_beta" in reg else float(reg["grid_mean"]) / (sum(w) / len(w))


class TransitionStub:
    """The runtime GuidedPolicy.transition on a bare grid (no model): ts = gcca time_grid(steps, shift)."""

    def __init__(self, steps: int, shift: float, noise_level: float, transition: str = "flow_sde"):
        from algorithms import setup_paths
        setup_paths()                                  # tnft (hash-checked) -> $GCCA_ROOT/src on sys.path
        from gcca.ace_step.policy import GuidedPolicy, time_grid
        self.K, self.ts = int(steps), time_grid(int(steps), float(shift))
        self.noise_level, self.transition_type = float(noise_level), transition
        self._t = GuidedPolicy.transition

    def transition(self, x, v, k):
        return self._t(self, x, v, k)


def config_weights(tc: dict) -> list[float]:
    """kl_weights of the configured grid (train.acestep steps / shift, train.ddpo noise level / transition)."""
    a, d = tc["acestep"], tc["ddpo"]
    return kl_weights(TransitionStub(int(a["steps"]), float(a["shift"]), float(d["noise_level"]), d["transition"]))


def trainer_coefficients(policy, reg: dict, tc: dict) -> tuple[list[float], list[float]]:
    """(w_k, c_k) from the RUNTIME policy's transition, checked against the configured grid (log_checks recomputes them
    from the config) -> raises if the two differ or a weight is not finite and > 0."""
    w = kl_weights(policy)
    if len(w) != len(policy.ts) - 1 or not all(math.isfinite(x) and x > 0 for x in w):
        raise ValueError("reference_term: invalid flow-SDE grid weights")
    wc = config_weights(tc)
    if len(wc) != len(w) or any(not math.isclose(a, b, rel_tol=1e-12, abs_tol=0.0) for a, b in zip(w, wc)):
        raise ValueError("reference_term: the policy's transition weights differ from the configured grid")
    return w, coefficients(reg, w)


# ---------------------------------------------------------------------------------------------------- DDPO
def ddpo_update_reg(policy, opt, trajs, timesteps, advantages, dcfg: dict, adv_clip: float, max_grad_norm: float,
                    round_index: int, loss_scale: float = 1.0, reg: dict | None = None,
                    coefs: list[float] | None = None) -> dict:
    """algorithms/ddpo.ddpo_update with a pluggable reference term (reg = train.ext["reference_term"]; None = the
    formal beta KL_k, bit-identical). coefs = coefficients(reg, kl_weights(policy)) (one per grid index). Replay checks,
    PPO term, backward layout, clip and step are the formal ones. The exact per-element KL is always computed and
    logged (`ddpo_kl`, `reference_deviation`), so every DDPO form reports the same deviation quantity."""
    from algorithms import NonRetryableError
    from algorithms.ddpo import ReplayError, ppo_loss
    n = len(trajs)
    clip, beta = float(dcfg["clip_range"]), float(dcfg["kl_beta"])
    rec_above, abort_above = float(dcfg["parity"]["record_above"]), float(dcfg["parity"]["abort_above"])
    if int(dcfg.get("inner_epochs", 1)) != 1:
        raise ValueError("Expr4 DDPO uses exactly one inner epoch (one optimizer.step() per round)")
    form = None if reg is None else reg["form"]
    if form not in (None, "velocity_mse", "ddpo_weighted_mse"):
        raise ValueError(f"reference_term form {form!r} is not a DDPO form")
    if form is not None and (coefs is None or len(coefs) != len(policy.ts) - 1):
        raise ValueError("a reference_term DDPO update needs one coefficient per grid index (coefficients())")
    dev = policy.device
    adv = torch.as_tensor(advantages, dtype=torch.float32).clamp(-adv_clip, adv_clip)
    for tr in trajs:
        if list(tr.timesteps) != list(policy.ts):
            raise ReplayError("rollout time grid differs from the replay time grid")
    # 1. frozen reference (initial LoRA), cached before any backward pass (+ its velocity for the MSE forms)
    ref_means, ref_vel = {}, {}
    with torch.no_grad(), policy.use_state(policy.reference_state):
        for i, tr in enumerate(trajs):
            for j in timesteps[i]:
                out = policy.log_probability(tr, j)
                ref_means[i, j] = out[2].float().cpu()
                if form is not None:
                    ref_vel[i, j] = out[3].float().cpu()
                del out
    # 2. old log-probs in the training layout + replay checks (formal)
    old, events = {}, []
    parity_max = mean_gap_max = 0.0
    for i, tr in enumerate(trajs):
        frames, channels = tr.xs.shape[-2:]
        eps = policy.replay_noise(tr)
        for j in timesteps[i]:
            out = policy.log_probability(tr, j)
            old[i, j] = out[1][0].detach()
            with torch.no_grad():
                x = tr.xs[j][None].to(dev)
                _, std = policy.transition(x, out[3].detach(), j)
                if std != tr.stds[j]:
                    raise ReplayError(f"round {round_index} sample {i} step {j}: replay std {std!r} != rollout {tr.stds[j]!r}")
                a = tr.xs[j + 1][None].to(dev)
                gap_mean = float(((out[2].detach().float() - (a - std * eps[j][None])).abs().max()) / std)
            del out
            gap = float(abs(old[i, j] - tr.logp_joint[j].to(old[i, j].device))) / (frames * channels)
            parity_max = max(parity_max, gap)
            mean_gap_max = max(mean_gap_max, gap_mean)
            if gap > rec_above:
                events.append({"round": round_index, "sample": i, "step": j, "gap": gap,
                               "action": "abort" if gap > abort_above else "recorded"})
            if gap > abort_above:
                err = ReplayError(f"DDPO rollout/replay log-prob gap {gap:.4g} > {abort_above} at round {round_index}, "
                                  f"sample {i}, step {j}")
                err.events = events
                raise err
    # 3. one inner epoch, one optimizer step
    opt.zero_grad(set_to_none=True)
    recs, backward, first_pass = [], 0, 0.0
    for i, tr in enumerate(trajs):
        frames, channels = tr.xs.shape[-2:]
        for j in timesteps[i]:
            _, joint, mean, v = policy.log_probability(tr, j)
            diff = (joint[0] - old[i, j]) / (frames * channels)
            loss, active, ratio = ppo_loss(diff, adv[i].to(dev), clip)
            first_pass = max(first_pass, float(abs(diff.detach())))
            if first_pass > float(dcfg["first_pass_limit"]):
                raise ReplayError(f"DDPO first-pass log-ratio {first_pass:.3g} exceeds {dcfg['first_pass_limit']} "
                                  f"(round {round_index}, step {j})")
            kl = (mean - ref_means[i, j].to(dev)).square().mean() / (2 * tr.stds[j] ** 2)
            if form is None:
                coef, vmse = beta, None
                loss = loss + beta * kl
            else:
                vmse = (v.float() - ref_vel[i, j].to(dev)).square().mean()
                coef = float(coefs[j])
                loss = loss + coef * vmse
            if not torch.isfinite(loss):
                raise NonRetryableError(f"non-finite DDPO loss at round {round_index}")
            ((loss if loss_scale == 1.0 else loss * loss_scale) / (n * len(timesteps[i]))).backward()
            backward += 1
            r = float(ratio.detach())
            recs.append({"loss": float(loss.detach()), "kl": float(kl.detach()), "outside": abs(r - 1) > clip,
                         "clipped": not bool(active), "coef": coef,
                         "vmse": None if vmse is None else float(vmse.detach()),
                         "term": float((coef * (kl if vmse is None else vmse)).detach())})
    norm = torch.nn.utils.clip_grad_norm_(policy.lora_params, max_grad_norm)
    if not torch.isfinite(norm):
        raise NonRetryableError(f"non-finite DDPO gradient norm at round {round_index}")
    opt.step()
    m = len(recs)
    out = {"loss": sum(r["loss"] for r in recs) / m, "grad_norm": float(norm), "backward_calls": backward,
           "optimizer_steps": 1, "loss_inputs": adv.tolist(),
           "ddpo_kl": sum(r["kl"] for r in recs) / m, "reference_deviation": sum(r["kl"] for r in recs) / m,
           "ddpo_clip_fraction": sum(r["clipped"] for r in recs) / m,
           "ddpo_ratio_outside_fraction": sum(r["outside"] for r in recs) / m,
           "logprob_check_max": parity_max, "ddpo_parity_events": len(events), "parity_events": events,
           "ddpo_first_pass_max": first_pass, "ddpo_mean_gap_max": mean_gap_max}
    if form is not None:
        out.update(reference_term_form=form, reg_coef_mean=sum(r["coef"] for r in recs) / m,
                   reg_velocity_mse=sum(r["vmse"] for r in recs) / m, reg_term=sum(r["term"] for r in recs) / m)
    return out


# ---------------------------------------------------------------------------------------------------- NFT
def nft_update_reg(policy, opt, items, weights, timesteps, noise_seeds, ncfg: dict, adv_clip: float,
                   max_grad_norm: float, round_index: int, loss_scale: float = 1.0,
                   coefs: list[float] | None = None) -> dict:
    """algorithms/diffusion_nft.nft_update with the reference coefficient a function of the grid index j
    (coefs[j]; None = the formal constant ncfg["reference_coefficient"], bit-identical). The loss is still the reviewed
    tnft.objective.nft_loss, called with reference_coefficient = coefs[j] for that (clip, j)."""
    from algorithms import NonRetryableError, setup_paths
    setup_paths()
    from tnft.objective import nft_loss
    G, dev = len(items), policy.device
    if coefs is not None and len(coefs) != len(policy.ts) - 1:
        raise ValueError("a reference_term NFT update needs one coefficient per grid index (coefficients())")
    opt.zero_grad(set_to_none=True)
    losses, pol, dev_ref, dev_old, cs, terms, backward = [], [], [], [], [], [], 0
    for k, (clean, cond) in enumerate(items):
        x0 = clean.to(dev)
        js = timesteps[k]
        for j in js:
            t = torch.tensor([policy.ts[j]], device=dev)
            g = torch.Generator(device=dev).manual_seed(int(noise_seeds[k][j]))
            noise = torch.randn(x0.shape, generator=g, device=dev)
            xt = (1 - t[:, None, None]) * x0 + t[:, None, None] * noise
            with torch.no_grad():
                with policy.use_state(policy.old_state):
                    old = policy.velocity(xt, t, cond).detach()
                with policy.use_state(policy.reference_state):
                    ref = policy.velocity(xt, t, cond).detach()
            cur = policy.velocity(xt, t, cond)
            c = float(ncfg["reference_coefficient"]) if coefs is None else float(coefs[j])
            loss, d = nft_loss(cur, old, ref, x0, xt, t, weights[k:k + 1].to(dev), beta=float(ncfg["beta"]),
                               adv_clip=adv_clip, reference_coefficient=c)
            if not torch.isfinite(loss):
                raise NonRetryableError(f"non-finite NFT loss at round {round_index}")
            ((loss if loss_scale == 1.0 else loss * loss_scale) / (G * len(js))).backward()
            backward += 1
            losses.append(float(loss.detach()))
            pol.append(float(d["policy_loss"]))
            dev_ref.append(float(d["reference_deviation"]))
            dev_old.append(float(d["old_deviation"]))
            cs.append(c)
            terms.append(c * float(d["reference_deviation"]))
            del cur, old, ref, loss
    norm = torch.nn.utils.clip_grad_norm_(policy.lora_params, max_grad_norm)
    if not torch.isfinite(norm):
        raise NonRetryableError(f"non-finite NFT gradient norm at round {round_index}")
    opt.step()
    decay = policy.update_old(round_index, int(ncfg["old_decay_type"]))
    m = len(losses)
    out = {"loss": sum(losses) / m, "grad_norm": float(norm), "backward_calls": backward, "optimizer_steps": 1,
           "loss_inputs": weights.tolist(), "nft_policy_loss": sum(pol) / m,
           "reference_deviation": sum(dev_ref) / m, "nft_old_deviation": sum(dev_old) / m, "nft_old_decay": decay}
    if coefs is not None:
        out.update(reference_term_form="ddpo_weighted_mse", reg_coef_mean=sum(cs) / m,
                   reg_velocity_mse=sum(dev_ref) / m, reg_term=sum(terms) / m)
    return out


# ---------------------------------------------------------------------------------------------------- trainer hooks
def trainer_update(trainer, r: int, ro: dict, adv, ts, *, ddpo_cfg=None, nft_cfg=None, loss_scale: float = 1.0):
    """train.Trainer.update for a run with train.ext["reference_term"] (same arguments, same scheduler step)."""
    from algorithms.diffusion_nft import nft_weights
    p, tc, reg = trainer.policy, trainer.tc, trainer.reg
    clip = float(tc["advantage"]["clip"])
    if trainer.method == "ddpo":
        m = ddpo_update_reg(p, trainer.opt, ro["trajs"], ts, adv, ddpo_cfg or tc["ddpo"], clip,
                            float(tc["max_grad_norm"]), r, loss_scale=loss_scale, reg=reg, coefs=trainer.reg_coefs)
        kind = "clipped advantage A_i (DDPO)"
    else:
        if reg["form"] != "ddpo_weighted_mse":
            raise ValueError(f"reference_term form {reg['form']} is not an NFT form")
        m = nft_update_reg(p, trainer.opt, ro["items"], nft_weights(adv, clip), ts, trainer.noise_seeds(r, ts),
                           nft_cfg or tc["diffusion_nft"], clip, float(tc["max_grad_norm"]), r, loss_scale=loss_scale,
                           coefs=trainer.reg_coefs)
        kind = "optimality weight r_i (DiffusionNFT)"
    trainer.sched.step()
    return m, kind


def log_row(method: str, reg: dict, m: dict, w: list[float]) -> dict:
    """Training-log fields of a reference_term round: REG_FIELDS from the update metrics, plus the coefficient columns
    of the extension log made truthful (kl_beta_used = the effective beta of the DDPO weighted form, empty for the
    constant form; reference_coefficient_used empty for NFT: the per-index coefficient is in reg_coef_mean)."""
    row = {k: m.get(k) for k in REG_FIELDS}
    if method == "ddpo":
        row["kl_beta_used"] = effective_kl_beta(reg, w)
    else:
        row["reference_coefficient_used"] = None
    return row


# ---------------------------------------------------------------------------------------------------- log checks
def log_checks(rows: list[dict], reg: dict, tc: dict) -> dict:
    """Training-log checks of a reference_term run (ext/train_variant.verify_run and _log_checks):
    reg_columns_consistent   every row carries the form, and reg_coef_mean equals the coefficient the resolved
                             override implies for that row's logged timesteps (mean over the round's (clip, k) pairs of
                             c_k, c_k recomputed from the configured grid), rel 1e-9 (pure bookkeeping);
    reg_equiv_kl_parity      DDPO weighted form only: reg_term == beta_eff * ddpo_kl per round (rel 1e-3 + 1e-12 abs),
                             i.e. the weighted MSE reproduces the exact KL on the run's own numerics."""
    w = config_weights(tc)
    c = coefficients(reg, w)

    def want(r):
        js = [int(j) for clip in r["timesteps"].split("|") for j in clip.split(",")]
        return sum(c[j] for j in js) / len(js)

    cols = bool(rows) and all(r.get("reference_term_form") == reg["form"] for r in rows)
    out = {"reg_columns_consistent": cols and all(math.isclose(float(r["reg_coef_mean"]), want(r), rel_tol=1e-9)
                                                  for r in rows)}
    if reg["form"] == "ddpo_weighted_mse" and rows and rows[0].get("method") == "ddpo":
        b = effective_kl_beta(reg, w)            # abs floor 1e-12: round 1 has KL = MSE = 0 exactly (reference adapter)
        out["reg_equiv_kl_parity"] = cols and all(abs(float(r["reg_term"]) - b * float(r["ddpo_kl"]))
                                                  <= 1e-3 * abs(b * float(r["ddpo_kl"])) + 1e-12 for r in rows)
    return out
