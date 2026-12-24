"""Wave 33 E1: training with the LoRA active only on a fixed part of the noise schedule (phase3/docs/W33_MECHANISM_PREREG.md,
GPU_SPEC v2.1 section 4). train_variant override `lora_gate: low06 | high06` (t_c = 0.6, fixed before the gating data).

The gate holds for the whole run: rollouts, in-training validation and the final evaluation are sampled through
ext/lora_gate.LoraGate (refresh="always"), and the loss keeps only the drawn timesteps on which the LoRA is active.
* The timestep draw is the control's own (same seeds, 4 of the 50 steps per clip without replacement). A drawn step on which
  the LoRA is off is dropped: its loss has no gradient, and calling backward() on it would raise.
* Every term is divided by the nominal G x 4, not by the number of kept terms, so a kept term has exactly the weight it
  has in the control. A clip without any kept term contributes nothing; a round without any kept term is refused when the
  config is resolved (the draw is deterministic, so this is known before the run; it does not happen for seed 42).
* The kept terms use the control's noise seeds (keyed by round, clip and step).
Logged per round (GATE_LOG); `timesteps` stays the full draw, so the column is the control's. verify_run re-derives the draw,
the kept steps and the counts from the log."""
from __future__ import annotations

from contextlib import contextmanager

import torch

import common as C
from ext import lora_gate as LG

NAMES = ("low06", "high06")
COMPATIBLE = ("seed", "nft.reference_coefficient", "spectral_constraint", "lora_gate")    # the matched control's own keys
GATE_LOG = ["lora_gate", "gate_kept", "gate_terms", "gate_empty_clips", "gate_on_calls", "gate_refreshes"]
CODE = ("gated_train.py", "lora_gate.py", "w33.py")


def settings(v, method: str, overrides: dict) -> str:
    """Validated lora_gate (NFT only, beside the control's own overrides only)."""
    if method != "diffusion_nft":
        raise ValueError("lora_gate applies to diffusion_nft only")
    if v not in NAMES:
        raise ValueError(f"lora_gate must be one of {list(NAMES)}, got {v!r}")
    bad = sorted(set(overrides) - set(COMPATIBLE))
    if bad:
        raise ValueError(f"lora_gate is pre-registered beside {list(COMPATIBLE[:3])} only, got {bad}")
    if overrides.get("spectral_constraint", {"mode": "control"}).get("mode") != "control":
        raise ValueError("lora_gate: spectral_constraint may only be the logging control")
    return v


# ------------------------------------------------------------------------------------------------------ the kept timesteps
def drawn(tc: dict, r: int) -> list[list[int]]:
    """The timestep draw of round r (ExtTrainer.timesteps for one prompt per round, uniform sampling)."""
    salt = (tc.get("ext") or {}).get("seed")
    salt = () if salt is None else (f"s{salt}",)
    steps, n = int(tc["acestep"]["steps"]), int(tc["train_timesteps_per_sample"])
    return [torch.randperm(steps, generator=torch.Generator().manual_seed(
        C.seed_for("expr4_train", *salt, r, k, "timestep")))[:n].tolist() for k in range(int(tc["group_size"]))]


def kept(ts: list[list[int]], name: str, steps: int) -> list[list[int]]:
    on = LG.gate_steps(name, steps)
    return [[j for j in js if j in on] for js in ts]


def kept_total(tc: dict) -> int:
    """Backward calls of the complete run (its expected count); a round without any kept term is refused here."""
    name, steps, total = tc["ext"]["lora_gate"], int(tc["acestep"]["steps"]), 0
    for r in range(1, int(tc["rounds"]) + 1):
        n = sum(len(js) for js in kept(drawn(tc, r), name, steps))
        if n == 0:
            raise ValueError(f"lora_gate {name}: round {r} has no timestep on which the LoRA is active (not implemented)")
        total += n
    return total


# ------------------------------------------------------------------------------------------------------ sampling
@contextmanager
def gated_sampling(policy, name: str, records: list, *, steps: int):
    """Every policy.sample (also through policy.generate) runs under the gate; one record per finished clip. A gate that
    did not do what it should is not retried."""
    from algorithms import NonRetryableError
    from ext import w33 as W
    if "sample" in vars(policy):
        raise RuntimeError("policy.sample is already wrapped (nested gates are not supported)")
    stock = policy.sample
    gate = LG.LoraGate(policy.model.decoder, policy.lora_toggles(), LG.gate_steps(name, steps), steps, refresh="always")

    def sample(caption, seeds, old=True):
        if len(seeds) != 1:
            raise NonRetryableError("a gated sample call takes one seed")
        gate.reset()
        out = stock(caption, seeds, old=old)
        try:
            records.append({"seed": int(seeds[0]), **W.gate_record(gate, policy.ts)})
        except RuntimeError as e:
            raise NonRetryableError(f"lora_gate {name}: {e}") from e
        return out

    policy.sample = sample
    try:
        with gate:
            yield gate
    finally:
        del policy.sample


def totals(records: list[dict], name: str) -> dict:
    return {"condition": name, "clips": len(records), "gate_calls": sum(x["gate_calls"] for x in records),
            "on_calls": sum(x["on_calls"] for x in records), "cache_refreshes": sum(x["cache_refreshes"] for x in records)}


# ------------------------------------------------------------------------------------------------------ the update
def nft_update(policy, opt, items, weights, ts_kept, noise_seeds, ncfg: dict, adv_clip: float, max_grad_norm: float,
               round_index: int, nominal: int) -> dict:
    """algorithms.diffusion_nft.nft_update with clips of unequal length: each term / (G x nominal), empty clips skipped.
    With nothing dropped it is the same computation (tests/test_w33_e1.py)."""
    from algorithms import NonRetryableError
    from algorithms.diffusion_nft import nft_loss
    G, dev = len(items), policy.device
    if not any(ts_kept):
        raise NonRetryableError(f"no active timestep at round {round_index}")
    opt.zero_grad(set_to_none=True)
    losses, pol, dev_ref, dev_old, backward = [], [], [], [], 0
    for k, (clean, cond) in enumerate(items):
        if not ts_kept[k]:
            continue
        x0 = clean.to(dev)
        for j in ts_kept[k]:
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
            loss, d = nft_loss(cur, old, ref, x0, xt, t, weights[k:k + 1].to(dev), beta=float(ncfg["beta"]),
                               adv_clip=adv_clip, reference_coefficient=float(ncfg["reference_coefficient"]))
            if not torch.isfinite(loss):
                raise NonRetryableError(f"non-finite NFT loss at round {round_index}")
            (loss / (G * nominal)).backward()
            backward += 1
            losses.append(float(loss.detach()))
            pol.append(float(d["policy_loss"]))
            dev_ref.append(float(d["reference_deviation"]))
            dev_old.append(float(d["old_deviation"]))
            del cur, old, ref, loss
    norm = torch.nn.utils.clip_grad_norm_(policy.lora_params, max_grad_norm)
    if not torch.isfinite(norm):
        raise NonRetryableError(f"non-finite NFT gradient norm at round {round_index}")
    opt.step()
    decay = policy.update_old(round_index, int(ncfg["old_decay_type"]))
    m = len(losses)
    return {"loss": sum(losses) / m, "grad_norm": float(norm), "backward_calls": backward, "optimizer_steps": 1,
            "loss_inputs": weights.tolist(), "nft_policy_loss": sum(pol) / m, "reference_deviation": sum(dev_ref) / m,
            "nft_old_deviation": sum(dev_old) / m, "nft_old_decay": decay}


def trainer_update(tr, r: int, ro: dict, adv, ts, *, nft_cfg=None, loss_scale: float = 1.0) -> tuple[dict, str]:
    """Trainer.update of a gated run."""
    from algorithms.diffusion_nft import nft_weights
    p, tc = tr.policy, tr.tc
    if loss_scale != 1.0:
        raise ValueError("lora_gate runs take no loss_scale")
    clip = float(tc["advantage"]["clip"])
    tk = kept(ts, tr.gate, int(tc["acestep"]["steps"]))
    m = nft_update(p, tr.opt, ro["items"], nft_weights(adv, clip), tk, tr.noise_seeds(r, ts), nft_cfg or tc["diffusion_nft"],
                   clip, float(tc["max_grad_norm"]), r, int(tc["train_timesteps_per_sample"]))
    tr.sched.step()
    return m, "optimality weight r_i (DiffusionNFT)"


# ------------------------------------------------------------------------------------------------------ log
def log_row(name: str, ts, steps: int, records: list[dict]) -> dict:
    tk, t = kept(ts, name, steps), totals(records, name)
    return {"lora_gate": name, "gate_kept": "|".join(",".join(map(str, js)) for js in tk),
            "gate_terms": sum(map(len, tk)), "gate_empty_clips": sum(not js for js in tk),
            "gate_on_calls": t["on_calls"], "gate_refreshes": t["cache_refreshes"]}


def log_checks(rows: list[dict], cfg: dict) -> dict:
    """verify_run: the draw is the seeded one, the kept steps are its active part, the backward calls are their number and
    every rollout clip had the LoRA on for exactly the gate's steps."""
    tc = cfg["train"]
    name, steps, G = tc["ext"]["lora_gate"], int(tc["acestep"]["steps"]), int(tc["group_size"])
    n_on = len(LG.gate_steps(name, steps))
    draw = keep = calls = sampling = bool(rows)
    for x in rows:
        try:
            ts = drawn(tc, int(x["round"]))
            want = log_row(name, ts, steps, [])
            draw &= x["timesteps"] == "|".join(",".join(map(str, js)) for js in ts)
            keep &= x["lora_gate"] == name and x["gate_kept"] == want["gate_kept"] \
                and int(x["gate_empty_clips"]) == want["gate_empty_clips"]
            calls &= int(x["backward_calls"]) == int(x["gate_terms"]) == want["gate_terms"]
            sampling &= int(x["gate_on_calls"]) == G * n_on and int(x["gate_refreshes"]) == G * steps
        except (KeyError, ValueError, TypeError):
            draw = False
    return {"draw": draw, "kept": keep, "backward_calls": calls, "sampling": sampling}
