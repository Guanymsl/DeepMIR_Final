"""Expr4 extension training variants T01-T40 (owner: trainer; PREREG section 2, INTERFACE_EXT).

run(cfg, exp, out, log) -> dict is the `train_variant` handler of ext/run_ext.py. One experiment = one variant of the
formal A1 / A3 run that changes exactly the factor named in ext/experiments/<ID>.yaml (`overrides`). Everything else
(Base, LoRA init, train prompts and their order, rollout seeds, timestep draws, optimizer, validation) is the formal
run, through the formal Trainer (train.py) and the formal updates (algorithms/); this module only adds a Trainer
subclass whose hooks are off unless an override asks for them.

  $EXPR4_ROOT/ext/<ID>/run/      the same layout as runs/<method>/ (training_log.csv, val_m3.csv, checkpoints/round_XXX,
                                 val/round_XXX, resources.csv, STATUS.json, resolved_config.yaml) + sampling_log.csv
  $EXPR4_ROOT/ext/<ID>/run/evd/  EVD of the final checkpoint (ext.score.evd: per_clip.csv, set_metrics.json) +
                                 EVD_COMPLETE.json (checkpoint and output sha256)
  $EXPR4_ROOT/ext/<ID>/STATUS.json   rewritten on EVERY exit path (PASS, FAIL, interrupted, already complete)

Overrides (YAML `overrides:`; values equal to the formal ones are no-ops, so `seed: 42` is exactly the formal run):
  seed s                       s != 42 salts rollout seeds seed_for("expr4_train", "s<s>", r, k), the timestep draws
                               (..., r, k, "timestep"), the NFT forward noise (..., r, k, j, "noise") and the LoRA A
                               init (lora.init_seed = s). Validation seeds never change.
  learning_rate x              train.methods.<method>.learning_rate
  kl_beta x                    train.ddpo.kl_beta (DDPO)
  nft.reference_coefficient x  train.diffusion_nft.reference_coefficient (NFT)
  nft.old_decay: none          train.diffusion_nft.old_decay_type = 0 (upstream return_decay type 0: theta_old <- theta)
  train_timesteps_per_sample n train.train_timesteps_per_sample
  group_size G                 train.group_size (clips per round; updates stay one clip per backward pass)
  rounds R                     train.rounds; checkpoints = formal list n [0, R] u {R}
  prompt_order: repeat         rounds > 200 cycle through the formal order (required when R > number of train prompts)
  advantage: <name>            ext/estimators.py (group_std | pooled | shrink | rank); kappa via advantage_kappa
  adaptive_reference: {delta}  dual update of NFT c (from 1e-4, [1e-4, 10]) or DDPO beta (from 0.04, [1e-3, 10]):
                               after round r, c <- clip(c exp(0.1 (Dbar - delta) / delta), lo, hi), Dbar = mean of the
                               guard window guards["refdev"] (the last <= 20 per-round reference_deviation values, this
                               round included). `controller: dual` alone is the same (resolved, logged and run exactly as
                               {delta}, the PREREG T33 / T34 record).
  adaptive_reference: {controller, ...}   extended controllers of the NFT coefficient c (NFT only; any key besides
                               delta / `controller: dual`). Keys: delta (default 0.05), controller dual | pi |
                               proportional, c0 (default lo), lo (1e-4), hi (10), lo <= c0 <= hi, lo < hi; window w
                               (integer 1..guard window, default = it, 20): Dbar_n = mean of the last w per-round values
                               of the guard list; update_every k (integer >= 1, default 1): c is updated after rounds
                               r = k, 2k, ... and held in between. With e_n = (Dbar_n - delta) / delta at the n-th update:
                                 dual          c <- clip(c exp(rate (Dbar - delta) / delta), lo, hi)      rate (0.1)
                                 pi            log c <- log c + k_i e_n + k_p (e_n - e_{n-1}), e_{-1} := e_0,
                                               then clip to [lo, hi] (the stored state is the clipped c)  k_i, k_p
                                 proportional  c <- clip(c0 + gain max(0, e_n), lo, hi) (memoryless)      gain
                               Numbers finite and > 0. The training log gains dual_error (e of the round's window, every
                               round) and dual_controller; the checkpoint ext_state gains dual_ctl (previous error,
                               update count), both only for extended controllers.
  adaptive_g: {...}            two-stage group size (ext/sampling.TwoStageG), budget 800 clips, at most 400 rounds
  prompt_sampling: <name>      uniform | difficulty (importance weights) | progress (ext/sampling.PromptSampler)
  timestep_sampling: <name>    uniform (formal: randperm(steps)[:n], a no-op) | stratified (PHASE2_W25I_PREREG): the
                               grid indices 0..steps-1 are cut into n contiguous strata [floor(i*steps/n),
                               floor((i+1)*steps/n)), i = 0..n-1 (n = train_timesteps_per_sample; 50 / 4 -> 0, 12, 25,
                               37, 50), and one index is drawn uniformly inside each stratum with torch.randint on the
                               formal per-clip generator (same seed_for(..., r, k, "timestep") key and seed salt).
                               Returned in stratum order (= ascending); logged in `timesteps` as before.
  reward_correction: {kind: spectral_band, feature: log2_rolloff85, lo, hi, kappa}
                               RC of PHASE2_W25I_PREREG (exactly these five keys; lo < hi finite, kappa > 0 finite;
                               not with adaptive_g / prompt_sampling). After the raw M3 scores R_i of a round:
                               phi_i = log2(rolloff85_hz_i + 1), rolloff85 through the offline per-clip path of
                               ext/score.score_set (eval.spectral_metrics on the channel mean of the [C, N] float32
                               clip at its own rate, eval config `spectral`); d_i = max(0, lo - phi_i) +
                               max(0, phi_i - hi) (d_i = 0 when phi_i is NaN, e.g. a silent clip; counted in
                               rc_phi_nan); R'_i = R_i - kappa * d_i. The advantages of every estimator (and the pooled
                               state) use R'. The logged reward columns (raw_rewards, raw_reward_k, reward_mean,
                               reward_std) stay RAW M3; the training log gains phi_log2_rolloff85, rc_penalty,
                               reward_corrected (per clip, ";"-joined) and rc_phi_nan, only when RC is active.
                               Validation and EVD keep the raw M3. eval.py / eval_common.py join the checkpoint code
                               record of RC runs.
  prompts_per_round P          train.prompts_per_round (NFT only when P > 1; accumulates P x G x t microbatches for
                               one optimizer.step() + one update_old; Rubric paper uses P = 8, G = 4).
  advantage: batch_std         Rubric batch-wide std normalization across all P x G rewards (optional batch_std_mode:
                               raw | prompt_centered, default raw).
  acestep.steps / shift        train.acestep.steps / train.acestep.shift (e.g. 40 steps, shift 3.0 -> 75% in t > 0.5).
  ema: {decay, use_for_eval}   Adapter weight EMA with official NVlabs warm-up min((1+s)/(10+s), decay), persisted in
                               checkpoint ext_state and used for validation & EVD when use_for_eval is true.
  nft.beta x                   train.diffusion_nft.beta (NFT only, formal 1.0).
  lora.{r,alpha,init,target_modules}  LoRA overrides (init: kaiming | gaussian N(0, (1/r)^2) with B = 0).
  weight_decay / precision     train.optimizer.weight_decay; train.precision.decoder (bf16_autocast | fp32).
  abort_reference_deviation    Optional safety guard {threshold, window}: aborts if rolling mean refdev > threshold.
  prompt_contrastive           Optional {alpha, max_negatives} (NFT with prompts_per_round >= 2): replaces reward
                               R(x, c_b) with R(x, c_b) - alpha * mean_{b' != b} R(x, c_{b'}) using the other prompts
                               in the same batch (zero extra rollouts; cancels text-independent shortcuts like LPF).
The applied overrides are recorded in train.ext, so the training fingerprint covers them; with no effective override
the resolved train section and its fingerprint are the formal ones (tests/test_ext_train_variant.py).
"""
from __future__ import annotations

import copy
import hashlib
import math
import shutil
import signal
import time
from pathlib import Path

import numpy as np
import torch

import common as C
import train as T

HERE = Path(__file__).resolve().parent
EXT_CODE = ("estimators.py", "sampling.py", "train_variant.py")
EXT_FIELDS = ["group_size", "seed_salt", "timesteps", "advantage_kind", "advantage_values", "sigma_pool2",
              "loss_scale", "iw_raw", "kl_beta_used", "reference_coefficient_used", "dual_D", "dual_next",
              "two_stage_gap", "two_stage_threshold", "two_stage_expanded", "two_stage_budget_blocked",
              "prompt_index", "prompt_p", "sampling_entropy", "sampling_kl_uniform"]
SAMPLING_FIELDS = ["round", "prompt_index", "sample_id", "p_chosen", "iw_raw", "iw", "entropy", "kl_to_uniform", "probs"]
RC_FIELDS = ["phi_log2_rolloff85", "rc_penalty", "reward_corrected", "rc_phi_nan"]     # training log, RC runs only
RC_KEYS = ("kind", "feature", "lo", "hi", "kappa")
RC_KIND, RC_FEATURE = "spectral_band", "log2_rolloff85"
TIMESTEP_SAMPLING = ("uniform", "stratified")
RC_SPECTRAL_CODE = ("eval.py", "eval_common.py")
DUAL = {"diffusion_nft": {"param": "reference_coefficient", "init": 1e-4, "lo": 1e-4, "hi": 10.0, "delta": 0.05},
        "ddpo": {"param": "kl_beta", "init": 0.04, "lo": 1e-3, "hi": 10.0, "delta": 0.01}}
DUAL_RATE = 0.1
AR_KEYS = ("delta", "controller", "c0", "lo", "hi", "rate", "k_i", "k_p", "gain", "window", "update_every")
AR_CONTROLLERS = {"dual": ("rate",), "pi": ("k_i", "k_p"), "proportional": ("gain",)}
AR_FIELDS = ["dual_error", "dual_controller"]           # training log, extended adaptive_reference runs only
EMA_FIELDS = ["ema_decay", "ema_step"]                  # training log, EMA runs only
BATCH_FIELDS = ["prompts_per_round", "batch_reward_std"]  # training log, multi-prompt / batch_std runs only
PC_FIELDS = ["pc_match_mean", "pc_mismatch_mean", "pc_margin_mean"]  # training log, prompt_contrastive runs only
LORA_INITS = ("kaiming", "gaussian")
PRECISION_MODES = ("bf16_autocast", "fp32")
EMA_KEYS = ("decay", "use_for_eval")
ABORT_REFDEV_KEYS = ("threshold", "window")
PC_KEYS = ("alpha", "max_negatives")
ADAPTIVE_G = {"first": 2, "expand_to": 8, "warmup": 10, "budget": 800, "max_rounds": 400}
PROMPT_SAMPLING = {"mix": 0.8, "ema": 0.5, "quantile": 90.0, "iw_clip": [0.2, 5.0]}
METHOD_ALIASES = {"ddpo": "ddpo", "nft": "diffusion_nft", "diffusion_nft": "diffusion_nft"}
REALISED = "realised"


# ---------------------------------------------------------------------------------------------------- overrides
def checkpoint_rounds(R: int, formal) -> list[int]:
    """formal list n [0, R] u {R} (formal = the base config's train.checkpoint_rounds, 0/50/100/150/200)."""
    return sorted({int(c) for c in formal if int(c) <= R} | {int(R)})


def _method(exp: dict) -> str:
    m = METHOD_ALIASES.get(str(exp.get("method")))
    if m is None:
        raise ValueError(f"experiment {exp.get('id')}: method must be ddpo or diffusion_nft, got {exp.get('method')!r}")
    return m


# ---------------------------------------------------------------------------------------------------- wave-25i hooks
def strata(steps: int, n: int) -> list[int]:
    """Boundaries floor(i * steps / n), i = 0..n, of n contiguous non-empty strata of the grid 0..steps-1."""
    if not 1 <= n <= steps:
        raise ValueError(f"timestep_sampling stratified needs 1 <= n ({n}) <= steps ({steps})")
    return [i * steps // n for i in range(n + 1)]


def stratum(t: int, steps: int, n: int) -> int:
    """Index of the stratum holding grid index t."""
    b = strata(steps, n)
    return next(i for i in range(n) if b[i] <= int(t) < b[i + 1])


def stratified_timesteps(steps: int, n: int, gen: torch.Generator) -> list[int]:
    """One grid index per stratum, uniform inside it (torch.randint on `gen`, strata in order = ascending)."""
    b = strata(steps, n)
    return [int(torch.randint(b[i], b[i + 1], (1,), generator=gen)) for i in range(n)]


def _finite_number(v, what: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
        raise ValueError(f"reward_correction {what} must be a finite number, got {v!r}")
    return float(v)


def _reward_correction(rc) -> dict:
    """Strict validation of the RC override -> the resolved mapping recorded in train.ext."""
    if not isinstance(rc, dict):
        raise ValueError(f"reward_correction must be a mapping {list(RC_KEYS)}, got {rc!r}")
    if set(rc) != set(RC_KEYS):
        raise ValueError(f"reward_correction needs exactly the keys {list(RC_KEYS)} (unknown "
                         f"{sorted(set(rc) - set(RC_KEYS))}, missing {sorted(set(RC_KEYS) - set(rc))})")
    if rc["kind"] != RC_KIND:
        raise ValueError(f"reward_correction kind must be {RC_KIND!r}, got {rc['kind']!r}")
    if rc["feature"] != RC_FEATURE:
        raise ValueError(f"reward_correction feature must be {RC_FEATURE!r}, got {rc['feature']!r}")
    lo, hi, kappa = (_finite_number(rc[k], k) for k in ("lo", "hi", "kappa"))
    if not lo < hi:
        raise ValueError(f"reward_correction needs lo < hi, got lo {lo} hi {hi}")
    if not kappa > 0:
        raise ValueError(f"reward_correction kappa must be > 0, got {kappa}")
    return {"kind": RC_KIND, "feature": RC_FEATURE, "lo": lo, "hi": hi, "kappa": kappa}


def log2_rolloff85(waves, sr: int, cfg: dict) -> np.ndarray:
    """phi_i = log2(rolloff85_hz_i + 1) of each [C, N] clip, by the offline per-clip path of ext/score.score_set:
    eval.spectral_metrics(x.mean(axis=0), sr, eval_common.eval_cfg(cfg)["spectral"]) with x the float32 clip, which is
    what train.write_wav stores as a FLOAT WAV and ext.score.load_wave reads back bit for bit. NaN when no frame passes
    the RMS gate (silent clip)."""
    import eval as EV
    sc = EV.C.eval_cfg(cfg)["spectral"]
    out = []
    for w in waves:
        x = w.detach().float().cpu().numpy() if hasattr(w, "detach") else np.asarray(w, dtype=np.float32)
        x = np.ascontiguousarray(x, dtype=np.float32)
        out.append(math.log2(EV.spectral_metrics(x.mean(axis=0), int(sr), sc)["rolloff85_hz"] + 1.0))
    return np.asarray(out, dtype=np.float64)


def spectral_band_correction(rewards, phi, rc: dict) -> dict:
    """R'_i = R_i - kappa * [max(0, lo - phi_i) + max(0, phi_i - hi)]; a non-finite phi_i gets no penalty."""
    R = np.asarray(rewards, dtype=np.float64).reshape(-1)
    f = np.asarray(phi, dtype=np.float64).reshape(-1)
    if R.shape != f.shape:
        raise ValueError(f"{R.size} rewards but {f.size} spectral values")
    lo, hi, kappa = float(rc["lo"]), float(rc["hi"]), float(rc["kappa"])
    bad = ~np.isfinite(f)
    g = np.where(bad, lo, f)                                    # lo lies in the band: no penalty
    d = np.maximum(0.0, lo - g) + np.maximum(0.0, g - hi)
    return {"phi": f, "penalty": d, "reward_corrected": R - kappa * d, "phi_nan": int(bad.sum())}


# ---------------------------------------------------------------------------------------------------- adaptive reference
def _ar_positive(v, what: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) or not float(v) > 0:
        raise ValueError(f"adaptive_reference {what} must be a finite number > 0, got {v!r}")
    return float(v)


def _ar_int(v, what: str, lo: int, hi: int | None = None) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or v < lo or (hi is not None and v > hi):
        raise ValueError(f"adaptive_reference {what} must be an integer in [{lo}, {'inf' if hi is None else hi}], "
                         f"got {v!r}")
    return int(v)


def adaptive_reference_settings(spec, method: str, guard_window: int) -> dict:
    """The resolved adaptive_reference mapping recorded in train.ext.
    Legacy (keys within {delta, controller} and controller dual): exactly the PREREG record DUAL[method] + delta +
    rate 0.1 + window = guard window (no `controller` key), so T33 / T34 keep their fingerprints. Anything else is an
    extended controller (NFT only): strict keys, every number finite and > 0, lo <= c0 <= hi, lo < hi."""
    spec = {} if spec is None else spec
    if not isinstance(spec, dict):
        raise ValueError(f"adaptive_reference must be a mapping, got {spec!r}")
    unknown = sorted(set(spec) - set(AR_KEYS))
    if unknown:
        raise ValueError(f"adaptive_reference key(s) {unknown} unknown; allowed {list(AR_KEYS)}")
    ctl = spec.get("controller", "dual")
    if not isinstance(ctl, str) or ctl not in AR_CONTROLLERS:
        raise ValueError(f"adaptive_reference controller must be one of {sorted(AR_CONTROLLERS)}, got {ctl!r}")
    if set(spec) <= {"delta", "controller"} and ctl == "dual":            # the PREREG dual (T33 / T34), unchanged
        a = dict(DUAL[method])
        a.update({k: float(v) for k, v in spec.items() if k == "delta"})
        if not (math.isfinite(a["delta"]) and a["delta"] > 0):
            raise ValueError(f"adaptive_reference delta must be a finite number > 0, got {spec.get('delta')!r}")
        a.update(rate=DUAL_RATE, window=int(guard_window))
        return a
    if method != "diffusion_nft":
        raise ValueError(f"adaptive_reference keys {sorted(set(spec) - {'delta'})} (extended controllers) apply to "
                         f"diffusion_nft only; {method} takes delta only (the PREREG dual, PREREG fixes the rest)")
    stray = sorted(k for c, ks in AR_CONTROLLERS.items() if c != ctl for k in ks if k in spec)
    if stray:
        raise ValueError(f"adaptive_reference {stray} do not apply to controller {ctl}")
    missing = [k for k in AR_CONTROLLERS[ctl] if k not in spec and not (ctl == "dual" and k == "rate")]
    if missing:
        raise ValueError(f"adaptive_reference controller {ctl} needs {missing}")
    g = DUAL["diffusion_nft"]
    delta = _ar_positive(spec.get("delta", g["delta"]), "delta")
    lo = _ar_positive(spec.get("lo", g["lo"]), "lo")
    hi = _ar_positive(spec.get("hi", g["hi"]), "hi")
    c0 = _ar_positive(spec.get("c0", lo), "c0")
    if not lo < hi:
        raise ValueError(f"adaptive_reference needs lo < hi, got lo {lo} hi {hi}")
    if not lo <= c0 <= hi:
        raise ValueError(f"adaptive_reference needs lo <= c0 <= hi, got c0 {c0} in [{lo}, {hi}]")
    a = {"param": g["param"], "controller": ctl, "init": c0, "lo": lo, "hi": hi, "delta": delta,
         "window": _ar_int(spec.get("window", int(guard_window)), "window", 1, int(guard_window)),
         "update_every": _ar_int(spec.get("update_every", 1), "update_every", 1)}
    if ctl == "dual":
        a["rate"] = _ar_positive(spec.get("rate", DUAL_RATE), "rate")
    else:
        a.update({k: _ar_positive(spec[k], k) for k in AR_CONTROLLERS[ctl]})
    return a


def _mul_clip(c: float, step: float, lo: float, hi: float) -> float:
    """clip(c exp(step), lo, hi); exp overflow -> hi (c > 0)."""
    try:
        f = math.exp(step)
    except OverflowError:
        f = math.inf
    return float(min(max(c * f, lo), hi))


def controller_update(a: dict, c: float, D: float, prev_error: float | None) -> float:
    """One update of an extended controller (`a` = resolved settings): the coefficient for the rounds after this
    update, from the coefficient c in use, the window mean D and the error of the previous update (None = first)."""
    lo, hi, delta = a["lo"], a["hi"], a["delta"]
    if a["controller"] == "dual":                       # the PREREG expression, term for term
        return _mul_clip(c, a["rate"] * (D - delta) / delta, lo, hi)
    e = (D - delta) / delta
    if a["controller"] == "pi":
        return _mul_clip(c, a["k_i"] * e + a["k_p"] * (e - (e if prev_error is None else prev_error)), lo, hi)
    if a["controller"] == "proportional":
        return float(min(max(a["init"] + a["gain"] * max(0.0, e), lo), hi))
    raise ValueError(f"unknown adaptive_reference controller {a['controller']!r}")


def adaptive_reference_replay(a: dict, deviations, guard_window: int = 20) -> list[dict]:
    """Open-loop replay of a per-round reference_deviation sequence through the trainer's controller logic (guard
    list of the last `guard_window` values, this round included; Dbar over the last `window`; update after rounds
    r % update_every == 0). Legacy settings use the PREREG dual every round. One dict per round:
    {round, c_used, D, error, updated, c_next}. Offline design / tests only: the deviations do not react to c."""
    ext = "controller" in a
    w, k = int(a["window"]), int(a.get("update_every", 1))
    c, prev, guard, out = float(a["init"]), None, [], []
    for r, d in enumerate(deviations, start=1):
        guard = (guard + [float(d)])[-int(guard_window):]
        vals = guard[-w:] if ext else guard
        D = float(sum(vals) / len(vals))
        e = (D - a["delta"]) / a["delta"]
        upd = (r % k == 0) if ext else True
        if not ext:
            nxt = float(min(max(c * math.exp(a["rate"] * (D - a["delta"]) / a["delta"]), a["lo"]), a["hi"]))
        elif upd:
            nxt = controller_update(a, c, D, prev)
            prev = e
        else:
            nxt = c
        out.append({"round": r, "c_used": c, "D": D, "error": e, "updated": upd, "c_next": nxt})
        c = nxt
    return out


def ema_decay_at(step: int, max_decay: float) -> float:
    """Official NVlabs DiffusionNFT EMAModuleWrapper warm-up decay: min((1 + s) / (10 + s), max_decay), s = 0, 1, ..."""
    s = max(0, int(step))
    return float(min((1.0 + s) / (10.0 + s), float(max_decay)))


def _ema_settings(spec) -> dict | None:
    """Validate optional adapter EMA override: True | False | None | {decay, use_for_eval}."""
    if spec is None or spec is False:
        return None
    if spec is True:
        return {"decay": 0.9, "use_for_eval": True}
    if not isinstance(spec, dict):
        raise ValueError(f"ema must be a boolean or mapping {list(EMA_KEYS)}, got {spec!r}")
    unknown = sorted(set(spec) - set(EMA_KEYS))
    if unknown:
        raise ValueError(f"ema key(s) {unknown} unknown; allowed {list(EMA_KEYS)}")
    d = spec.get("decay", 0.9)
    if isinstance(d, bool) or not isinstance(d, (int, float)) or not math.isfinite(float(d)) or not (0.0 < float(d) < 1.0):
        raise ValueError(f"ema decay must be a finite number in (0, 1), got {d!r}")
    use_eval = spec.get("use_for_eval", True)
    if not isinstance(use_eval, bool):
        raise ValueError(f"ema use_for_eval must be a boolean, got {use_eval!r}")
    return {"decay": float(d), "use_for_eval": bool(use_eval)}


def _abort_refdev_settings(spec) -> dict | None:
    """Validate optional reference-deviation safety abort guard: {threshold, window}."""
    if spec is None or spec is False:
        return None
    if not isinstance(spec, dict):
        raise ValueError(f"abort_reference_deviation must be a mapping {list(ABORT_REFDEV_KEYS)}, got {spec!r}")
    unknown = sorted(set(spec) - set(ABORT_REFDEV_KEYS))
    if unknown:
        raise ValueError(f"abort_reference_deviation key(s) {unknown} unknown; allowed {list(ABORT_REFDEV_KEYS)}")
    if "threshold" not in spec:
        raise ValueError("abort_reference_deviation requires `threshold`")
    th = spec["threshold"]
    if isinstance(th, bool) or not isinstance(th, (int, float)) or not math.isfinite(float(th)) or not float(th) > 0:
        raise ValueError(f"abort_reference_deviation threshold must be a finite number > 0, got {th!r}")
    win = spec.get("window", 5)
    if isinstance(win, bool) or not isinstance(win, int) or win < 1:
        raise ValueError(f"abort_reference_deviation window must be an integer >= 1, got {win!r}")
    return {"threshold": float(th), "window": int(win)}


def _prompt_contrastive_settings(spec) -> dict | None:
    """Validate optional prompt-contrastive reward override: True | False | None | {alpha, max_negatives}."""
    if spec is None or spec is False:
        return None
    if spec is True:
        return {"alpha": 1.0, "max_negatives": None}
    if not isinstance(spec, dict):
        raise ValueError(f"prompt_contrastive must be a boolean or mapping {list(PC_KEYS)}, got {spec!r}")
    unknown = sorted(set(spec) - set(PC_KEYS))
    if unknown:
        raise ValueError(f"prompt_contrastive key(s) {unknown} unknown; allowed {list(PC_KEYS)}")
    alpha = spec.get("alpha", 1.0)
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not math.isfinite(float(alpha)) or not (0.0 < float(alpha) <= 1.0):
        raise ValueError(f"prompt_contrastive alpha must be in (0, 1], got {alpha!r}")
    mn = spec.get("max_negatives", None)
    if mn is not None and (isinstance(mn, bool) or not isinstance(mn, int) or mn < 1):
        raise ValueError(f"prompt_contrastive max_negatives must be an integer >= 1 or null, got {mn!r}")
    return {"alpha": float(alpha), "max_negatives": mn}


def apply_overrides(cfg: dict, method: str, overrides: dict | None, n_train: int | None = None) -> dict:
    """The formal config with one experiment's overrides applied (a new dict; `cfg` is not modified).
    Only the keys documented in the module docstring are accepted. Values equal to the formal ones are dropped, so an
    experiment without an effective override resolves to the formal train section (same fingerprint)."""
    out = copy.deepcopy(cfg)
    tc = out["train"]
    formal_ck = [int(c) for c in cfg["train"]["checkpoint_rounds"]]
    ov = dict(overrides or {})
    x, changed = {}, []
    known = {"seed", "learning_rate", "kl_beta", "nft.reference_coefficient", "nft.old_decay", "nft.beta",
             "train_timesteps_per_sample", "group_size", "prompts_per_round", "batch_std_mode", "rounds",
             "prompt_order", "advantage", "advantage_kappa", "adaptive_reference", "adaptive_g", "prompt_sampling",
             "timestep_sampling", "reward_correction", "acestep.steps", "acestep.shift", "ema",
             "lora.r", "lora.alpha", "lora.init", "lora.target_modules", "weight_decay", "precision",
             "abort_reference_deviation", "prompt_contrastive"}
    if "uncertainty" in ov or "reward_lcb" in ov:
        raise NotImplementedError("uncertainty-aware reward (T31/T32) is pending on X07; no trainer support yet")
    bad = sorted(set(ov) - known)
    if bad:
        raise ValueError(f"unknown override(s) {bad}; allowed: {sorted(known)}")

    def need(m, key):
        if method != m:
            raise ValueError(f"override {key} applies to {m} only (this experiment trains {method})")

    if "seed" in ov and int(ov["seed"]) != int(cfg["seed"]):
        s = int(ov["seed"])
        x["seed"] = s
        tc["lora"]["init_seed"] = s
        changed.append("seed")
    if "learning_rate" in ov and float(ov["learning_rate"]) != float(tc["methods"][method]["learning_rate"]):
        tc["methods"][method]["learning_rate"] = float(ov["learning_rate"])
        changed.append("learning_rate")
    if "kl_beta" in ov:
        need("ddpo", "kl_beta")
        if float(ov["kl_beta"]) != float(tc["ddpo"]["kl_beta"]):
            tc["ddpo"]["kl_beta"] = float(ov["kl_beta"])
            changed.append("kl_beta")
    if "nft.reference_coefficient" in ov:
        need("diffusion_nft", "nft.reference_coefficient")
        v = float(ov["nft.reference_coefficient"])
        if v != float(tc["diffusion_nft"]["reference_coefficient"]):
            tc["diffusion_nft"]["reference_coefficient"] = v
            changed.append("nft.reference_coefficient")
    if "nft.beta" in ov:
        need("diffusion_nft", "nft.beta")
        v = ov["nft.beta"]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) or not float(v) > 0:
            raise ValueError(f"nft.beta must be a finite number > 0, got {v!r}")
        if float(v) != float(tc["diffusion_nft"]["beta"]):
            tc["diffusion_nft"]["beta"] = float(v)
            changed.append("nft.beta")
    if "nft.old_decay" in ov:
        need("diffusion_nft", "nft.old_decay")
        if str(ov["nft.old_decay"]).lower() not in ("none", "0"):
            raise ValueError("nft.old_decay supports only `none` (theta_old <- theta every round)")
        if int(tc["diffusion_nft"]["old_decay_type"]) != 0:
            tc["diffusion_nft"]["old_decay_type"] = 0
            changed.append("nft.old_decay")
    if "acestep.steps" in ov:
        s = ov["acestep.steps"]
        if isinstance(s, bool) or not isinstance(s, int) or s < 1:
            raise ValueError(f"acestep.steps must be an integer >= 1, got {s!r}")
        if s != int(tc["acestep"]["steps"]):
            tc["acestep"]["steps"] = s
            changed.append("acestep.steps")
    if "acestep.shift" in ov:
        sh = ov["acestep.shift"]
        if isinstance(sh, bool) or not isinstance(sh, (int, float)) or not math.isfinite(float(sh)) or not float(sh) > 0:
            raise ValueError(f"acestep.shift must be a finite number > 0, got {sh!r}")
        if float(sh) != float(tc["acestep"]["shift"]):
            tc["acestep"]["shift"] = float(sh)
            changed.append("acestep.shift")
    if "train_timesteps_per_sample" in ov:
        n = int(ov["train_timesteps_per_sample"])
        if not 1 <= n <= int(tc["acestep"]["steps"]):
            raise ValueError(f"train_timesteps_per_sample {n} outside [1, {tc['acestep']['steps']}]")
        if n != int(tc["train_timesteps_per_sample"]):
            tc["train_timesteps_per_sample"] = n
            changed.append("train_timesteps_per_sample")
    if "group_size" in ov:
        G = int(ov["group_size"])
        if G < 2:
            raise ValueError("group_size must be >= 2 (group-relative advantages)")
        if G != int(tc["group_size"]):
            tc["group_size"] = G
            changed.append("group_size")
    if "prompts_per_round" in ov:
        P = ov["prompts_per_round"]
        if isinstance(P, bool) or not isinstance(P, int) or P < 1:
            raise ValueError(f"prompts_per_round must be an integer >= 1, got {P!r}")
        if P > 1:
            need("diffusion_nft", "prompts_per_round")
            if "adaptive_g" in ov or "prompt_sampling" in ov:
                raise ValueError("prompts_per_round > 1 cannot combine with adaptive_g or prompt_sampling")
        if P != int(tc["prompts_per_round"]):
            tc["prompts_per_round"] = P
            changed.append("prompts_per_round")
    if "rounds" in ov:
        R = int(ov["rounds"])
        if R < 1:
            raise ValueError("rounds must be >= 1")
        if R != int(tc["rounds"]):
            tc["rounds"] = R
            changed.append("rounds")
    order = str(ov.get("prompt_order", "formal"))
    if order not in ("formal", "repeat"):
        raise ValueError("prompt_order must be formal or repeat")
    if "advantage" in ov:
        name = str(ov["advantage"])
        from ext import estimators as E
        if name == "batch_std":
            need("diffusion_nft", "advantage: batch_std")
            mode = str(ov.get("batch_std_mode", "raw"))
            if mode not in E.BATCH_STD_MODES:
                raise ValueError(f"batch_std_mode must be one of {E.BATCH_STD_MODES}, got {mode!r}")
            if "advantage_kappa" in ov:
                raise ValueError("advantage_kappa needs advantage: shrink")
            x["advantage"] = {"name": "batch_std", "mode": mode}
            changed.append("advantage")
        else:
            if "batch_std_mode" in ov:
                raise ValueError("batch_std_mode needs advantage: batch_std")
            if name not in E.TRAINER_ESTIMATORS:
                raise ValueError(f"advantage {name!r} is not a trainer estimator {E.TRAINER_ESTIMATORS} "
                                 f"(PREREG: {E.OFFLINE_ESTIMATORS} are offline only)")
            if name != "group_std":
                x["advantage"] = {"name": name, "kappa": float(ov.get("advantage_kappa", E.KAPPA))}
                changed.append("advantage")
    elif "advantage_kappa" in ov:
        raise ValueError("advantage_kappa needs advantage: shrink")
    elif "batch_std_mode" in ov:
        raise ValueError("batch_std_mode needs advantage: batch_std")
    if "adaptive_reference" in ov:
        x["adaptive_reference"] = adaptive_reference_settings(ov["adaptive_reference"], method,
                                                              int(tc["guards"]["reference_deviation_window"]))
        changed.append("adaptive_reference")
    if "adaptive_g" in ov:
        if "group_size" in ov or "rounds" in ov:
            raise ValueError("adaptive_g fixes the group size and the round budget itself")
        ag = dict(ADAPTIVE_G)
        for k, v in dict(ov["adaptive_g"] or {}).items():
            if k not in ag:
                raise ValueError(f"adaptive_g key {k!r} unknown ({sorted(ag)})")
            ag[k] = int(v)
        x["adaptive_g"] = ag
        tc["group_size"] = ag["expand_to"]                  # the largest group; realised sizes are logged per round
        tc["rounds"] = ag["max_rounds"]
        order = "repeat"                                    # PREREG: formal order, then repeat
        changed.append("adaptive_g")
    if "prompt_sampling" in ov:
        name = str(ov["prompt_sampling"])
        from ext import sampling as S
        if name not in S.SAMPLERS:
            raise ValueError(f"prompt_sampling {name!r} unknown ({S.SAMPLERS})")
        if order == "repeat" or "adaptive_g" in ov:
            raise ValueError("prompt_sampling replaces the prompt order (drawn with replacement)")
        x["prompt_sampling"] = dict(PROMPT_SAMPLING, name=name, iw=name == "difficulty")
        changed.append("prompt_sampling")
    if "timestep_sampling" in ov:
        name = ov["timestep_sampling"]
        if name not in TIMESTEP_SAMPLING:
            raise ValueError(f"timestep_sampling {name!r} unknown ({TIMESTEP_SAMPLING})")
        if name != "uniform":
            strata(int(tc["acestep"]["steps"]), int(tc["train_timesteps_per_sample"]))      # n <= steps
            x["timestep_sampling"] = name
            changed.append("timestep_sampling")
    if "reward_correction" in ov:
        if "adaptive_g" in ov or "prompt_sampling" in ov:
            raise ValueError("reward_correction is not pre-registered with adaptive_g / prompt_sampling (both read "
                             "the round rewards)")
        x["reward_correction"] = _reward_correction(ov["reward_correction"])
        changed.append("reward_correction")
    if "ema" in ov:
        ema_cfg = _ema_settings(ov["ema"])
        if ema_cfg is not None:
            x["ema"] = ema_cfg
            changed.append("ema")
    if "abort_reference_deviation" in ov:
        ab_cfg = _abort_refdev_settings(ov["abort_reference_deviation"])
        if ab_cfg is not None:
            x["abort_reference_deviation"] = ab_cfg
            changed.append("abort_reference_deviation")
    if "prompt_contrastive" in ov:
        pc_cfg = _prompt_contrastive_settings(ov["prompt_contrastive"])
        if pc_cfg is not None:
            need("diffusion_nft", "prompt_contrastive")
            if int(tc["prompts_per_round"]) < 2:
                raise ValueError("prompt_contrastive requires prompts_per_round >= 2 (uses other prompts in the batch)")
            x["prompt_contrastive"] = pc_cfg
            changed.append("prompt_contrastive")
    if "lora.r" in ov:
        r_val = ov["lora.r"]
        if isinstance(r_val, bool) or not isinstance(r_val, int) or r_val < 1:
            raise ValueError(f"lora.r must be an integer >= 1, got {r_val!r}")
        if r_val != int(tc["lora"]["r"]):
            tc["lora"]["r"] = r_val
            changed.append("lora.r")
    if "lora.alpha" in ov:
        a_val = ov["lora.alpha"]
        if isinstance(a_val, bool) or not isinstance(a_val, (int, float)) or not math.isfinite(float(a_val)) or not float(a_val) > 0:
            raise ValueError(f"lora.alpha must be a finite number > 0, got {a_val!r}")
        if float(a_val) != float(tc["lora"]["alpha"]):
            tc["lora"]["alpha"] = int(a_val) if isinstance(a_val, int) else float(a_val)
            changed.append("lora.alpha")
    if "lora.init" in ov:
        init_val = str(ov["lora.init"]).lower()
        if init_val not in LORA_INITS:
            raise ValueError(f"lora.init must be one of {LORA_INITS}, got {ov['lora.init']!r}")
        if init_val != "kaiming":
            tc["lora"]["init"] = init_val
            changed.append("lora.init")
    if "lora.target_modules" in ov:
        tm = ov["lora.target_modules"]
        if not isinstance(tm, (list, tuple)) or not tm or not all(isinstance(s, str) and s for s in tm):
            raise ValueError(f"lora.target_modules must be a non-empty list of strings, got {tm!r}")
        tm_list = list(tm)
        if tm_list != list(tc["lora"]["target_modules"]):
            tc["lora"]["target_modules"] = tm_list
            changed.append("lora.target_modules")
    if "weight_decay" in ov:
        wd = ov["weight_decay"]
        if isinstance(wd, bool) or not isinstance(wd, (int, float)) or not math.isfinite(float(wd)) or float(wd) < 0:
            raise ValueError(f"weight_decay must be a finite number >= 0, got {wd!r}")
        if float(wd) != float(tc["optimizer"]["weight_decay"]):
            tc["optimizer"]["weight_decay"] = float(wd)
            changed.append("weight_decay")
    if "precision" in ov:
        pr = str(ov["precision"]).lower()
        if pr == "bf16":
            pr = "bf16_autocast"
        if pr not in PRECISION_MODES:
            raise ValueError(f"precision must be one of {PRECISION_MODES}, got {ov['precision']!r}")
        if pr != str(tc["precision"]["decoder"]):
            tc["precision"]["decoder"] = pr
            changed.append("precision")
    R, P = int(tc["rounds"]), int(tc["prompts_per_round"])
    if n_train is not None and R * P > n_train and order != "repeat" and "prompt_sampling" not in x:
        raise ValueError(f"{R} rounds x {P} prompts/round need more than the {n_train} train prompts: set prompt_order: repeat")
    if order == "repeat" and (n_train is None or R * P > n_train):
        x["prompt_order"] = "repeat"
        if "adaptive_g" not in x:
            changed.append("prompt_order")
    if "adaptive_g" in x:
        tc["checkpoint_rounds"] = [c for c in formal_ck if c <= R]              # + the realised final round
    else:
        tc["checkpoint_rounds"] = checkpoint_rounds(R, formal_ck)
    if changed:
        x["changed"] = sorted(set(changed))
        tc["ext"] = x
    return out


def expected_counts(cfg: dict) -> dict:
    """What a complete run of this resolved config must show (`realised` = known only at the end, then checked
    against the invariants in realise())."""
    tc = cfg["train"]
    x = tc.get("ext") or {}
    tps = int(tc["train_timesteps_per_sample"])
    if x.get("adaptive_g"):
        b = int(x["adaptive_g"]["budget"])
        return {"rounds": REALISED, "optimizer_steps": REALISED, "training_log_rows": REALISED,
                "backward_calls": b * tps, "generated_samples": b, "checkpoints": REALISED, "val_rounds": REALISED,
                "evd": True}
    R, P, G = int(tc["rounds"]), int(tc["prompts_per_round"]), int(tc["group_size"])
    ck = list(tc["checkpoint_rounds"])
    return {"rounds": R, "optimizer_steps": R, "training_log_rows": R, "backward_calls": R * P * G * tps,
            "generated_samples": R * P * G, "checkpoints": ck, "val_rounds": ck, "evd": True}


def realise(expected: dict, counts: dict, cfg: dict) -> dict:
    """Replace `realised` entries by the values the invariants imply: one optimizer step and one log row per round,
    rounds <= max_rounds, checkpoints = formal list n [0, R] u {R}, backward calls = clips x timesteps per clip."""
    e = dict(expected)
    x = cfg["train"].get("ext") or {}
    R = counts.get("rounds")
    ok_R = isinstance(R, int) and 1 <= R <= int((x.get("adaptive_g") or {}).get("max_rounds", cfg["train"]["rounds"]))
    for k in ("rounds", "optimizer_steps", "training_log_rows"):
        if e.get(k) == REALISED:
            e[k] = R if ok_R else f"1..{(x.get('adaptive_g') or {}).get('max_rounds')}"
    for k in ("checkpoints", "val_rounds"):
        if e.get(k) == REALISED:
            e[k] = checkpoint_rounds(R, cfg["train"]["checkpoint_rounds"]) if ok_R else "formal list n [0, R] u {R}"
    if e.get("generated_samples") == REALISED:
        e["generated_samples"] = counts.get("generated_samples")
    if e.get("backward_calls") == REALISED:
        g = counts.get("generated_samples")
        e["backward_calls"] = g * int(cfg["train"]["train_timesteps_per_sample"]) if isinstance(g, int) else None
    return e


# ---------------------------------------------------------------------------------------------------- trainer
def ext_code_files() -> list[Path]:
    return [HERE / f for f in EXT_CODE]


def ext_code_record() -> dict:
    out = T.code_record()
    for f in ext_code_files():
        out[C._code_name(f)] = hashlib.sha256(f.read_bytes().replace(b"\r\n", b"\n")).hexdigest() if f.is_file() else None
    return out


class ExtTrainer(T.Trainer):
    """Formal Trainer + the extension hooks. With an empty train.ext every hook returns the formal value."""
    LOG_FIELDS = T.LOG_FIELDS + EXT_FIELDS
    EXTRA_CSVS = (("sampling_log.csv", SAMPLING_FIELDS),)

    def __init__(self, cfg: dict, method: str, policy, reward, log=print, smoke: bool = False):
        from ext import estimators as E
        from ext import sampling as S
        self.x = copy.deepcopy(cfg["train"].get("ext") or {})
        self.rt = dict(cfg.get("_ext") or {})
        self.salt = self.x.get("seed")
        self.rc = self.x.get("reward_correction")
        self.P = int(cfg["train"]["prompts_per_round"])
        self.ema_cfg = self.x.get("ema")
        self.abort_refdev = self.x.get("abort_reference_deviation")
        self.pc_cfg = self.x.get("prompt_contrastive")
        adv_name_pre = (self.x.get("advantage") or {}).get("name", "group_std")
        self.use_batch_path = self.P > 1 or adv_name_pre == "batch_std"
        fields = list(type(self).LOG_FIELDS)
        if self.rc is not None:
            fields += RC_FIELDS                                     # RC columns only in RC runs
        ar = self.x.get("adaptive_reference")
        self.ar_ext = bool(ar) and "controller" in ar               # extended controller (legacy dual: no key)
        if self.ar_ext:
            if method != "diffusion_nft":
                raise ValueError("extended adaptive_reference controllers apply to diffusion_nft only")
            fields += AR_FIELDS                                     # only in extended-controller runs
        if self.use_batch_path:
            fields += BATCH_FIELDS                                  # only in multi-prompt / batch_std runs
        if self.pc_cfg is not None:
            fields += PC_FIELDS                                     # only in prompt_contrastive runs
        if self.ema_cfg is not None:
            fields += EMA_FIELDS                                    # only in EMA runs
        if fields != list(type(self).LOG_FIELDS):
            self.LOG_FIELDS = fields
        self.dual_ctl = {"prev_error": None, "updates": 0, "last_update_round": None} if self.ar_ext else None
        super().__init__(cfg, method, policy, reward, log=log, smoke=smoke)
        self.adv_name = (self.x.get("advantage") or {}).get("name", "group_std")
        self.adv_mode = (self.x.get("advantage") or {}).get("mode", "raw")
        self.kappa = float((self.x.get("advantage") or {}).get("kappa", E.KAPPA))
        self.pool = E.PoolState()
        ar = self.x.get("adaptive_reference")
        if ar and ar["param"] != DUAL[method]["param"]:
            raise ValueError("adaptive_reference does not match the method")
        self.dual = float(ar["init"]) if ar else None
        ag = self.x.get("adaptive_g")
        self.two = S.TwoStageG(**{k: ag[k] for k in ADAPTIVE_G}) if ag else None
        ps = self.x.get("prompt_sampling")
        self.sampler = (S.PromptSampler(ps["name"], len(self.pool_rows), mix=ps["mix"], ema=ps["ema"],
                                        quantile=ps["quantile"], iw_clip=ps["iw_clip"]) if ps else None)
        self.ema_state = policy.capture() if self.ema_cfg is not None else None
        self.ema_step = 0

    # ---------------------------------------------------------------- hooks of the formal Trainer
    def _check_shape(self) -> None:
        if self.P < 1 or self.G < 2:
            raise ValueError("extension runs need prompts_per_round >= 1 and G >= 2")
        if self.P > 1 and self.method != "diffusion_nft":
            raise ValueError("prompts_per_round > 1 is supported for diffusion_nft only")

    def _select_train_rows(self, seq: list[dict]) -> list[dict]:
        n = len(seq)
        need_rows = self.rounds * self.P
        self.pool_rows = list(seq)                      # prompt-sampling pool (formal order)
        if self.x.get("prompt_sampling") or self.x.get("prompt_order") == "repeat":
            return [seq[i % n] for i in range(need_rows)]
        if n < need_rows:
            raise RuntimeError(f"{n} train prompts for {self.rounds} rounds x {self.P} prompts/round "
                               "(set prompt_order: repeat)")
        return seq[: need_rows]

    def _code_record(self) -> dict:
        rec = ext_code_record()
        if self.rc is not None:                                     # RC training reads eval.spectral_metrics
            for name in RC_SPECTRAL_CODE:
                f = C.HERE / name
                rec[name] = hashlib.sha256(f.read_bytes().replace(b"\r\n", b"\n")).hexdigest() if f.is_file() else None
        return rec

    def round_seeds(self, r: int, G: int | None = None, b: int | None = None) -> list[int]:
        G = self.G if G is None else G
        salt = () if self.salt is None else (f"s{self.salt}",)
        if b is None:
            return [C.seed_for("expr4_train", *salt, r, k) for k in range(G)]
        return [C.seed_for("expr4_train", *salt, r, b, k) for k in range(G)]

    def timesteps(self, r: int, G: int | None = None) -> list[list[int]]:
        steps, n = int(self.tc["acestep"]["steps"]), int(self.tc["train_timesteps_per_sample"])
        salt = () if self.salt is None else (f"s{self.salt}",)
        if self.P > 1 and G is None:
            gens = [torch.Generator().manual_seed(C.seed_for("expr4_train", *salt, r, b, k, "timestep"))
                    for b in range(self.P) for k in range(self.G)]
        else:
            G_eff = self.G if G is None else G
            gens = [torch.Generator().manual_seed(C.seed_for("expr4_train", *salt, r, k, "timestep"))
                    for k in range(G_eff)]
        if self.x.get("timestep_sampling") == "stratified":
            return [stratified_timesteps(steps, n, g) for g in gens]
        return [torch.randperm(steps, generator=g)[:n].tolist() for g in gens]

    def noise_seeds(self, r: int, ts: list[list[int]]) -> list[dict]:
        salt = () if self.salt is None else (f"s{self.salt}",)
        if self.P > 1 and len(ts) == self.P * self.G:
            out = []
            for b in range(self.P):
                for k in range(self.G):
                    idx = b * self.G + k
                    out.append({j: C.seed_for("expr4_train", *salt, r, b, k, j, "noise") for j in ts[idx]})
            return out
        return [{j: C.seed_for("expr4_train", *salt, r, k, j, "noise") for j in ts[k]} for k in range(len(ts))]

    def _update_ema(self) -> dict:
        d = ema_decay_at(self.ema_step, self.ema_cfg["decay"])
        cur = self.policy.capture()
        for k in self.ema_state:
            self.ema_state[k].mul_(d).add_(cur[k], alpha=1.0 - d)
        self.ema_step += 1
        return {"ema_decay": d, "ema_step": self.ema_step}

    def _check_abort_refdev(self, r: int) -> None:
        if self.abort_refdev is None:
            return
        w = int(self.abort_refdev["window"])
        th = float(self.abort_refdev["threshold"])
        buf = self.guards["refdev"][-w:]
        if len(buf) >= w and (sum(buf) / len(buf)) > th:
            from algorithms import NonRetryableError
            raise NonRetryableError(
                f"abort_reference_deviation triggered at round {r}: "
                f"mean reference deviation {sum(buf) / len(buf):.6g} over {len(buf)} rounds > {th:.6g}"
            )

    def budget_exhausted(self) -> bool:
        return self.two is not None and self.two.exhausted(self.counters["generated"], self.counters["round"])

    def is_complete(self, target: int) -> bool:
        return self.budget_exhausted() if self.two is not None else self.counters["round"] == target

    # ---------------------------------------------------------------- advantages
    def advantages(self, rewards) -> tuple[torch.Tensor, bool, float]:
        """(A float32, zero_var, sigma_pool^2 incl. this round). group_std uses the formal float32 path unchanged."""
        from algorithms import group_advantages
        from ext import estimators as E
        tc = self.tc
        adv, _, zero_var = group_advantages(rewards, float(tc["advantage"]["eps"]))     # also the finiteness check
        self.pool = self.pool.after(np.asarray(rewards, dtype=np.float64))
        if self.adv_name != "group_std":
            a = E.advantage(self.adv_name, rewards, sigma_pool2=self.pool.sigma_pool2, kappa=self.kappa,
                            eps=float(tc["advantage"]["eps"]), clip=float(tc["advantage"]["clip"]))
            adv = torch.as_tensor(a, dtype=torch.float32)
        return adv, zero_var, self.pool.sigma_pool2

    # ---------------------------------------------------------------- one round
    def _run_batch_round(self, r: int) -> dict:
        """Multi-prompt and/or batch_std DiffusionNFT round: P prompts x G clips -> batch-wide std normalization ->
        single accumulated optimizer.step() + single update_old + optional EMA."""
        from ext import estimators as E
        tc = self.tc
        t0 = time.time()
        rows = self.train_rows[(r - 1) * self.P: r * self.P]
        seeds_all, items_all, waves_all, rewards_groups, retries, sr = [], [], [], [], 0, None
        t_roll = t_rew = 0.0
        for b, row in enumerate(rows):
            seeds_b = self.round_seeds(r, self.G) if self.P == 1 else self.round_seeds(r, self.G, b=b)
            ta = time.time()
            ro_b = self.rollout(r, row["gen_prompt"], seeds_b, k0=b * self.G)
            tb = time.time()
            rw_b = self.reward.score(torch.stack(ro_b["waves"]), ro_b["sr"], [row[self.text_field]] * len(seeds_b))
            tc_ = time.time()
            t_roll += tb - ta
            t_rew += tc_ - tb
            seeds_all.extend(seeds_b)
            items_all.extend(ro_b["items"])
            waves_all.extend(ro_b["waves"])
            rewards_groups.append(np.asarray(rw_b, dtype=np.float64))
            retries += ro_b["retries"]
            sr = ro_b["sr"]
        ro = {"trajs": [], "items": items_all, "waves": waves_all, "sr": sr, "retries": retries}
        rewards_raw = np.concatenate(rewards_groups)
        rewards_work = rewards_raw
        pc_log = None
        if self.pc_cfg is not None:
            ta = time.time()
            alpha = float(self.pc_cfg["alpha"])
            max_neg = self.pc_cfg.get("max_negatives")
            mismatch_groups = []
            for b in range(self.P):
                neg_slots = [(b + 1 + m) % self.P for m in range(self.P - 1)]
                if max_neg is not None:
                    neg_slots = neg_slots[: int(max_neg)]
                w_b = torch.stack(waves_all[b * self.G: (b + 1) * self.G])
                neg_scores = [np.asarray(self.reward.score(w_b, sr, [rows[j][self.text_field]] * self.G), dtype=np.float64)
                              for j in neg_slots]
                mismatch_groups.append(np.mean(neg_scores, axis=0))
            rewards_mismatch = np.concatenate(mismatch_groups)
            rewards_work = rewards_raw - alpha * rewards_mismatch
            pc_log = {
                "pc_match_mean": float(np.mean(rewards_raw)),
                "pc_mismatch_mean": float(np.mean(rewards_mismatch)),
                "pc_margin_mean": float(np.mean(rewards_raw - rewards_mismatch)),
            }
            t_rew += time.time() - ta
        rc = None
        if self.rc is not None:
            ta = time.time()
            rc = spectral_band_correction(rewards_work, log2_rolloff85(waves_all, sr, self.cfg), self.rc)
            t_rew += time.time() - ta
        R_eff_2d = (rewards_work if rc is None else rc["reward_corrected"]).reshape(self.P, self.G)
        if self.adv_name == "batch_std":
            for b in range(self.P):
                self.pool = self.pool.after(R_eff_2d[b])
            adv_2d, sigma_batch = E.batch_std(R_eff_2d, mode=self.adv_mode, eps=float(tc["advantage"]["eps"]),
                                              clip=float(tc["advantage"]["clip"]))
            adv = torch.as_tensor(adv_2d.reshape(-1), dtype=torch.float32)
            zero_var = bool(sigma_batch == 0.0)
            sp2 = self.pool.sigma_pool2
        else:
            adv_parts, zvs = [], []
            for b in range(self.P):
                ab, zv, sp2 = self.advantages(R_eff_2d[b])
                adv_parts.append(ab)
                zvs.append(zv)
            adv = torch.cat(adv_parts)
            zero_var = all(zvs)
            sigma_batch = float(np.std(R_eff_2d.reshape(-1), ddof=0))
        if zero_var and tc["zero_variance"] != "step":
            raise ValueError("only zero_variance = step is implemented")
        ts = self.timesteps(r) if self.P > 1 else self.timesteps(r, self.G)
        ncfg = dict(tc["diffusion_nft"], reference_coefficient=self.dual) if self.dual is not None else None
        dual_used = self.dual
        t1, t2 = t0 + t_roll, t0 + t_roll + t_rew
        m, kind = self.update(r, ro, adv, ts, nft_cfg=ncfg, loss_scale=1.0)
        t3 = time.time()
        comp_row = rows[0] if self.P == 1 else {"sample_id": ";".join(x["sample_id"] for x in rows)}
        out = self.book(r, comp_row, seeds_all, ro, rewards_raw, adv, zero_var, m, kind, (t0, t1, t2, t3))
        ext = {"group_size": self.G, "seed_salt": self.salt, "advantage_kind": self.adv_name, "sigma_pool2": sp2,
               "advantage_values": [float(a) for a in adv], "loss_scale": 1.0, "iw_raw": None,
               "timesteps": "|".join(",".join(map(str, t)) for t in ts), "kl_beta_used": None,
               "reference_coefficient_used": float((ncfg or tc["diffusion_nft"])["reference_coefficient"]),
               "prompts_per_round": self.P, "batch_reward_std": sigma_batch}
        if rc is not None:
            ext.update(phi_log2_rolloff85=[float(v) for v in rc["phi"]], rc_penalty=[float(v) for v in rc["penalty"]],
                       reward_corrected=[float(v) for v in rc["reward_corrected"]], rc_phi_nan=rc["phi_nan"])
        if pc_log is not None:
            ext.update(pc_log)
        if self.dual is not None and self.ar_ext:
            ext.update(self.controller_step(r, dual_used))
        elif self.dual is not None:
            a = self.x["adaptive_reference"]
            w = self.guards["refdev"]
            D = float(sum(w) / len(w))
            nxt = float(min(max(dual_used * math.exp(a["rate"] * (D - a["delta"]) / a["delta"]), a["lo"]), a["hi"]))
            if not math.isfinite(nxt):
                from algorithms import NonRetryableError
                raise NonRetryableError(f"adaptive reference coefficient became non-finite at round {r}")
            self.dual = nxt
            ext.update(dual_D=D, dual_next=nxt)
        if self.ema_cfg is not None:
            ext.update(self._update_ema())
        out.update(ext)
        self._check_abort_refdev(r)
        return out

    def run_round(self, r: int) -> dict:
        if self.use_batch_path:
            return self._run_batch_round(r)
        tc = self.tc
        t0 = time.time()
        samp = None
        if self.sampler is not None:
            idx, p = self.sampler.draw(r)
            row = self.pool_rows[idx]
            samp = {"index": idx, "p": p}
        else:
            row = self.train_rows[r - 1]
        prompt, text = row["gen_prompt"], row[self.text_field]
        two = rc = None
        if self.two is not None:
            seeds_all = self.round_seeds(r, self.two.expand_to)
            seeds = seeds_all[: self.two.first]
            ro = self.rollout(r, prompt, seeds)
            ta = time.time()
            rewards = list(self.reward.score(torch.stack(ro["waves"]), ro["sr"], [text] * len(seeds)))
            t_roll, t_rew = ta - t0, time.time() - ta
            two = self.two.decide(r, rewards, self.counters["generated"])
            if two["expand"]:
                more = seeds_all[self.two.first:]
                tb = time.time()
                ro2 = self.rollout(r, prompt, more, k0=len(seeds))
                tc_ = time.time()
                rewards += list(self.reward.score(torch.stack(ro2["waves"]), ro2["sr"], [text] * len(more)))
                t_roll += tc_ - tb
                t_rew += time.time() - tc_
                ro = {k: ro[k] + ro2[k] for k in ("trajs", "items", "waves")} | {"sr": ro["sr"],
                                                                             "retries": ro["retries"] + ro2["retries"]}
                seeds = seeds + more
            rewards = np.asarray(rewards, dtype=np.float64)
            t1, t2 = t0 + t_roll, t0 + t_roll + t_rew
        else:
            seeds = self.round_seeds(r)
            ro = self.rollout(r, prompt, seeds)
            t1 = time.time()
            rewards = self.reward.score(torch.stack(ro["waves"]), ro["sr"], [text] * len(seeds))
            if self.rc is not None:                                 # RC (in seconds_reward): R' for the advantages
                rc = spectral_band_correction(rewards, log2_rolloff85(ro["waves"], ro["sr"], self.cfg), self.rc)
            t2 = time.time()
        G = len(seeds)
        adv, zero_var, sp2 = self.advantages(rewards if rc is None else rc["reward_corrected"])
        if zero_var and tc["zero_variance"] != "step":
            raise ValueError("only zero_variance = step is implemented")
        ts = self.timesteps(r, G)
        scale, iw_raw = 1.0, None
        if samp is not None and self.x["prompt_sampling"]["iw"]:
            iw_raw, scale = self.sampler.importance_weight(float(samp["p"][samp["index"]]))
        dcfg = ncfg = None
        if self.dual is not None:
            if self.method == "ddpo":
                dcfg = dict(tc["ddpo"], kl_beta=self.dual)
            else:
                ncfg = dict(tc["diffusion_nft"], reference_coefficient=self.dual)
        dual_used = self.dual
        m, kind = self.update(r, ro, adv, ts, ddpo_cfg=dcfg, nft_cfg=ncfg, loss_scale=scale)
        t3 = time.time()
        out = self.book(r, row, seeds, ro, rewards, adv, zero_var, m, kind, (t0, t1, t2, t3))
        # ---- extension state after the step (all of it is saved in every checkpoint)
        ext = {"group_size": G, "seed_salt": self.salt, "advantage_kind": self.adv_name, "sigma_pool2": sp2,
               "advantage_values": [float(a) for a in adv], "loss_scale": scale, "iw_raw": iw_raw,
               "timesteps": "|".join(",".join(map(str, t)) for t in ts),
               "kl_beta_used": float((dcfg or tc["ddpo"])["kl_beta"]) if self.method == "ddpo" else None,
               "reference_coefficient_used": (float((ncfg or tc["diffusion_nft"])["reference_coefficient"])
                                              if self.method == "diffusion_nft" else None)}
        if rc is not None:                                  # raw M3 stays in raw_rewards / reward_mean / reward_std
            ext.update(phi_log2_rolloff85=[float(v) for v in rc["phi"]], rc_penalty=[float(v) for v in rc["penalty"]],
                       reward_corrected=[float(v) for v in rc["reward_corrected"]], rc_phi_nan=rc["phi_nan"])
        if self.dual is not None and self.ar_ext:
            ext.update(self.controller_step(r, dual_used))
        elif self.dual is not None:
            a = self.x["adaptive_reference"]
            w = self.guards["refdev"]                       # the formal guard window (20 rounds, this one included)
            D = float(sum(w) / len(w))
            nxt = float(min(max(dual_used * math.exp(a["rate"] * (D - a["delta"]) / a["delta"]), a["lo"]), a["hi"]))
            if not math.isfinite(nxt):
                from algorithms import NonRetryableError
                raise NonRetryableError(f"adaptive reference coefficient became non-finite at round {r}")
            self.dual = nxt
            ext.update(dual_D=D, dual_next=nxt)
        if two is not None:
            ext.update(two_stage_gap=two["gap"], two_stage_threshold=two["threshold"],
                       two_stage_expanded=int(two["expand"]), two_stage_budget_blocked=int(two["budget_blocked"]))
            if self.budget_exhausted() and r not in self.ckpt_rounds:
                self.ckpt_rounds = sorted(set(self.ckpt_rounds) | {r})       # the realised final round
        if samp is not None:
            p = samp["p"]
            sm = self.sampler.summary(p)
            ext.update(prompt_index=samp["index"], prompt_p=float(p[samp["index"]]), sampling_entropy=sm["entropy"],
                       sampling_kl_uniform=sm["kl_to_uniform"])
            C.append_csv(self.dir / "sampling_log.csv",
                         {"round": r, "prompt_index": samp["index"], "sample_id": row["sample_id"],
                          "p_chosen": float(p[samp["index"]]), "iw_raw": iw_raw, "iw": scale if iw_raw is not None else None,
                          "entropy": sm["entropy"], "kl_to_uniform": sm["kl_to_uniform"],
                          "probs": [float(v) for v in p]}, SAMPLING_FIELDS)
            self.sampler.update(samp["index"], rewards)
        if self.ema_cfg is not None:
            ext.update(self._update_ema())
        out.update(ext)
        self._check_abort_refdev(r)
        return out

    def controller_step(self, r: int, c: float) -> dict:
        """Extended controller after round r (c = the coefficient round r used): Dbar over the last `window` values of
        the guard list (this round included), update on rounds r % update_every == 0, hold otherwise."""
        from algorithms import NonRetryableError
        a = self.x["adaptive_reference"]
        w = self.guards["refdev"][-int(a["window"]):]
        D = float(sum(w) / len(w))
        if not math.isfinite(D):
            raise NonRetryableError(f"adaptive reference: non-finite mean reference deviation at round {r}")
        err = (D - a["delta"]) / a["delta"]
        nxt = c
        if r % int(a["update_every"]) == 0:
            nxt = controller_update(a, c, D, self.dual_ctl["prev_error"])
            self.dual_ctl = {"prev_error": err, "updates": self.dual_ctl["updates"] + 1, "last_update_round": r}
        if not math.isfinite(nxt):
            raise NonRetryableError(f"adaptive reference coefficient became non-finite at round {r}")
        self.dual = float(nxt)
        return {"dual_D": D, "dual_next": self.dual, "dual_error": err, "dual_controller": a["controller"]}

    # ---------------------------------------------------------------- state
    def ext_state(self) -> dict:
        es = {"pool": self.pool.to_dict(), "dual": self.dual, "two": self.two.to_dict() if self.two else None,
              "sampler": self.sampler.to_dict() if self.sampler else None, "ckpt_rounds": list(self.ckpt_rounds)}
        if self.ar_ext:                                     # extended controllers only (legacy state unchanged)
            es["dual_ctl"] = dict(self.dual_ctl)
        if self.ema_cfg is not None:                        # EMA runs only (legacy state unchanged)
            es["ema"] = {k: v.clone() for k, v in self.ema_state.items()}
            es["ema_step"] = int(self.ema_step)
        return es

    def state_dict(self) -> dict:
        sd = super().state_dict()
        sd["ext_state"] = copy.deepcopy(self.ext_state())
        if self.sampler is not None:
            sd["cursor"]["next_prompt"] = None              # drawn at run time from the sampler state
        elif self.P > 1:
            r_done = self.counters["round"]
            sd["cursor"]["next_prompt"] = (
                ";".join(x["sample_id"] for x in self.train_rows[r_done * self.P: (r_done + 1) * self.P])
                if r_done < self.rounds else None
            )
        return sd

    def load_state_dict(self, sd: dict) -> None:
        from algorithms import NonRetryableError
        from ext import estimators as E
        from ext import sampling as S
        super().load_state_dict(sd)
        es = sd.get("ext_state")
        if es is None:
            raise NonRetryableError("resume refused: the checkpoint has no extension state")
        self.pool = E.PoolState.from_dict(es["pool"])
        self.dual = es["dual"]
        if self.ar_ext:
            if not isinstance(es.get("dual_ctl"), dict):
                raise NonRetryableError("resume refused: the checkpoint has no adaptive reference controller state")
            self.dual_ctl = dict(es["dual_ctl"])
        if self.ema_cfg is not None:
            if not isinstance(es.get("ema"), dict) or "ema_step" not in es:
                raise NonRetryableError("resume refused: the checkpoint has no EMA state")
            self.ema_state = {k: v.clone() for k, v in es["ema"].items()}
            self.ema_step = int(es["ema_step"])
        if self.two is not None:
            ag = self.x["adaptive_g"]
            self.two = S.TwoStageG(**{k: ag[k] for k in ADAPTIVE_G}, state=es["two"])
        if self.sampler is not None:
            ps = self.x["prompt_sampling"]
            self.sampler = S.PromptSampler(ps["name"], len(self.pool_rows), mix=ps["mix"], ema=ps["ema"],
                                           quantile=ps["quantile"], iw_clip=ps["iw_clip"], state=es["sampler"])
        self.ckpt_rounds = sorted(set(self.ckpt_rounds) | {int(c) for c in es.get("ckpt_rounds", [])})

    # ---------------------------------------------------------------- validation (EMA-aware)
    def validate(self, r: int, state: dict) -> None:
        if r > 0 and self.ema_cfg is not None and self.ema_cfg.get("use_for_eval", True):
            if r == self.counters["round"] and self.ema_state is not None:
                state = self.ema_state
            else:
                ck_path = self.dir / "checkpoints" / T.ckpt_name(r) / "state.pt"
                if ck_path.is_file():
                    sd = torch.load(ck_path, map_location="cpu", weights_only=False)
                    ema_st = (sd.get("ext_state") or {}).get("ema")
                    if ema_st is not None:
                        state = ema_st
        super().validate(r, state)

    # ---------------------------------------------------------------- round 0 (read-only reuse of the formal one)
    def shared_round0(self) -> None:
        """Round 0 is the Base model (B = 0) on the formal validation seeds, identical for every variant unless the
        sampler schedule (steps/shift) or decoder precision was overridden. When identical, formal runs/_shared_round0
        clips are copied (sha256-checked); when sampler/precision differ, local round-0 validation is generated."""
        from algorithms import NonRetryableError
        p = self.policy
        ac = self.tc["acestep"]
        dec_prec = str((self.tc.get("precision") or {}).get("decoder", "bf16_autocast"))
        if int(ac["steps"]) != 50 or float(ac["shift"]) != 1.0 or dec_prec != "bf16_autocast":
            out = self.val_dir(0)
            first = self.val_rows[0]
            ze = p.zero_effect_check(first["gen_prompt"], C.seed_for("expr4_val", first["sample_id"]))
            tol = float(self.cfg["smoke"]["zero_effect_tol"])
            if not ze["lora_B_all_zero"] or ze["velocity_rel_diff"] > tol:
                raise NonRetryableError(f"initial LoRA is not effect-free: {ze}")
            rows = self._val_generate(out, 0, p.reference_state)
            C.write_csv(out / "val_m3.csv", rows, T.VAL_FIELDS)
            rec = {"lora_init_sha256": p.lora_sha256(p.reference_state), "fingerprint": self.fp, "zero_effect": ze,
                   "ids": [v["sample_id"] for v in self.val_rows], "prompts_sha256": self._val_prompts_sha(),
                   "data_lock_sha256": self.lock_sha, "gpu": p.gpu_name(), "generated_by": self.method,
                   "local_round0": True, "steps": int(ac["steps"]), "shift": float(ac["shift"]), "precision": dec_prec,
                   "sha256": {x["sample_id"]: x["wav_sha256"] for x in rows}}
            C.write_json(out / "COMPLETE.json", rec)
            self.log(f"round-0 validation generated locally ({len(rows)} clips, steps={ac['steps']}, shift={ac['shift']})")
            return
        shared = Path(self.rt.get("round0_dir") or C.path(self.cfg, "runs", "_shared_round0", "val", "round_000"))
        rec = C.read_json(shared / "COMPLETE.json")
        if rec is None:
            raise FileNotFoundError(f"formal shared round-0 validation {C.rel(self.cfg, shared)}/COMPLETE.json is "
                                    "missing (extension runs reuse it read-only and never generate it)")
        ref = p.reference_state
        b_zero = any("lora_B" in k for k in ref) and all(not bool(v.any()) for k, v in ref.items() if "lora_B" in k)
        lora_changed = bool(set(self.x.get("changed") or ()) & {"lora.r", "lora.alpha", "lora.init", "lora.target_modules"})
        bad = [k for k, ok in (("formal train config", rec.get("fingerprint") == self.rt.get("formal_train_fingerprint")),
                               ("val ids", rec["ids"] == [v["sample_id"] for v in self.val_rows]),
                               ("val prompts", rec.get("prompts_sha256") == self._val_prompts_sha()),
                               ("data lock", rec.get("data_lock_sha256") == self.lock_sha),
                               ("initial LoRA B = 0", b_zero),
                               ("LoRA init", rec["lora_init_sha256"] == p.lora_sha256(ref) or self.salt is not None or lora_changed))
               if not ok]
        if bad:
            raise NonRetryableError(f"formal shared round-0 validation cannot be reused by this variant: {bad}")
        self._copy_round0(shared, rec, reused_by_extension=True, extension_fingerprint=self.fp,
                          extension_lora_init_sha256=p.lora_sha256(ref))

    def summary(self) -> dict:
        s = super().summary()
        cks = self.checkpoints()
        last = max(cks, key=lambda k: (cks[k]["round"], k != "latest")) if cks else None
        s["last_valid_checkpoint"] = C.rel(self.cfg, self.dir / "checkpoints" / last) if last else None
        s["ext"] = {"settings": self.x, "dual_value": self.dual, "budget_exhausted": self.budget_exhausted(),
                    "checkpoint_rounds": list(self.ckpt_rounds)}
        if self.ar_ext:
            s["ext"]["dual_controller_state"] = dict(self.dual_ctl)
        if self.ema_cfg is not None:
            s["ext"]["ema_step"] = int(self.ema_step)
            s["ext"]["ema_lora_sha256"] = self.policy.lora_sha256(self.ema_state)
        return s


# ---------------------------------------------------------------------------------------------------- plan
def _iso(t: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(t))


def run_flags(cfg: dict, exp: dict | None = None) -> dict:
    """--mock-rm / --limit-* of this run: cfg["ext_run"] as run_ext sets it (ext.run_flags); exp["ext_run"] also
    accepted (sub-runs of the smoke)."""
    f = dict((exp or {}).get("ext_run") or {})
    f.update({k: v for k, v in dict((cfg or {}).get("ext_run") or {}).items() if v not in (None, False)})
    lr, lp = f.get("limit_rounds"), f.get("limit_prompts")
    return {"mock_rm": bool(f.get("mock_rm")), "limit_rounds": int(lr) if lr is not None else None,
            "limit_prompts": int(lp) if lp is not None else None, "force_retry": bool(f.get("force_retry"))}


def formal_base(cfg: dict) -> dict:
    """The formal Expr4 config inside whatever run_ext merged: top-level keys the formal config does not have (the
    experiment's own fields) are dropped, so they cannot leak into the training fingerprint."""
    keys = set(C.load_config(root=cfg.get("root")).keys())
    return {k: copy.deepcopy(v) for k, v in cfg.items() if k in keys or str(k).startswith("_")}


def plan(cfg: dict, exp: dict, out: Path, flags: dict | None = None) -> dict:
    """Resolve one experiment: training config, run folder, expected counts. Raises on any inconsistency (before
    any GPU work)."""
    flags = flags or run_flags(cfg, exp)
    method = _method(exp)
    base = formal_base(cfg)
    n_train = len(C.load_split(base, "train")) if base.get("root") and C.path(base, "data", "train.csv").is_file() else None
    ov = dict(exp.get("overrides") or {})
    limited = flags.get("limit_rounds") is not None or flags.get("limit_prompts") is not None
    if flags.get("limit_rounds") is not None:
        N = max(1, int(flags["limit_rounds"]))
        if "adaptive_g" in ov:
            ov["adaptive_g"] = dict(ov["adaptive_g"] or {}, max_rounds=min(N, ADAPTIVE_G["max_rounds"]))
        else:
            ov["rounds"] = min(N, int(ov.get("rounds", base["train"]["rounds"])))
    tcfg = apply_overrides(base, method, ov, n_train=n_train)
    expected = expected_counts(tcfg)
    if limited and (tcfg["train"].get("ext") or {}).get("adaptive_g"):
        expected.update(generated_samples=REALISED, backward_calls=REALISED)
    notes = []
    if flags.get("limit_prompts") is not None:
        notes.append("--limit-prompts: training prompts = rounds (use --limit-rounds); it limits the EVD prompts only")
    if not limited and exp.get("expected") is not None:
        want = {k: (list(v) if isinstance(v, (list, tuple)) else v) for k, v in exp["expected"].items()}
        if want != expected:
            raise ValueError(f"{exp.get('id')}: YAML `expected` {want} differs from the resolved plan {expected}")
    formal_fp = C.train_fingerprint(base)
    out = Path(out)
    tcfg["_run_dir"] = str(out / "run")
    tcfg["_ext"] = {"id": exp.get("id"), "formal_train_fingerprint": formal_fp, "mock_rm": flags["mock_rm"],
                    "limited": limited, "recovery": f"python3 ext/run_ext.py --exp {exp.get('id')}",
                    "round0_dir": str(C.path(base, "runs", "_shared_round0", "val", "round_000"))}
    evd_cfg = dict(tcfg)
    if cfg.get("ext_run") is not None:
        evd_cfg["ext_run"] = copy.deepcopy(cfg["ext_run"])        # mock / limit flags for ext.score.evd
    return {"id": exp.get("id"), "method": method, "cfg": tcfg, "evd_cfg": evd_cfg, "base": base, "out": out,
            "run_dir": out / "run",
            "evd_dir": out / "run" / "evd", "expected": expected, "formal_train_fingerprint": formal_fp,
            "train_fingerprint": C.train_fingerprint(tcfg), "mock_rm": flags["mock_rm"], "limited": limited,
            "plumbing": flags["mock_rm"] or limited, "notes": notes}


# ---------------------------------------------------------------------------------------------------- verification
def final_round(p: dict) -> int | None:
    st = C.read_json(p["run_dir"] / "STATUS.json", {}) or {}
    return st.get("rounds_done") if st.get("state") == "PASS" else None


def verify_run(p: dict) -> tuple[dict, list[str]]:
    """Counts of a finished run folder, re-verified from disk (STATUS, checkpoint sha256, validation, log rows)."""
    rd, failed = p["run_dir"], []
    st = C.read_json(rd / "STATUS.json", {}) or {}
    counts = {"rounds": st.get("rounds_done"), "optimizer_steps": st.get("optimizer_steps"),
              "backward_calls": st.get("backward_calls"), "generated_samples": st.get("generated_samples")}
    if st.get("state") != "PASS":
        failed.append(f"train_state_{st.get('state', 'missing')}")
    if st.get("fingerprint") != p["train_fingerprint"]:
        failed.append("train_fingerprint")
    rows = C.read_csv(rd / "training_log.csv") if (rd / "training_log.csv").is_file() else []
    counts["training_log_rows"] = len(rows)
    if [int(x["round"]) for x in rows] != list(range(1, len(rows) + 1)):
        failed.append("training_log_rounds")
    cks = {}
    for d in sorted((rd / "checkpoints").glob("round_*")) if (rd / "checkpoints").is_dir() else []:
        meta = T.complete_checkpoint(d)
        if meta:
            cks[int(meta["round"])] = meta["state_sha256"]
    counts["checkpoints"] = sorted(cks)
    rec = st.get("checkpoints") or {}
    if any(rec.get(T.ckpt_name(r)) != sha for r, sha in cks.items()):
        failed.append("checkpoint_sha256")
    counts["val_rounds"] = sorted(int(d.name[6:]) for d in (rd / "val").glob("round_*")
                                  if (d / "COMPLETE.json").is_file()) if (rd / "val").is_dir() else []
    return counts, failed


def verify_evd(p: dict, R: int | None) -> tuple[bool, list[str], dict]:
    rec = C.read_json(p["evd_dir"] / "EVD_COMPLETE.json")
    if not rec or R is None:
        return False, [], {}
    bad = []
    ck = p["run_dir"] / "checkpoints" / T.ckpt_name(R)
    meta = T.complete_checkpoint(ck)
    if not meta or meta["state_sha256"] != rec.get("checkpoint_sha256"):
        bad.append("evd_checkpoint")
    for k in ("per_clip", "set_metrics"):
        f = p["out"] / rec.get(f"{k}_path", "") if rec.get(f"{k}_path") else None
        if f is None or not f.is_file() or C.sha256_file(f) != rec.get(f"{k}_sha256"):
            bad.append(f"evd_{k}")
    return not bad, bad, rec


def write_ext_status(out: Path, exp_id: str, typ: str, state: str, *, failed, counts, expected, started: float,
                     mock_rm: bool, limited: bool, notes=(), peak_vram_gb=None, peak_rss_gb=None, **extra) -> dict:
    """$EXPR4_ROOT/ext/<ID>/STATUS.json (INTERFACE_EXT schema), written atomically on every exit path with a fresh
    `ended`; earlier copies go to status_history/."""
    out = Path(out)
    ended = time.time()
    rc = out / "resolved_config.yaml"
    code = ext_code_record()
    rec = {"experiment": exp_id, "stage": f"ext:{exp_id}", "type": typ, "state": state, "failed": list(failed),
           "counts": counts, "expected": expected, "started": _iso(started), "ended": _iso(ended),
           "elapsed_s": ended - started, "gpu": C.gpu_name(), "peak_vram_gb": peak_vram_gb, "peak_rss_gb": peak_rss_gb,
           "resolved_config_sha256": C.sha256_file(rc) if rc.is_file() else None,
           "code_sha256": C.sha256_text(C.canonical(code).decode()), "mock_rm": bool(mock_rm), "limited": bool(limited),
           "notes": list(notes), "updated": _iso(ended), **extra}
    C.archive_status(out)
    C.write_json(out / "STATUS.json", rec)
    return rec


def _peak_vram(rd: Path, extra: float | None = None) -> float | None:
    vals = [float(x["peak_vram_gb"]) for x in (C.read_csv(rd / "resources.csv") if (rd / "resources.csv").is_file() else [])
            if x.get("peak_vram_gb")]
    if extra is not None:
        vals.append(extra)
    return max(vals) if vals else None


# ---------------------------------------------------------------------------------------------------- EVD
def default_evd(cfg: dict, spec: str, out_dir: Path, policy, log) -> dict:
    from ext import score as S                                   # inference/eval owner's module
    steps = int(cfg["train"]["acestep"]["steps"])
    return S.evd(cfg, spec, out_dir, cfg_scale=1.0, steps=steps, policy=policy, log=log)


def run_evd(p: dict, policy, log, evd_fn=None) -> dict:
    """EVD of the final checkpoint with the already-loaded policy (LoRA assigned from the sha-checked checkpoint;
    uses EMA adapter weights when ema.use_for_eval is active)."""
    rd = p["run_dir"]
    R = final_round(p)
    ck = rd / "checkpoints" / T.ckpt_name(R)
    meta = T.complete_checkpoint(ck)
    st = C.read_json(rd / "STATUS.json", {})
    if not meta or (st.get("checkpoints") or {}).get(T.ckpt_name(R)) != meta["state_sha256"]:
        raise RuntimeError(f"final checkpoint {C.rel(p['cfg'], ck)} is incomplete or differs from STATUS")
    sd = torch.load(ck / "state.pt", map_location="cpu", weights_only=False)
    policy.assign(sd["lora"])
    if policy.lora_sha256() != meta["lora_sha256"]:
        raise RuntimeError("loaded LoRA differs from the checkpoint record")
    ema_cfg = (p["cfg"]["train"].get("ext") or {}).get("ema")
    ema_used = False
    if ema_cfg and ema_cfg.get("use_for_eval", True):
        ema_st = (sd.get("ext_state") or {}).get("ema")
        if ema_st is None:
            raise RuntimeError("ema.use_for_eval is enabled but final checkpoint has no ext_state['ema']")
        policy.assign(ema_st)
        ema_used = True
    eval_lora_sha = policy.lora_sha256()
    spec = f"ext:{p['id']}:r{R:03d}"
    ed = p["evd_dir"]
    ed.mkdir(parents=True, exist_ok=True)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    steps = int(p["cfg"]["train"]["acestep"]["steps"])
    log(f"{p['id']}: EVD of {spec} (D100 x k0, CFG 1, {steps} steps{', EMA' if ema_used else ''}) -> {C.rel(p['cfg'], ed)}")
    res = (evd_fn or default_evd)(p.get("evd_cfg") or p["cfg"], spec, ed, policy, log)
    pcs = sorted(ed.rglob("per_clip.csv"))
    sms = sorted(ed.rglob("set_metrics.json"))
    if len(pcs) != 1 or len(sms) != 1:
        raise RuntimeError(f"EVD wrote {len(pcs)} per_clip.csv and {len(sms)} set_metrics.json under {ed}")
    rows = C.read_csv(pcs[0])
    m3 = [float(x["m3"]) for x in rows if x.get("m3") not in (None, "")]
    if not rows or len(m3) != len(rows) or not all(math.isfinite(v) for v in m3):
        raise RuntimeError(f"EVD per_clip.csv has {len(rows)} rows, {len(m3)} finite M3 values")
    vram = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else None
    rec = {"spec": spec, "round": R, "checkpoint_sha256": meta["state_sha256"], "lora_sha256": meta["lora_sha256"],
           "eval_lora_sha256": eval_lora_sha, "ema_used": ema_used,
           "n_clips": len(rows), "per_clip_path": pcs[0].relative_to(p["out"]).as_posix(),
           "per_clip_sha256": C.sha256_file(pcs[0]), "set_metrics_path": sms[0].relative_to(p["out"]).as_posix(),
           "set_metrics_sha256": C.sha256_file(sms[0]), "gpu": C.gpu_name(), "seconds": time.time() - t0,
           "peak_vram_gb": vram, "returned_groups": sorted(res) if isinstance(res, dict) else None,
           "mock_rm": p["mock_rm"], "written": time.time()}
    C.write_json(ed / "EVD_COMPLETE.json", rec)
    return rec


# ---------------------------------------------------------------------------------------------------- handler
def _init_dtype(state: dict) -> torch.dtype:
    """The dtype GuidedPolicy.init_lora wrote A in when the policy was built (A values exactly representable in bf16 /
    fp16 = the LoRA was created in that dtype and cast to fp32 afterwards, as build_policy does)."""
    a = [v for k, v in state.items() if "lora_A" in k]
    for dt in (torch.bfloat16, torch.float16):
        if a and all(torch.equal(v, v.to(dt).float()) for v in a):
            return dt
    return torch.float32


def reset_policy(policy, cfg: dict, built_seed: int) -> None:
    """Put the variant's initial LoRA (train.lora.init_seed: A seeded, B = 0) into the policy as current, reference and
    old state, so one loaded policy can serve several variants (tests, XS_smoke_train). `built_seed` = the init seed
    the policy was built with. The same seed restores the build-time init bit for bit; another seed re-runs
    GuidedPolicy.init_lora in the dtype of the build-time init, i.e. what build_policy(cfg) would give. (run_ext jobs
    build the policy from the variant's own config, so they always take the first branch.)"""
    seed = int(cfg["train"]["lora"]["init_seed"])
    init_mode = str(cfg["train"]["lora"].get("init", "kaiming"))
    rec = getattr(policy, "_ext_init", None)
    if rec is None:
        ref = policy.reference_state
        if any(bool(v.any()) for k, v in ref.items() if "lora_B" in k):
            raise RuntimeError("policy reference state is not an initial LoRA (B != 0)")
        rec = {"seed": int(built_seed), "init": "kaiming", "state": {k: v.clone() for k, v in ref.items()},
               "dtype": _init_dtype(ref)}
        policy._ext_init = rec
    if init_mode == "gaussian":
        from algorithms.policy import gaussian_lora_init
        gaussian_lora_init(policy, seed, int(cfg["train"]["lora"]["r"]))
        for q in policy.lora_params:
            q.data = q.data.float()
        state = policy.capture()
    elif seed == rec["seed"] and rec.get("init", "kaiming") == "kaiming":
        state = {k: v.clone() for k, v in rec["state"].items()}
    else:
        for q in policy.lora_params:
            q.data = q.data.to(rec["dtype"])
        policy.init_lora(seed)
        for q in policy.lora_params:
            q.data = q.data.float()
        state = policy.capture()
    policy.assign(state)
    policy.reference_state = policy.capture()
    policy.old_state = policy.capture()


def _prepare_run_dir(p: dict, log) -> None:
    """run/ belongs to one training config. A plumbing run (--mock-rm / --limit-*) left in run/ is moved aside before
    the real run; a real run is never moved or overwritten by a plumbing run."""
    rd = p["run_dir"]
    if not rd.is_dir():
        if p["plumbing"]:
            rd.mkdir(parents=True, exist_ok=True)
            C.write_json(rd / "PLUMBING.json", {"mock_rm": p["mock_rm"], "limited": p["limited"],
                                                "note": "plumbing run (not a result); moved aside by the real run"})
        return
    plumb = C.read_json(rd / "PLUMBING.json")
    if p["plumbing"] and not plumb and any(rd.iterdir()):
        raise RuntimeError(f"{C.rel(p['cfg'], rd)} holds a real run; plumbing runs (--mock-rm / --limit-*) need an "
                           "experiment folder without one")
    if not p["plumbing"] and plumb:
        dst = p["out"] / f"_plumbing_{time.strftime('%Y%m%dT%H%M%S')}"
        shutil.move(str(rd), str(dst))
        log(f"{p['id']}: moved the earlier plumbing run to {dst.name}/ (not a result)")
    elif p["plumbing"] and plumb and (plumb.get("mock_rm"), plumb.get("limited")) != (p["mock_rm"], p["limited"]):
        dst = p["out"] / f"_plumbing_{time.strftime('%Y%m%dT%H%M%S')}"
        shutil.move(str(rd), str(dst))
        rd.mkdir(parents=True)
        C.write_json(rd / "PLUMBING.json", {"mock_rm": p["mock_rm"], "limited": p["limited"]})


def _outputs(p: dict) -> list[Path]:
    """Result files whose sha256 the extension STATUS records (stable once the experiment is complete)."""
    R = final_round(p)
    rd = p["run_dir"]
    files = [rd / "training_log.csv", rd / "val_m3.csv"]
    if R is not None:
        files += [rd / "checkpoints" / T.ckpt_name(R) / "state.pt", rd / "checkpoints" / T.ckpt_name(R) / "META.json"]
    rec = C.read_json(p["evd_dir"] / "EVD_COMPLETE.json") or {}
    files += [p["evd_dir"] / "EVD_COMPLETE.json"] + [p["out"] / rec[k] for k in ("per_clip_path", "set_metrics_path")
                                                    if rec.get(k)]
    if rec:
        files.append(p["evd_dir"] / "_features.npz")
    return [f for f in files if f.is_file()]


def _result(rec: dict, outputs: list[Path], extra: dict) -> dict:
    """The run_ext handler protocol (ext/__init__.py): counts, expected, failed, notes, outputs, extra (+ the
    STATUS record this module wrote). run_ext adds counts_differ_from_expected itself."""
    return dict(rec, failed=[f for f in rec["failed"] if f != "counts_differ_from_expected"], outputs=list(outputs),
                extra=extra)


def run(cfg: dict, exp: dict, out, log=None, *, policy=None, reward=None, evd_fn=None) -> dict:
    """`train_variant` handler: train (resumable) -> EVD on the same node -> verify -> STATUS.json (rewritten on
    every exit path, the already-complete one included, after re-verifying the outputs). Returns the handler
    protocol dict. Exceptions are recorded as FAIL and re-raised."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    log = log or C.Log(out / "ext_train.log")
    if exp.get("variants"):                                       # XS_smoke_train
        return run_smoke(cfg, exp, out, log, policy=policy, reward=reward, evd_fn=evd_fn)
    started = time.time()
    flags = run_flags(cfg, exp)
    exp_id = str(exp.get("id"))
    typ = str(exp.get("type", "train_variant"))
    monitor = C.ResourceMonitor().start()
    old_term = signal.signal(signal.SIGTERM, T._sigterm) if hasattr(signal, "SIGTERM") else None
    p, counts, expected, notes, evd_vram = None, {}, {}, [], None
    try:
        p = plan(cfg, exp, out, flags)
        expected, notes = dict(p["expected"]), list(p["notes"])
        formal = C.read_json(C.path(p["base"], "runs", p["method"], "STATUS.json"))
        if formal is None:
            notes.append(f"runs/{p['method']}/STATUS.json not found: base config not compared with the formal run")
        elif formal.get("fingerprint") != p["formal_train_fingerprint"]:
            from algorithms import NonRetryableError
            raise NonRetryableError(f"the base train config (fingerprint {p['formal_train_fingerprint'][:12]}) is not "
                                    f"the one of the formal {p['method']} run ({str(formal.get('fingerprint'))[:12]})")
        _prepare_run_dir(p, log)
        counts, failed = verify_run(p)
        done = not failed and isinstance(counts.get("rounds"), int)
        evd_ok = done and verify_evd(p, final_round(p))[0]
        if not (done and evd_ok):
            if policy is None:
                from algorithms.policy import build_policy
                policy = build_policy(p["cfg"])
                built = int(p["cfg"]["train"]["lora"]["init_seed"])
            else:
                built = int(p["base"]["train"]["lora"]["init_seed"])   # a caller's policy: built from the base config
            reset_policy(policy, p["cfg"], built)
            if not done:
                log(f"{exp_id}: training {p['method']} with overrides {exp.get('overrides') or {}} "
                    f"(fingerprint {p['train_fingerprint'][:12]}) in {C.rel(p['cfg'], p['run_dir'])}")
                T.train(p["cfg"], p["method"], mock_rm=p["mock_rm"], policy=policy, reward=reward, log=log,
                        trainer_cls=ExtTrainer, force_retry=flags["force_retry"])
                counts, failed = verify_run(p)
                if failed:
                    raise RuntimeError(f"training finished but the run folder fails verification: {failed}")
            else:
                log(f"{exp_id}: training already complete (round {counts['rounds']}); EVD only")
            evd_vram = run_evd(p, policy, log, evd_fn).get("peak_vram_gb")
        else:
            log(f"{exp_id}: already complete (training PASS, EVD complete); outputs re-verified")
        evd_good, evd_bad, evd_rec = verify_evd(p, final_round(p))
        counts["evd"] = bool(evd_good)
        failed = list(failed) + list(evd_bad)
        expected = realise(expected, counts, p["cfg"])
        if counts != expected:
            failed.append("counts_differ_from_expected")
        peaks = monitor.stop()
        outputs = _outputs(p)
        extra = {"method": p["method"], "train_fingerprint": p["train_fingerprint"],
                 "formal_train_fingerprint": p["formal_train_fingerprint"], "overrides": exp.get("overrides") or {},
                 "run_dir": C.rel(p["cfg"], p["run_dir"]), "evd_dir": C.rel(p["cfg"], p["evd_dir"]),
                 "evd": evd_rec or None, "minutes_estimate": exp.get("minutes_estimate"),
                 "outputs_sha256": {C.rel(p["cfg"], f): C.sha256_file(f) for f in outputs}}
        rec = write_ext_status(out, exp_id, typ, "PASS" if not failed else "FAIL", failed=failed, counts=counts,
                               expected=expected, started=started, mock_rm=p["mock_rm"], limited=p["limited"],
                               notes=notes, peak_vram_gb=_peak_vram(p["run_dir"], evd_vram or evd_rec.get("peak_vram_gb")),
                               peak_rss_gb=peaks["rss_gb"], **extra)
        return _result(rec, outputs, extra)
    except BaseException as e:
        peaks = monitor.stop()
        fr = C.fail_record(e)
        interrupted = isinstance(e, (KeyboardInterrupt, T.Interrupted))
        tst = C.read_json(p["run_dir"] / "STATUS.json", {}) if p else {}
        write_ext_status(out, exp_id, typ, "FAIL", failed=["interrupted" if interrupted else "exception"],
                         counts=counts, expected=expected, started=started, mock_rm=flags["mock_rm"],
                         limited=flags.get("limit_rounds") is not None or flags.get("limit_prompts") is not None,
                         notes=notes, peak_vram_gb=_peak_vram(p["run_dir"]) if p else None, peak_rss_gb=peaks["rss_gb"],
                         reason="interrupted" if interrupted else fr["error"], error=fr["error"],
                         traceback=fr["traceback"], retry_allowed=bool(fr["retry_allowed"] or interrupted),
                         force_required=bool(fr["force_required"] and not interrupted),
                         train_status=(tst or {}).get("state"), last_valid_checkpoint=(tst or {}).get("last_valid_checkpoint"))
        log(f"{exp_id}: FAIL {type(e).__name__}: {e}")
        raise
    finally:
        if old_term is not None:
            signal.signal(signal.SIGTERM, old_term)


# ---------------------------------------------------------------------------------------------------- XS_smoke_train
def _rc_row_ok(row: dict, rc: dict, tc: dict) -> bool:
    """One training-log row of an RC run: penalties >= 0, R' = raw - kappa * d, the advantages = z-score of R'."""
    from algorithms import group_advantages
    try:
        cols = {k: [float(v) if v != "" else float("nan") for v in row[k].split(";")]
                for k in ("raw_rewards", "phi_log2_rolloff85", "rc_penalty", "reward_corrected", "advantage_values")}
    except (KeyError, ValueError, AttributeError):
        return False
    raw, phi, d, rr = (np.asarray(cols[k]) for k in ("raw_rewards", "phi_log2_rolloff85", "rc_penalty", "reward_corrected"))
    if not (len(raw) == len(phi) == len(d) == len(rr) == len(cols["advantage_values"])):
        return False
    want = spectral_band_correction(raw, phi, rc)
    adv_ok = True
    if not (tc.get("ext") or {}).get("advantage"):                   # group_std (the other estimators: own tests)
        adv = group_advantages(rr, float(tc["advantage"]["eps"]))[0].tolist()
        adv_ok = bool(np.allclose(cols["advantage_values"], adv, rtol=0, atol=1e-6))
    return bool(np.all(d >= 0) and np.allclose(d, want["penalty"], rtol=0, atol=1e-9)
                and np.allclose(rr, want["reward_corrected"], rtol=0, atol=1e-9)
                and int(row.get("rc_phi_nan") or 0) == want["phi_nan"] and adv_ok)


def _log_checks(rd: Path, tc: dict) -> dict:
    rows = C.read_csv(rd / "training_log.csv")
    res = C.read_csv(rd / "resources.csv") if (rd / "resources.csv").is_file() else []
    gn = [float(x["grad_norm"]) for x in rows]
    rw = [float(v) for x in rows for v in x["raw_rewards"].split(";")]
    vr = [float(x["peak_vram_reserved_gb"]) for x in res if x.get("peak_vram_reserved_gb")]
    gu = [float(x["gpu_used_gb"]) for x in res if x.get("gpu_used_gb")]
    x_ = tc.get("ext") or {}
    hooks = {}
    if x_.get("reward_correction"):                     # wave-25i RC: R' = raw M3 - kappa * d, d >= 0, A from R'
        hooks["rc_columns_consistent"] = bool(rows) and all(_rc_row_ok(x, x_["reward_correction"], tc) for x in rows)
    if x_.get("timestep_sampling") == "stratified":
        steps, n = int(tc["acestep"]["steps"]), int(tc["train_timesteps_per_sample"])
        hooks["timesteps_stratified"] = bool(rows) and all(
            [stratum(int(t), steps, n) for t in clip.split(",")] == list(range(n))
            for x in rows for clip in x["timesteps"].split("|"))
    return {**hooks, "grad_finite_nonzero": all(math.isfinite(g) and g > 0 for g in gn),
            "rewards_finite": bool(rw) and all(math.isfinite(v) for v in rw),
            "one_step_per_round": [int(x["optimizer_steps"]) for x in rows] == [1] * len(rows),
            "_group_sizes": [int(x["group_size"]) for x in rows if x.get("group_size")],
            "_seconds_per_round": [float(x["seconds"]) for x in rows],
            "_peak_vram_reserved_gb": max(vr) if vr else None, "_peak_gpu_used_gb": max(gu) if gu else None}


def run_smoke(cfg: dict, exp: dict, out: Path, log, *, policy=None, reward=None, evd_fn=None) -> dict:
    """XS_smoke_train (5070 Ti, real models): every training hook for a few rounds through the real Trainer, a resume
    test, the G = 32 micro-batch VRAM peak, a tiny gradient bank with the GPU linearity check, and EVD of one variant
    when the dev set is locked. SMOKE - not a result. Every sub-run is rebuilt from scratch."""
    started = time.time()
    flags = run_flags(cfg, exp)
    exp_id, typ = str(exp.get("id")), str(exp.get("type", "train_variant"))
    limits = dict(exp.get("limits") or {})
    vram_lim, gpu_lim = float(limits.get("trainer_vram_reserved_gb", 15.0)), float(limits.get("gpu_used_gb", 15.5))
    monitor = C.ResourceMonitor(every=0.5, gpu_every=5).start()
    old_term = signal.signal(signal.SIGTERM, T._sigterm) if hasattr(signal, "SIGTERM") else None
    own_reward = reward is None
    checks, counts, expected, notes, report = {}, {}, {}, ["SMOKE - not a result"], {"variants": {}}
    try:
        base = formal_base(cfg)
        if policy is None:
            from algorithms.policy import build_policy
            policy = build_policy(base)
        if reward is None:
            import reward as R
            reward = R.build_reward(base, mock=flags["mock_rm"])
        sflags = dict(flags, limit_rounds=None, limit_prompts=None)
        for v in exp["variants"]:
            name = str(v["name"])
            sub = {"id": exp_id, "method": v["method"], "overrides": v.get("overrides") or {}}
            vout = out if v.get("evd") else out / name             # the EVD variant uses ext/<ID>/run (spec resolution)
            shutil.rmtree(vout / "run", ignore_errors=True)
            p = plan(cfg, sub, vout, sflags)
            p["plumbing"] = False
            reset_policy(policy, p["cfg"], int(base["train"]["lora"]["init_seed"]))
            report["init_dtype"] = str(policy._ext_init["dtype"])
            log(f"{exp_id}/{name}: LoRA init seed {p['cfg']['train']['lora']['init_seed']} "
                f"(build-time init dtype {report['init_dtype']}), overrides {sub['overrides']}")
            t0 = time.time()
            if v.get("resume_test"):
                T.train(p["cfg"], p["method"], mock_rm=p["mock_rm"], policy=policy, reward=reward, log=log,
                        trainer_cls=ExtTrainer, until=int(v.get("resume_after", 2)))
                saved = torch.load(p["run_dir"] / "checkpoints" / "latest" / "state.pt", map_location="cpu",
                                   weights_only=False)
                g = torch.Generator().manual_seed(99)
                policy.assign({k: torch.randn(x.shape, generator=g) for k, x in policy.capture().items()})
                c2 = dict(p["cfg"], _lock_sha256=C.verify_lock(p["cfg"])["sha256"])
                tr = ExtTrainer(c2, p["method"], policy, reward, log=log)
                tr.start()
                now = tr.state_dict()
                same = {k: T._state_equal(now[k], saved[k]) for k in ("lora", "old_lora", "optimizer", "scheduler",
                                                                       "rng", "guards", "parity", "ext_state")}
                same["counters"] = ({k: x for k, x in now["counters"].items() if k != "elapsed"} ==
                                    {k: x for k, x in saved["counters"].items() if k != "elapsed"})
                checks[f"{name}_resume_restores_state"] = all(same.values())
                report.setdefault("resume", {})[name] = same
            T.train(p["cfg"], p["method"], mock_rm=p["mock_rm"], policy=policy, reward=reward, log=log,
                    trainer_cls=ExtTrainer)
            cnt, bad = verify_run(p)
            want = realise({k: x for k, x in p["expected"].items() if k != "evd"}, cnt, p["cfg"])
            counts[name], expected[name] = cnt, want
            checks[f"{name}_run_verified"] = not bad
            checks[f"{name}_counts"] = cnt == want
            lc = _log_checks(p["run_dir"], p["cfg"]["train"])
            for k, x in lc.items():
                if not k.startswith("_"):
                    checks[f"{name}_{k}"] = x
            if lc["_peak_vram_reserved_gb"] is not None:
                checks[f"{name}_trainer_vram_le_{vram_lim:g}gb"] = lc["_peak_vram_reserved_gb"] <= vram_lim
            if lc["_peak_gpu_used_gb"] is not None:
                checks[f"{name}_gpu_used_le_{gpu_lim:g}gb"] = lc["_peak_gpu_used_gb"] <= gpu_lim
            report["variants"][name] = {"method": p["method"], "overrides": sub["overrides"], "seconds": time.time() - t0,
                                        "train_fingerprint": p["train_fingerprint"], **{k.lstrip("_"): x for k, x in lc.items()}}
            if v.get("evd"):
                dev_lock = C.path(base, "ext", "data", "LOCK_dev.json")
                if dev_lock.is_file() or evd_fn is not None:
                    rec = run_evd(p, policy, log, evd_fn)
                    checks["evd_complete"] = verify_evd(p, final_round(p))[0]
                    report["evd"] = rec
                else:
                    notes.append("EVD skipped: the dev set is not locked yet (X00_devset); the first T run exercises it")
                    report["evd"] = "skipped (no ext/data/LOCK_dev.json)"
        gb = exp.get("gradbank")
        if gb:
            from ext import gradbank as GB
            gout = out / "gradbank"
            shutil.rmtree(gout, ignore_errors=True)
            gexp = {"id": f"{exp_id}_gradbank", "type": "grad_bank", "states": gb.get("states"),
                    "n_prompts": int(gb.get("n_prompts", 1)), "n_samples": int(gb.get("n_samples", 2)),
                    "linearity_tol": float(gb.get("linearity_tol", 0.05)), "ext_run": cfg.get("ext_run")}
            gst = GB.run(cfg, gexp, gout, log, policy=policy, reward=reward)
            checks["gradbank_pass"] = gst["state"] == "PASS"
            counts["gradbank"], expected["gradbank"] = gst["counts"], gst["expected"]
            report["gradbank"] = {"linearity": gst.get("linearity"), "peak_rss_gb": gst.get("peak_rss_gb")}
        peaks = monitor.stop()
        report["peaks"] = peaks
        C.write_json(out / "SMOKE_REPORT.json", report)
        failed = sorted(k for k, x in checks.items() if not x)
        rec = write_ext_status(out, exp_id, typ, "PASS" if not failed else "FAIL", failed=failed, counts=counts,
                               expected=expected, started=started, mock_rm=flags["mock_rm"], limited=False, notes=notes,
                               peak_vram_gb=max([x["peak_vram_reserved_gb"] for x in report["variants"].values()
                                                 if x.get("peak_vram_reserved_gb") is not None] or [0.0]) or None,
                               peak_rss_gb=peaks["rss_gb"], checks=checks, report="SMOKE_REPORT.json",
                               minutes_estimate=exp.get("minutes_estimate"))
        return _result(rec, [out / "SMOKE_REPORT.json"], {"checks": checks})
    except BaseException as e:
        peaks = monitor.stop()
        fr = C.fail_record(e)
        interrupted = isinstance(e, (KeyboardInterrupt, T.Interrupted))
        C.write_json(out / "SMOKE_REPORT.json", dict(report, error=fr))
        write_ext_status(out, exp_id, typ, "FAIL", failed=["interrupted" if interrupted else "exception"],
                         counts=counts, expected=expected, started=started, mock_rm=flags["mock_rm"], limited=False,
                         notes=notes, peak_rss_gb=peaks["rss_gb"], checks=checks,
                         reason="interrupted" if interrupted else fr["error"], error=fr["error"],
                         traceback=fr["traceback"], retry_allowed=bool(fr["retry_allowed"] or interrupted),
                         force_required=bool(fr["force_required"] and not interrupted))
        log(f"{exp_id}: FAIL {type(e).__name__}: {e}")
        raise
    finally:
        if old_term is not None:
            signal.signal(signal.SIGTERM, old_term)
        if own_reward and reward is not None:
            reward.close()
