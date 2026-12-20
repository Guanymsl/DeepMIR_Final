"""Expr4 Phase 3 (PHASE3_SPEC_TEAMMATE.md, PHASE3_PREREG.md, MATH_CHECKS_P3.md): the pure math of the R0 / R1 / R2
arms. numpy only (torch is imported lazily where a trainer tensor is mirrored); no I/O, no global state. Used by the
trainer (ext/p3_train.py), the calibration / evaluation items (ext/p3_calib.py, ext/p3_eval.py) and the CPU tests.

Calibration (spec §5, prereg §3), on the SAME 200 Base train-prompt clips for every arm, ddof 0:
    z_k    = (r_k - mu_k) / max(std_k, 1e-6)            k in {M3, CE, PQ}
    AB_raw = (z_CE + z_PQ) / 2;   z_AB = (AB_raw - mu_AB) / max(std_AB, 1e-6)   (its own stats on the same clips)
    R0 = z_M3;   R1 = (z_M3 + z_AB) / 2;   R2 = min(z_M3, z_AB)                  (per clip, BEFORE any advantage)
    abort (no training): any nonfinite score or std < 1e-3 for M3, CE, PQ or AB_raw.
Advantage (spec §8, prereg §2): one update = P = 4 prompts x G = 4 clips,
    A[p, i] = (R[p, i] - mu_p) / max(sigma_batch, 1e-6),  sigma_batch = population std of all 16 scalar rewards
then the UNCHANGED NFT map r = clamp(0.5 + clip(A, +-5) / 10, 0, 1) (algorithms/diffusion_nft.py:26-29). With 4 x 4,
|A| <= sqrt(12) = 3.46 (MATH_CHECKS §5), so the +-5 clip never binds. A batch whose advantages are all 0 is a
zero-signal batch: skipped and logged (spec §8 "do not fabricate signal").
EMA (prereg §2): ema <- 0.99 ema + 0.01 theta after every real optimizer step, constant (no warm-up), from the initial
LoRA; never the rollout policy.
"""
from __future__ import annotations

import math

import numpy as np

FLOOR = 1e-6                      # max(std, 1e-6) in every z-score and in the advantage denominator
STD_ABORT = 1e-3                  # prereg §3 abort level on the 200 calibration clips
A_MAX = 5.0                       # NFT advantage clip (tc.advantage.clip, unchanged)
A_BOUND_4x4 = math.sqrt(12.0)     # MATH_CHECKS §5
ARMS = ("R0", "R1", "R2")
RAW_KEYS = ("m3", "ce", "pq")
COMPONENT_KEYS = ("m3", "ce", "pq", "z_m3", "z_ce", "z_pq", "ab_raw", "z_ab", "R0", "R1", "R2")
P, G, T_PER_CLIP = 4, 4, 4        # 4 prompts x 4 clips x 4 timesteps
TERMS_PER_UPDATE = P * G * T_PER_CLIP
STAGES = {"S1": 5, "S2": 25, "S3": 50}
SAVE_ROUNDS = (5, 10, 20, 25, 30, 40, 50)          # raw + EMA weights (amendment A1.1)
VAL_ROUNDS = (10, 20, 25, 30, 40, 50)              # in-chain validation (prereg §6); round 0 = Base
RAW_VAL_ROUNDS = (25, 50)                          # raw weights validated in-chain (prereg §6, A1.3)
SELECT_ROUNDS = (10, 20, 25, 30, 40, 50)           # prereg §7 candidates (EMA)
COLLAPSE = {"dclap_lt": -0.05, "dkl_gt": 0.50, "invalid_gt": 2}          # prereg §5.5
SELECT = {"dclap_ge": -0.01, "dkl_le": 0.05}                              # prereg §7
INVARIANCE_TOL = {"dA": 1e-5, "dr": 1e-6}                                 # amendment A1.5
SILENT_ROLLOUT = {"gt": 2, "streak": 3}            # > 2 of 16 silent rollout clips in 3 consecutive updates
SILENT_VAL_GT = 2                                  # > 2 of 20 silent validation clips
GQ = {"clap_lower_ge": -0.01, "fad_upper_le": 0.50, "kl_upper_le": 0.05}  # prereg §8 quality gate


# ---------------------------------------------------------------------------------------------------- calibration
def _finite(x, what: str) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64).reshape(-1)
    if a.size == 0 or not np.isfinite(a).all():
        raise FloatingPointError(f"{what}: {a.size} values, not all finite")
    return a


def pop_stats(x) -> dict:
    a = np.asarray(x, dtype=np.float64).reshape(-1)
    return {"mean": float(a.mean()), "std": float(a.std(ddof=0)), "n": int(a.size)}


def zscore(x, st: dict) -> np.ndarray:
    return (np.asarray(x, dtype=np.float64) - float(st["mean"])) / max(float(st["std"]), FLOOR)


def calibration_stats(m3, ce, pq) -> dict:
    """Frozen calibration statistics of one clip set. `problems` non-empty = prereg §3 abort (no training)."""
    raw = {"m3": np.asarray(m3, dtype=np.float64).reshape(-1), "ce": np.asarray(ce, dtype=np.float64).reshape(-1),
           "pq": np.asarray(pq, dtype=np.float64).reshape(-1)}
    n = {k: v.size for k, v in raw.items()}
    problems = []
    if len(set(n.values())) != 1 or min(n.values()) < 2:
        raise ValueError(f"calibration needs >= 2 clips with all three scores, got {n}")
    for k, v in raw.items():
        if not np.isfinite(v).all():
            problems.append(f"{k}: {int((~np.isfinite(v)).sum())} nonfinite scores")
    stats = {k: pop_stats(v) for k, v in raw.items()}
    if not problems:
        ab_raw = (zscore(raw["ce"], stats["ce"]) + zscore(raw["pq"], stats["pq"])) / 2.0
        stats["ab_raw"] = pop_stats(ab_raw)
        for k in ("m3", "ce", "pq", "ab_raw"):
            if not stats[k]["std"] >= STD_ABORT:
                problems.append(f"{k}: std {stats[k]['std']:.3g} < {STD_ABORT}")
        corr = np.corrcoef(np.stack([raw["m3"], raw["ce"], raw["pq"], ab_raw]))
        stats["pearson"] = {"m3_ce": float(corr[0, 1]), "m3_pq": float(corr[0, 2]), "ce_pq": float(corr[1, 2]),
                            "m3_ab": float(corr[0, 3])}
    return {"n": int(n["m3"]), "ddof": 0, "floor": FLOOR, "std_abort": STD_ABORT, "stats": stats,
            "problems": problems}


def components(m3, ce, pq, stats: dict) -> dict:
    """Per-clip raw scores -> every calibrated component and the three arm rewards (aggregation BEFORE advantages)."""
    m3, ce, pq = (_finite(x, k) for x, k in ((m3, "m3"), (ce, "ce"), (pq, "pq")))
    if not (m3.size == ce.size == pq.size):
        raise ValueError("one M3, CE and PQ score per clip")
    z_m3, z_ce, z_pq = zscore(m3, stats["m3"]), zscore(ce, stats["ce"]), zscore(pq, stats["pq"])
    ab_raw = (z_ce + z_pq) / 2.0
    z_ab = zscore(ab_raw, stats["ab_raw"])
    return {"m3": m3, "ce": ce, "pq": pq, "z_m3": z_m3, "z_ce": z_ce, "z_pq": z_pq, "ab_raw": ab_raw, "z_ab": z_ab,
            "R0": z_m3.copy(), "R1": (z_m3 + z_ab) / 2.0, "R2": np.minimum(z_m3, z_ab)}


def arm_reward(arm: str, comps: dict) -> np.ndarray:
    if arm not in ARMS:
        raise ValueError(f"arm must be one of {ARMS}, got {arm!r}")
    return np.asarray(comps[arm], dtype=np.float64)


# ---------------------------------------------------------------------------------------------------- advantages
def batch_advantages(R2d, floor: float = FLOOR, clip: float = A_MAX) -> tuple[np.ndarray, float, bool]:
    """(A [P, G] float64, sigma_batch, zero_signal) through the trainer's own estimators.batch_std (mode raw = the
    population std of all P x G rewards, max-floor denominator)."""
    from ext import estimators as E
    A, sigma = E.batch_std(R2d, mode="raw", clip=clip, floor=floor)
    return A, sigma, bool(not np.any(A != 0))


def nft_r(adv, clip: float = A_MAX):
    """float32 torch mirror of algorithms.diffusion_nft.nft_weights (tests assert equality with the original)."""
    import torch
    a = torch.as_tensor(np.asarray(adv, dtype=np.float64).reshape(-1), dtype=torch.float32)
    return (0.5 + a / (2 * clip)).clamp(0, 1)


def advantage_stats(A) -> dict:
    a = np.asarray(A, dtype=np.float64).reshape(-1)
    return {"adv_std": float(a.std(ddof=0)), "adv_e_a2": float(np.mean(a ** 2)), "adv_max_abs": float(np.abs(a).max()),
            "adv_clip_binds": bool(np.abs(a).max() > A_MAX), "adv_bound_ok": bool(np.abs(a).max() <= A_BOUND_4x4 + 1e-9)}


def r0_invariance(m3_2d, stats: dict, clip: float = A_MAX) -> dict:
    """Amendment A1.5: advantages and NFT weights of one update from raw M3 and from z_M3, through the trainer path
    (float64 batch_std -> float32 tensor -> nft map). PASS iff max|dA| <= 1e-5 and max|dr| <= 1e-6. When either
    denominator sits on the 1e-6 floor (a zero-signal batch, MATH_CHECKS §2) the two are not comparable and the
    check is `applicable: False` (the update is skipped anyway)."""
    import torch
    m = np.asarray(m3_2d, dtype=np.float64)
    z = zscore(m, stats["m3"])
    A_raw, s_raw, _ = batch_advantages(m, clip=clip)
    A_z, s_z, _ = batch_advantages(z, clip=clip)
    applicable = bool(s_raw >= FLOOR and s_z >= FLOOR)
    ta = torch.as_tensor(A_raw.reshape(-1), dtype=torch.float32)
    tz = torch.as_tensor(A_z.reshape(-1), dtype=torch.float32)
    dA = float((ta - tz).abs().max())
    dr = float((nft_r(ta.numpy(), clip) - nft_r(tz.numpy(), clip)).abs().max())
    ok = (dA <= INVARIANCE_TOL["dA"] and dr <= INVARIANCE_TOL["dr"]) if applicable else True
    return {"inv_max_abs_dA": dA, "inv_max_abs_dr": dr, "inv_sigma_raw": s_raw, "inv_sigma_z": s_z,
            "inv_applicable": applicable, "inv_pass": bool(ok)}


# ---------------------------------------------------------------------------------------------------- EMA / geometry
def ema_update(ema: dict, theta: dict, decay: float) -> None:
    """ema <- decay ema + (1 - decay) theta, in place (fp32)."""
    for k in ema:
        ema[k].mul_(decay).add_(theta[k].to(ema[k].dtype), alpha=1.0 - decay)


def l2_diff(a: dict, b: dict) -> float:
    """||a - b||_2 over the shared keys: float32 differences, float64 norm (num_refdev_unified.lora_geometry form)."""
    keys = sorted(a)
    if sorted(b) != keys:
        raise ValueError("states have different keys")
    tot = 0.0
    for k in keys:
        d = a[k].detach().float().cpu() - b[k].detach().float().cpu()
        tot += float(d.double().square().sum())
    return math.sqrt(tot)


def lora_pairs(state: dict) -> list[tuple[str, str]]:
    out = []
    for n in sorted(state):
        if "lora_A" in n:
            b = n.replace("lora_A", "lora_B")
            if b not in state:
                raise ValueError(f"no lora_B for {n}")
            out.append((n, b))
    if not out:
        raise ValueError("no LoRA A / B pairs")
    return out


def delta_w_fro(state: dict, scale: float) -> dict:
    """Effective weight change sum over modules ||scale * B @ A||_F (float64) and the module count."""
    tot = 0.0
    pairs = lora_pairs(state)
    for a, b in pairs:
        tot += float((float(scale) * (state[b].detach().double().cpu() @ state[a].detach().double().cpu())).norm())
    return {"delta_w_fro": tot, "modules": len(pairs)}


# ---------------------------------------------------------------------------------------------------- stop rules
def collapse_reasons(dclap_mean, dkl_mean, n_invalid: int, n_clips: int) -> list[str]:
    """prereg §5.5 on one validated weight set (paired vs Base). FAD is never a stop rule."""
    out = []
    if dclap_mean is not None and math.isfinite(dclap_mean) and dclap_mean < COLLAPSE["dclap_lt"]:
        out.append(f"mean dCLAP {dclap_mean:.4f} < {COLLAPSE['dclap_lt']}")
    if dkl_mean is not None and math.isfinite(dkl_mean) and dkl_mean > COLLAPSE["dkl_gt"]:
        out.append(f"mean dKL-PaSST {dkl_mean:.4f} > +{COLLAPSE['dkl_gt']}")
    if n_invalid > COLLAPSE["invalid_gt"]:
        out.append(f"{n_invalid} of {n_clips} validation clips invalid (> {COLLAPSE['invalid_gt']})")
    return out


def bookkeeping_problems(n_prompts: int, n_distinct: int, n_rollouts: int, n_terms: int, opt_steps: int,
                         ema_updates: int, skipped: bool) -> list[str]:
    """prereg §5.4 per update. A logged zero-signal skip has 0 terms / steps / EMA updates and is not a mismatch."""
    out = []
    if n_prompts != P or n_distinct != P:
        out.append(f"{n_prompts} prompts ({n_distinct} distinct), expected {P} distinct")
    if n_rollouts != P * G:
        out.append(f"{n_rollouts} rollouts, expected {P * G}")
    want = (0, 0, 0) if skipped else (TERMS_PER_UPDATE, 1, 1)
    if (n_terms, opt_steps, ema_updates) != want:
        out.append(f"terms / optimizer steps / EMA updates {(n_terms, opt_steps, ema_updates)}, expected {want}")
    return out


# ---------------------------------------------------------------------------------------------------- §7 selection
def select_checkpoint(val: dict) -> dict:
    """prereg §7: val {round: {"dclap", "dkl", "score"}} of EMA checkpoints (score = mean (z_M3 + z_AB) / 2).
    Candidates: rounds in SELECT_ROUNDS with dCLAP >= -0.01 and dKL <= +0.05 (point estimates vs Base). Highest score,
    ties -> earlier round; none -> NA."""
    cands = []
    for r in sorted(int(x) for x in val):
        v = val[r] if r in val else val[str(r)]
        if r not in SELECT_ROUNDS:
            continue
        ok = all(v.get(k) is not None and math.isfinite(float(v[k])) for k in ("dclap", "dkl", "score")) and \
            float(v["dclap"]) >= SELECT["dclap_ge"] and float(v["dkl"]) <= SELECT["dkl_le"]
        if ok:
            cands.append((r, float(v["score"])))
    if not cands:
        return {"round": None, "label": "NA", "candidates": []}
    best = max(s for _, s in cands)
    r = min(r for r, s in cands if s == best)
    return {"round": r, "label": f"EMA u{r}", "candidates": [c[0] for c in cands], "score": best}


# ---------------------------------------------------------------------------------------------------- bootstrap
def paired_bootstrap(deltas, n_boot: int = 4000, seed: int = 42) -> dict:
    """Mean of prompt-paired deltas with a percentile 95 % CI (numpy default_rng(seed), prompts resampled)."""
    d = np.asarray([x for x in deltas if x is not None and math.isfinite(float(x))], dtype=np.float64)
    if d.size == 0:
        return {"mean": None, "ci95": None, "n": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, d.size, size=(int(n_boot), d.size))
    bs = d[idx].mean(axis=1)
    return {"mean": float(d.mean()), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
            "n": int(d.size)}


def gq_gate(clap_ci, fad_ci, kl_ci) -> dict:
    """prereg §8 GQ label from paired-delta CIs vs Base ([lower, upper] each; fad / kl lower is better): non-inferior =
    CLAP lower >= -.01, FAD upper <= +.50, KL upper <= +.05; improvement = CLAP lower > 0, FAD upper < 0 or KL upper < 0;
    PASS = both, NONINF = non-inferior without improvement, FAIL otherwise."""
    if not (clap_ci and fad_ci and kl_ci):
        return {"gq": "NA"}
    ok = clap_ci[0] >= GQ["clap_lower_ge"] and fad_ci[1] <= GQ["fad_upper_le"] and kl_ci[1] <= GQ["kl_upper_le"]
    improved = clap_ci[0] > 0 or fad_ci[1] < 0 or kl_ci[1] < 0
    label = ("PASS" if improved else "NONINF") if ok else "FAIL"     # Phase 2 table convention
    return {"gq": label, "noninferior": bool(ok), "improvement": bool(improved)}


# ---------------------------------------------------------------------------------------------------- A1.6 labels
def near_base(dm3: dict, dab: dict) -> bool:
    """A1.6: |dM3| < 0.05 with a CI containing 0, and the dAB_z CI containing 0."""
    def has0(ci):
        return ci is not None and ci[0] <= 0 <= ci[1]
    return bool(dm3.get("mean") is not None and abs(dm3["mean"]) < 0.05 and has0(dm3.get("ci95")) and
                has0(dab.get("ci95")))


def diagnose(raw_near: bool, ema_near: bool, ema_raw_dw_ratio, drift30: float, drift50: float, cos40: float,
             cos50: float, ratio40: float, ratio50: float, m3_raw_u25: float, m3_raw_u50: float) -> dict:
    """A1.6 labels of one arm (DESCRIPTIVE; D-ENS needs the other arms and is assessed in the report)."""
    growth = (drift50 - drift30) / drift30 if drift30 and drift30 > 0 else float("nan")
    labels = {
        "D-EMA": bool(not raw_near and ema_near and ema_raw_dw_ratio is not None and ema_raw_dw_ratio <= 0.40),
        "D-REF": bool(growth < 0.10 and cos40 <= -0.5 and cos50 <= -0.5 and ratio40 >= 0.5 and ratio50 >= 0.5),
        "D-STEP": bool(growth >= 0.25 and cos40 > -0.5 and cos50 > -0.5 and m3_raw_u50 > m3_raw_u25)}
    return {"labels": labels, "drift_growth_30_50": growth, "any": any(labels.values())}
