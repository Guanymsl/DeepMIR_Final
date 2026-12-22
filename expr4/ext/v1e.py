"""Wave 27b V1E (phase3/docs/V1E_PREREG.md): ACE-Step v1 DiffusionNFT, the v1 NFT formal recipe unchanged, with the
Phase 3 Mean Ensemble training reward R1 = (z_M3 + z_AB) / 2 (ext/p3_math.components) instead of M3.

Item types (run_ext.HANDLERS):
  v1e_calibration (V1E_CAL)  ext/p3_calib.run_calibration on the ACE-Step v1 Base (initial LoRA, B = 0) instead of the
      1.5 Base: one clip per TRAIN prompt (the first n of common.train_sequence), seed seed_for("expr4_p3_cal",
      sample_id), CFG 1, 50 steps, 10 s, scored by P3Scorer.raw (M3 + official Audiobox); population mean / std
      (ddof 0) of M3, CE, PQ and AB_raw. The YAML sets top-level `backend: acestep_v1` (run_ext.BACKEND_TYPES) and
      `split: train` (any other split is refused); the prompt ids must be disjoint from the VAL and TEST ids (only the
      id columns of val.csv / test.csv are read; no VAL / TEST audio exists or is generated here).
  v1e_train (V1E_smoke, V1E_nft_mean_s4X)  resolves `reward: {calibration: ext/V1E_CAL/calibration.json}` (IO:
      STATUS PASS, file sha256 == the STATUS output record, no problems, split train, ids == the first n train ids,
      not a mock / limited calibration unless this run is one) into the train_variant override `reward`
      (reward_settings: kind, path, sha256, split, n, ids sha256, the four mean / std pairs; covered by the train
      fingerprint), builds MeanEnsembleReward and runs ext.train_variant.run (a `variants` YAML = the smoke).

Training rewards: MeanEnsembleReward.train_scores (ExtTrainer.run_round, single-prompt path) -> R1 per clip; the
advantage is the formal group-std one on R1. Validation and EVD call .score() = M3, exactly as v1 NFT formal.

Wave 28 (phase3/docs/SFT_PREREG.md, F1 / F2 "MEANO"): the same v1e_train handler on the ACE-Step 1.5 train section
(1.5 original NFT recipe unchanged, only the reward replaced): `reward: {calibration: ext/P3_CAL/calibration.json}` with
no backend (1.5 Base; P3_CAL is frozen by its sha256 P3_CAL_SHA256 below) or, with the top-level `generator:
acestep_v15_sft`, `reward: {calibration: ext/SFT_CAL/calibration.json}` (the frozen SFT normalisation, ext/sft.py
frozen_calibration). The calibration must belong to the generator the run trains (refused otherwise).
"""
from __future__ import annotations

import copy
import hashlib
import math
import re

import numpy as np

import common as C
from ext import p3_math as M

REWARD_KIND = "p3_mean_ensemble_R1"
CAL_ITEM = "V1E_CAL"
CAL_PATH = f"ext/{CAL_ITEM}/calibration.json"
CAL_N = 200                                              # V1E_PREREG §3: the first 200 train prompts
SETTINGS_KEYS = ("kind", "calibration", "calibration_sha256", "split", "n", "ids_sha256", "stats")
STAT_KEYS = ("m3", "ce", "pq", "ab_raw")
WITH_REWARD = ("reward", "backend", "seed", "rounds")     # train_variant overrides allowed beside `reward`
CLIP_LOG = ("m3", "ce", "pq", "z_m3", "z_ab", "R1")
LOG_FIELDS = [f"v1e_{k}" for k in CLIP_LOG] + ["v1e_m3_mean", "v1e_ce_mean", "v1e_pq_mean", "v1e_R1_mean"]
CAL_KEYS = {"id", "type", "question", "backend", "split", "n_prompts", "batch", "minutes_estimate", "controller",
            "expected", "notes"}
TRAIN_KEYS = {"id", "type", "method", "question", "overrides", "reward", "expected", "variants", "limits",
              "minutes_estimate", "controller", "notes", "generator"}
# wave 28 (SFT_PREREG F1): the 1.5 Base Phase 3 calibration, frozen by its sha256 (STATUS PASS 2026-12-21, RTX 5070 Ti)
P3_CAL_ITEM = "P3_CAL"
P3_CAL_PATH = f"ext/{P3_CAL_ITEM}/calibration.json"
P3_CAL_SHA256 = "bcd1391c43ea5b11a718a621d38c8c123f9e105704011c317076cff0f08d69f4"
_HEX64 = re.compile(r"[0-9a-f]{64}")


def ids_sha256(ids) -> str:
    return hashlib.sha256("\n".join(str(i) for i in ids).encode("utf-8")).hexdigest()


def effective_weights(stats: dict) -> dict:
    """R1 = w_m3 m3 + w_ce ce + w_pq pq + const (V1E_PREREG §2): the relative weights the calibration implies."""
    s = {k: max(float(stats[k]["std"]), M.FLOOR) for k in STAT_KEYS}
    return {"m3": 1.0 / (2.0 * s["m3"]), "ce": 1.0 / (4.0 * s["ab_raw"] * s["ce"]),
            "pq": 1.0 / (4.0 * s["ab_raw"] * s["pq"])}


# ---------------------------------------------------------------------------------------------------- settings (pure)
def reward_settings(v) -> dict:
    """Validate a fully resolved `reward` override (pure; train_variant.apply_overrides calls it). Returns a normalised
    copy (floats, the four stat pairs only)."""
    if not isinstance(v, dict) or set(v) != set(SETTINGS_KEYS):
        raise ValueError(f"override reward must have exactly the keys {list(SETTINGS_KEYS)} (resolved by the v1e_train "
                         f"handler from {CAL_PATH}); got {sorted(v) if isinstance(v, dict) else type(v).__name__}")
    if v["kind"] != REWARD_KIND:
        raise ValueError(f"reward kind {v['kind']!r} unknown (only {REWARD_KIND})")
    if v["split"] != "train":
        raise ValueError(f"reward calibration split {v['split']!r}: only train (V1E_PREREG §3; TEST is never used)")
    if type(v["n"]) is not int or v["n"] < 2:
        raise ValueError(f"reward calibration n must be an integer >= 2, got {v['n']!r}")
    for k in ("calibration_sha256", "ids_sha256"):
        if not (isinstance(v[k], str) and _HEX64.fullmatch(v[k])):
            raise ValueError(f"reward {k} must be a lower-case sha256 hex string")
    cal = v["calibration"]
    if not (isinstance(cal, str) and re.fullmatch(r"ext/[A-Za-z0-9_]+/calibration\.json", cal)):
        raise ValueError(f"reward calibration must be a root-relative ext/<ID>/calibration.json path, got {cal!r}")
    st = v["stats"]
    if not isinstance(st, dict):
        raise ValueError("reward stats must be a mapping")
    out = {}
    for k in STAT_KEYS:
        e = st.get(k)
        if not isinstance(e, dict) or set(e) != {"mean", "std"}:
            raise ValueError(f"reward stats.{k} must be exactly {{mean, std}}")
        mu, sd = e["mean"], e["std"]
        if not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in (mu, sd)):
            raise ValueError(f"reward stats.{k} must be finite numbers")
        if not sd >= M.STD_ABORT:
            raise ValueError(f"reward stats.{k}.std {sd} < {M.STD_ABORT} (prereg abort level)")
        out[k] = {"mean": float(mu), "std": float(sd)}
    extra = sorted(set(st) - set(STAT_KEYS))
    if extra:
        raise ValueError(f"reward stats has unknown keys {extra}")
    return {"kind": REWARD_KIND, "calibration": cal, "calibration_sha256": v["calibration_sha256"], "split": "train",
            "n": int(v["n"]), "ids_sha256": v["ids_sha256"], "stats": out}


# ---------------------------------------------------------------------------------------------------- the reward
class MeanEnsembleReward:
    """Training reward of V1E: train_scores() -> R1 per clip (+ the raw components for the log); score() -> M3 (the
    formal interface: validation and EVD stay on M3, as in v1 NFT formal)."""

    def __init__(self, scorer, settings: dict):
        self.scorer = scorer
        self.settings = reward_settings(settings)
        self.label = getattr(scorer, "label", None)

    def train_scores(self, waves, sample_rate: int, texts: list[str]) -> tuple[np.ndarray, dict]:
        r = self.scorer.raw(waves, sample_rate, list(texts))
        c = M.components(r["m3"], r["ce"], r["pq"], self.settings["stats"])
        R1 = np.asarray(c["R1"], dtype=np.float64)
        if not np.isfinite(R1).all():
            raise FloatingPointError("non-finite R1")
        log = {f"v1e_{k}": [float(x) for x in c[k]] for k in CLIP_LOG}
        log.update({f"v1e_{k}_mean": float(np.mean(c[k])) for k in ("m3", "ce", "pq", "R1")})
        return R1, log

    def score(self, waves, sample_rate: int, prompts: list[str]) -> np.ndarray:
        return self.scorer.score(waves, sample_rate, prompts)

    def info(self) -> dict:
        return {"name": "v1e_mean_ensemble", "kind": REWARD_KIND, "label": self.label,
                "calibration": self.settings["calibration"], "calibration_sha256": self.settings["calibration_sha256"],
                "effective_weights": effective_weights(self.settings["stats"]),
                "scorer": self.scorer.info() if hasattr(self.scorer, "info") else None}

    def close(self):
        if hasattr(self.scorer, "close"):
            self.scorer.close()


def check_reward_object(reward, rw: dict) -> None:
    """ExtTrainer: the reward object must carry exactly the run's resolved settings (no silent mismatch)."""
    if getattr(reward, "settings", None) != rw:
        raise ValueError("the reward object's calibration settings differ from train.ext.reward")


# ---------------------------------------------------------------------------------------------------- resolution (IO)
def train_ids(base: dict, n: int) -> list[str]:
    rows = C.train_sequence(C.load_split(base, "train"))[:n]
    if len(rows) != n or len({r["sample_id"] for r in rows}) != n:
        raise RuntimeError(f"{len(rows)} train prompts, expected {n} distinct")
    return [r["sample_id"] for r in rows]


def held_out_ids(base: dict) -> set:
    """VAL and TEST prompt ids (id column only)."""
    return {r["sample_id"] for s in ("val", "test") for r in C.load_split(base, s)}


def calibration_for(cfg: dict, generator=None) -> str:
    """The one calibration a run of this train section / generator may use: v1 -> V1E_CAL, 1.5 SFT -> SFT_CAL,
    1.5 Base -> P3_CAL (wave 28; V1E_PREREG §3, SFT_PREREG §3)."""
    from algorithms import v1_config as V1
    from ext import sft as SFT
    if generator is not None or SFT.is_sft(cfg):
        if generator != SFT.GENERATOR or not SFT.is_sft(cfg):
            raise ValueError(f"generator {generator!r} and the resolved train section disagree")
        return SFT.CAL_PATH
    return CAL_PATH if V1.is_v1(cfg) else P3_CAL_PATH


def resolve_reward(cfg: dict, spec, flags: dict, *, backend="acestep_v1", generator=None) -> tuple[dict, dict]:
    """reward: {calibration: <the generator's calibration>} -> (settings for the override, loaded calibration).
    backend acestep_v1 (the default, as in wave 27b) -> ext/V1E_CAL (V1E_PREREG §3); wave 28: backend None = the 1.5
    train section: the 1.5 Base -> ext/P3_CAL (pinned sha256), the 1.5 SFT generator -> ext/SFT_CAL (ext/sft.py
    frozen_calibration)."""
    from ext import p3_reward as PR
    from ext import train_variant as TV
    base = TV.formal_base(cfg)
    if backend == "acestep_v1":
        want = CAL_PATH
    elif backend is None:
        want = calibration_for(base, generator)
    else:
        raise ValueError(f"backend {backend!r} unknown")
    if not isinstance(spec, dict) or set(spec) != {"calibration"} or spec["calibration"] != want:
        raise ValueError(f"reward must be {{calibration: {want}}} for this generator (V1E_PREREG §3 / SFT_PREREG §3), "
                         f"got {spec!r}")
    rel = spec["calibration"]
    if rel != CAL_PATH:
        return _resolve_15(base, rel, flags)
    st = C.read_json(C.path(base, "ext", CAL_ITEM, "STATUS.json"), {}) or {}
    if st.get("state") != "PASS":
        raise RuntimeError(f"ext/{CAL_ITEM} is not PASS (V1E training needs the V1E calibration)")
    real = not flags["mock_rm"]
    if real and (bool(st.get("mock_rm")) or bool(st.get("limited"))):
        raise RuntimeError(f"ext/{CAL_ITEM} is a mock / limited plumbing run: not a calibration for a real run")
    p = C.path(base, *rel.split("/"))
    want = (st.get("outputs") or {}).get(rel)
    if not want:
        raise RuntimeError(f"ext/{CAL_ITEM}/STATUS.json does not record {rel}")
    cal = PR.load_calibration(p, want)                   # sha256 == the STATUS record; refuses problems
    if cal.get("split") != "train" or cal.get("backend") != "acestep_v1" or cal.get("item") != CAL_ITEM:
        raise RuntimeError(f"{rel}: not a v1 TRAIN-split calibration of {CAL_ITEM}")
    n = int(cal.get("n") or 0)
    if real and n != CAL_N:
        raise RuntimeError(f"{rel}: n = {n}, the pre-registered calibration has {CAL_N} train prompts")
    ids = list(cal.get("ids") or [])
    if ids != train_ids(base, n) or len(ids) != n:
        raise RuntimeError(f"{rel}: its ids are not the first {n} train prompts")
    if set(ids) & held_out_ids(base):
        raise RuntimeError(f"{rel}: calibration ids overlap VAL / TEST")
    if real and (bool(cal.get("mock_rm")) or bool(cal.get("limited"))):
        raise RuntimeError(f"{rel}: mock / limited calibration in a real run")
    settings = reward_settings({"kind": REWARD_KIND, "calibration": rel, "calibration_sha256": cal["_sha256"],
                                "split": "train", "n": n, "ids_sha256": ids_sha256(ids),
                                "stats": {k: {"mean": cal["stats"][k]["mean"], "std": cal["stats"][k]["std"]}
                                          for k in STAT_KEYS}})
    return settings, cal


def _resolve_15(base: dict, rel: str, flags: dict) -> tuple[dict, dict]:
    """Wave 28: the frozen 1.5 calibrations (P3_CAL by its pinned sha256, SFT_CAL by ext/sft.frozen_calibration)."""
    from ext import p3_reward as PR
    from ext import sft as SFT
    real = not flags["mock_rm"]
    if rel == SFT.CAL_PATH:
        cal = SFT.frozen_calibration(base, mock=not real)
    elif rel == P3_CAL_PATH:
        st = C.read_json(C.path(base, "ext", P3_CAL_ITEM, "STATUS.json"), {}) or {}
        if st.get("state") != "PASS" or (st.get("outputs") or {}).get(rel) != P3_CAL_SHA256:
            raise RuntimeError(f"ext/{P3_CAL_ITEM} is not PASS with {rel} = the frozen sha256 {P3_CAL_SHA256[:12]}")
        cal = PR.load_calibration(C.path(base, *rel.split("/")), P3_CAL_SHA256)
        if cal.get("split") != "train":
            raise RuntimeError(f"{rel}: not a TRAIN-split calibration")
        if real and (bool(cal.get("mock_rm")) or bool(cal.get("limited"))):
            raise RuntimeError(f"{rel}: mock / limited calibration in a real run")
    else:
        raise ValueError(f"calibration {rel!r} unknown")
    n = int(cal.get("n") or 0)
    if real and n != CAL_N:
        raise RuntimeError(f"{rel}: n = {n}, the pre-registered calibration has {CAL_N} train prompts")
    ids = list(cal.get("ids") or [])
    if ids != train_ids(base, n) or len(ids) != n:
        raise RuntimeError(f"{rel}: its ids are not the first {n} train prompts")
    if set(ids) & held_out_ids(base):
        raise RuntimeError(f"{rel}: calibration ids overlap VAL / TEST")
    settings = reward_settings({"kind": REWARD_KIND, "calibration": rel, "calibration_sha256": cal["_sha256"],
                                "split": "train", "n": n, "ids_sha256": ids_sha256(ids),
                                "stats": {k: {"mean": cal["stats"][k]["mean"], "std": cal["stats"][k]["std"]}
                                          for k in STAT_KEYS}})
    return settings, cal


def _run_backend(exp: dict):
    """The (single) backend of a v1e_train YAML: acestep_v1 or None (wave 28: the 1.5 train section); variants agree."""
    rows = list(exp.get("variants") or []) or [exp]
    got = {(v.get("overrides") or {}).get("backend") for v in rows}
    if len(got) != 1 or not got <= {None, "acestep_v1"} or any(v.get("method") != "diffusion_nft" for v in rows):
        raise ValueError(f"{exp.get('id')}: every V1E / MEANO variant is diffusion_nft with one backend (acestep_v1 or "
                         f"none), got {sorted(map(str, got))}")
    return got.pop()


def with_reward(exp: dict, settings: dict) -> dict:
    """The train_variant experiment of a v1e_train YAML: `reward` moved into overrides (every variant for a smoke).
    Wave 28: no backend = the 1.5 train section (F1 / F2); the top-level generator stays for run_ext."""
    _run_backend(exp)
    sub = {k: copy.deepcopy(v) for k, v in exp.items() if k != "reward"}
    if sub.get("variants"):
        for v in sub["variants"]:
            v["overrides"] = dict(v.get("overrides") or {}, reward=settings)
    else:
        sub["overrides"] = dict(sub.get("overrides") or {}, reward=settings)
    return sub


# ---------------------------------------------------------------------------------------------------- handlers
def run_calibration(cfg: dict, exp: dict, out, log=None, *, policy=None, scorer=None) -> dict:
    from algorithms import v1_config as V1
    from ext import p3_calib as PC
    from ext import p3_eval as PE
    from ext import train_variant as TV
    bad = sorted(set(exp) - CAL_KEYS)
    if bad:
        raise ValueError(f"{exp.get('id')}: unknown keys {bad}")
    if exp.get("backend") != "acestep_v1" or exp.get("split") != "train":
        raise ValueError(f"{exp.get('id')}: the V1E calibration needs backend acestep_v1 and split train (V1E_PREREG §3)")
    base = PE._reset_cfg(TV.formal_base(cfg))
    if not V1.is_v1(base):
        raise RuntimeError("v1e_calibration: the resolved train section is not ACE-Step v1 (run_ext backend)")
    n = int(exp.get("n_prompts", 200))
    lp = TV.run_flags(cfg, exp)["limit_prompts"]
    ids = train_ids(base, min(n, int(lp)) if lp is not None else n)
    overlap = sorted(set(ids) & held_out_ids(base))
    if overlap:
        raise RuntimeError(f"calibration train ids overlap VAL / TEST: {overlap[:5]}")
    if policy is None:
        from algorithms.policy_v1 import build_policy_v1
        policy = build_policy_v1(base)
    sub = {k: v for k, v in exp.items() if k not in ("backend", "split")}
    extra = {"what": "V1E reward calibration (V1E_PREREG.md §3): ACE-Step v1 Base clips of the TRAIN prompts",
             "backend": "acestep_v1", "item": str(exp.get("id")), "ids_sha256": ids_sha256(ids),
             "held_out_disjoint": True}
    res = PC.run_calibration(cfg, sub, out, log, policy=policy, scorer=scorer, base=base, record_extra=extra)
    st = (res.get("extra") or {}).get("stats") or {}
    if all(k in st for k in STAT_KEYS) and not res.get("failed"):
        res["extra"]["effective_weights"] = effective_weights(st)
    return res


def run_train(cfg: dict, exp: dict, out, log=None, *, policy=None, reward=None, evd_fn=None) -> dict:
    from ext import p3_reward as PR
    from ext import train_variant as TV
    bad = sorted(set(exp) - TRAIN_KEYS)
    if bad:
        raise ValueError(f"{exp.get('id')}: unknown keys {bad}")
    flags = TV.run_flags(cfg, exp)
    settings, cal = resolve_reward(cfg, exp.get("reward"), flags, backend=_run_backend(exp),
                                   generator=exp.get("generator"))
    sub = with_reward(exp, settings)
    sub.pop("generator", None)                           # applied by run_ext.resolve (cfg.train.acestep) already
    own = reward is None
    if own:
        reward = MeanEnsembleReward(PR.build_scorer(TV.formal_base(cfg), cal, mock=flags["mock_rm"]), settings)
    try:
        return TV.run(cfg, sub, out, log, policy=policy, reward=reward, evd_fn=evd_fn)
    finally:
        if own:
            reward.close()
