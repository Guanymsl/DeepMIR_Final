"""Rubric-aligned DiffusionNFT options as their own experiment types (ext/docs/PHASE2X_RUBRIC_PREREG.md,
ext/docs/PHASE2X_RUBRIC_IMPL.md). Port of the teammate's commit 9954a3b onto the Phase 3 tree with
the review fixes F1-F6 of notes/expr4_phase2_reviews/RUBRIC_BRANCH_REVIEW_9954a3b.md.

ext/train_variant.py and algorithms/policy.py are NOT modified: every existing experiment resolves and runs exactly as
before, and its trainer code record (checkpoint resume, B3 code-map checks) is unchanged. These types reuse the
train_variant machinery (apply_overrides, ExtTrainer, verification) and add:

type rubric_variant  (diffusion_nft only; `variants` / XS-style multi-variant smoke refused)
  overrides: every train_variant key, plus (each optional; a value equal to the formal one is dropped)
    acestep.steps: K           sampler / training grid steps (int >= 1; train_timesteps_per_sample <= K re-checked)
    acestep.shift: s           flow shift of the grid, t -> s t / (1 + (s - 1) t) (finite > 0)
    lora.r: r, lora.alpha: a   LoRA rank / alpha (integers >= 1; review E9: GuidedPolicy applies int(alpha))
    lora.init: kaiming|gaussian  gaussian = A ~ N(0, (1/r)^2), B = 0 (algorithms/policy_rubric.gaussian_lora_init)
    precision: bf16|fp32       decoder precision (bf16 = the formal bf16_autocast). fp32 is implemented (F1 fixed) but
                               NOT verified on the real model (review E2); no scheduled item uses it
    nft.beta: b                DiffusionNFT beta (finite > 0; formal 1.0)
    weight_decay: w            AdamW weight decay (finite >= 0; formal 0.01)
  F2: the policy is built from the variant's own resolved config (RubricPolicy); a caller's policy that does not
      match it (steps / shift grid, LoRA r / alpha / targets / live ranks, decoder precision) is refused before any
      update (rubric_policy_problems -> NonRetryableError). Gaussian init is re-drawn on the fp32 masters by
      rubric_reset_policy, so the build-time init never leaks into a run.
  F4: `backend` (ACE-Step v1) is refused by this type.
  Round 0: with any Rubric key set the run generates its own round-0 validation at its own sampler (zero-effect check
      of the initial LoRA first; COMPLETE.json labelled rubric_variant, never acestep_v1). Without one, the formal
      shared round 0 is reused read-only exactly as train_variant does.
  Evaluation (F6 and the 26f review finding: train_variant validates ema.use_for_eval but never reads it):
      with `ema` set, validation (val/) and the D100 EVD (evd/) use the EMA weights when use_for_eval is true and the
      raw weights otherwise; the other weights are ALSO evaluated (val_raw/ + evd_raw/, or val_ema/ + evd_ema/), so
      every EMA arm reports raw and EMA. Round 0: EMA = raw = initial LoRA (val/round_000 only). The EVD runs at the
      variant's own steps (and the policy's shift), not at the formal 50 (review E10: compare with a Base EVD at the
      same sampler on the same card, type rubric_base_evd).
  Optional YAML keys: evd_prompts: N (smoke only: EVD on the first N D100 prompts, reported as such); limits:
      {trainer_vram_reserved_gb, gpu_used_gb} (peak checks from run/resources.csv).

type rubric_base_evd
  The Base model (initial LoRA, B = 0) on D100 x k0, CFG 1, at overrides {acestep.steps, acestep.shift} (only these
  two keys), with the policy built for that sampler (the gen_eval type cannot change the shift). Writes evd/
  (per_clip.csv, set_metrics.json, EVD_COMPLETE.json). gpu_contains: optional card check.
"""
from __future__ import annotations

import copy
import hashlib
import math
import shutil
import signal
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

import common as C
import train as T
from ext import train_variant as TV

HERE = Path(__file__).resolve().parent
RUBRIC_CODE = (HERE / "rubric_variant.py", HERE.parent / "algorithms" / "policy_rubric.py")
RUBRIC_KEYS = ("acestep.steps", "acestep.shift", "lora.r", "lora.alpha", "lora.init", "precision", "nft.beta",
               "weight_decay")
BASE_EVD_KEYS = ("acestep.steps", "acestep.shift")
INIT_MODES = ("kaiming", "gaussian")                    # = algorithms/policy_rubric.INIT_MODES (tested)
PRECISION_ALIASES = {"bf16": "bf16_autocast", "bf16_autocast": "bf16_autocast", "fp32": "fp32"}
EXP_KEYS = {"id", "type", "method", "question", "overrides", "expected", "minutes_estimate", "controller", "label",
            "evd_prompts", "limits", "ext_run", "notes"}


# ---------------------------------------------------------------------------------------------------- overrides
def _number(v, name: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
        raise ValueError(f"{name} must be a finite number, got {v!r}")
    return float(v)


def _integer(v, name: str, lo: int = 1) -> int:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or float(v) != int(v) or int(v) < lo:
        raise ValueError(f"{name} must be an integer >= {lo}, got {v!r}")
    return int(v)


def apply_rubric_overrides(cfg: dict, method: str, overrides: dict | None, n_train: int | None = None) -> dict:
    """TV.apply_overrides for the train_variant keys, then the Rubric keys (validated; formal values dropped). With no
    effective Rubric key the result is exactly TV.apply_overrides(cfg, method, rest) (same train fingerprint)."""
    ov = dict(overrides or {})
    rub = {k: ov.pop(k) for k in RUBRIC_KEYS if k in ov}
    if "backend" in ov:                                    # F4
        raise ValueError("rubric_variant is ACE-Step 1.5 only: `backend` (v1) cannot be combined with it")
    if method != "diffusion_nft":
        raise ValueError(f"rubric_variant trains diffusion_nft only (got {method})")
    out = TV.apply_overrides(cfg, method, ov, n_train=n_train)
    tc = out["train"]
    settings, changed = {}, []
    if "acestep.steps" in rub:
        K = _integer(rub["acestep.steps"], "acestep.steps")
        if K != int(tc["acestep"]["steps"]):
            tc["acestep"]["steps"] = K
            settings["steps"] = K
            changed.append("acestep.steps")
    if "acestep.shift" in rub:
        s = _number(rub["acestep.shift"], "acestep.shift")
        if not s > 0:
            raise ValueError(f"acestep.shift must be > 0, got {s!r}")
        if s != float(tc["acestep"]["shift"]):
            tc["acestep"]["shift"] = s
            settings["shift"] = s
            changed.append("acestep.shift")
    for key in ("lora.r", "lora.alpha"):
        if key in rub:
            v = _integer(rub[key], key)
            k = key.split(".")[1]
            if v != int(tc["lora"][k]):
                tc["lora"][k] = v
                settings[k] = v
                changed.append(key)
    if "lora.init" in rub:
        init = str(rub["lora.init"])
        if init not in INIT_MODES:
            raise ValueError(f"lora.init must be one of {INIT_MODES}, got {rub['lora.init']!r}")
        if init != str(tc["lora"].get("init", "kaiming")):
            tc["lora"]["init"] = init
            settings["init"] = init
            changed.append("lora.init")
    if "precision" in rub:
        prec = PRECISION_ALIASES.get(str(rub["precision"]))
        if prec is None:
            raise ValueError(f"precision must be bf16 or fp32, got {rub['precision']!r}")
        if prec != str(tc["precision"]["decoder"]):
            tc["precision"]["decoder"] = prec
            settings["decoder_precision"] = prec
            changed.append("precision")
    if "nft.beta" in rub:
        b = _number(rub["nft.beta"], "nft.beta")
        if not b > 0:
            raise ValueError(f"nft.beta must be > 0, got {b!r}")
        if b != float(tc["diffusion_nft"]["beta"]):
            tc["diffusion_nft"]["beta"] = b
            settings["beta"] = b
            changed.append("nft.beta")
    if "weight_decay" in rub:
        w = _number(rub["weight_decay"], "weight_decay")
        if w < 0:
            raise ValueError(f"weight_decay must be >= 0, got {w!r}")
        if w != float(tc["optimizer"]["weight_decay"]):
            tc["optimizer"]["weight_decay"] = w
            settings["weight_decay"] = w
            changed.append("weight_decay")
    n, K = int(tc["train_timesteps_per_sample"]), int(tc["acestep"]["steps"])
    if not 1 <= n <= K:
        raise ValueError(f"train_timesteps_per_sample {n} outside [1, {K}] (acestep.steps)")
    x = tc.get("ext") or {}
    if x.get("timestep_sampling") == "stratified":
        TV.strata(K, n)
    if changed:
        x = dict(x, rubric=settings)
        x["changed"] = sorted(set(x.get("changed") or []) | set(changed))
        tc["ext"] = x
    return out


def rubric_settings(cfg: dict) -> dict:
    return dict((cfg["train"].get("ext") or {}).get("rubric") or {})


def eval_tags(cfg: dict) -> tuple[str, str | None]:
    """(weights in val/ + evd/, weights in the second folder or None): EMA runs evaluate both."""
    e = (cfg["train"].get("ext") or {}).get("ema")
    if e is None:
        return "raw", None
    return ("ema", "raw") if e.get("use_for_eval") else ("raw", "ema")


# ---------------------------------------------------------------------------------------------------- policy
def rubric_policy_problems(policy, cfg: dict) -> list[str]:
    """F2: TV.policy_config_problems (steps, time grid, LoRA r / alpha / targets, fp32 masters) + live LoRA ranks and
    the decoder precision path. Attributes a test double does not have are not checked."""
    from algorithms.policy_rubric import decoder_precision
    out = TV.policy_config_problems(policy, cfg)
    tc = cfg["train"]
    r = int(tc["lora"]["r"])
    for name, p in getattr(policy, "lora_named", None) or []:
        if "lora_A" in name and int(p.shape[0]) != r:
            out.append(f"{name}: live rank {p.shape[0]} != config r {r}")
        elif "lora_B" in name and int(p.shape[-1]) != r:
            out.append(f"{name}: live rank {p.shape[-1]} != config r {r}")
    init = str(tc["lora"].get("init", "kaiming"))
    if init == "kaiming" and str(getattr(policy, "rubric_init", "kaiming")) == "gaussian":
        out.append("policy built with gaussian LoRA init cannot restore the kaiming init of this config")
    prec = decoder_precision(tc)
    live_fp32 = bool(getattr(policy, "_decoder_fp32", False))
    if (prec == "fp32") != live_fp32:
        out.append(f"decoder precision {prec} but the policy {'has' if live_fp32 else 'has no'} fp32 decoder path")
    if prec == "fp32":
        try:
            dt = policy.decoder_dtype
        except Exception:  # noqa: BLE001 - test doubles without a decoder
            dt = None
        if dt is not None and dt != torch.float32:
            out.append(f"decoder precision fp32 but decoder parameters are {dt}")
    return out


def _remember_build_init(policy, built_seed: int) -> None:
    """The record TV.reset_policy keeps of the build-time init (so a later kaiming variant on the same policy object
    still restores the build-time init, not a gaussian one)."""
    if getattr(policy, "_ext_init", None) is None:
        ref = policy.reference_state
        if any(bool(v.any()) for k, v in ref.items() if "lora_B" in k):
            raise RuntimeError("policy reference state is not an initial LoRA (B != 0)")
        policy._ext_init = {"seed": int(built_seed), "state": {k: v.clone() for k, v in ref.items()},
                            "dtype": TV._init_dtype(ref)}


def rubric_reset_policy(policy, cfg: dict, built_seed: int) -> None:
    """The variant's initial LoRA as current, reference and old state. kaiming: TV.reset_policy (bit-identical to the
    formal init for the same seed); gaussian: re-drawn on the fp32 masters from train.lora.init_seed."""
    from algorithms import NonRetryableError
    bad = rubric_policy_problems(policy, cfg)
    if bad:
        raise NonRetryableError(f"the loaded policy does not match the resolved rubric config (F2): {bad}")
    lc = cfg["train"]["lora"]
    if str(lc.get("init", "kaiming")) != "gaussian":
        return TV.reset_policy(policy, cfg, built_seed)
    from algorithms.policy_rubric import gaussian_lora_init
    _remember_build_init(policy, built_seed)
    for q in policy.lora_params:
        q.data = q.data.float()
    gaussian_lora_init(policy.lora_named, int(lc["init_seed"]), int(lc["r"]))
    state = policy.capture()
    policy.assign(state)
    policy.reference_state = policy.capture()
    policy.old_state = policy.capture()


def build_policy(cfg: dict):
    from algorithms.policy_rubric import build_rubric_policy
    return build_rubric_policy(cfg)


# ---------------------------------------------------------------------------------------------------- trainer
def rubric_code_record() -> dict:
    out = TV.ext_code_record()
    for f in RUBRIC_CODE:
        out[C._code_name(f)] = hashlib.sha256(f.read_bytes().replace(b"\r\n", b"\n")).hexdigest() if f.is_file() else None
    return out


class RubricTrainer(TV.ExtTrainer):
    """ExtTrainer + own round 0 for Rubric samplers / inits + raw and EMA evaluation."""

    def __init__(self, cfg: dict, method: str, policy, reward, log=print, smoke: bool = False):
        super().__init__(cfg, method, policy, reward, log=log, smoke=smoke)
        self.rub = rubric_settings(cfg)
        self.eval_primary, self.eval_alt = eval_tags(cfg)

    def _code_record(self) -> dict:
        rec = super()._code_record()
        for f in RUBRIC_CODE:
            rec[C._code_name(f)] = hashlib.sha256(f.read_bytes().replace(b"\r\n", b"\n")).hexdigest() if f.is_file() else None
        return rec

    # ---------------------------------------------------------------- round 0
    def shared_round0(self) -> None:
        if not self.rub:
            return super().shared_round0()
        return self._rubric_round0()

    def _rubric_round0(self) -> None:
        """Zero-effect check of the initial LoRA (as Trainer.shared_round0), then the Base clips (B = 0, formal
        validation seeds) at this run's sampler, generated into val/round_000."""
        from algorithms import NonRetryableError
        p = self.policy
        out = self.val_dir(0)
        first = self.val_rows[0]
        ze = p.zero_effect_check(first["gen_prompt"], C.seed_for("expr4_val", first["sample_id"]))
        tol = float(self.cfg["smoke"]["zero_effect_tol"])
        if not ze["lora_B_all_zero"] or ze["velocity_rel_diff"] > tol:
            raise NonRetryableError(f"initial rubric LoRA is not effect-free: {ze}")
        rows = self._val_generate(out, 0, p.reference_state)
        C.write_csv(out / "val_m3.csv", rows, T.VAL_FIELDS)
        a, lc = self.tc["acestep"], self.tc["lora"]
        C.write_json(out / "COMPLETE.json", {
            "round": 0, "n": len(rows), "generated_for": "rubric_variant", "weights": "initial LoRA (B = 0)",
            "sampler": {"steps": int(a["steps"]), "shift": float(a["shift"])},
            "decoder_precision": str(self.tc["precision"]["decoder"]),
            "lora": {"r": int(lc["r"]), "alpha": int(lc["alpha"]), "init": str(lc.get("init", "kaiming"))},
            "lora_init_sha256": p.lora_sha256(p.reference_state), "lora_sha256": p.lora_sha256(p.reference_state),
            "fingerprint": self.fp, "zero_effect": ze, "ids": [v["sample_id"] for v in self.val_rows],
            "prompts_sha256": self._val_prompts_sha(), "data_lock_sha256": self.lock_sha, "gpu": p.gpu_name(),
            "generated_by": self.method, "mean_m3": float(np.mean([x["m3"] for x in rows])),
            "sha256": {x["sample_id"]: x["wav_sha256"] for x in rows}})
        self.log(f"rubric round-0 validation generated ({len(rows)} clips, {a['steps']} steps, shift {a['shift']}), "
                 f"zero-effect check {ze}")

    # ---------------------------------------------------------------- raw / EMA validation
    def alt_val_dir(self, r: int) -> Path:
        return self.dir / f"val_{self.eval_alt}" / f"round_{r:03d}"

    def _ema_at(self, r: int) -> dict:
        """EMA weights at checkpoint round r: the live EMA at the current round, else the checkpoint's ext_state."""
        if r == int(self.counters["round"]):
            return {k: v.clone() for k, v in self.ema_state.items()}
        sd = torch.load(self.dir / "checkpoints" / T.ckpt_name(r) / "state.pt", map_location="cpu", weights_only=False)
        es = sd.get("ext_state") or {}
        if not isinstance(es.get("ema"), dict):
            raise RuntimeError(f"checkpoint round {r} has no EMA state")
        return {k: v.detach().float().cpu().clone() for k, v in es["ema"].items()}

    def _val_round(self, out: Path, r: int, state: dict, tag: str) -> list[dict]:
        rows = self._val_generate(out, r, state)
        C.write_csv(out / "val_m3.csv", rows, T.VAL_FIELDS)
        C.write_json(out / "COMPLETE.json", {"round": r, "n": len(rows), "weights": tag,
                                             "lora_sha256": self.policy.lora_sha256(state),
                                             "mean_m3": float(np.mean([x["m3"] for x in rows]))})
        self.log(f"{self.method}: validation round {r} ({tag} weights): mean M3 {np.mean([x['m3'] for x in rows]):.4f}")
        return rows

    def validate(self, r: int, state: dict) -> None:
        """`state` = the raw LoRA at round r (Trainer.fit / _pending_validation). EMA runs: val/ holds the
        eval_primary weights, val_<alt>/ the other ones (rounds > 0)."""
        if self.ema_cfg is None:
            return super().validate(r, state)
        if r == 0:
            self.shared_round0()
        else:
            states = {"raw": state, "ema": self._ema_at(r)}
            self._val_round(self.val_dir(r), r, states[self.eval_primary], self.eval_primary)
            self._val_round(self.alt_val_dir(r), r, states[self.eval_alt], self.eval_alt)
        for sub, name in (("val", "val_m3.csv"), (f"val_{self.eval_alt}", f"val_{self.eval_alt}_m3.csv")):
            allrows = []
            for d in sorted((self.dir / sub).glob("round_*")) if (self.dir / sub).is_dir() else []:
                if (d / "COMPLETE.json").is_file():
                    allrows += C.read_csv(d / "val_m3.csv")
            C.write_csv(self.dir / name, allrows, T.VAL_FIELDS)

    def _pending_validation(self) -> None:
        if self.ema_cfg is None:
            return super()._pending_validation()
        for r in self.ckpt_rounds:
            if r > self.counters["round"]:
                continue
            if not (self.val_dir(r) / "COMPLETE.json").is_file() or \
                    (r > 0 and not (self.alt_val_dir(r) / "COMPLETE.json").is_file()):
                if r == self.counters["round"]:
                    state = self.policy.capture()
                else:
                    state = torch.load(self.dir / "checkpoints" / T.ckpt_name(r) / "state.pt", map_location="cpu",
                                       weights_only=False)["lora"]
                self.validate(r, state)

    def _drop_after(self, r: int) -> None:
        """Trainer._drop_after + the second validation folder (rounds past the resume point are archived)."""
        super()._drop_after(r)
        if self.eval_alt is None:
            return
        vd = self.dir / f"val_{self.eval_alt}"
        stamp = time.strftime("%Y%m%dT%H%M%S")
        for d in list(vd.glob("round_*")) if vd.is_dir() else []:
            if int(d.name[6:]) > r:
                dst = self.dir / "discarded" / f"{stamp}_val_{self.eval_alt}" / d.name
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(d), str(dst))

    def summary(self) -> dict:
        s = super().summary()
        s["ext"]["eval_weights"] = {"primary": self.eval_primary, "second": self.eval_alt}
        return s


# ---------------------------------------------------------------------------------------------------- plan
def plan(cfg: dict, exp: dict, out: Path, flags: dict | None = None) -> dict:
    """TV.plan with apply_rubric_overrides (same layout, fingerprints and expected counts), plus the second
    evaluation folders of EMA runs and the smoke EVD prompt limit."""
    flags = flags or TV.run_flags(cfg, exp)
    if exp.get("variants"):
        raise ValueError("rubric_variant has no multi-variant smoke (review E3); use one item per configuration")
    unknown = sorted(set(exp) - EXP_KEYS)
    if unknown:
        raise ValueError(f"{exp.get('id')}: unknown rubric_variant key(s) {unknown}")
    method = TV._method(exp)
    base = TV.formal_base(cfg)
    n_train = len(C.load_split(base, "train")) if base.get("root") and C.path(base, "data", "train.csv").is_file() else None
    ov = dict(exp.get("overrides") or {})
    limited = flags.get("limit_rounds") is not None or flags.get("limit_prompts") is not None
    if flags.get("limit_rounds") is not None:
        if "adaptive_g" in ov:
            raise ValueError("rubric_variant does not support adaptive_g with --limit-rounds")
        ov["rounds"] = min(max(1, int(flags["limit_rounds"])), int(ov.get("rounds", base["train"]["rounds"])))
    tcfg = apply_rubric_overrides(base, method, ov, n_train=n_train)
    expected = TV.expected_counts(tcfg)
    primary, alt = eval_tags(tcfg)
    if alt is not None:
        expected[f"val_{alt}_rounds"] = [c for c in expected["checkpoints"] if c > 0] \
            if isinstance(expected["checkpoints"], list) else TV.REALISED
        expected[f"evd_{alt}"] = True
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
        evd_cfg["ext_run"] = copy.deepcopy(cfg["ext_run"])
    if exp.get("evd_prompts") is not None:
        k = _integer(exp["evd_prompts"], "evd_prompts")
        evd_cfg["ext_run"] = dict(evd_cfg.get("ext_run") or {}, limit_prompts=k)
        notes.append(f"smoke EVD on the first {k} D100 prompts only (not a result)")
    return {"id": exp.get("id"), "method": method, "cfg": tcfg, "evd_cfg": evd_cfg, "base": base, "out": out,
            "run_dir": out / "run", "evd_dir": out / "run" / "evd",
            "alt_tag": alt, "primary_tag": primary,
            "evd_alt_dir": out / "run" / f"evd_{alt}" if alt else None,
            "expected": expected, "formal_train_fingerprint": formal_fp, "train_fingerprint": C.train_fingerprint(tcfg),
            "mock_rm": flags["mock_rm"], "limited": limited, "plumbing": flags["mock_rm"] or limited, "notes": notes}


# ---------------------------------------------------------------------------------------------------- EVD
@contextmanager
def weights_override(spec: str, state: dict | None, tag: str):
    """While active, ext.gen.resolve_model(spec) (all checks of the checkpoint unchanged) hands out `state` (e.g. the
    EMA weights stored in that checkpoint) with a distinct state_sha256, so gen_set never reuses clips of other
    weights. state None: no change."""
    from algorithms.policy import state_sha256
    from ext import gen as G
    orig = G.resolve_model
    sha = state_sha256(state) if state is not None else None

    def resolve(cfg, s, policy=None):
        out = orig(cfg, s, policy)
        if s == spec and state is not None:
            if policy is not None:
                out["state"] = {k: v.clone() for k, v in state.items()}
            out["state_sha256"] = f"{tag}:{sha}"
            out["label"] = f"{out['label']} [{tag} weights]"
        return out
    G.resolve_model = resolve
    try:
        yield
    finally:
        G.resolve_model = orig


def default_evd(cfg: dict, spec: str, out_dir: Path, policy, log, *, steps: int, state: dict | None, tag: str) -> dict:
    from ext import score as S
    with weights_override(spec, state if tag != "raw" else None, tag):
        return S.evd(cfg, spec, out_dir, cfg_scale=1.0, steps=int(steps), policy=policy, log=log)


def _check_evd_files(ed: Path) -> tuple[Path, Path, list[dict]]:
    pcs, sms = sorted(ed.rglob("per_clip.csv")), sorted(ed.rglob("set_metrics.json"))
    if len(pcs) != 1 or len(sms) != 1:
        raise RuntimeError(f"EVD wrote {len(pcs)} per_clip.csv and {len(sms)} set_metrics.json under {ed}")
    rows = C.read_csv(pcs[0])
    m3 = [float(x["m3"]) for x in rows if x.get("m3") not in (None, "")]
    if not rows or len(m3) != len(rows) or not all(math.isfinite(v) for v in m3):
        raise RuntimeError(f"EVD per_clip.csv has {len(rows)} rows, {len(m3)} finite M3 values")
    return pcs[0], sms[0], rows


def run_evd(p: dict, policy, log, evd_fn=None) -> dict:
    """EVD of the final checkpoint at the variant's steps: the primary weights into evd/, the second weights of an EMA
    run into evd_<alt>/. Returns {"peak_vram_gb"}."""
    rd = p["run_dir"]
    R = TV.final_round(p)
    ck = rd / "checkpoints" / T.ckpt_name(R)
    meta = T.complete_checkpoint(ck)
    st = C.read_json(rd / "STATUS.json", {})
    if not meta or (st.get("checkpoints") or {}).get(T.ckpt_name(R)) != meta["state_sha256"]:
        raise RuntimeError(f"final checkpoint {C.rel(p['cfg'], ck)} is incomplete or differs from STATUS")
    sd = torch.load(ck / "state.pt", map_location="cpu", weights_only=False)
    policy.assign(sd["lora"])
    if policy.lora_sha256() != meta["lora_sha256"]:
        raise RuntimeError("loaded LoRA differs from the checkpoint record")
    states = {"raw": sd["lora"]}
    if p["alt_tag"] is not None:
        es = sd.get("ext_state") or {}
        if not isinstance(es.get("ema"), dict) or set(es["ema"]) != set(sd["lora"]):
            raise RuntimeError("final checkpoint has no (matching) EMA state")
        states["ema"] = {k: v.detach().float().cpu() for k, v in es["ema"].items()}
    spec = f"ext:{p['id']}:r{R:03d}"
    a = p["cfg"]["train"]["acestep"]
    steps, shift = int(a["steps"]), float(a["shift"])
    jobs = [(p["primary_tag"], p["evd_dir"])] + ([(p["alt_tag"], p["evd_alt_dir"])] if p["alt_tag"] else [])
    vram = []
    for tag, ed in jobs:
        rec = C.read_json(ed / "EVD_COMPLETE.json")
        if rec and rec.get("checkpoint_sha256") == meta["state_sha256"] and rec.get("weights") == tag and \
                TV.verify_evd(dict(p, evd_dir=ed), R)[0]:
            log(f"{p['id']}: EVD ({tag} weights) already complete in {C.rel(p['cfg'], ed)}")
            continue
        state = states[tag]
        policy.assign(state)
        ed.mkdir(parents=True, exist_ok=True)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        log(f"{p['id']}: EVD of {spec} ({tag} weights, CFG 1, {steps} steps, shift {shift:g}) -> {C.rel(p['cfg'], ed)}")
        cfg = p.get("evd_cfg") or p["cfg"]
        if evd_fn is None:
            res = default_evd(cfg, spec, ed, policy, log, steps=steps, state=state, tag=tag)
        else:
            res = evd_fn(cfg, spec, ed, policy, log)
        pc, sm, rows = _check_evd_files(ed)
        v = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else None
        vram.append(v)
        C.write_json(ed / "EVD_COMPLETE.json", {
            "spec": spec, "round": R, "weights": tag, "eval_lora_sha256": policy.lora_sha256(state),
            "checkpoint_sha256": meta["state_sha256"], "lora_sha256": meta["lora_sha256"], "steps": steps,
            "shift": shift, "n_clips": len(rows), "per_clip_path": pc.relative_to(p["out"]).as_posix(),
            "per_clip_sha256": C.sha256_file(pc), "set_metrics_path": sm.relative_to(p["out"]).as_posix(),
            "set_metrics_sha256": C.sha256_file(sm), "gpu": C.gpu_name(), "seconds": time.time() - t0,
            "peak_vram_gb": v, "returned_groups": sorted(res) if isinstance(res, dict) else None,
            "mock_rm": p["mock_rm"], "written": time.time()})
    policy.assign(sd["lora"])
    vals = [x for x in vram if x is not None]
    return {"peak_vram_gb": max(vals) if vals else None}


def verify_alt(p: dict, R: int | None) -> tuple[dict, list[str], dict | None]:
    """Counts / problems of the evaluation folders beyond TV.verify_run / TV.verify_evd (weights labels, second
    validation and EVD of EMA runs)."""
    counts, bad, rec_alt = {}, [], None
    rec = C.read_json(p["evd_dir"] / "EVD_COMPLETE.json") or {}
    if rec and rec.get("weights", "raw") != p["primary_tag"]:
        bad.append("evd_weights")
    if p["alt_tag"] is None:
        return counts, bad, None
    alt = p["alt_tag"]
    vd = p["run_dir"] / f"val_{alt}"
    counts[f"val_{alt}_rounds"] = sorted(int(d.name[6:]) for d in vd.glob("round_*")
                                         if (d / "COMPLETE.json").is_file()) if vd.is_dir() else []
    for d in sorted(vd.glob("round_*")) if vd.is_dir() else []:
        c = C.read_json(d / "COMPLETE.json") or {}
        if c and c.get("weights") != alt:
            bad.append(f"val_{alt}_weights")
    for d in sorted((p["run_dir"] / "val").glob("round_*")) if (p["run_dir"] / "val").is_dir() else []:
        c = C.read_json(d / "COMPLETE.json") or {}
        if c and int(c.get("round", 0)) > 0 and c.get("weights") != p["primary_tag"]:
            bad.append("val_weights")
    good, ebad, rec_alt = TV.verify_evd(dict(p, evd_dir=p["evd_alt_dir"]), R)
    counts[f"evd_{alt}"] = bool(good)
    bad += [f"evd_{alt}_{x[4:]}" if x.startswith("evd_") else x for x in ebad]
    if rec_alt and rec_alt.get("weights") != alt:
        bad.append(f"evd_{alt}_weights")
    return counts, sorted(set(bad)), rec_alt


def _outputs(p: dict) -> list[Path]:
    files = TV._outputs(p)
    if p["alt_tag"] is not None:
        rd, ed = p["run_dir"], p["evd_alt_dir"]
        rec = C.read_json(ed / "EVD_COMPLETE.json") or {}
        files += [rd / f"val_{p['alt_tag']}_m3.csv", ed / "EVD_COMPLETE.json"]
        files += [p["out"] / rec[k] for k in ("per_clip_path", "set_metrics_path") if rec.get(k)]
        if rec:
            files.append(ed / "_features.npz")
    return [f for f in files if f.is_file()]


LIMIT_KEYS = ("trainer_vram_reserved_gb", "gpu_used_gb")


def _limit_checks(p: dict, exp: dict) -> list[str]:
    """Peak VRAM limits (smoke items): training rounds from run/resources.csv (torch reserved peak, nvidia-smi used),
    EVD from the torch allocated peaks in EVD_COMPLETE.json (<= the reserved limit). A limit that was set but could
    not be measured fails as `limit_<key>_not_measured` (never a vacuous PASS)."""
    lim = dict(exp.get("limits") or {})
    bad = sorted(set(lim) - set(LIMIT_KEYS))
    if bad:
        raise ValueError(f"limits key(s) {bad} unknown ({LIMIT_KEYS})")
    if not lim:
        return []
    res = C.read_csv(p["run_dir"] / "resources.csv") if (p["run_dir"] / "resources.csv").is_file() else []
    out = []
    for key, col in (("trainer_vram_reserved_gb", "peak_vram_reserved_gb"), ("gpu_used_gb", "gpu_used_gb")):
        if key in lim:
            vals = [float(x[col]) for x in res if x.get(col) not in (None, "")]
            if key == "trainer_vram_reserved_gb":
                for ed in (p["evd_dir"], p.get("evd_alt_dir")):
                    v = (C.read_json(ed / "EVD_COMPLETE.json") or {}).get("peak_vram_gb") if ed else None
                    if v is not None:
                        vals.append(float(v))
            if not vals:
                out.append(f"limit_{key}_not_measured")
            elif max(vals) > float(lim[key]):
                out.append(f"limit_{key}")
    return out


def write_status(out: Path, exp_id: str, typ: str, state: str, *, failed, counts, expected, started: float,
                 mock_rm: bool, limited: bool, notes=(), peak_vram_gb=None, peak_rss_gb=None, **extra) -> dict:
    """TV.write_ext_status with the rubric code record."""
    out = Path(out)
    ended = time.time()
    rc = out / "resolved_config.yaml"
    rec = {"experiment": exp_id, "stage": f"ext:{exp_id}", "type": typ, "state": state, "failed": list(failed),
           "counts": counts, "expected": expected, "started": TV._iso(started), "ended": TV._iso(ended),
           "elapsed_s": ended - started, "gpu": C.gpu_name(), "peak_vram_gb": peak_vram_gb, "peak_rss_gb": peak_rss_gb,
           "resolved_config_sha256": C.sha256_file(rc) if rc.is_file() else None,
           "code_sha256": C.sha256_text(C.canonical(rubric_code_record()).decode()), "mock_rm": bool(mock_rm),
           "limited": bool(limited), "notes": list(notes), "updated": TV._iso(ended), **extra}
    C.archive_status(out)
    C.write_json(out / "STATUS.json", rec)
    return rec


# ---------------------------------------------------------------------------------------------------- handler
def run(cfg: dict, exp: dict, out, log=None, *, policy=None, reward=None, evd_fn=None) -> dict:
    """`rubric_variant` handler (structure of TV.run): train (resumable) -> EVD(s) on the same node -> verify ->
    STATUS.json on every exit path."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    log = log or C.Log(out / "ext_train.log")
    started = time.time()
    flags = TV.run_flags(cfg, exp)
    exp_id = str(exp.get("id"))
    typ = str(exp.get("type", "rubric_variant"))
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
        TV._prepare_run_dir(p, log)
        counts, failed = TV.verify_run(p)
        R = TV.final_round(p)
        done = not failed and isinstance(counts.get("rounds"), int)
        evd_ok = False
        if done:
            ac, ab, _ = verify_alt(p, R)
            evd_ok = TV.verify_evd(p, R)[0] and not ab and (p["alt_tag"] is None or bool(ac.get(f"evd_{p['alt_tag']}")))
        if not (done and evd_ok):
            if policy is None:
                policy = build_policy(p["cfg"])
                built = int(p["cfg"]["train"]["lora"]["init_seed"])
            else:
                built = int(p["base"]["train"]["lora"]["init_seed"])     # a caller's policy: built from the base config
            rubric_reset_policy(policy, p["cfg"], built)
            if not done:
                log(f"{exp_id}: training {p['method']} (rubric_variant) with overrides {exp.get('overrides') or {}} "
                    f"(fingerprint {p['train_fingerprint'][:12]}) in {C.rel(p['cfg'], p['run_dir'])}")
                T.train(p["cfg"], p["method"], mock_rm=p["mock_rm"], policy=policy, reward=reward, log=log,
                        trainer_cls=RubricTrainer, force_retry=flags["force_retry"])
                counts, failed = TV.verify_run(p)
                if failed:
                    raise RuntimeError(f"training finished but the run folder fails verification: {failed}")
            else:
                log(f"{exp_id}: training already complete (round {counts['rounds']}); EVD only")
            evd_vram = run_evd(p, policy, log, evd_fn).get("peak_vram_gb")
        else:
            log(f"{exp_id}: already complete (training PASS, EVD complete); outputs re-verified")
        R = TV.final_round(p)
        evd_good, evd_bad, evd_rec = TV.verify_evd(p, R)
        counts["evd"] = bool(evd_good)
        alt_counts, alt_bad, alt_rec = verify_alt(p, R)
        counts.update(alt_counts)
        failed = list(failed) + list(evd_bad) + list(alt_bad) + _limit_checks(p, exp)
        expected = TV.realise(expected, counts, p["cfg"])
        if p["alt_tag"] is not None and expected.get(f"val_{p['alt_tag']}_rounds") == TV.REALISED:
            expected[f"val_{p['alt_tag']}_rounds"] = [c for c in expected["checkpoints"] if c > 0]
        if counts != expected:
            failed.append("counts_differ_from_expected")
        peaks = monitor.stop()
        outputs = _outputs(p)
        extra = {"method": p["method"], "train_fingerprint": p["train_fingerprint"],
                 "formal_train_fingerprint": p["formal_train_fingerprint"], "overrides": exp.get("overrides") or {},
                 "rubric": rubric_settings(p["cfg"]), "eval_weights": {"primary": p["primary_tag"],
                                                                       "second": p["alt_tag"]},
                 "run_dir": C.rel(p["cfg"], p["run_dir"]), "evd_dir": C.rel(p["cfg"], p["evd_dir"]),
                 "evd": evd_rec or None, "evd_second": alt_rec or None, "minutes_estimate": exp.get("minutes_estimate"),
                 "label": exp.get("label"), "outputs_sha256": {C.rel(p["cfg"], f): C.sha256_file(f) for f in outputs}}
        rec = write_status(out, exp_id, typ, "PASS" if not failed else "FAIL", failed=failed, counts=counts,
                           expected=expected, started=started, mock_rm=p["mock_rm"], limited=p["limited"], notes=notes,
                           peak_vram_gb=TV._peak_vram(p["run_dir"], evd_vram or evd_rec.get("peak_vram_gb")),
                           peak_rss_gb=peaks["rss_gb"], **extra)
        return TV._result(rec, outputs, extra)
    except BaseException as e:
        peaks = monitor.stop()
        fr = C.fail_record(e)
        interrupted = isinstance(e, (KeyboardInterrupt, T.Interrupted))
        tst = C.read_json(p["run_dir"] / "STATUS.json", {}) if p else {}
        write_status(out, exp_id, typ, "FAIL", failed=["interrupted" if interrupted else "exception"], counts=counts,
                     expected=expected, started=started, mock_rm=flags["mock_rm"],
                     limited=flags.get("limit_rounds") is not None or flags.get("limit_prompts") is not None,
                     notes=notes, peak_vram_gb=TV._peak_vram(p["run_dir"]) if p else None, peak_rss_gb=peaks["rss_gb"],
                     reason="interrupted" if interrupted else fr["error"], error=fr["error"], traceback=fr["traceback"],
                     retry_allowed=bool(fr["retry_allowed"] or interrupted),
                     force_required=bool(fr["force_required"] and not interrupted),
                     train_status=(tst or {}).get("state"), last_valid_checkpoint=(tst or {}).get("last_valid_checkpoint"))
        log(f"{exp_id}: FAIL {type(e).__name__}: {e}")
        raise
    finally:
        if old_term is not None:
            signal.signal(signal.SIGTERM, old_term)


# ---------------------------------------------------------------------------------------------------- Base EVD
def run_base_evd(cfg: dict, exp: dict, out, log=None, *, policy=None, evd_fn=None) -> dict:
    """`rubric_base_evd` handler: Base (B = 0) D100 x k0 at the given sampler on this card."""
    from ext import check, result
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    log = log or C.Log(out / "base_evd.log")
    ov = dict(exp.get("overrides") or {})
    bad = sorted(set(ov) - set(BASE_EVD_KEYS))
    if bad:
        raise ValueError(f"rubric_base_evd accepts only {BASE_EVD_KEYS}, got {bad}")
    want = exp.get("expected")
    base = TV.formal_base(cfg)
    tcfg = apply_rubric_overrides(base, "diffusion_nft", ov)
    if cfg.get("ext_run") is not None:
        tcfg["ext_run"] = copy.deepcopy(cfg["ext_run"])
    a = tcfg["train"]["acestep"]
    steps, shift = int(a["steps"]), float(a["shift"])
    if policy is None:
        policy = build_policy(tcfg)
    bad = rubric_policy_problems(policy, tcfg)
    if bad:
        from algorithms import NonRetryableError
        raise NonRetryableError(f"policy does not match the Base EVD sampler: {bad}")
    if any(bool(v.any()) for k, v in policy.reference_state.items() if "lora_B" in k):
        raise RuntimeError("Base EVD: the initial LoRA has B != 0")
    policy.assign(policy.reference_state)
    ed = out / "evd"
    ed.mkdir(parents=True, exist_ok=True)
    failed, notes = [], []
    t0 = time.time()
    log(f"{exp.get('id')}: Base EVD (D100 x k0, CFG 1, {steps} steps, shift {shift:g}) -> {ed}")
    if evd_fn is None:
        from ext import score as S
        res = S.evd(tcfg, "base", ed, cfg_scale=1.0, steps=steps, policy=policy, log=log)
    else:
        res = evd_fn(tcfg, "base", ed, policy, log)
    pc, sm, rows = _check_evd_files(ed)
    gpu = policy.gpu_name()
    want = exp.get("gpu_contains")
    if want:
        check(failed, "gpu_type", str(want).lower() in str(gpu).lower())
    from ext import devset as DV
    from ext import limit_rows
    try:
        n_dev = len(limit_rows(tcfg, DV.load_dev(DV.dev_paths(tcfg))))
    except Exception as e:  # noqa: BLE001 - recorded; the count check then fails
        notes.append(f"dev set not readable for the expected count: {e}")
        n_dev = -1
    rec = {"spec": "base", "weights": "initial LoRA (B = 0)", "eval_lora_sha256": policy.lora_sha256(policy.reference_state),
           "steps": steps, "shift": shift, "n_clips": len(rows), "per_clip_path": pc.relative_to(out).as_posix(),
           "per_clip_sha256": C.sha256_file(pc), "set_metrics_path": sm.relative_to(out).as_posix(),
           "set_metrics_sha256": C.sha256_file(sm), "gpu": gpu, "seconds": time.time() - t0,
           "returned_groups": sorted(res) if isinstance(res, dict) else None, "written": time.time()}
    C.write_json(ed / "EVD_COMPLETE.json", rec)
    outs = [pc, sm, ed / "EVD_COMPLETE.json"] + ([ed / "_features.npz"] if (ed / "_features.npz").is_file() else [])
    if want is not None and dict(want) != {"clips": n_dev}:
        failed.append("yaml_expected_differs")
        notes.append(f"YAML expected {dict(want)} != design {{'clips': {n_dev}}}")
    return result(counts={"clips": len(rows)}, expected={"clips": n_dev}, failed=failed, notes=notes, outputs=outs,
                  evd=rec)
