"""Expr4 wave 33, experiment E3: arm RPC = the Audiobox "production complexity" head (PC) as the ONLY reward
(phase3/docs/e3/E3_PREREG.md). Everything else is the P3E recipe of arm R3 (ext/p3e.py): the same 0-50 training, the same
fork at update 50, the same S4 / S5 extension to update 200, the same validation and the same checkpoint evaluation.

What is here:
  * reward R = z(PC) = (PC - mean) / std with the mean and std (ddof 0) of the 200 calibration clips of ext/P3_CAL, i.e. the
    calibration that already gave M3, CE and PQ their statistics. The scorer has always returned raw PC next to CE and PQ;
    P3 / P3E drop it, this arm keeps it. calibration.json has no stored PC statistics, so they are computed from its
    per-clip scores here and must agree with the constants pinned below.
  * three item types (p3e_pc_train, p3e_pc_fork, p3e_pc_ckpt_eval) that run the P3E functions inside `arm_scope()`, which
    admits the one extra arm and restores every name afterwards. ext/p3_*.py and ext/p3e.py are not edited, so the code
    digests, train fingerprints and resume checks of R0-R3 do not move.
Limits enforced in code: arm RPC only, seeds 42 / 43 / 44 only, no gates and no smoke variants, the calibration file must be
pinned by sha256 in the item. NOT a result by itself.
"""
from __future__ import annotations

import contextlib
import hashlib
import math

import numpy as np

import common as C
from ext import p3_math as M
from ext import p3_train as P3
from ext import p3e as X

ARM = "RPC"
SEEDS = (42, 43, 44)
PC_CODE = ("p3e_pc.py",)
PC_FIELDS = ["p3_pc_mean", "p3_pc"]
PIN = {"sha256": "bcd1391c43ea5b11a718a621d38c8c123f9e105704011c317076cff0f08d69f4", "n": 200,
       "mean": 3.9993314296007156, "std": 1.3024182818749956}
PIN_TOL = 1e-9
STD_ABORT = 1e-3                                    # the abort bound of the other calibrated scores (calibration.json)
REFUSED_KEYS = ("gate", "smoke_rounds", "smoke_src_round", "smoke_final_round")


# ---------------------------------------------------------------------------------------------------- calibration
def pc_stats(cal: dict) -> dict:
    """{"mean", "std"} (ddof 0) of the raw PC scores stored per clip in the calibration file. math.fsum is exactly
    rounded, so the numbers (and the train fingerprint that contains them) do not depend on the machine."""
    x = (cal.get("scores") or {}).get("pc")
    if not isinstance(x, list) or not x or len(x) != int(cal.get("n") or -1):
        raise RuntimeError("the calibration file has no complete list of per-clip PC scores")
    x = [float(v) for v in x]
    if not all(math.isfinite(v) for v in x):
        raise RuntimeError("non-finite PC score in the calibration file")
    mean = math.fsum(x) / len(x)
    std = math.sqrt(math.fsum((v - mean) * (v - mean) for v in x) / len(x))
    if std < STD_ABORT:
        raise RuntimeError(f"calibration std of PC is {std:.2e} (< {STD_ABORT:g})")
    if cal.get("_sha256") == PIN["sha256"]:
        if len(x) != PIN["n"] or abs(mean - PIN["mean"]) > PIN_TOL or abs(std - PIN["std"]) > PIN_TOL:
            raise RuntimeError(f"PC calibration {mean!r} / {std!r} differs from the pinned constants")
    return {"mean": mean, "std": std}


# ---------------------------------------------------------------------------------------------------- reward
def pc_reward(arm: str, comps: dict, stats: dict) -> np.ndarray:
    """z(PC) per clip, before any advantage. Only for arm RPC."""
    if arm != ARM:
        raise ValueError(f"arm must be {ARM}, got {arm!r}")
    return M.zscore(np.asarray(comps["pc"], dtype=np.float64), stats)


@contextlib.contextmanager
def _reward_scope(stats: dict):
    """For one call of the P3 trainer: p3_math.arm_reward becomes z(PC) and the raw PC list is kept with the components."""
    fn, keys = M.arm_reward, P3.LIST_KEYS
    M.arm_reward = lambda arm, comps: pc_reward(arm, comps, stats)
    P3.LIST_KEYS = tuple(keys) + ("pc",)
    try:
        yield
    finally:
        M.arm_reward, P3.LIST_KEYS = fn, keys


# ---------------------------------------------------------------------------------------------------- trainer
def _code_hashes() -> dict:
    return {C._code_name(X.HERE / f): hashlib.sha256((X.HERE / f).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for f in PC_CODE}


class PCTrainer(X.P3ETrainer):
    """P3ETrainer with the reward z(PC). The update, the advantage, the stop rules, the EMA, the validation and the
    checkpoints are the inherited ones."""

    def __init__(self, cfg, method, policy, reward, log=print, smoke: bool = False):
        super().__init__(cfg, method, policy, reward, log=log, smoke=smoke)
        if self.arm != ARM:
            raise ValueError(f"PCTrainer trains arm {ARM} only, got {self.arm!r}")
        self.LOG_FIELDS = self.LOG_FIELDS + PC_FIELDS

    def _code_record(self) -> dict:
        return {**super()._code_record(), **_code_hashes()}

    def _batch_rewards(self, r, rows, ros):
        with _reward_scope(self.cal_stats["pc"]):
            return P3.P3Trainer._batch_rewards(self, r, rows, ros)

    def _make_gdiag_batch(self):
        with _reward_scope(self.cal_stats["pc"]):
            return P3.P3Trainer._make_gdiag_batch(self)


# ---------------------------------------------------------------------------------------------------- scope
def base_run_name(seed: int = 42) -> str:
    return f"P3E_{ARM}_base_run" if int(seed) == 42 else f"P3E_{ARM}_s{int(seed)}_base_run"


@contextlib.contextmanager
def arm_scope():
    """Admit arm RPC to the P3E functions for the duration of one item, then restore every patched name. For every other
    arm each patched function is the original one."""
    o_resolve, o_names, o_keys, o_code, o_arms = (P3.resolve_train, X.base_run_name, X.check_keys_e, X.full_code_record,
                                                  X.ARMS_E)

    def resolve_train(base, arm, cal, n_train=200, seed=42):
        tcfg = o_resolve(base, arm, cal, n_train=n_train, seed=seed)
        if arm == ARM:                                # the PC statistics enter the train fingerprint of this arm only
            tcfg["train"]["ext"]["p3"]["calibration"]["stats"]["pc"] = pc_stats(cal)
            tcfg["train"]["ext"]["p3"]["reward"] = "z(PC): Audiobox production complexity, calibrated on ext/P3_CAL"
        return tcfg

    def names(arm, seed=42):
        return base_run_name(seed) if arm == ARM else o_names(arm, seed)

    def keys(exp):
        if exp.get("arm") != ARM:
            return o_keys(exp)
        return o_keys(dict(exp, arm="R3"))            # same keys and stages as R3 (trained from scratch, then extended)

    P3.resolve_train, X.base_run_name, X.check_keys_e = resolve_train, names, keys
    X.full_code_record = lambda: {**o_code(), **_code_hashes()}
    X.ARMS_E = tuple(o_arms) + (ARM,)
    try:
        yield
    finally:
        P3.resolve_train, X.base_run_name, X.check_keys_e, X.full_code_record, X.ARMS_E = (o_resolve, o_names, o_keys,
                                                                                           o_code, o_arms)


def check_item(cfg: dict, exp: dict) -> None:
    """The limits of the preregistration, checked before anything is written."""
    i = exp.get("id")
    if exp.get("arm") != ARM:
        raise ValueError(f"{i}: arm must be {ARM}")
    if type(exp.get("seed")) is not int or exp["seed"] not in SEEDS:
        raise ValueError(f"{i}: seed must be one of {SEEDS}, written out in the item")
    bad = [k for k in REFUSED_KEYS if k in exp]
    if bad:
        raise ValueError(f"{i}: keys {bad} are not part of E3")
    if not exp.get("calibration_sha256"):
        raise ValueError(f"{i}: calibration_sha256 must be pinned")
    mock = bool((cfg.get("ext_run") or {}).get("mock_rm"))
    if exp["calibration_sha256"] != PIN["sha256"] and not mock:
        raise ValueError(f"{i}: calibration_sha256 is not the calibration of the other arms")


# ---------------------------------------------------------------------------------------------------- items
def run_train(cfg: dict, exp: dict, out, log=None, *, policy=None, reward=None, trainer_cls=None) -> dict:
    check_item(cfg, exp)
    with arm_scope():
        return X.run_train(cfg, exp, out, log, policy=policy, reward=reward, trainer_cls=trainer_cls or PCTrainer)


def run_fork(cfg: dict, exp: dict, out, log=None) -> dict:
    check_item(cfg, exp)
    if "allow_code_diff" in exp or int(exp.get("src_round", X.FORK_ROUND)) != X.FORK_ROUND:
        raise ValueError(f"{exp.get('id')}: E3 forks update {X.FORK_ROUND} with unchanged code")
    with arm_scope():
        return X.run_fork(cfg, exp, out, log)


def run_ckpt_eval(cfg: dict, exp: dict, out, log=None, **kw) -> dict:
    check_item(cfg, exp)
    if exp.get("source") != "ext" or exp.get("split") != "val":
        raise ValueError(f"{exp.get('id')}: E3 evaluates the extended run on the validation prompts only")
    with arm_scope():
        return X.run_ckpt_eval(cfg, exp, out, log, **kw)
