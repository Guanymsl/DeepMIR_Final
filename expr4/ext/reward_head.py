"""`reward_head` override of train_variant (wave 33b, E2b; phase3/docs/W33_MECHANISM_PREREG.md, E2b section).

    overrides:
      reward_head: {name: M0, checkpoint: study/checkpoints/M0_best.pt, sha256: 7395...}

The training reward becomes another MLP head of the same Robust_RM checkout; everything before the head is the M3 route:
same checkout commit, same CLAP / MERT / text encoders, same preprocessing, microbatch 1, same server program. Only the
in-training reward changes. train.reward (the M3 pin) is not touched, so the EVD and every gen_eval item score M3 as usual.

Scale: the raw score enters the loss only through algorithms.group_advantages, A = (R - mean) / (population std + eps) with
eps = 1e-4 inside one prompt group, so a head with another output scale gives the same advantages up to eps / std.

* settings()       validated override; only the pre-registered head (HEADS), only beside the W29 control recipe
* HeadReward       reward.M3Reward with the pinned head: the checkpoint file is hashed before the server starts and again
                   by the server (reward_head_server/m3_score_server.py); the encoder / preprocessing pins stay checked
* validate()       Trainer.validate for rounds > 0. The formal code writes the training reward of the validation clips to
                   the column `m3`; here that would be a wrong label, so the value goes to `reward_head_score` and `m3`
                   stays empty. Round 0 is the copy of the formal round 0 and keeps its true M3 scores. No extra scoring.
* status_checks()  verify_run: the finished run's STATUS must name this head
"""
from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np

import common as C
import reward as RW

HERE = Path(__file__).resolve().parent
SERVER_DIR = HERE / "reward_head_server"
SERVER_FILE = SERVER_DIR / "m3_score_server.py"
ENV = "EXPR4_REWARD_HEAD"
HEADS = {"M0": {"checkpoint": "study/checkpoints/M0_best.pt",
                "sha256": "7395a7d86366e78168be7b33f34e84ec157cc2709a2a136243323d9b3dd0517c"}}
COMPATIBLE = ("seed", "nft.reference_coefficient", "spectral_constraint", "reward_head")   # the only overrides beside it
VAL_COLUMN = "reward_head_score"
CODE = (HERE / "reward_head.py", SERVER_FILE)
_MODULE = "expr4_reward_adapter_head"


def settings(v, method: str, overrides: dict) -> dict:
    if method != "diffusion_nft":
        raise ValueError("reward_head applies to diffusion_nft only")
    if not isinstance(v, dict) or v.get("name") not in HEADS:
        raise ValueError(f"reward_head needs name in {sorted(HEADS)}, got {v!r}")
    want = {"name": v["name"], **HEADS[v["name"]]}
    if v != want:
        raise ValueError(f"reward_head must be exactly the pre-registered head {want}, got {v!r}")
    bad = sorted(set(overrides) - set(COMPATIBLE))
    sc = overrides.get("spectral_constraint")
    if bad or not isinstance(sc, dict) or sc.get("mode") != "control" or "nft.reference_coefficient" not in overrides:
        raise ValueError("reward_head is pre-registered for the W29 control recipe only (nft.reference_coefficient and "
                         f"spectral_constraint mode control, optional seed); got {sorted(overrides)}")
    return dict(want)


def version(cfg: dict, head: dict) -> str:
    return f"robust_rm_{cfg['train']['reward']['commit'][:8]}_{head['name']}_adapter_r2"


def _client_module(head: dict, ver: str):
    """A private copy of reward_adapter whose client expects the pinned head and starts reward_head_server/. The shared
    module `reward_adapter` (used by M3Reward, e.g. in the EVD of the same process) is not modified."""
    spec = importlib.util.spec_from_file_location(_MODULE, RW.ADAPTER_DIR / "reward_adapter.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules[_MODULE] = m                          # dataclasses look their module up there
    spec.loader.exec_module(m)
    m.HERE, m.M3_SHA256 = SERVER_DIR, head["sha256"]
    m.TeamRM.version = m.TeamRMSubprocess.version = ver
    return m


@contextlib.contextmanager
def _head_env(value: str):
    old = os.environ.get(ENV)
    os.environ[ENV] = value
    try:
        yield
    finally:
        os.environ.pop(ENV, None)
        if old is not None:
            os.environ[ENV] = old


class HeadReward(RW.M3Reward):
    def __init__(self, cfg: dict, head: dict, device: str = "cuda"):
        from algorithms import NonRetryableError
        rc = cfg["train"]["reward"]
        if rc["kind"] != "m3" or rc["transport"] != "subprocess":
            raise ValueError("reward_head needs train.reward.kind = m3 with the subprocess transport")
        self.adapter, self.reward_head, ver = None, dict(head), version(cfg, head)
        ck = Path(os.environ.get("ROBUST_RM_REPO", "")) / head["checkpoint"]
        sha = C.sha256_file(ck) if ck.is_file() else None
        if sha != head["sha256"]:                     # before the server, hence before the first rollout
            raise NonRetryableError(f"reward head {head['name']}: {head['checkpoint']} has sha256 {sha}, the pin is "
                                    f"{head['sha256']}")
        ra = _client_module(head, ver)
        with _head_env(json.dumps({**head, "version": ver, "adapter_dir": str(RW.ADAPTER_DIR)})):
            self.adapter = ra.TeamRMSubprocess(device=device)
        info = self.adapter.info()
        hi = info.get("reward_head") or {}
        checks = {"label": info.get("label") == "MAIN", "weights_sha256": info.get("weights_sha256") == head["sha256"],
                  "repo_commit": info.get("repo_commit") == rc["commit"], "version": info.get("version") == ver,
                  "replaced head is not the M3 pin": hi.get("replaced_head_sha256") == rc["weights_sha256"],
                  "head name": hi.get("name") == head["name"],
                  "server wrapper": hi.get("server_wrapper_sha256") == C.sha256_file(SERVER_FILE)}
        freeze = RW.REPO / rc["freeze_file"]
        pin = json.loads(freeze.read_text(encoding="utf-8"))["adapter_info"] if freeze.is_file() else None
        checks["freeze pin missing"] = pin is not None
        if pin is not None:                           # the same two pins as M3Reward: preprocessing and encoder hashes
            checks["preprocess differs from the frozen pin"] = info.get("preprocess") == pin["preprocess"]
            checks["official_protocol differs from the frozen pin"] = \
                info.get("official_protocol") == pin.get("official_protocol")
        problems = [k for k, ok in checks.items() if not ok]
        if problems:
            self.close()
            raise NonRetryableError(f"reward head {head['name']} differs from its pin: {problems}")
        self.adapter_sha256 = hashlib.sha256((RW.ADAPTER_DIR / "reward_adapter.py").read_bytes()).hexdigest()
        self.licence_gate = rc["licence_gate"]

    def info(self) -> dict:
        return dict(super().info(), expr4_reward="HeadReward", training_reward_head=dict(self.reward_head))


def build(cfg: dict, device: str = "cuda") -> HeadReward:
    return HeadReward(cfg, cfg["train"]["ext"]["reward_head"], device=device)


def check_reward_object(reward, head: dict) -> None:
    """ExtTrainer: a reward_head run never trains on another reward (tests may pass a SYNTHETIC one)."""
    if getattr(reward, "label", None) != "SYNTHETIC" and getattr(reward, "reward_head", None) != head:
        raise ValueError(f"the reward object is not the {head['name']} head of train.ext.reward_head")


def validate(tr, r: int, state: dict) -> None:
    """Trainer.validate(r > 0) with the validation score under its own name (module docstring)."""
    import train as T
    fields = T.VAL_FIELDS + [VAL_COLUMN]
    out = tr.val_dir(r)
    rows = tr._val_generate(out, r, state)
    for x in rows:
        x[VAL_COLUMN] = x.pop("m3")
    mean = float(np.mean([x[VAL_COLUMN] for x in rows]))
    C.write_csv(out / "val_m3.csv", rows, fields)
    C.write_json(out / "COMPLETE.json", {"round": r, "n": len(rows), "lora_sha256": tr.policy.lora_sha256(state),
                                         f"mean_{VAL_COLUMN}": mean, "reward_head": tr.head["name"]})
    tr.log(f"{tr.method}: validation round {r}: mean {tr.head['name']} head score {mean:.4f} (training reward, not M3)")
    allrows = []
    for d in sorted((tr.dir / "val").glob("round_*")):
        if (d / "COMPLETE.json").is_file():
            allrows += C.read_csv(d / "val_m3.csv")
    C.write_csv(tr.dir / "val_m3.csv", allrows, fields)


def status_checks(st: dict, head: dict, mock_rm: bool) -> dict:
    """{check: ok} on a finished run's STATUS.json record of the training reward."""
    rw = st.get("reward") or {}
    if mock_rm:
        return {"mock": rw.get("label") == "SYNTHETIC"}
    return {"weights_sha256": rw.get("weights_sha256") == head["sha256"],
            "name": rw.get("training_reward_head") == head}


def code_record() -> dict:
    return {C._code_name(f): hashlib.sha256(f.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for f in CODE}
