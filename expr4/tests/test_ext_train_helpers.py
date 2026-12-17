"""Shared CPU helpers for the extension-trainer tests (owner: trainer). No tests here.

A formal mini tree (3 train / 2 val prompts, rounds = 3, both formal methods trained on the fake policy with the mock
reward, as tests/test_trainer_e2e.py does) is built once per session and cloned into every test's own root, so
extension runs can reuse its runs/_shared_round0 read-only and compare with its runs/<method>/. NOT results."""
from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

import trainer_fakes as F

READY = F.setup()

TIMING = {"seconds", "seconds_rollout", "seconds_reward", "seconds_update", "peak_vram_gb", "rss_gb", "rss_tree_gb",
          "gpu_used_gb", "peak_vram_reserved_gb"}
LOCK = {"lock": {}, "sha256": "LOCK_TEST"}
_CACHE: dict = {}


def fake_lock(monkeypatch) -> None:
    import common as C
    monkeypatch.setattr(C, "verify_lock", lambda cfg: LOCK)


def reset(pol) -> None:
    pol.assign(pol.reference_state)
    pol.old_state = {k: v.clone() for k, v in pol.reference_state.items()}


def build_formal(root: Path, n_train: int = 3, rounds: int = 3):
    """Formal mini tree (both methods, as the formal reference script ran them: DDPO then NFT, policy reset between)."""
    import common as C
    import reward as RW
    import train as T
    F.write_data(root, n_train=n_train)
    cfg = F.small_config(root, rounds=rounds)
    pol = F.make_policy(cfg)
    for m in C.METHODS:
        reset(pol)
        st = T.train(cfg, m, policy=pol, reward=RW.MockReward())
        assert st["state"] == "PASS"
    reset(pol)
    pol._formal_init = {k: v.clone() for k, v in pol.reference_state.items()}
    return cfg, pol


def formal_tree(base: Path, monkeypatch, dst: Path, n_train: int = 3):
    """Clone of the session's formal tree under `dst` -> (cfg, policy). verify_lock is replaced for the test."""
    import common as C
    fake_lock(monkeypatch)
    key = n_train
    if key not in _CACHE:
        src = base / f"formal_{n_train}"
        cfg, pol = build_formal(src, n_train=n_train)
        _CACHE[key] = (src, cfg, pol)
    src, cfg, pol = _CACHE[key]
    for d in ("data", "runs"):
        shutil.copytree(src / d, dst / d)
    cfg2 = C.with_root(cfg, dst)
    if hasattr(pol, "_ext_init"):                 # an earlier test may have salted the shared policy
        del pol._ext_init
    pol.reference_state = {k: v.clone() for k, v in pol._formal_init.items()}
    reset(pol)
    return cfg2, pol


def strip(rows, fields=None):
    return [{k: v for k, v in r.items() if k not in TIMING and (fields is None or k in fields)} for r in rows]


def snapshot(folder: Path) -> dict:
    """{relative path: (sha256, mtime_ns)} of every file under `folder` (write-protection checks)."""
    return {p.relative_to(folder).as_posix(): (hashlib.sha256(p.read_bytes()).hexdigest(), p.stat().st_mtime_ns)
            for p in sorted(folder.rglob("*")) if p.is_file()}


class EvdStub:
    """Stand-in for ext.score.evd: writes per_clip.csv / set_metrics.json and records the calls."""

    def __init__(self, fail: bool = False):
        self.calls, self.fail = [], fail

    def __call__(self, cfg, spec, out_dir, policy, log):
        import common as C
        if self.fail:
            raise RuntimeError("EVD stub failure")
        self.calls.append({"spec": spec, "lora_sha256": policy.lora_sha256(), "out_dir": Path(out_dir)})
        out_dir = Path(out_dir)
        C.write_csv(out_dir / "per_clip.csv", [{"prompt_id": "d0", "m3": 0.5}, {"prompt_id": "d1", "m3": 0.25}],
                    ["prompt_id", "m3"])
        C.write_json(out_dir / "set_metrics.json", {"m3": {"mean": 0.375}})
        return {"m3": {"mean": 0.375}}


def exp(exp_id: str, method: str, overrides=None, **kw) -> dict:
    return {"id": exp_id, "type": "train_variant", "method": method, "overrides": dict(overrides or {}), **kw}
