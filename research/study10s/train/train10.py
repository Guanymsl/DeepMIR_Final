"""10-s study launcher around the UNMODIFIED TemporalDiffusionNFT scripts/train.py (A3 = standard NFT, A1 = DDPO).

No file of TemporalDiffusionNFT is edited. The wrapper
  1. loads train/configs/{nft,ddpo}_10s.json, sets --lr / --seed / --updates, checks the 10-s / credit-off contract
     (check_config) and writes a resolved config (with the reward adapter's info(), incl. weights sha256 and the
     preprocess config) to train/resolved/<tag>.json. train.py stores that config in its run record, so
     --resume refuses a changed RM, preprocess or lr ("Resume config/code/hardware/inputs mismatch");
  2. imports scripts/train.py as a module and checks the sha256 of train.py and every tnft/*.py against the
     reviewed hashes (REVIEWED_SOURCES) - a different trainer needs a new review (--allow-source-drift records it);
  3. replaces train.make_reward with rm/reward_adapter.TrainRewardBridge (whole-clip scalar broadcast to 10 bins).
     train.py is hard-wired to make_reward('aime'|'synthetic') (train.py:19, 380, 416); '--reward aime' is passed only
     to satisfy argparse and is never used - see the sidecar study10s_reward.json and resolved config;
  4. taps the caption (train.py calls reward_backend(audio[None], sample_rate=sr) without the prompt, train.py:546/639)
     by wrapping NFTGenerator.sample / DDPOGenerator.trajectory, so a prompt-conditioned RM gets its caption;
  5. A1 only: wraps tnft.ddpo.train_group so the logged 'reference_deviation' carries the DDPO reference
     transition KL; train.py's opt-in abort (train.py:475-522, abort_reference_deviation / abort_window_updates)
     then works for DDPO too. In the unmodified trainer DDPO rows have reference_deviation None (train.py:720),
     so without this the abort guard can never fire for DDPO;
  6. forces --validation-prompts 0 (dev_screen evaluation is a separate gen10.py + score_dir.py job).
Refuses any RM whose label is not MAIN unless --smoke and the tag starts with SMOKE_ (old RM = REFERENCE_ONLY,
MockRM = SYNTHETIC, TeamRM = STUB until delivered).

usage:
  python train10.py --arm A3 --lr 4e-5 --rm team --rm-freeze <FREEZE.json> --seed 42 --tag s10_A3_lr4e-5_s42
  python train10.py --arm A1 --lr 3e-4 --rm team --rm-freeze <FREEZE.json> --seed 42 --tag s10_A1_lr3e-4_s42
  python train10.py --arm A3 --lr 4e-5 --rm team --rm-freeze <FREEZE.json> --seed 42 --updates 640 \
                    --tag s10_A3_lr4e-5_s42_u640 --fork-from s10_A3_lr4e-5_s42   # exact extension of the screening run
A MAIN RM is refused unless it matches its FREEZE.json (rm/rm_validation.py verify_freeze).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
sys.path.insert(0, str(STUDY / "rm"))
import reward_adapter as ra  # noqa: E402

WRAPPER_VERSION = "study10s_train10_v2"   # v2 (2026-12-15): instrumental-only training prompts (train_instr)
# Instrumental-only rule (docs/INSTRUMENTAL_COMPLIANCE.md): training prompts = policy_train rows that instrumental_filter_v2
# does not mark as asking for voice, in the original order.  train.py reads GCCA/data/manifests/prompts/<prompt_pool>.json
# (train.py:417), so the wrapper derives that file deterministically and refuses if an existing copy differs.
TRAIN_INSTR_POOL = "study10s_train_instr_v2"   # filter v2 (review M1 misses fixed); v1 pool superseded
TRAIN_INSTR_IDS_SHA256 = "0999dc1c8184a83f65a98f4c5ec16e1786c296d024acd0ba102e432c2acfdea3"
INSTR_FILTER_SHA256 = "f9a83b7caf35ddf456b05a747ac3c52d3e83038860d6a2a1fdf34b7df134a3e6"
# public copy of code/instrumental_filter.py: frozen holdout filename replaced by a placeholder, logic identical
INSTR_FILTER_SHA256_PUBLIC = "e4361ae38e236dd2cadc5c0ea3103add54d57a88c9b7c87ee0444b73fe9cafa9"
TRAIN_INSTR_FILE_SHA256 = "5b66cee2fbe2e53200f999a55d41dd42155b122b6c2ba10d706a3b5002bace22"   # derived JSON (captions included)
CONFIGS = {"A3": HERE / "configs/nft_10s.json", "A1": HERE / "configs/ddpo_10s.json"}
METHOD = {"A3": "standard", "A1": "ddpo"}
DEFAULT_TNFT = Path(os.environ.get("TNFT_ROOT") or (STUDY.parents[1] / "temporal_nft" if (STUDY.parents[1] / "temporal_nft").is_dir()
                                                  else STUDY.parent / "TemporalDiffusionNFT"))   # public repo: temporal_nft/
# sha256 of the trainer files reviewed for this study (local TemporalDiffusionNFT, VERSION.json d26670d, 2026-12-15).
REVIEWED_SOURCES = {
    "scripts/train.py": "e1c611b19bc9c96729a68bbd52492919678f4098321bda448e095ed84c428af3",
    "tnft/__init__.py": "537b84b42227a6e883536daeaf85c456796679c348e4d0973f7c11788f2abb0d",
    "tnft/credit.py": "66b747dd26b019c792b8637173afa74f7ccba95b57cc032064dca45ac381684f",
    "tnft/ddpo.py": "7d946044045e47d03937e99f36747a944d0dfce4ba7d7892b2d407735acf92d2",
    "tnft/generator.py": "0ea7bd8162b104110dd7e838ab68b825d71fd4e5c460cf647bb8c939ebb2a83d",
    "tnft/objective.py": "ca4c737f4e96b3e97b7021a9583f7b105fa75223404f87b0454abfdb29400d8d",
    "tnft/reward.py": "767268ba30c95c55212c9b1c469387d66734f5e3b02d0521a272698e1bf7053c",
    "tnft/reward_noise.py": "cad2baaec2908fe143dc75b80626fbc4fe365b578cf69be4c93451016e463a37",
    "tnft/runtime.py": "eefa147617243ea7c62dc187ee1b6e6eb2640b365639401e8f3ec8f472c54d10",
}
STANDARD_NFT_SHA256 = "9cbb0016f5e9cf9dec3310d6e458566073300cd3c4b171b6449cfcaad835f05e"
# keys allowed to differ from standard_nft.json (everything else must be identical)
ALLOWED_DIFFS = {"duration", "lambda_local", "learning_rate", "updates", "reward_checkpoint", "reward_checkpoint_sha256",
                 "prompt_pool"}
STUDY_KEYS = {"validation_pool", "abort_reference_deviation", "abort_window_updates", "study", "derived_from",
              "temporal_credit", "reward_note", "notes", "arm", "method_expected", "ddpo_passes", "ddpo_clip",
              "ddpo_kl_beta", "reward_adapter", "wrapper", "source_sha256"}
FORBIDDEN_CREDIT_KEYS = ("lambda_schedule", "reward_noise", "prompts_per_update")


def load_config(arm: str) -> dict:
    return json.loads(CONFIGS[arm].read_text(encoding="utf-8"))


def check_config(cfg: dict, arm: str, standard: dict | None = None) -> None:
    """The 10-s, whole-clip, temporal-credit-OFF contract for A3 / A1. Raises ValueError on any violation."""
    def need(cond, msg):
        if not cond:
            raise ValueError(f"{arm}: {msg}")
    need(arm in METHOD, "unknown arm")
    need(cfg.get("duration") == 10.0, "duration must be 10.0")
    need(cfg.get("credit_resolution_seconds") == 1, "credit_resolution_seconds must be 1 (10 bins)")
    need(cfg.get("lambda_local") == 0.0, "lambda_local must be 0 (temporal credit off)")
    for k in FORBIDDEN_CREDIT_KEYS:
        need(k not in cfg, f"{k} not allowed")
    need(cfg.get("mapping", "clip") == "clip", "mapping must be clip")
    need(cfg.get("smoothing", "none") == "none", "smoothing must be none")
    need(cfg.get("normalization", "global") == "global", "normalization must be global")
    need(cfg.get("group_size") == 4 and cfg.get("steps") == 50 and cfg.get("guidance") == 1.0 and cfg.get("shift") == 1.0,
         "group 4 / 50 steps / guidance 1 / shift 1 (formal settings)")
    need(cfg.get("prompt_pool") == TRAIN_INSTR_POOL, f"train prompts = {TRAIN_INSTR_POOL} (instrumental subset of policy_train)")
    need(cfg.get("instrumental") is True and cfg.get("lyrics") == "[Instrumental]", "instrumental conditioning required")
    need(cfg.get("validation_pool") == "gradient_eval", "validation_pool = gradient_eval (leakage assert vs dev splits)")
    need(cfg.get("reward_checkpoint") is None, "reward_checkpoint must be null (RM comes from the adapter)")
    need(cfg.get("method_expected") == METHOD[arm] and cfg.get("arm") == arm, "arm/method mismatch")
    need(cfg.get("lora") == {"r": 8, "alpha": 8, "dropout": 0.0, "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"]},
         "LoRA r8/a8 q,k,v,o, dropout 0")
    if arm == "A1":
        need(all(k in cfg for k in ("ddpo_passes", "ddpo_clip", "ddpo_kl_beta")), "DDPO keys must be explicit")
    else:
        need(not any(k.startswith("ddpo_") for k in cfg), "no DDPO keys in the NFT config")
    if standard is not None:
        for k, v in standard.items():
            if k not in ALLOWED_DIFFS:
                need(cfg.get(k) == v, f"key {k} differs from standard_nft.json")
        extra = set(cfg) - set(standard) - STUDY_KEYS
        need(not extra, f"unexpected keys {sorted(extra)}")


def source_hashes(tnft: Path) -> dict:
    files = [tnft / "scripts/train.py", *sorted((tnft / "tnft").glob("*.py"))]
    return {f.relative_to(tnft).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}


def check_sources(tnft: Path, allow_drift: bool) -> dict:
    cur = source_hashes(tnft)
    drift = {k: (REVIEWED_SOURCES.get(k), v) for k, v in cur.items() if REVIEWED_SOURCES.get(k) != v}
    drift.update({k: (v, None) for k, v in REVIEWED_SOURCES.items() if k not in cur})
    if drift and not allow_drift:
        raise RuntimeError(f"trainer sources differ from the reviewed hashes: {sorted(drift)} "
                           "(new review needed; --allow-source-drift only for SMOKE runs)")
    return {"current": cur, "drift": drift}


def resolve(arm, lr, seed, updates, adapter, tnft_root, allow_drift=False) -> dict:
    if lr is None or not (isinstance(lr, float) and math.isfinite(lr) and lr > 0):
        raise ValueError("--lr must be a positive float")
    cfg = load_config(arm)
    std_path = Path(tnft_root) / "configs/standard_nft.json"
    std = json.loads(std_path.read_text()) if std_path.is_file() else None
    check_config(cfg, arm, std)
    cfg.update(learning_rate=lr, seed=int(seed))
    if updates is not None:
        cfg["updates"] = int(updates)
    src = check_sources(Path(tnft_root), allow_drift)
    cfg["reward_adapter"] = adapter.info()
    cfg["wrapper"] = {"version": WRAPPER_VERSION, "train10_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                      "reward_adapter_sha256": hashlib.sha256(Path(ra.__file__).read_bytes()).hexdigest(),
                      "standard_nft_sha256": hashlib.sha256(std_path.read_bytes()).hexdigest() if std else None,
                      "source_drift": sorted(src["drift"])}
    return cfg


def import_train(tnft_root: Path):
    tnft_root = Path(tnft_root).resolve()
    if str(tnft_root) not in sys.path:
        sys.path.insert(0, str(tnft_root))
    spec = importlib.util.spec_from_file_location("tnft_train_unmodified", tnft_root / "scripts/train.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def tapped(cls, tap):
    """Subclass that records the caption before every rollout (train.py does not pass it to the reward)."""
    ns = {"sample": lambda self, caption, seeds, old=True: (setattr(tap, "caption", caption),
                                                              super(T, self).sample(caption, seeds, old))[1]}
    if hasattr(cls, "trajectory"):
        ns["trajectory"] = lambda self, caption, seed: (setattr(tap, "caption", caption),
                                                         super(T, self).trajectory(caption, seed))[1]
    T = type(cls.__name__, (cls,), ns)
    T.__module__ = cls.__module__
    return T


def ddpo_kl_as_reference_deviation(train_group):
    def wrapped(*a, **k):
        m = dict(train_group(*a, **k))
        m["reference_deviation"] = m["ddpo_reference_transition_kl"]
        m["reference_deviation_source"] = "ddpo_reference_transition_kl (study10s train10.py)"
        return m
    wrapped.__wrapped__ = train_group
    return wrapped


def install(train_mod, adapter, duration, arm):
    """Patch the imported (unmodified) trainer in memory; returns the bridge."""
    import tnft
    import tnft.ddpo
    import tnft.generator
    expected = Path(train_mod.__file__).resolve().parents[1] / "tnft"
    if Path(tnft.__file__).resolve().parent != expected:
        raise RuntimeError(f"tnft was imported from {Path(tnft.__file__).parent}, not from the trainer tree {expected}")
    tap = ra.CaptionTap()
    bridge = ra.TrainRewardBridge(adapter, duration, tap)
    train_mod.make_reward = lambda kind, cfg: bridge
    tnft.generator.NFTGenerator = tapped(tnft.generator.NFTGenerator, tap)
    tnft.ddpo.DDPOGenerator = tapped(tnft.ddpo.DDPOGenerator, tap)
    if arm == "A1" and not hasattr(tnft.ddpo.train_group, "__wrapped__"):
        tnft.ddpo.train_group = ddpo_kl_as_reference_deviation(tnft.ddpo.train_group)
    return bridge


def ensure_train_instr_pool(gcca: Path) -> dict:
    """Derive GCCA/data/manifests/prompts/study10s_train_instr_v2.json from policy_train with instrumental_filter_v2.
    Verifies the filter hash and the pinned id-list hash; writes atomically; an existing file must be byte-identical."""
    import importlib.util as iu
    fpath = STUDY / "code" / "instrumental_filter.py"
    if hashlib.sha256(fpath.read_bytes()).hexdigest() not in (INSTR_FILTER_SHA256, INSTR_FILTER_SHA256_PUBLIC):
        raise RuntimeError("instrumental_filter.py differs from the pinned instrumental_filter_v2")
    spec = iu.spec_from_file_location("instrumental_filter", fpath)
    filt = iu.module_from_spec(spec); spec.loader.exec_module(filt)
    pdir = Path(gcca) / "data" / "manifests" / "prompts"
    rows = json.loads((pdir / "policy_train.json").read_text(encoding="utf-8"))
    keep = [r for r in rows if not filt.classify(r["caption"])["requires_voice"]]
    ids_sha = hashlib.sha256("\n".join(r["example_id"] for r in keep).encode()).hexdigest()
    if ids_sha != TRAIN_INSTR_IDS_SHA256:
        raise RuntimeError(f"train_instr id list {ids_sha[:12]} differs from the pinned {TRAIN_INSTR_IDS_SHA256[:12]}")
    text = json.dumps(keep, ensure_ascii=False, indent=1) + "\n"
    if hashlib.sha256(text.encode("utf-8")).hexdigest() != TRAIN_INSTR_FILE_SHA256:
        raise RuntimeError("derived train_instr content (captions) differs from the pinned file sha256")
    out = pdir / f"{TRAIN_INSTR_POOL}.json"
    data = text.encode("utf-8")              # exact LF bytes on every OS (train.py hashes the file bytes)
    if out.exists():
        if out.read_bytes() != data:
            raise RuntimeError(f"{out} exists but differs from the derivation; refusing to overwrite")
    else:
        tmp = out.with_name(f"{out.name}.{os.getpid()}.tmp")
        tmp.write_bytes(data)
        os.replace(tmp, out)
    return {"pool": TRAIN_INSTR_POOL, "n": len(keep), "ids_sha256": ids_sha,
            "file_sha256": hashlib.sha256(out.read_bytes()).hexdigest(), "filter_sha256": INSTR_FILTER_SHA256}


def write_resolved(cfg, path: Path, resume: bool):
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(cfg, indent=1, sort_keys=True, default=str)
    if path.exists() and path.read_text(encoding="utf-8") != text:
        if not resume:
            raise RuntimeError(f"{path} exists with a different resolved config; choose another tag")
        raise RuntimeError(f"--resume with a different resolved config (RM / lr / sources changed): {path}")
    path.write_text(text, encoding="utf-8")


def main(argv=None, adapter=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", required=True, choices=sorted(METHOD))
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--rm", default="team", choices=["team", "old_aime_reference", "mock", "mock_random"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--updates", type=int)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--fork-from")
    ap.add_argument("--stop-after", type=int)
    ap.add_argument("--milestones", type=int, nargs="*", default=[])
    ap.add_argument("--deadline-epoch", type=float)
    ap.add_argument("--tnft-root", default=str(DEFAULT_TNFT))
    ap.add_argument("--resolved-dir", default=str(HERE / "resolved"))
    ap.add_argument("--smoke", action="store_true", help="allow a non-MAIN RM; tag must start with SMOKE_")
    ap.add_argument("--allow-source-drift", action="store_true")
    ap.add_argument("--device", default="cuda", help="RM device (old_aime_reference only)")
    ap.add_argument("--rm-freeze", help="FREEZE.json written by rm/rm_validation.py --freeze (required for a MAIN RM)")
    a = ap.parse_args(argv)
    ra.TNFT = Path(a.tnft_root).resolve()          # the old RM must import tnft from the same tree as train.py
    if adapter is None:
        adapter = ra.build_adapter(a.rm, **({"device": a.device} if a.rm == "old_aime_reference" else {}))
    if adapter.label != "MAIN":
        if not (a.smoke and a.tag.startswith("SMOKE_")):
            raise SystemExit(f"refusing RM {adapter.name} (label {adapter.label}): only a MAIN RM may train the "
                             "study arms; use --smoke and a SMOKE_ tag for plumbing tests")
    if adapter.label == "MAIN":
        if not a.rm_freeze:
            raise SystemExit("a MAIN RM needs --rm-freeze <FREEZE.json> from rm_validation.py (validated and frozen)")
        import rm_validation
        bad = rm_validation.verify_freeze(adapter, a.rm_freeze)
        if bad:
            raise SystemExit("RM differs from its FREEZE.json: " + "; ".join(bad))
    if a.allow_source_drift and not a.tag.startswith("SMOKE_"):
        raise SystemExit("--allow-source-drift is for SMOKE_ runs only")
    if Path(a.tag).name != a.tag:
        raise SystemExit("tag must be a plain name")
    tnft = Path(a.tnft_root).resolve()
    cfg = resolve(a.arm, a.lr, a.seed, a.updates, adapter, tnft, a.allow_source_drift)
    resolved = Path(a.resolved_dir) / f"{a.tag}.json"
    write_resolved(cfg, resolved, a.resume)
    train_mod = import_train(tnft)
    pool_info = ensure_train_instr_pool(Path(train_mod.GCCA))
    bridge = install(train_mod, adapter, cfg["duration"], a.arm)
    out = tnft / "results" / a.tag
    out.mkdir(parents=True, exist_ok=True)
    side = out / "study10s_reward.json"
    side_obj = {"adapter": adapter.info(), "bridge": "whole-clip scalar broadcast to ceil(duration) bins, mask all True",
                "train_py_reward_flag": "aime (argparse placeholder only; make_reward replaced)",
                "resolved_config": str(resolved), "wrapper": cfg["wrapper"], "train_prompts": pool_info}
    if side.exists() and a.resume and json.loads(side.read_text())["adapter"] != json.loads(json.dumps(side_obj["adapter"], default=str)):
        raise RuntimeError("--resume with a different reward adapter")
    side.write_text(json.dumps(side_obj, indent=1, default=str), encoding="utf-8")
    args = ["train.py", "--config", str(resolved), "--method", METHOD[a.arm], "--reward", "aime", "--tag", a.tag,
            "--validation-prompts", "0", "--placebo", "none"]
    if a.resume:
        args.append("--resume")
    if a.fork_from:
        args += ["--fork-from", a.fork_from]
    if a.stop_after is not None:
        args += ["--stop-after", str(a.stop_after)]
    if a.milestones:
        args += ["--milestones", *map(str, a.milestones)]
    if a.deadline_epoch is not None:
        args += ["--deadline-epoch", str(a.deadline_epoch)]
    old_argv = sys.argv
    sys.argv = args
    try:
        train_mod.main()
    finally:
        sys.argv = old_argv
    return {"out": out, "bridge_calls": bridge.calls, "resolved": resolved}


if __name__ == "__main__":
    main()
