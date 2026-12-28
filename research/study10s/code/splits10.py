"""Fixed prompt splits and generation seeds for the 10-s study, instrumental filter v2 (phase 22, Track A).

Phase 22 = the phase-19 splits10 (bundle study10s_instr_fill_v1) with the filter changed from instrumental_filter_v1 to
instrumental_filter_v2 (f9a83b7c, the filter train10.py v2 and score_dir.py already use; study10s_instrumental_splits_v2):
  dev_panel_instr  : first 20 gradient_eval prompts, in seed_for("weekend_validation", id) order, that do not ask for voice
                     under filter v2 (ids 054ff506..., the same 20 as under v1)
  dev_screen_instr : the remaining non-voice gradient_eval prompts in the same order (78 under v2; v1 had 80)
  train_instr      : non-voice policy_train prompts in their original order (1314; training only, never generated here)
A caption that asks for voice is excluded, never rewritten.  frozen_candidate_list is never opened (name recorded only).
Seeds: gen_seed(example_id, k) = seed_for("study10s", example_id, k); k = 0 is the panel / screening clip.
Every id list is pinned by sha256("\\n".join(ids)) (study10s_instrumental_splits_v2.json sha256_ids); build(verify=True)
raises on any difference.
"""
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

DEV_PANEL_N = 20
FROZEN = "frozen_candidate_list"
ALLOWED = ("policy_train", "gradient_eval")
FILTER_SHA256 = "f9a83b7caf35ddf456b05a747ac3c52d3e83038860d6a2a1fdf34b7df134a3e6"   # instrumental_filter_v2
FILTER_VERSION = "instrumental_filter_v2"
# public copy of instrumental_filter.py: frozen holdout filename replaced by a placeholder, logic identical
FILTER_SHA256_PUBLIC = "e4361ae38e236dd2cadc5c0ea3103add54d57a88c9b7c87ee0444b73fe9cafa9"
PINNED_SHA256 = {   # study10s_instrumental_splits_v2.json (sha256 d09063ac...) sha256_ids
    "dev_panel_instr": "054ff506e154c39a7052ddf87aa618c730dcee70903f0c12eec28a2fc8512a16",
    "dev_screen_instr": "a41683cc915bb474a95646833c601c9bac516d4799bfec6b2ec611805542d196",
    "train_instr": "0999dc1c8184a83f65a98f4c5ec16e1786c296d024acd0ba102e432c2acfdea3",
}
COUNTS = {"dev_panel_instr": 20, "dev_screen_instr": 78, "train_instr": 1314}


def seed_for(*items):  # identical to scripts/train.py:seed_for
    return int(hashlib.sha256(':'.join(map(str, items)).encode()).hexdigest()[:8], 16) % (2**31 - 1)


def gen_seed(example_id, k):
    return seed_for("study10s", example_id, k)


def load(gcca, name):
    if FROZEN in str(name):
        raise PermissionError("final test set is frozen; never loaded here")
    if name not in ALLOWED:
        raise ValueError(f"unknown prompt manifest {name!r}; allowed: {ALLOWED}")
    return json.loads((Path(gcca) / "data/manifests/prompts" / f"{name}.json").read_text(encoding="utf-8"))


def ids_sha256(rows):
    return hashlib.sha256("\n".join(p["example_id"] for p in rows).encode()).hexdigest()


def instrumental_filter():
    """instrumental_filter.py of this folder, refused unless it is the pinned instrumental_filter_v2."""
    path = Path(__file__).resolve().parent / "instrumental_filter.py"
    if hashlib.sha256(path.read_bytes()).hexdigest() not in (FILTER_SHA256, FILTER_SHA256_PUBLIC):
        raise ValueError("instrumental_filter.py differs from the pinned instrumental_filter_v2")
    spec = importlib.util.spec_from_file_location("instrumental_filter_v2", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if mod.VERSION != FILTER_VERSION:
        raise ValueError(f"filter version {mod.VERSION!r}")
    return mod


def build(gcca, verify=False):
    train, dev = load(gcca, "policy_train"), load(gcca, "gradient_eval")
    if {p["ytid"] for p in train} & {p["ytid"] for p in dev}:
        raise ValueError("train/dev overlap")
    order = sorted(dev, key=lambda p: seed_for("weekend_validation", p["example_id"]))
    f = instrumental_filter()
    dev_instr = [p for p in order if not f.classify(p["caption"])["requires_voice"]]
    out = {"dev_panel_instr": dev_instr[:DEV_PANEL_N], "dev_screen_instr": dev_instr[DEV_PANEL_N:],
           "train_instr": [p for p in train if not f.classify(p["caption"])["requires_voice"]]}
    if verify:
        for k, v in out.items():
            if ids_sha256(v) != PINNED_SHA256[k] or len(v) != COUNTS[k]:
                raise ValueError(f"split {k} differs from the pinned study10s_instrumental_splits_v2 manifest")
    return out


if __name__ == "__main__":
    s = build(sys.argv[1], verify=True)
    print(json.dumps({k: {"n": len(v), "sha256_ids": ids_sha256(v)} for k, v in s.items()}, indent=1))
