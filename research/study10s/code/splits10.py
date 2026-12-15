"""Fixed prompt splits and generation seeds for the 10-s study (A0 / A3 / A1 / Best-of-N).

Splits (all MusicCaps rows from the GCCA manifests; nothing here is new data):
  train      : policy_train (all rows)                     -> RL rollouts for A3 / A1
  dev_panel  : first 20 of gradient_eval ordered by seed_for("weekend_validation", id)
               (= the first 20 of the 30-s "dev24" panel, so the 10-s and 30-s panels share prompts)
  dev_screen : the rest of gradient_eval (220)             -> learning-rate screening, RM checks
  final_test : frozen_candidate_list items 301-600         -> FROZEN. This module never opens that file;
               it only records the name. Opening it needs an explicit decision by the user.
Seeds: gen_seed(example_id, k) = seed_for("study10s", example_id, k); k = 0 is the evaluation panel
seed, k = 0..15 is the Best-of-N candidate pool (so N = 1 with k = 0 equals the panel clip).

Phase 17 fixes (2026-12-15): the frozen-set guard and the overlap check were `assert`s (removed under python -O);
they now raise.  load() takes only the two allowed manifest names, so no spelling of the frozen file can pass.
The split id lists are pinned by the sha256 values of docs/SPLITS_MANIFEST.json (build(verify=True)).
"""
import hashlib, json, sys
from pathlib import Path

DEV_PANEL_N = 20
BON_K = 16
FROZEN = "frozen_candidate_list"
ALLOWED = ("policy_train", "gradient_eval")
PINNED_SHA256 = {  # sha256("\n".join(example_ids)) per split, from docs/SPLITS_MANIFEST.json (study10s_splits_v1)
    "train": "f62697221afab4180dc7e4b736dc262d1d60f6ff83b6b5d840d577fdddd5bcfb",
    "dev_panel": "1e1061426facce7b960f291d988878eb7cfdeed0cd8bd9670f9e7d16332c7592",
    "dev_screen": "792854360c586fe65a9eb2e575003b256c202136a67029a8e40a2748efab8364",
}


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


def build(gcca, verify=False):
    train, dev = load(gcca, "policy_train"), load(gcca, "gradient_eval")
    if {p["ytid"] for p in train} & {p["ytid"] for p in dev}:
        raise ValueError("train/dev overlap")
    order = sorted(dev, key=lambda p: seed_for("weekend_validation", p["example_id"]))
    out = {"train": train, "dev_panel": order[:DEV_PANEL_N], "dev_screen": order[DEV_PANEL_N:]}
    if verify:
        for k, v in out.items():
            if ids_sha256(v) != PINNED_SHA256[k]:
                raise ValueError(f"split {k} differs from the pinned study10s_splits_v1 manifest")
    return out


def manifest(gcca):
    s = build(gcca)
    ids = {k: [p["example_id"] for p in v] for k, v in s.items()}
    return {"version": "study10s_splits_v1", "duration_s": 10,
            "counts": {k: len(v) for k, v in ids.items()},
            "sha256_ids": {k: hashlib.sha256("\n".join(v).encode()).hexdigest() for k, v in ids.items()},
            "dev_panel_ids": ids["dev_panel"],
            "seed_rule": 'seed_for("study10s", example_id, k); panel k=0; Best-of-N pool k=0..15',
            "final_test": {"source": "frozen_candidate_list.json items 301-600", "status": "frozen, unopened"}}


if __name__ == "__main__":
    print(json.dumps(manifest(sys.argv[1]), indent=1, ensure_ascii=False))
