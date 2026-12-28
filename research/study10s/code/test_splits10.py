"""Tests of splits10 (instrumental v2 splits) and its pins.  The full rebuild test needs GCCA_ROOT (prompt manifests)."""
import hashlib
import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).parent))
import splits10 as s

GCCA = os.environ.get("GCCA_ROOT")
PUBLIC = json.loads((Path(__file__).resolve().parents[1] / "results" / "SPLITS_MANIFEST_instr_v2_public.json").read_text(encoding="utf-8"))


def test_seed_matches_train_py():
    # scripts/train.py:seed_for uses the same sha256 rule
    assert s.seed_for("a", 1) == int(hashlib.sha256(b"a:1").hexdigest()[:8], 16) % (2**31 - 1)


def test_panel_is_bon_k0():
    assert s.gen_seed("x", 0) == s.seed_for("study10s", "x", 0) and s.gen_seed("x", 0) != s.gen_seed("x", 1)


def test_final_is_never_loaded():
    for name in ("frozen_candidate_list", "frozen_candidate_list.json", "../prompts/frozen_candidate_list"):
        try:
            s.load("/nonexistent", name)
        except PermissionError:
            continue
        raise AssertionError("final test set must be refused")


def test_pins_agree_with_the_public_manifest():
    assert s.PINNED_SHA256 == PUBLIC["sha256_ids_ordered"]
    assert s.COUNTS == {k: PUBLIC["counts"][k] for k in s.COUNTS}


def test_filter_is_pinned_and_loadable():
    f = s.instrumental_filter()
    assert f.VERSION == s.FILTER_VERSION == "instrumental_filter_v2"
    got = hashlib.sha256((Path(s.__file__).parent / "instrumental_filter.py").read_bytes()).hexdigest()
    assert got in (s.FILTER_SHA256, s.FILTER_SHA256_PUBLIC)


def test_splits_rebuild(gcca=GCCA):
    if not gcca:
        print("SKIP test_splits_rebuild (set GCCA_ROOT)")
        return
    b = s.build(gcca, verify=True)
    assert {k: len(v) for k, v in b.items()} == s.COUNTS
    assert not ({p["ytid"] for p in b["train_instr"]} & {p["ytid"] for p in b["dev_panel_instr"] + b["dev_screen_instr"]})


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f()
            print("PASS", n)
