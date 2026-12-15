import os, sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import splits10 as s

GCCA = Path(os.environ.get("GCCA_ROOT") or Path(__file__).resolve().parents[2] / "gcca_experiment")

def test_seed_matches_train_py():
    # scripts/train.py:seed_for uses the same sha256 rule
    assert s.seed_for("a", 1) == int(__import__("hashlib").sha256(b"a:1").hexdigest()[:8], 16) % (2**31 - 1)

def test_panel_is_bon_k0():
    assert s.gen_seed("x", 0) == s.seed_for("study10s", "x", 0) and s.gen_seed("x", 0) != s.gen_seed("x", 1)

def test_final_is_never_loaded():
    for name in ("frozen_candidate_list", "frozen_candidate_list.json", "../prompts/frozen_candidate_list"):
        try: s.load("/nonexistent", name)
        except PermissionError: continue
        raise AssertionError("final test set must be refused")

def test_splits(gcca=GCCA):
    m = s.manifest(gcca)
    assert m["counts"]["dev_panel"] == 20 and m["counts"]["dev_panel"] + m["counts"]["dev_screen"] == 240
    b = s.build(gcca, verify=True)
    assert not ({p["ytid"] for p in b["train"]} & {p["ytid"] for p in b["dev_panel"] + b["dev_screen"]})

if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"): f(); print("PASS", n)
