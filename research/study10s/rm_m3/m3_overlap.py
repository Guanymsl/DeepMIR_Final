"""Prompt overlap between Robust_RM M3's data (study/split_manifest.json at commit 087c9469) and the 10-s study
prompt pools (instrumental splits v2: train_instr, dev_screen_instr, dev_panel_instr).

COUNTS ONLY. No caption or prompt text is printed or written; the output JSON holds counts, split sizes and the
sha256 of each id list (checked against study10s_instrumental_splits_v2.json).

match kinds
  exact       byte-identical string
  normalized  NFKC, lower-case, every non-alphanumeric run -> one space, stripped
usage: python m3_overlap.py [--repo <Robust_RM checkout>] [--out <json>]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
S10 = HERE.parent
B = S10.parent
INSTR = S10 / "data_private/instrumental"


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).lower()
    return re.sub(r"[\W_]+", " ", s).strip()


def ids_sha(ids):
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()


def seed_for(*items):  # identical to code/splits10.py:seed_for (= scripts/train.py:seed_for)
    return int(hashlib.sha256(':'.join(map(str, items)).encode()).hexdigest()[:8], 16) % (2**31 - 1)


def study_pools():
    spl = json.loads((INSTR / "v2/study10s_instrumental_splits_v2.json").read_text(encoding="utf-8"))
    pt = json.loads((INSTR / "policy_train_private.json").read_text(encoding="utf-8"))
    ge = json.loads((INSTR / "gradient_eval_private.json").read_text(encoding="utf-8"))
    dpt = json.loads((INSTR / "v2/dec_policy_train.json").read_text(encoding="utf-8"))["decisions"]
    dge = json.loads((INSTR / "v2/dec_gradient_eval.json").read_text(encoding="utf-8"))["decisions"]
    cap = {r["example_id"]: r["caption"] for r in pt + ge}
    train = [r["example_id"] for r in pt if not dpt[r["example_id"]]["requires_voice"]]
    panel = list(spl["dev_panel_instr_ids"])
    screen = [r["example_id"] for r in ge if not dge[r["example_id"]]["requires_voice"] and r["example_id"] not in set(panel)]
    pools = {"train_instr": train, "dev_screen_instr": screen, "dev_panel_instr": panel}
    check = {}
    for k, ids in pools.items():
        want = spl["sha256_ids"][k]
        got = {"in_order": ids_sha(ids), "sorted": ids_sha(sorted(ids)),
               "seed_for_weekend_validation_order": ids_sha(sorted(ids, key=lambda i: seed_for("weekend_validation", i)))}
        check[k] = {"n": len(ids), "expected_n": spl["counts"][k],
                    "sha256_matches": want in got.values(), "matched_by": [m for m, v in got.items() if v == want]}
    return pools, cap, check, spl["version"]


def rm_prompts(repo: Path):
    man = json.loads((repo / "study/split_manifest.json").read_text(encoding="utf-8"))
    groups = {}
    for p in man["pairs"]:
        groups.setdefault(f"{p['dataset']}:{p['split']}", []).append(p["prompt"])
    groups["M3_training_and_validation (MusicArena train+validation)"] = (
        groups.get("MusicArena:train", []) + groups.get("MusicArena:validation", []))
    return groups, hashlib.sha256((repo / "study/split_manifest.json").read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=str(B / "robust_rm_m3/repo"))
    ap.add_argument("--out", default=str(S10 / "results_private/m3/v2/overlap_counts.json"))
    a = ap.parse_args()
    pools, cap, check, version = study_pools()
    groups, man_sha = rm_prompts(Path(a.repo))
    res = {"study_splits_version": version, "split_check": check, "rm_split_manifest_sha256": man_sha,
           "rm_groups": {}, "note": "counts only; no prompt text stored. A study prompt counts once if it matches "
                                    "any prompt of the RM group. Empty RM prompts are ignored."}
    for g, prompts in groups.items():
        ex = {p for p in prompts if p.strip()}
        nm = {norm(p) for p in ex if norm(p)}
        row = {"n_pairs": len(prompts), "n_unique_prompts": len(ex), "n_empty_prompts": sum(not p.strip() for p in prompts)}
        for k, ids in pools.items():
            caps = [cap[i] for i in ids]
            row[k] = {"n_study_prompts": len(caps),
                      "exact_matches": sum(c in ex for c in caps),
                      "normalized_matches": sum(norm(c) in nm for c in caps)}
        res["rm_groups"][g] = row
    # sanity: the normaliser does merge trivially different strings (self-test on synthetic strings only)
    assert norm("A  Piano, solo!") == norm("a piano solo") and norm("x") != norm("y")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({"split_check": check,
                      "summary": {g: {k: (v[k]["exact_matches"], v[k]["normalized_matches"]) for k in pools}
                                  for g, v in res["rm_groups"].items()}}, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
