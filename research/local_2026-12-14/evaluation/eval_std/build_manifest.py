"""Build results/manifest.csv from the audio that exists locally (paths stored relative to EVAL_BASE).

Sets:
  regen2560 : laptop regenerations of 40 fixed development prompts (the development list, first 300 candidates only), training
              seeds 42 and 45, arms base / A3 / A6 / B1 (s42) and base / A3 / A6 / A6_perm (s45), 2560-sample budget.
  pair320 / pair1280 : Codex's 24-prompt paired Audiobox sets. No captions are stored with them. The arm and the
              training seed come from each clip's sidecar checkpoint name, NOT from the folder name: in
              R0_s50_switch_1280 the folder switch_vs_fixed_A6/A6 holds the A6->A3 switch (lambda annealed to 0 at
              update 160) model and switch_vs_fixed_A6/A3 holds fixed A6 (checked 12-14 against Codex's triplet file).
  cf        : the 80 regen base clips under every transform in core.TRANSFORMS.
On the cluster, Codex adds rows with the same columns for every arm, seed and milestone (see EVALUATION_PROTOCOL.md).
"""
import csv
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core  # noqa: E402

COLS = ["uid", "set", "budget", "arm", "training_seed", "example_id", "generation_seed", "transform", "caption", "path"]
ARM = {"base": "A0", "budget2560_A3": "A3", "budget2560_A6": "A6", "budget2560_A6_perm": "A6_perm",
       "budget2560_B1": "B1"}


def pair_arm(sidecar):
    """(arm, training_seed) from the checkpoint name recorded in a pair-set sidecar."""
    ck = sidecar.get("checkpoint", "")
    if "_to_a3" in ck:
        m = re.search(r"_s(\d+)_", ck)
        return "A6to3_switch", (m.group(1) if m else "")
    m = re.search(r"_(A3|A6)_s(\d+)", ck)
    assert m, "unrecognised checkpoint name in pair-set sidecar"
    return m.group(1), m.group(2)


def rel(p):
    return Path(p).resolve().relative_to(core.BASE.resolve()).as_posix()


def main(out=core.ROOT / "results/manifest.csv"):
    rows = []
    regen = core.TNFT / "results/laptop_regen"
    for sd in ("s42_30s", "s45_30s"):
        seed = sd[1:3]
        for d in sorted((regen / sd).iterdir()):
            if not d.is_dir():
                continue
            for w in sorted(d.glob("*.wav")):
                m = json.loads(w.with_suffix(".json").read_text(encoding="utf-8"))
                assert m["example_id"] == w.stem
                base = dict(budget=0 if d.name == "base" else 2560, arm=ARM[d.name], training_seed=seed,
                            example_id=w.stem, generation_seed=m["generation_seed"], caption=m["caption"],
                            path=rel(w))
                rows.append(dict(base, set="regen2560", transform="orig"))
                if d.name == "base":
                    rows += [dict(base, set="cf", arm=t, transform=t) for t in core.TRANSFORMS]
    ab = core.BASE / "codex_independent_audit/takeover_2026-12-12/audiobox_local"
    for d in sorted(ab.glob("R*_*")):
        for arm_dir in sorted(p for p in d.rglob("A*") if p.is_dir()):
            budget = int(d.name.rsplit("_", 1)[1])
            for w in sorted(arm_dir.glob("*.wav")):
                m = json.loads(w.with_suffix(".json").read_text(encoding="utf-8"))
                arm, seed = pair_arm(m)
                rows.append(dict(set=f"pair{budget}:{d.name}", budget=budget, arm=arm, training_seed=seed,
                                 example_id=w.stem, generation_seed=m.get("generation_seed", ""), transform="orig",
                                 caption="", path=rel(w)))
    for r in rows:
        r["uid"] = core.uid(r["path"], r["transform"])
    assert len({(r["set"], r["uid"]) for r in rows}) == len(rows)  # cf/orig shares the cache entry of the base row
    out.parent.mkdir(exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, COLS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    from collections import Counter
    print(len(rows), dict(Counter(r["set"].split(":")[0] for r in rows)))


if __name__ == "__main__":
    main()
