"""Phase II shared helpers. Reuses the overnight helpers (audio IO, RM scorer, LUFS, captions)
read-only and adds: the full local clip registry (development prompts only), a GPU guard for
owner 'claude-phase2', and resource logging into this directory."""
import json
import sys
import time
from pathlib import Path

import numpy as np

P2 = Path(__file__).resolve().parents[1]
B = P2.parent
sys.path.insert(0, str(B / "overnight_local_2026-12-13/scripts"))
sys.path.insert(0, str(P2 / "runner"))
import common as C  # noqa: E402
from jobkit import hb, finish  # noqa: E402,F401

RES = P2 / "results"
CACHE = P2 / "cache"
CACHE.mkdir(exist_ok=True)
AUD = B / "codex_independent_audit/takeover_2026-12-12/audiobox_local"
DEV_IDS = set(json.loads((B / "codex_independent_audit/takeover_2026-12-12/development_ids.json").read_text(encoding="utf-8")))
# Codex's 1280/320 milestone audio uses the training-time validation pool gradient_eval.json (240 ids),
# a separate manifest from final_eval_candidates; all 24 ids used locally are in it (checked 10:31).
VAL_IDS = {x["example_id"] for x in json.loads((B / "gcca_experiment/data/manifests/prompts/gradient_eval.json").read_text(encoding="utf-8"))}
ALLOWED = DEV_IDS | VAL_IDS
OWNER = "claude-phase2"
read, write, SR, lufs, load_wav, captions, gpu_status = C.read, C.write, C.SR, C.lufs, C.load_wav, C.captions, C.gpu_status

# (set, seed, arm) -> directory. Codex's s50 triplet folder names are pairwise; see README there:
# switch_vs_fixed_A6/A6 holds the switch arm (checkpoint a6_to_a3), switch_vs_fixed_A6/A3 the fixed A6.
CODEX_SETS = {
    ("R0_1280", "s42", "A3"): AUD / "R0_existing_1280/A3",
    ("R0_1280", "s42", "A6"): AUD / "R0_existing_1280/A6",
    ("s50_1280", "s50", "A3"): AUD / "R0_s50_switch_1280/switch_vs_fixed_A3/A3",
    ("s50_1280", "s50", "A6"): AUD / "R0_s50_switch_1280/switch_vs_fixed_A6/A3",
    ("s50_1280", "s50", "switch"): AUD / "R0_s50_switch_1280/switch_vs_fixed_A6/A6",
    ("R2_320", "r2", "A3"): AUD / "R2_existing_320/A3",
    ("R2_320", "r2", "A6"): AUD / "R2_existing_320/A6",
    ("R2lr_320", "r2lr", "A3"): AUD / "R2_lower_lr_pair_320/A3",
    ("R2lr_320", "r2lr", "A6"): AUD / "R2_lower_lr_pair_320/A6",
}
REGEN_ARMS = {"s42": ("base", "A3", "A6", "B1"), "s45": ("base", "A3", "A6", "A6_perm")}


def registry():
    """All local development clips: dicts with set, seed, arm, id, path, r (RM per second) or None."""
    rows = []
    rec = C.recorded_r()
    for seed, arms in REGEN_ARMS.items():
        for arm in arms:
            label = arm if arm == "base" else f"budget2560_{arm}"
            for p in sorted((C.REGEN / f"{seed}_30s" / label).glob("*.wav")):
                r = rec.get((f"{seed}_30s", label, p.stem))
                rows.append({"set": "regen2560", "seed": seed, "arm": arm, "id": p.stem, "path": str(p),
                             "r": None if r is None else [float(v) for v in r]})
    for (s, seed, arm), d in CODEX_SETS.items():
        for p in sorted(d.glob("*.wav")):
            side = json.loads(p.with_suffix(".json").read_text(encoding="utf-8"))
            rows.append({"set": s, "seed": seed, "arm": arm, "id": p.stem, "path": str(p), "r": side["r"],
                         "clap_c10": side.get("CLAP_center10s"), "clap_win": side.get("CLAP_windows"),
                         "tsil": side.get("trailing_silent_seconds")})
    bad = [r["id"] for r in rows if r["id"] not in ALLOWED]
    if bad:
        raise ValueError(f"non-development clip ids present: {bad[:3]}")
    return rows


class Yield(Exception):
    pass


_last = [0.0]


def guard(tag, every=30.0):
    """Owner must be claude-phase2 (taken by the runner). Cool at >=83C, stop at >=88C."""
    hb(tag)
    if time.time() - _last[0] < every:
        return
    _last[0] = time.time()
    lock = read(C.LOCK) if C.LOCK.exists() else {}
    if lock.get("owner") != OWNER:
        raise Yield(f"lock owner is {lock.get('owner')}")
    s = gpu_status()
    with open(P2 / "RESOURCE_USAGE.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "tag": tag, **s}) + "\n")
    if s["other_mib"] > 300:
        raise Yield(f"another process holds {s['other_mib']} MiB")
    if s["temp"] >= 88:
        raise RuntimeError(f"GPU {s['temp']}C")
    while s["temp"] >= 83:
        hb(f"{tag} cooling {s['temp']}C")
        time.sleep(30)
        s = gpu_status()


def ci(x, n=4000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    b = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return [float(x.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
