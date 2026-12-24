"""dev_screen collapse guard, implemented exactly as pre-registered in prereg/SCREEN_GUARD_PREREG_2026-12-16.md
(sha256 3c6548b10315ca15224d63766153c01155fa037d163c459cbc13509c5e47c532, written 2026-12-16 ~11:20 +08 before any
Track A screening run existed).  One deterministic function, guard(); pure Python (no numpy), so the controller tick,
run_job and the tests compute the same value.

Inputs: per-clip rows of gen10.py (k = 0, dev_screen_instr, 78 prompts) of one screening run and of the A0 reference, each
{example_id: {"trailing_silent_seconds", "silence_fraction", "clipping_ratio"}} as gen10.audio_metrics writes them
(code/gen10.py:136-148; prereg "Inputs").  Pairing is by prompt over the pinned id list.
guard_ok = False if ANY of (prereg "Rule", items 1-5):
  1 mean over prompts of (run - A0) trailing_silent_seconds        > 0.50
  2 share(run tss >= 3) - share(A0 tss >= 3)                         > 0.10
  3 mean of (run - A0) silence_fraction                              > 0.05
  4 mean of (run - A0) clipping_ratio                                > 0.001
  5 any quantity missing or non-finite for any of the 78 pairs, or fewer than 78 pairs (fail-closed)
Point estimates only (no CI, no tuning).
"""
import math

PREREG_SHA256 = "3c6548b10315ca15224d63766153c01155fa037d163c459cbc13509c5e47c532"
N_PAIRS = 78
KEYS = ("trailing_silent_seconds", "silence_fraction", "clipping_ratio")
TAIL_MEAN_MAX = 0.50          # rule 1 (s)
PREVALENCE_SECONDS = 3        # rule 2: a clip "ends in >= 3 s of silence"
PREVALENCE_MAX = 0.10         # rule 2
SILENCE_MAX = 0.05            # rule 3
CLIPPING_MAX = 0.001          # rule 4


def _number(x):
    return type(x) in (int, float) and math.isfinite(x)


def guard(run, ref, ids):
    """Returns {"guard_ok": bool, "reasons": [...], "stats": {...}}; never raises on bad input (fail-closed)."""
    reasons, stats = [], {"pairs": 0}
    ids = list(ids) if isinstance(ids, (list, tuple)) else []
    if len(ids) != N_PAIRS or len(set(ids)) != N_PAIRS:
        reasons.append(f"rule 5: {len(ids)} distinct pinned ids, expected {N_PAIRS}")
    if not isinstance(run, dict) or not isinstance(ref, dict):
        return {"guard_ok": False, "reasons": reasons + ["rule 5: rows are not mappings"], "stats": stats}
    bad = []
    for ident in ids:
        a, b = run.get(ident), ref.get(ident)
        if not isinstance(a, dict) or not isinstance(b, dict) or \
                not all(_number(a.get(k)) and _number(b.get(k)) for k in KEYS):
            bad.append(ident)
    stats["pairs"] = len(ids) - len(bad)
    if bad:
        reasons.append(f"rule 5: {len(bad)} of {len(ids)} pairs miss a quantity or are non-finite (first {bad[:3]})")
    if reasons:
        return {"guard_ok": False, "reasons": reasons, "stats": stats}
    n = len(ids)
    d = {k: math.fsum(run[i][k] - ref[i][k] for i in ids) / n for k in KEYS}
    prev_run = sum(run[i]["trailing_silent_seconds"] >= PREVALENCE_SECONDS for i in ids) / n
    prev_ref = sum(ref[i]["trailing_silent_seconds"] >= PREVALENCE_SECONDS for i in ids) / n
    stats.update(mean_diff_trailing_silent_seconds=d["trailing_silent_seconds"],
                 prevalence_run=prev_run, prevalence_a0=prev_ref, prevalence_diff=prev_run - prev_ref,
                 mean_diff_silence_fraction=d["silence_fraction"], mean_diff_clipping_ratio=d["clipping_ratio"])
    checks = ((1, d["trailing_silent_seconds"], TAIL_MEAN_MAX, "tail silence"),
              (2, prev_run - prev_ref, PREVALENCE_MAX, "tail-silence prevalence"),
              (3, d["silence_fraction"], SILENCE_MAX, "global silence"),
              (4, d["clipping_ratio"], CLIPPING_MAX, "clipping"))
    for rule, value, limit, name in checks:
        if not math.isfinite(value) or value > limit:
            reasons.append(f"rule {rule} ({name}): {value!r} > {limit}")
    return {"guard_ok": not reasons, "reasons": reasons, "stats": stats,
            "thresholds": {"tail_mean": TAIL_MEAN_MAX, "prevalence_seconds": PREVALENCE_SECONDS,
                           "prevalence": PREVALENCE_MAX, "silence": SILENCE_MAX, "clipping": CLIPPING_MAX},
            "prereg_sha256": PREREG_SHA256}
