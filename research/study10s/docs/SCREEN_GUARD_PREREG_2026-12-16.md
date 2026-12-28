# dev_screen collapse guard: numeric margins (pre-registered 2026-12-16 ~11:20 +08)

Written by Claude (main session) before any Track A LR-screening run existed. No screening generation or score had been
produced. This file fills the gap named in TRAINING_PREP.md:132 and FAIR_COMPARISON_SPEC.md §4.1: the guard was defined
by name, but no numbers had been written down. The guard is not omitted; this is its first numeric version.

## Inputs

- **Clips.** One clip per prompt (k = 0) from each screening run's final screening checkpoint, on the 78 dev_screen_instr prompts. The A0 reference uses the same prompts, the same generation seeds `seed_for("study10s", id, 0)` and the same sampler settings. Pairing is by prompt.
- **Per-clip quantities**, exactly as `code/gen10.py:138-139` computes them:

| quantity | definition |
|---|---|
| `trailing_silent_seconds` | integer count of final 1-s blocks with RMS < 1e-3 |
| `silence_fraction` | share of samples with \|x\| < 1e-4 |
| `clipping_ratio` | share of samples with \|x\| ≥ 1 |

## Rule (deterministic; point estimates, no tuning)

`guard_ok = False` if ANY of the following holds. Otherwise `guard_ok = True`.

1. **Tail silence.** mean over prompts of (run − A0) `trailing_silent_seconds` > 0.50 s. This is the same 0.50 s scale as the 30-s controller's tail-silence gate, `after10/gates.py:65,68`.
2. **Tail-silence prevalence.** share of run clips with `trailing_silent_seconds` ≥ 3, minus the same share for A0, > 0.10.
3. **Global silence.** mean of (run − A0) `silence_fraction` > 0.05.
4. **Clipping.** mean of (run − A0) `clipping_ratio` > 0.001.
5. **Fail-closed.** Any of the quantities is missing or non-finite for any of the 78 pairs, or fewer than 78 pairs exist.

## Why these values

- They target audible collapse: half a second more silence on average, 10 % more clips ending in ≥ 3 s of silence, 5 % more near-silent samples, or 0.1 % clipped samples.
- They are deliberately loose, so the guard removes broken runs and does not do model selection. Selection stays with `screen_rules.select_lr`: paired ΔM3, ties broken toward the smaller lr.
- They were chosen without any Track A screening data.

## Other open points settled at the same time (Phase 22 build notes N1–N9)

| note | decision |
|---|---|
| N1 | Trained-checkpoint dev_panel_instr generation uses k = 0..15, the same protocol as A0 (needed for the diversity flag). |
| N2 | The u160 checkpoint is evaluated on dev_panel_instr before the 160 → 640 fork. DEGENERATE at u160 means the formal item is not launched. |
| N3 | The formal checkpoints are u160 and u640 only. |
| N4 | A new A0 dev_screen reference item (78 prompts, k = 0). |
| N5 | A new panel kind whose checkpoint is resolved at launch from the predecessor's outcome and re-hashed by run_job. |
| N6 | MQAScore is omitted from Phase 22; a 10-s MQAScore pipeline is separate later work. |
| N7 | The probe-set deviation report is not part of selection. Report it as not done in Phase 22. |
| N8 | The selection is computed in the controller tick through the venv python (CPU subprocess), then re-derived by run_job at formal launch. |
| N9 | An incomplete screen grid stops that arm with the reason "screen grid incomplete". There is no automatic retry and no selection from a partial grid. |
