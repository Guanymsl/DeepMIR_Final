# P3E (Phase 3 Extension) — implementation notes

Branch `codex/x-p3ext`. Nothing here ran on a GPU; no P3E number exists. Rules: `P3E_PREREG.md`. Paths relative to `expr4/`.

## Files

| file | role |
|---|---|
| `ext/p3e.py` (new) | R3 reward, `P3ETrainer`, extended config, fork, train / gate / ckpt-eval / test / test-stats handlers |
| `ext/p3e_matched.py` (new) | `p3e_matched` analysis item (CPU, analysis only) |
| `ext/p3e_make_yaml.py` (new) | generator of the 102 `ext/experiments/P3E_*.yaml` |
| `ext/run_ext.py` | 7 handler entries + `TRAINER_CODE` entries (only P3E item types record P3E code) |
| `tests/test_phase3_ext.py` (new) | 15 tests (CPU fake policy; static YAML checks) |

Unchanged on purpose: `ext/p3_math.py`, `p3_train.py`, `p3_eval.py`, `p3_reward.py`, `p3_metrics.py`, `train_variant.py`, every `P3_*` /
`P3X_*` YAML. Consequence: the Phase 3 `TRAINER_CODE` digests, trainer code records and train fingerprints of the deployed items do
not move, so their resume checks keep passing. `ext/run_ext.py` is in `CODE_FILES`, so every item's `code_sha256` changes when it is
edited — the normal per-wave effect of registering handlers.

## Design points

- **R3 without touching p3_math / p3_train.** `p3e.arm_reward` delegates to the original function for R0-R2 and returns `z_ab` for R3.
  `P3ETrainer` wraps the two calls that use `p3_math.arm_reward` (`_batch_rewards`, `_make_gdiag_batch`) in a scoped patch of that
  module attribute (restored in `finally`). Test: R0/R1/R2 through `P3ETrainer` give an identical state digest, log rewards and NFT
  weights as through `P3Trainer`; the original function still refuses R3.
- **Extended config** (`resolve_ext`): `rounds` 200, `prompt_order: repeat`, checkpoints and round lists extended; `resolve_base`
  (R3 S1-S3) is exactly `p3_train.resolve_train`. Test: `_resolve` with the original arguments reproduces `P3.resolve_train`
  byte-for-byte (R0-R2, seeds 42/43); ext vs base differ only in `rounds`, `checkpoint_rounds`, `ext.prompt_order`, `ext.changed`
  (bookkeeping list) and the three `ext.p3` round lists; formal DDPO / NFT and `P2_Q4_modern_highstrong_s42` still resolve to the
  gold fingerprints.
- **Fork** (`fork_run`): see PREREG §3. `payload_digest` hashes tensors / arrays / scalars recursively; the four migrated fields are
  excluded; the digest must match before / after migration and after re-reading the written file. The source tree manifest
  (path, size, mtime_ns, sha256) is compared before and after. The destination is built as `<run>.forking` and renamed.
- **Trainer code record.** `P3ETrainer._code_record` = Phase 3 record + `ext/p3e.py`; `full_code_record()` computes the same dict
  without a trainer (test asserts equality). A fork therefore expects `code_diff ⊆ {ext/p3e.py}` against the original run;
  anything else (e.g. a later edit of `train_variant.py` deployed in between) fails the fork on purpose.
- **Gates** are CPU items that write `p3e_gate.json`; train / ckpt-eval / test items read it (`gate:` key). A closed gate returns a PASS
  result with `skipped_by_gate` (nothing written, no checkpoint), so downstream `after` edges never hang.
- **valsel across the fork:** a validation-selected round ≤ 50 is loaded read-only from the 0-50 folder under that folder's fingerprint.
- **Lane-0 barrier:** each lane-0 YAML lists the three `P3X_TEST_R*_s44` items in `after_ended` (test: also checked transitively).

## Tests (lab CPU, see the report for summary lines)

`test_phase3_ext.py` covers: R3 arm and R0-R2 unchanged; selection rule; config regression / differences; pure gate rules and gate items
on hand-made run folders (consent file, stop, plateau, seed gates); fork (source read-only on POSIX, tree unchanged, sha256 of every
file, payload digest, idempotence, refusals), fork + S4 + S5 continue == uninterrupted run (raw, EMA, AdamW, RNG, counters),
prompt-schedule cycling, closed / open gate skip, R3 training, ckpt-eval / test / test-stats on the extension and base runs,
matched-update analysis (+ inputs read-only), digest sensitivity, YAML set (102 files, ids, hygiene, barrier, smoke dependency).

## Open risks / unverified

1. Real model: Audiobox + M3 + R3, 16-clip memory, throughput of the extended rounds, and acceptance of a migrated state by the real
   policy are verified only by the smoke chain at deploy time (CPU tests use the fake policy).
2. Cluster disk: each fork copies one `state.pt` (+ weights, banks, logs, non-audio val tree) per arm-seed (12 forks + R3 runs).
3. Validation / test minutes are estimates; only 35 s per update is measured.
4. The cycled prompt pool (updates 51+ revisit the 200 prompts) is a design consequence and a possible confound.
5. A code change in any recorded trainer file between the original runs and the forks makes the forks refuse (intended; the lead
   decides `allow_code_diff`).
6. The matched-update analysis needs `state.pt` of the Phase 2 runs to hold `lora` / `optimizer` in the same format (it does for
   `P2_Q4_*`; a missing series is reported as NA, not an error).
