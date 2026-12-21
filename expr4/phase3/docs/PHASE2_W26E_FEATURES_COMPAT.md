# Wave 26e: compatibility lineage for legacy unregistered `_features.npz` (written 2026-12-21 ~03:50Z)

## Finding
Three matched-LR replication gates ended FAIL before any decision:
- `P2_LR_rep_gate_ddpo_lr1e4`
- `P2_LR_rep_gate_nft_lr6e4_strong`
- `P2_LR_rep_gate_nft_lr6e4_weak`

Each failed with `<input>: _features.npz differs from accepted STATUS`. The inputs involved are:
- `P2_DDPO_lr3e4` (accepted 12-18 20:38Z)
- `P2_Q4_modern_base_s42` (12-19 06:03Z)
- `P2_Q4_modern_highstrong_s42` (12-19 12:48Z)

Their accepted STATUS never registered `_features.npz` in `outputs`: the key is absent, there is not a different hash. On disk, each item's finish step wrote set_metrics.json, then `_features.npz` about 6 ms later, then STATUS.json about 120 ms later. No later write.

The fourth gate (`ddpo_lr4e5`) reached a scientific decision, NOT_QUALIFIED. The Q4 u600 gates also reached scientific decisions. Neither is touched.

## Rule (code: `ext/phase2_quality_gate.py`, `LEGACY_UNREGISTERED_FEATURES`)
The rule applies only to these three names, and only when the `_features.npz` key is absent from the accepted STATUS outputs. Under those conditions the features file is accepted without a STATUS hash only if all of the following hold:
1. The STATUS is otherwise an accepted full EVD, and per_clip.csv and set_metrics.json still match their registered hashes. These checks are unchanged.
2. The features file is not newer than the accepted STATUS.json (mtime, no tolerance).
3. Its content reproduces the signed FAD point estimate. Every gate that reads frames calls `draws_for`, which recomputes FAD from these VGGish frames and must match the hash-registered set_metrics.json FAD within the **unchanged** 1e-4. Otherwise the gate raises and ends FAIL with no record.

What stays exactly as before:
- A registered but different hash still fails.
- An absent key on any other name still fails.
- No tolerance, limit or decision rule changes.

Nothing is written into the old STATUS files. The observed sha256 and mtimes are reported under `legacy_unregistered_features` in D100_GATE.json, never as a STATUS output.

## Lineage
Wave 26e adds `_r2` retries of the three gates through the reviewed same-target retry mechanism: same YAML target, lane 0, environment, resources and priority (122/124/125); new bundle.

The FAIL records are kept in two places. The controller ledger keeps the original FAIL jobs (1855/1864/1866). Before the rerun, `C.archive_status` copies the old STATUS into the item folder's archive (`status_history/`).

**Ordering (review B1 fix).** The controller has no lane reservation: it backfills a free slot with the lowest-number eligible item, and Phase 3 stages are `after_ended` barriers. So each `_r2` gate also carries `after_ended: [P3X_TEST_R0_s44, P3X_TEST_R1_s44, P3X_TEST_R2_s44]`, the terminal Phase 3 lane-0 items. The builder does this through the optional spec key `retry_after_ended` and changes nothing else of the copy. As a result, neither the gates nor the deployed s43/s44 replicates (priorities 126–133, which need a gate `_r2` PASS) can start before every Phase 3 lane-0 item has ended. The replicates start only on a PASS under the unchanged W25O §5 + supplement 2 rule; NOT_QUALIFIED ends FAIL, so they never start.

Caveat: if a P3X s44 test never gets a ledger record, the gates wait forever. They never start early.

## Tests (lab Linux CPU)
`tests/test_phase2_w25r_gates.py`: 76 passed, rc 0. That count includes 6 new wave-26e tests:
- Legacy acceptance gives the same decision and conditions as registered features, and the observed hash is reported apart from STATUS outputs.
- Wrong frames are refused by the FAD reproduction.
- A registered mismatch fails.
- An absent key on a non-listed name fails.
- A features file newer than STATUS fails.
- The list is exactly the three names.

`tests/test_phase2_w25s_numerics.py`: 63 passed, rc 0.
