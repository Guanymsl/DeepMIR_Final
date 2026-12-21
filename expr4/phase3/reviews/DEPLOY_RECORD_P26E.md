# Deploy record — wave 26e (legacy `_features.npz` compatibility lineage for 3 matched-LR replication gates)

- **Deployed:** 2026-12-21T03:54:38Z. plan `da6e89fa` → `32ce2f2e13d2f405…` (365 items), bundle `expr4_phase3_w26e_v1` (manifest `6a7e2beb…`, 481 files). Precheck, verify-items, fake deploy, duplicate refusal and rollback dry run all PASS. No controller change.
- **Items (3):** `e4x_P2_LR_rep_gate_{ddpo_lr1e4,nft_lr6e4_weak,nft_lr6e4_strong}_r2`. Each is a same-target retry: lane 0, priorities 122/124/125, same YAML target and resources. Each carries `after_ended: [P3X_TEST_R0_s44, P3X_TEST_R1_s44, P3X_TEST_R2_s44]`. Live decision after deploy: WAIT on those items.
- **Code:**
  - `ext/phase2_quality_gate.py`: `LEGACY_UNREGISTERED_FEATURES`, 3 names. The rule applies only when the key is absent from STATUS outputs. The features file must not be newer than STATUS, and its content is verified by the unchanged `draws_for` FAD reproduction (1e-4).
  - 6 new tests. Lab Linux CPU: test_phase2_w25r_gates 76 passed, test_phase2_w25s_numerics 63 passed, both rc 0.
  - Builder `p24.py`: same-target retries may target lane 0. New optional spec key `retry_after_ended`.
- **Review:** `INDEPENDENT_REVIEW_P26E.md` (sha256 25d9a973…), ADOPT on re-review.
  - The first round was REJECT, blocker B1: the controller has no lane reservation and backfills Phase 3 stage boundaries with any eligible item. The retries could therefore delay Phase 3. Fixed with the `after_ended` barrier above.
  - The reviewer traced that no `_r2` gate and no replicate can start before all 38 lane-0 P3X items end.
- **Doc correction:** PHASE2_W26E_FEATURES_COMPAT.md §Lineage says "126–133". The replicates behind these three gates are priorities 126–131. 132/133 (ddpo_lr4e5) stay stopped by their own earlier NOT_QUALIFIED decision.
- **Effect:**
  - Gates: about 0.5 GPU-h after the s44 tests.
  - Replicates: only for gates that PASS under the unchanged W25O §5 + supplement 2 rule; at most 6 × ~75 min.
  - The FAIL records of the original gates (jobs 1855/1864/1866) are kept.
