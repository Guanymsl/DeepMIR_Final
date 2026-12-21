# Deploy record — wave 26f (Rubric single-factor additions + cross-matched regularization strength)

- **Deployed:** 2026-12-21T04:59:13Z. Plan `32ce2f2e` → `6bf6a7bc…` (374 items), bundle `expr4_phase3_w26f_v1` (manifest `4a62b1e8…`, 494 files). Precheck, verify-items, fake deploy, duplicate refusal and rollback dry run all PASS. No code change, no controller change.
- **Items (9):**
  - Lane 1 (RTX 5070 Ti): `P2_RSF_smoke`, `P2_RSF_{base,pooled,lr3e4,cref1e3}_s42` (READY at deploy), `P2_RSF_ts39_s42` (WAIT on `P3X_TEST_STATS_s43/s44`), `P2_RSF_p8bstd_s42` (WAIT on the smoke and on the same stats items).
  - Lane 0 (RTX 5090): `P2_XM_nft_c4428em6_s42`, `P2_XM_ddpo_b903em6_s42`. Both WAIT on `P3X_TEST_R{0,1,2}_s44` ending.
- **Prereg:** `ext/docs/PHASE2X_W26F_PREREG.md`. Lab check: every YAML resolves through `apply_overrides`, its `expected` block equals `expected_counts`, and the train fingerprints are distinct. Resolved c_ref / kl_beta values were confirmed.
- **Review:** `INDEPENDENT_REVIEW_P26F.md` (sha256 bbda38ca…), ADOPT on delta re-review.
  - The first round was REJECT (code=FAIL). Blocker: `ema.use_for_eval` is validated but never read in `train_variant`. Validation and EVD use the raw weights, so the planned `P2_RSF_ema09_s42` would have reproduced the base arm and been reported as "EMA effect ≈ 0".
  - Fixed by dropping that arm. EMA evaluation was handed to the Rubric-port track, which must implement it with CPU tests and its own review.
- **Doc corrections (the deployed prereg text is not edited after deploy):**
  - "five short arms" should read four: base, pooled, lr3e4, cref1e3.
  - "The P>1 path has never run on the real model" should read: never run inside `train_variant` with batch std. Phase 3 ran P = 4 in its own trainer.
  - The reviewer estimates p8bstd at ≈165 min (measured 9.26 s per round on the 5070 Ti), so the prereg's lane-1 compute is at the low end of 9–13 h.
- **Effect:**
  - 5070 Ti: about 4 × 50 min + 25 min smoke now, interleaved with the Phase 3 lane-1 analyses (each can be delayed by up to two arms, latency only). Then ts39 (≈160 min) and p8bstd (≈165 min) after the P3X stats.
  - 5090: about 1.7 h after the Phase 3 s44 tests.
