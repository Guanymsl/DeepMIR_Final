DISPOSITION: ADOPT
CHECKS: math=PASS code=PASS literature=PASS dataset=PASS safety=PASS resume=PASS
MANIFEST: 6a7e2beb102d1187340a434ea62c08f5870aa6643ca6a09ae4d0337992cce29d (481 files)
REVIEWER: Claude-independent
AUTHOR: Claude
AUTHORIZATION: 2026-12-18 APPROVE WITH AMENDMENTS — Expr4 Phase 2
# Wave 26e independent review, revision 2: legacy `_features.npz` compatibility + `_r2` gates with a Phase 3 barrier

The first review rejected on B1: lane-0 backfill could put the gates or replicates ahead of Phase 3 items. Option (b)
fixes it, and the rest of the wave is unchanged from what I passed. ADOPT.

## Integrity change: unchanged, still PASS
- `ext/phase2_quality_gate.py` and `tests/test_phase2_w25r_gates.py` were last modified at 11:34, before revision 1, and
  their diff stat is identical (+37/-3, +60). Both match the bundle copies byte for byte. The revision-1 findings stand.
  No unregistered features file is accepted without the `draws_for` FAD reproduction at 1e-4. Registered mismatches, the
  base path, tolerances, limits and decisions are unchanged. Tests: 6/6 wave-26e; 139/139 (76+63) locally.

## Q1. Can a `_r2` gate or an s43/s44 replicate start before every Phase 3 lane-0 item has ended? No.
- Every `_r2` now has `after_ended` = [P3X_TEST_R0_s44, P3X_TEST_R1_s44, P3X_TEST_R2_s44] plus its original `after`.
- `gates.py` e4_payload treats a dependency with no ledger record as pending and waits. It waits while any attempt in
  the dependency's chain is ATTEMPT. It launches only if the last recorded attempt is PASS or FAIL. Otherwise it stops,
  and it never launches early.
- Closure computed on `generated/26e/plan.json`. The 38 lane-0 Phase 3 items (P3_R*_S1-3, P3_TEST_B0/R0-2/B123, and
  P3X s43/s44 S1-3 and tests) are all ancestors of the three-test barrier. Each s44 test reaches the other 35 non-s44-test
  items; the siblings are covered by listing all three.
- Every lane-0 edge is `after_ended`, except S1's `after: [P3_CAL, P3_VALREF]`. An item is recorded only by launch(),
  and only after eligibility. So when the barrier is met, all 38 items have ended.
- Backfill and QUEUE_DEPTH (`advance.py:280-284, 385-431`) cannot get around this. Eligibility is checked before any slot
  is used, and an ineligible item takes no slot.
- The replicates 126-131 need `e4_passed` on their gate chain. The original attempts ended FAIL, so only a PASS of the
  `_r2` releases them, strictly after the barrier. 132/133 (lr4e5) stay stopped: their gate was NOT_QUALIFIED.

## Q2. Is a P3X s44 test guaranteed a ledger record? Conditionally; it fails closed.
- It gets a record if every one of its 35 ancestors ends PASS or FAIL. The S1 `after` deps are already met:
  P3_CAL_r2 and P3_VALREF_r2 are PASS in the ledger, and P3_R0/R1/R2_S1 launched on exactly these deps. No hold or
  review DEFER may be placed, and the LOCK must stay pinned.
- A job that leaves Slurm without a results file becomes REVIEW (`advance.py:79-84`). The next item then reports
  "stopped … needs a look", and the gates wait forever. Live ledger: 4 REVIEW out of 273 jobs, none among e4x items.
  The doc's caveat states this correctly. Liveness is lost only for the low-priority gates; Phase 3 is never delayed.

## Q3. Does nothing else differ? Confirmed.
- p24.py vs 26d: (1) `retry_after_ended` allowed as an optional spec key; (2) it dies without `same_target_retries`;
  (3) the lane check now accepts 0 or 1 (reviewed in revision 1); (4) it validates that every entry is a deployed id,
  then appends `after_ended` with `dict.fromkeys`. If the key is absent, `extra=[]`: no die and no change, exactly as
  before. `new/` is byte-identical to 26d and to the live files.
- Spec vs 26d: wave/bundle/report/base/live hashes, `same_target_retries`, `retry_after_ended`, note.
- Plan: da6e89fa → 32ce2f2e, 362 → 365 items, 0 removed, 0 changed. Each `_r2` differs from its original only in `id`,
  ACESTEP_PROJECT_ROOT and `after_ended`. Lane 0, argv, minutes 10, 24 GB / 6 CPU, priority, after and accept are the
  same. The `item_sha256` values in EXPECTED_P26E.json recompute exactly with `e4_item_digest`, and its items equal
  the plan items.
- Bundle: SHA256SUMS sha 6a7e2beb…, 481 entries, `sha256sum -c` OK. Versus 26d it changes the gate, the test and 4
  docs; all three expr4 files match the worktree. Only the compat doc changed in this revision (§Lineage).
- Safety: the new p24.py lines and the doc contain no credentials, hostnames or IPs.

## Notes (no action)
- N1. The barrier covers the plan as built. A Phase 3 `_rN` retry added after the s44 tests have ended, for example the
  B123 case in 26d N4, would not be covered. Give any such wave its own ordering check.
- N2. Doc nit: "replicates (priorities 126–133, which need a gate `_r2` PASS)". 132/133 belong to the lr4e5 gate, which
  has no retry and stays NOT_QUALIFIED.
- N3. With the barrier, the gates (and any released replicates) run after the last s44 test, about 19:20 TW on the
  26d schedule. They fill lane 0 after Phase 3 instead of interleaving with it.
- N4. Revision-1 notes N1, N2, N4, N5 and N6 still apply. N3 (archive location) is fixed in the doc.
