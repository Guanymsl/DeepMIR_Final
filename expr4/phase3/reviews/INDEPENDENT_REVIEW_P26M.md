DISPOSITION: ADOPT
CHECKS: math=PASS code=PASS literature=PASS dataset=PASS safety=PASS resume=PASS
MANIFEST: 4505c30126a5bb3e8796ceaf8b195ed3334baf1f7718808cbf848e18cf49b6ed (735 files)
REVIEWER: Claude-independent
AUTHOR: Claude
AUTHORIZATION: 2026-12-18 APPROVE WITH AMENDMENTS — Expr4 Phase 2

# Independent review: wave 26m (priority-only, e4x_P3D_EVD_s42 900 -> 10)

Reviewer: a separate Claude agent. It did not write the wave, reviewed it read-only and ran only read-only SSH queries
at about 13:36Z. Verdict: ADOPT. No blockers.

Scope: spec p25_spec_26m.json, EXPECTED_P26M.json, generated/26m/plan.json (afd14a24) vs base/26m/plan.json (c5e36596),
the p24.py diff 26l -> 26m, deploy/rollback scripts, new/ and the live controller snapshot.

## Checks

1. Plan diff (PASS)
   - The two plans have 551 items each and identical top-level keys/values.
   - Field-by-field, exactly one difference: `e4x_P3D_EVD_s42.priority` goes 900 -> 10.
   - Line diff: exactly one line of 26304 changes (`"priority": 900,` -> `"priority": 10,`). Size drops by 1 byte (877545 -> 877544).
   - The base format (indent 1, ensure_ascii False, no trailer) is reproduced byte for byte.
   - Base plan = live plan: live sha c5e36596 was confirmed on the cluster at 13:36Z. All 8 live pins in the spec match the cluster.

2. Review / digest / ticket / start-check validity (PASS)
   - `gates.EXPR4_ITEM_KEYS` = (id, lane, seed, minutes, kind, gate, expr4). It does not include priority.
   - `e4_item_digest` of the item is f144b2896ab2… before and after the change. This equals `item_sha256` in the live
     `reviews/e4x_P3D_EVD_s42.json` (ADOPT, bundle expr4_phase3_w26k_v1), so `e4_review_problem` is unaffected.
   - "priority" occurs nowhere else in gates.py, and nowhere in run_job.py.
   - The ticket check `extra["expr4"] != t` compares the `e4_payload` expr4 dict, which has no priority.
   - The `launch()` request contains job/minutes/lane/seed/boundary only.
   - run.slurm checks SHA256SUMS hashes. The deploy rewrites the plan.json row consistently (activate stages plan.json
     and then SHA256SUMS, back to back). This is the same mechanism and the same ~1 ms rename window as every earlier
     no-code wave.
   - `advance.priority()` overrides only for reviewer "Codex". This item's reviewer is "Claude-independent", so the
     effective priority is plan priority 10.
   - The item has no `hold` field.
   - The deploy's own simulation (dry run) gives 194 unrecorded items with 194 identical eligibility decisions old vs
     new, P3D included.

3. Running/queued jobs (PASS)
   - Cluster at 13:36Z:
     - lane 0: P3E_R1_s42_S4 RUNNING, P3E_R2_s42_S4 PENDING;
     - lane 1: P2_RSF_p8bstd_s42 RUNNING, P3E_CK_R3_s42_S3 PENDING;
     - all have ATTEMPT records.
   - None of their plan items changes. Nothing is cancelled, resubmitted or duplicated.
   - The wave adds no item. P3D has no record, ticket, result or artifact (checked live), and has no Slurm job.
   - Pending policy:
     - P3D is added to "ours", so any not-yet-running job of that name refuses the deploy (negative test reproduced).
     - A long-RUNNING P3D job would be skipped by `pending` (23c rule), but `precheck` refuses it through its state.json
       ATTEMPT record. precheck re-runs under advance.lock + submit.lock, so there is no TOCTOU gap.
   - tickets_digest, reviews_digest, bundles_digest and the state.json cmp still hold after activation (dry run).

4. p24.py changes (PASS)
   - Validation: spec `priority_set` requires an e4x-prefixed ID_RE id and `[old, new]` ints in 0..999 with old != new.
   - `make_plan`:
     - requires exactly one gate-expr4 item at the stated old priority;
     - edits a deep copy;
     - its assertion proves that only that field changed (strip-priority equality + per-item priority check +
       top-level equality).
   - Tamper tests that I injected are all caught by the assertion: another item's minutes, another item's priority,
     P3D's lane, a wrong new priority, and a top-level max_active change.
   - Refusal paths, rerun myself: neg26m.py gives 9/9 PASS (wrong old, unknown id, >999, old==new, non-int, wrong
     prefix, precheck with a record, pending with a P3D job).
   - Empty `priority_set`: the 26m p24.py on the 26l spec + base + EXPECTED reproduces the 26l new_plan_sha256 exactly.
     The old behaviour is unchanged.
   - deploy_phase24.sh, rollback_phase24.sh and new/ are byte-identical to 26l.

5. Launch order after the switch (PASS)
   - Lane 0 is at QUEUE_DEPTH 2, and global active = 4 = max_active.
   - When P3E_R1_s42_S4 is recorded as ended, active drops to 3 and lane 0 has 1 ATTEMPT.
   - The sorted loop reaches P3D (10, gate "Dependencies passed; data LOCK pinned"; queue=true) before any other ready
     item. Lower values are all inactive:
     - t22bon_score_a1_u640 (2, stopped);
     - fair_ddpo_screen_s42 (7, needs a launcher);
     - e4x_R03/R04 *_r2 (7/8, "not needed");
     - lane-1/2 items 2–9 are stopped, held or not needed.
     Codex overrides are bounded to 15–90.
   - The tie at 10 (replicate_s51) is lane 1 and not ready.
   - If lane 1 frees first: `launch()` refuses P3D because lane 0 already holds 2 ATTEMPT jobs. Nothing is submitted,
     `active` is not incremented, and the lane-1 item still gets the slot. No starvation.
   - P3D cannot take lane 1: lane is pinned by its digest, and run.slurm checks the hostname.
   - max_active, QUEUE_DEPTH and the budget are unchanged.

6. Rollback (PASS)
   - Dry run on a copy of the live tree passed: fake deploy -> state after; replay refused; rollback -> state before;
     SHA256SUMS verifies.
   - `rollback-check` refuses once P3D has any trace. This is intended: after P3D launches, a rollback would orphan its
     record.

7. Secrets / paths (PASS)
   - The 26m p24.py diff, the spec `note` and the spec `priority_set` contain no credentials, usernames, hosts or
     cluster paths.
   - This file uses no absolute cluster paths; controller locations are `<HOME>` / `<EXPR4_ROOT>`.

## Non-blocking notes
- Timing:
  - P3D is submitted into the freed lane-0 queue slot. It then waits in Slurm behind the already-queued
    P3E_R2_s42_S4 (plan reservation 150 min), which is not cancelled.
  - The listening audio is therefore ready about R2_S4 runtime + P3D runtime after the switch, not immediately.
  - The item reserves 60 plan minutes, not about 20.
- The wave installs a bundle named expr4_phase3_w26m_v1 that no item pins. Its manifest is identical to 26l's, so this
  is harmless.
- Pre-existing files (deploy_phase24.sh default `<EXPR4_ROOT>`, spec `expr4_root`) contain the cluster account path.
  They are unchanged since 26l and not introduced here. Keep them out of public commits as before.
- The p24.py docstring says a Slurm job of the item's name refuses the deploy. For a RUNNING job older than 2 min, the
  refusal comes from precheck's trace check, not from `pending`. The effect is the same.
