DISPOSITION: ADOPT
CHECKS: math=PASS code=PASS literature=PASS dataset=PASS safety=PASS resume=PASS
MANIFEST: e54c68d5b3a750af73e288ba836690accfa8cdbad3b40456141c9cd54c383cc9 (697 files)
REVIEWER: Claude-independent
AUTHOR: Claude
AUTHORIZATION: 2026-12-18 APPROVE WITH AMENDMENTS — Expr4 Phase 2
# Wave 26j wave-level review (plan, dependencies, priorities, Part A, safety); P3E internals reviewed separately

Verdict: no blockers. One required deploy-ordering condition (D1) applies.
1. Plan. base = live = 5cddaf88 (byte-identical). generated d19b19a5: 401 -> 525 items. The first 401 are identical (`gi[:401] == bi`), so exactly 124 were appended. No duplicate ids. All top-level keys are unchanged.
   Lane bounds hold: lane-0 max 300 min, lane-1 max 1200 min (RSF p8bstd, at the limit), every item >= 10 min (the six gates are 10).
   p24.py and new/* are byte-identical to the 26i candidate and to live/*.py / run.slurm, so the controller code is unchanged.
2. Dependencies.
   - Every after / after_ended target exists in the plan. No cycles.
   - Barrier: all 54 lane-0 items list P3X_TEST_R{0,1,2}_s44 directly in after_ended.
   - Part A: each s43/s44 has its own s42 arm as after[0]. Its other deps equal the s42 deps.
   - FAILed deps: P3E_SMOKE_R3 and R3_s4x_S1 depend `after` on P3_CAL / P3_VALREF, which are FAIL in state.json. gates.py e4_passed resolves the _rN chain, and P3_CAL_r2 / P3_VALREF_r2 are PASS. The same pattern already ran P3_R*_S1 and P3X_*_S1.
   - Re-checked with the chain semantics: 0 of the 124 items are never-runnable from live/state.json.
3. Priorities.
   - Lane 0: P3E 120 sits after P3X_TEST_R*_s44 (119). Every lane-0 P3E item also waits on those three via after_ended, so P3E cannot occupy the 5090 before the teammate chain ends. The TEST items wait only on the running P3X_R1/R2_s44_S3.
   - Lane 1: P3X RAWEMA / TEST_STATS_s44 (84) rank ahead of P3E (85). With non-preemptive backfill and QUEUE_DEPTH 2, a lane-1 P3E item that took a slot first can delay an 84 item that becomes ready later. The bound is <= 2 queued items (max 120 min each). The 26e–26i items at 156+ would cause the same delay, so the wave adds nothing worse.
   - Cost to older waves: P3E adds up to 7506 lane-0 min (~125 h on the 5090) and 3135 lane-1 min, ahead of the pending 26e–26i items (~2590 min on each lane). The P3E S5 and s43/s44 stages are gated, so the realised cost is lower. The XM replicates (200–203) start last on lane 0.
4. Part A.
   - The YAMLs match the prereg: the set of 22, lanes, priorities (200–203; 220–237 with s43 before s44 in the stated order), after = [s42] + s42.after, and the inherited barrier / ts39 + p8bstd after_ended.
   - test_w26j_seed_reps asserts that only id, question, comment, priority, after and overrides.seed differ from the s42 YAML, which test_rubric_yamls still fully validates. It also re-plans every replicate.
   - So the one-line exclusion in test_rubric_port is a legitimate scope split, not a loosening. Every check that test_rubric_yamls makes per item follows from "equal to the s42 YAML except the allowed fields". Not checked: the 26i fingerprint table entry for the replicates (they are new fingerprints, asserted != s42).
   - "Outcome-independent" is fair: the release condition is s42 PASS (run + verification + EVD), and no metric is read. Caveat: if a run divergence ends FAIL, that is a weak outcome dependence. The prereg already records non-replication on FAIL.
   - Wording nits (non-blocking):
     (a) "one complete replicate seed exists before the second starts" is a priority order, not a guarantee. An s44 item can start while ts39/p8bstd_s43 wait on P3X_TEST_STATS.
     (b) The prereg header lists the Part B code change in phase2_quality_gate.py. That file is unchanged in this wave, consistent with "Part B not in this wave", but the doc should say Part B is pending.
5. P3E merge.
   - run_ext.py at 4f0f479 equals 1b9243a plus exactly 303b0ea's additions (7 HANDLERS entries + _P3E TRAINER_CODE), and equals 303b0ea plus exactly the 26i reg_ckpt_diag / rubric / optional_code additions. Nothing from either parent is lost.
   - 68a3fef changes only the 6 GATE YAMLs + p3e_make_yaml (minutes 9 -> 10). 111280d is doc-only.
6. Safety. Added lines contain no account name, hostname, IP, /shared or /home path. The only hits are the test regex and the split-spelled FORBIDDEN tuple. The plan env paths are controller-generated, as in earlier waves.
7. Resume. Existing items are untouched and each new item runs from its own pinned bundle. run_ext.py being in CODE_FILES changes code_sha256 only for items run from this bundle.

REQUIRED (D1, deploy ordering): write $EXPR4_ROOT/ext/P3E_CONSENT/consent.json ({"teammate_consent": true, source, date}) BEFORE installing the plan.
- Why: P3E_GATE_ENT_s42 (lane 1) is runnable on the first tick (after = [], after_ended = P3_R*_S3, all PASS). With require_consent it closes when the file is absent.
- If it then ends FAIL, every P3E S4/S5/TEST item behind it needs a reviewed _r2.
- deploy_phase24.sh / p25_spec_26j.json do not write this file. Verify it exists remotely before the first tick.
Not verified here: P3E code internals (other reviewer), the lab test runs (I took the summary as given), and the dry-run logs.
