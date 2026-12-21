DISPOSITION: ADOPT
CHECKS: math=PASS code=PASS literature=PASS dataset=PASS safety=PASS resume=PASS
MANIFEST: 6d917fc1c36ccdb1e57285fda16984a268dd7d7c09d11b79f791c44e6c0b7ea5 (477 files)
REVIEWER: Claude-independent
AUTHOR: Claude
AUTHORIZATION: 2026-12-18 APPROVE WITH AMENDMENTS — Expr4 Phase 2
# Independent review: wave 26d (prereg A4, Phase 3 cross-seed replication s43/s44): ADOPT, 0 blockers
Reviewed: the code/test diff, apply_overrides and the salt paths (round_seeds, timesteps, noise_seeds, shared_round0),
the 38 P3X YAMLs against seed 42, base vs generated plan, gates e4_payload/e4_passed/e4_pending, run_job.reviewed_run,
p24 review-JSON writing, the live pins, and PREREG §2, §7, §8, A2–A4.
## 1. Seed 42 unchanged: PASS
- When seed is 42, resolve_train passes `dict(P3_OVERRIDES)`. apply_overrides copies its input anyway, so the output is
  identical. run_name(arm) still gives `P3_<arm>_run`. _arm_setup defaults to 42. Re-run here: test_a4_seed_path and
  prefix_unambiguous pass (2/2).
- Each item runs from the bundle its own review JSON pins, and p24 writes JSONs only for the 38 new ids. The code
  record (it contains p3_train.py) is checked on resume, so seed-42 S2/S3 resumes and tests keep their own bundle.
- p24.py, new/ (6 files) and the launcher are byte-identical to 26c. The live pins match. The bundle differs from w26c
  only in the 38 YAMLs, the 3 code files, the prereg and 2 review docs (all match the worktree once CRLF is normalised).
## 2. Seed applied correctly: PASS
- For s≠42, overrides.seed sets ext.seed (the salt s<seed> in rollout, timestep and noise seeds) and lora.init_seed.
  Nothing else changes: LR, c_ref, EMA, P×G×T, rounds, checkpoints, calibration and val seeds. The test asserts this,
  and shared_round0 accepts a salted init (B=0, so the function is unchanged).
- The run folder is `P3_<arm>_s<seed>_run`. Before S2/S3 run, plan() checks that the earlier checkpoint is there,
  and a fingerprint or code mismatch refuses the resume. verify() also checks the STATUS fingerprint. Tests and
  RAWEMA resolve the same folder, and checkpoint_weights raises when the META fingerprint does not match. Seed 43
  has its own fingerprint, so any mix of seeds or arms fails loudly.
## 3. Ordering and fairness: PASS
- s43 S1 waits for `after_ended: P3_TEST_B123`, the last seed-42 lane-0 item (it waits for TEST_R0/R1/R2, and those
  wait for TEST_B0 and S3×3). e4_pending returns the dependency while it has no ledger record, so a seed-42 item that
  is WAITing still holds P3X back. Every other P3X lane-0 item depends on s43 S1 through after_ended.
- s43: S1×3 → S2×3 → S3×3 → TEST×3. Each step waits for all three arms of the step before. s44 S1 waits for the three
  s43 tests. All of these steps use after_ended, so a stopped arm ends at once (the handler refuses, or the test writes
  stopped) and blocks nothing. Seed 42 runs at priority 117 and P3X at 119, so seed 42 always goes first.
## 4. Plan: PASS
- e6864330… → da6e89fa… (verified). The 324 base items form an identical prefix and the top-level keys are unchanged.
  38 `e4x_P3X_*` items are appended with unique ids. All dependencies exist and there is no cycle.
- python, cwd, argv and env equal P3_R0_S2 except --exp and the per-item ACESTEP_PROJECT_ROOT.
- Lane 0 max 48 GB / 8 CPUs / 90 min (bound 100/16/600). Lane 1 max 40 GB / 6 CPUs / 60 min (bound 50/16/1200).
- Estimates: lane 0 about 8.5 h (255 min per seed; limits total 25.5 h); lane 1 about 4.3 h (limits total 13 h).
  Measured 35 s/update (three S1 runs took about 15 min), so the limits are at least 3× the expected time.
## 5. Science: PASS
- Both seeds get full triplets, unconditionally, and no gate depends on seed-42 results. A4 keeps seed 42 primary
  (§7). A difference counts as replicated only if its sign agrees in all 3 seeds and the seed-42 CI excludes 0.
  valsel uses validation only, and test results select nothing.
- Reusing B0 is valid. P3_TEST_B0 is the Base model, which no training seed changes: 100 TEST prompts with
  formal_test seeds on lane 0 (5090). The P3X tests use the same seed rule, card and P3_TEST_shared refs.
  run_test_stats refuses mixed cards or seed rules, so it checks the prompt and noise pairing at run time.
- Stats: each P3X_TEST_STATS_sNN reads B0 plus one seed's three items. Record names (B0, R*_ema_u50, R*_raw_u50,
  R*_valsel_*) are unique within a seed, so nothing collides. Paired deltas against B0 and against that seed's
  R0_ema_u50 use the seed-42 code. Each item writes to its own folder.
## 6. Safety: PASS
- A grep finds no credentials, usernames, hostnames or IPs in the YAMLs, the code and test diff, or A4. The plan and
  spec use the existing `/shared/users/...` convention, which is not in git.
## Notes (no action)
- N1. A4 replaces §2 "LoRA init seed 42" for s43/s44. Train prompts and their order are the same for every seed, so
  the seed spread excludes prompt-order variance. State this when reporting.
- N2. `e4x_P2_V1_base_evd` is READY at the same priority 119 and comes first in plan order, so it may run once before
  s43 S1. P3X also delays the deployed P2 lane-0 items at 120–140 by about 8.5 h. This is intended (Phase 3 first).
- N3. The plan-item `seed` is 42 for every P3X item. That is the controller label every expr4_stage item uses, the
  P2 s43/s44 items included. The actual seed comes from the YAML.
- N4. If B123 FAILs and a reviewed `_r2` is added later, P3X may already be running. The retry (117) still goes
  first at the next free slot.
- N5. RAWEMA uses `after`, so for a stopped arm it WAITs forever. It blocks nothing (same as seed 42). The P3X RAWEMA
  S2 limit is 60 min against 75 for seed 42, and a timeout loses only that analysis item.
- N6. In each per-seed stats file the label "single training seed" is correct. The pooled 3-seed summary (A4) is an
  offline step with no item. calibration_sha256 is null, as for seed 42 (A2.5), and the fingerprint pins it.
- N7. Not re-run here: the lab Linux suites (port 7, math 11, trainer 6, as reported) and a live dry run.
