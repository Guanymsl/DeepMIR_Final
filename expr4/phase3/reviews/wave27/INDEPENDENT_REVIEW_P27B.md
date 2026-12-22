DISPOSITION: ADOPT
CHECKS: math=PASS code=PASS literature=PASS dataset=PASS safety=PASS resume=PASS
MANIFEST: e84b0ecf885dccbe9119e31dce7f5453829cf488309eb86bf5ec33c84b11cd56 (802 files)
REVIEWER: Claude-independent
AUTHOR: Claude
AUTHORIZATION: 2026-12-18 APPROVE WITH AMENDMENTS — Expr4 Phase 2

# Independent review: wave 27b rev 3 (commit d4b1c93, plan bf0c0746)

Re-reviewed 2026-12-22, 06:45–07:00Z. I wrote none of this wave. All evidence below comes from my own runs.

**Verdict.** ADOPT.
- The rev-1 blocker B1 is fixed. No 27b item can now wait forever because of v1 DDPO. The only item that still
  depends on v1 DDPO is `FIGS_V1D`, which draws the DDPO statistics and has nothing to draw if V1D fails.
- The hold release is acceptable: expected delay to the three tasks is 0. If the coordinator wants a hard bound,
  keep `e4x_P2_RSF_p8bstd_s44` held (see (b)).
- The P3EL R0 / R2 items mirror P3EL R1 exactly.
- Dry run, lab-host tests and bundle checks pass.
- The rev-1 findings are kept below the rev-3 section. N3 and N9 are now addressed.

## Rev 3

### (a) B1 is fixed, and no 27b item can block forever: PASS

- **Plan.** In `generated/27b/plan.json` (bf0c0746…):
  - `e4x_V1E_TEST_s42` waits on (after_ended) `[e4x_V1C_TEST_STATS, e4x_V1E_nft_mean_s42]`;
  - `e4x_FIGS_V1C` waits on `[e4x_V1C_TEST_STATS]`;
  - `e4x_FIGS_V1D` waits on `[e4x_V1C_STATS_DDPO]`.
  - The YAMLs say the same, and the bundle files equal the git blobs of d4b1c93.
- **Failure scenarios.** My own script (`doomed.py`, scratchpad) applies the live gate rules (`after` needs a PASS,
  possibly by an `_rN` retry; an `after_ended` dependency with no record waits forever) to the rev-3 plan and the
  06:41Z ledger. It lists the 27b items that could never start:

  | assumed FAIL | 27b items that can never start |
  | --- | --- |
  | none (current ledger) | none |
  | `P2_V1D_smoke` | `FIGS_V1D` only |
  | `P2_V1D_ddpo_formal_s42` | `FIGS_V1D` only |
  | `V1E_CAL` | the V1E arm (smoke, 3 trainings, 3 tests, STATS, FIGS_V1E): nothing to test, as designed; a reviewed `V1E_CAL_r2` PASS re-opens it, because `after` accepts a retry PASS |
  | `V1E_smoke` | same as above, without smoke |
  | `P3E_R2_s42_S5`, `P3E_R3_s44_S5` or `V1E_nft_mean_s42` | none: the dependents run and end |

- **Live gate decisions.** With the live `gates.py` (06:41Z snapshot) on the rev-3 plan:
  - `V1E_TEST_s42` "waits for e4x_V1C_TEST_STATS to end".
  - At 06:53Z `V1C_TEST_STATS` was already PASS (job 2192), so after deploy V1E_TEST_s42 waits only for its own
    training.
- **FIGS_P3E.** All of its dependencies will run:
  - P3_TEST_B0 is PASS;
  - P3E_GATE_S5_s42/43/44 are PASS;
  - the 7 open S5 trainings are READY or running.
- **P3EL items.**
  - P3EL_R0 is READY.
  - P3EL_R2 waits for P3E_R2_s42_S5, which is READY on lane 0. P3EL_R2 always ends: if the S5 run is missing or
    skipped, the resolver refuses and the item FAILs.
- **New test.** `test_no_v1e_item_waits_for_v1_ddpo` checks the transitive closure for every new item. It passed on
  the lab host.

### (b) Hold release: ACCEPTABLE. Expected delay to the three tasks is 0; the only long tail is p8bstd_s44

**How the controller fills slots** (live `advance.py`):
- Items are taken in global priority order.
- Each lane holds at most `QUEUE_DEPTH = 2` controller jobs (one running, one waiting). Across all lanes, `max_active`
  is 5.
- A running job is never pre-empted. Each controller job asks `--gres=gpu:1`, so one job runs per node at a time.
- So a READY low-priority item takes a free slot on its lane whenever no lower-numbered item on that lane is READY at
  that tick. A higher-priority item that becomes READY later waits for the running job to finish, plus at most one
  waiting job.

**The released items.** Measured times are from the cluster `STATUS.json` files.

| item | lane | prio | limit (min) | measured (min) | state now |
| --- | --- | --- | --- | --- | --- |
| P2_RSF_ts39_s44 | 1 (ws2) | 986 | 480 | s42 75.5, s43 77.6 | READY once released |
| P2_RSF_p8bstd_s44 | 1 | 987 | 1200 | s42 160.8, s43 163.9 | READY once released |
| P2X_RUB_full_pilot25_s42 | 0 (5090) | 939 | 375 | never run | waits for P2X_RUB_smoke_full PASS |

**Lane 1 (ws2), expected order.**
- At 06:55Z P2X_RUB_ema09_s44 was RUNNING (s42/s43: 32.8 min) and P2_RSF_base_s44 was PENDING.
- Then come RSF pooled / lr3e4 / cref1e3 s44 (all RSF s42/s43 runs: 26–27 min each).
- Then ts39_s44, then p8bstd_s44.
- Then the RSL items: 3 READY plus 6 chained. They are not held, their reviews are pinned, they have 150-min limits
  and have never run.
- P3E_CK checks (priority 85, ≈ 8 min each) slip in as S5 runs finish.
- Estimate: ts39 runs ≈ 09:20–10:40Z and p8bstd ≈ 10:40–13:25Z, i.e. done ≈ 21:30–22:00 TW with tick latency. The
  coordinator's own window (22:10–02:10 TW) is later; that is fine too.

**When the 1.5 statistics become ready.**
- Lane 0 runs V1D + V1E until ≈ 01:10 TW (BUILD §6).
- Then come 7 S5 runs at ≈ 68 min each (P3E R0/R1 S5 measured 67.7–68.6 min) and the 12 P3E tests.
- So the first `P3E_TEST_STATS_s4X` is READY no earlier than ≈ 05:00 TW 12/23, and the last ≈ 08:00–11:00 TW.
- p8bstd_s44 is therefore expected to finish 3–7 h before the first P3E statistics item, so the expected delay to
  P3E_TEST_STATS / FIGS_P3E / P3E_CK is **0**.

**Worst case on lane 1** (only if ws2 slips by several hours, e.g. other users' jobs in the shared FIFO): a
priority-84/85 item waits for the remainder of the running job plus one waiting job.

| | measured run times | time limits |
| --- | --- | --- |
| base plan (RSL in those slots) | 2 RSL runs (never measured) | 150 + 150 min |
| with the release | p8bstd ≈ 164 min + one RSL ≤ 150 min ≈ ≤ 5.2 h | up to 1200 + 150 min |

- The release therefore matters only if p8bstd_s44 runs during the P3E statistics window **and** hangs. The
  watchdog checks memory, not progress, so a hang holds ws2 until the 1200-min limit.

**Lane 0 (s44 P3E tests): no added risk from releasing pilot25.**
- pilot25 needs `P2X_RUB_smoke_full` PASS, and these lane-0 items come before smoke_full when a gap opens:
  - READY now, reviews pinned: `P2_XM_nft_c4428em6_s42` (900), `P2_XM_ddpo_b903em6_s42` (901), `P2X_REG_smoke` (930);
  - six REG items (931–936), READY after REG_smoke.
- So pilot25 needs at least about 10 lane-0 gaps before it can start.
- Lane 0 has READY priority-120 work (S5 runs, then 8 s42/s43 tests queued behind the last S5) until the s44 tests are
  READY, so no gap is expected before them.
- BUILD §9 says smoke_full / pilot25 would cut in. In fact, if a gap did open, the first filler would be
  `P2_XM_nft_c4428em6_s42` (900). That item is already in the base plan, so this risk is unchanged by this wave.

**Premise and authority notes, for the coordinator's deploy record.**
- *"ws2 nearly idle from ~22:00".* This holds only if the 9 RSL items, which are never-run and not held, finish by
  then. With the release, ws2 work extends to about 02:00–02:30 TW 12/23. The GPU stays used either way.
- *Authority for the release.* Each hold string reads "2026-12-22 user: concentrate on the three tasks … releasable by
  the user". The release rests on the coordinator's reading of the user's 「多利用實驗室的gpu 不要讓她空轉」. I cannot
  verify user consent from here; quote that message in the deploy note.
- *Recommendation.* Releasing ts39_s44 and pilot25 carries no measurable risk. If the coordinator wants a hard bound
  for the 1.5 statistics, keep **`e4x_P2_RSF_p8bstd_s44`** held, because it is the only item with a long tail
  (1200-min limit). Otherwise the release as built is acceptable.

### (c) P3EL_R0 / P3EL_R2 mirror P3EL_R1: PASS

- **Plan items.**
  - They differ from `e4x_P3EL_R1_s42_u200` only in: id, argv `--exp`, status path, accept.stage,
    `ACESTEP_PROJECT_ROOT`, `after_ended` (their own `P3E_R0/R2_s42_S5`) and priority 11 → 25.
  - YAML diff: the same 7 arm substitutions, the priority and the header comment.
- **Unchanged from R1:**
  - gen_eval and `gpu_contains: '5070'` (ws3 card, lane 2);
  - D100 (it contains the 12 public prompts), seed `seed_for("expr4x_gen", pid, 0)` (code unchanged);
  - models `ema_u200` (primary), `raw_u200` and the same-card 1.5 Base; CFG 1, 50 steps;
  - the `sha_vs` check against X01b_ctrl_5070 on the 12 ids; metrics and compare pairs; 300 clips;
  - 16 GB / 8 CPUs / 45 min; `after X00_devset`.
  - No website item.
- **Inputs.**
  - `P3E_R0_s42_S5`: STATUS PASS, rounds 200, `raw_ema_weights` include 200.
  - P3EL_R1 PASSed in 10.3 min through the same `resolve_p3e` path.
  - `P3E_R2_s42_S5` has not run yet (READY, lane 0, priority 120). R2 audio therefore comes only after V1D, V1E and
    that S5 run, ≈ 03:00 TW 12/23 or later. Tell the user.
- **No effect on the V1C / V1E chain.**
  - No dependency links either way, and the outputs go to separate folders.
  - ws3 was idle at 06:55Z (AllocMem 0), so P3EL_R0 runs first (≈ 10 min), long before any V1C DDPO / V1E test is
    READY.
  - Later, P3EL_R2 can take one free ws3 slot between two V1E tests, a delay of ≤ ≈ 10 min.

### (d) Dry run, tests, bundle: PASS

- **Dry run.** I re-ran `dryrun.sh 27b` (live snapshot 06:41Z): rc 0. After removing timestamps and temp paths, the
  log is identical to the builder's `dryrun_27b.log`:
  - precheck PASS; verify-items 15;
  - "126 pre-existing items without a record: 126 identical decisions, 0 different";
  - V1E_CAL and P3EL_R0 READY;
  - "3 hold_set items: 3 as specified";
  - fake deploy, duplicate refused, rollback PASS.
  - My WSL temp folder is removed. The builder's `/tmp/expr4-dry27b.LB0y7x` is still there; it is not mine, so I left
    it.
- **Lab host** (<ws-node>, CPU, 06:55Z):
  - bundle sha e84b0ecf… OK;
  - files test_phase3_ext, test_reg_ckpt_diag, test_ddpo_checkpoint_step, test_phase3_trainer, test_w27b_v1e,
    test_w27a_v1c: **98 passed, 0 failed** (rev 1: 96, plus the 2 new tests);
  - `/tmp/rev27b3.*` removed (checked at 06:58Z).
- **Bundle.**
  - SHA256SUMS = e84b0ecf…, 802 listed files plus SHA256SUMS; `sha256sum -c` OK; no `__pycache__`.
  - All 790 `expr4/` files equal the git blobs of d4b1c93.
  - The 12 launcher files equal `expr4_w27a_launch_v1`.
  - Spec sha 7f8863a6… = EXPECTED. `p24.py` ab14a462… unchanged.
  - Diff file `review_diffs/27b_rev3_6580d8f_d4b1c93.diff` = `git diff 6580d8f d4b1c93`: 8 files (5 YAMLs, prereg,
    2 tests), no code change.
- **New plan.** bf0c0746… = base 1337c88a… + exactly 15 new items + the `hold` field removed from the 3 items. No
  other item or top-level key changed.
- **Live** (read-only, 06:53Z and 06:58Z): plan 1337c88a…, SHA256SUMS check OK, no HOLD, no w27b bundle.
- **Hygiene.** No account, host, path or e-mail in the added lines. Commit by the repository's noreply identity.

### Rev-3 non-blocking notes

- **R1.** `FIGS_V1D` stays pending forever if V1D fails. It has no data to draw in that case. The plan end is 2099, so
  this does not affect the controller's "finished" check.
- **R2.** `max_active` 5 is smaller than 3 lanes × queue depth 2. One lane's second slot can wait one tick. This is
  minor and the same as the base plan.
- **R3.** BUILD §9, lane-0 paragraph: the first lane-0 gap filler is `P2_XM_nft_c4428em6_s42` (900, already in the base
  plan), not smoke_full / pilot25.
- **R4.** `EXPECTED.ready_at_deploy_if_lock_pinned` = [V1E_CAL] is the static "no dependencies" list (p24.py:553), not
  the live decision. P3EL_R0 is also READY at deploy. Informational only.
- **R5.** `V1E_TEST_s4X` waits on its training with after_ended. If a training FAILs and a reviewed `_r2` is added
  later, the test will already have run and failed against the first attempt, so a `V1E_TEST_s4X_r2` would also be
  needed. These are the existing gate semantics, the same as V1C.
- **R6.** Rev-1 N1 / N2 remain open for the final report (low-pass percentage flag; P3E raw − EMA paired delta, layer
  and three-seed summary). Both are CPU work from the stats JSON / per-clip CSVs.

## What the rev-3 review did

- Lab host: four SSH connections, at least 30 s apart:
  - 06:53:13Z and 06:54:02Z, read-only;
  - 06:55:49Z, tests in `/tmp/rev27b3.*`, removed afterwards;
  - 06:58:24Z, read-only.
- No Slurm submission. No live file touched. csi-umi-q4 (PENDING) not touched.
- Local: scratch scripts in the session scratchpad. The dry run ran in WSL `/tmp`, removed afterwards.
- The only file written in the project tree is this review.

## Not verified (rev 3)

- No real GPU run of any 27b item.
- RSL run times: never measured, so only their 150-min limits are used above.
- Lane timelines are estimates from measured STATUS times plus the build report's §6 ETA, not a simulation of ws2
  foreign-user load.

---

# Rev 1 review (06:00–06:30Z, bundle d3009c3c…, 799 files): disposition was REJECT for B1; B1 is resolved above

Rev-1 header (superseded):

```
> DISPOSITION: REJECT
> CHECKS: math=PASS code=PASS literature=PASS dataset=PASS safety=PASS resume=FAIL
> MANIFEST: d3009c3c1716c71d37b2de6280d8fd6c3c4af4a7b5c64ccf0e8b6015b55a740f (799 files)
> REVIEWER: Claude-independent
> AUTHOR: Claude
> AUTHORIZATION: 2026-12-18 APPROVE WITH AMENDMENTS — Expr4 Phase 2
```

# Independent review: wave 27b (V1E = ACE-Step v1 NFT + Mean Ensemble reward; FIGS_P3E / FIGS_V1C / FIGS_V1E)

Reviewed 2026-12-22, 06:00–06:30Z. I did not write this wave. All evidence below comes from my own runs or my own
reading of the code. I did not rely on the build report's claims.

**Verdict.** REJECT because of one blocker (B1). It is a dependency-only fix: two YAML lines plus prereg text. No
math, code, data or GPU setting changes. Everything else I checked passes: parameters, reward math, calibration,
memory, statistics, prereg, tests, dry run and hygiene. Nine non-blocking findings (N1–N9) are listed after B1.

**Why `resume=FAIL` in the CHECKS line.** B1 is about how the pipeline continues and recovers after an upstream
FAIL, so I file it under `resume`. The code, math, data and safety of the wave itself pass.

## B1 (BLOCKER): a v1 DDPO failure leaves the V1E formal evaluation stalled forever

**What happens.**
- `V1E_TEST_s42` has `after_ended: [V1C_STATS_DDPO, V1E_nft_mean_s42]`.
- `V1C_STATS_DDPO` waits for `V1C_TEST_DDPO_s42..s44`, and each of those waits for its own `P2_V1D_ddpo_formal_s4X`.
- `P2_V1D_ddpo_formal_s42` needs `P2_V1D_smoke` PASS (`after`). `s43` and `s44` need `s42` PASS.
- If an `after` dependency is not PASS, the item is "stopped" and never gets a ledger record.
- An `after_ended` dependency with no record counts as pending forever (live `gates.py` `e4_pending`, lines 774–778;
  `e4_payload`, lines 808–816).
- So if `P2_V1D_smoke` fails, or `P2_V1D_ddpo_formal_s42` fails, these items never become READY: `V1E_TEST_s42`,
  `V1E_TEST_s43`, `V1E_TEST_s44`, `V1E_TEST_STATS` and `FIGS_V1E`. The three V1E trainings can all be PASS and the
  stall still happens.
- No in-controller recovery exists:
  - a `V1E_TEST_s42_r2` waits until `V1E_TEST_s42` is terminal, and that never happens;
  - a `P2_V1D_*_r2` helps only if it PASSes.
  - Recovery would need a new reviewed wave with renamed V1E test items and a prereg amendment.

**Evidence.** I loaded the live post-27a `gates.py` with the new plan 406fc770 and a synthetic ledger. Every
dependency was PASS, including V1E_CAL, V1E_smoke, the three V1E trainings and the V1C NFT tests.
- Scenario `P2_V1D_smoke` FAIL:
  - `P2_V1D_ddpo_formal_s42` "stopped: dependency e4x_P2_V1D_smoke has no accepted PASS".
  - `V1E_TEST_s42` "waits for e4x_V1C_STATS_DDPO to end".
  - `V1E_TEST_STATS` and `FIGS_V1E` wait.
- Scenario `P2_V1D_ddpo_formal_s42` FAIL: same result, through "V1C_STATS_DDPO waits for e4x_V1C_TEST_DDPO_s43".

**Why this blocks.**
- The user asked for V1E (Mean Ensemble, three seeds) to end in formal evaluation, statistics and listening audio.
  That evaluation depends on an unrelated arm that has never run:
  - `P2_V1D_smoke` was only PENDING (job 2184) at 06:24Z;
  - the DDPO-only abort guards can end v1 DDPO FAIL by design (27a review N4).
- The wave contradicts its own design rule. Prereg §3 (rev 2) and BUILD §9 order V1E_CAL by priority instead of a
  dependency "so that a V1D failure cannot block V1E". That avoids the deadlock on lane 0 but brings it back on lane 2.
- 27a review N6 accepted this stall only because "the NFT result (V1C_TEST_STATS) is not affected". Here the affected
  result is the main V1E deliverable.
- The fix costs no GPU time:
  - lane 0 trains V1D before V1E either way, because of the priorities;
  - lanes 0, 1 and 2 have queued work during a rebuild.

**Fix (concrete).**
1. `V1E_TEST_s42.yaml`: change `controller.after_ended` to `[V1C_TEST_STATS, V1E_nft_mean_s42]`.
   - `V1C_TEST_STATS` is the last lane-2 item that does not depend on V1D. It needs only V1C_TEST_BASE / s42–s44, and
     by 06:24Z BASE and s42 were PASS.
   - Keep the rest of the V1E chain unchanged: s43 after s42, s44 after s43, STATS after all seven tests.
   - "One GPU job at a time on ws3" still holds:
     - every controller job is submitted with `--gres=gpu:1` (`advance.py:334`);
     - `scontrol` shows `Gres=gpu:1` on <ws3-node> (06:14Z);
     - so Slurm itself serialises GPU jobs on ws3.
   - Priorities 17–20 < 21 still put the V1C DDPO tests first whenever both are READY. In the success case the order
     does not change: V1E s42 finishes training about an hour after V1D s44.
   - With the fix, my simulation gives `V1E_TEST_s42` past all dependency checks in the V1D smoke-FAIL scenario. Only
     the local LOCK-file check stopped it, because there is no /shared on my laptop.
2. Same rebuild, recommended:
   - Split `FIGS_V1C` (`after_ended` V1C_TEST_STATS + V1C_STATS_DDPO), which stalls the same way:
     - `FIGS_V1C`: source `ext/V1C_TEST_STATS/p3_test_stats.json`, `after_ended [V1C_TEST_STATS]`;
     - a new DDPO figures item: source `ext/V1C_STATS_DDPO/p3_test_stats.json`, `after_ended [V1C_STATS_DDPO]`.
   - Give the new item a name that is not a prefix-extension of another FIGS id, e.g. `FIGS_V1D`. With `FIGS_V1C` +
     `FIGS_V1C_DDPO`, the ORDER prefix `FIGS_V1C` becomes ambiguous and the builder skips both (compare the
     `P2_B3_NFT_exact_s42` skip in the dry-run log).
3. Prereg rev 3, before any V1E record:
   - §7: lane 2. `V1E_TEST_s42` waits for `V1C_TEST_STATS` and its own training. One GPU job at a time is kept by
     Slurm gres, and the V1E chain stays strict.
   - §3: make the "V1D failure cannot block V1E" sentence true for evaluation as well.
4. Then:
   - update the `test_w27b_v1e` YAML assertions;
   - rebuild the bundle and EXPECTED;
   - rerun `dryrun.sh 27b` (expect "V1E_TEST_s42 … waits for e4x_V1C_TEST_STATS to end");
   - have the YAML / prereg / EXPECTED delta re-reviewed.
   - All other findings below can carry over unchanged.

## Checks performed (evidence)

### 0. Pins and bundle
- Bundle and candidate files:
  - `reviewed/expr4_w27b_v1/SHA256SUMS`: sha d3009c3c…, 799 listed files plus SHA256SUMS = 800 files. `sha256sum -c`
    passes locally and on the lab host.
  - All 787 `expr4/` files have git blob hashes identical to `6580d8f`. The only tracked files left out are results /
    figures (excluded by rule).
  - The 12 non-expr4 files are identical to the launcher bundle `expr4_w27a_launch_v1` (SHA256SUMS 9323afe0…).
  - That launcher bundle differs from `expr4_p23b_v2` in `launch.py` only (1bda8aeb…, the reviewed 27a watchdog).
  - Compared with the 27a bundle b59ec1b4: +16 files, 6 changed (p3_calib, run_ext, train_variant, 3 tests), 0 removed.
  - Spec `p25_spec_27b.json` sha 22a39f1e… = EXPECTED `spec_sha256`. EXPECTED sha 2dc0558e…. `p24.py` sha ab14a462….
  - `base/27b/plan.json` = 1337c88a…. `generated/27b/plan.json` = 406fc770… = EXPECTED `new_plan_sha256`.
  - The new plan is the base plan plus exactly 12 items. No existing item and no top-level key changed.
  - `controller_code_change` false; plan_set, priority_set and hold_set are empty.
- Live controller, read-only SSH at 06:04:50Z and 06:24:48Z:
  - pins equal the spec `live_sha256`: plan 1337c88a…, SHA256SUMS b591bb88…, gates 7a1b1973…, advance 0a253ff5…,
    run_job 8a55dadc…, run.slurm d0cb8d56…, resource_guard 46dd4ca2…, handoff 8dee0bce…;
  - `sha256sum --check` OK, no HOLD;
  - no w27b bundle, no 27b reviews, no `ext/V1E*` or `ext/FIGS*` folder.
  - So no repin is needed while live stays at 1337c88a.

### 1. Parameters identical to v1 NFT formal: PASS
- My own script (`check_v1e_cfg.py`, outside the repo) resolves both training configs through
  `train_variant.apply_overrides` from the formal config. For seeds 42 / 43 / 44, the only differing keys are
  `train.ext.changed` (+ "reward") and the 14 `train.ext.reward.*` leaves.
- Every other key of the flattened resolved config is identical. That includes:
  - LR / AdamW / clip;
  - c_ref 1e-4, β 1, old_decay 1;
  - LoRA r8 / α8 / dropout 0 / to_q, to_k, to_v, to_out.0 / init_seed = 42, 43, 44;
  - 200 rounds, G 4, P 1, 4 timesteps per clip, default timestep sampling;
  - group-std advantage (eps 1e-4, clip 5);
  - checkpoints 0/50/100/150/200;
  - the v1 acestep block (82cd0d7b, shift 3, 50 steps, CFG 1, bf16);
  - no EMA in either. `WITH_REWARD` = reward / backend / seed / rounds, so EMA cannot be added.
- `expected_counts` are equal: 200 / 200 / 200 / 3200 / 800, val_rounds 0–200, evd.
- The fingerprints differ (the reward is fingerprinted).
- Plan items `V1E_nft_mean_s4X` vs `P2_V1_nft_formal_s4X` differ only in id, argv, status, accept.stage, `after`,
  priority and the per-item `ACESTEP_PROJECT_ROOT`. Both are lane 0 (5090), minutes 105, mem 40 GB / 6 CPUs, with the
  same env and python.
- `V1E_TEST_s42` vs `V1C_TEST_DDPO_s42` differ only in id / argv / status / accept / priority / after_ended.
- `V1E_smoke` has V1D_smoke's resources (48 GB / 8, 30 min, limits 30 / 31.5 GB).
- Lane-0 bound 100 GB / 16 CPUs / 600 min. Every item is inside it.

### 2. Reward: PASS
- `MeanEnsembleReward.train_scores` = `P3Scorer.raw` → `p3_math.components` → `R1`. This is the same function the
  Phase 3 trainer uses.
- Order of operations:
  1. z_M3, z_CE and z_PQ with the calibration (mean, std), floor 1e-6;
  2. AB_raw = (z_CE + z_PQ) / 2;
  3. z_AB with `stats.ab_raw`. Those stats come from the same clips, in the same order (`calibration_stats`).
  4. R1 = (z_M3 + z_AB) / 2, computed before the advantage.
- My hand-written formula matches with max |Δ| = 0.
- R1 minus the effective-weight linear form is constant. Group-std advantages of the two agree to 4.8e-7 (float32).
  This confirms prereg §2.
- Validation and EVD stay on M3:
  - `.score()` → `P3Scorer.score` → the same `reward.build_reward` M3. `train.reward` is unchanged by
    `v1_train_section`.
  - This is not a confound for H1: round 200 is fixed, validation selects nothing, and TEST scores E and F with one
    evaluator. The only in-training stop guard (all clips silent) does not depend on the reward.
  - See N8 for how to report it.

### 3. Calibration: PASS
- `V1E_CAL`:
  - refuses any split other than `train` and any keys outside CAL_KEYS;
  - requires a v1 train section;
  - takes the first 200 ids of `train_sequence`;
  - refuses ids that overlap VAL / TEST. Only the id columns of val.csv / test.csv are used. No audio is read, and no
    final_eval path appears; the launcher also refuses any `final_eval` string.
- Generation:
  - seed `seed_for("expr4_p3_cal", sample_id)` (P3 rule);
  - v1 initial LoRA with B = 0 (asserted);
  - CFG 1, 50 steps.
- Std guard: a std below 1e-3 or a non-finite score goes into `problems`. Then the item FAILs (`calibration_abort`),
  training is stopped because its `after` needs PASS, and there is no retry. `reward_settings` checks the 1e-3 floor
  again.
- `resolve_reward` accepts the calibration only if:
  - STATUS is PASS, not mock and not limited;
  - the file sha256 equals the STATUS output record;
  - there are no problems, the split is train, backend acestep_v1, item V1E_CAL, n = 200;
  - the ids are exactly the first 200 train ids, and disjoint from VAL / TEST.
- The settings (sha, ids sha, four mean / std pairs) go into `train.ext.reward`, so they are in the fingerprint.

### 4. Dependencies and order: FAIL (B1); everything else passes
- V1E_smoke `after` V1E_CAL. The trainings are `after` V1E_CAL and V1E_smoke, PASS required. Gate code:
  "stopped: dependency … has no accepted PASS".
- The controller never relaunches a recorded item. The launcher outcome says "retry: never".
- Tests: s43 / s44 chain after the previous test and their own training. STATS waits for all seven tests. FIGS wait
  for their statistics items.
- No item in the transitive dependency closure is held. Held items: fair_long_pair_s43 / s44, d1_gram_s45_A6_2560,
  P2X_RUB_full_pilot25_s42, P2_RSF_p8bstd_s44, P2_RSF_ts39_s44.
- Lane-0 interleaving:
  - Queue depth is 2 and every job uses `--gres=gpu:1` on a node with `Gres=gpu:1`, so jobs are serialised.
  - So V1E_CAL / V1E_smoke run between V1D items and delay V1D (and its V1C DDPO tests) by about 20–30 min.
  - V1D reads nothing V1E writes, and the outputs are separate folders. V1C correctness is unaffected, so I accept it.

### 5. Memory and launcher on lane 0: PASS (see N3, N4)
- Watchdog (`launch.py` 1bda8aeb):
  - tree RSS + swap stop at `slurm.mem_gb` (40 GiB training, 48 smoke / 40 CAL);
  - card ≥ 85 % (single RTX 5090, 32607 MiB, so the stop is at 27716 MiB = 27.07 GiB; `nvidia-smi -L` lists GPU 0
    only);
  - node MemAvailable < 6 GiB (node MemTotal 125 GiB, 117 GiB available at 06:04Z);
  - sampling 0.5 s / 1 s.
- Measured inputs:
  - v1 NFT formal F (STATUS): card peak 13.10 GB, torch peak 8.85 GB, RSS 7.19 / 6.55 / 7.54 GB, 2599 / 2610 / 2522 s.
  - 27a ws3 timeline: adding the M3 + Audiobox scorers costs +2.0–2.7 GB of card memory (8.1–8.8 → 10.8 GB).
- V1E code path: `run_train` builds the reward and closes it only after `TV.run` returns, so the training M3 server
  and Audiobox stay resident during the EVD. F closed its reward before the EVD.
- Estimates for V1E:
  - training phase ≤ ~14.6 GB;
  - EVD phase ≤ ~15.8 GB (≈ 49 % of the card);
  - RSS ≤ ~11 GiB, including the second M3 subprocess during the EVD;
  - V1E_CAL ≈ 13.8 GB (27a's pre-fix measurement of the same generator + scorer coexistence; p3_calib does not
    release the generator) ≈ 42 %.
  - All have more than 11 GB of margin to the 85 % stop.
- Smoke measurements:
  - V1E_smoke measures the training-phase peak (trainer reserved VRAM, card used, launcher RSS), and training waits
    for smoke PASS. There is no automatic link to the EVD-phase peak (N3).
  - Between V1E_smoke and V1E s42, V1D s43 / s44 run for hours, so the coordinator can read the smoke peaks first.

### 6. Statistics and test protocol: PASS (see N1)
- `V1E_TEST_s4X` uses the V1C protocol:
  - `p3_test`, backend acestep_v1, `formal_test` seeds, P3_TEST_shared refs;
  - ws3 (lane 2, hostname assert in run.slurm);
  - generator released before scoring (27a code).
- `ext_state` reads the run's own resolved init seed, so it works for `v1e_train` runs. The end-to-end test passes.
- `V1E_TEST_STATS`:
  - every record is compared with V0, and the named pairs `[E_s4X, F_s4X]` use F as comparator;
  - prompt bootstrap 4000 (rng 42), FAD 1000;
  - `gq_gate` margins unchanged, plus `success_layer` (A / A(CLAP) / B / FAIL);
  - replication per group (`v1e_mean`, `v1e_vs_nft_formal`, `nft_formal_c1e-4`): one strict sign over three seeds,
    and the s42 CI must exclude 0;
  - refuses mixed cards, seed rules or backends.
- The low-pass flag is not computed automatically (N1).

### 7. Figures: PASS (see N2; FIGS_V1C stall in B1 fix 2)
- `figs27b.run`:
  - reads only `ext/<ID>/<name>.json` (regex-checked) and writes only its own folder;
  - CPU, matplotlib Agg. `test_figs_report` passed with the cluster venv.
  - A missing source is listed and the item ends FAIL after drawing the sources that exist.
  - `after_ended` means it also runs after a FAILed statistics item.
- `FIGS_P3E` covers R0 / R1 / R2 / R3 records (ema_final, raw_final, valsel):
  - vs B0 and vs R0 EMA at the same update, with CIs;
  - GQ vs B0;
  - centroid / roll-off among the metrics.

### 8. Prereg: PASS (wording of §3 / §7 to change under B1)
- `efd816e` was authored 03:49Z and committed 05:20Z (rebased). No V1E record exists on the cluster (06:04Z,
  06:24Z). Rev 2 (6580d8f) changes wording only.
- It contains the question (H1 E vs F per seed, H2 E vs V0), the fixed-parameter table, calibration, protocol,
  three-layer criteria with A(CLAP) and NONINF ≠ improvement, the replication rule, failure handling (no retry, at
  most one reviewed `_r2`) and the non-claims.
- Listening audio:
  - The text reads "12 public prompts … for local listening; whether the clips go onto the listening website is the
    user's decision; this design makes no website request". No website item exists.
  - The EVD goes through `score.evd` → `gen_set` with seed `seed_for("expr4x_gen", pid, "0")` (`ext/gen.py:47`), the
    same path as F's EVD.
  - F_s42's EVD `per_clip.csv` holds all 12 ids (x_dev_001 004 008 010 026 030 048 061 066 074 077 079) at k = 0.

### 9. Tests: PASS
- Lab host <ws-node>, CPU only (`CUDA_VISIBLE_DEVICES=`, nice 10, OMP 4, `-p no:cacheprovider`):
  - setup: the bundle copied to `/tmp/rev27b.*` (sha OK) with GCCA_ROOT set and the EXPR4_* env unset; the folder was
    removed afterwards (checked at 06:24Z);
  - files: test_phase3_ext, test_reg_ckpt_diag, test_ddpo_checkpoint_step, test_phase3_trainer, test_w27b_v1e,
    test_w27a_v1c;
  - result: **96 passed, 0 failed, 0 skipped**, 80 s.
- The build report's known failures predate 27b. I ran them on local copies:
  - 27a bundle: `test_ext_infer::test_handlers_cover_contract` and `test_reg_match` fail 4 tests (2 float-equality
    asserts plus the digest loop);
  - 27b bundle: 3 fail, the same tests minus the digest loop that 27b fixed.

### 10. Dry run: PASS
- My re-run of `dryrun.sh 27b` (stamp 20261222T061137Z):
  - precheck PASS, 12 items verified;
  - "133 pre-existing items without a record: 133 identical decisions, 0 different";
  - only V1E_CAL is READY;
  - fake deploy, duplicate refused ("live plan / code are not this wave's pins"), rollback restores, `sha256sum` OK;
  - rc 0. The WSL temp folder was removed.
- Live is still 1337c88a (above).

### 11. Hygiene: PASS
- The added lines of 0512abe..6580d8f (22 files) contain no account name, home path, host or e-mail. The only match
  is a test assertion that forbids `/shared/` and `/home/`.
- Commit metadata uses the repository's GitHub noreply identity, as earlier commits do.

## Non-blocking findings

- **N1. Low-pass flag.**
  - Prereg §5 promises flags at < 5 % (no note), 5–10 % (noted) and ≥ 10 % (flagged).
  - `p3_test_stats` reports centroid / roll-off paired deltas in Hz, with CIs and replication, but no percentage and
    no flag.
  - Compute the flag in the report from `per_clip_p3.csv` (comparator absolute means). CPU only.
- **N2. FIGS_P3E scope.**
  - `p3e_test_stats` computes GQ vs B0 only and no `layer`, so FIGS_P3E has no A / A(CLAP) / B column.
  - Raw vs EMA appears as parallel rows (each vs B0 / R0), not as a paired raw − EMA delta.
  - Figures are per seed. There is no three-seed replication summary for P3E.
  - The report must add these from the stats JSON / per-clip files (CPU) to meet the request for raw/EMA comparison
    and the required figures (「raw/EMA 比較及必要圖表」).
- **N3. EVD-phase memory.**
  - The training reward stays loaded during the EVD (§5), and the smoke has no EVD, so the highest phase is not
    measured before training.
  - The margin is large (≈ 16 vs 27 GiB).
  - A future wave could close the reward before `run_evd`.
  - The BUILD §9 / prereg §7 peak estimates (card 14.5–15.5 GB, RSS 8.5–9.5 GB) are a little low for the EVD phase.
- **N4. Watchdog on the 5090.**
  - The 5090 node is also the login host. A non-Slurm process using more than ~11 GB of card memory, or node RAM
    dropping below 6 GiB, would stop V1E. Both are unlikely.
  - Other Slurm GPU jobs cannot share the card (gres).
  - The launcher also sets MKL / OpenBLAS / NumExpr threads = OMP_NUM_THREADS (4). F ran under `expr4_p23b_v2`
    without this. The effect is CPU-side, at float-rounding level.
  - Add a line to prereg §4 under "non-training differences".
- **N5. V1D delay.** Accepted (§4). Tell the user that the V1C DDPO TEST results shift by about 20–30 min.
- **N6. TEST z / R columns.**
  - V1E_TEST uses `ext/P3_CAL` (1.5 Base) stats for the descriptive z / R columns, so the TEST "R1" is not the V1E
    training reward (V1E_CAL scales).
  - Report raw M3 / CE / PQ deltas. This is already stated in prereg §5; repeat it in the report.
- **N7. N2 of 27a still applies.** `train.with_retries` re-runs a single clip generation up to 2 times in-process
  (same seed). This is not a controller retry.
- **N8. Reporting M3.**
  - V1E's validation / EVD M3 is the M3 of a model trained on R1. Do not present it as "reward progress".
  - CE / PQ gains of E over F are not independent evidence (prereg §6 layer 0).
- **N9. BUILD report.**
  - The §9 statement that V1D cannot block V1E holds for CAL / training only (B1).
  - §6 ETA is extrapolated (as stated).

## What this review did

- Lab host: three SSH connections (06:04:50Z read-only; 06:12:48Z tests in `/tmp/rev27b.*`, removed;
  06:24:48Z read-only).
  - No Slurm submission. No live controller file touched; pins were re-read and unchanged.
  - No job signalled. csi-umi-q4 not touched (it was no longer in squeue).
- Local:
  - `dryrun.sh 27b` in WSL `/tmp` (removed);
  - small scratch scripts and test copies in the session scratchpad (removed);
  - the candidate bundle was re-checked afterwards: `sha256sum -c` OK, no `__pycache__`.
  - The only file written in the repository tree is this report.

## Not verified

- No real GPU run of V1E_CAL, V1E_smoke, training or test. Memory is estimated from F's STATUS and 27a's
  measurements.
- Real v1-Base CE / PQ spread (std ≥ 1e-3 expected; the guard handles a failure).
- The fixed YAML (B1). It needs a delta re-review after the rebuild.
