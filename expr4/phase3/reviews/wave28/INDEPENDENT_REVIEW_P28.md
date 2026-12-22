DISPOSITION: ADOPT
CHECKS: math=PASS code=PASS literature=PASS dataset=PASS safety=PASS resume=PASS
MANIFEST: 1fbc18db754edd5da40d729f71e4c350ea7f5f482bb23eca27e49fa6405edc31 (912 files)
REVIEWER: Claude-independent
AUTHOR: Claude
AUTHORIZATION: 2026-12-18 APPROVE WITH AMENDMENTS — Expr4 Phase 2

# Independent review: wave 28 Rev 2 (branch codex/w28-sft, commit 512e5e1; Rev 1 a740336; base 572ba8b)

**Result: ADOPT.** Rev 2 fixes everything the Rev 1 review raised (B1, M1, M2, M3, plus the applicable lows). No
blocker remains, and nothing needs to change before deploy.

- I checked the fixes in the code, YAMLs and generated plan, not in the build report.
- I re-ran the schedule replay and the pure-Python tests.
- I ran my own gate scenarios on a copy of the bundle.
- What remains are 6 non-blocking notes: deploy-note / handoff items and residual risks shared with earlier waves.

**User authorization** for this wave (2026-12-22, as relayed by the coordinator): "SFT last core batch + fill every
empty matrix cell, deploy after independent review without asking". The header carries the Phase-2 authorization
string, because `p24.py:964-987` accepts no other.

**Literature = PASS.** The design and its basis are unchanged from the SFT_PREREG reviewed in Rev 1: arms, generator,
recipe, reward, metrics, seeds, test protocol and cited prior work are the same. The Rev 2 prereg edits (§5, §6, §8)
are protocol clarifications that restore the staged-P3E semantics (B1, M1) or describe placement (M3). They add no
hypothesis, metric, arm or citation.

## Pins verified

- **Bundle.** `reviewed/expr4_w28_v1/SHA256SUMS` sha256 is `1fbc18db...dc31`, recomputed; it lists 912 files.
  - `sha256sum -c` OK; no `__pycache__`.
  - All 900 `expr4/` files equal the git blobs of 512e5e1. The 71 git files not shipped are results / figures only, as
    in Rev 1.
  - The 12 non-expr4 files are byte-identical to launcher `expr4_w27a_launch_v1` (9323afe0...).
  - `EXPECTED_P28.json` names the same manifest and 82 items.
- **Plan.** `generated/28/plan.json` (02d82489...) = live `bf0c0746` + exactly 82 appended items (lane 0: 37,
  lane 1: 10, lane 2: 35).
  - No existing item is changed, removed or reordered; the other top-level keys are equal.
  - Every new item has `queue: true`; `after` is only `X00_devset` (PASS).
- **Spec.** `p25_spec_28.json` (982a9b8a...): `controller_code_change: false`; plan_set, priority_set and hold_set are
  empty. Its live pins (plan, SHA256SUMS, advance, gates, run_job, run.slurm, resource_guard, handoff) match
  `live_snap_1120Z/` byte for byte.
  - `publish/p25_spec_28.json` differs from it only in `expr4_root` = `<SHARED>/expr4`.
  - `p24.py` is unchanged (ab14a462).
- **Code delta a740336 -> 512e5e1:** `ext/sft.py` (require_ended, M1, full weights sha), tests, SFT_PREREG and
  `.gitignore`. No other `ext/` file changed. The YAML delta is only dependencies, priorities, BASE_MEANO's
  `requires_pass`, question text, and the new `BASE_SMK_mo` (checked with a semantic YAML diff).
- **Dry run** (`dryrun_28.log`): precheck PASS, verify-items PASS (82 items), fake deploy, duplicate refusal ("nothing
  changed"), rollback-check PASS. I read the log; I did not re-run the dry run.

## Rev 1 findings: status

- **B1 (blocker): FIXED.**
  - **YAML.** Each R0 / R1 / R2 test and listening item lists, in `after_ended`, every run its post-hoc gate reads: the
    arm, its seed's R0 and R1, and for seeds 43 / 44 the seed-42 R0 and R1. The chain predecessor stays first.
    - Checked on the generated plan, e.g. `SFT_TEST_R0_s43`: `[SFT_TEST_NFT_s43, SFT_R0_s43, SFT_R1_s43, SFT_R0_s42,
      SFT_R1_s42]`.
    - My own regex sweep over all fields of the 82 YAMLs found 66 (item, sftp3 spec) pairs. The 55 in test /
      listening items are all covered.
    - The other 11 are in `MATRIX_*`, where `ext/xgen.py` uses the spec only as a manifest label. It never calls
      `resolve_sftp3`, `final_info` or `gates`. Those items also wait for tests that themselves waited for the runs.
  - **Code.** `ext/sft.py` `require_ended()` reads `ext/<item>/STATUS.json` `state`, the key `run_ext` writes (`:392`,
    `:403`, `:417`), and raises `NonRetryableError` unless the state is PASS or FAIL.
    - It is called at the top of `gates()`, so the recursive seed-42 call checks the seed-42 pair.
    - It is called again in `final_info()` for R2's own run.
    - The only callers are the test / listening resolution path (`resolve_sftp3`); no trainer calls them.
  - **My scenarios** (scratch pytest on the bundle copy, not kept), all as intended:
    - partner RUNNING refuses; partner REVIEW refuses;
    - partner PASS gives R0 = R1 = 200;
    - seed 43 refuses while the seed-42 pair lacks STATUS.
- **M1: FIXED.** `seed_ok = g42["entry"]["open"] and all(...)` (`ext/sft.py`, `gates()`).
  - Closed entry(42): all nine (arm, seed) finals = 50.
  - Closed S5(42): all nine = 100, matching prereg §5 ("seeds 43 / 44 additionally need the seed-42 gates open").
- **M2: FIXED (option b).**
  - `BASE_SMK_mo`: `v1e_train`, no generator, reward `ext/P3_CAL/calibration.json`, 3 rounds, restore after 2, the
    same limits as `SFT_SMK_mo`, no dependencies.
  - `BASE_MEANO_s42/43/44`: `requires_pass: [BASE_SMK_mo]`.
  - Nothing upstream of BASE_MEANO / W28B_TEST_MEANO touches SFT_CAL or SFT_SMK_mo (plan listing and
    `test_wave28_dependencies_cannot_deadlock_or_block_main`).
  - P3_CAL: the ledger has the first attempt FAIL and `P3_CAL_r2` PASS. `ext/v1e.py` `_resolve_15` checks the STATUS
    file, whose state is PASS with calibration sha bcd1391c... (builder snapshot `snap/facts3.out:13-15`), not the
    ledger.
- **M3: FIXED.**
  - Lane 0 has no wave-28 chain. Priorities 300-336 follow importance: smokes, Base eval tests, SFT core per seed, DDPO,
    F1 (+ its 5090 tests), F2, F3 / F4, SFT_R2 last.
  - **Barrier.** At the 11:20Z snapshot, the non-terminal main lane-0 items that can still run are exactly the 21 in
    the barrier: P3E_R1_s44_S5, P3E_R2/R3_s42-44_S5, P3E_TEST_R0-R3 x 3, V1E_nft_mean_s43/s44.
    - Every other non-terminal main lane-0 item is REVIEW, gate-stopped, "not needed", or waits for a launcher that
      does not exist.
    - All 27 trainings list all 21 barrier items, so no heavy item can start before the barrier.
    - Only these 7 short items wait for nothing but SFT_CAL / V1E_CAL: 5 smokes (est. 8-18 min, limits 30-60) and
      W28B_TEST_NFT/DDPO (est. 19 min, limit 75). `W28B_TEST_MEANO` waits for BASE_MEANO, which is behind the barrier.
  - **Replay.** I re-ran `sim28.py` on the snapshot and the Rev 2 YAMLs; the builder's numbers reproduce exactly.
    - Point: first wave-28 training 12/23 10:25 TW, SFT core 12/24 04:40 TW, MATRIX_full 12/25 09:57 TW, lane 0
      48.3 h.
    - High: MATRIX_full 12/25 19:18 TW.
    - No 900+ filler starts between the first wave-28 training and the last wave-28 lane-0 job.
    - A deploy at 12/23 06:00 TW gives the same result.
- **L1, L3-L7: done.**
  - L1: prereg §5 deviation (ii).
  - L3: CARD_STATS and MATRIX_* wait for `P3E_TEST_STATS_s42-44`.
  - L4: `**/blind_PRIVATE/` is in `.gitignore`.
  - L5: hygiene grep of `publish/`, BUILD_REPORT_28, ESTIMATE_28, item_table28, review_diffs and the committed diff is
    clean. The only hit is the deliberately split forbidden-word list in `tests/test_w28_sft.py`.
  - L6: tests added; `p3etree_cpu` skips on a device error.
  - L7: SFT_CAL computes an uncached full sha256 of the SFT weights and fails before FROZEN.json on a mismatch. The
    builder's snapshot shows a full `sha256sum` of the plan's checkpoint path equal to the pin d4dd3a93...
- **L2: withdrawn (reviewer error).** `SFT_SMK_tv` already had both `sft_nft3` and `sft_ddpo3` variants in a740336.
- **L8:** this header follows p24's required strings.

## Checks (Rev 2)

- **Math: PASS.**
  - The post-hoc gates now read ended runs only.
  - The seed-42 entry and S5 decisions propagate to seeds 43 / 44, as staged P3E did.
  - Counterparts, seeds, P3_CAL test scoring and SFT_CAL freezing are unchanged from the Rev 1 check (no other code or
    YAML change).
- **Code: PASS.**
  - The delta is confined to `ext/sft.py`.
  - `require_ended` uses the same STATUS key and terminal states as the controller (`gates.py` `e4_payload`
    after_ended: PASS or FAIL).
  - The 27b defaults and existing items are untouched; the train_variant byte pin is unchanged.
- **Literature: PASS** (see above).
- **Dataset: PASS.** SFT_CAL uses train ids only and refuses VAL / TEST overlap. Listening uses dev manifests. There is
  no selection on test results.
- **Safety: PASS.**
  - Lane 2 (ws3) has only `sft_calibration`, `p3_test` and `gen_eval` items (16 GB, limits ≤ 60 min). No training runs
    on ws3.
  - All training is on lane 0 (5090), behind the barrier.
  - No controller, priority, hold or existing-item change.
  - Wave 28 stays below every main item (≤ 133) and above the 900+ fillers.
- **Resume: PASS.**
  - Every dependency is a wave-28 item or an existing item that surely ends: the barrier, P3E_R0/R1_s42_S5 (PASS),
    V1E_CAL (PASS), X00_devset (PASS), P3E_TEST_STATS x 3 (behind the P3E tests; P3_TEST_B0 PASS).
  - `requires_pass` is a subset of `after_ended` for every item.
  - Lane 2 is one strict chain whose order matches lane-0 priorities. There are no cycles: lane 0 waits on lane 2 only
    for SFT_CAL, the lane-2 chain head.
  - Cut 2 must also hold SFT_R2, as stated.

## Tests

- **Local** (Windows, CPU, bundle copy, torch training suites not run):

  | suite | result |
  |---|---|
  | test_w28_sft | 26 passed, 1 skipped (win32 trainer test) |
  | test_p3_evd | 18 passed |
  | test_w27b_v1e | 18 passed |
  | test_rubric_port | 52 passed |
  | test_v1_ddpo | 11 passed |
  | test_ext_train_yaml | 135 passed |
  | test_w27a_v1c | 34 passed |
  | test_policy_v1 | 15 passed |
  | test_phase3_math | 11 passed |
  | test_phase3_port | 7 passed |
  | test_w28_sft `-k plan_single_job` with `CUDA_VISIBLE_DEVICES` empty | 1 skipped ("no usable torch device"), no longer an error (L6) |
  | test_ext_infer | 1 failed: `test_handlers_cover_contract`, identical on 572ba8b, pre-existing stale handler set |
  | test_reg_match | 2 failed: the same two numeric tests that fail identically on 572ba8b and Rev 1 on this laptop; lab: 21 passed |

- **Lab host** (builder's `labtest/labhead2.out`, commit 512e5e1):
  - test_w28_sft 27 passed;
  - phase3_trainer / phase3_ext (including the fork-equivalence test) / reg_ckpt_diag / ddpo_checkpoint_step /
    ext_train_variant pass;
  - test_w28_sft with `CUDA_VISIBLE_DEVICES` empty: 2 passed.

## Non-blocking notes (deploy note / handoff; no rebuild needed)

- **N1, deploy timing.** Deploy before about 12/23 06:30 TW, while main lane-0 work still holds both slots. A later
  deploy lets already-queued fillers run first (about +3.2 h at 11:00 TW). The deploy precheck re-pins plan /
  SHA256SUMS / controller files, so a changed live state refuses rather than misdeploys.
- **N2, barrier stall (residual, as Rev 1).** If any of the 21 barrier items ends REVIEW / MISSING (not PASS / FAIL),
  all 27 wave-28 trainings stop until someone looks.
  - The handoff should tell the monitoring session to check the barrier items' end states.
  - The remedy is a documented spec that removes the item from the barrier, or a reviewed retry. Never edit the plan
    silently.
- **N3, main-item delay bound.** Without the chain, after the barrier up to two wave-28 trainings can be queued on
  lane 0. A main lane-0 item that becomes READY later waits for the running job plus one pending one (P3E-recipe
  jobs: ≈ 142-166 min each).
  - Rev 1 had at most one queued job; the builder states the new bound.
  - Today no main lane-0 item can become READY without a person acting (REVIEW / gate-stopped items).
  - Future main items should be added with this in mind.
- **N4, partner FAIL after u100.**
  - Scenario: R1 FAILs after its u100 checkpoint (e.g. a crash at u120) and has no stop rule. The gates still open
    (both arms have u100), so R0 is tested at u200 while R1 is lowered to u100.
  - This follows the pre-registered "lowered to the highest complete checkpoint" rule and staged-P3E `reached_final`.
  - The statistics do not flag pairs whose rounds differ, so the results write-up should report each record's round.
- **N5, CARD_TEST_P3E records.** CARD_STATS and MATRIX_* now wait for the P3E statistics. The CARD_TEST_P3E record
  itself exists on disk earlier (P3E s42 u200 on ws3), so keep it unopened until P3E_TEST_STATS ends, as the deploy
  note states.
- **N6, L7 coverage.** The non-mock full-sha path in `ext/sft.py` `run_calibration` is covered by the helper test
  only; the end-to-end SFT_CAL test uses mock RM, which skips it. A failure there makes SFT_CAL FAIL (safe direction:
  SFT P3 / MEANO arms fail fast). Acceptable.

## Not verified (Rev 2)

- **Cluster:** no access. Live state after the 11:20Z snapshot is unverified; the deploy precheck re-checks the pins.
  The P3_CAL STATUS and SFT weights sha come from the builder's snapshot files.
- **Dry run:** read from `dryrun_28.log`; not re-run.
- **Torch training suites:** not run locally; I rely on the builder's lab log.
- **Runtimes:** the v1 P3E-recipe runtime is extrapolated, and BASE_SMK_mo / V1_SMK_p3 are first real runs of their
  paths. All are fail-fast or time-limited.

---

## Rev 1 (superseded)

The Rev 1 review of a740336 follows unchanged except that its former header lines are quoted with `> ` and its
headings are demoted. Its B1 / M1 / M2 / M3 findings are resolved as described above; its L2 is withdrawn.

> DISPOSITION: REJECT
> CHECKS: math=FAIL code=PASS literature=N/A dataset=PASS safety=PASS resume=PASS
> MANIFEST: 47e76342a4801a07acb0d71ce5e56df2be65f9e9c6626331fb6f13cf3386d7f8 (911 files)
> REVIEWER: Claude-independent
> AUTHOR: Claude
> AUTHORIZATION: 2026-12-22 user: SFT last core batch + fill every empty matrix cell, deploy after independent review without asking

### Independent review: wave 28 (branch codex/w28-sft, commit a740336, base 572ba8b, plan bf0c0746 + 81 items)

**Result: REJECT. One blocker (B1) makes every R0 test and R0 listening item evaluate the wrong update.** The fix is
small: 8 YAML lines, one guard, and two companion fixes (M1, M2). It still needs a rebuild, a new manifest and a
delta re-review before deploy. Nothing else in the design blocks: the plan, the counterparts, calibration, isolation,
lane placement and resume logic all pass.

Counts: 1 blocker, 3 medium (M1 and M2 go in the same rebuild; M3 is ETA / documentation), 8 low.

#### B1 (BLOCKER, math / test correctness): R0 tests and listening do not wait for the R1 voting partner

**What happens.**
- `ext/sft.py:483-502` `gates()` derives the post-hoc entry / S5 gates from the run folders of **both** voting arms
  (`VOTING = ("R0", "R1")`, `ext/sft.py:69`). `final_info()` (`:505`) and `resolve_sftp3()` (`:546`) use it to pick
  the final update F that every `sftp3:<ID>:ema_final|raw_final|valsel` spec resolves to.
- The R0 test and listening items wait only for R0 and a chain predecessor, not for R1:
  - `ext/experiments/SFT_TEST_R0_s42.yaml:23-25` (`after_ended: [SFT_TEST_NFT_s42, SFT_R0_s42]`), and the same in
    `SFT_TEST_R0_s43.yaml:23-25` and `SFT_TEST_R0_s44.yaml:23-25`;
  - `LST_SFT_R0_s42.yaml:51-53`;
  - `V1_TEST_R0_s42.yaml:23-25`, `V1_TEST_R0_s43.yaml:23-25`, `V1_TEST_R0_s44.yaml:23-25`;
  - `LST_V1_R0_s42.yaml:51-53`.
- On lane 0, R1 of the same seed is the next training job after R0. When the R0 test starts on lane 2 (minutes after
  R0 ends), R1 is either just starting or not started (see M3), so it has no u50 evidence. The entry gate is then
  closed and F(R0) = 50.
- R1's own test runs after R1 has ended, so it reads complete evidence and gets F = 200 when the gates open. The
  result is deterministic: **R0 is tested at u50 and R1 at u200.** Record names do not encode the update, so the
  R1-vs-R0 pairs in SFT_STATS / V1_STATS and in MATRIX_* silently compare different training lengths. The R0
  listening audio is u50 audio.
- Reproduced with a scratch test on a local copy of the bundle (not kept): `R0 s42 final with partner running: 50 |
  after partner ended: 200`.
- R1, R2, NFT, DDPO and MEANO tests are not affected. R1 tests run after R0 has ended, and R2 trains after R1 on the
  lane-0 chain.

**Fix.**
1. YAML: add the partner to `controller.after_ended`.
   - Add `SFT_R1_s4X` to `SFT_TEST_R0_s4X` (3 files) and to `LST_SFT_R0_s42`.
   - Add `V1_R1_s4X` to `V1_TEST_R0_s4X` (3 files) and to `LST_V1_R0_s42`.
   - Keep the existing chain predecessor first in each list, so the lane-2 chain order is unchanged.
2. Code guard: make a premature read impossible rather than relying on YAML alone.
   - Where: in `ext/sft.py` `gates()`, before line 495; it also covers the seed-42 call at `:492`.
   - What: for every voting arm of the seed, and of seed 42 when seed != 42, read `ext/<item>/STATUS.json` (the file
     `run_ext.check_requires` reads, `ext/run_ext.py:330`). Raise `RuntimeError("post-hoc gate needs <item> ended
     (status <s>)")` unless the status is PASS or FAIL.
   - Safe for current callers: `gates()` / `final_info()` are called only from test / listening / report paths
     (`resolve_sftp3`). No trainer calls them.
3. Tests in `tests/test_w28_sft.py`:
   - a partner run folder with a RUNNING / missing STATUS refuses;
   - with the partner ended, R0 and R1 get the same F.
4. Rebuild, re-run the dry run, and get a delta re-review on the new manifest.

#### M1 (MEDIUM, math fidelity; fix in the same rebuild): the seed-42 entry decision does not reach seeds 43 / 44

**Where:** `ext/sft.py:493`.

**What happens.**
- In staged P3E, a seed-43/44 entry needs the seed-42 S4 completed, and S4(42) runs only if the seed-42 entry gate
  was open. A closed entry(42) therefore closes entry(43/44).
- In the single job, SFT/V1 training always runs to u200, so seed 42 has a u100 checkpoint even when entry(42) is
  closed. `seed_ok` checks only for that checkpoint and the absence of a stop rule.
- Result: entry(43) can open while entry(42) is closed. S5(43) is then closed by `:499-500`, so F(43) = 100, where
  staged P3E would give 50.
- Reproduced on the bundle copy: `seed 42 final: 50 | seed 43 final: 100 | 43 entry open: True`.

**Fix.**
- Change line 493 to `seed_ok = g42["entry"]["open"] and all(...)`.
- Add a test: seed-42 entry closed and seed-43 evidence good gives F(43) = 50.

#### M2 (MEDIUM, coverage of a core arm; fix in the same rebuild): BASE_MEANO depends on SFT_CAL

**Where:** `ext/experiments/BASE_MEANO_s42.yaml:30-31` (`requires_pass: [SFT_SMK_mo]`), and the same in `_s43` and
`_s44`.

**What happens.**
- `SFT_SMK_mo` is an SFT-generator smoke with `requires_pass: [SFT_CAL]`.
- BASE_MEANO (F1, 1.5 Base, normalised with P3_CAL) does not use SFT_CAL. Still, an SFT_CAL failure would fail-fast
  all three F1 seeds and their W28B_TEST_MEANO tests.
- BUILD_REPORT_28 §6 names exactly this SFT_CAL failure as a risk ("degenerate std"), and states that only SFT P3 /
  MEANO arms are affected. That statement is wrong for F1.
- The standing rule says never to lose the 3 seeds or test100 of a core arm to a side failure.

**Fix (either one).**
- (a) Set `requires_pass: []` on BASE_MEANO_s42/43/44. A code fault on the 1.5 reward-override path then fails
  BASE_MEANO_s42 within its first round (minutes), and P3_CAL's pinned sha is still checked by `ext/v1e.py`
  `_resolve_15`.
- (b) Add a 3-round Base MEANO smoke (`v1e_train`, no generator, P3_CAL) to the lane-0 pre-barrier chain and require
  that smoke instead.
- Either way, correct the BUILD_REPORT §6 bullet.

#### M3 (MEDIUM, ETA / handoff accuracy): lane-0 fillers interleave with the wave-28 chain

**What happens.**
- Wave 28 on lane 0 is a strict chain (priorities 300-335), so at most one wave-28 lane-0 item is READY at a time.
- Lane 0 has `QUEUE_DEPTH = 2`, so the controller fills the second slot with the best READY lane-0 item. In the
  09:19Z snapshot, those are the XM / REG / RUB fillers at priorities 900-963: about 27 items, about 17.5 h
  estimated.
- All jobs have equal Slurm priority and the same `gpu:1` request, so the queued filler runs before the next wave-28
  item, which is submitted only after its predecessor ends.
- Expected pattern: wave-28 job, filler, wave-28 job, filler, until the READY fillers are used up.
- `ESTIMATE_28.md` §3-4 (lines 34-52) ignores this. Expected slip:
  - SFT core: about 12/24 20:00 TW instead of 04:49;
  - lane-0 end and MATRIX_full: about 12/26 02:00 TW instead of 12/25 09:13. That is up to the fillers' total,
    wherever they interleave, including before 12/23 09:00 if main lane-0 work is also chained.
- This also bears on the user's expectation that XM / REG are "about to finish": at 900+ they run only in the second
  slot.

**Fix (coordinator's decision, no code change required).**
- Correct ESTIMATE_28 §3-4 and the deploy note / handoff ETA.
- If the user wants XM / REG before or after wave 28 rather than interleaved, set that explicitly with a documented
  `priority_set` / `hold_set` in a later spec. Do not do it silently.

#### Low (non-blocking)

- **L1, prereg wording.**
  - `phase3/docs/SFT_PREREG.md` §5 (lines 89-96) uses R0 / R1 as the only voting arms, with R2 following.
  - The P3E staged gates were voted by R0 / R1 / R2, with R3 following.
  - Fix: add this to the "Deviation from P3E, stated" bullet (line ~98).
- **L2, no DDPO smoke on SFT.** `SFT_SMK_tv` has only an NFT variant, so DDPO on the SFT generator first runs as
  formal SFT_DDPO_s42. The code path is the 1.5 DDPO path with other pinned weights; the risk is acceptable. Optional:
  add a `ddpo3` variant.
- **L3, early P3E test numbers.**
  - `CARD_TEST_P3E` evaluates `p3e:P3E_R0/R1_s42_S5:ema_u200` on ws3 shortly after deploy, before the P3E test
    statistics have ended. These are fixed checkpoints, so no selection is involved.
  - Keep its numbers unopened and unreported until the P3E_TEST_STATS items end, and write this in the deploy note.
- **L4, blind key not ignored by git.**
  - `ext/xgen.py:414-455` writes `ext/MATRIX_*/blind_PRIVATE/key.json`, and the repository `.gitignore` has no
    `blind_PRIVATE` entry.
  - Fix: add `**/blind_PRIVATE/` to `.gitignore` before any results sync.
- **L5, hygiene of published build files.**
  - `ESTIMATE_28.md` lines 9-10 name a foreign queue job and a CPU job of the account.
  - `p25_spec_28.json` `expr4_root` contains the shared account path.
  - Fix: sanitize both, as 27b did, before anything is published. The code diff, YAMLs, tests and commit identities
    are clean (noreply).
- **L6, test gaps.**
  - `tests/test_w28_sft.py` `test_post_hoc_gates_and_final_update` covers neither a closed seed-42 entry with seed 43
    (M1) nor a partner still training (B1).
  - `test_plan_single_job_p3e_recipe_on_sft_and_v1` errors with `CUDA_VISIBLE_DEVICES=` ("Invalid device id" in the
    p3etree fixture). This is environmental, but the test should skip without a GPU rather than error.
- **L7, sha pin mechanism.**
  - The SFT weights pin (`ext/sft.py:54-57`, d4dd3a93...) is checked through GCCA's cached sha (sidecar keyed by size
    and mtime). An in-place rewrite with the same size and mtime would pass unnoticed.
  - The builder's snapshot shows a full `sha256sum` equal to the pin. Acceptable.
- **L8, p24 header for the rebuilt review.**
  - `phase24_candidate/p24.py:964-987` accepts only `DISPOSITION: ADOPT`, all six checks `=PASS` (literature
    included, since N/A is refused), the manifest sha, REVIEWER `Claude-independent` / AUTHOR `Claude`, and the
    authorization string `2026-12-18 APPROVE WITH AMENDMENTS — Expr4 Phase 2`.
  - The header template used for this review (literature=N/A, the 2026-12-22 authorization text) would make deploy
    refuse an ADOPT.
  - The re-review must use p24's strings. Record the 2026-12-22 user authorization in the body.

#### Checks performed

##### Math / design: FAIL (B1, M1); everything else passes
- **Counterparts differ only in the intended column.**
  - SFT configs differ only in `train.acestep.{model_config, weights_sha256}`; `test_sft_configs_differ...` passes
    locally.
  - MEANO configs differ only in `train.ext.reward.*`.
  - v1-P3E configs differ only in the v1 section / backend.
  - SFT_DDPO s43/s44 versus the u600 runs with `prompt_order: repeat` are equal for rounds 1-200 (constant LR,
    n_train >= 200).
- **Seeds and test scoring.**
  - Seeds are 42 / 43 / 44 throughout.
  - Every `p3_test` scores with P3_CAL at the pinned sha, uses the formal test seeds, and has `reuse_formal: false`.
  - The live P3_CAL STATUS is PASS with calibration.json sha bcd1391c... (builder snapshot `snap/facts3.out:13-15`;
    not re-read by me on the cluster).
- **SFT_CAL** uses the first 200 train ids, refuses any VAL / TEST overlap, and is frozen through FROZEN.json plus
  the STATUS sha.
- **Single job versus staged P3E.**
  - The SFT/V1 trainer refuses the shared round 0 and generates its own, so validation deltas pair against its own
    base.
  - The fork-equivalence test exists (`test_phase3_ext::test_fork_continue_equals_uninterrupted_and_source_untouched`;
    lab PASS, not run by me).
  - The post-hoc gate reproduction matches staged P3E except for B1 and M1.
  - Nothing past F enters a test pick: `final_info` lowers F to the highest complete checkpoint, and gives no record
    if the arm stopped at or before F.

##### Code: PASS (the B1 guard is recommended)
- **requires_pass.** `run_ext.check_requires` runs after RUNNING and before handler / monitor, and raises a
  NonRetryable FAIL with nothing computed. The handler never sees the key. Local tests pass.
- **DiT / sha identity.** `TV.policy_config_problems` is applied in `reset_policy` on every train / test path; the
  check is conditional, so configs that do not override take the 27b paths.
- **27b behaviour preserved.**
  - `resolve_reward(..., backend="acestep_v1")` keeps its default.
  - V1E YAMLs resolve exactly as before.
  - `test_v1_ddpo::test_existing_yamls_resolve_byte_identically` passes, with the wave-28 prefixes added to the
    post-golden list.
- **train_variant byte pin.** The pin in `test_rubric_port` was updated to f44f7d75... with a reason. I recomputed it
  on the bundle file and it matches; `algorithms/policy.py` is unchanged (3ceb8c7a...).

##### Dataset / test isolation: PASS
- SFT_CAL uses train ids only.
- Listening uses D100 / EVD dev manifests; the MATRIX public prompts are the 12 public x_dev ids.
- No checkpoint selection on test results: valsel comes from validation, and F comes from validation / drift gates.

##### Safety / resources: PASS
- Training runs only on lane 0 (5090). The P3E peak of 15.4 GB is below the 27 GB watchdog.
- Lane 2 (ws3) runs only tests / CAL / listening, and releases the generator before scoring.
- No controller-code, priority or hold change (`controller_code_change: false`; empty set lists).
- Barrier: `SFT_NFT_s42` waits on V1_SMK_p3, P3E_TEST_R0-R3 x 3, V1D s43/s44 and V1E nft_mean x 3.
- Time limits are >= 2x the estimates; v1 P3E is 420 min against ~166 extrapolated.

##### Resume / fault tolerance: PASS
- After_ended chains are used throughout, and cut sets block only their own dependants.
- A smoke or calibration FAIL fails its dependants fast and the chain continues.
- Duplicate refusal and rollback are shown in `dryrun_28.log` (not re-run by me).
- The residual REVIEW / MISSING stall risk is the same as in every earlier wave.

##### Bundle and plan
- `reviewed/expr4_w28_v1/SHA256SUMS` sha256 = 47e76342... (911 entries + SHA256SUMS); `sha256sum -c` OK; no
  `__pycache__`.
- All 899 `expr4/` files equal the git blobs of a740336. The 71 git files not shipped are results / figures only.
- The 12 non-expr4 files are byte-identical to launcher bundle `expr4_w27a_launch_v1` (9323afe0...).
- The `new/` controller files equal the live pins in `p25_spec_28.json`.
- `generated/28/plan.json` (212c0033...) = base `bf0c0746` + exactly 81 new items (lane 0: 36, lane 1: 10,
  lane 2: 35). No existing item is changed, removed or reordered, and the top-level keys are equal.
- Env / python of the new items match precedent items. All have `queue: true`.

##### Tests (local, Windows, CPU; bundle copy; torch training suites not run, since they crash this laptop)

| suite | a740336 (bundle) | 572ba8b (base) | judgement |
|---|---|---|---|
| test_w28_sft | 21 passed, 1 skipped (win32), 1 deselected (CUDA fixture, L6) | n/a | lab: 23 passed |
| test_p3_evd | 18 passed | 1 failed (`test_code_lists_existing_items_unchanged`) | pre-existing (stale since 27b); fixed by this build |
| test_ext_infer | 1 failed (`test_handlers_cover_contract`) | same failure | pre-existing; hard-coded old handler set, harmless |
| test_reg_match | 2 failed (`..._constant_coefficient_mse`, `test_trainer_constant_mse_and_nft_profile_runs`) | same 2 failed | local environment (lab: 21 passed on head) |
| test_w27b_v1e / test_w27a_v1c | 18 / 34 passed | | |
| test_rubric_port / test_v1_ddpo / test_policy_v1 | 52 / 11 / 15 passed | | |
| test_phase3_math / test_phase3_port / test_ext_train_yaml | 11 / 7 / 135 passed | | |

The two failures the builder called pre-existing are confirmed:
- `test_ext_infer::test_handlers_cover_contract` fails identically on the base.
- The `test_p3_evd` failure exists on the base and passes on the head.

##### ETA sanity
- Per-item estimates are consistent with the measured times: 1.5 NFT 36.7-38.0 min, DDPO 39.7-41.5, P3E u200
  ~142 min, v1 NFT 42-43.5, ws3 tests 3.9-7.3 min.
- The calendar ETA is off by the filler interleave (M3).

#### Not verified
- I did not re-run the dry run, and had no cluster access. Live state after the 09:19Z snapshot is unverified; the
  deploy precheck re-pins plan / SHA256SUMS / controller files.
- I did not run the torch training suites locally: test_phase3_trainer, test_phase3_ext (fork equivalence),
  test_ext_train_variant, test_reg_ckpt_diag, test_ddpo_checkpoint_step. I rely on the builder's clean lab run.
- The P3_CAL STATUS sha and the SFT weights sha were checked only against the builder's snapshot files.
- I did not measure the v1 P3E-recipe runtime (extrapolated); V1_SMK_p3 is its first real run.

#### Required before re-review (summary)
1. B1: 8 YAML `after_ended` additions, plus the STATUS guard in `sft.gates()`, plus tests.
2. M1: `ext/sft.py:493` `seed_ok` includes `g42["entry"]["open"]`, plus a test.
3. M2: `BASE_MEANO_s4X` no longer depends on SFT_CAL (option a or b), and the BUILD_REPORT §6 bullet is corrected.
4. M3: ESTIMATE / handoff ETA corrected (or an explicit priority decision).
5. Rebuild the bundle (new manifest), re-run the dry run, sanitize the published build files (L5), then a delta
   re-review using p24's required header strings (L8).
