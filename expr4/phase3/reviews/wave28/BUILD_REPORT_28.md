# Wave 28 build report (ACE-Step 1.5 SFT + the generator x recipe matrix)

## Rev 2 (current): answers review P28 (REJECT: B1, M1–M3, L1–L8)

Built 2026-12-22 at 11:34Z (19:34 TW) on branch `codex/w28-sft`, commit **`512e5e1`**. The base is 572ba8b; Rev 1 was
a740336. Not deployed, not pushed. A delta re-review is needed before deploy.

- **Bundle:** `expr4_w28_v1`, manifest sha256 **`1fbc18db754edd5da40d729f71e4c350ea7f5f482bb23eca27e49fa6405edc31`**
  (912 files).
- **New plan:** sha256 `02d82489964d2a3d012170140354e880668d9e3462ab8499c2547eb9a579f9dd` = live plan bf0c0746 + 82
  new items (lane 0: 37, lane 2: 35, lane 1: 10). No existing item is changed. No controller code change; plan_set,
  priority_set and hold_set are all empty.
- **Spec:** `phase24_candidate/p25_spec_28.json` (sha256 982a9b8a…).
  - It pins a fresh read-only snapshot of **11:20Z** (`live_snap_1120Z/`, also copied to `live/`): plan bf0c0746,
    SHA256SUMS f57712dd, and the six controller files. All of them are byte-identical to the 09:19Z snapshot.
    SUMS_OK, no HOLD.
  - A sanitized copy for the repo (deploy record) is at `publish/p25_spec_28.json`, with `expr4_root` =
    `<SHARED>/expr4` as in the committed 27b spec. The deploy uses the candidate spec, which keeps the real path.
- **`dryrun.sh 28`: PASS.** precheck PASS, verify-items PASS (82 items), simulate, fake deploy, duplicate refusal
  ("nothing changed"), rollback-check PASS, then "FAKE DEPLOY, DUPLICATE REFUSAL, AND ROLLBACK PASS"
  (`dryrun_28.log`).
  - The dry-run simulation finds READY at deploy: SFT_SMK_tv, BASE_SMK_mo, V1_SMK_p3, W28B_TEST_NFT / DDPO and
    SFT_CAL. Every other wave-28 item WAITs on a named prerequisite.
  - p24's `ready_at_deploy` list omits V1_SMK_p3; V1E_CAL is recorded PASS.
- **Review diffs:**
  - `review_diffs/w28_rev2_delta_a740336_512e5e1.diff`: the Rev 2 delta.
  - `review_diffs/w28_572ba8b_512e5e1.diff` (+ `.files.txt`, `.yamls.txt`, `.yamls.diff`): the full scope.
- **Build:** no wave-28 YAML was skipped. The 4 skipped YAMLs are the old ones, as in 27b.

### R1. Blocker and mediums

| finding | fix (Rev 2) | test |
|---|---|---|
| **B1**: R0 tests / listening did not wait for the R1 partner | **YAML:** every item that resolves `sftp3:` specs waits for every run its post-hoc gate reads: the arm, its seed's R0 / R1 and, for seeds 43 / 44, the seed-42 R0 / R1. This applies to SFT_TEST_R0/R1/R2 ×3, V1_TEST_R0/R1 ×3 and LST_SFT_R0/R1/R2 / LST_V1_R0/R1. The chain predecessor stays first, so the lane-2 order is unchanged (`gen_yaml28.gate_needs`). **Code:** `ext/sft.require_ended()` is called at the top of `gates()` (the recursive seed-42 call checks the seed-42 pair) and in `final_info()` for R2's own run. It reads `ext/<item>/STATUS.json` and raises `NonRetryableError("post-hoc gate needs <item> (status …) ended …")` unless the state is PASS or FAIL. | `test_post_hoc_gates_refuse_runs_that_have_not_ended`: partner without STATUS or RUNNING refuses; partner FAIL / PASS gives R0 = R1 = 200; seed 43 refuses while R0_s42 is RUNNING; R2 refuses while its own run is RUNNING. `test_post_hoc_gate_readers_wait_for_every_run_they_read` checks all 55 sftp3 specs. |
| **M1**: seed-42 entry did not reach seeds 43 / 44 | `seed_ok = g42["entry"]["open"] and all(...)`, with the staged-P3E reason in a comment (`ext/sft.py`, `gates()`). | `test_post_hoc_gates_and_final_update`: entry(42) closed gives entry(43) closed and F(43) = F(44) = 50. |
| **M2**: BASE_MEANO depended on SFT_CAL through SFT_SMK_mo | **Option (b):** a new `BASE_SMK_mo` (v1e_train, no generator, reward P3_CAL, 3 rounds + restore, 30-min limit, ≈ 8 min). BASE_MEANO_s42/43/44 now `requires_pass: [BASE_SMK_mo]`. **Why (b):** it tests the exact new path (MEANO reward override on the 1.5 Base train section with the pinned P3_CAL) and uses nothing from SFT. Under (a), BASE_MEANO_s42 itself would be the first real run of that path; with the lane-0 trainings now independent (M3), all three seeds could start before a fault shows. The Rev 1 §6 bullet is corrected in R4. | `test_base_meano_smoke_mirrors_base_meano`. The dependency test asserts that neither SFT_CAL nor SFT_SMK_mo is upstream of BASE_MEANO / W28B_TEST_MEANO. |
| **M3**: fillers interleave with the lane-0 chain | **Lane 0 has no chain any more.** The 5 smokes and 2 Base eval-only tests wait only for their own prerequisites (SFT_CAL / V1E_CAL). Every training waits for the **barrier** and its own `requires_pass` items, nothing else. The barrier is the 21 surely-ending main lane-0 items at 11:20Z: P3E_R1_s44_S5, P3E_R2/R3_s42-44_S5, P3E_TEST_R0-R3 ×3 seeds, V1E_nft_mean_s43/s44. Priorities 300–336 follow importance: smokes, Base eval tests, SFT core (NFT, R0, R1 per seed; DDPO ×3), F1 BASE_MEANO ×3 + W28B_TEST_MEANO ×3, F2 SFT_MEANO ×3, F3/F4 V1_R0/R1 per seed, SFT_R2 ×3 last. No existing item's priority, hold or plan value was touched. | `test_wave28_dependencies_cannot_deadlock_or_block_main`: lane-0 order = importance order, priorities 300–336; trainings depend on barrier + own prerequisites only; requires_pass ⊆ after_ended for every item. The cut-set test is updated (see R5). |

### R2. M3: corrected schedule (`sim28.py`, a controller replay; details in `ESTIMATE_28.md` rev 2)

Inputs and assumptions:
- The 11:20Z snapshot plus the Rev 2 YAMLs; deploy assumed at 12/22 14:00Z (22:00 TW).
- A tick every 10 min (observed submit times hh:x7), priority order across lanes, QUEUE_DEPTH 2 per lane, max_active 5,
  one GPU per node with Slurm FIFO.
- Measured minutes where they exist; all jobs PASS; no other users' jobs.

Results:
- **What still interleaves: nothing**, in the point, low and high cases.
  - Main work keeps both lane-0 slots until it ends (12/23 08:44 TW; 07:23–10:45).
  - The seven short wave-28 items then run (≈ 1.7 h), followed by the 27 trainings and 3 tests in priority order.
  - No 900+ filler starts between the first and the last wave-28 lane-0 job. The fillers run afterwards.
- **Condition:** deploy before main lane-0 work ends (≈ 12/23 06:30 TW to be safe).
  - With a deploy at 12/23 11:00 TW, 5 already-queued fillers (≈ 3.2 h) run first and everything shifts by ≈ +3.2 h.
  - This is the only residual interleave the controller semantics allow without touching existing items.
- **Lane 1:** wave-28 statistics (300+) outrank the RSF / RSL fillers. One can still wait for lane-1 jobs already
  queued (RSL ≤ 150-min limit; the running RSF filler is estimated to end long before the first wave-28 statistic is
  READY).

| milestone (TW) | point | range |
|---|---|---|
| first wave-28 training | 12/23 10:25 | 08:54–12:41 |
| SFT core trainings / tests | **12/24 04:40 / 04:52** | 01:20–09:52 |
| F1 (BASE_MEANO + 5090 tests) | **12/24 07:13** | 03:37–12:36 |
| F2 trainings / tests; MATRIX_core | **12/24 09:22 / 09:32; 09:50** | 05:33–15:31 |
| F3 / F4 trainings / tests | **12/25 01:58 / 02:39** | 12/24 20:30 – 12/25 10:50 |
| SFT R2 trainings / tests | **12/25 09:04 / 09:19** | 02:53–18:40 |
| MATRIX_full (end of wave 28) | **12/25 09:57** | 03:46–19:18 |

GPU time (wave 28): lane 0 **48.3 h** (43.5–55.6), lane 2 **5.8 h** (5.2–6.7), lane 1 **0.8 h**.

### R3. Lows

| low | Rev 2 |
|---|---|
| L1 | Done. SFT_PREREG §5 now states deviation (ii): staged P3E voted with R0/R1/R2 (`ext/p3e.py` "every arm of the triplet", `ARMS_E`), here R0 / R1 vote and R2 follows, with the reason (R2 is cut first; a voting R2 would make every R0 / R1 test wait for it). |
| L2 | Already met in Rev 1. `SFT_SMK_tv` has both `sft_nft3` and `sft_ddpo3` variants (`ext/experiments/SFT_SMK_tv.yaml`, `variants:` lines 10–22); the prereg now says so. |
| L3 | Done, mechanically: CARD_STATS and MATRIX_core / v1p3 / full wait (`after_ended`) for P3E_TEST_STATS_s42/43/44, so no CARD-based number is reported before the P3E statistics. The CARD_TEST_P3E records themselves are kept unopened until then (deploy note). |
| L4 | Done: `**/blind_PRIVATE/` in the repository `.gitignore` (`git check-ignore` confirms `expr4/ext/MATRIX_core/blind_PRIVATE/key.json`). |
| L5 | Done: ESTIMATE_28.md rev 2 names no foreign or other-account job; the sanitized spec copy is in `publish/`. Committed files and diffs: hygiene grep clean (no account name, host names, home or shared-account paths, local paths). |
| L6 | Done. The post-hoc gate tests cover a partner still training (B1) and a closed seed-42 entry (M1). The two p3etree tests use `p3etree_cpu`, which turns a "device" error into a skip. On the lab host with `CUDA_VISIBLE_DEVICES` empty, both still **pass** (the reviewer's error did not reproduce there). |
| L7 | Strengthened: SFT_CAL (lane 2) now computes a full, uncached streaming sha256 of `<ACESTEP_CHECKPOINTS_DIR>/acestep-v15-sft/model.safetensors` (`sft.file_sha256` / `weights_file`). A mismatch fails SFT_CAL before FROZEN.json exists, so every SFT P3 / MEANO arm fails fast. The value is recorded as `weights_sha256_full` in FROZEN.json and the STATUS extra. SFT_NFT / SFT_DDPO still rely on the policy's cached check. This costs one ≈ 4.8 GB read. Test: `test_full_weights_sha256_helper`. |
| L8 | Noted for the re-review. `p24.py:964-987` accepts only: line 1 `DISPOSITION: ADOPT`; line 2 `CHECKS: math=PASS code=PASS literature=PASS dataset=PASS safety=PASS resume=PASS` (N/A refused); the manifest sha256 (1fbc18db…) in the text; `REVIEWER: Claude-independent`, `AUTHOR: Claude`; and `AUTHORIZATION: 2026-12-18 APPROVE WITH AMENDMENTS — Expr4 Phase 2` exactly. The 2026-12-22 user authorization goes in the body. |

### R4. Corrections to Rev 1 text

- Rev 1 §6 said an SFT_CAL failure affects "only SFT P3 / MEANO arms". In Rev 1 that was wrong for F1. In Rev 2 it is
  true: SFT_CAL gates SFT_SMK_p3 / SFT_SMK_mo / SFT_R* / SFT_MEANO only. F1 depends on BASE_SMK_mo, and SFT_NFT /
  SFT_DDPO on SFT_SMK_tv.
- Rev 1 §2.5 / §3 described a strict lane-0 chain ("at most one wave-28 lane-0 job"). Rev 2 replaces this.
  - **Before the barrier,** only the seven short items (≤ 19 min each) can take a lane-0 slot that main work leaves
    free, as the 900+ fillers they outrank could.
  - A main item that becomes READY waits at most for the jobs already queued on its lane. This bound already held
    for the fillers.
- Rev 1 ETA (serial sum) is replaced by R2.

### R5. Dependency check (Rev 2; `tests/test_w28_sft.py`)

- No existing item depends on a wave-28 item. Wave-28 `after` lists only X00_devset (PASS).
- Every `after_ended` is either a wave-28 item or an existing item that surely ends: the barrier, P3E_R0/R1_s42_S5
  (PASS), V1E_CAL (PASS) or P3E_TEST_STATS ×3.
- Every `requires_pass` item is also in `after_ended`.
- **Lane 2** is a strict chain (one successor each, priorities non-decreasing).
- **Lane 0** has no wave-28 item waiting for another wave-28 training or test: a W28B_TEST_MEANO waits only for its
  own BASE_MEANO, and smokes are the only wave-28 lane-0 dependencies of trainings. **No wave-28 item can wait
  forever:**
  - every dependency is a wave-28 item or surely ends;
  - a smoke / calibration FAIL makes its dependants fail fast;
  - the residual stall is a REVIEW / MISSING end, as in every wave.
- **Cuts:**
  - **Cut 1** (SFT_R2 ×3) blocks exactly SFT_TEST_R2 ×3, LST_SFT_R2_s42, SFT_STATS_R2 and MATRIX_full.
  - **Cut 2** (F3 / F4) must also hold SFT_R2, because lane 2 tests R2 after v1. Its extra items are the V1 tests,
    listening, V1_STATS_P3 and MATRIX_v1p3.
  - Neither cut touches a core arm, a core test, W28B, CARD or MATRIX_core.

### R6. Item table (Rev 2; lane 0 in priority order, lane 2 in chain order, lane 1)

| lane | prio | id | type | min limit | est | mem / cpus | after | after_ended (lane 2: first = chain predecessor; lane 0 trainings: own prerequisites + the 21 barrier items) | requires_pass |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 300 | SFT_SMK_tv | train_variant | 45 | 14 | 48 / 8 | - | - | - |
| 0 | 301 | SFT_SMK_p3 | sft_p3_train | 45 | 15 | 48 / 8 | - | SFT_CAL | SFT_CAL |
| 0 | 302 | BASE_SMK_mo | v1e_train | 30 | 8 | 48 / 8 | - | - | - |
| 0 | 303 | SFT_SMK_mo | v1e_train | 30 | 8 | 48 / 8 | - | SFT_CAL | SFT_CAL |
| 0 | 304 | V1_SMK_p3 | v1p3_train | 60 | 18 | 48 / 8 | - | V1E_CAL | V1E_CAL |
| 0 | 305 | W28B_TEST_NFT | p3_test | 75 | 19 | 40 / 6 | - | - | - |
| 0 | 306 | W28B_TEST_DDPO | p3_test | 75 | 19 | 40 / 6 | - | - | - |
| 0 | 307 | SFT_NFT_s42 | train_variant | 90 | 39 | 40 / 6 | - | SFT_SMK_tv, P3E_R1_s44_S5, +20 more | SFT_SMK_tv |
| 0 | 308 | SFT_R0_s42 | sft_p3_train | 330 | 142 | 48 / 8 | - | SFT_CAL, SFT_SMK_p3, +21 more | SFT_CAL, SFT_SMK_p3 |
| 0 | 309 | SFT_R1_s42 | sft_p3_train | 330 | 142 | 48 / 8 | - | SFT_CAL, SFT_SMK_p3, +21 more | SFT_CAL, SFT_SMK_p3 |
| 0 | 310 | SFT_NFT_s43 | train_variant | 90 | 39 | 40 / 6 | - | SFT_SMK_tv, P3E_R1_s44_S5, +20 more | SFT_SMK_tv |
| 0 | 311 | SFT_R0_s43 | sft_p3_train | 330 | 142 | 48 / 8 | - | SFT_CAL, SFT_SMK_p3, +21 more | SFT_CAL, SFT_SMK_p3 |
| 0 | 312 | SFT_R1_s43 | sft_p3_train | 330 | 142 | 48 / 8 | - | SFT_CAL, SFT_SMK_p3, +21 more | SFT_CAL, SFT_SMK_p3 |
| 0 | 313 | SFT_NFT_s44 | train_variant | 90 | 39 | 40 / 6 | - | SFT_SMK_tv, P3E_R1_s44_S5, +20 more | SFT_SMK_tv |
| 0 | 314 | SFT_R0_s44 | sft_p3_train | 330 | 142 | 48 / 8 | - | SFT_CAL, SFT_SMK_p3, +21 more | SFT_CAL, SFT_SMK_p3 |
| 0 | 315 | SFT_R1_s44 | sft_p3_train | 330 | 142 | 48 / 8 | - | SFT_CAL, SFT_SMK_p3, +21 more | SFT_CAL, SFT_SMK_p3 |
| 0 | 316 | SFT_DDPO_s42 | train_variant | 100 | 42 | 40 / 6 | - | SFT_SMK_tv, P3E_R1_s44_S5, +20 more | SFT_SMK_tv |
| 0 | 317 | SFT_DDPO_s43 | train_variant | 100 | 42 | 40 / 6 | - | SFT_SMK_tv, P3E_R1_s44_S5, +20 more | SFT_SMK_tv |
| 0 | 318 | SFT_DDPO_s44 | train_variant | 100 | 42 | 40 / 6 | - | SFT_SMK_tv, P3E_R1_s44_S5, +20 more | SFT_SMK_tv |
| 0 | 319 | BASE_MEANO_s42 | v1e_train | 100 | 41 | 40 / 6 | - | BASE_SMK_mo, P3E_R1_s44_S5, +20 more | BASE_SMK_mo |
| 0 | 320 | BASE_MEANO_s43 | v1e_train | 100 | 41 | 40 / 6 | - | BASE_SMK_mo, P3E_R1_s44_S5, +20 more | BASE_SMK_mo |
| 0 | 321 | BASE_MEANO_s44 | v1e_train | 100 | 41 | 40 / 6 | - | BASE_SMK_mo, P3E_R1_s44_S5, +20 more | BASE_SMK_mo |
| 0 | 322 | W28B_TEST_MEANO_s42 | p3_test | 45 | 10 | 40 / 6 | - | BASE_MEANO_s42 | - |
| 0 | 323 | W28B_TEST_MEANO_s43 | p3_test | 45 | 10 | 40 / 6 | - | BASE_MEANO_s43 | - |
| 0 | 324 | W28B_TEST_MEANO_s44 | p3_test | 45 | 10 | 40 / 6 | - | BASE_MEANO_s44 | - |
| 0 | 325 | SFT_MEANO_s42 | v1e_train | 100 | 43 | 40 / 6 | - | SFT_SMK_mo, SFT_CAL, +21 more | SFT_SMK_mo, SFT_CAL |
| 0 | 326 | SFT_MEANO_s43 | v1e_train | 100 | 43 | 40 / 6 | - | SFT_SMK_mo, SFT_CAL, +21 more | SFT_SMK_mo, SFT_CAL |
| 0 | 327 | SFT_MEANO_s44 | v1e_train | 100 | 43 | 40 / 6 | - | SFT_SMK_mo, SFT_CAL, +21 more | SFT_SMK_mo, SFT_CAL |
| 0 | 328 | V1_R0_s42 | v1p3_train | 420 | 166 | 48 / 8 | - | V1E_CAL, V1_SMK_p3, +21 more | V1E_CAL, V1_SMK_p3 |
| 0 | 329 | V1_R1_s42 | v1p3_train | 420 | 166 | 48 / 8 | - | V1E_CAL, V1_SMK_p3, +21 more | V1E_CAL, V1_SMK_p3 |
| 0 | 330 | V1_R0_s43 | v1p3_train | 420 | 166 | 48 / 8 | - | V1E_CAL, V1_SMK_p3, +21 more | V1E_CAL, V1_SMK_p3 |
| 0 | 331 | V1_R1_s43 | v1p3_train | 420 | 166 | 48 / 8 | - | V1E_CAL, V1_SMK_p3, +21 more | V1E_CAL, V1_SMK_p3 |
| 0 | 332 | V1_R0_s44 | v1p3_train | 420 | 166 | 48 / 8 | - | V1E_CAL, V1_SMK_p3, +21 more | V1E_CAL, V1_SMK_p3 |
| 0 | 333 | V1_R1_s44 | v1p3_train | 420 | 166 | 48 / 8 | - | V1E_CAL, V1_SMK_p3, +21 more | V1E_CAL, V1_SMK_p3 |
| 0 | 334 | SFT_R2_s42 | sft_p3_train | 330 | 142 | 48 / 8 | - | SFT_CAL, SFT_SMK_p3, +21 more | SFT_CAL, SFT_SMK_p3 |
| 0 | 335 | SFT_R2_s43 | sft_p3_train | 330 | 142 | 48 / 8 | - | SFT_CAL, SFT_SMK_p3, +21 more | SFT_CAL, SFT_SMK_p3 |
| 0 | 336 | SFT_R2_s44 | sft_p3_train | 330 | 142 | 48 / 8 | - | SFT_CAL, SFT_SMK_p3, +21 more | SFT_CAL, SFT_SMK_p3 |
| 2 | 30 | SFT_CAL | sft_calibration | 60 | 15 | 16 / 8 | - | - | - |
| 2 | 31 | SFT_TEST_BASE | p3_test | 30 | 5 | 16 / 8 | - | SFT_CAL | - |
| 2 | 32 | LST_SFT_BASE | gen_eval | 45 | 7.5 | 16 / 8 | X00_devset | SFT_TEST_BASE | - |
| 2 | 33 | CARD_TEST_B0 | p3_test | 30 | 5 | 16 / 8 | - | LST_SFT_BASE | - |
| 2 | 34 | CARD_TEST_B12 | p3_test | 45 | 9 | 16 / 8 | - | CARD_TEST_B0 | - |
| 2 | 35 | CARD_TEST_P3E | p3_test | 45 | 9 | 16 / 8 | - | CARD_TEST_B12, P3E_R0_s42_S5, P3E_R1_s42_S5 | - |
| 2 | 36 | SFT_TEST_NFT_s42 | p3_test | 30 | 5 | 16 / 8 | - | CARD_TEST_P3E, SFT_NFT_s42 | - |
| 2 | 37 | SFT_TEST_R0_s42 | p3_test | 45 | 12 | 16 / 8 | - | SFT_TEST_NFT_s42, SFT_R0_s42, SFT_R1_s42 | - |
| 2 | 38 | LST_SFT_R0_s42 | gen_eval | 45 | 14.5 | 16 / 8 | X00_devset | SFT_TEST_R0_s42, SFT_R0_s42, SFT_R1_s42 | - |
| 2 | 39 | SFT_TEST_R1_s42 | p3_test | 45 | 12 | 16 / 8 | - | LST_SFT_R0_s42, SFT_R1_s42, SFT_R0_s42 | - |
| 2 | 40 | LST_SFT_R1_s42 | gen_eval | 45 | 14.5 | 16 / 8 | X00_devset | SFT_TEST_R1_s42, SFT_R1_s42, SFT_R0_s42 | - |
| 2 | 41 | SFT_TEST_NFT_s43 | p3_test | 30 | 5 | 16 / 8 | - | LST_SFT_R1_s42, SFT_NFT_s43 | - |
| 2 | 42 | SFT_TEST_R0_s43 | p3_test | 45 | 12 | 16 / 8 | - | SFT_TEST_NFT_s43, SFT_R0_s43, +3 more | - |
| 2 | 43 | SFT_TEST_R1_s43 | p3_test | 45 | 12 | 16 / 8 | - | SFT_TEST_R0_s43, SFT_R1_s43, +3 more | - |
| 2 | 44 | SFT_TEST_NFT_s44 | p3_test | 30 | 5 | 16 / 8 | - | SFT_TEST_R1_s43, SFT_NFT_s44 | - |
| 2 | 45 | SFT_TEST_R0_s44 | p3_test | 45 | 12 | 16 / 8 | - | SFT_TEST_NFT_s44, SFT_R0_s44, +3 more | - |
| 2 | 46 | SFT_TEST_R1_s44 | p3_test | 45 | 12 | 16 / 8 | - | SFT_TEST_R0_s44, SFT_R1_s44, +3 more | - |
| 2 | 47 | SFT_TEST_DDPO_s42 | p3_test | 30 | 5 | 16 / 8 | - | SFT_TEST_R1_s44, SFT_DDPO_s42 | - |
| 2 | 48 | SFT_TEST_DDPO_s43 | p3_test | 30 | 5 | 16 / 8 | - | SFT_TEST_DDPO_s42, SFT_DDPO_s43 | - |
| 2 | 49 | SFT_TEST_DDPO_s44 | p3_test | 30 | 5 | 16 / 8 | - | SFT_TEST_DDPO_s43, SFT_DDPO_s44 | - |
| 2 | 49 | SFT_TEST_MEANO_s42 | p3_test | 30 | 5 | 16 / 8 | - | SFT_TEST_DDPO_s44, SFT_MEANO_s42 | - |
| 2 | 49 | SFT_TEST_MEANO_s43 | p3_test | 30 | 5 | 16 / 8 | - | SFT_TEST_MEANO_s42, SFT_MEANO_s43 | - |
| 2 | 49 | SFT_TEST_MEANO_s44 | p3_test | 30 | 5 | 16 / 8 | - | SFT_TEST_MEANO_s43, SFT_MEANO_s44 | - |
| 2 | 49 | V1_TEST_R0_s42 | p3_test | 45 | 12 | 16 / 8 | - | SFT_TEST_MEANO_s44, V1_R0_s42, V1_R1_s42 | - |
| 2 | 49 | LST_V1_R0_s42 | gen_eval | 45 | 14.5 | 16 / 8 | X00_devset | V1_TEST_R0_s42, V1_R0_s42, V1_R1_s42 | - |
| 2 | 49 | V1_TEST_R1_s42 | p3_test | 45 | 12 | 16 / 8 | - | LST_V1_R0_s42, V1_R1_s42, V1_R0_s42 | - |
| 2 | 49 | LST_V1_R1_s42 | gen_eval | 45 | 14.5 | 16 / 8 | X00_devset | V1_TEST_R1_s42, V1_R1_s42, V1_R0_s42 | - |
| 2 | 49 | V1_TEST_R0_s43 | p3_test | 45 | 12 | 16 / 8 | - | LST_V1_R1_s42, V1_R0_s43, +3 more | - |
| 2 | 49 | V1_TEST_R1_s43 | p3_test | 45 | 12 | 16 / 8 | - | V1_TEST_R0_s43, V1_R1_s43, +3 more | - |
| 2 | 49 | V1_TEST_R0_s44 | p3_test | 45 | 12 | 16 / 8 | - | V1_TEST_R1_s43, V1_R0_s44, +3 more | - |
| 2 | 49 | V1_TEST_R1_s44 | p3_test | 45 | 12 | 16 / 8 | - | V1_TEST_R0_s44, V1_R1_s44, +3 more | - |
| 2 | 49 | SFT_TEST_R2_s42 | p3_test | 45 | 12 | 16 / 8 | - | V1_TEST_R1_s44, SFT_R2_s42, +2 more | - |
| 2 | 49 | SFT_TEST_R2_s43 | p3_test | 45 | 12 | 16 / 8 | - | SFT_TEST_R2_s42, SFT_R2_s43, +4 more | - |
| 2 | 49 | SFT_TEST_R2_s44 | p3_test | 45 | 12 | 16 / 8 | - | SFT_TEST_R2_s43, SFT_R2_s44, +4 more | - |
| 2 | 49 | LST_SFT_R2_s42 | gen_eval | 45 | 14.5 | 16 / 8 | X00_devset | SFT_TEST_R2_s44, SFT_R2_s42, +2 more | - |
| 1 | 300 | W28B_STATS_ALG | p3_test_stats | 30 | 3 | 16 / 4 | - | W28B_TEST_NFT, W28B_TEST_DDPO | - |
| 1 | 301 | CARD_STATS | p3_test_stats | 30 | 3 | 16 / 4 | - | CARD_TEST_B0, CARD_TEST_B12, +4 more | - |
| 1 | 302 | SFT_STATS_CORE | p3_test_stats | 30 | 3 | 16 / 4 | - | SFT_TEST_BASE, SFT_TEST_NFT_s42, +11 more | - |
| 1 | 303 | SFT_STATS_MEANO | p3_test_stats | 30 | 3 | 16 / 4 | - | SFT_TEST_BASE, SFT_TEST_NFT_s42, +5 more | - |
| 1 | 304 | W28B_STATS_MEANO | p3_test_stats | 30 | 3 | 16 / 4 | - | W28B_TEST_NFT, W28B_TEST_MEANO_s42, +2 more | - |
| 1 | 305 | V1_STATS_P3 | p3_test_stats | 30 | 3 | 16 / 4 | - | V1_TEST_R0_s42, V1_TEST_R1_s42, +4 more | - |
| 1 | 306 | SFT_STATS_R2 | p3_test_stats | 30 | 3 | 16 / 4 | - | SFT_TEST_BASE, SFT_TEST_R0_s42, +5 more | - |
| 1 | 307 | MATRIX_core | xgen_report | 60 | 10 | 16 / 4 | - | W28B_TEST_NFT, W28B_TEST_DDPO, +40 more | - |
| 1 | 308 | MATRIX_v1p3 | xgen_report | 60 | 10 | 16 / 4 | - | W28B_TEST_NFT, W28B_TEST_DDPO, +48 more | - |
| 1 | 309 | MATRIX_full | xgen_report | 60 | 10 | 16 / 4 | - | W28B_TEST_NFT, W28B_TEST_DDPO, +52 more | - |

### R7. Tests (Rev 2)

Lab host (CPU only, niced, 2 threads, own temp dir, removed afterwards), commit 512e5e1:

| suite | result |
|---|---|
| test_w28_sft | **27 passed** (incl. the end-to-end SFT run_train and plan tests) |
| test_w27b_v1e / test_w27a_v1c | 18 / 34 passed |
| test_phase3_trainer / phase3_ext / phase3_port / phase3_math | 6 / 15 / 7 / 11 passed |
| test_rubric_port / test_reg_match / test_p3_evd | 52 / 21 / 18 passed |
| test_ext_train_variant / ext_train_yaml / policy_v1 / v1_ddpo | 14 + 1 skip (no torch reference recorded) / 135 / 15 / 11 passed |
| test_reg_ckpt_diag / ddpo_checkpoint_step | 6 / 19 passed |
| test_ext_infer | 21 passed, 1 failed: `test_handlers_cover_contract`, identical on 572ba8b (stale handler list) |
| test_w28_sft with `CUDA_VISIBLE_DEVICES` empty (`-k "plan or run_train"`) | 2 passed |

Local Windows: test_w28_sft 25 passed (the two trainer-backed tests deselected, because torch CPU training crashes this
laptop).

### R8. Open risks (Rev 2)

- **Deploy timing:** if the deploy lands after main lane-0 work ends, fillers already queued run first (R2).
- **Unmeasured times and first runs:** the v1 P3E-recipe time is extrapolated. V1_SMK_p3 and BASE_SMK_mo are the
  first real runs of their paths.
- **Chain stall:** a REVIEW / MISSING end stops the lane-2 chain until someone looks.
- **Card confound:** CARD_* measures the test-card difference for 1.5 Base only.
- **Post-hoc gates:** a documented deviation (SFT_PREREG §5).

---

## Rev 1 (a740336; superseded where Rev 2 says so)

Rev 1: bundle 47e76342… (911 files), 81 items, dry run PASS; independent review REJECT (INDEPENDENT_REVIEW_P28.md).

### Rev 1 §1. What changed in the code (ext/)

| file | change |
|---|---|
| `ext/sft.py` (new) | generator override (`generator: acestep_v15_sft`: DiT folder + pinned weights sha256 into `train.acestep`); SFT_CAL calibration handler (two-pass generate / release / score, FROZEN.json) and `frozen_calibration`; the single-job P3E recipe for two profiles (`sft_p3_train`: SFT + SFT_CAL; `v1p3_train`: v1 train section + V1E_CAL) with id / smoke / calibration refusals; post-hoc P3E entry / S5 gates and the final update; `sftp3:<ID>:ema_final|raw_final|valsel|...` model specs (skip by rule noted in the test index). |
| `ext/v1e.py` | MEANO on the 1.5 train section: `calibration_for` (Base -> P3_CAL with pinned sha256, SFT -> SFT_CAL, v1 -> V1E_CAL); `resolve_reward(..., backend="acestep_v1")` keeps the 27b default; `_resolve_15` checks P3_CAL / SFT_CAL; `with_reward` handles both train sections. V1E YAMLs resolve exactly as before. |
| `ext/train_variant.py` | `reward` override also on the 1.5 train section; generator-override runs generate their own round 0; ext/sft.py joins the code record when `weights_sha256` is set; F2 policy check: a config with an override needs a policy reporting that DiT and sha256, and a policy built on an override DiT never serves another config (test doubles / Base unchanged). |
| `ext/run_ext.py` | handlers / code lists for `sft_calibration`, `sft_p3_train`, `v1p3_train`, `xgen_report`; `generator` resolution; `requires_pass` (a missing / failed / plumbing prerequisite gives a fast non-retryable FAIL before any GPU work; the handler never sees the key). |
| `ext/p3_eval.py`, `ext/gen.py` | same-generator checks for `ext:` specs; `sftp3:` specs on SFT / v1 only, `p3e:` and `formal:` on the 1.5 Base only; the SFT index records backend + weights sha256. |
| `ext/xgen.py` (new) | the cross-generator report (`MATRIX_*`): Δ vs own base per card, same-card view with card DiD, normalisation table (raw + per-generator z), replication, five figures (generators, algorithm, reward, hacking, training logs "not logged" when absent), human-preference placeholder and local blind packs (key outside git); a pick skipped by rule is "by rule", not missing; no multiplicity correction (stated). |

### Rev 1 §2. Decisions and their reasons

1. **Single-job P3E recipe for SFT / v1 (0 -> 200, gates post hoc).** Staging three jobs per arm-seed would triple the
   chain length and the number of fallible after_ended links; the P3E gates are recomputed from the same run-folder
   evidence the staged items read (`entry_gate`, `s5_gate` of ext/p3e.py), and nothing past the gate's final update
   enters a test (SFT_PREREG §5).
2. **MEANO through `v1e_train` (F1 / F2), v1 P3E through `v1p3_train` (F3 / F4).** No new trainer: the 27b reward hook
   and the P3E trainer are reused; tests pin that configs differ from their counterparts only in the intended column.
3. **Test scoring always on P3_CAL** (common scale across generators, as V1C / V1E); each generator's own calibration
   and the raw scores are published by MATRIX_*.
4. **Placement:** all training on lane 0 (5090; v1 P3E ≈ 15-17 GB peak < 27 GB); ws3 for SFT_CAL, every SFT / v1 test,
   same-card items and listening; ws2 statistics only (the user reserved the third GPU for inference / evaluation).
5. **Barrier:** the first heavy lane-0 item (SFT_NFT_s42) waits until every surely-ending main lane-0 item ended
   (P3E_TEST_R0-R3 x 3 seeds, V1D s43 / s44, V1E nft_mean x3; at 09:19Z all their `after` deps are PASS). Items whose
   `after` dep might never PASS (V1C_TEST_DDPO, V1C_STATS_DDPO, V1E_TEST) are never waited for.
6. **Renamed** XC_* / XGEN_* to CARD_* / MATRIX_*: `test_ext_infer` treats every X*.yaml as a wave-24 design item
   (lanes 0 / 1 only).
7. **Bug found and fixed during the build:** an unconditional DiT identity check in `policy_config_problems` (prior WIP)
   broke ten existing CPU suites (fake policies report DiT "FAKE"); now only override configs / override policies are
   checked (§4).

### Rev 1 §3. Dependency check (tests/test_w28_sft.py, verified on the generated YAMLs)

- No existing item depends on a wave-28 item (no main item can be blocked).
- Wave-28 `after` lists only `X00_devset` (PASS); every other dependency is `after_ended`, on a wave-28 item or on an
  existing item that surely ends (barrier set, P3E_R0/R1_s42_S5, V1E_CAL PASS).
- Lane 0 and lane 2 are strict chains (one successor each, priorities non-decreasing along the chain): at most one
  wave-28 job per lane is queued or running, so a main item is delayed by at most one wave-28 job of its lane (lane-0
  pre-barrier items ≤ 19 min each; lane-2 items ≤ ~20 min, SFT_CAL ≤ 60-min limit).
- No wave-28 item waits forever on a held or never-ending item: the cut sets (R2; F3 / F4 + R2) only block their own
  dependants (MATRIX_full; MATRIX_v1p3), never a core item or MATRIX_core; V1_SMK_p3 stays outside the cut sets.
- Known residual risk (as every after_ended chain): an item ending REVIEW / MISSING (not PASS / FAIL) stops its chain
  until a person looks; a FAIL of a smoke / calibration makes its dependants fail fast (requires_pass, nothing
  computed) and the chain continues.

### Rev 1 §4. Tests

Lab host (CPU only, niced, 2 threads, own temp dir, removed afterwards), commit e7dd995 (a740336 differs only in
`tests/test_p3_evd.py`). The base 572ba8b was run the same way earlier for comparison.

| suite | head | note |
|---|---|---|
| test_w28_sft | 23 passed | includes the end-to-end SFT run_train test (skipped on Windows) |
| test_w27b_v1e / test_w27a_v1c | 18 / 34 passed | |
| test_phase3_trainer / phase3_ext / phase3_port / phase3_math | 6 / 15 / 7 / 11 passed | |
| test_rubric_port | 52 passed | the train_variant.py byte pin was updated (f44f7d75...) with a reason comment |
| test_reg_match / reg_ckpt_diag / ddpo_checkpoint_step | 21 / 6 / 19 passed | |
| test_ext_train_variant / ext_train_yaml / policy_v1 / v1_ddpo | 14 (+1 skip) / 135 / 15 / 11 passed | |
| test_ext_infer | 21 passed, 1 failed | `test_handlers_cover_contract`: fails on 572ba8b too (stale contract set) |
| test_p3_evd | 17 passed, 1 failed at e7dd995 | `test_code_lists_existing_items_unchanged` also failed on 572ba8b (the 27b P3EL_R0 / R2 items were not skipped); fixed in 63e4d14 / a740336, passes locally |

Head-only failures found on the way and fixed (all in this build, all re-run):
- the unconditional DiT check (ten suites failed: `policy DiT FAKE != config ...`), fixed in 04b9f6f;
- the code record read `self.cfg` before the base `__init__` set it (`test_v1_ddpo` run test), fixed in e7dd995;
- the old code-list loops in test_p3_evd / test_reg_match met the wave-28 YAMLs (now checked in test_w28_sft), and
  test_v1_ddpo's post-golden prefix list did not include the wave-28 train_variant YAMLs, fixed in e7dd995.

Local Windows: test_w28_sft 21 passed (2 trainer-backed tests deselected); the test_p3_evd / test_reg_match fixes
pass. Torch CPU training tests crash this laptop with an access violation (environmental; they are the lab-host runs above).

Build and dry run (WSL, native filesystem): `p24.py p25_spec_28.json build` gives 81 items, none of the 81 wave-28
YAMLs skipped (the 4 skipped YAMLs are old: P2X_RUB_full_lr1e4_s42, P2_WS2_RC_s42_u200 and the two ambiguous P2_B3 ones,
the same as in 27b). `ready_at_deploy` = W28B_TEST_NFT (lane 0) and SFT_CAL (lane 2), which are the two chain heads.
`dryrun.sh 28` output: precheck PASS, verify-items PASS (81), simulate (every other wave-28 item WAITs on its chain
predecessor), fake deploy, duplicate refusal ("nothing changed"), rollback-check PASS, and finally
"FAKE DEPLOY, DUPLICATE REFUSAL, AND ROLLBACK PASS" (log: `dryrun_28.log`).

### Rev 1 §5. Item table

Superseded: see the Rev 2 item table (section R6).

### Rev 1 §6. Risks / open points for the reviewer

- v1 P3E-recipe time is extrapolated (≈ 166 min, 150-185); the 420-min limit leaves margin. V1_SMK_p3 is the first real
  run of the P3E trainer on the v1 policy.
- SFT_CAL quality: if SFT Base clips give a degenerate std (< 1e-3 floor) the calibration refuses and every SFT P3 /
  MEANO arm fails fast (requires_pass); SFT_NFT / SFT_DDPO (M3 only) still run.
- Card confounds: formal s42 1.5 runs were trained on a 5070 Ti; wave-28 trainings on the 5090, SFT / v1 tests on ws3.
  CARD_* measures the test-card difference for 1.5 Base only.
- The P3E post-hoc gates for seeds 43 / 44 need the seed-42 gates; a seed-42 stop rule lowers F for all seeds (as P3E).
- Lane-2 priorities saturate at 49 (band 30-49); the order is the chain's (after_ended), not the priority.
- The live snapshot is from 09:19Z. The deploy precheck refuses if plan.json, SHA256SUMS or the controller files have
  changed since then; state.json is not pinned. The barrier set was computed from that plan, and no new main item can
  appear without a plan change.
- Cuts (SFT_PREREG §8) are made as a documented `hold_set` in a spec; this spec holds nothing. Cut 1 is SFT_R2 and its
  tests, listening, statistics and MATRIX_full. Cut 2 is F3 / F4 plus MATRIX_v1p3, and includes cut 1. Neither cut
  touches a core seed or a formal test.
