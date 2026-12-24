DISPOSITION: ADOPT
CHECKS: math=PASS code=PASS literature=PASS dataset=PASS safety=PASS resume=PASS
MANIFEST: d6edc404fbb92326462865ee16cadb9c4be6e2ace8ca4da59571056f296fe2a2 (1063 files)
REVIEWER: Claude-independent
AUTHOR: Claude
AUTHORIZATION: 2026-12-18 APPROVE WITH AMENDMENTS — Expr4 Phase 2

# Independent review, wave 33a (noise-level gating, G2, exploratory)

**Result: ADOPT.** No blocker. One test fails; the failure is older than wave 33 and has no effect on it (T1). Read C1 before choosing the time of
deployment.

The AUTHORIZATION line is the fixed text the tool expects. It names the Phase 2 approval, not this wave. For this wave I read the owner's own messages
in the project conversation: the three experiments (2026-12-23 23:11 TW), deploy G2 once its review has passed (2026-12-24 00:05), add the 12.5 %
condition with 300 more clips (00:41). They cover this bundle. E1 and E2b are not in it and need their own reviews.

## What each value rests on
| Check | Value | Basis |
|---|---|---|
| math | PASS | Separate code review of 65e1cdf: gate steps, scaling, checks S0-S7; 10 of 10 mutations caught. I recomputed the number of active steps (50 / 20 / 30 / 40 / 20): correct. |
| code | PASS | Same review: no blocker, no open major. Full test run: 1147 passed, 6 skipped, 1 failed (T1). |
| literature | PASS | Little to check: the preregistration, `w33.py` and `lora_gate.py` cite no paper. I did not judge novelty. |
| dataset | PASS | All items read D100 (`dev.csv`), none reads test100. The S4 references each hold exactly 100 clips at k = 0 with the same 100 prompts. |
| safety | PASS | My own bundle check: limits, watchdog, nodes, no `scancel`, no training. |
| resume | PASS | My own bundle check: no id starts twice; old clips are reused only with the same condition and the same code. |

## What I checked
- **Manifest.** `sha256(SHA256SUMS)` equals the value above; 1063 rows = 1063 files, no wrong hash. 1062 files of the tar are byte-identical to
  commit 65e1cdf, which is public on `codex/w33-mechanism`. The other six are build files. `phase24_candidate` equals the tar, 1068 of 1068.
- **Against wave 32.** `launch.py`, `p24.py` and the deploy / rollback / waiter scripts are identical. 13 files added, 6 changed (and
  SHA256SUMS), none removed. No `gated_train.py`, no E1 / E2b item, no credentials.
- **Plan.** The 719 existing items are unchanged and in the same order. Five items added, priorities 981-985 (largest open one before: 963), on ws2 and
  ws3 only. Live plan at 2026-12-24 01:11Z: still the base plan of this bundle; no HOLD, no trace of W33.
- **Pins.** I hashed the three `state.pt` files on the cluster and read the source manifests (`checkpoint_sha256` of the r200 rows). File, manifest
  and YAML agree in all 64 digits for `W29_CTL_s42`, `P2_Q4_high_weak_s43_u200` and `P2_Q4_high_weak_s44_u200`.
- **Failure handling.** `W33_CHECK` must PASS before any G2 item starts. This is enforced by the controller and again by `run_ext.py`.
- **Resources.** 3152 clips. A comparable item made and scored 500 clips in 924 s, so 1000 clips take about 31 min of the 90 allowed. Peak 10.4 GB card
  memory and 7.4 GB RAM; about 12 GB of disk.
- **Dry runs (logs read).** Deploy, rollback and a moved queue pass. A changed plan, an existing W33 record and a second deploy are refused.
- **Test run (run by a helper; I read the summary and the logs).** All 48 test files of `expr4/tests` finished: 45 pass, 1 fails (T1), 2 hold no
  tests. 1147 passed, 6 skipped, 1 failed. The tested tree equals the bundle in all 1051 `expr4/` rows of the manifest.
  - The two files without tests, `test_ext_infer_fakes.py` and `test_ext_train_helpers.py`, are helper modules ("Holds no tests", "No tests here").
    They never had a test and are the same on the base branch.
  - The 6 skipped tests need something this PC lacks: a GPU switch and a CUDA card (`test_trainer_gpu_mock`, 2), the ACE-Step v1 source tree
    (`test_policy_v1_upstream`, 3), a recorded reference for this PyTorch version (`test_ext_train_variant`, 1). They cover the trainers and the v1
    backend. Wave 33 changes neither, trains nothing and does not select the v1 backend.

## Findings
**BLOCKER:** none.

**T1. `test_ext_infer.py::test_handlers_cover_contract` fails: old and unrelated to wave 33.**
- The test requires exactly 9 handlers. `run_ext.py` had 42 before wave 33 (46088e6, and the same file on `codex/expr4-phase3`), so the test
  must fail there too. The test file has not changed since 2026-12-17.
- Wave 33 adds four handlers (`w33_checks`, `w33_eval`, `w33_map`, `w33_e1_gate`) and changes or removes none. All 46 targets exist. The later
  assertions of the test, which are never reached, hold as well.
- Older notes report the same failure (`PHASE2X_REG_IMPL.md:48`, `PHASE2X_RUBRIC_IMPL.md:98`, `PHASE2X_V1DDPO_IMPL.md:107`).
- I compared the files and did not run the test on 46088e6. The helper's "parent" run fails in the same way, but its tree already has wave-33
  handlers, so it is not evidence for the base.
- Not a reason to stop. Update the list later; a test that always fails cannot report a real gap.

**CONDITIONS** (neither blocks the deployment itself)
- **C1. Deploy time.** If deployed between about 09:20 and 12:10 TW, `W33_G2_WEAK_s43` can hold ws3 while `V1_TEST_R0_s42`, `LST_V1_R0_s42`,
  `V1_TEST_R1_s42` and `LST_V1_R1_s42` wait: up to 28 min, or 46 min if W33 runs 1.5 times slower. None is delayed between about 12:10 and 14:50. The
  end of the whole plan does not move. Check the queue again just before deploying, and use the direct script, not the waiter.
- **C2. Rules v2.3.** The preregistration says v2.2 is not final and v2.3 must be time-stamped on the cluster before any G2 metric is read. The
  coordinator reports the stamp `SHA256SUMS_20261224T012111Z_specv23.txt` with `g2_analyze.py` `e8b1b2c652aed9e678c432ee6efd3421dbed5be3d23f2bd75aaf3fa207814c97`.
  The file on this PC has that hash. I did not look at the stamp on the cluster.

**NOTE**
- **N1.** A healthy run can FAIL on limits that have not been tried on the real model: S1 / S2 allow only the noise of one repeat run; S6 needs an
  effect above 1 %; S7 needs repeat noise below 0.5 %, and in `W33_G2_CTL_s42` also a 1 % difference between scale 0.125 and 0.25 on 9 of 10 prompts.
  The last one shows only after 1000 clips, and then the table item does not start.
- **N2.** Any edit of `w33.py` or `lora_gate.py` after the first clip blocks a resume (intended).
- **N3.** The rollback script refuses once `W33_CHECK` is submitted, and it leaves HOLD set.
- **N4.** If `nvidia-smi` fails, the card-memory limit is off without an error (`launch.py` 153-154, 312). Same as in earlier waves.
- **N5.** S0 floor and S6 tolerance have no fixed cap (`w33.py` 639, 704). Read both numbers by hand after `W33_CHECK`.

## Not checked
- The real model on a GPU. All tests use CPU stand-ins; `W33_CHECK` is the first real test.
- `w33.py` and `lora_gate.py` for numerical correctness by myself: I read them for safety, resume and clip counts. The rest is from the code review,
  which ran 10 mutations on this commit and left the others out.
- The content of `g2_analyze.py` and of the v2.3 rules (not in the bundle).
- `test_math_analysis.py` and `test_signals.py` are not in the test run. Wave 33 changes nothing in their folders and they import none of its files.
- The cluster after 2026-12-24 01:11Z. The deploy script checks the live plan, HOLD and W33 traces again.
- Refusal on an existing HOLD or W33 output folder: in the code, not dry-run. The live controller code after 2026-12-23 18:29Z.
