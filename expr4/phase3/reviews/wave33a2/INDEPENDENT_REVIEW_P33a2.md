DISPOSITION: ADOPT
CHECKS: math=PASS code=PASS literature=PASS dataset=PASS safety=PASS resume=PASS
MANIFEST: bb917b2abfe53fa5868ab50a7a8db142249db45972f36419cf8afdcc4f49a85b (1065 files)
REVIEWER: Claude-independent
AUTHOR: Claude
AUTHORIZATION: 2026-12-18 APPROVE WITH AMENDMENTS — Expr4 Phase 2

# Independent review, wave 33a2 (second and last run of W33_CHECK; new reviews of four waiting G2 items)

**Result: ADOPT.** I found nothing that blocks the deployment. Five tests fail in the full test run; none of them is caused by this bundle (T1 to T4).
Read C1 before deploying: the owner has been told about the repetition, but has not approved it in words.

The AUTHORIZATION line is the fixed text the tool expects. It names the Phase 2 approval, not this wave; see C1 for what the owner has and has not said.

## What each value rests on
| Check | Value | Basis |
|---|---|---|
| math | PASS | I read the new S6 against Amendment 1: which state is "right" comes from the grid step, not from the gate; the limits are absolute (1e-4 / 5e-3); a NaN or a missing step fails. The numbers quoted in the amendment match the stored first run. The S6 code also has its own review: PASS (C2). |
| code | PASS | 1064 of 1065 files equal the commit; the paths from plan to code were followed. In the test run all 84 wave 33 tests pass; the 5 failures elsewhere have other causes. |
| literature | PASS | Nothing to check: no paper is cited in the changed files. |
| dataset | PASS | Same prompts, seeds, checkpoint and 152 clips as the first run. G2 files unchanged: 3000 clips, 300 of them `scale0125`. |
| safety | PASS | My own dry runs: 25 cases, below. No lane 0, no lane 3, no training, no change of controller code. |
| resume | PASS | A stored FAIL is run again, never reused. Only a PASS written by this job opens G2. |

## What I checked
- **Hashes.** Manifest as above, 1065 rows = 1065 files. Spec `a09fe439d325ee716ccc61bd80f16697c427bbc36550191722ee464447f5a93c`, new plan
  `08f8fe9e4946b52a860dbef120e8ce856644feb23048625f192c932d06e30541`, base plan `c5c396873fa117b7aaab7df255de752948c9c5821cbbcf112b6cf6a04afff9fa`. All 1070 files of the tar
  equal their copies in the candidate folder. Of the 49 files outside the tar, 46 equal 33a; the other three are the base plan, the spec and this report.
- **Content.** Only `launch.py` is not from commit 53d2369; it is the file of 33a. Against `expr4_w33a_v1`: two files added (the kept record of
  the first run), six changed (`W33_CHECK.yaml`, `ext/w33.py`, the preregistration, `test_w33_g2.py`, `test_w33_yaml.py`, `w33_fakes.py`) and the
  in-bundle SHA256SUMS. None removed. The deploy and rollback scripts are those of 33a.
- **Plan.** 724 items stay identical and in order; `e4x_W33_CHECK_r2` is the only new one. It differs from the first item in id and `ACESTEP_PROJECT_ROOT`.
- **Which code runs.** The review file of an item names bundle and manifest; the job checks both again at its start and runs from that folder. After
  my test deployment r2 and the four G2 items name `expr4_w33a2_v1`. The old name `expr4_w33a_v1` is left in two places: the review of
  the first run, as it should be, and a history field (`supersedes`) in the four G2 reviews, which no controller code reads.
- **Gates** (the real `advance.py`, 19 checks). After the deployment only r2 becomes ready. FAIL, REVIEW, ATTEMPT or no record of r2 opens nothing.
  A PASS in the ledger with a FAIL in the result file opens nothing. A true PASS opens the three G2 items and not the table; the table needs all three.
  Decisions for the other 71 Expr4 items do not change.
- **Result file.** r2 writes `ext/W33_CHECK/STATUS.json`, the file the G2 items read. The old one is copied to `status_history/`, and RUNNING is written before the work
  starts. The old FAIL can neither block r2 nor count as a PASS.
- **Refusals and rollback.** The six scenarios of the builder, run again by me: 2 deploy, 4 refuse. 16 more refusals of my own (first run missing from the ledger;
  its record in REVIEW; review file missing, rejected or for another item; HOLD; old output folders; other LOCK; changed bundle, spec, controller code or
  report; `squeue` failing): all refuse and change nothing. Three more deployments work, one with the first run's real folders in place. Rollback restores every byte, and refuses
  once r2 has a record.
- **Resources.** First run: 264.84 s, 7.8 GB card memory, 3.25 GB RAM. Allowed: 60 min, 16 GB RAM. The new S6 adds about 72 decoder calls, less than two clips.
- **Risk of losing the only repetition to an exception.** The new hook stops on a decoder call without a cache or with positional arguments. In the
  first run all 50 calls of a clip passed the cache by name. I see no path to that stop.
- **Credentials.** 1118 files searched for keys, tokens, passwords and logins in addresses: none.

## Test run (started by the coordinator; I read the logs)
Windows Python with 2 CPU threads. The tested folder is at commit 53d2369 and has no local changes; the 1064 bundle files that come from the commit are byte-identical there.
**48 files: 1157 passed, 5 failed, 6 skipped.** Two of the 48 are helper modules without tests (exit code 5). The wave 33 tests all pass: `test_w33_g2` 76, `test_w33_yaml` 8.
The commit changes no trainer code. Of the 5 failures only the one in T4 was on the list of expected failures I was given, so I looked for the cause of the other four:

**T1. `test_ext_train_variant.py::test_formal_path_matches_pre_hook_reference` fails in this run. It is not caused by the bundle, and the older explanation was incomplete.**
- The test compares a small CPU training run with values recorded bit for bit.
- I ran it on three commits (`30477fd`, where it was added; `65e1cdf`, the 33a commit; `53d2369`, this one) with the normal 16 CPU threads: **it passes on all three**, with
  identical logs. With `OMP_NUM_THREADS=2`, the setting of the test run, it fails on `65e1cdf` and `53d2369` with the same hash as in the test run.
- The cause is therefore rounding: two threads add numbers in another order (seventh to eighth digit of the loss). The notes of 33a call it a failure on Windows. It is a
  failure with two threads.

**T2. `test_reg_match.py`: 2 failures** (`test_ddpo_velocity_mse_gradient_is_constant_coefficient_mse`, `test_trainer_constant_mse_and_nft_profile_runs`).
The numbers differ in the last digit (0.0044280000000000005 against 0.004428). In my runs both fail the same way on `65e1cdf` and `53d2369`, with 2 and with 16 threads. The
Linux test run of `65e1cdf` passes all 21, and the 33a notes already list them as Windows failures.

**T3. `test_ext_train_estimators.py::test_nft_weights_of_any_estimator_in_range`: 1 failure, a mistake in how the run was started.** The variable `GCCA_ROOT` was not set, and the imported
package stops without it. My runs: without the variable the test fails on both commits; with it all 6 tests of the file pass on both, with 2 and with 16 threads.

**T4. `test_ext_infer.py::test_handlers_cover_contract`: 1 failure, old and known.** The test holds a fixed list of handler names that is out of date.

**Skipped, so not tested here:** one CPU training test of `test_w28_sft` (crashes on Windows; it passed on Linux at `65e1cdf`), two tests that need a CUDA card (`test_trainer_gpu_mock`) and three that need the installed ACE-Step v1 (`test_policy_v1_upstream`). The last five were also skipped on Linux.

## Findings
**BLOCKER:** none.

**CONDITIONS**
- **C1. The owner knows about the repetition but has not approved it in words.** Times are TW, 2026-12-24. The owner's own messages cover running G2 and deploying it once its
  review has passed (2026-12-23 23:11 and 23:50, 2026-12-24 00:05). The first run failed at 09:31. The owner was told of the failure at 09:37, at 10:09 that the check itself was corrected
  and would run once more, and at 10:29 and 10:44 that G2 stops for the owner's decision if it fails again. The owner wrote at 10:17 and 10:18 about other things, and nothing after 10:18.
  That is no objection, but it is not an approval either; do not record it as one. §6 of the preregistration did not allow this rerun; Amendment 1 makes the exception.
  **If r2 does not PASS, stop: only the owner can decide on G2 then.**
- **C2. Met: the separate review of the S6 code, by another Claude agent, is positive.** It covers the diff `65e1cdf..53d2369`, says PASS and has no must-fix item. I read it
  (sha256 `a85c4be69bd06b269ea12db98da05a11cbcf64a633f8464ce63d7a97aaa5710c`). The manifest is still the one I checked. If one byte of the bundle changes, this report is void.

**NOTE**
- **N1.** The new S6 limits were chosen after the first numbers were known. The amendment says so. No G2 clip or score exists, so no G2 result could influence them.
  Expected from the first run: wrong state about 0.017 to 0.02 against a limit of 0.005. The right state should be near 0, but this has not been seen on the real model.
- **N2.** The explanation of the 1 % (autocast belongs to a thread) is marked as unconfirmed in the amendment. r2 records the numbers that decide it. They are not part of
  the PASS. If they fail, E1 must not be deployed, but only the text says so: `run_e1_gate` does not read them (M2 of the S6 review). Fix that before E1 is deployed.
- **N3.** r2 overwrites `ext/W33_CHECK/s_checks.json` of the first run on the cluster. A copy is in the bundle
  (`92058d36...`, the hash that the first run's status file gives).
- **N4.** A G2 review file edited after the snapshot, still ADOPT for the same item, is replaced without a refusal. Its hash is recorded, and a rollback brings it back.
- **N5.** The builder's dry-run fixture does not contain the first run's result folder. Mine does.
- **N6.** The timing note C1 of the 33a report still holds: until about 12:10 TW `W33_G2_WEAK_s43` can delay the V1 items on ws3 by up to 28 min (46 min if slow). I did not compute it again.
- **N7.** `EXPECTED_P33a2.json` shows a local folder path. It is not part of the bundle. Remove it before publishing that file.
- **N8.** The S6 review asks (M1) whether ACE-Step switches a number setting only while it generates; then a correct gate could FAIL and use up the only repetition. I read the
  output of the coordinator's search in the cluster source: no autocast, TF32, matmul-precision or SDPA-kernel switch. It does show `cudnn.deterministic = True` near the end of the model files,
  which the coordinator did not mention. No line in that output sets it back, so the repeated call should see the same value. I did not see the code around it.
- **N9.** There is no experiment called `W33_CHECK_r2`: r2 is only the name of the queue item, and the results stay under `W33_CHECK`. Say so in the deployment record (M3 of the S6 review).
- **N10.** The commit with Amendment 1 was pushed (`codex/w33-g2fix`, according to the local git data) before the repetition.

## Not checked
- The cluster: no access in this review. The state used is the snapshot of 2026-12-24 02:03:51Z; the deploy script compares the live plan, code and HOLD again.
- The real model. The CPU tests use stand-ins; r2 is the first real test of the new S6.
- The whole test suite by myself: I ran only the files with failures again, and the skipped tests did not run. Also E1 / E2b, which are not in this bundle.
