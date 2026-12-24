# Wave 33b candidate: E2b (wave-29 control recipe trained on the M0 reward head)

Status: Final build against the live plan `08f8fe9e4946...` of 2026-12-24T07:41:48Z. Not deployed, not pushed, no independent review yet.
Branch `codex/w33-mechanism`, local. Commit `2f77217`. After `65e1cdf` (the wave-33a code): `67a5347` (E2b), `0485981` (fix: runs without `train.ext`), `b3e6721` (three older tests),
`8b4ecbf` (merge with the G2 repair `53d2369`; E2b becomes section 8; three missing tests) and `2f77217` (one passage of section 8, no code).

## 1. What changed

- `ext/reward_head.py` + `ext/reward_head_server/m3_score_server.py` (new): the training reward is another head of the same Robust_RM checkout. The unmodified scorer loads and checks M3;
  then only the MLP weights are exchanged. sha256 of the head file checked before the first rollout, in the scoring process and in the STATUS.
- `ext/train_variant.py`, `ext/run_ext.py`: opt-in key `reward_head`, allowed only beside the wave-29 control recipe. Without the key every run takes the old path.
- six experiment files; preregistration section 8 of `phase3/docs/W33_MECHANISM_PREREG.md`; `tests/test_reward_head.py`.
- `tests/test_w29_pilots.py`, `test_p3_evd.py`, `test_reg_match.py`, `test_rubric_port.py`, `test_v1_ddpo.py`: the new items or the new key are named exceptions in "everything else is unchanged" checks, as earlier waves were.
  Their code list and configuration are compared with the controls in `tests/test_reward_head.py` instead.

The bundle holds `ext/w33.py` **with** the G2 repair (as in `53d2369`). No item of wave 33b runs that file; the 33a and 33a2 items keep their own bundles.

## 2. Items

| Item | Lane | Priority | Needs PASS of | Estimate | Limit | mem / cpus |
|---|---|---|---|---|---|---|
| W33_E2B_M0_s42 | 1 (ws2) | 986 | XS_smoke_train, X00_devset | 41 min | 120 min | 40 GB / 6 |
| W33_EV_E2B_M0_s42 | 1 (ws2) | 987 | X00_devset, own training | 7 min | 90 min | 16 GB / 8 |
| W33_E2B_M0_s43 | 1 (ws2) | 988 | XS_smoke_train, X00_devset | 41 min | 120 min | 40 GB / 6 |
| W33_EV_E2B_M0_s43 | 1 (ws2) | 989 | X00_devset, own training | 7 min | 90 min | 16 GB / 8 |
| W33_E2B_M0_s44 | 2 (ws3) | 990 | XS_smoke_train, X00_devset, W30I_WS3_SMOKE | 41 min | 120 min | 12 GB / 6 |
| W33_EV_E2B_M0_s44 | 2 (ws3) | 991 | X00_devset, W30I_WS3_SMOKE, own training | 7 min | 90 min | 16 GB / 8 |

Command, environment, memory, cpus, time limit and dependencies equal those of the control item of the same seed (checked in the dry run). About 2.4 GPU hours, from the measured times of the controls
(the first evaluation control took 15 min, the other two 7). Lanes 0 and 3 are not used. No new Base: the reading uses the finished items `W29_EV_BASE` (s42, s43) and `W32_EV_BASE_ws3` (s44).

### 2.1 What stops the first training

Nothing below is tried again: the stage ends with FAIL, `launch.py` writes `retry: never` and exits with 1, and the controller does not start a recorded item a second time.
The evaluation of that seed is still released but stops itself within seconds (section 4). The other seeds are not affected.

| Case | What happens |
|---|---|
| Head file wrong or missing | sha256 compared with the pin before the scoring process starts, again inside it, with class and tensor shapes, and in its start-up report. `NonRetryableError` or `RuntimeError` **before the first clip is generated**. |
| Score not finite or wrong shape | `FloatingPointError` in the scoring call; the training ends there. In a training round this is before the update; in a validation (rounds 50, 100, 150, 200) the update before it is already saved. |
| Score server dies, or CUDA out of memory in it | The scoring call raises "died during score ... No score was returned" (or the server's error). The client is marked unusable, starts no new process and invents no value. The training ends there, as in the row above. |
| Score server hangs | the call ends after 1800 s, or the 120 min limit of the item comes first. |
| RAM | stop at 40 GiB (s42, s43) or 12 GiB (s44) of the process tree, or below 6 GiB free on the node. Checked every 0.5 s. SIGTERM, at most 5 s, then SIGKILL of the own process group. |
| VRAM | stop at 85 % of the card in use, about 13.5 GiB of 15.9. Checked every 1 s. SIGTERM, at most 30 s, then SIGKILL of the own process group. |

**One retry inside the process exists, as in the controls:** `gen_retries: 2`. If the *generation* of one clip raises an ordinary error, for example CUDA out of memory in the generator, the same clip with the same seed is
tried at most two more times, then the training ends. Scoring and the parameter update are never repeated, and a stop by the watchdog is not caught by this.
Outside the process, section 8.5 of the preregistration allows **one rerun by hand** with the same settings after a hardware or infrastructure failure, never because a result looks unusual. Nothing does this automatically.

Limits of the watchdog: it is software, Slurm does not enforce `--mem` here; a spike between two samples can be missed; if `nvidia-smi` gives no answer, the VRAM limit is not checked for that time.
The 14 GiB warning can never appear for s44, because its stop at 12 GiB comes first. None of these checks would notice a right file whose scores make no sense; the score check in section 6 looks at this on 12 clips.

### 2.2 Expected peak

Measured by the same watchdog in the controls, read on 2026-12-24T08:05:53Z from `after10/artifacts/e4x_<item>/reviewed_outcome.json` (`logs/peaks_33b.txt`); no swap, no warning, no other program on the card:

| Control | min | RAM peak GiB | stops at GiB | card peak MiB | share of card | lowest free RAM on the node GiB |
|---|---|---|---|---|---|---|
| W29_CTL_s42 | 40.0 | 7.77 | 40 | 10401 | 63.8% | 55.4 |
| W32_CTL_s43 | 41.0 | 6.09 | 40 | 10417 | 63.9% | 55.0 |
| W32_CTL_s44 | 38.7 | 8.36 | 12 | 10417 | 63.9% | 24.1 |
| W29_EV_CTL_s42 | 15.4 | 6.88 | 16 | 9905 | 60.8% | 54.6 |
| W32_EV_CTL_s43 | 6.6 | 5.75 | 16 | 9893 | 60.7% | 55.4 |
| W32_EV_CTL_s44 | 6.4 | 5.76 | 16 | 9905 | 60.8% | 24.3 |

**The expected peak is the peak of the control.** M0 and M3 have the same layers and the same file size (11 MB). At the start both heads are in memory for a moment, about 11 MB more. The scoring server of the
training is closed before the evaluation inside the training starts its own M3 server, so two servers never run together. This is reasoning; the peak with M0 has not been measured.
Smallest distances: s44 training 8.36 of 12 GiB RAM, trainings 63.9 % against 85 % of the card.

## 3. Hashes

| File | sha256 |
|---|---|
| live base plan (2026-12-24T07:41:48Z) | `08f8fe9e4946b52a860dbef120e8ce856644feb23048625f192c932d06e30541` |
| source tree / commit | `4261784a38b39d21d1f3dc37d584f401241aefd9` / `2f77217129e874645e5c46f50459227bca3dc56f` |
| built_33b.tar | `716f25b6360b73bea5fa0e4c265676c6f70440a89ca966d9fc6a6da5e8bafee5` |
| bundle manifest (expr4_w33b_v1) | `fbdbfa0ef1f1c167490a7e3d00c752c6e66f62726887f11b172bb4b9e656c3c6` |
| p25_spec_33b.json | `e6aeac5655aa34f4ff8a3db185d21f204f7ddc93c32b08644f92df8f01efbd45` |
| EXPECTED_P33b.json | `6b619916af3122efc638690110ec44d4eb882183267038751977b2500523b8b5` |
| new plan | `403117410b43e95c9f9ef42954410de9050c72945f7c5b75813d3d3651880b96` |
| p24.py (same file as in 33a2) | `3bc3bcea2d6795e469306c625167f42e9e65ab5f0cbbe831f5c7ac6822722449` |
| head M0_best.pt | `7395a7d86366e78168be7b33f34e84ec157cc2709a2a136243323d9b3dd0517c` |
| launch.py (same file as for the controls) | `1bda8aebaad62f2493589f2dc60c6e4a8400c5227cd66f42ff731a6b04774815` |
| E2B_PREDICTIONS.md | `5d2dfc89a1db95367f1b327f1343f824a2304e063295b06a92da71b021534800` |

## 4. Dry run (5 scenarios) and simulation

- `FAKE DEPLOY, DUPLICATE REFUSAL, GATE WALK, AND ROLLBACK PASS`: as_is
- `FAKE DEPLOY, DUPLICATE REFUSAL, GATE WALK, AND ROLLBACK PASS`: queue_moved
- `FAKE DEPLOY, DUPLICATE REFUSAL, GATE WALK, AND ROLLBACK PASS`: queue_empty
- `REFUSED WITH NOTHING CHANGED`: plan_changed
- `REFUSED WITH NOTHING CHANGED`: w33b_exists

`queue_moved`: running jobs ended and others started. `queue_empty`: no job runs or waits. The gate walk (33 checks) shows: exactly six new items, all 725 existing items byte-identical and in the same order,
the start decisions of all 82 open existing items identical right after the deploy, after a FAILed training and after all six have ended, lanes 1 and 2 only, trainings depend on no wave-33 item,
each evaluation is released only after its own training has ended, a FAILed training does not affect the other seeds, and every open existing item has a smaller priority number (largest 963).

**A failed training does not lead to an evaluation, but the evaluation job itself does start.** `after_ended` releases it, then it stops at `requires_pass` before any model is loaded, with state FAIL, exactly like the
wave-32 controls. Shown with the bundled code and the real command for all three seeds and four states of the training (no STATUS, RUNNING, FAIL, plumbing PASS): exit 1 after 2 to 8 s, no clip, no score
(`logs/failed_training_33b.txt`).

```
== scale 1.0 deploy 24 Dec 16:41: started without 39 with 45, peak active 4->6; missing []
     W33_E2B_M0_s42 lane 1 24 Dec 16:44 -> 24 Dec 17:25
     W33_E2B_M0_s44 lane 2 24 Dec 16:44 -> 24 Dec 17:25
     W33_E2B_M0_s43 lane 1 24 Dec 17:25 -> 24 Dec 18:06
     W33_EV_E2B_M0_s44 lane 2 24 Dec 17:34 -> 24 Dec 17:41
     W33_EV_E2B_M0_s42 lane 1 24 Dec 18:06 -> 24 Dec 18:13
     W33_EV_E2B_M0_s43 lane 1 24 Dec 18:14 -> 24 Dec 18:21
   GPU minutes of the new items: 144.0
   existing items that end later (min): {}
   last existing item ends 25 Dec 23:39 -> 25 Dec 23:39

== scale 1.5 deploy 24 Dec 16:41: started without 39 with 45, peak active 4->6; missing []
     W33_E2B_M0_s42 lane 1 24 Dec 16:44 -> 24 Dec 17:46
     W33_E2B_M0_s44 lane 2 24 Dec 16:44 -> 24 Dec 17:46
     W33_E2B_M0_s43 lane 1 24 Dec 17:46 -> 24 Dec 18:48
     W33_EV_E2B_M0_s44 lane 2 24 Dec 18:16 -> 24 Dec 18:27
     W33_EV_E2B_M0_s42 lane 1 24 Dec 18:48 -> 24 Dec 18:59
     W33_EV_E2B_M0_s43 lane 1 24 Dec 18:59 -> 24 Dec 19:10
   GPU minutes of the new items: 216.0
   existing items that end later (min): {'V1_TEST_R0_s43': 22, 'V1_TEST_R1_s43': 23}
   last existing item ends 26 Dec 16:56 -> 26 Dec 16:56
```

The first block is the plain estimate, the second takes every job 1.5 times as long. Taiwan time. No existing item is lost.
Deployment times over 24 hours, every 20 minutes:

- duration x1: 56 of 72 deploy times delay no existing item. Largest delay per item: SFT_STATS_R2 72 min (deploy 25 Dec 04:33), MATRIX_v1p3 68 min (deploy 24 Dec 22:13), V1_STATS_P3 62 min (deploy 24 Dec 22:13), MATRIX_full 62 min (deploy 25 Dec 04:53), LST_SFT_R2_s42 35 min (deploy 25 Dec 04:33), V1_TEST_R1_s43 31 min (deploy 24 Dec 15:53), V1_TEST_R1_s44 31 min (deploy 24 Dec 21:33), V1_TEST_R0_s44 21 min (deploy 24 Dec 21:13); items that can be delayed: 11.
- duration x1.5: 42 of 72 deploy times delay no existing item. Largest delay per item: SFT_STATS_R2 114 min (deploy 25 Dec 12:13), MATRIX_full 114 min (deploy 25 Dec 12:53), MATRIX_v1p3 107 min (deploy 25 Dec 02:33), V1_STATS_P3 104 min (deploy 25 Dec 02:33), LST_SFT_R2_s42 58 min (deploy 25 Dec 12:13), V1_TEST_R1_s43 53 min (deploy 24 Dec 17:13), V1_TEST_R0_s43 52 min (deploy 24 Dec 17:13), V1_TEST_R1_s44 52 min (deploy 25 Dec 01:33); items that can be delayed: 12.

Lower priority does not mean no delay. The controller keeps up to two jobs per lane in the queue, so both lane-1 trainings are submitted at the same tick, and an existing item can wait for two 33b jobs. (Corrected after the bundle review, S1; the earlier text said one.)
With a deployment time every 10 minutes instead of 20, the reviewer found 78 min (x1) and 117 min (x1.5), both for MATRIX_v1p3. If both trainings ran to their 120-minute limit, the delay could reach about 240 min. No item is lost.

## 5. Tests

All on the CPU, no GPU job. Logs are in `logs/` unless another folder is named.

| What | Code | Result | Log |
|---|---|---|---|
| Whole suite, 49 files | `8b4ecbf` | 46 files without a failure, 2 helper files that hold no tests, 1 file with one failure: `test_ext_infer::test_handlers_cover_contract`, which failed before wave 33 too. 6 tests skipped: 2 need a CUDA machine, 3 need the ACE-Step v1 tree, 1 has no reference for this torch version | `suite_8b4ecbf/SUMMARY.txt` |
| `test_reward_head.py`, `test_w33_yaml.py` | `2f77217`, coordinator's run | 32 passed, 4 skipped. The skipped ones start the real server process or need the Robust_RM checkout | `doc_tests_2f77217.txt` |
| the same two files, Linux, unpacked source archive, with the checkouts | `2f77217` | **36 passed, 0 skipped** | `tests_2f77217_with_checkouts.txt` |
| 13 broken copies of the code | before the merge | 10 caught, 3 not caught: tests were missing, the code was right | `broken_copies_33b.txt` |
| the 3 that were not caught, with the new tests | `2f77217` | **3 of 3 caught**; the unchanged code was not run in this log, because my RAM guard stopped it (its result is the row above) | `broken_copies_33b_2f77217.txt` |
| Stop conditions (section 2.1), 13 cases | `2f77217` + `launch.py` of the bundle | **13 passed** | `stops_33b.txt`, `stops33b_test.py` |
| Evaluation after a failed training, real command, 12 cases, and 15 cases with a recorder in place of the work | bundle | 27 of 27 as expected | `failed_training_33b.txt` |
| Bundle against the build result and the commit | bundle | 1079 files of `built_33b.tar` compared: 0 different, 0 missing, 0 extra; every file under `expr4/` is the committed one; `SHA256SUMS` rechecked after all tests | `post_run_final.out` |

The suite ran on `8b4ecbf`. `2f77217` differs from it only in one passage of `W33_MECHANISM_PREREG.md`, so it was not run again as a whole.

What the 13 stop cases show, with the real scoring client, protocol and server script, small heads and stand-ins for the encoders and the generator:

- The server process is killed between two calls, or while a call waits for its answer: this call and the next one raise an error, and no second server is started.
- The scoring call raises "server died", "nan" or "CUDA out of memory in the server", once for the training clips of round 2 and once for the validation clips after update 2: the training ends as FAIL at that call.
  In a training round there is no update of that round; in a validation the update before it is already saved. No clip is generated again, no call is repeated, no second server, no evaluation.
  In these six cases the error is raised by the test in place of the server; the really killed server is the case above.
- The head is refused at the start: no clip is generated.
- `launch.py` on a toy program that ignores SIGTERM: it is stopped at the RAM limit, at 86 % of the card and at 5.5 GiB free on the node, and killed within about 5 s. Card and node values were replaced by numbers, RAM was real.
  A program that ends with an error is recorded as FAIL. In all four cases it was started once, with `retry: never`, exit 1.

Four earlier attempts are kept in `logs/`. All four were mistakes in my own test scripts, not in the code:
`tests_2f77217_with_checkouts_attempt1_incomplete_unpack.txt` (only half of the archive was unpacked), `stops_33b_attempt1_sensor_bad_from_start.txt` (the replaced sensor values were bad before the toy program had started),
`stops_33b_attempt2_empty_checkpoint_check.txt` (10 passed, but one check looked for a file that never exists, so it proved nothing) and `stops_33b_attempt3_wrong_expected_round.txt`
(the corrected check expected the wrong round; it also showed that no case let the score fail inside a training round, so those three cases were added).

## 6. Not tested

- **No training step with M0 has run on a GPU, and M0 has not been run with the fp16 encoder that the training uses.**
- **Score check after the build (`logs/m0_score_check.txt`): FAIL by the rules fixed before the run, although the scores agree.** 12 clips, on the CPU, our code against the independent implementation of the analysis scripts: largest difference 0.0 for M0 and 0.0 for M3 (limit 1e-3).
  The rule that failed asked for more than 0.01 between M0 and M3 on every clip; 11 of 12 passed, the smallest gap is 0.0084. The limit was not changed afterwards. A swapped head would still show in the values, because that gap is 8 times the 1e-3 limit.
  Both sides share the encoder code and the head loader, so an error there would not show. There is no comparison with the official scorer.
- RAM, VRAM and time with M0 were not measured (section 2.2).
- The watchdog was tried on a toy program with replaced sensor values, not on a real training or a real card. Hang of the score server: read in the code only.
- The analysis script was not run on an E2b folder. `val_m3.csv` of these runs has an empty `m3` after round 0 (the M0 score is in `reward_head_score`). `cpu_analysis/curves.py`, `collect.py` and `ext/p3e_matched.py` skip empty values; this was read in the code, not run.
- The deployment itself was only simulated on a copy of the live state of 2026-12-24T07:41:48Z. The live plan had the same hash at 2026-12-24T08:26:02Z.

## 7. If the live plan changes before the deploy (nothing to edit)

From this folder in Git Bash; the snapshot is one read-only ssh connection and needs a folder name that does not exist yet:

```
MSYS_NO_PATHCONV=1 wsl.exe -e bash ./snap33b.sh live_c
python mk_spec33b.py live_c ../expr4_phase3_wave33a2/phase24_candidate/p25_spec_33a2.json 33a2      # the last deployed wave; replace both arguments if there is a newer one
MSYS_NO_PATHCONV=1 wsl.exe -e bash ./build33b_wsl.sh 4261784a38b3 live_c > logs/build_run.out 2>&1
MSYS_NO_PATHCONV=1 wsl.exe -e bash ./post33b_wsl.sh live_c final
python mk_candidate33b.py live_c final
```

`mk_spec33b.py` stops if the plan already holds an E2b item, if an open item has a priority number of 986 or more, or if the controller code changed.

## 8. Deploy and rollback (for the coordinator, after an ADOPT review of this build)

The review must be `phase24_candidate/INDEPENDENT_REVIEW_P33b.md` and must name the final bundle manifest.

```
MSYS_NO_PATHCONV=1 wsl.exe -e bash -c "bash ./phase24_candidate/start_deploy_waiter_from_wsl.sh p25_spec_33b.json $(sha256sum phase24_candidate/INDEPENDENT_REVIEW_P33b.md | cut -c1-64)"
```

Rollback on the cluster (the deploy log prints the exact name): `bash after10/rollback-phase24-33b-<stamp>.sh`. The deployment refuses if the live plan is not the base plan of section 3.

The rollback works only until the first new item has a record, a ticket or an output, about 10 minutes after the deployment. After that, HOLD is the way to stop. HOLD stays set after a successful rollback, and also when the rollback refuses at its second check; the controller then starts nothing until someone removes HOLD.
