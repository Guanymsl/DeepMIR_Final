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

Real audio scored with M0 through our code (added after the build; this file is not in the bundle's manifest). 12 stored clips (4 prompts x 3) on the CPU, bundle code, real server, against the separate implementation of the hack-theory analysis: largest difference 0 for M0 and 0 for M3 (limit 1e-3), correlation within prompts 1.000.
By the rules fixed before the run the check as a whole is a FAIL: M0 and M3 had to differ by more than 0.01 on every clip, and on one clip they differ by 0.0084 (largest 0.77). A swapped head would still break the 1e-3 limit on all 12 clips.
Both sides share the encoder code and the head loader, and nothing ran on a GPU. Log: `m0_score_check.txt`.
