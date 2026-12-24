CODE REVIEW: PASS 2f77217129e874645e5c46f50459227bca3dc56f

Object: branch `codex/w33-mechanism`, commit `2f77217`, compared with `65e1cdf` (24 files, 2211 added lines). Experiment E2b, wave 33b.
Date: 2026-12-24. The reviewer is a separate Claude agent that did not write the code and changed nothing in the repository.
All paths are relative to the repository, or to the wave-33b working folder for `logs/` and `m0chk/`. Line numbers are those of `2f77217`.

**Summary.** No must-fix finding. In code and configuration the reward head is the only difference from the control of the same seed. M0 is used for the training and M3 for the evaluation column `m3`, and I found no path that swaps them.
Runs without the new key are unchanged. There are two should-fix findings, both about tests; neither changes what the runs do, so neither needs a new bundle.
The main thing nobody has tested is a training step with M0 on a GPU.

## Findings

### Must-fix

None.

### Should-fix (tests only; can be done in a later commit)

**F1. One assertion never runs, so a prereg statement has no test at the place where it matters.**
`expr4/tests/test_reward_head.py:287-291` calls `TV.prepare(...) if hasattr(TV, "prepare") else None`. `ext/train_variant.py` has no `prepare`; the function is `plan` (line 1376). The block that should show "a run on M3 would not pass the verification" is therefore always skipped.
I switched off the check in `verify_run` (`ext/train_variant.py:1461`) and the whole test file still passed (25 passed, 3 skipped).
Concrete failure: if a later change removes that call, a finished run that reports M3 weights is accepted as an M0 run, and no test notices.
The code itself is right: with `TV.plan` in the test, the unchanged code passes, and the broken copy fails with the two expected names. The function behind it, `status_checks`, has its own test.

**F2. The guard against a wrong reward object is tested, but not its use in the trainer.**
Removing the call `RH.check_reward_object(reward, self.head)` (`ext/train_variant.py:798`) is not noticed by any test. Concrete failure: a later caller that hands an M3 reward to this trainer would train on M3 without an error at the start.
For the present runs this is a second line of defence, because `run()` itself builds the head. In a temporary test I built the trainer with an object labelled as M3: it was refused as intended.

### Notes

- **N1.** Five more checks can be removed without a test noticing. The refusal of a smoke run (`ext/train_variant.py:1854`) is not used by the six items. In `ext/reward_head.py:109-120` these are: the exchanged head was M3, the reported weights are M0, the preprocessing equals the frozen pin, and the pin file exists.
  The first two are repeated elsewhere (the server checks the M3 file before the exchange, the client class compares the reported weights). The pin checks are the only ones of their kind in the training. They are present in the code, and the CPU run on the cluster shows the encoder part of the pin check refusing.
- **N2.** Section 8.2, "A wrong or missing file stops the item without a retry": true in effect. A wrong or missing file is refused by the client with `NonRetryableError`. A failure that is only found in the server (start-up, time limit, other architecture) is a `RuntimeError`, for which the status file says `retry_allowed: true`. Nothing reads that field to start a run again, so there is no automatic retry.
- **N3.** Section 8.2, effect of the constant 1e-4: the 0.3 % uses the smallest standard deviation of the M3 controls (0.034). M0 has a spread about 0.68 times as large, so the worst case for M0 is nearer 0.4 %. This does not matter for the design.
- **N4.** Section 8.2 says the configurations are equal except for `train.ext.reward_head`. The derived list `train.ext.changed` also names the new key. It is a description, not a setting.
- **N5.** "After 04:17Z only the section number, this paragraph and tests were changed" is true for E2b. The same merge also brought the separately reviewed G2 repair (`53d2369`) into the branch. A trainer fix for runs without `train.ext` (`0485981`) is from 02:11Z, before that time, and touches no E2b run.
- **N6.** Each training also runs the in-process evaluation on D100 at its end, as the controls do. That score is M3 as well. Section 8.1 lists only the six queue items and does not mention this.
- **N7.** `E2B_PREDICTIONS.md` section 6 quotes the seed-44 control against `W29_EV_BASE`. Section 8.4 states the change to `W32_EV_BASE_ws3` openly.
- **N8.** If one of the client checks between the server start and line 121 of `ext/reward_head.py` raises an unexpected error, the server is not closed at that place. It ends with the training process (exit handler, closed input pipe, parent-death signal, 5 s parent check), so no GPU memory stays in use.
- **N9.** The head is loaded before the run folder gets its lock and status. If the head fails, the experiment's `STATUS.json` says FAIL but `run/STATUS.json` does not exist. The evaluation reads the first one.

## Answers

### 1. Is the reward head the only difference from the control? Yes

- Own comparison of the resolved configurations (own script, not the author's test): for each seed only `train.ext.reward_head.*` and the list `train.ext.changed` differ. Controls: `W29_CTL_s42`, `W32_CTL_s43`, `W32_CTL_s44`.
- Queue settings: same lane, time limit, processors and memory (40, 40 and 12 GB). Only the priority and the old wave-29 dependencies of seed 42 differ.
- Code path: `_train_locked` in `train.py` builds policy, reward and trainer in the same order. Prompts, noise, LoRA initialisation, batch order and checkpoints do not read the new key. The scoring process is separate and cannot use the random numbers of the training.
- Round 0 of the validation is the shared Base round with its M3 scores (`ext/train_variant.py:885-891`, `1289-1314`), as in the control.
- The trainer uses the score only through the advantage inside each prompt, so another scale or offset has no other effect. Validation decides nothing: r200 is fixed.
- Between the commits the controls were deployed with and `2f77217`, only `ext/run_ext.py` and `ext/train_variant.py` changed on the training path, in branches that need an opt-in key.

**Does the M0 path on the GPU differ from the M3 path of the controls in anything but the head file? No, as far as reading and a CPU run can show.**

- `HeadRM.__init__` first runs the complete official constructor on the same device: same commit check, encoders, preprocessing, one clip per call. Then it exchanges `self.model` only (`ext/reward_head_server/m3_score_server.py:31-44`). `research/` is unchanged in this diff.
- Half precision is used in one place, around the MERT encoder (`robust_rm/features.py:158-160` of the pinned checkout), before the head sees anything. MERT output is converted to float32, joined with the CLAP vectors, and the head runs **outside** autocast in float32 (`research/study10s/rm/reward_adapter.py`, `TeamRM._score`). For one clip M0 and M3 therefore get the same 2048 input values, and fp16 can reach M0 only through them.
- Both heads are loaded by the same `load_head`: strict key match, `.to(device).eval()`. The number formats of the M0 file do not matter, because its values are copied into the same float32 layers.
- A wrong precision cannot pass unnoticed: `HeadReward` compares the server's protocol, including `mert_dtype = "float32 with CUDA fp16 autocast"`, with the frozen pin. The CPU run shows this check working: the unchanged pin was refused.
- `m0chk/pulled/out/info.json`: the reports of the M0 server and the M3 server differ in the identity fields only (name, version, weights, reward head). Preprocessing, encoder protocol, determinism settings, server program and library versions are equal.
- Remaining small differences: working folder of the server, one extra environment variable, and about 11 MB for a moment while both heads are loaded.
- Size of the fp16 effect for M3, my own computation on the 800 clips of the table: median 0.0003, 99 % below 0.0021, largest 0.0071, against a spread of 0.43 inside a prompt for M0. The same number for M0 has not been measured.

### 2. M0 for training, M3 for the metric `m3`? Yes

- Training: file hash before the server starts (`ext/reward_head.py:99-103`), again in the server (`m3_score_server.py:33-35`), in the server's report (`ext/reward_head.py:109-121`) and in the status of the finished run (`ext/train_variant.py:1460-1463`). `run()` builds the head whenever the key is present (`1735-1745`).
- Evaluation: a separate process that always builds `M3Reward` with the M3 hash. The cache key contains the identity of the reward, so an M0 score cannot be read as M3.
- Validation: the M0 score goes to `reward_head_score` and `m3` stays empty (`ext/reward_head.py:142-159`).
- The client is a private copy of the adapter module; the shared module that `M3Reward` uses is not changed. Tested, and broken copies D and E below are noticed.
- Hashes of the local M0 and M3 files and their entries in `study/final_configuration.json` equal the pins.
- **Score check on the cluster (`logs/m0_score_check.txt`), recomputed by me from the two tables:** largest difference 0.0 for M0 and 0.0 for M3 on 12 clips. The table hashes and the hash of the rules written before the run are as stated. The report of that run names the M0 hash, the exchanged M3 hash and the hash of the committed server file, so the file on the cluster is the pinned one.
- That check is correctly reported as FAIL by its own rule c): the smallest M0-M3 gap is 0.0084 and 0.01 was required. The failed rule is about how far apart the heads are on one clip, not about our scores being wrong. Every one of the 12 M0 scores is at least 8 times the 0.001 tolerance away from M3. I do not see a reason to hold the deployment in it, and the limit should stay as it was written.
- What the check cannot show: both sides share the encoder code and the loader, and it ran in float32 on the CPU.

### 3. Do runs without the key behave as before? Yes

- 606 experiments exist on both sides. The resolved text, code lists, training configuration and fingerprint of 605 are identical; the only other change is the text of `W33_CHECK`, which comes from `53d2369`. The six E2b items are the only new ones.
- All changes in the trainer and runner sit behind `reward_head is not None` or the presence of the key.
- The merge took over `53d2369` unchanged: `ext/w33.py`, `W33_CHECK.yaml`, the two check records and the three G2 test files are identical, and the prereg only gained lines.
- Nothing committed imports the untracked `gated_train.py`.

### 4. Failure behaviour: no endless retry, no orphan, no silent continuation found

- **Server dies, returns an error or a non-finite score:** the scoring call raises, the client marks itself unusable and starts no second server, and the training ends with FAIL. `logs/stops_33b.txt` shows this with a really killed server.
- **Server hangs:** each call and the start end after 1800 s, and the item has a limit of 120 min. Read only.
- **Not closed:** `run()` closes it in `finally`, before the evaluation in the same process. It also ends with its parent and is in the process group that the launcher stops.
- **Wrong head file:** stops before the first clip is generated.
- **Resume:** refused if configuration or code differ from the checkpoint (`train.py:249`). The head is part of both.
- **RAM and VRAM:** same launcher and limits as the controls. The controls peaked at 6.1 to 8.4 GiB RAM and 64 % of the card. The closest limit is seed 44, 8.4 of 12 GiB. The author's texts give this correctly.
- **Retry:** the controller starts a recorded item only once. The only repeat is the generation of one clip (at most two more times, same seed), as in the controls.

### 5. Prereg section 8 against YAMLs, predictions and scope: consistent

- Names, lanes (1, 1, 2), priorities 986 to 991, controls, Bases, metrics, k = 0, 100 clips, CFG 1, 50 steps and the labels `ext:W33_E2B_M0_s<seed>:r200` agree.
- Three trainings and three evaluations, D100 only. No test100, no lane 0 or 3, no other head or seed.
- Hashes of `E2B_PREDICTIONS.md`, `E1_E2B_AMENDMENT_1.md` and `e2b_analyze.py` equal those in the text and in the 07:39Z stamp file. That stamp is later than section 8 and is not named there; it meets the condition "fixed by sha256 before the first E2b evaluation is read", as long as the files stay as they are.
- Checked times: commit of the section 01:52:22Z, G2 result 04:17:38Z, script 02:46Z, amendment 07:03Z, predictions file written 16:50:48Z on 23 December. All agree with the text.
- No untrue statement found. Notes N2 to N6 name the sentences that could be more exact.

### 6. Can the tests fail? Yes, with the gaps F1, F2 and N1

Copies A to R were run against the whole `tests/test_reward_head.py`, where the unchanged copy gave 25 passed and 3 skipped (Linux only). The real M0 and M3 files were used where the test asks for them.

| Broken copy | Noticed |
|---|---|
| A `run()` does not build the head | yes, 4 tests |
| B round 0 of the validation also uses the head | yes |
| **C finished run is not checked for its head** | **no (F1)** |
| D client starts the normal M3 server folder | yes |
| E client is the shared adapter module | yes |
| F seed 44 trained with reference strength 0 | yes, 2 tests |
| G seed 43 evaluated at r150 | yes |
| H seed 44 with 40 GB instead of 12 | yes |
| I seed 42 evaluated without FAD | yes |
| J seed 43 on lane 0 | yes, 2 tests |
| K server keeps M3 but reports M0 | yes |
| L code list without the two new files | yes |
| **N smoke run accepted** | **no (N1)** |
| **O trainer does not check its reward object** | **no (F2)** |
| P seed 42 with 60 minutes instead of 120 | yes, 2 tests |
| Q extra random number in the head's validation | no; harmless, see below |
| R prereg table with another lane for seed 44 | yes |
| P1 exchanged head need not be M3 (Linux) | no (N1) |
| P2 environment variable is not restored (Linux) | yes |
| P3 preprocessing not compared with the pin (Linux) | no (N1) |
| P4 missing pin file accepted (Linux) | no (N1) |
| P5 reported weights not compared in `HeadReward` (Linux) | no (N1); the client class compares them too |
| P6 two clips per call instead of one (Linux) | yes |
| P7 as K, with the small test heads (Linux) | yes |
| P8 server reports the M3 file after the exchange (Linux) | yes, 3 tests |
| P9 as D, with a real server process (Linux) | yes, 3 tests |

P1 to P9 were run against the three Linux-only server tests; the unchanged copy passed them. P7 is close to one entry of the author's list ("head not exchanged").

Q: the training draws from generators with their own fixed seeds (`train.py:345-354`, `474`) and the LoRA dropout is 0, so an extra draw from the global generator does not change the result, and a passing test is the right answer.

### 7. Private information in the added lines: none found

No account or host names of the cluster, private paths, e-mail addresses (only a dummy `t@example.org`), student numbers or names of people. The short machine names (ws2, ws3) are already public in earlier commits.
`tests/test_reward_head.py:27` holds forbidden words split into parts on purpose, as several files that are already public do. The commit metadata holds the public GitHub name and the noreply address.
This covers the commit only. The logs and scripts in the working folder were not checked for publishing: `m0chk/pulled/clips12.csv` holds cluster paths with an account name and must not be published as it is.

## Not checked

- Any run on a GPU: a training step with M0, M0 scores with the fp16 encoder, peak memory, run time.
- The cluster itself. Not checked there: the time-stamp records of 16:51:03Z and 01:21:11Z, the smallest standard deviation 0.034 in the control logs, and that the 100 Base clips of the two folders are identical files. For the last point a local copy of the 07:39Z record gives both folders the same hash of the feature file, which supports it.
- The full test suite (not repeated, as agreed), and the bundle, the plan and the deployment script (reviewed separately).
- The analysis script on a real E2b folder, and the statistics of the predictions.
- A hanging server was read in the code, not run.
