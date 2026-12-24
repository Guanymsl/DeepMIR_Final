BUNDLE REVIEW: PASS, manifest `fbdbfa0ef1f1c167490a7e3d00c752c6e66f62726887f11b172bb4b9e656c3c6` (computed by the reviewer), 1074 files

Object: bundle `expr4_w33b_v1`, spec `p25_spec_33b.json` (sha256 `e6aeac5655aa34f4ff8a3db185d21f204f7ddc93c32b08644f92df8f01efbd45`), commit `2f77217129e874645e5c46f50459227bca3dc56f`, live plan `08f8fe9e4946b52a860dbef120e8ce856644feb23048625f192c932d06e30541`.
The reviewer did not build it. Date: 2026-12-24.

**What the PASS covers:** the bundle, the plan change and the deployment. It does not cover the training code. `REVIEW_CODE_33b.md` did not exist when this was written, so the deployment should wait for that verdict.
This file is not the review file the deploy script asks for (note N3).

## Findings

No must-fix finding.

### Should-fix (texts only; no change to the bundle, the spec or the plan)

**S1. The candidate understates how long an existing item can wait.** Section 4 says "an existing item can wait for one 33b job that has already started". It can wait for two.
The controller keeps up to two jobs per lane in the queue, so both lane-1 trainings are submitted at the same tick. Slurm then runs them before anything that becomes ready later, whatever its priority number.
Example from the candidate's own simulator, deployment on 25 Dec 04:33: `W33_E2B_M0_s42` 04:34 to 05:15, `W33_E2B_M0_s43` 05:15 to 05:56, then `SFT_STATS_R2`, which would have started at 04:44.
The candidate tried one deployment time every 20 minutes. With one every 10 minutes the largest delays are a little higher:

| Durations | Candidate | Reviewer | Item |
|---|---|---|---|
| x1 | 72 min | 78 min | `MATRIX_v1p3` |
| x1.5 | 114 min | 117 min | `MATRIX_v1p3` |

If both trainings ran to their 120-minute limit, the delay could reach about 240 minutes.
Concrete failure: someone who plans a deadline with "one job", about 41 minutes, can be wrong by more than half an hour. No item is lost.

**S2. Section 6 of the candidate is out of date.** It says that no real audio was scored with M0 and that no comparison exists. A comparison was made after the build (`logs/m0_score_check.txt`), and `tests_33b.md` already reports it.
The reviewer recomputed it from the stored tables: 12 clips, largest difference 0.0 for M0 and 0.0 for M3.
By the rules written before the run, the check as a whole is a FAIL. Rule c asked for a gap of more than 0.01 between the two heads on every clip, and the smallest gap is 0.0084. The candidate should report both parts.
Concrete failure: a reader of the candidate alone misses a check that failed by its own rules, and also misses the good agreement.

### Notes

- **N1. The time for a rollback is short.** The rollback refuses as soon as one new item has a record, a ticket or an output. The trainings are ready at once, so this happens at the first controller tick after the deployment, within about 10 minutes. Section 8 of the candidate does not say so.
- **N2. HOLD can stay set after a rollback.** It stays on purpose after a successful rollback. It also stays when the rollback refuses at its second check (tested: queue query fails there, or the backup plan is damaged). The controller then starts nothing until someone removes HOLD. Section 8 does not say so.
- **N3. The deployment needs a separate review file,** `phase24_candidate/INDEPENDENT_REVIEW_P33b.md`, in the fixed ADOPT format. A file that starts with `BUNDLE REVIEW: PASS` is refused (tested). The format contains `code=PASS`, which only the code review can support. Its AUTHORIZATION line is a fixed text about Phase 2 and says nothing about this wave.
- **N4. The head file is not pinned in the plan.** The training code checks the sha of `M0_best.pt` itself. If the file were missing or different, all three trainings would FAIL, the evaluations would stop themselves, and the six item names would be used up. The risk is small: the score check loaded this file on the cluster with the same sha.
- **N5. The simulation leaves things out.** Every simulated job passes; other people's jobs on lanes 1 and 2, failures and REVIEW endings are not modelled. It also skips 17 old open items from before Expr4. All 17 are closed by their gates and have smaller priority numbers, so skipping them is harmless today.
- **N6. Margins.** The smallest one is the s44 training on lane 2: its control peaked at 8.36 GiB with a limit of 12. The peak with M0 was not measured, and the candidate says so.
- **N7. Two files change with two renames.** `plan.json` and `SHA256SUMS` are each replaced atomically, one directly after the other, but not as a pair. A job that starts in between (about 1 ms) can end in REVIEW. The script documents this.
- **N8. Not for publication as they are:** `m0chk/`, the spec and the expected plan in `phase24_candidate/` hold an account name, private paths and in part a host name. `publish/p25_spec_33b.json` is the cleaned spec and differs only in the root folder (`<SHARED>/expr4`). The candidate, `tests_33b.md` and `logs/m0_score_check.txt` hold no such names.

## 1. Bundle

- Manifest recomputed with the reviewer's own script, first and again just before this report: 1074 files, equal to the `SHA256SUMS` in the bundle. No links.
- 1073 files equal the git objects of commit 2f77217. The remaining file, `launch.py`, is not in the commit; it equals the pinned launcher bundle (sha256 `1bda8aebaad62f2493589f2dc60c6e4a8400c5227cd66f42ff731a6b04774815`).
- 71 files under `expr4/` in the commit are not in the bundle. All are results or figures, none is code. The last deployed wave left out the same kinds of files.
- No bytecode, archive, weights or audio. No `gated_train.py`, and no file mentions it. No other E1 material. The file exists only as an untracked file in the worktree.
- No password, token or key found.
- `built_33b.tar` holds 1079 files, all equal to the folder. All hashes in section 3 of the candidate are correct.

## 2. Plan before and after

- 725 to 731 items. The 725 existing items are byte-identical and in the same order; the six new ones form one block. The global settings are equal.
- Live plan sha `08f8fe9e...` as stated. New plan sha `403117410b43e95c9f9ef42954410de9050c72945f7c5b75813d3d3651880b96`.

| New item | Lane | Priority | Limit (min) | RAM (GB) / CPUs | Needs PASS of | Needs the end of |
|---|---|---|---|---|---|---|
| `W33_E2B_M0_s42` | 1 | 986 | 120 | 40 / 6 | `XS_smoke_train`, `X00_devset` | none |
| `W33_EV_E2B_M0_s42` | 1 | 987 | 90 | 16 / 8 | `X00_devset` | its training |
| `W33_E2B_M0_s43` | 1 | 988 | 120 | 40 / 6 | `XS_smoke_train`, `X00_devset` | none |
| `W33_EV_E2B_M0_s43` | 1 | 989 | 90 | 16 / 8 | `X00_devset` | its training |
| `W33_E2B_M0_s44` | 2 | 990 | 120 | 12 / 6 | `XS_smoke_train`, `X00_devset`, `W30I_WS3_SMOKE` | none |
| `W33_EV_E2B_M0_s44` | 2 | 991 | 90 | 16 / 8 | `X00_devset`, `W30I_WS3_SMOKE` | its training |

Command of each: `python ext/run_ext.py --exp <item> --root <SHARED>/expr4`. Retries: none. Accepted result: state PASS.
Compared with their controls, the items differ only in name, status path, priority and the old lists of what to wait for.

## 3. Scope

Lanes 1 and 2 only; nothing on lane 0 or lane 3. D100 only, no test100, no new Base, no E1. Each job asks for one GPU, and each node has one card, so one GPU job runs per card. This agrees with section 8 of the preregistration.

## 4. Resources and failures

| Control of | RAM peak (GiB) | Request (GB) | Card peak | Lowest free RAM on the node (GiB) |
|---|---|---|---|---|
| training s42 | 7.77 | 40 | 63.8 % | 55.4 |
| training s43 | 6.09 | 40 | 63.9 % | 55.0 |
| training s44 | 8.36 | 12 | 63.9 % | 24.1 |
| evaluation s42 | 6.88 | 16 | 60.8 % | 54.6 |
| evaluation s43 | 5.75 | 16 | 60.7 % | 55.4 |
| evaluation s44 | 5.76 | 16 | 60.8 % | 24.3 |

The peaks come from a readout the builder took from the cluster.

- **Margins:** yes. The watchdog stops a job at its RAM request, at 85 % of the card, or when the node has less than 6 GiB free.
- **Honest requests:** yes, all are above the measured peaks. The 40 GB on lane 1 is five to seven times the peak. It is the same as for the controls. Slurm counts 55,000 MB on that node, so about 14 GB stay bookable for others while a training runs.
- **Endless retry:** none. The controller never submits an item twice, and the launcher starts the program once.
- **A training fails:** its evaluation job is still released, but stops before any work. The reviewer ran the real evaluation command for s42 and s44 with the training missing, FAIL, or only a plumbing run: exit 1 after 2 to 5 s, state FAIL, no audio written. If a training ends in REVIEW or MISSING, its evaluation stays closed.
- **Another person's job on lane 2:** Slurm queues our job behind it. If both share the node, our watchdog counts the whole card and the free RAM of the node, so our job can stop with FAIL. It signals only its own processes.

## 5. Order

- No existing item is lost, and none depends on a new item. All open existing items have a smaller priority number (largest 963).
- Items on lanes 1 and 2 can be delayed, see S1. No open item on lane 0 needs an open item of lane 1 or 2, so lane 0 is not affected.
- The total limit of 8 active jobs never binds, because four lanes with two jobs each give at most 8.
- Assumptions of the simulation: N5.

## 6. Deployment and rollback

Both scripts were read in full. They and `p24.py` are identical to those of the last deployed wave. The reviewer ran them against a fake home folder, with the cluster commands replaced by stand-ins.

- **Refused, 21 cases, nothing changed:** wrong plan sha (two ways), changed controller code, review missing, wrong first line, REJECT, one check FAIL, other manifest in the review, reviewer not independent, wrong sha of the review, review edited afterwards, HOLD, DONE, controller not enabled, a changed or an extra bundle file, edited expected plan, failed queue query, existing output folder, existing ticket, and the controller lock held (it gave up after 125 s). None of them left a new HOLD behind.
- **Normal deployment:** succeeded. The plan has the expected sha and the installed bundle verifies.
- **Second deployment:** refused, nothing changed.
- **Rollback directly afterwards:** all original files are byte-equal again. The bundle and the reviews are moved aside, not deleted.
- **Rollback refused, plan unchanged:** a new item has a record, a ticket or an output; a later wave changed the plan; the queue query fails; the backup plan is damaged; a second rollback.
- **Atomic:** yes for each file, not for the pair (N7).

## 7. Texts

Two statements are not true, or no longer true: S1 and S2. N1 and N2 are omissions. The other numbers that were compared with the logs agree: gate walk 33, stop cases 13, failed trainings 27, head tests 36, broken copies 3 of 3, suite 49 files.

## Not checked

- The training code (other reviewer).
- Any GPU step, RAM, card memory or time with M0.
- The cluster as it is now. Everything rests on the snapshot of 2026-12-24T07:41:48Z.
- The builder's test suites were compared with their logs, not run again. The score check was recomputed from its stored tables, not scored again.
- The waiter and the start script were read, not run. A crash between the two renames was read in the code, not tested.
- How a rerun by hand after an infrastructure failure would be added.
