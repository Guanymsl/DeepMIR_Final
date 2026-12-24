DISPOSITION: ADOPT
CHECKS: math=PASS code=PASS literature=PASS dataset=PASS safety=PASS resume=PASS
MANIFEST: 76ac3d98e34d13e1d913b21dcc173b199f5e0c80d9f90d399cf2e70e98ec785f (1082 files)
REVIEWER: Claude-independent
AUTHOR: Claude
AUTHORIZATION: 2026-12-18 APPROVE WITH AMENDMENTS — Expr4 Phase 2

# Independent review, wave 33d (G1b: branching audit of untrained ACE-Step 1.5 Base, one item)

**Result: ADOPT.** No must-fix and no should-fix finding. The main open point: the G1b code has not yet run with the real network on a GPU. Its first GPU step is check S1, and a failure there ends the item before any clip is made.

The reviewer is a separate Claude agent that wrote no part of this wave. A different Claude agent reviewed the code at commit `94355c6` (`REVIEW_CODE_33d.md`, PASS, sha256 `d7e59c939c44f02541b7c5b4b7f751017d7696d9c6fd85f0fc980c9996c4b9c3`). This review covers the two later commits, the bundle, the plan, the deployment, memory and resume.

**About the AUTHORIZATION line.** It is a fixed text that the deploy script requires. It names the Phase 2 approval, not this wave.
The approval of this wave is recorded in section 38 of the research handoff: approved by the project owner on 2026-12-24, for untrained 1.5 Base only, inference only, 960 clips, no test100, no further seeds or models.
I read that record, not the owner's own message. The bundle stays inside the recorded scope.

## What each value rests on

| Check | Value | Basis |
|---|---|---|
| math | PASS | Taken over from `REVIEW_CODE_33d.md` for `94355c6`: sampler step, noising, start indices. `g1b.py` is unchanged since then. I read the one corrected sentence on time rounding and found it right. The closed-form tests S2 and S3 passed when I ran them from the bundle. |
| code | PASS | Taken over from `REVIEW_CODE_33d.md` for `94355c6`. My own part: the full difference to `546b247`, the full text of `g1b.py` against section 3 and the appendix of `G1B_PREREG.md`, and all 12 tests of `test_w33_g1b.py` from a copy of the bundle (12 passed, CPU). |
| literature | PASS | The wave cites no paper: a text search of the new files and a reading of section 9 of the preregistration found none. There is nothing to compare with a source. |
| dataset | PASS | The item uses the first 48 prompts of the development set and four new seeds per prompt. The code stops if a seed is already in the reference pool. No test100. The data lock is pinned and checked by the deploy script. |
| safety | PASS | Scripts byte-identical to wave 33b. Own dry run on a fake home folder: two deployments with rollback, four refusals. Limits, retries and measured peaks of similar items checked, see below. |
| resume | PASS | The controller starts an item only once. A second attempt needs a new reviewed item. Reading and tests show that it keeps only clips made by the same `g1b.py` with the same inputs, and stops otherwise. |

## What I checked

- **Difference `94355c6` to `546b247`.** Eight files: the corrected sentence, one new test, three sha256 values in the item file, and the five stamped files. The sha256 values agree in the commit, the item file, `SHA256SUMS` and the candidate document.
- **Manifest.** Recomputed: the value in the header, 1082 rows, no wrong hash, no missing or extra file, no links.
  All files equal commit `546b247` except `launch.py`, which is the pinned launcher (`1bda8aebaad62f2493589f2dc60c6e4a8400c5227cd66f42ff731a6b04774815`).
  No `gated_train.py`, weights, audio or bytecode. 71 files of the commit are left out; all are results or figures.
- **Against the bundle of wave 33b.** 8 files added, 3 changed, none removed. The changes in `run_ext.py` are the two lines that register the new item type.
- **Item file.** 48 prompts, 4 trunks, start levels 0.8 / 0.6 / 0.4, stochastic completions only at 0.6 for 2 trunks: 192 + 576 + 192 = 960 clips.
  Network calls: 192 x 50 + 192 x (40 + 30 + 20) + 192 x 60 = 38,400.
- **Plan.** The base plan equals the snapshot of the live controller. 731 items become 732; the old ones are identical and in the same order.
  The new item has lane 1 and priority 992. The largest priority number of an open item is 963, so every open item that is ready on the same lane goes first. No item depends on the new one. The controller code does not change.
- **Dry run.** With the header of this file and the live snapshot, on a fake home folder:
  deployment, refusal of a second deployment, gate walk (20 checks) and rollback pass, with the queue as in the snapshot and with an empty queue.
  Refused with nothing changed: a changed live plan, an existing record of the item, `HOLD` already set, a wrong hash of this report.
- **Interrupted deployment (read, not tried).** A failure before the swap changes nothing. A failure after it leaves `HOLD` set, so nothing starts, and the script names the rollback. A hard kill also leaves `HOLD` set.
- **Memory.** The item gets the usual limits: stop at 16 GiB of RAM, at 85 % of the card, or below 6 GiB free on the node. This is a watchdog that polls, not a hard limit.
  Finished items with the same model on the same launcher peaked at 8.73 GiB of RAM and 61 % of the card. G1b loads fewer scorers than those items, works on one clip at a time, and keeps only small latents in memory.
  So 16 GB is an honest request, but the peak of G1b itself is not measured.
- **Retries.** A failed clip is tried at most two more times, then the item ends. Neither the launcher nor the controller restarts it. One GPU job at a time on the card.
- **Candidate document.** I compared its hashes, peaks, delays and scope with the files and logs and found no wrong statement.

Pinned files: spec `14eb246501be6e8abc14e07a36196c907fbcae5c0c26f49c4b8fb3b43541e541`, expected plan `3db4b6f80b884abbff08428ae0825277921967c1eb133ae34681129437cd3c8d`, base plan `403117410b43e95c9f9ef42954410de9050c72945f7c5b75813d3d3651880b96`, new plan `af7708ef1530d08fd9474100f6b0c299e4dfce0eca6e548116df3a8014830243`, `g1b.py` `c5ab0c6ed918fb7b30ca529a3ed491200d1f55b29f5f30bbb2a668906e7ed8e7`, item file `eba57ad38d7d2573c6f7f98cb0f6232a59f61c0d549a617be727e9603ba53e94`.

## Notes (none blocks the deployment)

1. **Read the results only if the item is PASS.** `g1b_per_clip.csv` can exist although the item failed (`g1b.py:516-524`). One sentence in the appendix of `G1B_PREREG.md` (line 496) is slightly too strong on this point.
   The next one asks for state PASS, and the rules promise a wrapper that refuses anything else. I have not seen that wrapper.
2. **A score that is not finite fails with an unclear message** (`g1b.py:524`). The result is still FAIL, and a new test covers it.
3. **The code identity of a clip covers `g1b.py` only** (`g1b.py:227`). If a second attempt is ever needed, use a bundle in which the generator and policy code are unchanged, or an empty output folder.
4. **`X06_bonpool` is needed but not listed under `after`.** It is recorded as PASS, and the item stops before any clip if the pool does not fit.
5. **Rollback closes quickly.** Lane 1 had no other item ready in the snapshot, so the item can start soon after the deployment. From then on the rollback script refuses; use `HOLD` to stop further items.

## Not checked

- The live cluster. I used the snapshot of 2026-12-24T17:00Z; the deploy script checks the live state again.
- G1b on a GPU: S1 with the real network, real memory and run time.
- The statistics of the stamped rules, which others reviewed, and the time stamp itself on the cluster.
- The other tests of the project. I ran only `test_w33_g1b.py`.
