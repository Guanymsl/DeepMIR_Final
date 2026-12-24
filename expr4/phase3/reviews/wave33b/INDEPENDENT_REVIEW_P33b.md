DISPOSITION: ADOPT
CHECKS: math=PASS code=PASS literature=PASS dataset=PASS safety=PASS resume=PASS
MANIFEST: fbdbfa0ef1f1c167490a7e3d00c752c6e66f62726887f11b172bb4b9e656c3c6 (1074 files)
REVIEWER: Claude-independent
AUTHOR: Claude
AUTHORIZATION: 2026-12-18 APPROVE WITH AMENDMENTS — Expr4 Phase 2

# Independent review, wave 33b (E2b: control recipe with reward head M0, seeds 42, 43, 44)

**Result: ADOPT.** I found nothing that speaks against the deployment. The main open risk: no training step with M0 has run on a GPU yet.

Two reviewers, both separate Claude agents that did not write the code:
- **A** is the author of this file. A reviewed the code (`REVIEW_CODE_33b.md`, PASS, sha256 `b8d1bd532f64f1f00d33fe0073fa315e352ca53ec993b853a7da0aab1121b1fd`) and made the spot checks below.
- **B** reviewed bundle, plan, scope, resources, deployment and rollback (`BUNDLE_REVIEW_33b.md`, PASS, sha256 `b6ad9d2e0587af1cb8124da2ca0c2a728a4f9b0731df96ac49ca1b31d34d679f`).

**About the AUTHORIZATION line.** It is a fixed text that the deploy script requires. It names the Phase 2 approval, not this wave.
The approval of this wave was given separately. Section 32 of the research handoff records it: project owner, 2026-12-23, about 15:11Z, E2b with head M0 and seeds 42, 43, 44.
A read that record, not the owner's own message. The bundle stays inside the recorded scope.

## What each value rests on

| Check | Value | Who | Basis |
|---|---|---|---|
| math | PASS | A | The trainer uses a score only through A = (R - mean) / (std + 1e-4) of the four clips of a prompt. Own calculation: the size of A stays below sqrt(3), so the clip at 5 never acts. The constant 1e-4 changes A by 0.02 % at a typical spread, 0.29 % at 0.034, and 0.43 % at the smaller spread expected for M0. |
| code | PASS | A | Full review of the 24 changed files at `2f77217`. All 24 are byte-identical in the bundle. The head is the only difference from the control of the same seed. |
| literature | PASS | A | The wave cites no paper: none in the added lines, none in section 8 of the preregistration. Its statements about the team's own reward model were compared with `study/final_configuration.json`: both weight hashes, M0 chosen at update 210, M3 at update 300, criterion `robustness_aware`. All agree. |
| dataset | PASS | A, B | Prompts, order, seeds and data equal the controls. Evaluation: r200 on the 100 prompts of D100, take 0. No test100. The two Base evaluations, `W29_EV_BASE` and `W32_EV_BASE_ws3`, are recorded as PASS. |
| safety | PASS | B, A | B ran the deploy and rollback scripts on a fake home folder: 21 refusals, one deployment, rollbacks. A read the deploy script in full and found all scripts byte-identical to those of wave 33a2. Lanes 1 and 2 only, no change of controller code, no retries. |
| resume | PASS | A, B | Own CPU test with the head setting, described below. B: the controller submits an item only once, and an evaluation stops itself if its training is missing or FAIL. |

## Spot checks by A

- **Manifest.** Recomputed: the value in the header, 1074 rows = 1074 files, no wrong hash, no links.
  1073 files equal commit `2f77217`. The other one is `launch.py`, the pinned launcher (`1bda8aebaad62f2493589f2dc60c6e4a8400c5227cd66f42ff731a6b04774815`).
- **Not in the bundle:** `gated_train.py` and any other E1 material, weights, audio, bytecode. 71 files of the commit are left out; all are results or figures.
- **Plan.** Base plan `08f8fe9e4946b52a860dbef120e8ce856644feb23048625f192c932d06e30541`, new plan `403117410b43e95c9f9ef42954410de9050c72945f7c5b75813d3d3651880b96`.
  725 items become 731. The old ones are identical and in the same order. Base plan plus the six expected items, put together by A, gives the same new hash.
- **Items.** Lane 1: `W33_E2B_M0_s42`, `W33_EV_E2B_M0_s42`, `W33_E2B_M0_s43`, `W33_EV_E2B_M0_s43` (priorities 986 to 989).
  Lane 2: `W33_E2B_M0_s44`, `W33_EV_E2B_M0_s44` (990, 991). No E1 and no test100 in any item.
- **Order.** Every Expr4 item without a record has a smaller priority number (largest 963), so the old items go first. All items the new ones wait for outside this wave are recorded as PASS.
- **Resume with the head.** The tests of the bundle do not cover this, so A wrote one and ran it in a temporary copy: small CPU model, stand-in scores, 3 rounds.
  A run stopped after round 2 and continued gives the same log, LoRA weights and validation rows as a run without a stop.
  Continuing the same folder without the head is refused (other config fingerprint). A head with another hash is refused. A second call on the finished run trains nothing.

Pinned files: spec `e6aeac5655aa34f4ff8a3db185d21f204f7ddc93c32b08644f92df8f01efbd45`, expected plan `6b619916af3122efc638690110ec44d4eb882183267038751977b2500523b8b5`.
If one byte of the bundle changes, this review is void.

## Findings

**Blocking:** none.

**Open, tests only. The coordinator will fix them on the branch after the deployment. The runs do not depend on them.**
- **F1.** `expr4/tests/test_reward_head.py:287-291` calls `TV.prepare`, which does not exist (the function is `TV.plan`). The assertion that a run on M3 weights is not accepted therefore never runs. The code itself (`expr4/ext/train_variant.py:1461`) is right: with the call corrected, the test passes, and it fails on a broken copy.
- **F2.** No test notices if the call `RH.check_reward_object` (`expr4/ext/train_variant.py:798`) is removed. For these runs it is a second line of defence, because the run builds the head itself.

**Corrected since the bundle review. A read the new text of `CANDIDATE_33b.md`** (sha256 `8233e0a15a7531dd32919e665f830aa5fea1f35d90148e3b73139e0517e3b51d`).
- **S1.** The candidate understated the delay. An existing item on these lanes can wait for two jobs of this wave, not one.
- **S2.** The candidate said that no real audio had been scored with M0. A check was made after the build. By its own rule it is a FAIL: the smallest gap between M0 and M3 scores is 0.0084, and 0.01 was required.
  The deviation from the expected scores is 0.0 for both heads. The FAIL is about how well the check can tell the heads apart, not about a wrong score.

**To know when deploying**
- **N1.** A rollback works only until the first new item has a record, a ticket or an output. That is about 10 minutes.
- **N2.** HOLD stays set after a successful rollback, and also when the rollback refuses at its second check. The controller then starts nothing until someone removes HOLD.

## Not checked

- Any GPU step with M0: training, scores in half precision, peak memory, run time. The requests rest on the measured controls.
- The cluster as it is now. State and base plan come from the snapshot of 2026-12-24T07:41:48Z. The deploy script compares the plan again.
- The resume on the real model. The test above used a small stand-in on a CPU.
- The full test suite was not repeated. It ran on `8b4ecbf`, with one old, known failure (`test_ext_infer.py::test_handlers_cover_contract`). `2f77217` differs from it only in the text of the preregistration.
- The time-stamp records of the predictions and the analysis script, the smallest spread of 0.034, and whether the Base clips of the two Base folders are identical.
- The analysis script on a real E2b folder.
- A scoring server that hangs, the waiter and the start script: read, not run. How a rerun by hand would be added was not examined.
- A did not run the deploy and rollback scripts; B did, with stand-ins for the cluster commands.
