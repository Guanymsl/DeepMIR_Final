9 findings (0 blockers, 2 should fix, 7 notes)

Independent code review of arm RPC (wave 33e). Branch codex/w33-mechanism, HEAD 546b247 plus uncommitted changes. Paths are relative to the `expr4` folder unless noted.
No finding changes what is trained, scored or evaluated. Findings 1 and 2 concern the text and the missing `phase3/docs/e3` folder and should be closed before the commit.

## sha256 of the reviewed files

The first 7 agree with `logs/code_for_review.sha` (checked at the start and again at the end). That list does not contain the 24 item files; their hashes are added here.

```
1cc6a3dff654a72d8bd4f4f7e27f6f26927308573fc581406c6b506e82bf8f0c  ext/p3e_pc.py
456005ff17144ff4022b2efc265f18d98fac0834afa88ad0a56581b07a8e218c  ext/p3e_pc_make_yaml.py
b8f0f79b73aca4d972d7876101ec406cd1ccda0b61e9f094a1066a2c20dfcaef  ext/run_ext.py
cfc7772c15de5c3cb89b88c0f289246b295062e1db7139580a78c2d38080a376  tests/test_p3e_pc.py
4f2df963818f2d1e89cf76b7df4edf0b32472e6079176475ff813dc8cb75e8b9  tests/test_p3_evd.py
f12a9f13d3510ba40923feee740c15c4763dbb0b41f8e275289dd35c05ee5252  tests/test_phase3_ext.py
51e83b84d74caf4e71a6e83deaef23ffda857aa7ed6e568fd0b9472177c031b0  phase3/docs/W33_MECHANISM_PREREG.md
bc860cc5bbf8f2a6a0a04c6155d2cd9d0a71715fa1d16c43accaad735c1aa567  ext/experiments/P3E_CK_RPC_s42_S4.yaml
b296096bd65648e7ed679bcdb6c7d1b8918abf0bcdf4cbc51714272149a2a5fe  ext/experiments/P3E_CK_RPC_s42_S5.yaml
59970b69d437cb5ad97739a1bf7d4c0fd28cceb3569da498d2e4e2de8054451b  ext/experiments/P3E_CK_RPC_s43_S4.yaml
a55333fce305058a25cfcd58b4c6a58c39fa29768760d6ae4f870f03dfdfd59d  ext/experiments/P3E_CK_RPC_s43_S5.yaml
f51048a28e798707720544a23e0a753f3728a52fc5a1f8a93c5844b8cd935f18  ext/experiments/P3E_CK_RPC_s44_S4.yaml
f0bde896cf09e3d71cc2c996cc7c8ece0499ef203488649610dc99b2bbc7b9a8  ext/experiments/P3E_CK_RPC_s44_S5.yaml
abf3defc0022977bb2432b96085bff0cc25fc163974502039243be3234849227  ext/experiments/P3E_FORK_RPC_s42.yaml
febd78ebb1dad4ed00c419c04527a1c8cef255c6f4b41d0a74435f294f3f8c9b  ext/experiments/P3E_FORK_RPC_s43.yaml
d45dec60b1641c81fce01ddeb8c4837974014409827c347f5d7c1b2abcc91be1  ext/experiments/P3E_FORK_RPC_s44.yaml
0c97471b9775c81250653edb8555e60aef092fd3afb54b8b9974dcb0415ffa64  ext/experiments/P3E_RPC_s42_S1.yaml
97c0c5b69f9990ea2628e468d05cfe6bed814efc5c7175619b0810938198b772  ext/experiments/P3E_RPC_s42_S2.yaml
084e7ae445c2e62e8242721d9e5d38f8ec86161bd568002cd03fde11bb64c1a9  ext/experiments/P3E_RPC_s42_S3.yaml
b7c62e2682a0fd2fe854d5ba2a6e45ad6858c2a4a58ee1555474638618e16e4f  ext/experiments/P3E_RPC_s42_S4.yaml
46a58da268888f90eafa7d74f4ae597e95a6096f97841d7c5f6cbe6d1c448a4c  ext/experiments/P3E_RPC_s42_S5.yaml
aa51b0496359b9af4817d5a01cbc3d863adf0fcf307c6c9345d73f2e66e02f21  ext/experiments/P3E_RPC_s43_S1.yaml
1fa9d5401861bdfe992ead2f7af0a88e68c909e1539ef0e118061b84dc9899b8  ext/experiments/P3E_RPC_s43_S2.yaml
616ec6e0a3d16fe26b48104fad91dff44cb9dd3d4e9ed7b189df7f96f383388b  ext/experiments/P3E_RPC_s43_S3.yaml
36b1e6eeb23e8cd0510173e44cc7e3d51ea2e4553bf9e0a30e576ebb30e109fc  ext/experiments/P3E_RPC_s43_S4.yaml
b66847921daa541a3f68d8b0d7a3592b011cb0aa3c96f0f40f463e725a9e5931  ext/experiments/P3E_RPC_s43_S5.yaml
049fed902bcb5262945bc5a6199b58e11dedeec356c1d4cc8b53ec549d2728b6  ext/experiments/P3E_RPC_s44_S1.yaml
70c3ae871295f90f3e9f8246fac50878e6d9ee78c92cce58b653a053d1502b6d  ext/experiments/P3E_RPC_s44_S2.yaml
35f10c5f40ce186d2bd8fc3af35ed0bf85adefbe020ae557ff4c2b509ad5e3d2  ext/experiments/P3E_RPC_s44_S3.yaml
70b4b5a82c6acc96112c3533b1d061b3506c8eda26211b0388c7d1fa19c8005d  ext/experiments/P3E_RPC_s44_S4.yaml
5e5ad6998cb2128522eccb08e90f49aface107a5bcd4e9fe62872b09d1af13c2  ext/experiments/P3E_RPC_s44_S5.yaml
```

## Findings

1. **should fix** - `phase3/docs/W33_MECHANISM_PREREG.md:331-332`, `ext/p3e_pc.py:2`: `phase3/docs/e3/` (E3_PREREG.md, analysis files, SHA256SUMS) does not exist in the repo.
   Failure: a commit of the present state has a preregistration that points to rules that are not there. The candidate builder fails when the folder is missing, so it cannot slip into a deployed bundle unseen.
2. **should fix** - `phase3/docs/W33_MECHANISM_PREREG.md:387`: "100 updates in the item chain with the fork equal an uninterrupted run" is not what was tested.
   `tests/test_p3e_pc.py:218-235` uses scaled-down stages (fork at update 6, S4 to update 8) and compares `round_008`: 8 updates, and S5 is not part of the comparison. Correct the number and say that S5 is not covered.
3. **note** (test gap) - `tests/test_p3e_pc.py:199-200`: the comment says "the diagnostic batch uses the same reward", but the assertion only checks that `gd_norm_nft` is not empty.
   Two mutations of `_make_gdiag_batch` (sign flipped; reward of R3) pass all 9 tests. The code is right (`ext/p3e_pc.py:103-105`). The gradient diagnostic is only logged, so training could not be affected.
4. **note** - `phase3/docs/W33_MECHANISM_PREREG.md:345`: PC is the third output of the scorer (order CE, CU, PC, PQ; `ext/p3_reward.py:32`, `:121`), not the fourth. The code takes the right column.
5. **note** - `phase3/docs/W33_MECHANISM_PREREG.md:389`: "9.3 GB of system memory" does not agree with the launcher records in `logs/peaks_raw_33e.json`: largest value 8.351 GiB = 8.97 GB (P3E_R3_s43_S1).
   The candidate generator says 9.3 GB comes from the runner's own STATUS.json, which is not available here. Name the source. Harmless at a limit of 48 GB. The 15.4 GB of the card is confirmed (14720 MiB).
6. **note** - `phase3/docs/W33_MECHANISM_PREREG.md:362`: only the plateau gate is named as left out. The R3 chain also had the entry gate `P3E_GATE_ENT_s*` (S4, and both checkpoint evaluations) and smoke items as dependencies; RPC has neither.
   No effect on RPC (that gate judges R0-R2 and was open), but it is a difference of the items and belongs in 10.2 or 10.4.
7. **note** - `phase3/docs/W33_MECHANISM_PREREG.md:378-382`: the launcher differences are incomplete. The new launcher also stops an item at 85 % of the card, at less than 6 GiB of free node memory, on a STOP_REQUEST file, and counts swapped memory.
   Scenario: another user fills the node, an RPC item ends FAIL where a control would have gone on. The repeat rule of 10.3 covers it; the text should name it.
8. **note** - `ext/p3e_pc.py:170-174` with `ext/p3e.py:523`, `:576-578`, `:658`: the message says "unchanged code", but the inherited default still tolerates a changed `ext/p3e.py` between S3 and the fork.
   Only possible if the bundle is replaced between S3 and the fork. The chain test asserts an empty code difference; for the deployed run, check `code_diff` in the fork record.
9. **note** - `ext/p3e_pc.py:145-158`: `check_item` does not refuse the keys `run_name` / `source_run`, so a hand-written item could redirect a run folder. None of the 24 items has them.

## Per item

1. **Same as R3 except the reward: PASS.** The reward enters training only in `_batch_rewards` and `_make_gdiag_batch`; both run inside `_reward_scope`. Everything else is inherited.
   - The seed calls (training, diagnostic batch, validation) contain no arm name. The arm string is only in labels, folder names and the fingerprint field `ext.p3.arm`. The chain test confirms the same initial LoRA, prompts, seeds and first clips as R3.
   - M3, CE and PQ cannot influence the update. As in R3, a non-finite value of any of them stops the run; a non-finite PC does too (new, documented). The M3 invariance check can stop only arm R0. The other stop rules do not use the reward value differently.
   - In the generated plan of the rehearsal, environment and command line equal those of R3 except for item id, project folder, status path, dependencies, lane and priority.
2. **Scope mechanism: PASS.** All patched names (`p3_math.arm_reward`, `p3_train.LIST_KEYS`, `p3_train.resolve_train`, and four names in `p3e`) are looked up as module attributes at call time; no `from ... import` copies exist. Both context managers restore in `finally`; removing it is caught by two tests. R0-R3 item types never enter the scope.
3. **Sign and scale: PASS.** `zscore = (x - mean) / max(std, 1e-6)`, and the advantage and the NFT weight increase with the reward. ddof is 0, as in the calibration writer (`ext/p3_calib.py:122-130`), which stores PC per clip. Statistics are recomputed from the file and compared with the constants (tolerance 1e-9) when the file has the pinned sha256; items with another sha256 are refused outside mock runs.
4. **Items: PASS** (with finding 6). All 24 have an R3 counterpart. Differences: id, type, arm, question, `calibration_sha256` (R3 has none), gate, lane, priority, dependencies. Minutes, memory and CPUs are equal. Lane 0, priorities 1000-1027; the largest existing one on lane 0 is 963. If S5 stops, neither checkpoint evaluation runs, as the table in 10.2 says.
5. **Bundle comparison: PASS** (with finding 7). The 12 named files are byte-identical (`cmp`); so are `configs/`, `algorithms/`, `temporal_nft/` and `research/`. The changes in `run_ext.py`, `p3_eval.py`, `gen.py`, `train_variant.py` and `p3_calib.py` do not reach a P3E training, fork or checkpoint evaluation. Also changed but not named in 10.4, and not used by P3E items: `ext/phase2_quality_gate.py` and files of `ext/report_pipeline/code/`.
6. **Tests: PASS** (with finding 3). The three files: 42 passed in 646 s. The two edits of old tests are harmless: they exclude names containing `_RPC_`, and exactly the 24 new items match.
7. **Text against code: PASS except findings 1, 2, 4, 5, 6, 7.** Constants, stages, stop rules, seeds and checkpoints agree with the code. The times agree with the 24 R3 records (S1 5 min, S2 16-17, S3 19-20, fork 0.2, S4 34, S5 66-74, evaluations 8 and 5; 2.6-2.7 h per seed).

## Mutations (in a copy; `tests/test_p3e_pc.py`, 9 tests)

| Mutation | Result | Caught by |
|---|---|---|
| none (baseline) | 9 passed | - |
| reward sign flipped | 2 failed | test_reward_is_z_of_pc_only, test_chain_trains_on_pc_forks_extends_and_evaluates |
| `pc_reward` returns R3's reward z_AB | 2 failed | test_reward_is_z_of_pc_only, the chain test |
| z_AB used inside `_reward_scope`, `pc_reward` untouched | 1 failed | the chain test (compares the logged reward with z(PC), 16 of 16 values differ) |
| std with ddof 1 | 4 failed | test_calibration_statistics_and_pins, the chain test, test_extended_run_..., test_code_record_... |
| CE column instead of PC | 2 failed | test_reward_is_z_of_pc_only, the chain test |
| no restore on exceptions in `_reward_scope` | 2 failed | test_scope_adds_one_arm_and_restores_everything, the chain test |
| time limit changed in P3E_RPC_s43_S5.yaml | 1 failed | test_items_match_the_generator_and_the_r3_items |
| sign flipped in the diagnostic batch only | **9 passed** | nothing (finding 3) |
| reward of R3 in the diagnostic batch only | **9 passed** | nothing (finding 3) |

A first version of the R3 mutation called `p3_math.arm_reward("R3")`, which refuses that name, so it only crashed. It is not counted; the two rows above train on z_AB.

## Style opinions

- `ext/p3e_pc.py:113-142`: patching five module names is harder to follow than an arm table in `p3e.py`, but it keeps the code digests of R0-R3 unchanged, which is worth more here.
- The sha256 list for the review should include the item files.

## Not verified

- The calibration file: whether the pinned mean and std are those of its 200 PC scores (the file is only on the cluster; the code checks it at the start of every training item).
- Whether the Python environment, model weights and scorer weights on the cluster are unchanged since the controls ran.
- Anything on a real GPU: time, memory and numerical behaviour of RPC. All tests use a small stand-in model and mock scorers on the CPU.
- The equality of the extended run with an uninterrupted run beyond 8 scaled-down updates.
- The E3 analysis script and its thresholds, the deployment scripts and the controller (outside this review).
- The status records behind the 9.3 GB figure (finding 5).
