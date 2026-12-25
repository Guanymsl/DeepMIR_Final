All on the CPU, no GPU job, no real reward model: the scores in these tests are made up. Code state: the sha256 list in the code review.

| What | Result |
|---|---|
| `test_p3e_pc.py`, 9 tests: reward formula and its sign, pinned constants, same training settings as R3, refusal of other arms, seeds and splits, no change of R0 to R3, whole chain with fork and resume, checkpoint evaluation, item files | 9 passed |
| `phase3/docs/e3/test_e3_analyze.py`, the tests that came with the decision script, run from the folder of this commit | 135 passed |
| `test_phase3_ext.py` (P3E arms and item files) | 15 passed |
| `test_p3_evd.py`, after the correction described below | 18 passed |
| 20 other test files that load the shared code (`test_adaptive_reference_v2`, `ddpo_checkpoint_step`, `phase2_w25r_gates`, `phase2_w25s_numerics`, `phase3_port`, `policy_v1`, `reward_head`, `reward_shuffle`, `rubric_port`, `v1_ddpo`, `w26j_rep_gates`, `w26j_seed_reps`, `w27a_v1c`, `w27b_v1e`, `w28_sft`, `w29_pilots`, `w32_supplement`, `w33_g1b`, `w33_g2`, `w33_yaml`) | 721 passed, 5 skipped, 0 failed |
| `test_ext_infer.py` | 21 passed, 1 failed (also fails on the parent commit) |
| `test_reg_match.py` | 19 passed, 2 failed (also fail on the parent commit) |

Two older tests were edited, because the new item files broke their assumptions, not their subject:

- `test_phase3_ext.py`: the list of P3E items skips the new `_RPC_` items, which have their own item types and their own tests.
- `test_p3_evd.py`: one check says that its own items have the lowest priority on lane 0. It now ignores the `_RPC_` items, which come after them.

The three failures that are not from this change: `test_ext_infer.py::test_handlers_cover_contract`, `test_reg_match.py::test_ddpo_velocity_mse_gradient_is_constant_coefficient_mse`, `test_reg_match.py::test_trainer_constant_mse_and_nft_profile_runs`.

**Independent review of the training code** (fresh context, file `REVIEW_CODE_33e.md`): 0 blockers, 2 "should fix", 7 notes; none changes what is trained, scored or evaluated. What was done:

| Finding | Done |
|---|---|
| 1. The rules folder `phase3/docs/e3/` was missing | it is part of this commit |
| 2. The text claimed a 100-update equality test; the test compares 8 updates and does not cover S5 | text corrected (10.5) |
| 3. No test looked at the reward of the logged gradient diagnostic | assertion added to `test_code_record_and_stop_rule`; with the sign flipped, or with the reward of R3, the test now fails (tried in copies) |
| 4. PC called the "fourth output" | position removed (10.1) |
| 5. Source of "9.3 GB" not named | both values and their sources given (10.5) |
| 6. Entry gate and smoke items not mentioned | added (10.2, 10.4) |
| 7. Extra stops of the newer launcher not mentioned | added (10.4) |
| 8. The fork tolerates a changed `ext/p3e.py` between S3 and the fork | code left as it is; the bundle is not replaced while the items run, and `code_diff` in the three fork records is checked afterwards |
| 9. `run_name` / `source_run` are not refused | code left as it is; no item has these keys |

The training code (`ext/p3e_pc.py`, `ext/run_ext.py`, the 24 item files) is the reviewed one, byte for byte. Only the text of section 10 and one test changed after the review.
