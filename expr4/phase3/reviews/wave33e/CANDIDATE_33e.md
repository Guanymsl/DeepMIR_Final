# Wave 33e candidate: E3 (NFT with Audiobox production complexity as the only reward)

Status: built against the live plan `af7708ef1530...` of 2026-12-25T04:28:18Z. Not deployed when this file was written.
Branch `codex/w33-mechanism`, commit `47df02a3f32e55b826f9256ac080a1c248dff956`, on top of `546b247`.
Approved by the project owner on 2026-12-25, about 10:35 Taiwan time, with the words 「準備好就部署」 (deploy when ready). This was the answer to the question whether to write the rules and the code for the Audiobox production-complexity experiment and, after a passed independent review, to deploy three seeds to the RTX 5090.
Scope: this one reward, seeds 42, 43 and 44, 200 updates each, val20 evaluation. No test100, no further seeds, rewards or cards.

## 1. The items

24 new items on lane 0 (RTX 5090), eight per seed, priorities 1000-1007, 1010-1017 and 1020-1027 (behind every existing item):
`P3E_RPC_s4x_S1` -> `_S2` -> `_S3` -> `P3E_FORK_RPC_s4x` -> `P3E_RPC_s4x_S4` -> `_S5` -> `P3E_CK_RPC_s4x_S5` and `P3E_CK_RPC_s4x_S4`.
Each item has the command line, environment, memory, CPUs and time limit of the matching `P3E_R3_s4x` item; only the names and the item types differ. S5 needs only S4: the plateau gate of the old wave is not used, because it was open for every control seed.
A stage that does not end PASS stops its seed. Nothing is repeated automatically and no replacement seed is started. The seeds do not wait for each other.
Training: section 10 of `phase3/docs/W33_MECHANISM_PREREG.md`. Reading: `phase3/docs/e3/E3_PREREG.md` and `e3_analyze.py`, written by the reward-hacking session.
Nothing else in the plan changes; the controller code does not change.
Against the bundle that trained and evaluated the R3 controls (`expr4_phase3_w26j_v1`), the main files that train and score are byte-identical. Three shared files that take part in this arm have changed (`ext/train_variant.py`, `ext/p3_eval.py`, `ext/run_ext.py`), and so has the launcher; section 10.4 of the preregistration says how.

## 2. Memory and time

Watchdog of `launch.py` (software, not a cgroup limit): warning at 14 GiB of RAM; stop when the item's processes reach the RAM the item asked for (48 GB for training, 40 GB for the evaluations, 16 GB for the fork; the node has 125 GB), when the node has less than 6 GiB of free RAM, or at 85 % of the card. One GPU job at a time on the card.
The R3 controls ran under an older launcher that checked memory every 15 s. The new one is the launcher of the waves since 27a (same sha256).
Measured on the 24 finished items of the control arm R3, which has the same stages, batch sizes and scorers (seeds 42 / 43 / 44; peaks are the largest of the three):

| Stage | min | RAM peak GB (launcher) | card peak MiB (launcher) |
|---|---|---|---|
| S1 | 5.0 / 4.8 / 4.8 | 8.35 | 14354 |
| S2 | 16.2 / 16.5 / 16.6 | 8.24 | 14720 |
| S3 | 19.1 / 18.9 / 20.1 | 6.25 | 13201 |
| FORK | 0.2 / 0.2 / 0.2 | 0.01 | 2 |
| S4 | 34.3 / 34.4 / 33.5 | 7.33 | 14664 |
| S5 | 74.1 / 69.0 / 66.1 | 7.61 | 14714 |
| CK_S5 | 7.9 / 8.1 / 8.1 | 8.19 | 13430 |
| CK_S4 | 4.6 / 4.7 / 4.6 | 7.42 | 13484 |

The runner's own sampling is finer. Its largest values in the three R3 `STATUS.json` files that were read are 15.4 GB on the card and 9.3 GB of RAM. The RTX 5090 has 32 GB; 85 % of it is 27.2 GB.
The 24 control items took 7.9 h in total. The PC arm needs the same amount of work, so about 8 h of card time are expected, plus the waiting time between items (section 4).

## 3. Hashes

| File | sha256 |
|---|---|
| live base plan (2026-12-25T04:28:18Z) | `af7708ef1530d08fd9474100f6b0c299e4dfce0eca6e548116df3a8014830243` |
| source tree | `033d60a57e9a0ee09d1e179e04d0d56b77117d7a` |
| built_33e.tar | `3852b6eb62833a523185395a9317c01231ea8f60b385f046995e7220097914fe` |
| bundle manifest (expr4_w33e_v1, 1126 files) | `b9ff9c2093b1e55f620bb32a81af9c7e2624317f757e952126c679c5681d2abc` |
| p25_spec_33e.json | `f779dab5eb55ca25af59e0fd4a9b2755720958ba9633930e2ef821a30c7e2668` |
| EXPECTED_P33e.json | `5116e0ed05ef7425680c497a5bae45a05725e665ff542f5edea41c95f432e964` |
| new plan | `53492583b9e4a11df2302e61d25042a8631b6aa699b48e9c52b8543ee39d565c` |
| p24.py | `3bc3bcea2d6795e469306c625167f42e9e65ab5f0cbbe831f5c7ac6822722449` |
| launch.py | `1bda8aebaad62f2493589f2dc60c6e4a8400c5227cd66f42ff731a6b04774815` |
| ext/p3e_pc.py | `1cc6a3dff654a72d8bd4f4f7e27f6f26927308573fc581406c6b506e82bf8f0c` |
| ext/run_ext.py | `b8f0f79b73aca4d972d7876101ec406cd1ccda0b61e9f094a1066a2c20dfcaef` |
| tests/test_p3e_pc.py | `e9313dd036f0484cf726ab388e65bbe2bdb03a2fa906d860fd94486e95efcd51` |
| phase3/docs/W33_MECHANISM_PREREG.md | `531928bdf9ddce4c3916017b3ad5814299f98e8dc7c0ab96f88a7993ef9774a1` |
| phase3/docs/e3/E3_PREREG.md | `b3ae79cbe77e080289cf5674228dd0f8d3cb83495454cc552237cd94f19c18c9` |
| phase3/docs/e3/SHA256SUMS | `3e6a0f4d9a0d44cb2162e8ce719c76cc664ff3f0d8eb87bd3eda25b3bf27ecbb` |
| phase3/docs/e3/e3_analyze.py | `5c4e3ebd5c8fbc7436e115916a01ad1a253c6e0b82235e30040fc67f1aa81c64` |
| phase3/docs/e3/e3_controls_sha256.json | `18b12e20b0a2c6faa1f5c2a74d56aa48e8e83f517f4bd8fb715a602f38c1a8b8` |
| phase3/docs/e3/e3_pool.csv | `7eca798d7953f159b24403189edb0b3dc7aac15e5a9b7a70ed59a4a06c01fb6e` |
| phase3/docs/e3/test_e3_analyze.py | `b1ff0a6a9234e96ace749b1f2a03ea7cb5839dfc2bd88a431fc03a80301beb0b` |
| the 24 item files: sha256 of the list `<sha256>  <name>` sorted by name | `5238c027abf807b6a71b7f817ac24bbb1056ca2769bc2157e092e89eb1cc02b0` |

## 4. Dry run and simulation

- `FAKE DEPLOY, DUPLICATE REFUSAL, GATE WALK, AND ROLLBACK PASS`: as_is
- `FAKE DEPLOY, DUPLICATE REFUSAL, GATE WALK, AND ROLLBACK PASS`: queue_moved
- `FAKE DEPLOY, DUPLICATE REFUSAL, GATE WALK, AND ROLLBACK PASS`: queue_empty
- `REFUSED WITH NOTHING CHANGED`: plan_changed
- `REFUSED WITH NOTHING CHANGED`: w33e_exists

The gate walk makes 81 checks: exactly the 24 new items, each equal to its R3 counterpart except names and item type, all 732 existing items byte-identical and in the same order, the decisions of all open existing items unchanged before, during and after the chain, a stage that is running or failed releases nothing, no repeated start.

```
== scale 1.0 deploy 25 Dec 13:28: started without 0 with 24, peak active 0->2; missing []
     P3E_RPC_s42_S1 lane 0 25 Dec 13:31 -> 25 Dec 13:36
     P3E_RPC_s43_S1 lane 0 25 Dec 13:36 -> 25 Dec 13:41
     P3E_RPC_s42_S2 lane 0 25 Dec 13:41 -> 25 Dec 13:58
     P3E_RPC_s43_S2 lane 0 25 Dec 13:58 -> 25 Dec 14:15
     P3E_RPC_s42_S3 lane 0 25 Dec 14:15 -> 25 Dec 14:35
     P3E_RPC_s43_S3 lane 0 25 Dec 14:35 -> 25 Dec 14:55
     P3E_FORK_RPC_s42 lane 0 25 Dec 14:55 -> 25 Dec 14:55
     P3E_RPC_s42_S4 lane 0 25 Dec 15:01 -> 25 Dec 15:36
     P3E_FORK_RPC_s43 lane 0 25 Dec 15:36 -> 25 Dec 15:36
     P3E_RPC_s42_S5 lane 0 25 Dec 15:41 -> 25 Dec 16:56
     P3E_RPC_s43_S4 lane 0 25 Dec 16:56 -> 25 Dec 17:31
     P3E_CK_RPC_s42_S5 lane 0 25 Dec 17:31 -> 25 Dec 17:40
     P3E_CK_RPC_s42_S4 lane 0 25 Dec 17:41 -> 25 Dec 17:46
     P3E_RPC_s43_S5 lane 0 25 Dec 17:46 -> 25 Dec 19:01
     P3E_RPC_s44_S1 lane 0 25 Dec 19:01 -> 25 Dec 19:06
     P3E_CK_RPC_s43_S5 lane 0 25 Dec 19:11 -> 25 Dec 19:20
     P3E_CK_RPC_s43_S4 lane 0 25 Dec 19:20 -> 25 Dec 19:25
     P3E_RPC_s44_S2 lane 0 25 Dec 19:25 -> 25 Dec 19:42
     P3E_RPC_s44_S3 lane 0 25 Dec 19:51 -> 25 Dec 20:11
     P3E_FORK_RPC_s44 lane 0 25 Dec 20:21 -> 25 Dec 20:21
     P3E_RPC_s44_S4 lane 0 25 Dec 20:31 -> 25 Dec 21:06
     P3E_RPC_s44_S5 lane 0 25 Dec 21:11 -> 25 Dec 22:26
     P3E_CK_RPC_s44_S5 lane 0 25 Dec 22:31 -> 25 Dec 22:40
     P3E_CK_RPC_s44_S4 lane 0 25 Dec 22:40 -> 25 Dec 22:45
   GPU minutes of the new items: 498.9
   existing items that end later (min): {}
   open existing items: 0

== scale 1.5 deploy 25 Dec 13:28: started without 0 with 24, peak active 0->2; missing []
     P3E_RPC_s42_S1 lane 0 25 Dec 13:31 -> 25 Dec 13:38
     P3E_RPC_s43_S1 lane 0 25 Dec 13:39 -> 25 Dec 13:46
     P3E_RPC_s42_S2 lane 0 25 Dec 13:47 -> 25 Dec 14:12
     P3E_RPC_s43_S2 lane 0 25 Dec 14:13 -> 25 Dec 14:38
     P3E_RPC_s42_S3 lane 0 25 Dec 14:39 -> 25 Dec 15:09
     P3E_RPC_s43_S3 lane 0 25 Dec 15:09 -> 25 Dec 15:39
     P3E_FORK_RPC_s42 lane 0 25 Dec 15:39 -> 25 Dec 15:39
     P3E_RPC_s42_S4 lane 0 25 Dec 15:41 -> 25 Dec 16:33
     P3E_FORK_RPC_s43 lane 0 25 Dec 16:34 -> 25 Dec 16:34
     P3E_RPC_s42_S5 lane 0 25 Dec 16:41 -> 25 Dec 18:33
     P3E_RPC_s43_S4 lane 0 25 Dec 18:34 -> 25 Dec 19:26
     P3E_CK_RPC_s42_S5 lane 0 25 Dec 19:27 -> 25 Dec 19:40
     P3E_CK_RPC_s42_S4 lane 0 25 Dec 19:41 -> 25 Dec 19:48
     P3E_RPC_s43_S5 lane 0 25 Dec 19:51 -> 25 Dec 21:43
     P3E_RPC_s44_S1 lane 0 25 Dec 21:44 -> 25 Dec 21:51
     P3E_CK_RPC_s43_S5 lane 0 25 Dec 21:52 -> 25 Dec 22:05
     P3E_CK_RPC_s43_S4 lane 0 25 Dec 22:06 -> 25 Dec 22:13
     P3E_RPC_s44_S2 lane 0 25 Dec 22:14 -> 25 Dec 22:39
     P3E_RPC_s44_S3 lane 0 25 Dec 22:41 -> 25 Dec 23:11
     P3E_FORK_RPC_s44 lane 0 25 Dec 23:21 -> 25 Dec 23:21
     P3E_RPC_s44_S4 lane 0 25 Dec 23:31 -> 26 Dec 00:23
     P3E_RPC_s44_S5 lane 0 26 Dec 00:31 -> 26 Dec 02:23
     P3E_CK_RPC_s44_S5 lane 0 26 Dec 02:31 -> 26 Dec 02:44
     P3E_CK_RPC_s44_S4 lane 0 26 Dec 02:45 -> 26 Dec 02:52
   GPU minutes of the new items: 748.4
   existing items that end later (min): {}
   open existing items: 0
```

Deployment times over 24 hours, every 20 minutes:

- duration x1: 72 of 72 deploy times delay no existing item. Largest delay per item: none; items that can be delayed: 0.
- duration x1.5: 72 of 72 deploy times delay no existing item. Largest delay per item: none; items that can be delayed: 0.

## 5. Tests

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

## 6. Not tested before the deployment

- The PC reward has not run on a GPU. The training loop, the scorers and the evaluation are those of the finished R3 arm; only the combination of already computed scores into the reward is new.
- The time and the memory of the PC arm were not measured (section 2 shows R3).
- The deployment was only simulated on a copy of the live state of 2026-12-25T04:28:18Z.

## 7. Deploy and rollback

After an ADOPT review in `phase24_candidate/INDEPENDENT_REVIEW_P33e.md` that names the manifest above: `deploy_p24_from_wsl.sh p25_spec_33e.json <sha256 of the review>`. The deployment refuses if the live plan is not the base plan of section 3.
Rollback on the cluster, only until the first new item has a record: `after10/rollback-phase24-33e-<stamp>.sh`. Later: `HOLD`.
