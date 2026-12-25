DISPOSITION: ADOPT
CHECKS: math=PASS code=PASS literature=PASS dataset=PASS safety=PASS resume=PASS
MANIFEST: b9ff9c2093b1e55f620bb32a81af9c7e2624317f757e952126c679c5681d2abc (1126 files)
REVIEWER: Claude-independent
AUTHOR: Claude
AUTHORIZATION: 2026-12-18 APPROVE WITH AMENDMENTS — Expr4 Phase 2

# Independent review, wave 33e (E3: Audiobox production complexity as the only reward, 24 items)

**Result: ADOPT.** No blocker and nothing that should be fixed before the deployment. Six notes. The main open point: this arm has never run with the real network on a GPU. Its first real run is the first training stage.

The reviewer is a separate Claude agent that wrote no part of this wave. A different Claude agent reviewed the training code before the commit (`REVIEW_CODE_33e.md`, sha256 `afec0978c2223e6d4061084d098ee5823660d1c0ff0d496ab63d25236e89bca2`).
Two of the files it covered changed later: `tests/test_p3e_pc.py` and `W33_MECHANISM_PREREG.md`. I checked both myself. The training code, `run_ext.py` and the 24 item files still have the hashes of that review.

**About the AUTHORIZATION line.** It is a fixed text that the deploy script requires. It names the Phase 2 approval, not this wave.
The approval of this wave is the project owner's of 2026-12-25, as recorded in section 10 of `W33_MECHANISM_PREREG.md`. I read that record only, not the owner's own message.
The bundle stays inside the recorded scope: this one reward, seeds 42, 43 and 44, 200 updates, RTX 5090 only, no test100.

## What each value rests on

| Check | Value | Basis |
|---|---|---|
| math | PASS | Own check. Reward is (PC - 3.9993314296007156) / 1.3024182818749956 with a positive sign. I recomputed both numbers from a local copy of the calibration file with the pinned sha256: 200 clips, population standard deviation, equal to the last digit. The decision script follows its own table; its 135 tests passed when I ran them. |
| code | PASS | Own reading of the arm, the item files, and all differences to the bundle of the controls. Own run of `test_p3e_pc.py`: 9 passed. Mutation tests and the older test files are taken over from the earlier review and the author's log. |
| literature | PASS | The new files cite no paper (text search). There is nothing to compare with a source. |
| dataset | PASS | Own check. Same training prompts and clip seeds as `R3`. The evaluation accepts only the 20 validation prompts. No new item refers to test100. The data lock is pinned and checked before and after each job. |
| safety | PASS | Own check of scripts, launcher, controller and plan, and own dry runs with injected failures. See below. |
| resume | PASS | Own reading of the controller and launcher. The test that an extended run equals an uninterrupted one passed; it covers 8 short updates on a small stand-in model. |

## What I checked

- **Manifest.** Recomputed: the value in the header, 1126 rows, no wrong hash, no missing or extra file, no link, bytecode, weights or audio. Every file equals commit `47df02a` except `launch.py`, which is the launcher pinned since wave 27a. The untracked `gated_train.py` is not in the bundle.
- **Section 10.4, against the bundle that trained the controls.** The 12 files named as unchanged are byte-identical, and so are `configs/` and `algorithms/`. I read the differences of `train_variant.py`, `run_ext.py`, `p3_eval.py` and `launch.py`.
  The new branches in the first three need config keys that this arm does not have, or belong to other item types. `run_ckpt_eval` and the functions of its file that it calls are unchanged. I found nothing that changes training, scoring or evaluation of this arm.
- **Rest of section 10.** Reward, stages, dependencies, updates, weights, stop rules, folder names and run times agree with the code, the item files and the logs. One number could not be traced, see note 5.
- **Rules, section 10 and code together.** Training stops are written where `e3_analyze.py` looks for them. It reads raw and EMA weights at update 200, and the S5 evaluation writes both. It found arm, seed, split and type in the real resolved configs of all six evaluation items.
  It needs exactly one finished S5 evaluation per seed and refuses a recorded stop that was not declared. Inputs of the controls are pinned by sha256 (60 files). I found no switch that could pick a favourable result afterwards.
- **Items against `R3`.** Command, environment, memory, processors and time limits are equal. Different are only name, arm, type, question, pinned calibration hash, priority, the missing gates and smoke items, the order after S5, and the lane of fork and evaluations. Section 10 names these differences.
- **Plan.** The base plan is the live snapshot. All 732 existing items are identical and in the same order. The 24 new ones are all on lane 0, with priorities 1000 to 1027, behind every open item. No existing item depends on a new one, and the controller code does not change.
- **Shared machine.** One GPU job at a time on the lane; at most one more waits in the queue. The launcher stops its own item at 48 GB of RAM, at 85 % of the card (27.2 GB of 32 GB), below 6 GiB free on the node, at the deadline, or on request. It signals only its own processes.
  The finished `R3` items peaked at 15.4 GB on the card and 9.0 GB of RAM in the launcher records. The node has 125 GB.
- **Failure.** Neither launcher nor controller starts a failed item again. The gate walk shows for each training stage: while it runs or after it failed, no later stage of that seed starts.
- **Dry run.** On a fake home folder, with this report and the live snapshot. Deployment, refusal of a second deployment, gate walk (81 checks) and rollback pass. I did this with the queue of the snapshot, which is empty, and with one running and one waiting job of the same controller.
  The second case matters: with an empty snapshot, the author's three normal cases are one and the same.
  Refused with nothing changed: a waiting job that the policy does not allow, a changed live plan, a changed controller file, `HOLD` already set, an extra or a changed file in the bundle, a wrong hash of this report, a report with REJECT, a report with another manifest.
  Injected failure before the swap: controller unchanged, `HOLD` removed. Injected failure after the swap: `HOLD` stays, and the rollback restores the old plan, reviews and bundles.
- **Public repository.** I searched the 48 files added or changed since `546b247` for account and host names, absolute paths, e-mail addresses, student numbers and credentials. None found.

## Pinned files

| File | sha256 |
|---|---|
| `p25_spec_33e.json` | `f779dab5eb55ca25af59e0fd4a9b2755720958ba9633930e2ef821a30c7e2668` |
| `EXPECTED_P33e.json` | `5116e0ed05ef7425680c497a5bae45a05725e665ff542f5edea41c95f432e964` |
| base plan / new plan | `af7708ef1530d08fd9474100f6b0c299e4dfce0eca6e548116df3a8014830243` / `53492583b9e4a11df2302e61d25042a8631b6aa699b48e9c52b8543ee39d565c` |
| `p24.py` | `3bc3bcea2d6795e469306c625167f42e9e65ab5f0cbbe831f5c7ac6822722449` |
| `deploy_phase24.sh` | `1bbcada34403732756432fa110c726a3b76858bad0da20804f6b47430d07681e` |
| `deploy_p24_from_wsl.sh` | `c09cd451190cc495e084a82e3245bc28763f56d23e6d3e74eabe336e45c0a7ba` |
| `rollback_phase24.sh` | `f55aa3ca7e4275ef531446a09f758474320d21ede370224687ec6e9187b1d42c` |
| `launch.py` | `1bda8aebaad62f2493589f2dc60c6e4a8400c5227cd66f42ff731a6b04774815` |
| `ext/p3e_pc.py` | `1cc6a3dff654a72d8bd4f4f7e27f6f26927308573fc581406c6b506e82bf8f0c` |
| `W33_MECHANISM_PREREG.md` | `531928bdf9ddce4c3916017b3ad5814299f98e8dc7c0ab96f88a7993ef9774a1` |
| `e3/E3_PREREG.md` | `b3ae79cbe77e080289cf5674228dd0f8d3cb83495454cc552237cd94f19c18c9` |
| `e3/e3_analyze.py` | `5c4e3ebd5c8fbc7436e115916a01ad1a253c6e0b82235e30040fc67f1aa81c64` |

The deployment, rollback and controller scripts are byte-identical to those of wave 33d, which was deployed.

## Notes (none blocks the deployment)

1. **No smoke item for this arm** (section 10.2). An error that shows only on a GPU ends the first stage, and that seed stays blocked until a reviewed repeat. Look at the first S1 before relying on the timetable.
2. **The card limit counts every user** (`launch.py`). If somebody else fills the card or the node, an item ends FAIL although it did nothing wrong. Section 10.4 says so. A repeat needs a new reviewed item.
3. **The memory limits are a watchdog, not a hard limit.** RAM is polled every 0.5 s, the card every 1 s. With a measured peak near 9 GB on a node with 125 GB this is enough here. The request of 48 GB is much more than needed, but equals `R3`.
4. **Rollback closes when the first item starts** (`rollback_phase24.sh`). That can be soon after the deployment. From then on use `HOLD`; it stops new items, not a running one.
5. **The value of 9.3 GB in section 10.5** (recorded by the runner) is in no log I have. The launcher records support the 9.0 GB. No limit depends on it.
6. **The fork accepts a changed `ext/p3e.py` between S3 and the fork** and records it as `code_diff`. With one bundle this cannot happen. If a stage is repeated from another bundle, check that field.

## Not checked

- The live cluster. I used the snapshot of 2026-12-25T04:28Z; the deploy script checks the live state again.
- This arm on a real GPU: memory, time and numerical behaviour. Model weights and Python environment on the cluster.
- Whether the thresholds in `e3/` are well chosen, and the time of their stamp. I checked only that rules, script and code agree.
- The other test files of the project. I ran only the two named above.
