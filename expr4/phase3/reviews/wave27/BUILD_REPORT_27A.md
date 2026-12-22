# Wave 27a build report (third GPU, lane 2 = ws3): V1C TEST confirmation + P3EL listening audio

**Result: BUILD PASS, not deployed.**
- The V1C GPU peak was 84.6 % of the card. It is now 53.5 %, and the 75 % target is met. The fix releases the v1
  generator before scoring; scores are unchanged (section 4).
- Build, dry run (live as of 04:43Z), waiter dry run, ws3 smokes 3-6 and tests all pass.
- Nothing on the live controller was touched: no HOLD, no research sbatch, no cancels. csi-umi-q4 was never touched.
- After each of my scratch ws3 smoke jobs ended, nothing of ours was left on ws3 (squeue -w ws3 empty).

Rev 4 build, 2026-12-22 ~04:55Z.

## 1. What is built

| | value |
| --- | --- |
| branch | `codex/w27-ws3` (local, not pushed), HEAD **0512abe** |
| commits | 5120f21 prereg r1 · 6bc69f8 prereg r2 + P3EL_NOTE · ae9c4df code/YAML/tests · 605a726 V1C-DDPO + named-pair stats · c4ecc1c prereg r3 · 86d0607 init-seed fix (s43/s44) · a450ab0 prereg r3 note · 6058bd7 generate-all-then-score · b8058af generator release without a caller reference · 0512abe prereg rev 4 |
| bundle | `expr4_w27a_v1`, 783 files, manifest **b59ec1b47b7af926888ac4a4c4fb322b440016db11ac8992e045b6a0a1500b67** |
| launcher bundle | `expr4_w27a_launch_v1` (p23b_v2 + new launch.py sha 1bda8aeb…), manifest 9323afe0… |
| spec | `phase24_candidate/p25_spec_27a.json` sha 9c176430…, previous = 27h |
| live pins (fetched 04:43Z; 27r not deployed then) | plan 21741c195ba6…, SHA256SUMS c21c7daf03a0…; code unchanged (advance 0a253ff5, gates bc6050df, run_job 8a55dadc, run.slurm d0cb8d56, resource_guard 46dd4ca2, handoff 8dee0bce) |
| new plan | **df359493467c79f93520f92d270fa202c168ec2481f44850d639ae8f665875fa** (= live + 10 items, max_active 4 -> 5; the 561 existing items and their holds unchanged) |
| EXPECTED | `EXPECTED_P27A.json` sha 768bb188… |
| controller code | gates.py only (`new/gates.py` sha 7a1b1973…): EXPR4_LANES (0,1,2), EXPR4_BOUNDS[2] = {mem 16, cpus 8, minutes 600} |
| p24.py | sha ab14a462…, = the 27h p24 (hold_set) + the 27a delta (section 6) |
| review diffs | `review_diffs/gates_27a.diff`, `p24_27a_vs_27h.diff`, `launch_27a.diff` (vs p23b_v2) |

If live moves again before the deploy (e.g. 27r: plan -> 02bb0651…), run repin + rebuild + dryrun. The manifest does not
depend on the plan, so it stays b59ec1b4….

Items (all lane 2, ws3, mem 16 GB, 8 CPUs, priorities < 900). Each item waits for the previous one to END (PASS or FAIL).

| prio | item | after_ended | expected full run (ws3) | limit |
| --- | --- | --- | --- | --- |
| 11 | P3EL_R1_s42_u200: D100 listening audio. Models: P3E R1 s42 ema_u200 (primary), raw_u200 (secondary) and 1.5 base. sha_vs X01b_ctrl_5070 on the 12 prompts | P3E_R1_s42_S5 (PASS) | ~15 min | 45 |
| 12 | V1C_TEST_BASE (v1 `init`, V0) | P3EL | **~5 min** | 30 |
| 13-15 | V1C_TEST_s42 / s43 / s44 (F = nft_formal r200, S = nft_strong r200) | previous | **~9 min each** | 45 |
| 16 | V1C_TEST_STATS | the 4 above | ≤ 10 min (CPU) | 30 |
| 17-19 | V1C_TEST_DDPO_s42 / s43 / s44 (D = P2_V1D_ddpo_formal_s4X r200) | previous + P2_V1D_ddpo_formal_s4X | **~5 min each** | 30 |
| 20 | V1C_STATS_DDPO (D vs V0, D vs F per seed) | all 7 test items | ≤ 10 min (CPU) | 30 |

How the minutes were derived (ws3 smoke 6, real code):
- generation 1.7 s/clip;
- scoring 0.7 s/clip;
- model load ~10 s, scorer load ~11 s.

So one record of 100 prompts takes ~4.4 min, and two records take ~8.4 min. P3EL is extrapolated from 8 prompts.

The lane-2 chain from deploy to V1C_TEST_STATS is about 50-55 min plus controller ticks.

V1D (lane 0, priority 110-113 since 27h) gates only the DDPO test items. A V1D run that ends FAIL makes its test item end
FAIL at once ("not PASS").

## 2. s43/s44 LoRA init seed (commit 86d0607)

`overrides: seed s` also sets `train.lora.init_seed = s`. The old `ext_state` therefore refused every s43/s44 run (NFT
formal, NFT c=1, DDPO) as "trained from another LoRA init".

The fix:
- `p3_eval.run_init_seed` reads the seed from the run's own `run/resolved_config.yaml`.
- Three fingerprints must agree: the header, the recomputed body, and the checkpoint.
- `ext_state` re-initialises the test policy's LoRA with that seed for the comparison, then resets to the base init.
- The reference-sha check is unchanged.

Evidence:
- Test {nft, ddpo} × {42, 43, 44}: the old code fails the s43/s44 cases.
- On the real data, the fingerprints agree on all 6 v1 NFT runs.
- ws3 smokes 4 and 6 ran F_s43 / S_s43 (and s44 in smoke 4) on the real model: PASS.

## 3. Watchdog: software protection, NOT a cgroup hard limit

Slurm here does not enforce `--mem` (no cgroup memory limit; ProctrackType linuxproc).

What the launcher does:
- **Sampling:** tree memory (RSS + VmSwap of the whole process tree) every 0.5 s; nvidia-smi every 1 s.
- **Warning:** at 14 GiB.
- **Stop conditions:** 16 GiB, whole-card GPU memory ≥ 85 %, or node MemAvailable < 6 GiB. It never reads MemFree.
- **Scope:** it stops its own process group only.
- **Host-memory stops:** SIGKILL within 5 s, or at once at 17 GiB or MemAvailable < 4 GiB.
- **Other stops:** SIGTERM, then SIGKILL after 30 s.
- **After a stop:** reason and peaks are written; the job exits non-zero (FAIL, no retry).
- **Safety nets:** a PDEATHSIG guardian, and STOP_REQUEST for an operator stop.

ws3 smoke 3 results:
- a_grad stopped at 16.52 GiB.
- a2 ignored SIGTERM, was SIGKILLed, peak 17.02.
- A 4 GiB spike was caught at 1.01 s.
- The hog that ignored SIGTERM was SIGKILLed at 1.02 s.
- CUDA OOM, MemoryError and an external SIGKILL were each recorded with the right hint, 1 start each.
- The VRAM stop fired at 88.1 % (1 s polling lag).
- Orphans were cleaned in 10.6 s after the launcher was SIGKILLed.
- Recovery after an operator stop works.

Smoke 5 (below) also shows the VRAM guard stopping both real items at ≥ 85 % (node peak 86.0 %).

Limits:
- Polling can miss an allocation that rises and falls between samples.
- An extremely fast spike could meet the kernel OOM killer first.
- The swap branch was validated in a local 1 GiB cgroup only (swap stayed 0 on ws3).

## 4. GPU peak: source, fix, re-measurement (V1C_PREREG rev 4)

**Source.** Smoke 3 timeline for V1C_TEST_s42, 8 prompts, F + S records:

| phase | card memory |
| --- | --- |
| v1 generator loaded | 8.1-8.8 GB |
| + M3 / Audiobox scorers (built before generation) | 10.8 GB |
| generation | 11.2 GB |
| + CLAP-PaSST extractor subprocess, during scoring | 12.6 GB |
| full M3 batch of 8 | **13.8 GB = 84.6 %** |

So the cause is the generator coexisting with the scorers, not a single model's batch.

**Fix (preference a; no batch change).** `p3_test` now:
1. generates the clips of every record first: same per-clip seeds, RNG restored, verified clips reused on a rerun;
2. releases a generator it built itself: the caller hands over the only reference, then `del` + `gc.collect` +
   `torch.cuda.empty_cache`; any module still referenced elsewhere gets its parameter and buffer storage replaced by
   empty CPU tensors; the release is logged;
3. only then builds the scorers.

A caller-supplied policy (tests) is never released.

Smoke 5 (commit 6058bd7) exposed a bug: the caller's own local still referenced the policy, so 7.6 GiB stayed allocated.
The guard then stopped both items at ≥ 85 %. Commit b8058af fixed it.

**Re-measured on ws3, smoke 6 (b8058af code = this bundle, one job, 04:38-04:41Z).** Base V0 + F_s43 + S_s43, with 16
TEST prompts per record, i.e. 2 full M3 batches per record and all scorers. The log after the release reads
"CUDA allocated 9 MiB ... modules still referenced none".

| item | peak card GPU | generation phase | scoring phase | peak tree memory | node min MemAvailable |
| --- | --- | --- | --- | --- | --- |
| V1C_TEST_BASE (16) | **8,716 MiB = 53.5 %** | 8,716 MiB, 37 s | 6,598 MiB, 23 s | 8.1 GiB | 22.6 GiB |
| V1C_TEST_s43 (2 × 16) | **8,716 MiB = 53.5 %** | 8,716 MiB, 64 s | 7,608 MiB = 46.7 %, 34 s | 8.0 GiB | 22.6 GiB |

The node monitor sampled every 0.5 s; the launcher's own peaks are the same.

DDPO test items use the same code path and model shape (1 record) as BASE.

**Scores unchanged (real data).** I compared the 4 Base TEST clips shared between smoke 3 (old code, before the change)
and smoke 6 (new code). Only the differences were displayed, never the values:
- the clips are byte-identical;
- CLAP, KL-PaSST, M3 and the spectral metrics are identical (Δ = 0);
- the Audiobox axes differ by at most 4.8e-7 (relative 1e-7). That is float noise from batch composition (4 vs 16
  clips), not from the release.

Batch option (b) was not needed: every batch size is unchanged.

The user's ≤ 75 % / ≤ 10 GiB condition is now met by every lane-2 item:
- V1C: 53.5 %, 8.1 GiB;
- P3EL: 60.6 %, 5.5 GiB.

## 5. Dry runs and tests

`dryrun.sh 27a` on the 04:43Z live snapshot (`dryrun_27a.log`):
- precheck, verify-items and pending: PASS. The 4 queued e4x jobs are allowed, and the gates.py change is verified
  neutral for them.
- simulate: 127 of 127 pre-existing unrecorded items give identical decisions.
- P3EL is READY; the other 9 WAIT in chain order.
- fake deploy, duplicate refusal and rollback: PASS.

Waiter dry run: 6 of 6 scenarios PASS (section 7).

Tests:
- local: 132 passed on the V1C/P3/v1/DDPO suites before b8058af. The suites were rerun after it; see the
  coordinator report for the final count.
- known stale test outside these suites: `test_ext_infer::test_handlers_cover_contract`. It is out of date since earlier
  waves added handlers, and 27a does not touch it.
- cluster (smoke 6 testtree, test_w27a_v1c): 34 passed.

New tests:
- `test_v1c_ext_runs_of_every_seed` (6 cases);
- `test_v1c_generator_released_before_the_scorers`. It checks that the policy is collected before the scorers are
  built, that a module held elsewhere gets its storage released and is named in the log, and that clips and scores
  equal a caller-policy run.

## 6. The p24 pending-policy change (reviewer: please check closely)

**Existing rule (phase 23c, unchanged for every other wave).** run.slurm verifies `after10/SHA256SUMS` when a job
starts, and run_job re-reads the job's plan item and recomputes its payload. A deploy must therefore not change anything
that a starting job reads.
- A wave with a controller-code change is refused while any `tnft-post10-*` job is in any state other than RUNNING for
  ≥ 2 min.
- A wave without a code change additionally allows queued `e4x_*` jobs: PENDING / CONFIGURING / RUNNING / COMPLETING,
  any age, whose item is in the live plan, is not a wave item, has an ATTEMPT record and a ticket with
  `expr4.queue = true`.

**27a addition (`pending()` + new `gates_neutral()`; diff `review_diffs/p24_27a_vs_27h.diff`).**

When does it apply? Only when `controller_code_change` is true and `changed_code() == ["gates.py"]`, i.e. gates.py is the
ONLY controller file the wave changes.

What it allows: the same queued `e4x_*` jobs as a no-code wave, under the same per-job conditions.

What it requires: `gates_neutral(home, allowed)` must return empty. For every allowed queued item it imports two gates
modules:
- **pre-wave:** the file among `home/gates.py` and `<backup>/code/gates.py` whose sha256 is the spec's live pin;
- **post-wave:** the file among `CAND/<code_dir>/gates.py` and `home/gates.py` whose sha256 is the spec's code_after.

It then compares the JSON of five results on the item's live plan entry:
- `e4_spec_problem(item)`
- `e4_item_digest(item)`
- `review(home, item, jobs)`
- `e4_review_problem(item, review)`
- `e4_payload(home, item, jobs)`

An exception counts as a result: its type and message are compared. Any difference, or a missing item, refuses the
deploy.

Everything else is unchanged:
- any other pending or young controller job still refuses;
- RUNNING ≥ 2 min is still ignored (such a job is past its start checks);
- a code wave changing any other file is refused exactly as before.

**Why this is safe.** A queued job that starts during or after the activation imports either the old or the new
gates.py. For that item, both files give the same spec problem, digest, review verdict, review problem and payload. So
the job's start checks and its launch payload are identical on both sides of the rename.

The 27a gates.py change only adds lane 2 and its bounds. Items on lanes 0 and 1 cannot see a difference, and the check
proves it per item rather than assuming it.

What remains is the same residual window that exists for no-code waves: a job starting exactly while plan.json /
SHA256SUMS (and here gates.py) are renamed back to back may fail its SHA256SUMS start check and end REVIEW.
deploy_phase24.sh detects this (squeue before/after under its locks) and prints a NOTE; such a failure is not a research
result.

The controller tick cannot run during the activation, because deploy holds advance.lock + submit.lock.

**Run from the rollback backup.** rollback_phase24.sh runs p24 from the deploy backup, where `CAND/code` holds the
pre-wave gates. gates_neutral finds the pre and post files by sha in either place, so a rollback is checked the same way.
The dry run's rollback-check passes twice.

**Evidence.**
- Dry run: pending PASS with the 4 queued e4x jobs, "gates.py change verified neutral for them".
- Negative test (earlier build):
  - a gates.py that also alters the lane-0/1 bounds flags all 4 queued items, and pending refuses;
  - restricting the lanes to (0, 2) flags the 2 lane-1 items;
  - the real 27a gates.py is neutral.
- `_dry_root` applies the dry-run EXPR4_ROOT redirection to both imported modules. Without it, the dry run compared
  different roots: the bug found and fixed during the build.

Other 27a p24 delta: `ws2_shared_clap` (the shared CLAP cache env) is permitted on lane 2 as well as lane 1, because ws3
has no node-local CLAP cache. Merged with 27h: the 27h `hold_set` change by 3-way merge. The 27a delta on top of 27h is
textually identical to the delta on top of the pre-27h p24.

## 7. Deploy waiter (only if a direct deploy is refused)

At 04:43Z the 3 PENDING P3E jobs and RSF (RUNNING 2:08) satisfied the rule, so a direct deploy works. csi-umi-q4 is not
a controller job: the policy ignores it and nothing touches it.

`phase24_candidate/deploy_waiter_phase24.sh` (sha ffc8c052…):
- **Detachment:** runs on the cluster under setsid nohup, so it survives the laptop being off. Single instance (flock).
  Never edits crontab, never cancels or signals any job, never touches HOLD itself.
- **Preconditions:** the ADOPT report (first line `DISPOSITION: ADOPT`, given sha256, naming manifest b59ec1b4…) and a
  verified bundle.
- **Loop:** every 120 s, for at most 48 h:
  - DONE -> stop;
  - live already in the post-wave state -> DEPLOYED;
  - live not at the pre-wave pins -> wait;
  - foreign HOLD -> wait;
  - read-only `p24 pending` on the current squeue refuses -> wait;
  - otherwise run `deploy_phase24.sh` once.
- **HOLD:** deploy_phase24.sh keeps all its checks. It sets HOLD only for its own activation, under both locks, and
  releases it at once.
- **Retries:** a refused deploy that changed nothing counts as an attempt. After 3 attempts, 10 min apart, the waiter
  stops with FAILED_ATTEMPTS.
- **Failure after swap:** a failure after the files were replaced leaves HOLD and the rollback script (deploy_phase24.sh
  design). The waiter stops with FAILED_AFTER_SWAP and does not remove HOLD.
- **Files:** status in `DEPLOY_WAITER_STATUS`; logs in `deploy_waiter.log` and `deploy_attempt_N.log`; manual stop with
  `touch STOP_WAITER`.
- **Deviation from "touch HOLD -> wait -> deploy -> rm HOLD":** deploy_phase24.sh refuses while HOLD exists, and holding
  HOLD across a wait would stall the controller. The gates-only rule makes PENDING queued e4x jobs acceptable.
- **Dry run (`waiter_dryrun.log`), 6 scenarios PASS:**
  - waits while not at the pins;
  - waits on a young RUNNING job;
  - leaves a foreign HOLD;
  - deploys and releases HOLD;
  - a second waiter exits DEPLOYED;
  - 3 refused deploys -> FAILED_ATTEMPTS, with no HOLD and live unchanged.
- **Not yet run on the real cluster.**

## 8. Deploy (coordinator, after the independent review; the report must name manifest b59ec1b4…)

- Direct: `wsl.exe -e bash ".../tmp/expr4_phase3_wave27a/phase24_candidate/deploy_p24_from_wsl.sh" p25_spec_27a.json <REPORT_SHA256>`
- Detached waiter: `wsl.exe -e bash ".../phase24_candidate/start_deploy_waiter_from_wsl.sh" p25_spec_27a.json <REPORT_SHA256> [48]`

## 9. Not verified

- **Full 100-prompt runs:** minutes are extrapolated from 16-prompt runs. The peak should not grow with the number of
  prompts: one generation at a time, and fixed M3 batches of 8.
- **DDPO checkpoints:** the r200 checkpoints do not exist yet. Their path is tested on fakes, both with a DDPO-built
  training policy and a base test policy.
- **The 12 v1 DDPO listening clips:** checkable only after the DDPO EVD exists (prereg §9).
- **The waiter** on the real cluster.
- **The swap branch** on ws3.

## 10. Disclosure

- Smoke 2 log lines showed M3/CLAP means of ≤ 6 scratch TEST clips; this is recorded in prereg rev 3.
- Smokes 3-6 output was filtered, and no metric values were displayed. The rev 4 invariance check printed only
  differences.
- Nothing was chosen or changed because of any value seen.
