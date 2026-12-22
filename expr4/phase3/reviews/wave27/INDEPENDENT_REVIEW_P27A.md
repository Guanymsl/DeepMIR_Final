DISPOSITION: ADOPT
CHECKS: math=PASS code=PASS literature=PASS dataset=PASS safety=PASS resume=PASS
MANIFEST: b59ec1b47b7af926888ac4a4c4fb322b440016db11ac8992e045b6a0a1500b67 (783 files)
REVIEWER: Claude-independent
AUTHOR: Claude
AUTHORIZATION: 2026-12-18 APPROVE WITH AMENDMENTS — Expr4 Phase 2

# Independent review: wave 27a (lane 2 = ws3: V1C TEST confirmation incl. v1 DDPO, P3EL listening audio, watchdog launcher, gates-only pending rule)

Reviewed 2026-12-22 05:05-05:45Z. No blocking finding. Nine non-blocking findings (N1-N9) are listed at the end; none of
them needs a rebuild. All evidence below was produced or re-read by this review. It does not rely on the build report's
claims.

## 0. What was reviewed (pins)

- Candidate: `EXPECTED_P27A.json` sha256 c52f3ae6…: manifest b59ec1b4… (783 files), new plan 1337c88a…, changed_code
  ["gates.py"]. Spec `p25_spec_27a.json` eb1cfc16…. `new/gates.py` 7a1b1973….
- `reviewed/expr4_w27a_v1`:
  - `sha256sum -c SHA256SUMS` OK;
  - exactly 783 listed files;
  - SHA256SUMS = b59ec1b4….
- Every bundled `expr4/` file equals `git show 0512abe:<file>` in `expr4_w27_wt` (spot-checked p3_eval, gen, run_ext,
  V1C_PREREG, V1C YAML; and file count 771 = 842 tracked − 71 excluded results/pdf/png).
- `launch.py` 1bda8aeb… is identical in the launcher bundle, in the bundle, and in the ws3 smoke packages 3, 4, 5 and 6.
  Smoke 6 ran the bundle's `p3_eval.py` (6a0b0ab3…).
- Live controller, read over SSH at 05:28Z and again at 05:30Z:
  - plan 02bb0651, SHA256SUMS 969267ca, gates bc6050df, advance 0a253ff5, run_job 8a55dadc, run.slurm d0cb8d56. These
    are the spec's live pins.
  - `sha256sum --check` OK, no HOLD.
  - No w27a bundle and no V1C review exist, so the wave is not deployed.
  - No `ext/V1C_*` or `ext/P3EL_*` folder exists in the real EXPR4_ROOT, so no V1C record exists.

## 1. Watchdog (`launch.py`) vs requirement 3: PASS

| requirement | code (launch.py) | evidence |
| --- | --- | --- |
| sampling 0.5-1 s | host loop: `/proc` scan, then `sleep(SAMPLE_S=0.5)`; GPU thread: 2 × nvidia-smi, then `wait(GPU_SAMPLE_S=1.0)` | smoke 3: 4 GiB spike stopped at 1.01 s; VRAM ramp of ~1 GiB/s stopped at 88.1 % (≈0.5 s past 85 %). See N1 |
| RAM warning 14 GiB | `RSS_WARN_GIB = 14.0`; tree memory = RSS + VmSwap over the whole ppid tree | warning row + outcome `warnings` |
| RAM stop 16 GiB | stop at `slurm.mem_gb` (all 10 items: 16; gates bound lane 2 ≤ 16); SIGKILL ≤ 5 s, or at once at 17 GiB or MemAvailable < 4 GiB | smoke 3 `a_grad`: stop 16.52 GiB at 14.71 s, SIGTERM; `a2_grad_ignore`: escalated SIGKILL, peak 17.02 |
| node RAM | MemAvailable < 6 GiB stop; MemFree never read | code |
| VRAM 85 % stop | whole-card `memory.used / memory.total ≥ 0.85`; SIGTERM, then SIGKILL after 30 s | smoke 3 `v_vram`: stop at 88.1 %, own 14 348 MiB, other pids [] |
| only its own job | child started with `start_new_session=True` (pgid = child pid). Every signal is `os.killpg(child.pid, …)`, from the launcher and from the guardian. Other GPU pids are only reported, never signalled. Another user's process cannot be signalled (different UID, EPERM; the leftover check catches PermissionError) | code; `other_gpu_pids_seen` [] in all smokes |
| child survives launcher death? | child: PR_SET_PDEATHSIG = SIGTERM, set in preexec from the main thread. Guardian: PDEATHSIG SIGUSR1 → SIGTERM, 10 s, SIGKILL to the group. The scorer subprocesses (M3 server `reward_adapter.py:608`, extractor `eval.py:540`) do not start new sessions, so they are in the tree and the group | smoke 3 `d_orphan`: launcher SIGKILLed; child and grandchild (which ignores SIGTERM) gone after 10.6 s |
| OOM never retried by the launcher or the controller | the child runs once. Exit 1 → `run_job.e4_run` FAIL. The controller never relaunches a recorded item | smoke 3 `starts.log`: 1 start per case (the `grad` cases write 2 lines, one from the child and one from the grandchild). CUDA OOM, MemoryError and external SIGKILL each give the right hint, all FAIL. See N2 for the in-process retry |
| batch never lowered | no OOM handler or batch-size change anywhere in p3_eval, p3_metrics, p3_reward, gen, run_ext, score, inference, eval_common, policy_v1 or reward_adapter (grep) | smoke 6 and the prereg: batches unchanged |
| checkpoint recovery | verified clips are reused on a rerun | smoke 3: `e_B1_interrupted` stopped by STOP_REQUEST (FAIL, rc 130); `e_B2_rerun` COMPLETED |
| "software protection, not a cgroup limit" | stated in the launch.py docstring, BUILD §3 and prereg §7 | ✓ |

The smoke results are credible:
- I re-read every smoke 3 and smoke 6 `outcome.json` on the cluster. The reasons, stop times, peaks and hints match the
  code paths above.
- Smoke 6 shows the real items peaking at 8 716 MiB = 53.46 % of the card:
  - V0 + F/S_s43, 16 prompts per record;
  - tree memory 8.12 / 7.98 GiB;
  - node MemAvailable ≥ 22.6 GiB;
  - no warning.

  Its log reads "modules still referenced none; now CUDA allocated 9 MiB".
- Requirement 3's fallback ("if the protection cannot work reliably, run only inference or evaluation with measured
  margin") is met anyway. All 10 lane-2 items are inference or evaluation, with about 2× RAM margin and 31 points of VRAM
  margin.

## 2. gates.py / plan_set: PASS

- **The diff.** I diffed live/gates.py against new/gates.py myself. The only changes are:
  - `EXPR4_LANES = (0, 1, 2)`;
  - `EXPR4_BOUNDS[2] = {mem_gb 16, cpus 8, minutes 600}`;
  - two comment blocks;
  - one error string ("lane 0, 1 or 2").

  The lane-0 and lane-1 bounds are byte-identical. gates.py imports only the stdlib and reads only its `here` argument.
- **The bound vs the measurements.**
  - RAM: 16 GiB against a measured 8.1 GiB peak. ws3 has MemTotal 30.7 GiB (Slurm RealMemory 27 000 MB), which leaves
    ≥ 10 GiB to the node.
  - CPUs: 8 (stats items request 4).
  - Minutes: items use 30-45 against the 600 bound, 3-6× the measured or extrapolated run times.
- **Node mapping.**
  - `advance.NODES[2] = <ws3-node>` predates 27a, and run.slurm asserts `hostname == nodes[lane]`.
  - The live plan has pre-existing unrecorded lane-2 items:
    - `replicate_s55`, `norm_pilot`, `lambda05_s58` and `norm_x_lambda` are closed by their own gates (live
      `state.json` reasons: "First additional seed must complete safely", "Matched RMS … have not passed", …);
    - `fair_long_pair_s44` and `d1_gram_s45_A6_2560` are held.
  - simulate gives 127 / 127 identical decisions for unrecorded items, in my dry run and the builder's. No other item can
    be routed to ws3.
- **max_active 4 → 5.** advance caps each lane at QUEUE_DEPTH = 2 queued items (1 for other items), so lanes 0 + 1 can
  never hold more than 4. The fifth slot is usable only by lane 2, and lanes 0 / 1 lose no capacity. At the last tick
  (04:57Z) `active` was 4: without 4 → 5, lane 2 would starve whenever lanes 0 / 1 are full.

## 3. p24 pending-policy change (§6): PASS

**Logic.**
- `gates_only = controller_code_change and changed_code() == ["gates.py"]`. It is derived from the spec (`code_after`
  against the pinned live sha256).
- `precheck` / `state` require the live pins.
- `activate` stages and sha-checks exactly `changed_code()`.

So "only gates.py changes" is enforced by the spec plus sha checks, not by convention. Every other code wave is refused
as before. RUNNING ≥ 2 min is still skipped; such a job runs with the old module already in memory, and Python does not
re-import it.

**`gates_neutral` uses the right files.**
- The pre-wave file is the one, among `home/gates.py` and `CAND/code/gates.py`, whose sha equals the live pin.
- The post-wave file is the one, among `CAND/new/gates.py` and `home/gates.py`, whose sha equals `code_after`.
- If either is missing, it dies.

The five functions are evaluated on the live plan row with `home`, the same `HERE` that run_job uses. Exceptions are
compared by type and message. Output is JSON with `sort_keys`.

**Live evidence (this review, 05:30Z, read-only, candidate p24.py against the real `after10`):**
- `pending` on the real squeue: PASS. `e4x_P3E_R1_s43_S5` PENDING was allowed, with "verified neutral"; the 3:18
  RUNNING job was ignored.
- `gates_neutral` over 59 e4x items (4 ATTEMPT, 40 unrecorded, 15 recorded) found differ = []. The comparison is not
  vacuous: all 59 have an adopted review and 24 reach a payload.
- Negative tests: I mutated the post-wave gates and pointed `code_after` at it.

  | mutation | items flagged | includes |
  | --- | --- | --- |
  | lane-1 mem 50 → 8 | 10, all lane 1 | both lane-1 ATTEMPT jobs |
  | lane-0 minutes 600 → 20 | 47, all lane 0 | both lane-0 ATTEMPT jobs |
  | LOCK sha changed | 59 / 59 | all four ATTEMPT jobs |

- The live pins were unchanged after the harness.

**False PASS.** Identical exceptions on both sides can only arise when a starting job would hit the same exception
under either module. That is the property the rule needs, so it is not a false PASS. The dry-run home has no reviews, so
the review comparison is vacuous there. The live run above is the non-vacuous evidence. Coverage limits are in N3.

**Rollback.** `rollback_phase24.sh` runs the backup's p24, which finds:
- the pre-wave gates at `backup/code` by sha;
- the post-wave gates at `home` by sha.

In my own re-run of `dryrun.sh 27a` (current pins, plan 1337c88a), every step passed:
- precheck;
- verify-items;
- pending;
- simulate;
- fake deploy;
- duplicate refusal;
- rollback-check × 2;
- restore and "FAKE DEPLOY, DUPLICATE REFUSAL, AND ROLLBACK PASS".

P3EL was READY and the 9 others WAIT in chain order.

## 4. V1C scientific validity: PASS

**Identical conditions.** All 7 test YAMLs share:
- `backend: acestep_v1`;
- `ext/P3_CAL/calibration.json`;
- `ext/P3_TEST_shared` (whose `test_refs.json` exists);
- `seed_rule: formal_test`, the prompt-only seed;
- `reuse_formal: false`;
- `ws2_shared_clap`;
- lane 2.

The sampler comes from `V1_ACESTEP` for every record: 50 steps, shift 3, guidance 1, 108 frames. Each item builds the
same scorers and evaluator. The stats items refuse mixed GPUs, seed rules or backends.

**Init-seed fix (86d0607).** `run_init_seed` accepts the seed only when three fingerprints agree: the header, the body
recomputed, and the checkpoint. `ext_state` then rebuilds the init of that seed through `reset_policy`, which is what
`build_policy(run cfg)` gives, and compares it with the checkpoint's `reference_sha256`. Afterwards it restores the base
init.
- The reference check itself is unchanged. The test forces `run_init_seed` → seed + 1 and gets "trained from another
  LoRA init"; a tampered config is refused; a missing config is refused.
- On the cluster, the 6 NFT runs have header == checkpoint == recomputed fingerprints (builder's s3chk). I confirmed
  `init_seed` 42 / 43 / 44 in their resolved configs.

**Generator release does not change the numbers.**
- In code, all records are generated first with the same per-clip seeds. Scoring receives the clips (policy None,
  state None). The release happens only for a policy built by `run_test`.
- The unit test compares records and clip sha256 with a caller-policy run.
- On real data, the 4 shared V0 clips are byte-identical. CLAP, KL-PaSST, M3 and the spectral metrics have Δ = 0.
  Audiobox Δ ≤ 4.8e-7, which is batch composition. See N5.

**Prereg before results.**
- Commit order: rev 1 5120f21 08:41 TW, then code ae9c4df 11:07, then rev 3 c4ecc1c 11:34, then rev 4 0512abe 12:43.
  The first ws3 smoke bundle dates from 09:00.
- §1 H1 / H2, the §3 GQ margins and seed rule, and the §4 decision rules are textually unchanged from rev 1 to rev 4.
  Rev 2 only made the labelling stricter: A vs A(CLAP), strict-sign replication, and a missing seed counts as not
  replicated.
- The smoke-2 exposure (means of ≤ 6 scratch TEST clips) is disclosed in rev 3.
- No V1C record exists.

**Training-parameter table (prereg §9).** I checked it against:
- the 6 NFT `run/resolved_config.yaml` on the cluster;
- `configs/expr4.yaml` together with `v1_config.v1_train_section`;
- the V1D YAMLs, which override only backend and seed.

The DDPO runs do not exist yet, so the DDPO column is resolved from those files. Every row is correct:

| | DDPO (A1) | NFT (A3) |
| --- | --- | --- |
| learning rate | 6e-4 | 1e-4 |
| method settings | KL 0.04, clip 1e-4, noise 0.7, 1 inner epoch | β 1, c_ref 1e-4 / 1.0, old_decay 1 |

Shared by both:
- LoRA r 8 α 8, dropout 0, to_q / to_k / to_v / to_out.0, init seed = training seed;
- 200 rounds, G 4, P 1, 4 timesteps per clip;
- AdamW 0.01 / (0.9, 0.999) / 1e-8, gradient clip 1.0, bf16 autocast + fp32 LoRA, tf32 off;
- EMA none;
- v1 sampler shift 3 / 50 steps / CFG 1;
- M3 087c9469 / 07e44165;
- lane 0.

It is incomplete in three minor respects (N4).

**Comparators, stats and failure handling.**
- Comparators: V0 for all records, and named pairs D vs F per seed (`pairs` gets a GQ label and a layer).
- Stats: bootstrap 4 000 draws, rng 42; FAD with 1 000 resamples.
- Failure handling: at most one reviewed whole-set `_r2`, no automatic retry, no mixing of cards.

All of this is stated in §3, §4, §7 and §9.

**Test set and final_eval.**
- TEST is read only by the V1C `p3_test` items. r200 is fixed, there are three fixed seeds, and nothing selects. P3EL
  uses D100.
- No "final_eval" appears in the 27a diff. Both `launch.spec_problem` and `gates.e4_spec_problem` refuse any spec
  string that contains it.

## 5. Item dependencies: PASS

**The chain is strictly linear:**
1. P3EL;
2. BASE;
3. s42, s43, s44;
4. STATS;
5. DDPO s42, s43, s44 (each also waits on `P2_V1D_ddpo_formal_s4X` ending);
6. STATS_DDPO.

Each item's `after_ended` includes its predecessor. Independently of the chain, ws3 is `gpu:1` and every controller
sbatch asks `--gres=gpu:1`, so Slurm cannot run two of our jobs there at once.

**DDPO.** A DDPO test item starts once its V1D training has ENDED. `ext_state` then requires all of the following, or
the item ends FAIL right after model load with no evaluation:
- STATUS PASS;
- a complete r200 checkpoint (META sha256 of state.pt);
- the own-seed init check.

The V1D chain has no hold: `P2_V1D_smoke` is eligible now and all of its upstream items are PASS.

**No item depends on a held item.** I traced every transitive dependency of the 10 items and of V1D.

**P3EL becomes READY on deploy.** `P3E_R1_s42_S5` is PASS and not gate-skipped, and `X00_devset` is PASS.

## 6. Tests: PASS

I ran 117 tests on the lab login host, CPU only (`CUDA_VISIBLE_DEVICES=`, `nice 10`, `-p no:cacheprovider`,
basetemp in a /tmp scratch folder that was removed afterwards): 117 passed, 0 failed, in 74 s. The suites:
- test_w27a_v1c;
- test_p3_evd;
- test_policy_v1;
- test_v1_ddpo;
- test_phase3_ext, _math, _port and _trainer.

The tree was the smoke-6 testtree. `sha256sum -c` against the bundle's expr4 list differs only in
`phase3/docs/V1C_PREREG.md`, the rev 4 text committed after smoke 6 started. All code is identical.

## 7. Hygiene: PASS

I grepped the added lines of `5fb8503..0512abe` (17 files) for account names, home paths, host names and email
addresses: none. The commit metadata uses the repository's GitHub noreply identity, like every earlier commit.

## Non-blocking findings (fix in a later wave or in the docs; no rebuild needed)

- **N1. GPU sampling period.** The thread waits 1.0 s after its two nvidia-smi calls, so the effective period is
  1 s plus the call time, slightly above 1 s. It also has two gaps:
  - the main loop uses `gs.latest` without checking its age, and a hung nvidia-smi can leave it stale for up to 20 s
    per call;
  - if nvidia-smi fails, `frac` is None and the VRAM guard silently does nothing (fail-open).

  Suggested fix: a fixed-rate schedule; log a `gpu_sample_missing` event; stop the job after a few consecutive missing
  or stale samples. This is not blocking because of the measured 31-point VRAM margin and the exclusive gres GPU.
- **N2. In-process retry.** `train.with_retries` re-runs a single clip generation up to `gen_retries = 2` times on any
  exception, CUDA OOM included. It uses the same seed, the same settings and batch = 1 clip. The behaviour is
  pre-existing and bounded, so it complies with "no unlimited retry, no batch reduction". The prereg / BUILD should
  mention it, so that "OOM is never retried" is not read literally.
- **N3. Coverage of the gates-only exemption.** The exemption is generic: it applies to every future wave that changes
  only gates.py.
  - `gates_neutral` compares five functions. run_job's post-run `e4_lock_problem(root)` / `e4_requires_problem` run
    from the module already in memory, and `e4_payload` exercises both functions at start.
  - A future gates-only diff that changes other imported names, or advance-side behaviour, still needs a per-diff
    review.
  - Suggestion: state this in the p24 docstring.
  - For 27a the diff is trivially neutral, and the live test proves it.
- **N4. Prereg §9 table.**
  - Add a row for the rollout transition: DDPO uses Flow-SDE stochastic rollouts (noise level 0.7,
    `train_variant.py:762`), NFT uses the ODE sampler. Today "noise level 0.7" sits under "regulariser".
  - Add a row for the policy implementation (`policy_v1_ddpo.py` vs `policy_v1.py`).
  - Add a row for the DDPO-only stop guards (`first_pass_limit` 5e-5, parity abort 0.05).
- **N5. Real-data invariance.** The release-invariance evidence on real data covers the V0 record only (4 clips). For
  the NFT and DDPO records it rests on the code structure and the unit test. Optionally, compare the first F_s42 clips of
  V1C_TEST_s42 with smoke 3's `r_nft_s42_l8` clips after the run (descriptive, byte equality only).
- **N6. Possible stall.** If `P2_V1D_ddpo_formal_s42` ends FAIL, s43 / s44 never start (Gate R `after`). Then
  `V1C_TEST_DDPO_s43`, `_s44` and `V1C_STATS_DDPO` wait forever (`after_ended` on an item that never runs). This is
  harmless, since no GPU is used, but they need a human close-out. The NFT result (`V1C_TEST_STATS`) is not affected.
- **N7. One-card check.** The stats "one card" check compares GPU model names. ws2 and ws3 are both "RTX 5070 Ti", so
  the check cannot tell them apart. For 27a, lane pinning (run.slurm hostname assert) guarantees ws3. If a future `_r2`
  runs on another node, record the hostname in `p3_test_index.json`.
- **N8. P3EL `sha_vs` reference.** The reference item `X01b_ctrl_5070` has STATUS FAIL on the cluster. The check is
  informational and handles a missing manifest. Report its result with that caveat.
- **N9. BUILD_REPORT corrections.**
  - §1 / §5 still quote plan df359493 and the 04:43Z dry run. The current EXPECTED is 1337c88a; this review's dry run
    reproduces PASS at the current pins.
  - §3 "the hog … was SIGKILLed at 1.02 s" should read: stopped (SIGTERM) at 1.02 s, SIGKILL at 6.13 s, after the 5 s
    host-memory grace (smoke 3 outcome).

## Observations

- At 05:28Z `csi-umi-q4` no longer appeared in `squeue -u` (it had ended on its own). Neither this wave nor this review
  touches it, and the pending policy ignores non-controller job names.
- `e4x_P3E_CK_R1_s42_S5` was RUNNING 0:47 on ws2 at 05:28Z, and 3:18 at 05:30Z. A deploy during the first 2 min of any
  queued e4x job is handled by the gates-only rule: it is allowed and checked for neutrality.

## Not verified

- Full 100-prompt runs (minutes extrapolated from 16 prompts).
- The DDPO r200 path on real checkpoints (not yet trained).
- The deploy waiter on the real cluster.
- The swap branch on ws3.
- A real kernel-OOM event.

## What this review did on the lab host

- Two SSH connections, more than 30 s apart.
- The first was read-only.
- The second created `/tmp/rev27a.*`: a candidate copy of p24.py, the spec, EXPECTED and new/gates.py, the harness, and
  the pytest basetemp. All of it was removed at the end.
- No Slurm submission. No live controller file was touched (pins re-read after the harness: unchanged). No job was
  signalled.

Locally, `dryrun.sh 27a` ran in a WSL `/tmp` folder, which was removed afterwards.
