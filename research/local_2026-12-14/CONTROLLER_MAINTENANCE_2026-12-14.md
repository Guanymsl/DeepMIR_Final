# Experiment controller maintenance, 2026-12-14 (public summary)

Scope: the single Slurm controller that submits the Temporal DiffusionNFT fairness experiments (one cron tick every
10 minutes; it remains the only formal submitter). Host names, paths and account details are omitted here; the full
record with hashes, diffs and rollback scripts is kept with the controller.
Lanes: lane 0 = RTX 5090 node, lanes 1–2 = RTX 5070 Ti nodes.

## Bugs found (evidence: Slurm logs of three jobs that ended seconds after start, byte-identical)
1. **Missing `USER` under cron.** The in-job resource guard read `os.environ["USER"]`; cron sets no `USER` and the
   batch job inherits the cron environment, so the guard raised `KeyError` and the wrapper reported the crash as
   "yielding to waiting users" (exit 3). No model was launched in any of the three jobs.
2. **Whole-node idle requirement.** The controller only submitted to a node reported fully `idle`, so our own CPU-only
   evaluation jobs blocked GPU experiments. The cluster (cons_tres, CR_CORE_MEMORY, no oversubscription) and the lab
   manual allow CPU and GPU jobs to share a node.

## Fix (two phases, same controller and cron entry; no second executor)
- **Phase 1 (resources):** owner = `USER` → `SLURM_JOB_USER` → passwd entry. A GPU slot requires node state IDLE/MIXED
  without flags, GRES `gpu` in use = 0 and no running GPU job on the node, ≥ 6 free CPUs and ≥ 22 528 MB free memory;
  unparsable output fails closed. Any pending job of another user still makes the controller yield. Own pending
  jobs only count as competing unless they are pinned elsewhere, start (BeginTime) after now + job length + 15 min,
  or are unpinned CPU-only dependency jobs. All checks are repeated under the submission lock, together with a
  same-name queue check, the existing ticket check and a new "one active job per lane" check. Guard exit 3 = yield,
  any other non-zero = error (exit 4). sbatch arguments unchanged (`--nice=10000`, 1 GPU, 6 CPUs, 22 GB).
- **Phase 2 (one infrastructure retry each for the three dead tickets):** the reviewed launchers hard-code the job
  name, so each retry launcher is the reviewed launcher with only the quoted job name replaced (exactly one
  occurrence; every other bundle file byte-identical), re-verified at every tick. Seed, the 0.05 stability guard and
  the evaluation cohort are unchanged; the original attempt must be terminal without a result; the failure log is
  pinned by SHA-256 and must belong to that job; one retry per ticket. The retry review is recorded as written by
  Claude (not as the original reviewer).
- **Budget:** reservations are counted per submission and were not refunded: 545 of 1440 minutes reserved after the
  retries (350 of them by the failed attempts). The user later raised the cap to 1650 (2026-12-14).

## Verification
- Unit tests with Slurm stubs (resource parsing, BeginTime/dependency/CPU-only cases, lock contention, query failure,
  duplicate submission, retry authorization incl. tampered bundles/logs): all pass on the cluster Python.
- Dry run of both phases on a temporary copy of the live controller with real `squeue`/`scontrol` and intercepted
  `sbatch`; the predicted submissions matched the next real tick.
- Real Slurm acceptance: the next tick submitted the A1 continuation (lane 0) and the corrected A2 smoke (lane 1);
  both reached training on the GPU; the A2 smoke passed its built-in acceptance (max transition KL 0.00095 ≤ 0.05,
  24 paired prompts). A later tick correctly refused a second job on an occupied lane. A pre-existing job with a
  future BeginTime was not affected.
- Independent review (separate Claude agent): PASS-WITH-ISSUES, no critical findings; one major issue (rollback
  order could restore a stale checksum list) fixed: rollbacks now set HOLD first, recompute the checksum rows of the
  restored files, refuse the wrong order and leave HOLD for a human to clear; tested on a temporary copy. Nine minor
  issues are recorded (e.g. retry outputs carry a `_retry1` suffix; the retry ticket inherits the original reviewer
  field and additionally records `retry_authorized_by: Claude`).

## Rollback
Phase 2 first, then phase 1; each script pauses the controller (HOLD), restores the files from the timestamped backup,
recomputes their checksum rows and leaves HOLD in place until a human removes it.

## Later (same day)
The user authorized Claude-written launchers gated by an independent Claude-agent review (recorded as reviewer
`Claude-independent`, never as Codex). The first such launcher is the DDPO learning-rate screen; see NEXT_ACTIONS.md.

## Phases 3 and 4 (same day, after the user's authorization)
- **Phase 3:** review gate for Claude-written launchers, budget, DDPO learning-rate screen.
  - A launcher written by Claude is admitted only with an independent Claude-agent review, recorded as `Claude-independent`.
  - The review report itself must start with `DISPOSITION: ADOPT`, list all six checks (math, code, literature, dataset, safety, resume) as PASS, and name the bundle hash. Codex reviews are unchanged.
  - The DDPO screen waits for an accepted A1 continuation.
  - Fairness cap 1440 → 1650 GPU-min (user-approved).
  - Two DDPO screen items: 1e-4 and 6e-4, 320 updates, RTX 5090 only, 100 min each.
  - The first launcher version was rejected: it mixed GPU types with the existing 3e-4 point, and the gate did not read the report verdict. The fixed version was adopted.
- **Phase 4:** D1 real-gradient diagnostic.
  - The controller accepts a reviewed `d1_block_gram` diagnostic outcome under its own contract: no parameter updates, verified input checkpoint, and exact-identity reconstruction error ≤ 0.05. The training-outcome contract (0.05 stability guard) is unchanged.
  - Diagnostic minutes are charged to a separate finite cap (150 GPU-min), and diagnostic launches count as active jobs.
  - Three 40-min items: seed-45 init, A3@2560 and A6@2560, all on the RTX 5070 Ti card type.
  - The first launcher version was rejected: a module was hash-checked in one location but imported from another because of the search-path order. The fixed version imports only from the pinned snapshot, asserts it and records it.
- **Tests:** controller test suites and the D1 unit test (run under the controller's real module search path) pass. Dry runs were made on a temporary copy of the live controller.
- **Rollback:** each phase has a rollback script. Phase 4 rolls back before phase 3; each script sets HOLD and leaves it for a human.

## Phase 5 (same day): D1-ext larger-sample diagnostic, and one incident
- **Phase 5:** one plan item is added (plan.json only).
  - The item is a D1-ext real-gradient diagnostic at A3@2560: up to 48 prompt groups, 30 min on an RTX 5070 Ti, charged to the existing 150-min diagnostic cap, so no new budget.
  - Gram matrix: exact within each group, CountSketch across groups. Bias and error were validated against the exact Gram on the D1 files.
  - The controller code (advance, gates, run_job) is unchanged.
  - The launcher passed an independent Claude-agent review (ADOPT, all six checks PASS).
  - The confirmatory predictions were pre-registered before any D1-ext data existed (`real_gradient_d1/D1X_PREREG.md`).
- **Incident (caused by Claude):** a post-deploy check ran the controller from a temporary copy without stubbing the job-submission command, and that copy submitted one real job.
  - The job failed immediately (0 s runtime) because the copy had already been deleted.
  - No GPU time was used, nothing was written outside the copy, and the job does not appear in the controller's ledger, so no budget was charged.
  - The job's log was lost with the copy; the scheduler's record of the job is kept.
  - The next real controller tick behaved correctly.
  - Rule adopted: check by reading the controller state after a real tick, or stub the submission command first.

## Phase 6 (same day): same-LR A3/A6 long pairs on the RTX 5090
- **Change:** two plan items, seeds 43 and 44. Each is an A3 + A6 pair at the standard rate 1e-5, 2560 samples per arm, milestones at 640/1280/1920 samples, on the RTX 5090. Reservation: 275 min per item. plan.json is the only file changed; advance, gates and run_job are unchanged.
- **Why the 5090:** the placeholder long pairs were planned for the RTX 5070 Ti lanes. Measured NFT speed there (16 s/update) means one pair needs about 341 min of training, which does not fit a 320-min slot. On the 5090 (10.3 s/update) a pair fits in 275 min, on the same card type as the existing formal pairs.
- **Learning rate:** the fairness protocol asks for both a same-LR and a per-method-best-LR comparison. A per-method selection by the protocol's own rule (320 + 640 updates per LR point) does not fit the approved budget, and the existing 160-update screens are exploratory. So these pairs are the same-LR comparison, and the tuned comparison remains open. The rate was fixed before the low-LR screen result existed.
- **Review:** an independent Claude agent reviewed the launcher: ADOPT, all six checks PASS. One finding was fixed before deploy: the reservation was raised from 260 to 275 min because the time check had too little slack. Another finding was accepted as a fail-closed risk: on a much slower card the second arm would be refused, at the cost of the reservation.
- **Checking:** done by reading the controller state after the next real tick, not by running a copy. Both items were accepted and wait only for the lane, behind the DDPO screens. The reserved evening job runs on a different node, so it is not affected; the courtesy rule would protect it otherwise.
- **Budget:** 785 reserved + 200 (DDPO screens) + 550 = 1535 of 1650.
- **Rollback:** a rollback script restores the previous plan.json and leaves HOLD set.

## Phase 7 (same day): D1-ext at a second checkpoint (A6 after 2560 samples)
- **Change:** one plan item, the D1-ext diagnostic at the archived seed-45 A6 checkpoint. 30 GPU-min on an RTX 5070 Ti, no parameter updates. plan.json is the only file changed.
  - The launcher bundle is the phase-5 one plus only the registration of this checkpoint, and one extra test. The analysis core is byte-identical.
- **Why:** the confirmatory D1-ext findings so far come from one checkpoint (A3 after 2560 samples). The predictions for the second checkpoint were registered before deployment and before any data (`real_gradient_d1/D1X_A6_PREREG.md`).
- **Budget:** the diagnostic cap stays 150. Reserved: 110 + 30 = 140. An older 40-min diagnostic item is kept in the plan as a record and is now blocked by the cap. The fairness budget is not touched.
- **Review:** an independent Claude agent reviewed the bundle and the plan change: ADOPT, all six checks PASS.
  - Its main finding was about scheduling: the old item could have run first and blocked the new one. To avoid that, the deploy was timed so that the new item's node was free and the old item's node was busy.
- **Checking:** done by reading the controller state after the next real tick. The new item was submitted, and the old one is held by the cap.
- **Rollback:** a rollback script restores the previous plan.json and leaves HOLD set.

## Phase 8 (same day, deployed 16:30 Taiwan time): R0-body factorial and D1b
- **User approvals (about 16:10):**
  - fairness cap 1650 -> 2130 (+480 GPU-min for the R0-body / BA-TNFT factorial);
  - diagnostic cap 150 -> 195 (D1b);
  - a conditional 300 GPU-min confirmatory budget, usable only if R0-body passes `rm_robustness/FACTORIAL_PREREG.md` section 5.
- **Change:** plan.json only, with four items:
  - factorial seed 46 (R0A6, RTX 5070 Ti, 210 min);
  - factorial seed 42 (R0A3 + R0A6, RTX 5090, 270 min, after the long pairs);
  - D1b at A3@2560 (30 min) and A6@2560 (25 min), each re-running D1-ext with the generated audio kept for evaluator-side scoring.
  - The controller code (advance, gates, run_job) is unchanged.
- **Reuse:** the factorial trains only the missing R0-body cells. The original-RM A3 / A6 cells are existing 2560-sample runs with the same seed and GPU model, verified against their configs and source hashes before launch.
- **Review:** two independent Claude agents (not Codex), one per launcher. Both ADOPT, all six checks PASS, with 7 and 6 MINOR findings.
  - The shared finding: the superseded, never-run 40-min diagnostic item could use the raised cap. Its review file was moved aside, not deleted, so it can no longer start.
  - The analysis-plan findings were fixed in dated addenda before deployment and before any R0-body or D1b data existed (FACTORIAL_PREREG section 7, D1B_DESIGN 16:27 addendum).
- **Checking:** done by reading the controller state after the next real tick (08:37 UTC):
  - factorial seed 46 was submitted;
  - factorial seed 42 and D1b-A3 wait for their lanes;
  - D1b-A6 waits for free CPU / memory on its node;
  - the old item reports "requires reviewed launcher".
- **Budget:** fairness 985 + 550 (long pairs) + 480 = 2015 of 2130; diagnostic 140 + 55 = 195 of 195.
- **Rollback:** a rollback script restores the previous plan.json, puts the old item's review back, and leaves HOLD set.

## Phase 9 (same day, deployed 17:40 Taiwan time): T3 drift-matched A6
- **User approval (about 17:00):** +260 GPU-min for the drift-matching experiment. The fairness cap goes 2130 -> 2390.
- **Change:** plan.json only. One item runs on the RTX 5090 after the seed-42 factorial job: seed 42, 260 min. It trains two new A6 cells with the standard training code and then generates a four-arm paired panel. The two cells are:
  - PDA6: a dual-controlled reference coefficient (constrained NFT);
  - DMA6: lr 6.3e-6.
  - The controller code (advance, gates, run_job) is unchanged.
- **Review:**
  - The first independent Claude review (not Codex) REJECTED the launcher on two design points: the DMA6 learning-rate derivation, and a missing lower bound on the PDA6 success window.
  - Both were fixed and the analysis rules were tightened, all before any T3 data existed (`rm_robustness/update_scale/T3_PREREG.md` sections 7–9).
  - The second review ADOPTED it with all six checks PASS.
  - The rejected review is kept as a record and is not installed.
- **Checking:** done by reading the controller state after the next real tick (09:47 UTC). The new item passed its review gate and is waiting for its lane. Nothing else changed.
- **Budget:** fairness 2275 of 2390 planned.
- **Rollback:** a rollback script restores the previous plan.json and leaves HOLD set.

## Phase 10 (same day, deployed 18:14 Taiwan time): seed-46 replications on the idle RTX 5070 Ti
- **User instruction (about 17:50):** fill the idle lab GPUs. It came with an external review that asked for a second T3 training seed and a complete seed-46 R0-body 2x2. The fairness cap goes 2390 -> 3055.
- **Change:** plan.json only. Three seed-46 items on the RTX 5070 Ti lane:
  - T3 PDA6 (dual-controlled reference coefficient, target = the seed-46 A3 control's final drift 7.7e-4);
  - T3 DMA6 (lr 4.9e-6);
  - the missing R0A3 cell of the seed-46 factorial.
  - Each job trains one cell and generates a paired panel with the archived seed-46 A3/A6 controls.
  - The controller code (advance, gates, run_job) is unchanged.
- **Review:**
  - An independent Claude review (not Codex) ADOPTED both launchers with all six checks PASS.
  - Its minor analysis points were added to the pre-registrations before any seed-46 T3 or R0A3 data existed (`rm_robustness/update_scale/T3_PREREG.md` section 10; `rm_robustness/FACTORIAL_PREREG.md` section 7.10).
  - Before the review, a separate fairness audit corrected the launcher docstrings about which code version trained the reused controls. No code changed.
- **Checking:** done by reading the controller state after the next real tick (10:17 UTC). All three items passed their review gates and are waiting for their lane.
- **Budget:** fairness 2940 of 3055 planned.
- **Rollback:** a rollback script restores the previous plan.json and leaves HOLD set.

## Phase 11 (same day, deployed 18:34 Taiwan time): zero-update measurement job
- **Why:** the external review of the 17:35 report asked for two things:
  - a true-A0 common benchmark;
  - a reference-deviation panel on fixed common states, so that different methods' rollout distributions do not confound the comparison.
  - The user's instruction to fill the idle GPUs covers it. The fairness cap goes 3055 -> 3165.
- **Change:** plan.json only. One item runs on the RTX 5070 Ti lane before the seed-46 T3 jobs. It trains nothing. It runs:
  - two paired development panels (seeds 46 and 42) with arms A3, A6 and A0. A0 is the untrained model: every LoRA B is set to zero, so the LoRA update is exactly zero;
  - the fixed-state reference deviation of 67–68 archived checkpoints on 128 common states. The states come from untrained-model rollouts, with fixed timesteps and noise.
  - The controller code (advance, gates, run_job) is unchanged.
- **Review:** an independent Claude review (not Codex) ADOPTED it with all six checks PASS. Its two major points concerned the analysis plan; both were fixed before any data existed (`rm_robustness/MEASUREMENT_PREREG.md` section 7).
- **Checking:** done by reading the controller state after the next real tick (10:37 UTC). The item passed its review gate and is waiting for its lane, ahead of the three phase-10 items.
- **Budget:** fairness 3050 of 3165 planned.
- **Rollback:** a rollback script restores the previous plan.json and leaves HOLD set.


**Phase 11 outcome (added 20:50 Taiwan time):** the measurement job passed after about 16 minutes (planned slot 110). Results: `rm_robustness/MEASUREMENT_RESULTS.md`. The fixed-state comparison of A6 and A3 has 19 paired seeds, not the 20 written earlier: the launcher's run list lacks one seed's A3 run.

## Phase 12 (same day, deployed 20:42 Taiwan time): placement only
- **Why:** one RTX 5070 Ti lane was idle for the night while the other had three seed-46 jobs queued in series.
- **Change:** plan.json only. The already-reviewed drift-matched DMA6 seed-46 job moves from the first to the second RTX 5070 Ti lane. Budget, launchers, reviews and controller code are unchanged. The job id keeps its old "lane1" label.
- **Pre-registration:** T3 requires only the card type; the move is recorded in `rm_robustness/update_scale/T3_PREREG.md` section 12 before any T3 data existed.
- **Review:** an independent Claude review (not Codex): ADOPT WITH FIXES, no major finding; the fixes (expected-hash file, pre-registration note, speed check, header wording, extra pins) were applied before deployment.
- **Checking:** the next real tick (12:47 UTC) submitted the job on the second lane; the other two lanes' jobs were unchanged; all three GPUs are in use.
- **Rollback:** a rollback script restores the previous plan.json and leaves HOLD set.
