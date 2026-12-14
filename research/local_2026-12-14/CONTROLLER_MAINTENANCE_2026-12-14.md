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
