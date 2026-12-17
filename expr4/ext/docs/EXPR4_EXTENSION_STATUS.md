# Expr4 extension: status (2026-12-17 06:20Z)

The remote controller runs everything below on its own (cron every 10 min). No Claude session is needed for it to keep running.

## Deployed
| Wave | When (UTC) | What | Review |
|---|---|---|---|
| 24a | 12-17 04:25 | queue-mode controller (FIFO at normal priority, at most 2 own jobs per GPU lane, `--deadline`, skips down/drained nodes; run.slurm skips the in-job courtesy yield only for queued items) + R01–R04 same-seed replicates of the formal runs (PREREG amendment A1) | independent, ADOPT |
| 24b | 12-17 06:16 | bundle `expr4_ext_v1` (manifest b1470b51…), 52 items `e4x_*`: XS_smoke, XS_smoke_train, X00–X08 (incl. X01b), T01–T30, T33–T40, X99a/X99b collect; plan end set to 2026-12-19T03:48Z (end of the 48-h authorization) | independent, ADOPT + delta 1 |

Slurm jobs 1615–1618 (R01–R04) were PENDING behind another user's earlier jobs at deploy time.

## Dependency gates (unchanged by design)
- **XS_smoke** (GPU inference smoke) gates X00–X07.
- **XS_smoke_train** (GPU training smoke) gates every T item and X08.
- **X00** only verifies the locally built D100. It checks the lock and the sha256 of every file, then caches reference features. D100: n = 100, built on CPU with the same `devset.build` code and the same HTDemucs weights as the formal data stage, then uploaded; all 103 files' sha256 verified.
- X07 waits for X05. X99a (collect) waits for X01; X99b waits for X06.
- If a smoke test FAILs, everything downstream stays WAIT, never FAIL. A reviewed retry `<id>_r1` unblocks it. Failure evidence stays in `ext/<ID>/STATUS.json` and in the controller logs.

## Not deployed / pending
- T31/T32 (LCB): not implemented.
- `ext_run.force_retry` has no CLI flag, so a T run that FAILs with force_required needs manual diagnosis.
- No collect is scheduled after the T items finish. Run X99b's handler again later, or deploy an `X99c` with a later `after`.
- The collect `publish/` scrubs `$EXPR4_ROOT` paths but not system paths such as `/usr/lib/python3*` inside tracebacks. Run a privacy scan before any GitHub sync.
- R01–R04 were submitted with the old Slurm deadline (2026-12-19T22:00Z), and users cannot change it. Every 24b item uses the new end.
- Nothing has run on a GPU yet, so every time estimate is unverified.

## Syncing results to GitHub (the cluster has no GitHub credentials)
1. Copy `$EXPR4_ROOT/ext/X99*_collect/` (benchmark CSV/JSON, `publish/`, CHECKPOINT_MANIFEST.csv) back to the laptop.
2. Privacy-scan it for YouTube ids, captions, absolute paths, user and host names, WAVs and checkpoints.
3. Commit it under `expr4/ext/results/`, push to this branch and verify the remote SHA.
4. Never include M3 weights, audio, the frozen candidate list or the Expr4 test or human-20 data.
