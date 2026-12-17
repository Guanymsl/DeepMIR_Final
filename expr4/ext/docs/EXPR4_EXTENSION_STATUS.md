# Expr4 extension: status (2026-12-17 15:30Z)

The remote controller runs everything below by itself (a cron tick every 10 minutes). No Claude session or user needs to be online.

## Authorization
- **2026-12-17 (user, formal update):** the 48-hour window and the controller's global deadline are removed.
- **The controller stops only when** every authorized item is done or in a terminal state it cannot resolve itself, when the user asks it to stop, or when a safety, authorization or system issue needs a person.
- **On a stop request:** a HOLD file stops new submissions. Queued and running jobs are handled as the user says at that time.

## Deployed waves
| Wave | When (UTC) | What | Review |
|---|---|---|---|
| 24a | 12-17 04:25 | queue-mode controller + R01–R04 same-seed replicates of the formal runs (PREREG amendment A1) | independent, ADOPT |
| 24b | 12-17 06:16 | bundle `expr4_ext_v1` (b1470b51…), 52 items `e4x_*`: XS_smoke, XS_smoke_train, X00–X08 (incl. X01b), T01–T30, T33–T40, X99a/X99b collect | independent, ADOPT + delta |
| 24c | 12-17 07:22 | `plan.end` → 2099-12-31T23:59:59+08:00, a no-deadline sentinel (no code change; Slurm accepts it); bundle `expr4_ext_v2` (326e06e8…) adds **X99c, the final collect**: it runs once all 48 experiment items have ended PASS or FAIL; collect `publish/` path / user / host scrub | independent, ADOPT |
| 24d | 12-17 07:23 | reviewed retries `e4x_R0{1..4}_*_r2`: a retry runs only after its base has a terminal record that is not PASS, e.g. dropped by its submission-time Slurm deadline; it is never run after a base PASS, so no run is duplicated | independent, ADOPT |
| 24e | 12-17 13:15 | user decision: `e4x_XS_smoke_train` lane 1 → 0 (RTX 5090) while ws2 is down*; only the lane changes; its measured VRAM limits (≤ 15.0 / 15.5 GB) still guard the 16 GB card | independent, ADOPT |
| 24f | 12-17 15:04 | user authorization: the 27 lane-1 training variants (T01, T03, T05–T08, T11, T13–T18, T21, T22, T25–T28, T33–T40) move to lane 0 (RTX 5090); only the lane changes; X01b, R01, R02 stay on the RTX 5070 Ti | independent, ADOPT |
| 24g | 12-17 15:29 | PREREG amendment A2, bundle `expr4_ext_v3`: T41 / T42 (NFT reference coefficient 0 / 1e-3), T43–T45 (training timesteps per clip: NFT 16, DDPO 8, NFT 8), X09_rep_evd (EVD of R03 / R04; new `rep:` model spec); all lane 0 | independent, ADOPT |

There are 61 `e4x` items in all, reserving 6605 GPU-minutes (each job keeps its own TimeLimit). The GPU budget cap is 1,000,000 minutes, so it is not a constraint.

## Progress (13:14Z, controller records)
PASS: R03, R04 (5090 replicates), XS_smoke, X00, X01, X02, X03, X04, X05. Running: X06. Queued: X99a; R01/R02 (ws2 down).

## Gates and waiting behaviour
- **Gates:**
  - XS_smoke gates X00–X07.
  - XS_smoke_train gates every T item and X08.
  - X07 waits for X05.
  - X99a waits for X01; X99b waits for X06; X99c waits for all 48 items to end.
- **Waiting, never giving up:**
  - The controller never submits to a node whose Slurm state is down, drained or not responding (`*`).
  - Items on such a lane wait until Slurm shows the node as available again.
  - Queued jobs keep normal priority, with at most 2 of ours per GPU lane and 4 in all.
- **Failures:**
  - A FAILed smoke test leaves every item downstream of it waiting (WAIT), not FAIL.
  - A reviewed retry `<id>_rN` unblocks them.
  - All failure evidence stays in `ext/<ID>/STATUS.json` and in the controller logs.

## Known limitations
- **R01–R04 deadline:** these jobs (Slurm 1615–1618) were submitted with `--deadline 2026-12-19T22:00Z`, and users may not change it (scontrol: permission denied). If Slurm drops them, the 24d retries take over.
- **ws2 is down:** ws2 (RTX 5070 Ti) and ws3 are not responding. Since 24f every training item runs on the RTX 5090; only the 5070 Ti-specific items X01b, R01 and R02 wait for ws2. X99c (final collect) waits for X01b; X99b (priority 99) runs after every 5090 item and is not blocked by ws2.
- **No automatic DONE:** 17 old plan items never get a record, so the controller does not mark itself DONE. Once the research ends it keeps ticking without submitting anything, until HOLD or DONE is written.
- **X99c can stall:** it waits whenever an upstream item never launches (for example because its smoke FAILed), and stops if one ends REVIEW. It does not wait for R01–R04.
- **Collect scrub gaps:** paths right after `:` or `-` (e.g. `key:/home/x`) are not scrubbed, and the benchmark CSV/JSON and checkpoint manifest sit outside `publish/`. Always privacy-scan before a GitHub sync.
- **Not pushed to GitHub:** `ext/collect.py` (24c version) and its test contain the cluster's host-name pattern, so they are on the cluster bundle only. Push them after the pattern comes from an environment variable.
- **Not implemented:** T31/T32 (LCB). There is also no CLI flag for `ext_run.force_retry`.
- **No GPU run yet:** nothing has run on a GPU, so all time estimates are unverified.

## Syncing results to GitHub (the cluster has no GitHub credentials)
1. Copy `$EXPR4_ROOT/ext/X99*_collect/` (benchmark CSV/JSON, `publish/`, CHECKPOINT_MANIFEST.csv) to the laptop.
2. Privacy-scan it for YouTube ids, captions, absolute paths, user and host names, WAVs and checkpoints.
3. Commit it under `expr4/ext/results/`, push to this branch and verify the remote SHA.
4. Never include M3 weights, audio, the frozen candidate list, or the Expr4 test or human-20 data.
