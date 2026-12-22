# Wave 28 estimate, rev 2 (GPU-hours, per-GPU ETA, milestones, cut options)

Rev 2 written 2026-12-22 ~11:45Z (19:45 TW) from the read-only live snapshot of 11:20Z (`live_snap_1120Z/`, plan
bf0c0746, SHA256SUMS OK, no HOLD file). Times are UTC with TW (UTC+8) in brackets. The calculator is `sim28.py`, a
replay of the controller. It replaces the serial sum of rev 1, which ignored the 900+ fillers (review P28 M3).

## 1. Facts used

- **Live at 11:20Z.** Lane 0: V1E nft_mean s43 running (since 11:15Z), s44 pending; V1D s42–44 and V1E s42 PASS.
  Lane 1 (ws2): an RSF filler running since 10:42Z, with a 20-h limit and an estimate of ≈ 400 min; an RSL filler pending.
  Lane 2 (ws3): V1E_TEST_s42 running. No other user's GPU job is in the queue.
- **Main lane-0 work still to run** (every item surely ends): V1E s43 (rest) + s44, P3E S5 ×7, P3E_TEST ×12.
  - P2_Q4 u600 / P2_LR are gate-stopped and never run.
  - The R03 / R04 `_r2` retries are "not needed" and never run.
- **READY lane-0 fillers (900+):** XM s42 ×2, REG_smoke, RUB_smoke_full. About 25 more become READY behind them
  (XM s43/s44, REG, RUB).
- **Measured (5090):**

  | run | minutes |
  |---|---|
  | 1.5 original NFT, 1×4, 200 u | 36.7–38.0 |
  | DDPO, 200 u | 39.7–41.5 |
  | P3E S5 | 66.9–68.6 |
  | P3E recipe u0–200 | ≈ 142 |
  | v1 original NFT | 42.0–43.5 (≈ 1.17 × 1.5) |
  | formal test, raw + EMA | ≈ 19–20 |
  | V1E nft_mean | ≈ 47 |

  ws3: one-record test ≈ 4 min, two-record test ≈ 7 min, listening ≈ 10.5 min for 300 clips.
- **Extrapolated (not measured):**
  - v1 P3E recipe ≈ 166 min (150–185) = 1.17 × 142.
  - MEANO = NFT + ~10 % for Audiobox scoring.
  - SFT runs = 1.5 Base times.
  - Fillers and lane-1 / lane-2 items without a measurement: their YAML `minutes_estimate`.
- **Controller (read from advance.py, live pins):**
  - A tick every 10 min (observed submit times hh:x7).
  - Items sorted by priority across lanes.
  - QUEUE_DEPTH 2 per lane (running + pending), max_active 5 in total.
  - Every job requests `gres=gpu:1`, at equal Slurm priority.
  - One GPU per node, so Slurm runs pending jobs FIFO.

## 2. GPU-hours (wave 28 only)

| card | items | point | range (×0.9 / ×1.15) |
|---|---|---|---|
| lane 0, RTX 5090 | 37 (5 smokes, 2 eval-only tests, 27 trainings, 3 tests) | **48.3 h** | 43.5–55.6 h |
| lane 2, ws3 RTX 5070 Ti | 35 (SFT_CAL, 27 tests, 7 listening) | **5.8 h** | 5.2–6.7 h |
| lane 1, ws2 (GPU job, light) | 10 (7 statistics, 3 MATRIX) | **0.8 h** | 0.8–1.0 h |

Lane-0 breakdown, as min each × n:
- smokes: 14 + 15 + 8 + 8 + 18
- W28B tests: 19 × 2
- SFT_NFT: 39 × 3
- SFT_R0/R1: 142 × 6
- SFT_DDPO: 42 × 3
- BASE_MEANO: 41 × 3
- W28B_TEST_MEANO: 10 × 3
- SFT_MEANO: 43 × 3
- V1_R0/R1: 166 × 6
- SFT_R2: 142 × 3

## 3. Schedule (simulated; deploy assumed 12/22 14:00Z, all jobs PASS)

- **Lane 0 (5090).**
  - Main work (priorities ≤ 120) fills both queue slots until it ends at ≈ **00:44Z 12/23 (08:44 TW)**.
  - Then the seven short wave-28 items run (≈ 1.7 h). They wait only for SFT_CAL / V1E_CAL, which end on ws3 within
    ~1 h of deploy.
  - Then the 27 trainings and 3 tests run back to back in priority order.
  - **No 900+ filler starts between the first and the last wave-28 lane-0 job.** After the barrier, every wave-28
    training is READY, and the queue (depth 2) always takes them before the fillers.
  - The fillers run after wave 28 (from ≈ 12/25 09:04 TW).
- **Lane 2 (ws3).**
  - SFT_CAL, the SFT Base test + listening and the CARD_* tests run right after deploy (≈ 1 h).
  - The main V1E_TEST / P3EL items go first when READY.
  - Each later test runs ≈ 10–20 min after its last training: the arm's own run, plus for R0 / R1 / R2 tests the
    partner run and the seed-42 pair.
- **Lane 1 (ws2).**
  - The wave-28 statistics (priority 300+) outrank the RSF / RSL fillers (987–996). Each waits at most for the lane-1
    jobs already queued.
  - Only CARD_STATS / W28B_STATS_ALG become READY early (12/23 morning), after the RSF filler's estimated end.

**Sensitivity to the deploy time.** If wave 28 is deployed after main lane-0 work ends, the fillers take the free slots
first:
- A deploy at 12/23 03:00Z (11:00 TW) lets 5 fillers (≈ 3.2 h) start before the first wave-28 training.
- Everything then shifts by ≈ +3.2 h (SFT core 12/24 07:51 TW, MATRIX_full 12/25 13:07 TW).
- **To avoid this, deploy before ≈ 12/23 06:30 TW.**

## 4. Milestones (point; range = low / high case)

| milestone | point | range |
|---|---|---|
| main lane-0 work ends | 12/23 08:44 TW | 07:23–10:45 TW |
| first wave-28 training starts | 12/23 10:25 TW | 08:54–12:41 TW |
| SFT core trainings (NFT, R0, R1, DDPO; 3 seeds) / tests | **12/24 04:40 / 04:52 TW** | 01:20–09:52 TW |
| SFT_STATS_CORE | 12/24 05:00 TW | 01:39–10:00 TW |
| F1 (BASE_MEANO + its 5090 tests) | **12/24 07:13 TW** | 03:37–12:36 TW |
| F2 (SFT_MEANO) trainings / tests | **12/24 09:22 / 09:32 TW** | 05:33–15:12 TW |
| MATRIX_core | **12/24 09:50 TW** | 05:58–15:31 TW |
| F3 / F4 (v1 P3E recipe) trainings / tests | **12/25 01:58 / 02:39 TW** | 12/24 20:30 – 12/25 10:50 TW |
| SFT_R2 trainings / tests | **12/25 09:04 / 09:19 TW** | 02:53–18:40 TW |
| MATRIX_full (end of wave 28) | **12/25 09:57 TW** | 03:46–19:18 TW |

## 5. Cut options (in the pre-registered cut order; a cut = a reviewed `hold_set` in a later spec)

| cut | items held | lane-0 time saved | new end of the last kept item |
|---|---|---|---|
| 1. SFT_R2 | SFT_R2 ×3, SFT_TEST_R2 ×3, LST_SFT_R2_s42, SFT_STATS_R2, MATRIX_full | 7.1 h (+ ~50 min lane 2) | F3 / F4 tests + MATRIX_v1p3 ≈ 12/25 03:00 TW |
| 2. F3 / F4 (always with cut 1) | + V1_R0/R1 ×3, V1_TEST_R0/R1 ×3, LST_V1 ×2, V1_STATS_P3, MATRIX_v1p3 | +16.6 h (23.7 h total) | MATRIX_core ≈ 12/24 09:50 TW |

- **Never cut:** a core seed (SFT NFT / R0 / R1 / DDPO, F1 / F2) or a formal test100.
- **Cut 2 must hold the SFT_R2 trainings too.** Lane 2 tests R2 after v1, so holding F3 / F4 alone would leave the R2
  tests waiting.

## 6. Not modelled / caveats

- **Failures and retries:**
  - A smoke or calibration FAIL makes its dependants fail fast. This shortens the schedule.
  - A REVIEW / MISSING end stops the lane-2 chain until someone looks.
- **Other users' GPU jobs.** None were queued at 11:20Z; any that appear take their FIFO turn.
- **Extrapolated times:** the v1 P3E time and the YAML estimates of the fillers and lane-1 items.
- **Rejected option:** training SFT_NFT / SFT_DDPO on ws3 in its idle hours (it would save ≈ 4 h on lane 0). The user
  reserved the third GPU for inference / evaluation, and it would add a card confound across seeds. Re-tuning LR / CFG /
  steps is also excluded (no new sweep).
