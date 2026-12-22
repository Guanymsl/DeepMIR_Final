# Wave 29 estimate (build folder; not committed)

## Rev 1b (current): all on lane 1, one chain behind the core barrier

GPU-h are unchanged: s42 3.60 (budget 3.6); conditional 6.78 (probe 0.25 + replication 6.53; budget 8.4).

Replay ETA (snapshot 12:22Z, every job PASS; a deploy at any time up to about 02:30Z on 12/23 gives the same times; UTC, TW = +8):

| milestone | point | low (×0.9) | high (×1.15) |
|---|---|---|---|
| first wave-29 job (CTL_s42) | 12/23 02:37Z | 01:07Z | 04:47Z |
| s42 trainings done | 05:07Z | 03:33Z | 07:43Z |
| s42 gates done (ANY) | 06:38Z | 05:07Z | 09:58Z |
| probe done | 07:02Z | 05:30Z | 10:24Z |
| all wave-29 done (with replication) | 14:19Z | 12:47Z | 19:40Z |

Effect on existing items: 0 of 155 replayed existing items end later in all three cases, fillers included.
The next lane-1 core item after the wave-29 window is SFT_STATS_CORE (replayed start 12/23 20:47Z).

## Rev 1 (superseded; soft ordering, evaluations on lane 2)


Snapshot 2026-12-22 12:22Z (read-only), replay `sim29.py`, deploy assumed 14:00Z (18:00Z gives the same training /
gate ETAs). Every simulated job is assumed to PASS, so the conditional replication runs; this is the latest case.

## 1. Measured durations used

| what | measured | source |
|---|---|---|
| 1.5 original NFT 200 u + EVD, ws2 | 2382 s (39.7 min), peak 10.9 / 16 GB | P2_WS2_strong STATUS |
| same recipe, c = 0.3, 5090 | 2226 s incl. EVD 201 s | P2_REF_dose03_s42 STATUS |
| D100 gen_eval 200 clips, 5070 Ti | 399 / 401 s | P2_VAR, P2_WS2_rep |
| D100 gen_eval 300 clips, ws3 | 577 / 621-644 s | X01b, P3EL |
| refdev_unified (DriftBank) on 5070 Ti | 299 s, 10.9 GB | refdev_unified STATUS |
| RSL 125 u on ws2 | ≈ 1590 s | P2_RSL STATUS |
| RSF_p8bstd on ws2 | ≈ 9650 s (s42) | P2_RSF STATUS |

These are estimates, not measured: BASEF (25 min = 800 single-clip rollouts × ≈ 1.6 s + load) and the gate (12 min =
Audiobox, features and MuQ on 600 clips, plus the bootstrap with B = 2000). MuQ on lab CPU took 36 s for 3 clips
including model load.

## 2. GPU-h against budget

| block | GPU-h | budget |
|---|---|---|
| s42 certain (3 trainings, BASEF, 4 evaluations, 3 gates) | 3.60 | 3.6 |
| probe | 0.25 | (conditional) |
| replication s43 + s44 | 6.53 | (conditional) |
| conditional total | 6.78 | 8.4 |
| all | 10.38 | 12.0 |

## 3. ETA (UTC; TW = +8)

| | lane 1 (chosen) | lane 0 alt. |
|---|---|---|
| first training | 12/22 18:10Z | 12/25 18:53Z |
| s42 trainings done | 12/22 20:42Z | 12/25 20:53Z |
| s42 gates (FOA / LAG / ANY) | 19:59Z / 21:09Z / 21:18Z | 12/25 20:39 / 21:19 / 21:28Z |
| probe | 12/22 14:56Z | same |
| replication trainings done | 12/23 00:57Z | 12/26 00:53Z |
| all wave-29 done | 12/23 01:19Z (low 00:07Z, high 03:50Z) | 12/26 01:19Z (high 12/26 14:20Z) |

## 4. Effect on existing items (lane-1 placement; replay with vs without wave 29)

- 19 of 155 replayed existing items end later. The biggest moves:

| item | end moves by |
|---|---|
| P3E_MATCHED | +72 min |
| P3E_CK_R3_s42_S5 | +63 min |
| P3E_TEST_STATS_s42 | +50 min |
| P3E_CK_R3_s44_S5 | +35 min |
| P3E_TEST_STATS_s43 | +31 min |
| P3E_TEST_STATS_s44, FIGS_P3E, CARD_STATS | +20 min each |
| RSL items | ≤ 9 min |

- No wave-28 lane-2 item moves. The last existing item (lane 0, 12/25 18:53Z) does not move.
- Cause: priority is a soft ordering and the controller is non-preemptive. A wave-29 job that is running or queued
  (depth 2) is ahead of an existing lane-1 item that becomes ready later.
