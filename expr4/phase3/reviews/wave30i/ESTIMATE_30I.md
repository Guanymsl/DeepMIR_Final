# Wave 30i ETA estimate (schedule replay; not a measurement)

Replay tool `sim30.py` (build folder, not committed): the sim28 / sim29 controller model extended to four lanes. It ticks every 10 min (submits at hh:x7) and launches in priority order. An item is READY when every `after` dependency has passed and every `after_ended` dependency has ended. Each lane holds at most QUEUE_DEPTH = 2 controller jobs, and the total is capped by max_active. Each node runs one GPU job at a time, FIFO in Slurm. **Every simulated job ends PASS**, so wave-29 replication counts as running: this is the late case for wave 29.

Inputs:
- Live state from the read-only snapshot 2026-12-22 **16:10:27Z**: plan `320a43de…`, 163 unended unheld items.
  - Running: `P3E_R2_s44_S5` on lane 0 and `P2_RSL_lr2e4_s43` on lane 1.
  - Pending: `P3E_R3_s42_S5` and `P3E_CK_R2_s43_S5`.
- Durations: measured STATUS elapsed times of the same recipe or handler where they exist, otherwise YAML estimates. The low and high cases scale every duration by ×0.9 and ×1.15.
- The 4-card cases assume deploy at the snapshot time. A later deploy shifts only the lane-3 rows (the qualification takes about 30 min); every other row is unchanged.

Scenarios:
- **3-card now:** the live plan (max_active 5).
- **4-card 30i infra only:** lane 3, max_active 6 and the two qualification items.
- **4-card 30i proposed:** infra plus the XM `priority_set` (fillers only).
- **Hypothetical:** additionally moves the 12 wave-28 original-recipe trainings (SFT_NFT, SFT_DDPO, BASE_MEANO, SFT_MEANO × s42/43/44) and the 6 XM trainings to lane 3 after qualification, at ×1.067 duration (5070 Ti vs 5090, DDPO b04 2551 s vs 2391 s). **Not part of 30i.** It would need a user-approved prereg amendment and a lane mechanism that p24 does not have.

### point (measured durations), Taiwan time (UTC+8)

| milestone | 3-card now | 4-card 30i infra only | 4-card 30i proposed (+XM priority) | hypothetical: + W28 orig-recipe and XM on ws4 (needs prereg amendment) | saved by proposed | saved by hypothetical |
|---|---|---|---|---|---|---|
| P3E test stats s42/s43/s44 (all) | 12/23 08:38 | 12/23 08:38 | 12/23 08:38 | 12/23 08:38 | 0 | 0 |
| P3E figures + matched + same-card (FIGS_P3E, P3E_MATCHED, CARD_STATS) | 12/23 08:51 | 12/23 08:51 | 12/23 08:51 | 12/23 08:51 | 0 | 0 |
| W29 s42 gates (W29_GATE_ANY_s42) | 12/23 14:28 | 12/23 14:28 | 12/23 14:28 | 12/23 14:28 | 0 | 0 |
| W29 all (replication included) | 12/23 22:09 | 12/23 22:09 | 12/23 22:09 | 12/23 22:09 | 0 | 0 |
| W28 SFT core stats (SFT_STATS_CORE) | 12/24 04:50 | 12/24 04:50 | 12/24 04:50 | 12/24 01:40 | 0 | +3.2 h |
| W28 F1/F2 MEANO stats | 12/24 09:30 | 12/24 09:30 | 12/24 09:30 | 12/24 02:10 | 0 | +7.3 h |
| W28 F3/F4 v1 P3E-recipe stats (V1_STATS_P3) | 12/25 02:40 | 12/25 02:40 | 12/25 02:40 | 12/24 18:20 | 0 | +8.3 h |
| W28 SFT R2 stats (SFT_STATS_R2) | 12/25 09:20 | 12/25 09:20 | 12/25 09:20 | 12/25 01:10 | 0 | +8.2 h |
| W28 end (MATRIX_full) | 12/25 09:47 | 12/25 09:47 | 12/25 09:47 | 12/25 01:37 | 0 | +8.2 h |
| XM DDPO s42 | 12/25 10:12 | 12/25 10:12 | 12/25 09:33 | 12/23 02:11 | +0.7 h | +56.0 h |
| XM DDPO s42+s43+s44 | 12/25 19:58 | 12/25 19:58 | 12/25 11:32 | 12/23 04:59 | +8.4 h | +63.0 h |
| XM all six | 12/25 19:58 | 12/25 19:58 | 12/25 19:58 | 12/23 04:59 | 0 | +63.0 h |
| ws4 qualification (W30I_*) | - | 12/23 00:39 | 12/23 00:39 | 12/23 00:39 | - | - |
| all done (last item end) | 12/26 01:46 | 12/26 01:46 | 12/26 01:46 | 12/25 13:35 | 0 | +12.2 h |

### low (x0.9), Taiwan time (UTC+8)

| milestone | 3-card now | 4-card 30i infra only | 4-card 30i proposed (+XM priority) | hypothetical: + W28 orig-recipe and XM on ws4 (needs prereg amendment) | saved by proposed | saved by hypothetical |
|---|---|---|---|---|---|---|
| P3E test stats s42/s43/s44 (all) | 12/23 07:47 | 12/23 07:47 | 12/23 07:47 | 12/23 07:47 | 0 | 0 |
| P3E figures + matched + same-card (FIGS_P3E, P3E_MATCHED, CARD_STATS) | 12/23 08:00 | 12/23 08:00 | 12/23 08:00 | 12/23 08:00 | 0 | 0 |
| W29 s42 gates (W29_GATE_ANY_s42) | 12/23 13:27 | 12/23 13:27 | 12/23 13:27 | 12/23 13:27 | 0 | 0 |
| W29 all (replication included) | 12/23 21:07 | 12/23 21:07 | 12/23 21:07 | 12/23 21:07 | 0 | 0 |
| W28 SFT core stats (SFT_STATS_CORE) | 12/24 01:59 | 12/24 01:59 | 12/24 01:59 | 12/23 23:19 | 0 | +2.7 h |
| W28 F1/F2 MEANO stats | 12/24 06:09 | 12/24 06:09 | 12/24 06:09 | 12/23 23:49 | 0 | +6.3 h |
| W28 F3/F4 v1 P3E-recipe stats (V1_STATS_P3) | 12/24 21:39 | 12/24 21:39 | 12/24 21:39 | 12/24 14:09 | 0 | +7.5 h |
| W28 SFT R2 stats (SFT_STATS_R2) | 12/25 03:39 | 12/25 03:39 | 12/25 03:39 | 12/24 20:19 | 0 | +7.3 h |
| W28 end (MATRIX_full) | 12/25 04:06 | 12/25 04:06 | 12/25 04:06 | 12/24 20:46 | 0 | +7.3 h |
| XM DDPO s42 | 12/25 04:24 | 12/25 04:24 | 12/25 03:49 | 12/23 02:02 | +0.6 h | +50.4 h |
| XM DDPO s42+s43+s44 | 12/25 13:14 | 12/25 13:14 | 12/25 05:36 | 12/23 04:34 | +7.6 h | +56.7 h |
| XM all six | 12/25 13:14 | 12/25 13:14 | 12/25 13:12 | 12/23 04:34 | 0 | +56.7 h |
| ws4 qualification (W30I_*) | - | 12/23 00:37 | 12/23 00:37 | 12/23 00:37 | - | - |
| all done (last item end) | 12/25 18:27 | 12/25 18:27 | 12/25 18:25 | 12/25 07:31 | 0 | +10.9 h |

### high (x1.15), Taiwan time (UTC+8)

| milestone | 3-card now | 4-card 30i infra only | 4-card 30i proposed (+XM priority) | hypothetical: + W28 orig-recipe and XM on ws4 (needs prereg amendment) | saved by proposed | saved by hypothetical |
|---|---|---|---|---|---|---|
| P3E test stats s42/s43/s44 (all) | 12/23 09:58 | 12/23 09:58 | 12/23 09:58 | 12/23 09:58 | 0 | 0 |
| P3E figures + matched + same-card (FIGS_P3E, P3E_MATCHED, CARD_STATS) | 12/23 10:11 | 12/23 10:11 | 12/23 10:11 | 12/23 10:11 | 0 | 0 |
| W29 s42 gates (W29_GATE_ANY_s42) | 12/23 17:08 | 12/23 17:08 | 12/23 17:08 | 12/23 17:08 | 0 | 0 |
| W29 all (replication included) | 12/24 02:50 | 12/24 02:50 | 12/24 02:50 | 12/24 02:50 | 0 | 0 |
| W28 SFT core stats (SFT_STATS_CORE) | 12/24 09:00 | 12/24 09:00 | 12/24 09:00 | 12/24 05:20 | 0 | +3.7 h |
| W28 F1/F2 MEANO stats | 12/24 14:30 | 12/24 14:30 | 12/24 14:30 | 12/24 05:50 | 0 | +8.7 h |
| W28 F3/F4 v1 P3E-recipe stats (V1_STATS_P3) | 12/25 10:00 | 12/25 10:00 | 12/25 10:00 | 12/25 00:30 | 0 | +9.5 h |
| W28 SFT R2 stats (SFT_STATS_R2) | 12/25 17:50 | 12/25 17:50 | 12/25 17:50 | 12/25 08:20 | 0 | +9.5 h |
| W28 end (MATRIX_full) | 12/25 18:18 | 12/25 18:18 | 12/25 18:18 | 12/25 08:48 | 0 | +9.5 h |
| XM DDPO s42 | 12/25 18:56 | 12/25 18:56 | 12/25 18:11 | 12/23 02:23 | +0.7 h | +64.5 h |
| XM DDPO s42+s43+s44 | 12/26 06:13 | 12/26 06:13 | 12/25 20:28 | 12/23 05:37 | +9.8 h | +72.6 h |
| XM all six | 12/26 06:13 | 12/26 06:13 | 12/26 06:11 | 12/23 05:37 | 0 | +72.6 h |
| ws4 qualification (W30I_*) | - | 12/23 00:40 | 12/23 00:40 | 12/23 00:40 | - | - |
| all done (last item end) | 12/26 12:54 | 12/26 12:54 | 12/26 12:52 | 12/25 22:48 | 0 | +14.1 h |

## Critical path

Lane 0 (RTX 5090) is the only critical path. In the proposed case it has 73.6 GPU-hours of serial work and no idle gap from the snapshot to the end:

1. P3E_R2_s44_S5 → P3E_R3_s42/43/44_S5 → the 12 P3E_TEST items.
2. Wave-28 trainings in plan order: SFT smokes, SFT_NFT / R0 / R1 × 3 seeds, SFT_DDPO × 3, BASE_MEANO × 3, W28B_TEST_MEANO × 3, SFT_MEANO × 3, V1_R0 / R1 × 3, SFT_R2 × 3.
3. Lane-0 fillers: XM, REG, RUB.

The other lanes are much less loaded:
- Lane 1: 13.9 h busy.
- Lane 2: 5.0 h busy.
- Lane 3: 0.3 h busy (qualification only).

Lanes 1 and 2 only wait for lane-0 outputs (statistics and tests). Every remaining lane-0 item is pre-registered to the RTX 5090:
- P3E_PREREG;
- SFT_PREREG:142, "Lane 0 (RTX 5090): all training";
- 26f §B and 26j for XM;
- the REG prereg §3 and Rubric prereg B.

So the fourth GPU cannot shorten the critical path unless the user amends a prereg.

## Delay check (proposed vs 3-card, point case)

Of the 163 pre-existing items, **0 with priority < 900 change their end time**. The infra-only change moves no item at all. Changed items, all fillers (priority ≥ 900):

| item (old priority) | end change |
|---|---|
| P2_XM_nft_c4428em6_s42 (900) | +40 min |
| P2_XM_ddpo_b903em6_s42 (901) | -39 min |
| P2X_REG_smoke (930) | +80 min |
| P2X_REG_ddpo_kl_s42 (931) | +80 min |
| P2X_REG_ddpo_mse_s42 (932) | +80 min |
| P2X_REG_ddpo_wmse_s42 (933) | +80 min |
| P2X_REG_nft_mse_s42 (934) | +80 min |
| P2X_REG_nft_wmse_s42 (935) | +80 min |
| P2X_REG_ckpt_diag (936) | +80 min |
| P2X_RUB_smoke_full (937) | +80 min |
| P2X_RUB_base4030_5090 (938) | +80 min |
| P2X_RUB_full_pilot25_s42 (939) | +80 min |
| P2X_RUB_full_gate (940) | +80 min |
| P2_XM_nft_c4428em6_s43 (950) | +80 min |
| P2_XM_ddpo_b903em6_s43 (951) | -467 min |
| P2_XM_nft_c4428em6_s44 (952) | +40 min |
| P2_XM_ddpo_b903em6_s44 (953) | -506 min |

In the low and high cases, 27 items change and all of them are fillers. The last filler ends within ±2 min of the 3-card case.

## What each option buys (point case)

| option | XM DDPO 3 seeds | W28 end | all done | needs |
|---|---|---|---|---|
| 30i proposed (priority_set) | 8.4 h earlier (12/25 11:32 TW) | unchanged | unchanged | this wave |
| move XM to ws4 | 63 h earlier (12/23 04:59 TW) | unchanged | 4.0 h earlier | prereg amendment (26f §B / 26j card) + lane mechanism + review |
| move W28 orig-recipe trainings to ws4 | 8.2 h earlier (12/25 11:46 TW, lane 0 freed) | 8.2 h earlier | 8.2 h earlier | SFT_PREREG amendment + training parity evidence + lane mechanism + review |
| both | 63 h earlier | 8.2 h earlier | 12.2 h earlier | all of the above |
