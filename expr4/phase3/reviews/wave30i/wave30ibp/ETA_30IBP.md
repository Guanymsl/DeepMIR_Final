# Wave 30i-Bp: replay against the live wave-30i rev-2 plan (sim30b, snapshot 2026-12-22 17:33:59Z)

Assumptions: deploy at the snapshot, a tick every 10 min, non-preemptive, QUEUE_DEPTH 2 per lane, all jobs PASS, moved
XM items x1.067 (5070 Ti vs 5090). "live" = the deployed plan ca2226e1 unchanged; "Bp" = this wave (XM DDPO on the third
GPU, XM NFT on the fourth GPU); "all-ws4" = amendment-1 layout (both arms on the fourth GPU), for comparison. Times are
Taiwan time (UTC+8); shift every Bp time by the actual deploy delay after 17:34Z.

Hard requirement: 0 existing non-filler (priority < 900) items start or end later. Result: 0 in all three cases (0.9 /
1.0 / 1.15), also 0 fillers. Lane 2: the last XM DDPO run ends 6.4-8.4 h before the first lane-2 non-filler
(SFT_TEST_NFT_s42) can start.

```
case point Bp: non-filler items started or ended later than the live-plan baseline: 0 []; fillers later: 0 []
   first lane-2 non-filler start 12/23 10:57 TW (SFT_TEST_NFT_s42); last XM on lane 2 ends 12/23 03:52 TW; lane-2 slack 7.1 h
case point alt: non-filler items started or ended later than the live-plan baseline: 0 []; fillers later: 0 []
   first lane-2 non-filler start 12/23 10:57 TW (SFT_TEST_NFT_s42); last XM on lane 2 ends - TW; lane-2 slack - h
   P3E test stats s42/s43/s44 (all)                                   live 12/23 08:38 | Bp 12/23 08:38 (0.0 h earlier) | all-ws4 12/23 08:38 (0.0 h)
   P3E figures + matched + same-card (FIGS_P3E, P3E_MATCHED, CARD_STATS) live 12/23 08:51 | Bp 12/23 08:51 (0.0 h earlier) | all-ws4 12/23 08:51 (0.0 h)
   W28 SFT core stats (SFT_STATS_CORE)                                live 12/24 04:50 | Bp 12/24 04:50 (0.0 h earlier) | all-ws4 12/24 04:50 (0.0 h)
   W28 F1/F2 MEANO stats                                              live 12/24 09:30 | Bp 12/24 09:30 (0.0 h earlier) | all-ws4 12/24 09:30 (0.0 h)
   W28 F3/F4 v1 P3E-recipe stats (V1_STATS_P3)                        live 12/25 02:30 | Bp 12/25 02:30 (0.0 h earlier) | all-ws4 12/25 02:30 (0.0 h)
   W28 SFT R2 stats (SFT_STATS_R2)                                    live 12/25 09:20 | Bp 12/25 09:20 (0.0 h earlier) | all-ws4 12/25 09:20 (0.0 h)
   W28 end (MATRIX_full)                                              live 12/25 09:47 | Bp 12/25 09:47 (0.0 h earlier) | all-ws4 12/25 09:47 (0.0 h)
   W29 s42 gates (W29_GATE_ANY_s42)                                   live 12/23 14:28 | Bp 12/23 14:28 (0.0 h earlier) | all-ws4 12/23 14:28 (0.0 h)
   W29 all (replication included)                                     live 12/23 22:09 | Bp 12/23 22:09 (0.0 h earlier) | all-ws4 12/23 22:09 (0.0 h)
   XM DDPO s42                                                        live 12/25 09:32 | Bp 12/23 02:19 (55.2 h earlier) | all-ws4 12/23 02:59 (54.6 h)
   XM DDPO s42+s43+s44                                                live 12/25 11:31 | Bp 12/23 03:52 (55.7 h earlier) | all-ws4 12/23 05:06 (54.4 h)
   XM NFT s42+s43+s44                                                 live 12/25 19:57 | Bp 12/23 04:30 (63.5 h earlier) | all-ws4 12/23 06:29 (61.5 h)
   XM all six                                                         live 12/25 19:57 | Bp 12/23 04:30 (63.5 h earlier) | all-ws4 12/23 06:29 (61.5 h)
   ws4 qualification (W30I_*)                                         live 12/23 01:59 | Bp 12/23 01:59 (0.0 h earlier) | all-ws4 12/23 01:59 (0.0 h)
   all done (last item end)                                           live 12/26 01:45 | Bp 12/25 21:48 (4.0 h earlier) | all-ws4 12/25 21:48 (4.0 h)
case low Bp: non-filler items started or ended later than the live-plan baseline: 0 []; fillers later: 0 []
   first lane-2 non-filler start 12/23 09:57 TW (SFT_TEST_NFT_s42); last XM on lane 2 ends 12/23 03:33 TW; lane-2 slack 6.4 h
case low alt: non-filler items started or ended later than the live-plan baseline: 0 []; fillers later: 0 []
   first lane-2 non-filler start 12/23 09:57 TW (SFT_TEST_NFT_s42); last XM on lane 2 ends - TW; lane-2 slack - h
   P3E test stats s42/s43/s44 (all)                                   live 12/23 07:57 | Bp 12/23 07:57 (0.0 h earlier) | all-ws4 12/23 07:57 (0.0 h)
   P3E figures + matched + same-card (FIGS_P3E, P3E_MATCHED, CARD_STATS) live 12/23 08:10 | Bp 12/23 08:10 (0.0 h earlier) | all-ws4 12/23 08:10 (0.0 h)
   W28 SFT core stats (SFT_STATS_CORE)                                live 12/24 01:59 | Bp 12/24 01:59 (0.0 h earlier) | all-ws4 12/24 01:59 (0.0 h)
   W28 F1/F2 MEANO stats                                              live 12/24 06:19 | Bp 12/24 06:19 (0.0 h earlier) | all-ws4 12/24 06:19 (0.0 h)
   W28 F3/F4 v1 P3E-recipe stats (V1_STATS_P3)                        live 12/24 21:39 | Bp 12/24 21:39 (0.0 h earlier) | all-ws4 12/24 21:39 (0.0 h)
   W28 SFT R2 stats (SFT_STATS_R2)                                    live 12/25 03:49 | Bp 12/25 03:49 (0.0 h earlier) | all-ws4 12/25 03:49 (0.0 h)
   W28 end (MATRIX_full)                                              live 12/25 04:16 | Bp 12/25 04:16 (0.0 h earlier) | all-ws4 12/25 04:16 (0.0 h)
   W29 s42 gates (W29_GATE_ANY_s42)                                   live 12/23 13:37 | Bp 12/23 13:37 (0.0 h earlier) | all-ws4 12/23 13:37 (0.0 h)
   W29 all (replication included)                                     live 12/23 21:17 | Bp 12/23 21:17 (0.0 h earlier) | all-ws4 12/23 21:17 (0.0 h)
   XM DDPO s42                                                        live 12/25 03:54 | Bp 12/23 02:15 (49.7 h earlier) | all-ws4 12/23 02:55 (49.0 h)
   XM DDPO s42+s43+s44                                                live 12/25 05:41 | Bp 12/23 03:33 (50.1 h earlier) | all-ws4 12/23 04:49 (48.9 h)
   XM NFT s42+s43+s44                                                 live 12/25 13:22 | Bp 12/23 04:11 (57.2 h earlier) | all-ws4 12/23 06:04 (55.3 h)
   XM all six                                                         live 12/25 13:22 | Bp 12/23 04:11 (57.2 h earlier) | all-ws4 12/23 06:04 (55.3 h)
   ws4 qualification (W30I_*)                                         live 12/23 01:57 | Bp 12/23 01:57 (0.0 h earlier) | all-ws4 12/23 01:57 (0.0 h)
   all done (last item end)                                           live 12/25 18:35 | Bp 12/25 15:01 (3.6 h earlier) | all-ws4 12/25 15:01 (3.6 h)
case high Bp: non-filler items started or ended later than the live-plan baseline: 0 []; fillers later: 0 []
   first lane-2 non-filler start 12/23 12:27 TW (SFT_TEST_NFT_s42); last XM on lane 2 ends 12/23 04:05 TW; lane-2 slack 8.4 h
case high alt: non-filler items started or ended later than the live-plan baseline: 0 []; fillers later: 0 []
   first lane-2 non-filler start 12/23 12:27 TW (SFT_TEST_NFT_s42); last XM on lane 2 ends - TW; lane-2 slack - h
   P3E test stats s42/s43/s44 (all)                                   live 12/23 09:48 | Bp 12/23 09:48 (0.0 h earlier) | all-ws4 12/23 09:48 (0.0 h)
   P3E figures + matched + same-card (FIGS_P3E, P3E_MATCHED, CARD_STATS) live 12/23 10:01 | Bp 12/23 10:01 (0.0 h earlier) | all-ws4 12/23 10:01 (0.0 h)
   W28 SFT core stats (SFT_STATS_CORE)                                live 12/24 08:50 | Bp 12/24 08:50 (0.0 h earlier) | all-ws4 12/24 08:50 (0.0 h)
   W28 F1/F2 MEANO stats                                              live 12/24 14:20 | Bp 12/24 14:20 (0.0 h earlier) | all-ws4 12/24 14:20 (0.0 h)
   W28 F3/F4 v1 P3E-recipe stats (V1_STATS_P3)                        live 12/25 09:50 | Bp 12/25 09:50 (0.0 h earlier) | all-ws4 12/25 09:50 (0.0 h)
   W28 SFT R2 stats (SFT_STATS_R2)                                    live 12/25 17:40 | Bp 12/25 17:40 (0.0 h earlier) | all-ws4 12/25 17:40 (0.0 h)
   W28 end (MATRIX_full)                                              live 12/25 18:08 | Bp 12/25 18:08 (0.0 h earlier) | all-ws4 12/25 18:08 (0.0 h)
   W29 s42 gates (W29_GATE_ANY_s42)                                   live 12/23 16:58 | Bp 12/23 16:58 (0.0 h earlier) | all-ws4 12/23 16:58 (0.0 h)
   W29 all (replication included)                                     live 12/24 02:40 | Bp 12/24 02:40 (0.0 h earlier) | all-ws4 12/24 02:40 (0.0 h)
   XM DDPO s42                                                        live 12/25 18:00 | Bp 12/23 02:26 (63.6 h earlier) | all-ws4 12/23 03:16 (62.7 h)
   XM DDPO s42+s43+s44                                                live 12/25 20:17 | Bp 12/23 04:05 (64.2 h earlier) | all-ws4 12/23 05:42 (62.6 h)
   XM NFT s42+s43+s44                                                 live 12/26 06:01 | Bp 12/23 04:52 (73.2 h earlier) | all-ws4 12/23 07:17 (70.7 h)
   XM all six                                                         live 12/26 06:01 | Bp 12/23 04:52 (73.2 h earlier) | all-ws4 12/23 07:17 (70.7 h)
   ws4 qualification (W30I_*)                                         live 12/23 02:00 | Bp 12/23 02:00 (0.0 h earlier) | all-ws4 12/23 02:00 (0.0 h)
   all done (last item end)                                           live 12/26 12:42 | Bp 12/26 08:06 (4.6 h earlier) | all-ws4 12/26 08:06 (4.6 h)
```
