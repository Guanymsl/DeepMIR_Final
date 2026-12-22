# Wave 30i-Bp rev 2: review P30IBP B1 fix (b), replay on the 2026-12-22 18:07:25Z snapshot (sim30c / cmp30c)

## What changed vs rev 1 (bundle manifest 4e2bb1fb)

- New item **W30I_WS3_SMOKE** (lane 2, third GPU): exactly the W30I_WS4_SMOKE recipe, i.e. G4 DDPO + DiffusionNFT, 3 rounds
  each, resume test after round 2, EVD, limits trainer reserved <= 12.8 GB and whole card <= 13.6 GB. It runs under the
  wave-27a watchdog launcher (12 GiB tree memory, 85 % card, node MemAvailable 6 GiB). Request: 12 GB / 8 CPUs, minutes
  36, priority 899 (ahead of XM DDPO 900-902, behind every lane-2 core item), after [X00_devset], no after_ended.
- XM DDPO s42 / s43 / s44: lane_set after_add = [P3EL_R1_s42_u200, **W30I_WS3_SMOKE**]. s42 starts only if the smoke
  PASSes. s43 / s44 still also wait for s42. XM NFT and P2_WS4_base_evd are unchanged (identical plan entries).
- p24: a lane_set move to lane 2 (moves are trainings), and any new lane-2 item of a training type, must have
  W30I_WS3_SMOKE in its after. This is the lane-2 analogue of the lane-3 rule from review P30I M1. Negative tests cover
  refusal of the move, refusal of the new item, and acceptance of the item with the smoke and of a lane-2 inference item.
- XM YAMLs: the comment line also notes that controller.mem_gb 40 is stale; the plan request is 12 GB (review P30IBP m2).
  The config is unchanged; the unit test pins that only lane, card words and the comment differ.
- **Lane-2 rule.** The lane-2 "inference / evaluation only" constraint (wave 29 review §1) is lifted for the three XM
  DDPO items only, and only after W30I_WS3_SMOKE PASSes. ws3 has the same hardware as ws4: an RTX 5070 Ti 16 GB and about
  27 GB node RAM. ws4 has trained since W30I_WS4_SMOKE PASSed. A smoke FAIL is not retried, and it leaves XM DDPO blocked
  (not READY) until a reviewed change.

## Replay (all jobs PASS, tick 10 min, moved XM x1.067, 5070 Ti)

Times are Taiwan time. "live" = plan ca2226e1 unchanged. Plan changes act only from the deploy time, and max_active stays
6 until then. The smoke duration is 12 min (the WS4 smoke analogue) or 36 min (its cap).

```
low   deploy 18:40Z smoke 12 min: pre-existing later 0 [] never 0; smoke 12/23 02:47 TW; XM DDPO x3 done 12/23 05:03 TW; first later lane-2 item SFT_TEST_NFT_s42 12/23 09:57 TW; lane-2 slack 4.9 h; XM all six 12/23 05:03 TW (live 12/25 13:22 TW); all done 12/25 15:01 TW (live 12/25 18:35 TW) OK
low   deploy 18:40Z smoke 36 min: pre-existing later 0 [] never 0; smoke 12/23 02:47 TW; XM DDPO x3 done 12/23 05:23 TW; first later lane-2 item SFT_TEST_NFT_s42 12/23 09:57 TW; lane-2 slack 4.6 h; XM all six 12/23 05:23 TW (live 12/25 13:22 TW); all done 12/25 15:01 TW (live 12/25 18:35 TW) OK
low   deploy 21:30Z smoke 12 min: pre-existing later 0 [] never 0; smoke 12/23 05:37 TW; XM DDPO x3 done 12/23 07:53 TW; first later lane-2 item SFT_TEST_NFT_s42 12/23 09:57 TW; lane-2 slack 2.1 h; XM all six 12/23 07:53 TW (live 12/25 13:22 TW); all done 12/25 15:01 TW (live 12/25 18:35 TW) OK
low   deploy 21:30Z smoke 36 min: pre-existing later 0 [] never 0; smoke 12/23 05:37 TW; XM DDPO x3 done 12/23 08:13 TW; first later lane-2 item SFT_TEST_NFT_s42 12/23 09:57 TW; lane-2 slack 1.7 h; XM all six 12/23 08:13 TW (live 12/25 13:22 TW); all done 12/25 15:01 TW (live 12/25 18:35 TW) OK
point deploy 18:40Z smoke 12 min: pre-existing later 0 [] never 0; smoke 12/23 02:47 TW; XM DDPO x3 done 12/23 05:22 TW; first later lane-2 item SFT_TEST_NFT_s42 12/23 10:57 TW; lane-2 slack 5.6 h; XM all six 12/23 05:22 TW (live 12/25 19:57 TW); all done 12/25 21:48 TW (live 12/26 01:45 TW) OK
point deploy 18:40Z smoke 36 min: pre-existing later 0 [] never 0; smoke 12/23 02:47 TW; XM DDPO x3 done 12/23 05:42 TW; first later lane-2 item SFT_TEST_NFT_s42 12/23 10:57 TW; lane-2 slack 5.2 h; XM all six 12/23 05:42 TW (live 12/25 19:57 TW); all done 12/25 21:48 TW (live 12/26 01:45 TW) OK
point deploy 21:30Z smoke 12 min: pre-existing later 0 [] never 0; smoke 12/23 05:37 TW; XM DDPO x3 done 12/23 08:12 TW; first later lane-2 item SFT_TEST_NFT_s42 12/23 10:57 TW; lane-2 slack 2.7 h; XM all six 12/23 08:12 TW (live 12/25 19:57 TW); all done 12/25 21:48 TW (live 12/26 01:45 TW) OK
point deploy 21:30Z smoke 36 min: pre-existing later 0 [] never 0; smoke 12/23 05:37 TW; XM DDPO x3 done 12/23 08:32 TW; first later lane-2 item SFT_TEST_NFT_s42 12/23 10:57 TW; lane-2 slack 2.4 h; XM all six 12/23 08:32 TW (live 12/25 19:57 TW); all done 12/25 21:48 TW (live 12/26 01:45 TW) OK
high  deploy 18:40Z smoke 12 min: pre-existing later 0 [] never 0; smoke 12/23 02:47 TW; XM DDPO x3 done 12/23 05:35 TW; first later lane-2 item SFT_TEST_NFT_s42 12/23 12:27 TW; lane-2 slack 6.9 h; XM all six 12/23 05:35 TW (live 12/26 06:01 TW); all done 12/26 08:06 TW (live 12/26 12:42 TW) OK
high  deploy 18:40Z smoke 36 min: pre-existing later 0 [] never 0; smoke 12/23 02:47 TW; XM DDPO x3 done 12/23 06:05 TW; first later lane-2 item SFT_TEST_NFT_s42 12/23 12:27 TW; lane-2 slack 6.4 h; XM all six 12/23 06:05 TW (live 12/26 06:01 TW); all done 12/26 08:06 TW (live 12/26 12:42 TW) OK
high  deploy 21:30Z smoke 12 min: pre-existing later 0 [] never 0; smoke 12/23 05:37 TW; XM DDPO x3 done 12/23 08:25 TW; first later lane-2 item SFT_TEST_NFT_s42 12/23 12:27 TW; lane-2 slack 4.0 h; XM all six 12/23 08:25 TW (live 12/26 06:01 TW); all done 12/26 08:06 TW (live 12/26 12:42 TW) OK
high  deploy 21:30Z smoke 36 min: pre-existing later 0 [] never 0; smoke 12/23 05:37 TW; XM DDPO x3 done 12/23 08:55 TW; first later lane-2 item SFT_TEST_NFT_s42 12/23 12:27 TW; lane-2 slack 3.5 h; XM all six 12/23 08:55 TW (live 12/26 06:01 TW); all done 12/26 08:06 TW (live 12/26 12:42 TW) OK
REPLAY PASS: 0 pre-existing items later in every case
```

- Hard requirement met: 0 pre-existing items start or end later, in 3 speed cases x deploy 18:40Z / 21:30Z x smoke 12 / 36 min.
- Lane-2 slack (first pre-existing lane-2 item SFT_TEST_NFT_s42 minus the last XM DDPO end) is 1.7-6.9 h. It stays positive up
  to a deploy at 21:30Z (review P30IBP M1). Past 21:30Z, re-replay on a fresh snapshot.
- "smoke" in the table is the smoke's start time.
