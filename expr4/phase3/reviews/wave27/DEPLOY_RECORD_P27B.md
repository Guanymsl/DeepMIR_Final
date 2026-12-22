# Deploy record: wave 27b (v1 Mean Ensemble NFT, figures, P3EL R0 / R2, last three holds released)

- **Authorization.**
  - The three-task directive (2026-12-22), item 3: v1 + Mean Ensemble with three seeds. LR, reference coefficient, LoRA, updates, rollouts, EMA and seed are the same as v1 single-reward NFT. Reward normalization uses train / validation data only. Formal evaluation, statistics and listening audio.
  - 「全部授權你部署 然後自主推進 多利用實驗室的gpu 不要讓她空轉」. This is the basis for releasing the last three holds. Each 27h hold string says "releasable by the user".
  - 「先不要進網站 我先本地聽」: the P3EL R0 / R2 audio is for local listening only. No website request.
- **Deployed.** 2026-12-22T07:04:09Z.
  - Plan `1337c88a…` → `bf0c0746…`.
  - `SHA256SUMS` OK, no HOLD file, cron entries intact (checked 07:07:26Z).
  - The 07:07:01Z tick submitted `P3EL_R0_s42_u200` (RUNNING on ws3) and `V1E_CAL` (queued on lane 0 behind `P2_V1D_smoke`).
  - After deploy no e4x item has a hold. The 3 remaining holds belong to old non-e4x items and are unchanged.
- **First attempt refused (no change made).** p24 refused the first deploy with "duplicate review header REVIEWER": the review kept the rev-1 header lines unindented at lines 217–222. The reviewer prefixed them with `> `; no wording changed. Second attempt: report sha `2089d67f…`, rc 0.
- **Change.**
  - Wave bundle `expr4_w27b_v1`, manifest `e84b0ecf…`, 802 files, from branch `codex/w27b-v1e` at d4b1c93 (rev 3). No gates.py or launcher change.
  - 15 new items:

    | item | lane / priority | waits for |
    |---|---|---|
    | V1E_CAL | 0 / 114 | – (first 200 train prompts only) |
    | V1E_smoke | 0 / 114 | V1E_CAL PASS |
    | V1E_nft_mean_s42 / s43 / s44 | 0 / 115–117 | V1E_CAL, V1E_smoke PASS |
    | V1E_TEST_s42 | 2 / 21 | V1C_TEST_STATS and V1E_nft_mean_s42 ended |
    | V1E_TEST_s43 / s44 | 2 / 22–23 | previous V1E test and own training ended |
    | V1E_TEST_STATS | 2 / 24 | V1C_TEST_BASE, V1C_TEST_s42–44, V1E_TEST_s42–44 ended |
    | FIGS_P3E | 1 / 84 | P3E_TEST_STATS_s42–44 ended |
    | FIGS_V1C | 1 / 84 | V1C_TEST_STATS ended |
    | FIGS_V1D | 1 / 84 | V1C_STATS_DDPO ended |
    | FIGS_V1E | 1 / 84 | V1E_TEST_STATS ended |
    | P3EL_R0_s42_u200 | 2 / 25 | X00_devset PASS; P3E_R0_s42_S5 ended |
    | P3EL_R2_s42_u200 | 2 / 25 | X00_devset PASS; P3E_R2_s42_S5 ended |

  - V1E differs from `P2_V1_nft_formal` only in the reward (z-mean of M3 and Audiobox CE + PQ). Shared settings: LR 1e-4, c_ref 1e-4, LoRA r8 / α8, 200 updates, 1 prompt × 4 rollouts, no EMA, seeds 42–44.
  - P3EL R0 / R2 mirror P3EL_R1: the id, the arm and the priority differ (a test checks this).
  - `hold_set` releases e4x_P2_RSF_p8bstd_s44, e4x_P2_RSF_ts39_s44 and e4x_P2X_RUB_full_pilot25_s42. Their priorities stay 986 / 987 / 939.
- **Review.** `INDEPENDENT_REVIEW_P27B.md`.
  - Rev 1 was REJECT, blocker B1: V1E_TEST_s42 waited for V1C_STATS_DDPO. If V1D smoke or s42 failed, every V1E test, STATS and FIGS item would have waited forever.
  - Rev 3 is ADOPT. Points (a)–(d):
    - (a) After the fix, a V1D failure can block only FIGS_V1D.
    - (b) Expected delay to the three tasks from the released holds is 0. The worst case on ws2 is about 5 h, and only if p8bstd_s44 runs inside the P3E statistics window and hangs to its 1200-min limit. The watchdog checks memory, not progress.
    - (c) P3EL R0 / R2 mirror R1 and are independent of the V1C / V1E chain.
    - (d) Dry run re-run, rc 0; 98 lab-host CPU tests pass; all bundle files equal git.
  - Non-blocking: rev-1 N1 / N2 (per-clip figure inputs) are left for the final report.
- **Prereg.** `expr4/phase3/docs/V1E_PREREG.md` rev 3, written before any V1E record.
- **Notes for the user.**
  - `P3EL_R2` waits for `P3E_R2_s42_S5`, so its audio comes about 12/23 03:00 TW or later.
  - The "ws2 idle from 22:00" premise holds only if the 9 RSL items finish by then.
- **Rollback.** `rollback-phase24-27b-*.sh`. It refuses once any 27b item has a record; P3EL_R0 and V1E_CAL got records at 07:07Z.
