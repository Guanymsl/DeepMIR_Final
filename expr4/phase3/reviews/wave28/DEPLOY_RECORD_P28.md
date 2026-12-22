# Deploy record: wave 28 (ACE-Step 1.5 SFT as the last core batch + every empty generator × recipe cell)

- **Authorization (user, 2026-12-22).**
  - Add 1.5 SFT as the last core batch: original NFT, R0, R1, DDPO and optional R2, seeds 42 / 43 / 44, aligned with the Base experiments. Use the formal test100 and the public listening prompts; normalization from train data only. If time is short, cut SFT R2 first, never the core 3 seeds or test100.
  - 「無的都補做一下好了?」: fill every empty cell with 3 seeds:
    - F1: 1.5 Base Mean, original-NFT recipe;
    - F2: SFT Mean;
    - F3 / F4: v1 R0 / R1 with the P3E recipe.
  - 「ETA 出來直接部署，不用問我」, after independent review.
  - The governing directive defers not-yet-started XM / REG / Rubric full pilot behind the core work, and the third GPU does inference / evaluation only.
- **Deployed.** 2026-12-22T11:57:51Z, deploy rc 0.
  - Plan `bf0c0746…` → `02d82489…`, which equals `new_plan_sha256` in EXPECTED_P28.
  - `SHA256SUMS` OK, no HOLD file, cron entries intact (checked 11:58Z and 12:08Z).
  - The 12:07:03Z tick submitted `SFT_CAL`, queued on lane 2 (<ws3-node>) behind `V1E_TEST_s43`. `W28B_TEST_NFT` has its review record and waits for its prerequisite.
  - No existing item, priority, hold or controller file changed.
- **Change.**
  - Bundle `expr4_w28_v1`, manifest `1fbc18db754edd5da40d729f71e4c350ea7f5f482bb23eca27e49fa6405edc31` (912 files), 82 items, from branch `codex/w28-sft` at 512e5e1 (rev 2; rev 1 was a740336). Merged into `codex/expr4-phase3`.
  - Lanes:
    - **Lane 0 (5090), priorities 300–336.** Smokes, the two Base eval tests, then the trainings. Each training waits only for the 21-item barrier (the main lane-0 items that could still run at 11:20Z) plus its own prerequisites. Order: SFT core (NFT, R0 + R1 per seed, DDPO), then F1, then F2, then F3 / F4, then SFT R2.
    - **Lane 2 (ws3).** SFT_CAL, every SFT / v1 test, the CARD_* same-card checks and the listening audio. Inference / evaluation only.
    - **Lane 1 (ws2).** Statistics and the MATRIX_* cross-generator reports.
  - Every arm differs from its counterpart only in the intended column (generator, reward or recipe); tests check this. Test scoring uses P3_CAL. Each generator's own frozen calibration (SFT_CAL from train prompts only, with a full sha256 check of the SFT weights) and the raw scores are published by MATRIX_*.
- **Review.** `INDEPENDENT_REVIEW_P28.md`.
  - **Rev 1: REJECT.**
    - Blocker B1: the R0 test / listening items did not wait for their R1 voting partner. The post-hoc gate would have read a still-training R1 and scored R0 at u50 while R1 was scored at u200.
    - M1: a closed seed-42 entry gate did not close seeds 43 / 44.
    - M2: F1 depended on SFT_CAL.
    - M3: 900+ fillers interleaved with the wave-28 chain. The real ETA was about a day later than the rev-1 estimate.
  - **Rev 2: ADOPT.**
    - Every test / listening item waits for all runs its gate reads (55 cases checked); `require_ended` refuses non-retryably otherwise.
    - The `seed_ok` fix makes a closed seed-42 entry give F=50 for all nine runs.
    - BASE_SMK_mo replaces the SFT_CAL dependency of F1.
    - Lane 0 is no longer a chain. The controller replay shows no filler between the first and last wave-28 lane-0 job.
    - Recomputed manifest matches. Lab-host tests: test_w28_sft 27/27. The test_ext_infer contract failure is pre-existing on 572ba8b.
- **Prereg.** `expr4/phase3/docs/SFT_PREREG.md`, committed before any wave-28 record. The rev-2 edits only restore staged-P3E behaviour or describe placement.
- **ETA** (ESTIMATE_28 rev 2, controller replay `sim28.py`; TW = UTC+8; all jobs passing):

  | milestone (TW) | point | range |
  |---|---|---|
  | main lane-0 work ends | 12/23 08:44 | 07:23–10:45 |
  | first wave-28 training | 12/23 10:25 | – |
  | SFT core done | 12/24 04:52 | 01:20–09:52 |
  | F1 / F2 | 12/24 07:13 / 09:50 | – |
  | F3 / F4 | 12/25 02:39 | – |
  | SFT R2 | 12/25 09:19 | – |
  | MATRIX_full (end of wave 28) | 12/25 09:57 | 03:46–19:18 |

  GPU time: 5090 48.3 h (43.5–55.6), ws3 5.8 h, ws2 0.8 h. Cut options: drop SFT R2 (−7.1 h); drop F3 / F4 as well (−23.7 h total). Cuts go through a later spec's hold_set (SFT_PREREG §8); cut 2 must also hold SFT R2.
- **Notes for the operator (rev-2 non-blocking items).**
  - If any barrier item ends REVIEW, every wave-28 training stalls until someone acts.
  - A main lane-0 item that becomes READY later can wait behind up to two queued wave-28 trainings.
  - If a partner run FAILs after u100, the pair is tested at different updates and the statistics do not flag it. Check this by hand when reading R0-vs-R1 results.
  - Keep the CARD_TEST_P3E record unopened until the P3E statistics finish.
  - The full-sha check in SFT_CAL is covered only by a helper test.
  - V1_SMK_p3 and BASE_SMK_mo are the first real runs of their code paths. The v1 P3E-recipe runtime is extrapolated, within a 420-min limit.
- **Rollback.** `rollback-phase24-28-*.sh`. It refuses once any wave-28 item has a record; SFT_CAL got a ticket at 12:07Z.
