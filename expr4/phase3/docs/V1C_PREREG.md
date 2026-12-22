# V1C: independent confirmation test of the finished ACE-Step v1 NFT checkpoints (pre-registration)

Written 2026-12-22, before any V1C generation or score exists. Wave 27a (third GPU, lane 2 = ws3, RTX 5070 Ti 16 GB).
No model is retrained. Nothing in this document may be changed after the first V1C record is written, except by a dated
amendment appended at the end that states it was written after results (and is then descriptive only).

## 1. Question

On D100 (the 100-prompt development set) the v1 original-recipe NFT (c_ref 1e-4) was GQ PASS against its own v1 Base in
3 of 3 training seeds, and v1 NFT with c_ref 1 in 2 of 3 (s43 FAIL). D100 was used for the v1 decisions (expansion gate,
reporting). Does the same pattern hold on prompts that took no part in any v1 decision?

- **H1 (primary).** v1 NFT formal (c_ref 1e-4) r200 vs v1 Base on TEST: GQ PASS in 3 of 3 seeds.
- **H2 (secondary).** v1 NFT c_ref 1 r200 vs v1 Base on TEST: number of seeds with GQ PASS, compared with D100's 2 of 3.

## 2. Data and models

- **Prompts.** The 100 TEST prompts of the locked Expr4 data (`data/LOCK.json` sha256 `9564152b…`), the same rows as the
  Phase 3 test. No v1 item ever read the test split: v1 smoke, v1 Base EVD and v1 training used train / VAL / D100 only.
  The TEST set was opened before only for the ACE-Step 1.5 Phase 3 tests, never for a v1 model or decision.
- **References.** The existing Phase 3 test references `ext/P3_TEST_shared/test_refs` (FAD and KL-PaSST), and the Phase 3
  calibration `ext/P3_CAL/calibration.json` (only for the descriptive z / R columns).
- **Models (all from finished, STATUS-PASS runs; checked read-only before deployment).**

  | record | model | spec |
  | --- | --- | --- |
  | `V0` | v1 Base (initial LoRA, B = 0) | `init` |
  | `F_s42`, `F_s43`, `F_s44` | v1 NFT formal, c_ref 1e-4, round 200 | `ext:P2_V1_nft_formal_s4X:r200` |
  | `S_s42`, `S_s43`, `S_s44` | v1 NFT c_ref 1, round 200 | `ext:P2_V1_nft_strong_s4X:r200` |

  Round 200 is the only formal v1 checkpoint and the one used on D100. It is fixed here; no other round is evaluated.

## 3. Protocol

- CFG 1, 50 steps, 10 s, one clip per prompt, seed rule `formal_test` = `seed_for("expr4_test", prompt_id)` (the Phase 3
  test rule). The v1 sampler is the pinned v1 one (shift 3, 108 latent frames cut to 10 s; `ext/docs/PHASE2_V1_IMPL.md`).
- All records are generated and scored on ONE card (ws3). The statistics item refuses records from several cards, several
  seed rules or several backends.
- Metrics, per clip, by the Phase 3 test evaluator: M3, CE, PQ (with the descriptive z / R composites), CLAP, KL-PaSST,
  spectral centroid and roll-off; FAD per set.
- Paired statistics, each record vs `V0`: prompt-paired bootstrap of the mean delta, 4,000 draws, numpy
  `default_rng(42)`; FAD difference with 1,000 prompt resamples (seed 42); GQ label (`ext/p3_math.gq_gate`).
- **GQ** (unchanged): non-inferior = CLAP CI lower ≥ −0.01, FAD-difference CI upper ≤ +0.50, KL-PaSST CI upper ≤ +0.05;
  improvement = CLAP lower > 0, or FAD upper < 0, or KL upper < 0. PASS = non-inferior and improved; NONINF = non-inferior
  without an improvement; FAIL otherwise.
- **Metric-level replication rule** (descriptive support, per metric, per arm): the three seeds' mean deltas have the same
  sign, and the s42 CI excludes 0. Computed mechanically by the statistics item (`groups`).
- Items (lane 2, one GPU job at a time, chained): `V1C_TEST_BASE` → `V1C_TEST_s42` → `V1C_TEST_s43` → `V1C_TEST_s44` →
  `V1C_TEST_STATS` (CPU). Each later item waits until the earlier one ENDED (PASS or FAIL); STATS reports any missing
  record as missing.

## 4. Decision rules

- H1 confirmed: 3 of 3 formal seeds GQ PASS. Partly confirmed: 2 of 3. Not confirmed: 0 or 1 of 3.
- H2: report the count; "consistent with D100" if at least 2 of 3 PASS.
- A failed or missing item is reported as such. There is no retry with other settings, no other checkpoint and no new
  seed because of a TEST result.

## 5. What counts as success (three layers, never merged)

1. **Objective improvement.** Only a GQ PASS, i.e. at least one independent quality metric (CLAP, FAD, KL-PaSST)
   significantly better with none worse beyond the margins. M3, CE, PQ and the R / z composites are the optimised rewards
   or built from them: a higher reward is not evidence of better audio.
2. **Quality non-inferiority.** NONINF means "not worse beyond the margins". It is not an improvement and is never
   reported as one.
3. **Human preference.** Not measured in this wave. No V1C result says anything about listener preference.

## 6. What V1C does not claim

- v1 vs ACE-Step 1.5: different models (size, shift, text encoder, vocoder) and, here, different cards (V1C on ws3, the
  1.5 Phase 3 test on the 5090). Absolute values are put side by side only descriptively.
- TEST results never select a checkpoint, never add a seed and never change this design.
- Three training seeds; the CIs are prompt uncertainty, not training-seed variability.

## 7. Resources and safety (third GPU)

- Each item: Slurm `--mem 16G`, 8 CPUs, one GPU. Slurm on this cluster does not enforce `--mem`, so the wave's launcher
  (bundle `launch.py`) enforces it: process-tree RSS > 16 GiB, whole-card GPU memory > 85 % of the card, or node
  MemAvailable < 6 GiB stops the job (SIGTERM, then SIGKILL of the process group), writes the reason and peaks, and exits
  non-zero, so the item ends FAIL. The controller never relaunches a recorded item; a retry is a new reviewed item. The
  batch size and every experimental setting stay as registered: an out-of-memory stop is reported, not worked around.
- Thread caps: `OMP_NUM_THREADS` from the controller (4) and the same value for MKL / OpenBLAS / NumExpr.

## 8. Second-priority item: P3E R1 u200 listening audio (`P3EL_R1_s42_u200`)

Purpose: audio for the human evaluation only. It generates the D100 dev set (100 prompts, seed
`seed_for("expr4x_gen", prompt_id, "0")`, the P3D_EVD_s42 / X01 rule) with three models on ws3: P3E R1 seed 42 **EMA u200**
(primary), **raw u200** (secondary) and **ACE-Step 1.5 Base** as the same-card control (cross-card generation is not
bit-identical, so ws3 cannot borrow the 5090 or ws2 Base clips). The checkpoint is fixed by P3E_PREREG §7 (EMA at the final
update is primary); this item never selects anything, never reads the TEST set and has no effect on any P3E, Phase 3 or V1C
decision. It runs only after `P3E_R1_s42_S5` PASSed and after `V1C_TEST_STATS` ended, with the same resources. After
generation it records, for the 12 listening prompts (x_dev_001 004 008 010 026 030 048 061 066 074 077 079), whether each
ws3 Base clip has the same sha256 as the ws2 Base clip in `ext/X01b_ctrl_5070` (informational, never a gate).
