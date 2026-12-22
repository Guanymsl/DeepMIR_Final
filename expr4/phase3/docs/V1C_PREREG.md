# V1C: independent confirmation test of the finished ACE-Step v1 NFT checkpoints (pre-registration)

Written 2026-12-22, before any V1C generation or score exists. Wave 27a (third GPU, lane 2 = ws3, RTX 5070 Ti 16 GB).
No model is retrained. Revision 2 (same day, still before any V1C result; the ws3 smoke used `--limit-prompts` runs in a
scratch folder, which are never results) adds the decision layers, the A(CLAP) label, the advance fallback, the watchdog
statement and the P3EL order from the independent review. Nothing in this document may be changed after the first V1C
record is written, except by a dated amendment appended at the end that states it was written after results (and is then
descriptive only).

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

- **Seed rule.** CFG 1, 50 steps, 10 s, one clip per prompt, seed rule `formal_test` = `seed_for("expr4_test", prompt_id)`
  (the Phase 3 test rule; the seed depends on the prompt only, never on the model). The v1 sampler is the pinned v1 one
  (shift 3, 108 latent frames cut to 10 s; `ext/docs/PHASE2_V1_IMPL.md`).
- **Card.** All seven records are generated and scored on ONE card, ws3 (RTX 5070 Ti). The statistics item refuses records
  from several cards, several seed rules or several backends.
- **Comparator.** Every v1 NFT record is compared with `V0`, the v1 Base generated on the same card (ws3) with the same
  seeds; never with a record from another card or with an ACE-Step 1.5 record.
- Metrics, per clip, by the Phase 3 test evaluator: M3, CE, PQ (with the descriptive z / R composites), CLAP, KL-PaSST,
  spectral centroid and roll-off; FAD per set. The CLAP extractor reads the shared, parity-checked CLAP cache (the same
  weights as the other cards; ws3 has no node-local copy).
- Paired statistics, each record vs `V0`: prompt-paired bootstrap of the mean delta, 4,000 draws, numpy
  `default_rng(42)`; FAD difference with 1,000 prompt resamples (seed 42); GQ label (`ext/p3_math.gq_gate`).
- **GQ** (unchanged): non-inferior = CLAP CI lower ≥ −0.01, FAD-difference CI upper ≤ +0.50, KL-PaSST CI upper ≤ +0.05;
  improvement = CLAP lower > 0, or FAD upper < 0, or KL upper < 0. PASS = non-inferior and improved; NONINF = non-inferior
  without an improvement; FAIL otherwise.
- **Replication (metric level, per arm).** A metric replicates when the three seeds' mean deltas vs `V0` all have the same
  strict sign AND the s42 CI excludes 0. Computed mechanically by the statistics item (`groups`); a missing seed means
  "not replicated".
- **Items and order** (lane 2, one GPU job at a time, each waits until the previous one ENDED, PASS or FAIL):
  `V1C_TEST_BASE` → `P3EL_R1_s42_u200` (listening audio, §8; on the critical path of the human listening test, so it runs
  right after the Base record) → `V1C_TEST_s42` → `V1C_TEST_s43` → `V1C_TEST_s44` → `V1C_TEST_STATS` (CPU). STATS reports
  any missing record as missing.

## 4. Decision rules

- H1 confirmed: 3 of 3 formal seeds GQ PASS. Partly confirmed: 2 of 3. Not confirmed: 0 or 1 of 3.
- H2: report the count; "consistent with D100" if at least 2 of 3 PASS.
- Each PASS is also labelled with its layer (§5): A or A(CLAP). A confirmation reached only through A(CLAP) is reported as
  such and is not called an independent-metric improvement.
- A failed or missing item is reported as such. There is no retry with other settings, no other checkpoint and no new
  seed because of a TEST result.

## 5. What counts as success (layers, never merged)

0. **Reward.** M3, CE, PQ and the R / z composites are the optimised rewards or built from them. A higher reward is not
   evidence of better audio and never counts as success by itself.
1. **Layer A: objective-metric improvement.** Only a GQ PASS. FAD and KL-PaSST are the independent quality metrics: a PASS
   with FAD or KL-PaSST significantly better is labelled **A**. CLAP shares the LAION-CLAP audio encoder with the M3 reward,
   so a PASS reached only through CLAP is labelled **A(CLAP)** (`ext/p3_eval.success_layer`).
2. **Layer B: quality non-inferiority.** NONINF means "not worse beyond the margins". NONINF ≠ improvement, and it is never
   reported as one.
3. **Human preference.** Not measured in this wave. No V1C result says anything about listener preference.

## 6. What V1C does not claim

- v1 vs ACE-Step 1.5: different models (size, shift, text encoder, vocoder) and, here, different cards (V1C on ws3, the
  1.5 Phase 3 test on the 5090). Absolute values are put side by side only descriptively.
- TEST results never select a checkpoint, never add a seed and never change this design.
- Three training seeds; the CIs are prompt uncertainty, not training-seed variability.

## 7. Resources, watchdog and the advance fallback

- Each item: Slurm `--mem 16G`, 8 CPUs, one GPU (one GPU job at a time on ws3). Thread caps: `OMP_NUM_THREADS` from the
  controller (4) and the same value for MKL / OpenBLAS / NumExpr.
- **The watchdog is software protection, not a cgroup hard limit.** Slurm on this cluster does not enforce `--mem` (no
  cgroup memory limit). The wave's launcher polls every 0.5 s (GPU memory every 1 s) and stops ITS OWN process group:
  warning at process-tree RSS ≥ 14 GiB; stop at tree RSS ≥ 16 GiB, at whole-card GPU memory ≥ 85 %, or at node
  `MemAvailable` (never `MemFree`) < 6 GiB. Stop = SIGTERM, 30 s, SIGKILL; the reason and the peaks are written; the job
  exits non-zero, so the item ends FAIL. Other users' processes are never signalled. Polling can miss an allocation that
  rises and falls between two samples, and the kernel OOM killer could act first on an extremely fast spike.
- **Fallback decided in advance.** A V1C item that hits a guard (or fails otherwise) ends FAIL and is never retried
  automatically (the controller never relaunches a recorded item). The only allowed remedy is ONE reviewed `_r2` set that
  re-runs the whole V1C set (`V0` plus all six models) either on the same card (ws3) or on the 5090 after the P3E queue,
  with every setting and the batch unchanged. Records are never mixed across cards: a partial result of the first attempt
  is not combined with records of the `_r2` set, and the statistics item refuses mixed cards in any case.

## 8. Second-priority item: P3E R1 u200 listening audio (`P3EL_R1_s42_u200`)

- **Purpose: human-evaluation audio only.** It generates the D100 dev set (100 prompts, seed
  `seed_for("expr4x_gen", prompt_id, "0")`, the P3D_EVD_s42 / X01 rule) with three models on ws3: P3E R1 seed 42 **EMA
  u200** (primary), **raw u200** (secondary) and **ACE-Step 1.5 Base** as the same-card control (cross-card generation is
  not bit-identical, so ws3 cannot borrow the 5090 or ws2 Base clips).
- **The checkpoint is fixed by P3E_PREREG §7** (EMA at the final update u200 primary, raw u200 secondary). This item never
  selects anything, never reads the TEST set and has no effect on any P3E, Phase 3 or V1C decision.
- It starts after `V1C_TEST_BASE` and `P3E_R1_s42_S5` have ENDED and before the V1C seed items. Its model resolver refuses
  unless `P3E_R1_s42_S5` is STATUS PASS (not gate-skipped) with a complete round_200 checkpoint whose hashes and training
  fingerprint match; if it refuses, the item ends FAIL and the chain continues. Same resources and watchdog as V1C.
- After generation it records, for the 12 listening prompts (x_dev_001 004 008 010 026 030 048 061 066 074 077 079),
  whether each ws3 Base clip has the same sha256 as the ws2 Base clip in `ext/X01b_ctrl_5070` (informational, never a
  gate).
