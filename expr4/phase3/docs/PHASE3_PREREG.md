# Expr4 Phase 3 — preregistration (draft v1, 2026-12-20 ~16:00Z = 12/21 ~00:00 Taiwan)

Status: written before any Phase 3 training, calibration, validation or test result exists. Stage 0 offline scoring
has started on existing audio only. This file freezes the decision rules. Sections marked TBD-IMPL take item IDs,
paths and minute estimates from the implementation; the scientific rules here do not change after results.

Governing spec: `PHASE3_SPEC_TEAMMATE.md` (sha256 prefix 90b33eb89d822351). Math checks: `MATH_CHECKS_P3.md`.
User priority (2026-12-20): Phase 3 is the top priority for new research. Running and already-submitted jobs finish
normally. No R3, no extra seeds, no sweeps, no backbone changes.

## 1. Arms and comparisons

- Trained here: R0 = z_M3, R1 = (z_M3 + z_AB)/2, R2 = min(z_M3, z_AB). All three use DiffusionNFT, seed 42 and the
  same Base. They have the same LoRA init (init_seed 42), the same prompt schedule and the same rollout seeds. Only
  the scalar reward differs. No arm starts from another arm.
- Existing baselines, never retrained:
  - B0 Base;
  - B1 formal DDPO s42 r200;
  - B2 formal NFT s42 r200;
  - B3 Phase 2 NFT c_ref = 1 s42 r200. Selection rule: same seed as the R arms; c_ref = 1 is the only NFT setting
    with a non-inferior arm on the Phase 2 D100 dev set. B3 is NOT described as quality-improving: on D100 only one of
    its three seeds was NONINF.
- Interpretation follows spec §11:
  - B2 vs R0 and B3 vs R0 compare whole recipes.
  - R0 vs R1 isolates the mean-ensemble effect under a fixed recipe.
  - R0/R1 vs R2 isolates the conservative aggregation.
  - Under the spec's advantage map, R0 is mathematically equivalent to raw M3 (MATH_CHECKS §2). R0 is therefore the
    recipe control, not a new reward.

## 2. Fixed training configuration (spec §7)

- **Model and optimizer:**
  - ACE-Step 1.5 Base; NFT β = 1.0; AdamW LR 4e-5 (betas .9/.999, wd .01, grad-clip 1.0, constant schedule — the
    existing values);
  - c_ref = 1.0 on the existing velocity-MSE reference loss;
  - LoRA r8/α8 on q/k/v/o, init seed 42; BF16 autocast with fp32 LoRA master weights; TF32 off.
- **Rollouts:**
  - 4 prompts × 4 rollouts = 16 clips per optimizer update;
  - 50 inference steps, shift 1, 4 training timesteps per clip, CFG 1, 10 s;
  - 50 optimizer updates per arm.
- **Advantage:** A[p,i] = (R[p,i] − μ_p) / max(σ_batch, 1e-6), where σ_batch is the population std over all 16 scalar
  rewards. Then the unchanged NFT map r = clamp(.5 + clip(A, ±5)/10, 0, 1). This differs from Phase 2 (additive eps
  1e-4, group-wide mean) and is recorded as a deviation from Phase 2, required by the spec.
- **EMA:** decay 0.99 per optimizer step, constant with no warm-up, initialised from the initial LoRA. It is updated
  only after an optimizer step and is never the rollout policy. The NFT old policy (old_decay_type 1) stays the rollout
  policy. Raw and EMA weights are saved separately.

## 3. Calibration (spec §5)

- **Data:** one Base clip per TRAIN prompt (200), CFG 1, 50 steps, 10 s, seed rule TBD-IMPL. Cached clips are used
  only if their settings match exactly.
- **Statistics:** M3, CE and PQ are scored by the same scorer code as training. Population mean/std use ddof 0.
  AB_raw = (z_CE + z_PQ)/2, re-standardised on the same clips to z_AB.
- **Use:** stats are frozen in calibration.json; training reads it by sha256. There is no per-update recalibration and
  no reward clipping. Val and test audio are never used.
- **Abort rule:** any nonfinite score, or std < 1e-3 for any of M3, CE, PQ or AB_raw on the 200 clips → no training;
  investigate.
- **Hardware:** the calibration item may run on the RTX 5070 Ti (lane 1), so it is ready before lane 0 frees up. Its
  scorer is the same code; the card is recorded. All training, validation and test generation for comparisons runs on
  the RTX 5090 (lane 0).

## 4. Stage 0 gate (spec §6; written before Stage 0 numbers were seen)

Audiobox FAILS if any of these holds:

- any score is nonfinite;
- CE or PQ std < 1e-3 across Base clean clips;
- on Base clean D100 clips, Gaussian noise at SNR 10 dB and MP3 at 32 kbps do NOT both lower PQ with a 95% paired
  bootstrap CI upper bound < 0.

FAIL → no Phase 3 RL; report. Ambiguous mild-LPF findings are reported, never used to switch the reward.

## 5. Staged execution and mechanical stop rules (identical for all arms)

- **Stages:** S1 = updates 1–5; S2 = resume the same run to 25; S3 = resume to 50. Each stage is a controller item
  that needs the previous stage to PASS. There is no restart from scratch, and no per-arm change of LR, c_ref, EMA or
  timesteps.
- **An item FAILs and its arm stops if any of these holds:**
  1. Nonfinite loss, gradient, reward or advantage.
  2. OOM after the existing microbatch fallback. The effective batch is never reduced.
  3. Invalid audio:
     - a nonfinite sample;
     - more than 2 of 16 rollout clips silent (peak < 1e-4) in 3 consecutive updates;
     - more than 2 of 20 validation clips silent.
  4. Bookkeeping mismatch: per update ≠ 4 distinct prompts, ≠ 16 rollouts, ≠ 64 sample-timestep terms, or ≠ exactly
     1 optimizer step and 1 EMA update (zero-signal skips are logged and are not a mismatch).
  5. Severe validation collapse at any validation checkpoint (EMA weights, 20 val prompts, paired vs Base val):
     - mean ΔCLAP < −0.05,
     - OR mean ΔKL-PaSST > +0.50,
     - OR more than 2 of 20 clips invalid.

     The levels are a fraction of Phase 2's collapses (ΔCLAP −.11 to −.23, ΔKL +.6 to +.85 on D100), and they stop
     only clear collapses. Small-n FAD is never a stop rule.
- **S1 also records:** wall time per update, peak VRAM, rollouts, backward calls, terms, and optimizer steps. These
  are reported as measured throughput.
- **"Reward barely moves" is NOT a stop rule.** It is reported (spec §9). A common config change needs the user's
  approval and a restart of all arms.

## 6. Validation (spec §10)

- **Prompts:** the fixed 20 VAL prompts with paired generation seeds, at Base and at updates 10, 20, 25, 30, 40 and 50.
- **Weights:** EMA at every checkpoint (primary); raw at 25 and 50.
- **Metrics:**
  - rewards: M3, CE, PQ, AB_z, R1, R2;
  - CLAP, FAD (noisy at n = 20; descriptive only), KL-PaSST, spectral centroid/rolloff;
  - reference deviation (unified fixed-bank metric; not the on-policy log value);
  - training state: grad norm, AdamW update norm, reward/advantage std, E[A²], wall time, peak VRAM.

## 7. Checkpoints for the test set (fixed now)

- **Primary:** EMA at update 50 for every arm that reached 50. A stopped arm is reported as stopped, with no test
  substitute.
- **Secondary, validation-selected, same rule for all arms:**
  - Candidates: EMA checkpoints {10, 20, 25, 30, 40, 50} whose validation paired point estimates satisfy ΔCLAP ≥ −0.01
    and ΔKL-PaSST ≤ +0.05 vs Base.
  - Pick the highest validation mean of (z_M3 + z_AB)/2. Ties go to the earlier update.
  - No candidate → NA.
  - Disclosure: this score equals R1's objective; it is used for all arms because the spec says "prefer higher M3/AB".
- **Also reported:** raw weights at update 50.
- No test result is opened before all three arms have finished or stopped and all test items are done.

## 8. Test evaluation and statistics

- **Protocol:** the existing 100 TEST prompts with the existing EVD protocol (CFG 1, 50 steps, 10 s, seed k0), on the
  RTX 5090. B0–B3 test outputs are reused only if prompts, settings, card and evaluator match. Otherwise they are
  regenerated on lane 0 and labelled.
- **Metrics:** M3, CE, PQ, AB_z, R1, R2, CLAP, FAD, KL-PaSST, spectral centroid/rolloff.
- **Comparisons:** paired deltas vs Base and vs R0, with prompt-paired bootstrap 95% CIs (4,000 draws; FAD and
  KL-PaSST recomputed in each of 1,000 resamples; numpy default_rng(42)).
- **Labelling:**
  - The quality gate (GQ: CLAP lower ≥ −.01, FAD upper ≤ +.50, KL upper ≤ +.05, at least one improvement) is reported
    for every arm; +.51 is a FAIL.
  - One training seed is a pilot: CIs are prompt uncertainty, not seed variability. No claim of across-seed
    robustness.
  - Optimized rewards (M3, CE, PQ, AB, R1, R2) are not independent quality evidence.

## 9. Predictions written now (MATH_CHECKS §5, §9, §10)

- P1. R0 raw u50 |ΔM3 vs Base| on validation < 0.05. The movement budget LR·steps is about 1/10 of Phase 2 c_ref = 1.
- P2. EMA u50 displacement is 0.2–0.35 of raw u50 (EMA keeps 0.605 weight on the init after 50 steps).
- P3. The ±5 advantage clip never binds (|A| ≤ √12 = 3.46).
- P4. If Audiobox has larger between-prompt variance than M3, then E[A²] for R1/R2 is below R0's. R1/R2 then take
  weaker steps for a structural reason, which is reported as a confound.

## 10. Budget and order

- **Budget:** 3 arms × 50 updates = 150 optimizer updates, 2,400 rollouts, 9,600 sample-timestep terms, plus
  calibration, validation and test.
- **Order on lane 0:** S1 of R0, R1 and R2 → S2 for all three → S3 for all three → test. An arm that stops does not
  stop the others.
- **Priority:** above not-yet-started Phase 2 items on lane 0. Running and already-submitted jobs are untouched.
- **Minutes:** TBD-IMPL after the S1 throughput measurement.

---

## Amendment A1 (2026-12-20 16:05Z = 12/21 00:05 Taiwan; user request; still before any Phase 3 result)

The official R0/R1/R2 settings are unchanged. Everything below is saving, logging or evaluation that does not touch the
training trajectory. A CPU test must show that the trajectory is bit-identical with and without the diagnostics.

**A1.1 Weights.** Raw and EMA LoRA weights are saved separately at every checkpoint (5, 10, 20, 25, 30, 40, 50).
Optimizer, EMA, RNG state and counters are saved at each stage end.

**A1.2 Raw/EMA validation analysis.**

- **Items:** lane-1 items `P3_RAWEMA_<arm>_S2` (checkpoints 5/10/20/25) and `_S3` (30/40/50). Each runs after its
  training stage.
- **What they evaluate:** raw weights, EMA weights and Base, on the same RTX 5070 Ti, with the 20 val prompts and the
  paired seeds. Metrics: M3, CE, PQ, AB_z, R1, R2, CLAP, FAD (descriptive), KL-PaSST, centroid/rolloff, and policy
  drift (unified fixed-bank reference deviation vs Base).
- **Status:** analysis only. These results never choose the primary or secondary test checkpoint (§7 stays as
  written). Lane-0 in-chain validation is unchanged.

**A1.3 Stop rule scope.** §5.5 (severe collapse) applies to every weight set validated in-chain on lane 0: EMA at every
checkpoint, and raw at 25 and 50.

**A1.4 Logged training magnitude** (instead of inferring it from LR × updates):

- **Every update:** the AdamW update norm ‖θ_t − θ_{t−1}‖ over the trainable LoRA parameters (fp32), and the cumulative
  drifts ‖θ_t − θ_0‖ (raw) and ‖θ^EMA_t − θ_0‖.
- **At checkpoints:** ‖ΔW‖_F = Σ_modules ‖s·B·A‖ for raw and EMA, and their ratio.
- **At each checkpoint, a gradient decomposition** on one fixed microbatch, with RNG and gradient buffers restored:
  ‖g_NFT‖, ‖g_ref‖ (c_ref-weighted) and cos(g_NFT, g_ref).

**A1.5 R0 invariance check in the real run.** In every R0 update, advantages are computed from raw M3 and from z_M3.
The update passes if max|ΔA| ≤ 1e-5 and max|Δr| ≤ 1e-6 (fp32). A violation is an implementation error, and the R0
item FAILs.

**A1.6 Diagnosis if arms end near Base** (validation, update 50; single seed, so every label is DESCRIPTIVE).

- **"Near Base" for an arm:** raw u50 vs Base has |ΔM3| < 0.05 with a 95% CI that includes 0, AND the ΔAB_z CI
  includes 0.
- **Four labels**, each assigned independently of the others, so more than one can hold:

| Label | Mechanical condition (fixed now) | Reading |
|---|---|---|
| D-EMA (EMA dilution) | Raw u50 is NOT near Base, EMA u50 is near Base, and the EMA/raw ‖ΔW‖ ratio is ≤ 0.40 | The effect exists in the raw policy; the EMA hides it |
| D-REF (strong-reference limit) | Raw drift grows < 10% from update 30 to 50, AND at checkpoints 40 and 50 cos(g_NFT, g_ref) ≤ −0.5 and ‖g_ref‖/‖g_NFT‖ ≥ 0.5 | NFT and reference pulls balance; more updates are unlikely to help at c_ref = 1 |
| D-STEP (LR/updates insufficient) | Raw drift grows ≥ 25% from update 30 to 50, cos > −0.5 at checkpoints 40/50, and raw val M3 at u50 > u25 (point estimate) | Movement is still budget-limited |
| D-ENS (ensemble has no effect) | Assessable ONLY if R0 raw u50 is NOT near Base: then the R1−R0 and R2−R0 val CIs include 0 for M3, AB_z and CLAP | If R0 does not move, the label is "ensemble effect not identifiable", never "no effect" |

- If none of the four labels holds, the arm is reported as "unexplained".
- Any extension follows `EXTENSION_DESIGN_P3.md`. Nothing is extended without the 50-update validation results and
  the teammate's and the user's confirmation.

## Amendment A2 — deployment choices (2026-12-20 ~17:10Z, before any Phase 3 training or test result exists)

Written before deployment of wave 26a. Every choice below was made without any R0/R1/R2 result, Base calibration, or
Phase 3 test result. Stage 0 offline results (B0–B2 existing clips) were known at the time and do not enter any choice.

- **A2.1 Item table / order.** 23 controller items (IMPLEMENTATION_P3.md §6). Lane 0 (RTX 5090): every Phase 3 item has
  priority 117 and plan order S1×3 → S2×3 → S3×3 → TEST_B0 → TEST_R0/R1/R2 → TEST_B123, which is placed after the
  existing matched-LR item (117) and before ACE-Step v1 (118). The S1 items also wait (`after_ended`) for
  `P2_LR_ddpo_lr4e5_s42`, which pins that ordering. Lane 1 (RTX 5070 Ti): P3_CAL 80, P3_VALREF 81, RAWEMA 82,
  TEST_STATS 83, all ahead of the remaining Phase 2 lane-1 items. `controller.minutes` = 3 × the estimate (time limit only).
- **A2.2 Test seed rule.** `seed_rule: formal_test` = `seed_for("expr4_test", sample_id)`, which is the seed of the
  existing Expr4 formal test clips. This replaces §8 "seed k0", so every model shares one seed per prompt with the formal test.
  B0–B2 are **regenerated** (`reuse_formal: false`) on the same code path and card as the arms, and the old formal clips are kept
  only for an offline parity note. All test clips are scored by one evaluator on one card.
- **A2.3 B3 identity.** B3 = `P2_Q4_modern_highstrong_s42` round 200 (Phase 2 NFT, c_ref 1.0, seed 42, LR 1e-4, 5090).
  This is the "NFT c=1 s42" row of the Phase 2 master table (quality gate FAIL on D100). It has no test clips and is regenerated
  in P3_TEST_B123.
- **A2.4 Validation references.** 19 of the 20 VAL prompts have a MusicCaps reference in the course archive, so validation
  KL / FAD use 19 prompts (`min_refs: 18`). M3, Audiobox and CLAP use all 20.
- **A2.5 Calibration pin.** The YAMLs carry `calibration_sha256: null`. S1 records the sha256 of `ext/P3_CAL/calibration.json`
  inside the train fingerprint. S2 and S3 resume only if their fingerprint matches, so a changed calibration file is refused.
  The test items record the sha256 they used.
- **A2.6 Environment.** The three Phase 3 paths (Audiobox pylib, Audiobox snapshot, MusicCaps mp3 folder) come from the
  environment or from `$EXPR4_ROOT/ext/phase3_site.json` on the cluster (paths only, not in git). The Audiobox weights stay
  sha256-pinned (`a5a3c241…d014e`). The controller code is unchanged.
- **A2.7 CPU tests.** The laptop's Windows torch build crashes (access violation in its CUDA probe) inside
  `test_phase3_trainer.py`. This is an environmental crash, not a test failure. The Phase 3 suites therefore run on the lab
  CPU in the training venv (job record in the deploy record). A real test failure blocks deployment.

## Amendment A3 — early raw/EMA at update 5 on the 5070 Ti (2026-12-21 ~02:00Z, before any S1 result was read)

- New analysis-only items `P3_RAWEMA_R{0,1,2}_S1` (lane 1, priority 82). Each runs after its own arm's S1 and evaluates
  raw and EMA at u5 plus same-card Base on the 20 VAL prompts. The code and protocol are identical to the A1.2 RAWEMA
  items: paired seeds; M3, CE, PQ, AB_z, CLAP on 20 prompts; KL-PaSST / FAD on the 19 prompts that have a MusicCaps
  reference.
- Purpose: (1) raw/EMA evidence from u5 a few hours earlier, while the 5070 Ti would otherwise be idle; (2) a live
  check of the lane-1 evaluator chain on real Phase 3 checkpoints before the official RAWEMA items run.
- Each item writes only into its own experiment folder and reads the arm checkpoints read-only. It never selects a
  checkpoint and does not change S2/S3, the official RAWEMA items (`P3_RAWEMA_*_S2` remains the official u5 record),
  or any test.
- Evaluation sample (A2.4 restated): the 20th VAL prompt (`e4_val_006`) has no clip in the course MusicCaps archive.
  KL / FAD therefore use the other 19 prompts, and every other metric uses all 20. The sample is fixed and the same for
  all arms and checkpoints, and the 19-prompt restriction is stated next to every KL / FAD value.

## Amendment A4 — cross-seed replication s43 / s44 (2026-12-21 ~03:20Z, before any seed-42 u50 validation or test result was read)

- **Scope.** Full triplets R0/R1/R2 at seed 43 and at seed 44: 6 arms × S1/S2/S3 (50 updates). The protocol is
  identical to seed 42: calibration file, LR 4e-5, c_ref 1, LoRA r8/α8, 4 × 4, 50 steps, 4 timesteps, CFG 1, 10 s,
  EMA .99, checkpoints/validation rounds, stop rules. Only the seed differs. Through the existing `overrides.seed`
  path (as in the Phase 2 s43/s44 replications) the seed salts the rollout and timestep seeds and sets the LoRA init
  seed. Seed-42 resolution is byte-identical (regression test `test_a4_seed_path`). Each seed-arm has its own run
  folder (`P3_<arm>_s<seed>_run`) and never resumes from another arm or seed.
- **Unconditional, both seeds, all three arms.** No single favourable arm or seed is chosen. Replication is needed for
  any arm comparison whatever seed 42 shows, so no release gate depends on seed-42 results.
- **Order (RTX 5090, lane 0, priority 119).** The s43 S1 items start only after the formal seed-42 test chain ended
  (`after_ended: P3_TEST_B123`). Then s43 S1×3 → S2×3 → S3×3 → s43 tests ×3. The s44 S1 items start only after the
  three s43 tests ended, and s44 follows the same pattern. The seed-42 schedule and test are not delayed.
- **Evaluation.** Each seed-arm is tested like seed 42 on the same card with `formal_test` seeds: EMA u50 (primary per
  seed), raw u50, validation-selected EMA. The shared B0 is `P3_TEST_B0` (same card, same seeds), so seed-42 B0 is
  reused, not regenerated. Statistics per seed: `P3X_TEST_STATS_s43/s44` (lane 1). Raw/EMA validation analyses:
  `P3X_RAWEMA_*` (lane 1, analysis only).
- **Reporting rule.** Seed 42 stays the preregistered primary result (§7). s43 and s44 are reported per seed and
  pooled descriptively (mean and range of the per-seed paired deltas vs B0). An arm difference is called replicated
  only if its sign matches in all three seeds and the seed-42 CI excludes 0. Test results never select checkpoints,
  extensions or further runs.
- **Not deployed (HOLD):**
  - A1 extensions 100/200 updates: need the teammate's agreement.
  - R3 = z_Audiobox: needs the teammate to approve the scope.
  - v1 DDPO: not implemented for v1.
  - v1 reward-ensemble arms, DDPO/NFT matched-regularization controls, Rubric single-factor controls, adaptive
    reference V2: each needs new code, a prereg and its own review.
