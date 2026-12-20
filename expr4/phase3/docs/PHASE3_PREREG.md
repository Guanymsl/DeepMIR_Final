# Expr4 Phase 3 — preregistration (draft v1, 2026-12-20 16:10Z = 12/21 00:10 Taiwan)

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
