# Study 5 — Reward Uncertainty: pre-registered predictions (v1)

Frozen 2026-12-15, before any formal experiment and before the new team reward model (RM) exists. The sha256 of this
file is in `PREREG_HASH.txt`. Any later change goes into a new versioned file (`PREDICTIONS_PREREG_v2.md`) with its own
hash; this file is not edited. Basis: `RECORD.md` §5 (theory), §7 (synthetic), §8 (old-RM real data).

## Data and splits

A0 10-s baseline pool: the 10 instrumental prompts × 16 clips already generated (`study10s_instrumental_splits_v1`);
held-out evaluation only on the dev panel / dev screen prompts of the same split file. Files named
frozen_candidate_list are not used. Outputs are aggregates only.

## Stage 0 (no training) — measurements on the new RM

Definitions: z = within-prompt z-score; error = |z_newRM − z_truth| with truth ∈ {Audiobox PQ, Audiobox CE}; σ̂ = the
cheapest uncertainty the new RM's architecture allows, chosen in this order: head ensemble on cached features (M = 5
seeds), MC dropout (T = 64) if the head has dropout, otherwise test-time-augmentation spread over the 7 mild probes of
R2. Ratio ρ_W = mean over prompts of SD_within(σ̂) / SD_within(r̂).

- P5-1 [HYPOTHESIS]: ρ_W < 0.10 for the chosen σ̂ (old RM MC dropout: ≈ 0.017).
- P5-2 [HYPOTHESIS]: partial Spearman(σ̂, error | z_newRM) < 0.10 for PQ and for CE (old RM: 0.044 / 0.027).
- P5-3 [HYPOTHESIS]: offline best-of-16 with r̂ − kσ̂ (σ̂ in r̂-z units), k ∈ {1, 2}, changes the selected clip in at
  most 2 of the 10 prompts, and the mean PQ-z of the selection changes by less than 0.10 in absolute value.
- P5-4 [HYPOTHESIS]: a cross-evaluator disagreement penalty (|z_newRM − z_CLAP|, k = 1) lowers the mean PQ-z of the
  best-of-16 selection (point estimate < 0), as it did for the old RM (−0.34).
- P5-5 [PROVEN consequence, checked as a sanity test]: a σ̂ that is constant within each prompt leaves every G = 4
  group advantage unchanged (max |Δa| < 1e-9 on the pool).
- P5-6 [HYPOTHESIS, conditional]: if P5-2 fails (σ̂ informative), the best k for offline best-of-n on the pool
  (grid 0–4) is non-decreasing in n ∈ {2, 4, 8, 16} (T3).

Gate G5-0 (decision rule, fixed now): Stage 1 runs only if ρ_W ≥ 0.05 AND partial Spearman ≥ 0.10 with within-prompt
permutation p < 0.05 for PQ. Otherwise the uncertainty-aware training arm is not run and the null is recorded.

## Stage 1 (only if G5-0 passes) — training

NFT arm A3, 640 updates, 2 seeds, matched seeds; arms: scalar reward vs calibrated Bayesian-shrinkage reward
(τ² and the calibration factor fixed from Stage 0; no free k).

- P5-7 [HYPOTHESIS]: the growth of the gap (training-reward z minus Audiobox PQ z on the held-out dev panel) between
  update 0 and update 640 is at least 25 % smaller for the shrinkage arm (mean over seeds).
- P5-8 [HYPOTHESIS]: the held-out Audiobox PQ of the shrinkage arm at update 640 is not lower than the scalar arm's
  by more than 0.10 within-panel SD.
- P5-9 [HYPOTHESIS]: confidence down-weighting of advantages (if run as an extra cell) changes no held-out metric by
  more than 0.05 SD (T1 + T6).

## Analysis plan

Prompt-level bootstrap (10 000 resamples) for Stage 0 CIs; within-prompt permutation (2000) for correlations; seed-
paired differences for Stage 1, reported with all seeds. No interim looks at Stage 1 evaluation metrics before update
640. Deviations from this plan are listed in `RECORD.md` §10 with reasons.
