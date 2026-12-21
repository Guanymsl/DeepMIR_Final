# Study 4 (adaptive group size): pre-registered predictions

Frozen 2026-12-15, before any new-RM scoring. No formal training is planned (RECORD section 9). The SHA-256 of this file
is in `PREREG_HASH.txt`. Any later change must be a new file with a new hash.
Basis: RECORD.md sections 5–8. The independent check (verdict PASS, corrections applied) found no error in S4.1–S4.4;
caveats are included below.

## A. Offline replication with the new RM (A0 pool, 16 clips per prompt; `alloc_sim.real_resampled`, `adaptive_bias_real.part_pool`)

P4-A1. Oracle-Neyman gain (LOO, W1, parallel γ = 0) ≤ 1/H_batch + 0.01. If d0_new ≥ 15, the gain is < 1.05.
P4-A2. var_prop (allocation ∝ pilot s²) under W1: ≤ 0.90 of fixed G for LOO and ≤ 0.60 for current.
P4-A3. For the current estimator, neyman_oracle under W1 is ≤ 1.01 of fixed G (parallel γ = 0 and γ = 1).
P4-A4. Two-stage median rules on the new-RM pool. The LOO bias factor is in [0.62, 0.78] for "continue if high" and in
       [1.22, 1.38] for "continue if low". The Gaussian prediction is 0.715 / 1.285.
P4-A5. The m ≥ 1 split estimator (split_eb) has a bias factor within 0.98–1.02 for every prompt.
P4-A6. No feasible rule (eb_neyman, sequential, gradvar, var_prop, random) exceeds 1.02 of fixed G under W1 with
       either estimator when d0_new ≥ 15.

## Decision rules

- If P4-A1 gives a gain < 1.05 → close the adaptive-allocation topic for this project. Keep fixed G.
- If the gain is ≥ 1.10 and d0_new ≤ 8 → propose a history-based (current-reward-independent) Neyman allocation with a
  LOO-type estimator and W1 weights. It needs approval for a code change. Rules that reuse the pilot are excluded
  unless they use a split with m ≥ 1, or randomised continuation with a known probability.
- Any result outside the P4-A4 ranges → the projection-model bias formula does not transfer to the new RM. Record it as
  [NEGATIVE].
