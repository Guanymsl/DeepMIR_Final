# Study 2 (shrinkage and advantage estimation): pre-registered predictions

Frozen 2026-12-15, before any new-RM scoring and any formal training. The SHA-256 of this file is in `PREREG_HASH.txt`.
Any later change must be a new file with a new hash.
Basis: RECORD.md sections 5–8. The independent check (verdict PASS, corrections applied) found no error in S2.0–S2.2.

## A. Offline replication with the new RM (A0 pool, 16 clips per prompt; main = instrumental panel; all 20 = sensitivity)

P2-A1. Boundary rule (Theorem S2.0). Fit limma d0_new on the new-RM pool. Compare current with pooled (LOPO prior)
       against the held-out Z target at G = 4 and G = 8. Prediction: current ≥ pooled iff d0_new < G + 1.
       Cells with |d0_new − (G+1)| < 2 count as boundary cells and are excluded.
       Pass if every non-boundary cell has the predicted sign.
P2-A2. Raw target (Theorem S2.1, α = 0). The held-out-corrected ratio ρ²(current, A*)/ρ²(mean, A*) is ≤ 0.95 at G = 4
       and lies within 0.05 of κ_G² H_new·G/(G−1). Pass if both hold.
P2-A3. Robust choice. EB_lopo is within [0.97, 1.03] of mean-centring on the raw target, and ≥ current on the held-out
       Z target, at G = 4 and G = 8.
P2-A4. Geometry check (weak_limit_geometry Part C on the new RM). EB_lopo is within [0.95, 1.05] of mean in all three
       geometries at G = 4.
P2-A5. Clamp. In every formal run with G ≤ 16, max |a| ≤ √(G−1) and the ±5 clamp never fires (0 events). This is
       deterministic (P1); a violation means a code change.

## B. Formal training (RECORD section 9b; needs approval)

Design: NFT A3, G = 4, current vs EB/limma (prior fitted on the pool before training), 160 updates, 3 seeds each.
Endpoint: dev-split new-RM reward gain. The final confirmation set is not used.

P2-B1 [HYPOTHESIS, "no harm"]. |gain(EB) − gain(current)| < 2 pooled seed-SDs.
       Falsified if EB is worse by more than 2·SD_seed.
P2-B2 [HYPOTHESIS]. The per-update gradient-norm SNR, computed as in Study 1 Lemma S1.3 within each run, is not lower
       for EB than for current. Reported with a bootstrap CI.
P2-B3. A superiority test is not pre-registered. The predicted ESS gain of 1.08–1.18 is too small to separate with
       3 seeds.

## Decision rules

- Switch the default estimator to EB/limma only if P2-A1 to P2-A3 pass and P2-B1 is not falsified.
- If P2-A1 fails in a non-boundary cell → Theorem S2.0's Gaussian or conjugate assumptions do not describe the new RM.
  Record a [NEGATIVE] result and keep the current estimator.
