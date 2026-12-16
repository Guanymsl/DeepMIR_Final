# Study 1 (group size G): pre-registered predictions

Frozen 2026-12-15, before any GPU timing test, any new-RM scoring and any formal training. The SHA-256 of this file is
in `PREREG_HASH.txt`. Any later change must be a new file with a new hash; this file stays as it is.
Basis: RECORD.md sections 5–8 (old RM, CPU only). The independent check (verdict PASS) found no error in S1.1–S1.3.

## A. GPU timing test (RECORD section 9a; does not need the RM)

P1-A1. Update time with the current sequential generator is linear in G. The T2 per-phase timings at G ∈ {2, 8, 32}
       fit T = c0 + c1·G with every residual < 10% of the observed time, and |c0| < 1.5 s.
P1-A2. The NFT B = 1 peak VRAM differs by < 0.5 GiB across G ∈ {2, 8, 32} (10-s clips).
P1-A3. Batched generation, if supported: the batched/sequential time-per-clip slope ratio is reported.
       Prediction [HYPOTHESIS, weak]: the ratio is ≥ 0.7, i.e. little batching gain at microbatch-sized latents.
       Consequence if the ratio is < 0.7: RECORD conclusion 4 ("fixed rollouts ≈ fixed GPU-min") is rejected for
       batched generation, and the cost model is refitted.
P1-A4. DDPO with G ≤ 8 peaks below 15 GiB.

## B. Offline replication with the new RM (RECORD section 9; pool of 16 clips per prompt, instrumental panel)

P1-B1. Held-out-corrected ρ²(current, A*) at G = 2, 4, 8 lies within 0.05 of the prediction κ_G²·H_new, where H_new is
       computed from the new RM's limma d0. Pass if all three are within 0.05 or inside the bootstrap 95% CI.
P1-B2. ρ²(mean, A*) after the correction equals (G−1)/G. This is an identity; failure means a pipeline bug, not a
       scientific result.

## C. Formal training (RECORD section 9b; needs approval)

Design: NFT A3, B = 1, G ∈ {2, 4, 8}, fixed N_tot = 640 rollouts, same learning rate, 2 seeds per G.
Endpoint: dev-split new-RM reward gain at matched rollouts. The final confirmation set is not used.

P1-C1 [HYPOTHESIS]. All three G are below the old-RM noise-scale lower bound (≥ 8 clips), so no G differs from G = 4 by
       more than 2 pooled seed-SDs.
       Pass (consistent) if |gain(G) − gain(4)| < 2·SD_seed for G = 2 and G = 8.
       Falsified if either difference exceeds 2·SD_seed.
P1-C2 [HYPOTHESIS, direction only]. If a difference exists, the order is G = 8 ≥ G = 4 ≥ G = 2 at matched rollouts
       (from G*_cur ≥ 5). Reported, not used for any decision, because 2 seeds have low power.
P1-C3. The gradient-norm fit of Lemma S1.3 is repeated with the new RM. Prediction: the robust fit gives
       C/A_hi ≥ 4 clips. That would mean G = 2 is below the critical batch, so per-rollout efficiency is not limited
       by G.

## Decision rules

- If P1-C1 passes → keep G = 4 (no evidence that G should change).
- If G = 8 beats G = 4 by > 2·SD_seed → consider G = 8 under the fixed-GPU-min budget, but only after the P1-A results.
- If G = 2 beats G = 4 by > 2·SD_seed → this contradicts S1.1–S1.3 under the old-RM variance components. Record it as a
  theory failure and re-estimate V_w/V_b with the new RM.
