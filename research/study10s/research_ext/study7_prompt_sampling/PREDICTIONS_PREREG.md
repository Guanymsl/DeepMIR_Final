# Study 7 — Prompt Sampling Strategy: pre-registered predictions (v1)

Frozen 2026-12-15, before any formal experiment and before the new team reward model (RM) exists. The sha256 of this
file is in `PREREG_HASH.txt`. Later changes go into a new versioned file with its own hash. Basis: `RECORD.md` §5
(including the corrections after the independent check), §7, §8.

## Data

Training prompts: the 1335 instrumental policy-train prompts; clusters: k = 8 k-means on CLAP text embeddings
(`s7_prompt_data.py`, frozen labels). Held-out: dev panel (20) and dev screen (80) instrumental prompts. Files named
frozen_candidate_list are not used. Aggregates only.

## Stage 0 (no training)

Score the A0 10-s pool (10 instrumental prompts × 16 clips) with the new RM.

- P7-1 [HYPOTHESIS]: ICC(1) of the new RM across the 10 prompts is < 0.20, and the split-half reliability of one
  G = 4 group mean (4000 resamples, Spearman–Brown form) is < 0.50 (old RM: −0.024 / 0; CLAP: 0.326 / 0.66).
- P7-2 [STANDARD RESULT check]: the measured split-half reliability agrees with Spearman–Brown G ρ/(1 + (G − 1) ρ) from
  the ICC within 0.10.

Gate G7-0 (decision rule, fixed now): difficulty / variance / learning-progress samplers are trained only if the
reliability of one G = 4 group is ≥ 0.30. Easy-first and easy→hard curriculum samplers are not trained in any case
(predicted collapse, RECORD §5 P6, §7 MC-2) — a design decision, recorded as such.

## Stage 1 — NFT arm A3, 640 updates, 3 seeds per cell, matched seeds

Cells: uniform; stratified over the k = 8 clusters (unweighted); hard-first at cluster level with a 30 % uniform floor,
unweighted (only if G7-0 passes).

- P7-3 [HYPOTHESIS]: stratified vs uniform: the held-out mean score (new RM and Audiobox PQ, dev panel + screen)
  differs by less than 0.10 within-set SD; the worst-cluster held-out score difference has a point estimate ≥ 0.
- P7-4 [HYPOTHESIS]: collapse monitor — the effective number of clusters sampled is ≥ 7.5 for uniform and stratified
  and ≥ 5 for hard-first with the floor; no cluster receives > 35 % of updates in any cell.
- P7-5 [HYPOTHESIS]: hard-first (if run) has a held-out mean-score difference vs uniform with point estimate ≤ 0 unless
  a cluster shows a growing proxy-minus-Audiobox gap (hacking); in that case hard-first's gap growth is smaller than
  uniform's.
- P7-6 [HYPOTHESIS]: the proxy-minus-Audiobox-PQ gap (training-reward z minus held-out PQ z) at update 640 is not larger
  for stratified than for uniform by more than 0.10 SD.

## Analysis plan

Seed-paired differences with all seeds reported; cluster-level metrics on the frozen k = 8 labels; no IW in Stage 1
(the bias Σ (p − q) h_i is accepted and reported as KL(p ‖ q) = 0.064 for stratified). Deviations are listed in
`RECORD.md` §10.
