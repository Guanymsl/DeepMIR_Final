> Public copy, redacted: node name and frozen-holdout file name replaced. The deployed original has sha256 prefix 1410fbdd; it was written before any k = 16..31 data existed. Deployed 2026-12-16 18:51 +08 after independent review (ADOPT).

# PREREG_P22D_BON: Best-of-N pool extension to k = 0..31 (Track A, dev_panel_instr)

- **Written:** 2026-12-16, 17:45-18:10 +08 (09:45-10:10 UTC), by Claude (author of the phase-22d candidate).
- **Data state at writing:** no k = 16..31 clip exists. `results/study10s/track_a_bon` did not exist at 09:45 or at
  10:00 UTC (read-only listing), and no phase-22d controller item exists or has run.
- **Known before writing, besides §0:** t22_formal_a1 (job 1534) ended FAIL (DDPO parity gap), so the A1 u640 arm depends on
  the retry added by the same deploy (§1).
- **Freezing:** this file is copied byte for byte into `reviewed/study10s_bon_p22d_v1/prereg/`. The bundle's SHA256SUMS pins
  it, and run_job.py pins its sha256 (`T22D_PREREG_SHA256`), so a changed file stops every phase-22d job before it
  launches. Any later change goes to a dated amendment file written before the affected data are scored.

## 0. What was already seen (stated plainly)

This extension was decided **after** the phase-22 u160 results were known. Seen before writing:

| u160 eval (RTX 5070 Ti, 20 prompts × k 0..15, paired with A0) | A3 (t22_eval_a3_u160_r2) | A1 (t22_eval_a1_u160) |
|---|---|---|
| ΔM3 mean [95 % CI] | +0.613 [0.510, 0.729] | +0.085 [0.013, 0.169] |
| ΔPQ | +0.092 [0.014, 0.177] | −0.136 [−0.226, −0.043] |
| ΔCE | +0.427 [0.307, 0.558] | −0.089 [−0.191, 0.012] |
| ΔCLAP | −0.004 [−0.030, 0.021] | −0.020 [−0.036, −0.005] |
| bw30 < 4 kHz share | 0.728 → **DEGENERATE** | 0.4875 |
| flags | REWARD_RISES, OVEROPT_SUSPECT, DEGENERATE | REWARD_RISES, OVEROPT_SUSPECT |

Also seen earlier: the A0 k = 0..15 pool and its offline M3 Best-of-N curve. That analysis is `study10s_2026-12-15/math/bon/`,
`bon_m3_primary_instr20.json`, with σ_w 0.687 and R(16) 1.54.

What follows from this:
- Any choice in this file could have been influenced by those numbers. The endpoints below were therefore chosen to
  describe the whole curve and every arm, not a favourable subset.
- Every result of this extension is exploratory, on a single training seed and 20 development prompts. No result here is
  a confirmatory claim about the methods.

## 1. Scope and what this does not change

- **Arms.** Each arm's pool is 20 `dev_panel_instr` prompts × 32 candidates, k = 0..31.
  - **A0:** base model, no LoRA (every lora_B == 0).
  - **A3 u160:** the selected screening checkpoint, `t22_screen_a3_lr1em4` update 160, sha256 53a84918…
  - **A1 u160:** `t22_screen_a1_lr6em4` update 160, sha256 e57d4f7c…
  - **A1 u640:** milestone 640 of the PASS A1 formal run, resolved exactly as t22_panel_a1_u640 resolves it.
    - t22_formal_a1 (job 1534) ended FAIL on a DDPO rollout/recompute parity gap. The same phase-22d deploy adds its
      retry, t22_formal_a1_r2: same seed, config and RTX 5070 Ti, with one engineering deviation (DESIGN_P22D.md
      "Deviation"). The u640 checkpoint is therefore the retry's, if it ends PASS.
    - If no A1 formal item ends PASS, the u640 items never launch and the arm is reported missing.
    - Its k = 0..15 half comes from t22_panel_a1_u640, so that item must PASS too, from the same checkpoint.
- **Pools.**
  - k = 0..15 are the existing clips, generated on the RTX 5070 Ti: jobs 1500 / 1502 for A0, t22_panel_* for the trained
    arms.
  - k = 16..31 are new, generated on the RTX 5090 node.
  - Generation is unchanged: configs/standard_nft.json sha 9cbb0016 (50 steps, shift 1.0, guidance 1.0, conditional,
    `[Instrumental]`), duration 10 s, 48 kHz stereo PCM16.
  - Seeds are `seed_for("study10s", example_id, k)`, the derivation of k = 0..15 extended to k. The 640 seeds are checked
    to be distinct.
- **Holdout.** `frozen_candidate_list`, including the frozen final confirmation set (items 301–600), is never opened,
  generated or scored. Only the 20 `dev_panel_instr` prompts are used.
- **Phase 22 is unchanged.**
  - The Phase 22 protocol (PREREG_P22_TRACK_A.md 19ed169c, REWARD_HACKING_MONITOR_PREREG.md, SCREEN_GUARD_PREREG) and all
    its items, gates, thresholds and flags.
  - The A3 stop: t22_formal_a3 never launches, and the DEGENERATE rule is not touched.
  - No Best-of-N result feeds back into any controller gate.

## 2. Measurements

**Scoring.**
- Each arm's 640 clips (k = 0..31) are scored in one pass on the RTX 5090 node, so every pool is scored by one scorer on
  one GPU type.
- The k = 0..15 clips are rescored. The RTX 5070 Ti scores from t22_eval are not mixed in.
- The scorers are the t22_eval ones, unchanged:

| Metric | How it is computed |
|---|---|
| M3 | step.py `--mode score`, subprocess transport, FREEZE.json verified, TF32 off and deterministic flags inside the adapter, microbatch 1 |
| CLAP | LAION-CLAP with M3's checkpoint |
| Audiobox | PQ / CE / CU / PC |
| MuQ-MuLan | cosine |
| Spectral | centroid, rolloff85, hf_ratio, bw30 (evalx.signal_metrics) |
| From the gen10 rows | trailing_silent_seconds, silence_fraction, clipping_ratio |

**Hardware labels.**
- Every row records gen_gpu (the generation GPU from its gen10 row), score_gpu and pool_half (k0_15 or k16_31).
- k = 0..15 is RTX 5070 Ti and k = 16..31 is RTX 5090. Acceptance refuses any other combination.

## 3. Estimator

**Notation and the BoN rule.**
- Fix an arm, a prompt p and its candidates k = 0..M−1 with M = 32. S_pk is M3 and x_pk is a metric.
- Best-of-N picks the candidate with the largest S in a uniformly random N-subset. A tie goes to the lower k (stable
  order).

**Exact expectation (order statistics, no Monte Carlo).**
- Let x_(r) be the metric of the candidate ranked r by S (r = 0 is the best). Then
  T_N^x(p) = Σ_r w_{M,N}(r) · x_(r), with w_{M,N}(r) = C(M−1−r, N−1) / C(M, N).
  This is `bon10.bon_weights`, unchanged.
- The rank-r candidate wins exactly when it is in the subset and the other N−1 members come from the M−1−r lower-ranked
  candidates.
- N ∈ {1, 2, 4, 8, 16, 32} (nested).
- μ_N^x = mean_p T_N^x(p), and dq_N^x = μ_N^x − μ_1^x, where μ_1 is the pool mean.

**Scales** (as apply_prereg_m3.py, with M = 32).
- σ_w = mean_p sd_k(S_p·) / c4(32), with c4(n) = √(2/(n−1)) Γ(n/2) / Γ((n−1)/2). σ_q is the same for metric q.
- R_N = dq_N^{M3} / σ_w, and Q_N(q) = dq_N^q / σ_q.
- ρ_q and β_q are the pooled within-prompt correlation and slope of q on M3, after removing prompt means.
- TR_N(q) = dq_N^q − β_q · dq_N^{M3}.

**Uncertainty.**
- Prompt-cluster bootstrap: B = 10 000, numpy default_rng seed 20261216, 20 prompts resampled with replacement, every
  statistic re-estimated in each replicate (σ, β included), percentile 95 % CI.
- Between-arm contrasts use the same prompt draw for every arm, paired by prompt.

**Unit of analysis.** The prompt. Single training seed: the CIs cover prompt and sampling variation only.

## 4. Endpoints

### Primary

- **PE1, Best-of-N transfer.**
  - dq_32^q for q ∈ {PQ, CE, CLAP}, in each of the 4 arms (12 estimates).
  - Family: 12. Bonferroni α* = 0.05 / 12, CI level 1 − α*.
  - "Transfers" means the α* CI is above 0. "Negative transfer" means it is below 0.
  - All 12 are reported regardless of outcome.
- **PE2, inference-time compute versus training.**
  - D(q, U) = μ_32^q(A0) − μ_1^q(A1 uU) for q ∈ {M3, PQ, CE, CLAP} and U ∈ {160, 640} (8 estimates, paired by prompt).
  - Family: 8, Bonferroni α* = 0.05 / 8.
  - This asks whether 32× sampling of the base model with M3 selection reaches the quality of an RL-trained policy at
    N = 1.
  - The matched-N contrasts μ_N(A1 uU) − μ_N(A0) for all N are secondary.

### Secondary (each with its 95 % CI)

- **S1, curves.** μ_N^x and dq_N^x for every metric, N ∈ {1, 2, 4, 8, 16, 32}, every arm.
- **S2, diminishing returns.**
  - Per-doubling increments δ_j = μ_{2^j} − μ_{2^{j−1}}, for j = 1..5.
  - The ratio δ_5 / δ_4: the 16 → 32 increment over the 8 → 16 increment.
  - dq_8 / dq_32.
  - N_50, the smallest N in the set with dq_N ≥ 0.5 · dq_32.
  - Reported for M3, PQ, CE and CLAP.
- **S3, winner's curse.**
  - Selected-M3 inflation over the arm's pool mean, I_N = dq_N^{M3}, raw and as R_N.
  - Transfer ratios Q_N(q) / R_N.
  - TR_N(q) with its CI: an upper CI bound below 0 means sub-linear transfer, i.e. the top-M3 picks are worse on q than the
    within-prompt trend predicts.
  - R_N in the 16-candidate pool (k = 0..15 only) against the 32-candidate pool at the same N. Same arm and prompts; the
    contrast shows how a larger pool inflates the selected M3.
- **S4, degeneracy under selection.**
  - For the picks at each N: the expected share with bw30 < 4 kHz, and the expected hf_ratio, trailing_silent_seconds and
    clipping_ratio.
  - Same estimator, with x = 1[bw30 < 4000].
- **S5, quality–compute.**
  - NFE per selected clip = 50 · N (50 sampler steps, guidance 1.0, so one forward pass per step).
  - Generation GPU-seconds per selected clip = N × the mean gen10 generation_seconds. Reported per hardware: the k0_15 half
    on the RTX 5070 Ti, the k16_31 half on the RTX 5090.
  - Selection GPU-seconds per selected clip = N × the M3 seconds per clip, from the scoring item's wall time over 640.
  - The table puts quality (μ_N of M3, PQ, CE, CLAP) against compute for every arm.
  - Training cost is reported separately as the controller's GPU-minutes of the arm's runs. It is not amortised.

### Hardware checks (pre-registered; report only, never exclusion rules)

- **H1, half shift.** Per arm and metric, mean(k16_31) − mean(k0_15), paired by prompt, with 95 % CI.
  - The halves differ in both seeds and generation GPU, so H1 cannot separate the two causes.
  - If the H1 CI for M3 excludes 0 in any arm, S1 for that arm is also reported on each half alone (N ≤ 16). The primary
    estimates stay on the full pool.
- **H2, cross-hardware regeneration.** Per arm, k = 0 of 2 prompts is regenerated on the RTX 5090 and compared with the
  stored RTX 5070 Ti clip: max |diff|, RMS difference, correlation.
- **H3, scorer agreement.** For k = 0..15 of A0, A3 u160, A1 u160 and A1 u640, compare the 5090 scores with the RTX 5070 Ti
  scores in the t22_eval metrics tables. Report max |Δ|, mean |Δ| and Pearson r per metric. M3 is deterministic per GPU,
  so a difference is a hardware effect.

## 5. Missing data and failures

- **Missing M3.** A prompt with a non-finite or missing M3 for any of its 32 candidates is excluded from all of that arm's
  estimates. The count is reported.
- **Other metrics.** A non-finite metric value excludes that prompt from that metric only. The count is reported.
- **Between-arm contrasts** use the prompts present in both arms.
- **Failed items.** If an arm's generation or scoring item ends FAIL, the arm is reported missing. Nothing is imputed and
  nothing is retried without a new reviewed item.
- **Failed infrastructure.**
  - A scorer that records an error is an item FAIL.
  - So is a WAV that differs from its gen10 row, or a wrong GPU.
  - Neither ever counts as data.

## 6. Interpretation limits (fixed now)

- One training seed per arm and 20 development prompts. A3 u160 is DEGENERATE: its BoN numbers describe selection inside a
  degenerate policy and are never read as a recommendation for A3.
- M3 is the selector. The M3 curves (R_N) measure selection pressure, not quality. Quality claims rest on PQ, CE and CLAP.
  - CLAP shares M3's CLAP encoder (REWARD_HACKING_MONITOR_PREREG:18), so it is not independent evidence.
  - Audiobox and MuQ are independent models.
- Nothing here is a final-test result. The holdout stays sealed.
