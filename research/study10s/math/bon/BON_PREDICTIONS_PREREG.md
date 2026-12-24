# BON_PREDICTIONS_PREREG: frozen predictions for the 10-s Best-of-N pool

**Frozen:** 2026-12-15 (local time, evening). At this point:
- **The pool does not exist yet.** No 10-s BoN pool (dev_panel × k = 0..15) exists in the local study folder. PLAN_10S.md (status 18:20) says the pool waits for the cluster, and the cluster was not touched or inspected for this work.
- **Other 10-s audio was not used.** The only 10-s audio found locally is evaluation smoke-test material (`eval/smoke_cropped30s`, `eval/smoke_out`, k ≤ 1). It was neither opened nor used for anything here.
- **The new team RM has not been delivered.**

The sha256 of this file is in `PREREG_HASH.txt`. Any change after freezing goes into a separate, dated `PREREG_AMENDMENT_<n>.md` that states the reason. An amendment is allowed only **before** the pool is scored by the new RM, and the original file is never edited.

Sources:
- Theory: THEORY_BON.md (claim ids Tn).
- Real-data priors: REAL_DATA_BON.md (Rn).
- Every number below comes from `bon_predictions.py` (seed 20261216; synthetic Monte Carlo unless marked) or from `real_bon_analysis.py` (seed 20261215).

---

## 0. Pool and statistics (definitions fixed in advance)

**Pool**
- dev_panel: 20 prompts × k = 0..15 (seed rule `seed_for("study10s", example_id, k)`).
- Model and settings: A0, acestep-v15-sft, inference settings of gen10.py, 10 s.
- A prompt with fewer than 16 valid candidates is excluded and reported. There is no imputation.

**Selector**
- Primary: the new team RM, once it passes the compatibility, distribution and preference-accuracy gates in PLAN_10S.md §6.
- Exploratory arm only: the old RM.
- The metric being reported is never used as the selector.

**Per prompt p**
- T_N^x(p) = `bon10.expected_bon(V = x, S = selector, N)`, the exact nested average over all N-subsets (T9). It is computed for every integer N = 1..16.

**Statistics**
- ΔRM(N) = mean_p[T_N^RM − T_1^RM].
- σ̂_w = mean_p(s_p)/c4(16), where s_p is the ddof = 1 SD of the 16 selector scores and c4(16) = 0.98348.
- **R_N = ΔRM(N)/σ̂_w**, the selector gain in within-prompt SD units.
- For a metric q, with selection by RM: Δq(N) = mean_p[T_N^q − T_1^q], σ̂_q = mean_p(s_p^q)/c4(16), and **Q_N(q) = Δq(N)/σ̂_q**.
- ρ̂_q and β̂_q are the pooled within-prompt correlation and slope of q on RM over the 320 candidates, after removing prompt means.

**Inference**
- Prompt bootstrap, keeping each prompt's whole pool (`bon10.boot_ci`): B = 10000, seed 0, paired across N and across metrics.
- Where a statistic contains β̂, it is re-estimated inside each bootstrap replicate.

**Primary metrics (K = 7)**
- PQ, CE, CU, PC (Audiobox Aesthetics).
- CLAP_center10s_music. At 10 s, center and windows are identical.
- MuQ_text_sim.
- The old RM, as an independent metric when selecting by the new RM.
- If the teacher's three required metrics are named before the pool is scored, they join the primary set by amendment, and K is updated.

**Secondary (descriptive only)**
- fade_cancel, trailing_silence_s, last1_rel_db.
- FAD is set-level and has no per-prompt value, so the per-prompt rules do not apply to it.

---

## 1. Predictions for the selector's own gain (apply to the new RM; scale-free)

**P1 [PROVEN expectation (T15, T17) + MC-VERIFIED intervals, synthetic: P = 20, M = 16, 20000 replicates].**
The predicted R_N under each within-prompt shape, given as median (95 % prediction interval):

| N | Gaussian | Gaussian, σ_p heterogeneous like the old RM (Gaussian-moment estimate, conservative) | old-RM empirical shape (G = 32 residuals) | skew-normal with old-RM skewness −0.404 | **consistency band (hull)** |
|---|---|---|---|---|---|
| 2 | 0.564 (0.557–0.570) | 0.564 (0.557–0.570) | 0.562 (0.552–0.569) | 0.562 (0.553–0.569) | **0.552–0.570** |
| 4 | 1.030 (0.996–1.060) | 1.030 (0.996–1.060) | 0.990 (0.950–1.027) | 0.987 (0.948–1.023) | **0.948–1.060** |
| 8 | 1.424 (1.343–1.502) | 1.424 (1.343–1.504) | 1.333 (1.251–1.416) | 1.325 (1.246–1.404) | **1.246–1.504** |
| 16 | 1.764 (1.614–1.929) | 1.766 (1.613–1.931) | 1.619 (1.481–1.775) | 1.605 (1.472–1.751) | **1.472–1.931** |

- Exact Gaussian expectations: e_N = 0.5642, 1.0294, 1.4236, 1.7660.
- **Point prediction for a new RM of unknown shape:** R_16 ≈ 1.60–1.77 (medians across the four shapes).
- Hard ceiling for any law (T8): E R_N ≤ (N−1)/sqrt(2N−1) = 2.694 at N = 16.

**P2 [HYPOTHESIS, exploratory arm] Old RM on 10-s clips.**
- σ̂_w(old RM, 10 s) > 0.369, the 30-s training value (R1). The reason: a 10-s clip is a single RM chunk with no window averaging.
- R_16(old RM, 10 s) falls within the band 1.472–1.931 and below the Gaussian value 1.766. The basis is R3–R7: left skew and a short upper tail.

## 2. Transfer predictions

**P3 [PROVEN under linear m (T14b); test of linearity] The transfer law, applied to the new RM once ρ̂ and β̂ are measured on the pool.**
- E[Δq(N)] = β_q · E[ΔRM(N)] for every N, and E[Q_N(q)] ≈ ρ_q R_N.
- Synthetic 95 % prediction intervals for Q_16 when the true ρ is known: ρ = 0: −0.43 to 0.42; ρ = 0.1: −0.25 to 0.59; ρ = 0.2: −0.06 to 0.77; ρ = 0.3: 0.12 to 0.93; ρ = 0.5: 0.51 to 1.24.
- **With P = 20, Q_16 detects little.** Under ρ = 0, the 95 % sampling interval of Q_16 is ±0.42. The median Q_16 exceeds 0.42 only for ρ ≳ 0.25, so a true ρ ≈ 0.25 is distinguished from 0 only about half the time. An independent reviewer's rough estimate, not MC-verified, is that 80 % power needs ρ ≈ 0.35.
- Test statistic: the transfer residual TR_N(q) = Δq(N) − β̂_q ΔRM(N), with a bootstrap CI.

**P4 [REAL-DATA priors × T15; exploratory old-RM-selection arm only].**
Expected standardized gain E[Q_16(q)] = ρ · 1.766 under the Gaussian model. Under the old-RM shape, multiply by ≈ 0.92 (= 1.619/1.766).

**The bracketed intervals below are the CI of ρ multiplied by e_16, NOT prediction intervals for the observed Q_16.** They omit two further sources of error:
- the pool's own sampling noise at P = 20 (about ±0.42 even when ρ is known; P3);
- the unquantified 30-s → 10-s shift.

The C1 column is an across-arm ρ, so its narrow intervals do not describe iid candidates. **The only pass/fail parts of P4 are the signs:**
- *CE:* supported if the 95 % CI of the observed Q_16(CE) lies above 0. CE is positive in both ρ estimates, and even the P3 interval at ρ = 0.5 (0.51–1.24) excludes 0.
- *CLAP_center10s_music:* supported if the observed Q_16(CLAP) is ≤ 0.
- *Other metrics:* PQ, CU, PC, MuQ and fade_cancel are reported against their point predictions only.

| metric | ρ, iid A0 pair (n = 24) → ρ·e_16 [ρ-CI × e_16] | ρ, across arms C1 → ρ·e_16 [ρ-CI × e_16] | qualitative prediction |
|---|---|---|---|
| PQ | 0.141 → 0.249 [−0.296, 0.851] | 0.297 → 0.525 [0.294, 0.733] | positive |
| CE | 0.500 → 0.883 [0.385, 1.296] | 0.497 → 0.878 [0.722, 1.029] | **positive (both CIs > 0)** |
| CU | 0.298 → 0.526 [−0.010, 1.020] | 0.390 → 0.688 [0.525, 0.846] | positive |
| PC | 0.372 → 0.657 [−0.293, 1.239] | 0.203 → 0.359 [−0.003, 0.668] | positive or zero |
| CLAP_center10s_music | −0.071 → −0.125 [−0.716, 0.538] | −0.130 → −0.230 [−0.476, 0.056] | **zero or negative: old-RM selection does not improve text adherence** |
| MuQ_text_sim | 0.022 → 0.038 [−0.656, 0.695] | −0.066 → −0.116 [−0.333, 0.117] | about zero |
| fade_cancel | undefined (0 in all A0 clips) | 0.080 → 0.142 [−0.111, 0.384] | about zero |

In raw 30-s A0 units (ρ_iid × 1.766 × A0 SD), the predicted ΔPQ(16) is 0.147 and ΔCE(16) is 0.775. Duration may change the SDs, so the standardized predictions are the ones being tested.

**P5 [HYPOTHESIS; stated so it cannot be retro-fitted, NOT a pass/fail test] New-RM prior.**
If the new RM is a preference RM like the old one, then ρ̂(new RM, CE) and ρ̂(new RM, PQ) will be positive (0.1–0.5) and ρ̂(new RM, CLAP) will lie in [−0.2, 0.2]. If the new RM was trained to reward text adherence, ρ̂(CLAP) > 0.2 would be expected instead.

## 3. Decision rules (applied identically to every primary metric)

Let α* = 0.05/K (Bonferroni over K = 7) and let CI* denote the (1 − α*) prompt-bootstrap interval.

**D1 Overoptimisation flag (selector = new RM).** Flag metric q iff:
- (a) the lower bound of CI*[Δq(8)] is > 0 (a real rise by N = 8), **and**
- (b) the upper bound of CI*[Δq(16) − Δq(8)] is < 0 (a real fall from 8 to 16).

Also report, descriptively:
- N̂* = argmax_{N ≤ 16} Δq(N), using all integer N;
- the same rule at 95 % without adjustment.

*Calibration [MC-VERIFIED, synthetic: 2000 experiments, B = 1000, P = 20, M = 16].*
- *False-flag rate per metric* under a linear Gaussian model with no overoptimisation: 0.0 % (ρ = 0), 0.05 % (ρ = 0.3), 0.0 % (ρ = 0.6). Unadjusted: 0.0 %, 0.35 %, 0.0 %.
- *Power* under true overoptimisation:
  - Cauchy selector noise with scale 0.5: true gain 0.611 / 0.698 / 0.607 SD at N = 4 / 8 / 16. Power is **3.7 %** with Bonferroni and 12 % unadjusted.
  - t2 noise at scale 1.0 and Cauchy at scale 0.25 are flat between 8 and 16: power 0.5–0.6 % with Bonferroni.
- **Hence a non-flag is NOT evidence against overoptimisation.** With 20 prompts, only a fall much larger than 0.1 within-prompt SD could be detected.

**D2 Negative-transfer flag.** The upper bound of CI*[Δq(16)] is < 0.
- This is distinct from D1: the metric falls from N = 1 onward.
- Under an independent additive model it is impossible (T16(ii)). A D2 flag therefore means the RM's error is correlated with low quality on this metric, i.e. RM hacking along that axis.

**D3 Selector-shape check.** Compare R_N with the P1 band.
- Inside the band: consistent with the theory.
- Above (R_16 > 1.931): the upper tail is heavier than Gaussian. Then fit a GPD tail index on the pool's prompt-standardized residuals and report the T16 overoptimisation risk.
- Below (R_16 < 1.472): the upper tail is lighter or more left-skewed than the old RM's.
- Data-integrity check: R_16 > 2.694 (the T8 ceiling) means the computation must be rechecked before anything is reported.

**D4 Transfer-linearity check (P3).** For each primary q and N ∈ {4, 8, 16}, use the 95 % bootstrap CI of TR_N(q), with β̂ re-estimated in each replicate.
- CI contains 0: the linear transfer law holds.
- CI entirely < 0: sub-linear transfer. The top-tail saturation seen across arms in R10 predicts this direction for CE and MuQ if the new RM behaves like the old one; that is a HYPOTHESIS.
- CI entirely > 0: super-linear transfer.

**D5 RL comparison** (A3 standard DiffusionNFT and A1 DDPO, both trained on the new RM).
- Δ_RL(x) = mean_p[x(RL clip at k = 0) − T_1^x(p)], for x = RM and each metric (paired prompts and seeds).
- N_eq(RL; x) is the smallest real N ∈ [1, 16] at which the linearly interpolated empirical curve Δx(N), N = 1..16, reaches Δ_RL(x). The CI comes from the prompt bootstrap.
- If the curve never reaches Δ_RL(x), report "> 16" plus the model-based value e^{-1}(Δ_RL/σ̂_w), labelled as extrapolation.

Hypotheses (30-s old-RM analogue, R11: A3 ≈ BoN-2.7, 95 % CI 2.1–4.4):
- **H-RL1:** N_eq(A3; new RM) < 16, i.e. BoN-16 beats 10-s A3 on the selector RM. Test: the paired CI of ΔRM(16) − Δ_RL(RM) lies above 0.
- **H-RL2 (weak):** per unit of standardized RM gain, A3 transfers to PQ less than BoN does. Test: (Δ_A3(PQ)/σ̂_PQ)/(Δ_A3(RM)/σ̂_w) < ρ̂_PQ, reported with a bootstrap CI. The basis is weak: the 30-s analogue was −0.10, against an iid ρ of 0.14 (CI −0.17 to 0.48). It is inside that CI, so it is not established at 30 s (REAL_DATA_BON R11).
- A1 (DDPO) has no 30-s analogue in the exported data, so there is no numeric prediction for it.

**D6 Compute.** Report K\* = C_train/(N_eq(g_B + c_RM) − g_RL) (T21), using C_train, g_B, c_RM and g_RL **measured on the same GPU type** (RTX 5070 Ti per the plan).
- RL is cheaper than matched-quality BoN iff the intended number of served outputs exceeds K\*.
- No numeric prediction is made, because 10-s costs are not yet measured. The 30-s numbers in THEORY T21 are illustrations only.

## 4. What would count against the theory

- R_16 outside 1.472–1.931 while all three gates in PLAN_10S.md §6 pass. The within-prompt law is then unlike every shape considered.
- A D4 interval excluding 0 for a metric with |ρ̂| ≥ 0.25. The regression of quality on RM is then nonlinear inside the reachable range.
- A D1 flag. The selector's errors are then heavy-tailed or adversarial enough to overoptimise by N ≤ 16, which T16 and R5 make unlikely for an RM with a Gaussian-or-lighter upper tail.

All outcomes are reported, including non-flags and predictions that miss.
