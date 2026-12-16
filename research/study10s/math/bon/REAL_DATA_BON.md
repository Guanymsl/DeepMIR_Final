# REAL_DATA_BON: what the real old-RM data say about Best-of-N

Status: 2026-12-15. Every number below comes from `real_bon_analysis.py` (seed 20261215), unless another script is named. Bootstrap replicates:
- run-cluster: B = 2000;
- prompt-cluster: B = 10000 for Pearson CIs, 2500 for Spearman CIs, 2000 for R10 and R11. Full tables are in `real_bon_tables.md`; the machine-readable output is `real_bon_results.json`.

Tags follow THEORY_BON.md. **All data here are 30-s clips scored by the OLD MERT-based RM.**

---

## Part A: within-prompt distribution of the old-RM reward (`group_rewards_real_oldRM.csv`)

**Data.** Each row is G iid draws of the clip-level old-RM reward for one prompt, from the current training policy.
- 289 runs, 75 047 rows in total.
- Excluded, because the run name contains "smoke" or "parity": 5 runs, 13 rows (`_parity_stop_formal_smoke_ddpo`, `fair_corrected_ddpo_smoke_s42_A1`, `fair_corrected_ddpo_smoke_s42_A2`, `formal_smoke_ddpo`, `formal_smoke_local_ddpo`).
- Main analysis: 74 882 groups with G = 4, from 277 runs.
- Also used: 20 groups with G = 8, 10 with G = 16 and 42 with G = 32, from 1, 1 and 4 specific runs. The 80 groups with G = 2 are unused.
- The groups are draws from policies at all stages of training, sampled with the trainer's sampler. They are **not** A0 inference samples.

**R1 [REAL-DATA] Within-prompt SD.**
- Sample SD s per G = 4 group: quantiles 5/25/50/75/95 % = 0.119 / 0.226 / 0.319 / 0.430 / 0.632.
- mean s = 0.340.
- E[σ_p] = mean(s)/c4(4) = **0.369** (run-bootstrap 95 % CI 0.367–0.372; unbiased under within-prompt Gaussianity, T18).
- RMS σ = sqrt(mean k2) = 0.375.
- Heterogeneity: E σ⁴/(E σ²)² = 1.169, i.e. CV(σ_p²) ≈ 0.41, by method of moments. This **assumes the Gaussian fourth moment**. If instead every prompt had the measured common kurtosis (g2 = 0.70), it would be ≈ 1.06, i.e. CV ≈ 0.25 (independent reviewer's calculation). The Gaussian value is the conservative, larger one.
- By training stage, mean s/c4 is 0.333 (update 1 only, n = 277), 0.378 (updates 1–10), 0.380 (11–80), 0.368 (81–320) and 0.362 (321 and later). The spread changes little during training.

**R2 [REAL-DATA] Between-prompt spread is small relative to within-prompt spread.**
Within run-windows of 20 updates:
- between-prompt variance τ² = 0.0227 (95 % CI 0.0218–0.0236);
- mean within-prompt variance = 0.1407;
- prompt ICC = **0.139**.

τ² also absorbs policy drift inside a window, so this ICC is if anything an overestimate. By T17 the BoN gain depends only on σ_p. Normalising by the total SD would therefore understate the gain in total-SD units by sqrt(1 − ICC) = 0.928.

**R3 [REAL-DATA] Shape: left-skewed, with a short upper tail.**
- Pooled k-statistics (G = 4) give skewness **g1 = −0.404** (CI −0.432 to −0.377) and excess kurtosis **g2 = 0.699** (CI 0.518 to 0.937; non-excess kurtosis 3.70). These are ratios of unbiased estimators, hence consistent (not unbiased) for E κ3/(E κ2)^{3/2} and E κ4/(E κ2)²; a Gaussian gives 0 for both whatever the scale heterogeneity.
- Positive g2 can partly reflect heterogeneity of shape across prompts. The factor E σ⁴/(E σ²)² ≤ 1.17 (Gaussian-moment estimate, R1) would inflate a common g2 by at most 17 %.
- The extra kurtosis sits in the **lower** tail. On locally standardised residuals:
  - 0.1 % quantile: −3.48 for real data, versus −3.08 for a homogeneous Gaussian null and −3.44 for a Gaussian null with the measured σ heterogeneity.
  - 99.9 % quantile: 2.94 for real data, versus 3.08 and 3.43.

**R4 [REAL-DATA] Normality tests (scale-free).**
- *Studentised max.* Within a Gaussian group, (max − mean)/s is ancillary, so its law is known exactly (MC null, 2·10⁶ groups, seed 20261216). The real mean is 1.0967 (run-CI 1.0948–1.0986) against a null of 1.1172; z = −23.7, KS p = 4e-101. The studentised min, (mean − min)/s, has mean 1.1375. The upper side is compressed and the lower side stretched, consistent with R3.
- *Shapiro–Wilk in the large groups.*
  - G = 32 (42 groups): rejection rate 26.2 % at the 5 % level (binomial p = 5e-6).
  - G = 16: 10 %, 10 groups, not significant.
  - G = 8: 15 %, 20 groups, p = 0.08.
- The z statistic and the KS p treat the 74 882 groups as independent. The run-cluster CI, which does not, also excludes the null.
- With 75k groups any deviation is significant. The effect size is what matters: about 2 % on the expected studentised max.

**R5 [REAL-DATA] Tail index.** A generalised-Pareto fit to the top 2.5 % of locally standardised residuals gives:
- upper-tail ξ̂ = −0.104, against −0.098 (homogeneous Gaussian null) and −0.054 (heterogeneous null);
- lower-tail ξ̂ = −0.093, against −0.115 and −0.046.

ξ̂ < 0 in both tails means **no power-law tail**: there is no finite tail index α = 1/ξ, and the upper tail is no heavier than a Gaussian's.

Caveat: G = 4 residuals are mixtures, x_i − x̄ = ¾w_i − ¼Σ_{j≠i}w_j. Mixing preserves a power-law tail index but blurs light tails.

**R6 [REAL-DATA] Empirical E[max of N] versus the Gaussian formula.**
The gain is exact within groups (`bon10.expected_bon`, unbiased by T9). The Gaussian prediction is e_N · mean(s)/c4(G).

| N | empirical gain (95 % CI) | Gaussian e_N·E σ | ratio emp/Gauss (CI) | Cornish–Fisher (g1, g2 above) |
|---|---|---|---|---|
| 2 | 0.2079 (0.2066–0.2093) | 0.2082 | 0.999 (0.998–0.999) | 0.2051 |
| 3 | 0.3062 (0.3042–0.3083) | 0.3122 | 0.981 (0.979–0.982) | 0.3008 |
| 4 | 0.3683 (0.3660–0.3710) | 0.3798 | 0.970 (0.968–0.972) | 0.3615 |

The Gaussian formula is almost exact at N = 2 and overpredicts by 2–3 % at N = 3–4. Cornish–Fisher overcorrects, by 1.8 % at N = 4.

The ratio at N = 4 is 0.96–0.97 at every training stage:
- updates 1–10: 0.961;
- 11–80: 0.958;
- 81–320: 0.974;
- 321 and later: 0.974.

At update 1 alone (n = 277) the gain is 0.309 against a Gaussian prediction of 0.343, a ratio of 0.90 (noisy).

**R7 [REAL-DATA, specific runs; MODEL-BASED where labelled] Larger N.**
With G = 4, N > 4 is available only through a fitted model. Extrapolating from G = 4 data:

| N | M1 Gaussian | M2 Gaussian calibrated to the observed N = 4 gain | M3 Cornish–Fisher |
|---|---|---|---|
| 8 | 0.525 | 0.509 | 0.490 |
| 16 | 0.652 | 0.632 | 0.602 |

The few large groups have exact gains up to N = G. The values below are emp / Gaussian / Gaussian calibrated at N = 4 / CF:

| groups | N = 8 | N = 16 | N = 32 |
|---|---|---|---|
| G = 32, 42 groups (4 runs) | 0.561 / 0.614 / 0.580 / 0.573 | 0.675 / 0.761 / 0.719 / 0.704 | 0.764 / 0.892 / 0.842 / 0.822 |
| G = 16, 10 groups (1 run) | 0.482 / 0.478 / 0.480 / 0.446 | 0.595 / 0.593 / 0.596 / 0.548 | — |
| G = 8, 20 groups (1 run) | 0.444 / 0.495 / 0.463 / 0.462 | — | — |

SEs of the empirical gains are 0.03–0.05. They treat groups as independent, although the groups come from only 1–4 runs, so they are optimistic.

In the G = 32 runs the Gaussian overpredicts the N = 16 gain by 13 % (ratio 0.887), and the gap grows with N: 0.856 at N = 32. In the single G = 16 run the Gaussian is exact (ratio 1.00).

**Pooled reading:** for the old RM at 30 s, c_16 is between about 0.89·e_16 and 1.00·e_16, i.e. 1.57–1.77 in units of E σ_p. This fits the short upper tail in R3 and R5. It rests on only 5 runs.

---

## Part B: cross-metric relationships (`perclip_noids.csv`)

**Data.** There are 984 rows, but many clips appear in several sets.
- Collapsing (set, arm) pairs whose 24 old-RM values are identical leaves **25 distinct clip sets (checkpoint × seed group) × 24 prompts = 600 unique clips**. Duplicates differ by at most 1e-6 in any metric; they were averaged.
- These 25 sets are not 25 distinct checkpoints. A0 appears twice, once per seed group, and the s42 and s46 A3/A6 of the meas sets may be the same checkpoints.
- Prompt index k means the same prompt across sets. Per-prompt profiles of text similarity correlate across the 4 seed groups: mean pairwise r = 0.55 for CLAP_center (range 0.45–0.76) and 0.54 for MuQ (0.34–0.71); key `prompt_profile_corr_across_seed_groups`. The old-RM profile correlates only 0.17, consistent with its small prompt effect (R2).
- The 25 models span four generation-seed groups: s42 (12 models), s43 (2), s44 (2), s46 (9). Arms within one seed group share initial noise per prompt.
- A0 appears with two seed groups (42, 46) and gives different clips. That is **one genuine iid pair of A0 candidates for each of the 24 prompts**.

**These correlations are across different trained arms (C1–C3), not across iid candidates of one policy.** Only C4 is an iid-candidate estimate, from n = 24 pairs. Pearson (Spearman) correlations of old-RM residuals with metric residuals, with prompt-cluster bootstrap 95 % CIs:

**R8 [REAL-DATA] C1: remove prompt means (all 600 clips), the requested primary across-arm estimate**

| metric | Pearson (95 % CI) | Spearman (95 % CI) |
|---|---|---|
| PQ | **0.297** (0.167 to 0.415) | 0.302 (0.150 to 0.436) |
| CE | 0.497 (0.409 to 0.583) | 0.474 (0.344 to 0.578) |
| CU | 0.390 (0.297 to 0.479) | 0.390 (0.252 to 0.502) |
| PC | 0.203 (−0.002 to 0.379) | 0.145 (−0.053 to 0.332) |
| CLAP_center10s_music | **−0.130** (−0.270 to 0.032) | −0.128 (−0.272 to 0.025) |
| CLAP_windows3_music | −0.101 (−0.247 to 0.061) | −0.103 (−0.240 to 0.045) |
| MuQ_text_sim | −0.066 (−0.189 to 0.066) | −0.083 (−0.217 to 0.057) |
| fade_cancel | 0.080 (−0.063 to 0.218) | 0.074 (−0.025 to 0.166) |
| trailing_silence_s | −0.188 (−0.355 to −0.009) | −0.112 (−0.295 to 0.074) |
| last1_rel_db | 0.064 (−0.065 to 0.185) | −0.054 (−0.198 to 0.079) |

C2 removes prompt×seed means, i.e. it compares arms that share initial noise. C3 compares seed-group means within prompt. Both are in `real_bon_tables.md`. C2 and C3 agree in sign for PQ, CE and CLAP; MuQ flips sign, with both values near zero:
- PQ: 0.218 / 0.378.
- CE: 0.429 / 0.565.
- CLAP_center: −0.131 / −0.107.
- MuQ: −0.087 / 0.063.

**R9 [REAL-DATA] C4: the iid A0 seed pair (n = 24 prompts), the correct estimand for BoN at 30 s but noisy.**
Correlations of within-prompt differences:

| metric | corr | 95 % CI |
|---|---|---|
| PQ | 0.141 | −0.167 to 0.482 |
| CE | 0.500 | 0.218 to 0.734 |
| CU | 0.298 | −0.005 to 0.578 |
| PC | 0.372 | −0.166 to 0.701 |
| CLAP_center10s_music | −0.071 | −0.405 to 0.305 |
| CLAP_windows3_music | −0.001 | −0.343 to 0.367 |
| MuQ_text_sim | 0.022 | −0.371 to 0.393 |
| trailing_silence_s | −0.484 | −0.748 to −0.021 |
| last1_rel_db | −0.365 | −0.647 to 0.148 |

fade_cancel is identically 0 in all 48 A0 clips, so its correlation is undefined.

The iid within-prompt SDs of A0 at 30 s are, for old RM / PQ / CE / CU / CLAP_center / MuQ: **0.382** / 0.590 / 0.877 / 0.821 / 0.107 / 0.091. The A0 old-RM σ (0.382) agrees with R1 (0.369).

**R10 [REAL-DATA] Is E[metric | old RM] linear in the top tail? C1 residuals, standardised, across arms.**
Compare the mean metric z-score among clips in the top old-RM decile with the linear-fit prediction:

| metric | shortfall | 95 % CI |
|---|---|---|
| PQ | −0.185 | −0.377 to 0.107 |
| CE | **−0.359** | −0.493 to −0.100 |
| CU | −0.229 | −0.411 to 0.070 |
| CLAP_center | −0.150 | −0.468 to 0.136 |
| MuQ | **−0.278** | −0.552 to −0.050 |

Quadratic coefficients are significantly negative for CE (−0.067) and MuQ (−0.101). So among the highest-scoring clips the old RM over-promises: m(r) is concave, and for MuQ it bends downward. By T14 this is the precondition for overoptimisation. **But** the top decile is dominated by RL-trained arms, so the bend may be an arm effect (RL drift) rather than within-A0 selection. It is not testable with iid data here.

**R11 [REAL-DATA] RL analogue at 30 s with the old RM: trained arm minus A0, same 24 prompts × 2 seed groups.**

| arm | ΔoldRM | Δ / σ_A0 (95 % CI) | Gaussian N-equivalent (95 % CI) |
|---|---|---|---|
| A3 (standard DiffusionNFT) | 0.293 | 0.765 (0.584–1.082) | **2.7** (2.1–4.4) |
| A6 | 0.266 | 0.696 (0.368–1.154) | 2.4 (1.5–4.9) |

Δ / σ_A0 is ΔoldRM divided by the iid A0 SD. The N-equivalent is e^{-1}(Δ/σ_A0).

Standardised metric changes (point estimates, no CI) are, for PQ / CE / CU / CLAP_center / MuQ:
- A3: −0.08 / +0.23 / +0.09 / −0.18 / +0.13;
- A6: −0.58 / −0.48 / −0.68 / −0.54 / −0.94.

For comparison, BoN at the same RM gain (0.765 SD, T15) would be predicted to change PQ by:
- +0.11 (−0.13 to +0.37) using the iid A0 ρ, the correct estimand;
- +0.23 using the across-arm C1 ρ.

A3's −0.08 lies inside the iid-based range. So the statement "A3 transfers less to PQ than BoN" holds only under the across-arm ρ and is **not established** with the iid estimand. A6 lost quality despite the RM gain.

---

## What transfers to the 10-s / new-RM BoN pool, and what does not

**Transfers (structural)**
- The estimator and its inference: T9–T12.
- The scaling law E ΔRM(N) = c_N E σ_p, using the *within-prompt* SD only (T17, R2).
- The transfer law Δq = ρ σ_q c_N under linear m (T14, T15).
- The decision logic.
- The method of checking the Gaussian formula against exact small-N gains (R6/R7). The old-RM finding (accurate at N ≤ 4, modest overprediction at N = 16, from 5 runs) is a HYPOTHESIS for other RMs, not a transferable fact.

**Does not transfer (numbers)**
- *Scale.* σ = 0.369 is in old-RM units. The new RM's scale is arbitrary, which is why all predictions are stated in units of its own within-prompt SD.
- *Shape* [HYPOTHESIS]. The 30-s old-RM score averages several 10-s windows, which pushes it toward Gaussian. A 10-s clip is exactly one RM chunk, so the within-prompt law at 10 s may be more skewed and kurtotic, with a larger SD. The new RM's tail is unknown.
- *Policy.* Part A comes from training rollouts (training sampler, partly fine-tuned policies). The pool comes from A0 at inference settings. R1 shows σ is stable across training stages, but the update-1 shape is only weakly measured (n = 277).
- *Correlations.* ρ(old RM, metric) at 30 s says nothing reliable about ρ(new RM, metric) at 10 s. The new RM is trained on different preference data and may, unlike the old RM, reward text adherence (CLAP/MuQ). The old-RM numbers are a prior only for the exploratory old-RM-selection arm.
- *RL N-equivalent.* 2.4–2.7 is a 30-s, old-RM, specific-checkpoint number. The 10-s A3/A1 trained on the new RM can differ in either direction.
