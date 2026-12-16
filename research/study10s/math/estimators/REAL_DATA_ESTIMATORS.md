# REAL_DATA_ESTIMATORS: group advantages on the real reward data

**Label: old-RM (frozen MERT-based Track B), 30-s clips.** All numbers come from `real_estimators_analysis.py`
(`python real_estimators_analysis.py --boot 200 --nsyn 50000 --npoint 400000`, 436 s, fixed seeds);
full output in `real_results.json`, auto-generated tables in `REAL_DATA_tables.md`.
Tags as in ESTIMATORS.md. Everything here is descriptive or semi-synthetic, never a ranking of training runs.

## 1. Reconstruction of the logged `global_advantage` (evidence for what the code does)  [REAL-DATA]

Exported clip means (full precision from `group_rewards_real_oldRM.csv`) fed into `credit.py:56-59`:

| formula | rows | max abs error |
|---|---|---|
| per group, popSD + 1e-4 (G = 4) | 74,895 (incl. 1,280 R0-body rows, excluded from this column) | 8.0e-6 |
| per group (G = 2 / 8 / 16 screens) | 80 / 20 / 10 | 3.9e-7 / 3.3e-7 / 5.8e-7 |
| B = 8 × G = 4 batch rounds, popSD of all 32 + 1e-4 (`train.py:228-241`) | 42 | 4.9e-7 |

- Over all 73,767 rows except the two R0-body runs: max 8.0e-6, p99 5.8e-7 (float32 logging). Smoke rows: 3.6e-7.
- Alternatives on G = 4 rows: ddof 1 → max 0.232 (median row error 0.203); ε = 0 → max 0.0226. So the code
  uses the population SD **and** the 1e-4.
- G = 4 rows: |Σ_i a_i| ≤ 8.2e-6 and |Σ a_i² − G s0²/(s0+1e-4)²| ≤ 1.3e-6.
- **Documented mismatch:** `fact_r0_a3_lane1_s46_R0A3`, `fact_r0_a6_x_s46_R0A6` (1,280 rows): max error 3.18,
  yet Σa = 0 (≤ 1.7e-6) and Σa² ∈ [3.967, 3.999], i.e. the same centred/population-scaled form applied to a
  different reward (training reward = R0-body; logged R_mean exceeds the full-clip mean by 0.294 on average). Not an
  estimator difference. 5 rows of `fair_ddpo_s46_lane1_A1` have no wide rewards.

## 2. Analysis set  [REAL-DATA]

289 runs / 75,052 rows. Excluded: 5 smoke/parity runs (13 rows); 7 non-G = 4 runs (4 B = 8 rubric runs, 3 G
screens); the 2 R0-body runs; 5 rows without wide rewards. **Analysis set: 73,602 groups, 275 runs**
(96 rows from early `synthetic_*`-named runs use the real RM checkpoint with guidance 7; kept).

## 3. Hierarchical fit (r = μ_p + σ_p z)  [REAL-DATA]

| quantity | value |
|---|---|
| within-prompt variance E s1² | 0.1406 (SD 0.375) |
| variance of group means | 0.0751 |
| between-prompt variance, raw (incl. training drift) | 0.0400 → ICC 0.221 |
| between, detrended (minus ±10-neighbour mean) | 0.0223 → ICC 0.137 |
| limma prior, global | d0 = 15.9, s0² = 0.123 ⇒ H = 0.965, EB weight w = 0.159 |
| limma prior, local (s1² / ±20-neighbour mean, neighbour noise removed) | d0 = 16.4 ⇒ H = 0.966, w = 0.154 |
| kurtosis-corrected moments (γ₂ from shape fit) | d0 = 17.2, CV²(σ²) = 0.151, H = 0.968 |
| observed H from s0 (includes sampling noise) | 0.821 |
| decision boundary (ESTIMATORS §4, Gaussian) | H* = 0.849 ⇔ d0* = 5 |

Interpretation: prompts are only mildly heteroscedastic (CV of σ_p ≈ √(1/H − 1) ≈ 0.19), far on the side where a
pooled/shrunk SD beats the per-group SD even against the standardised oracle [REAL-DATA + PROVEN rule].
The CV of the per-group multiplier implied by (a) relative to (b) is 0.467 (CV of s0) — mostly sampling noise of a
3-df SD, not prompt heterogeneity.

**Shape.** Scale-free statistics (a recomputed with ε = 0): E a⁴ = 1.8029 (logged a: 1.7997; Gaussian 1.8; Student-t fit ν ≈ 59, excess kurtosis 0.11);
E a³ = −0.054 (skew-normal fit α = −1.46: mild left skew, occasional low-reward clips). KS distance of a from
U(−√3, √3): 0.021 using the first sample of each group (0.0117 pooling all four samples; rejected at n = 73,602, small). Pooled residuals normalised by the local scale: skew −0.25,
excess kurtosis 0.92 (includes prompt-scale mixing; (12/7)× = 1.58 if homoscedastic). Fraction |a| > 1.6: 0.0773
vs 0.0762 under the uniform law.

**Near-zero SD and saturation.** min s0 = 0.0071, median 0.276; 0 groups with s0 < 1e-3, 7 with s0 < 0.01; 0.13 %
of groups below 0.1× the local mean SD. ε changes a by ≤ 0.0226. The current estimator **never saturates**:
max |a| = 1.73166 < √3, 0 values at the clip 5, NFT weights within [0.327, 0.673] [REAL-DATA + PROVEN P4].
Mean-family and median-family signs disagree on 8.95 % of samples (upper bound for any sign-accuracy difference).

## 4. Drift over training  [REAL-DATA, descriptive]

| family | updates | groups | mean R | within var | between (detrended) | limma d0 | H | E a⁴ |
|---|---|---|---|---|---|---|---|---|
| all | 1-40 | 10,765 | −0.252 | 0.153 | 0.016 | 21.2 | 0.974 | 1.798 |
| all | 41-160 | 26,114 | −0.226 | 0.142 | 0.028 | 15.9 | 0.965 | 1.803 |
| all | 161-320 | 12,640 | −0.184 | 0.137 | 0.026 | 10.6 | 0.944 | 1.799 |
| all | 321-640 | 24,083 | −0.083 | 0.135 | 0.018 | 20.1 | 0.973 | 1.807 |
| DDPO | 1-40 / 41-160 | 480 / 1,440 | −0.318 / −0.295 | 0.106 / 0.105 | 0.009 / 0.023 | 18.1 / 22.4 | 0.97 / 0.98 | 1.79 / 1.80 |

(per-family rows in REAL_DATA_tables.md.) Within-prompt variance falls slowly: log-variance slope −0.019 per 100
updates [−0.029, −0.009] (75 runs with ≥ 640 updates, run bootstrap). Raw between-variance grows late (0.053 at
321-640) but the detrended prompt component does not: the growth is drift of the policy mean, not prompt effects.
d0 stays ≥ 10.4 (H ≥ 0.942) in every stage and family (max 46, DDPO 321-640), i.e. always above the boundary d0* = 5. DDPO groups have
≈ 25 % less within-prompt variance than NFT groups (different sampler; descriptive).

## 5. Running estimators replayed on the real sequences  [REAL-DATA]

Lagged EMA of the ddof-0 within-group variance (`RunningRewardStd(kind="batch_centered", lagged=True)` semantics;
first group of a run uses its own variance). EB uses d0 = 16.4.

| estimator | decay | RMS | max |Â| | clip-5 rate | group-norm CV |
|---|---|---|---|---|---|
| (a) current | — | 0.9996 | 1.732 | 0 | 0.0004 |
| (e0) pooled running SD | 0.9 / 0.95 / 0.975 / 0.99 | 1.039 / 1.039 / 1.053 / 1.099 | 16.8 / 15.8 / 15.3 / 15.1 | 1.6e-4 / 2.3e-4 / 5.1e-4 / 9.4e-4 | 0.49 / 0.49 / 0.50 / 0.52 |
| (e) EB running, d0 = 16.4 | 0.9 / 0.95 / 0.975 / 0.99 | 0.975 / 0.974 / 0.982 / 1.006 | 4.27 / 4.26 / 4.25 / (≤ 4.41 bound) | 0 | 0.40 |

- The pure pooled SD produces large advantages right after a run starts (variance estimated from 1-2 groups) and
  occasionally hits the clip; EB is bounded by √(d0+3) = 4.41 by construction and never clips.
- RMS of other estimators on real groups (fair rescale κ = 1/RMS to match the current RMS): (b) 0.325 (κ 3.08),
  (c) 0.866 (κ 1.155), (d1) 0.433 (κ 2.31), (d2) 1.904 (κ 0.525), (f1) 0.336 (κ 2.98), (g) 1.000.
- (d2) fully-LOO SD on real groups hits the clip 5 on **5.04 %** of samples (Gaussian theory 4.94 %).

## 6. Semi-synthetic study  [MC-VERIFIED on a REAL-DATA-fitted generator; 95 % CI = run-cluster bootstrap, 200 reps]

Design. Synthetic prompts with known μ_p and σ_p; G = 4; z drawn by **resampling real residuals** (all 294,408
residuals of the analysis set, each scaled by √(4/3) and by the ±20-neighbour local SD of its own run, then
standardised) or from a fitted law. Each bootstrap replicate resamples the 275 runs, refits pool / d0 / shape and
simulates 50,000 new groups (point estimate: full data, 400,000 groups). Oracles A\* = r − μ_p, Z\* = (r − μ_p)/σ_p.
Metrics: sign accuracy, ρ² (scale-free; 1/ρ² = gradient-noise inflation at matched expected step, ESTIMATORS §4),
ESS gain = ρ²(est)/ρ²(a) − 1, weight exponent (slope of log per-prompt gain on log σ_p: 0 = raw-reward objective,
−1 = standardised), clip rate.

- S1 resampled residuals, σ_p² ~ local limma prior (d0 16.4) — **main**
- S2 skew-normal (α −1.46) noise, local prior
- S3 resampled residuals, global prior (d0 15.9; includes between-run/stage heterogeneity)
- S5 resampled residuals, stress prior d0 = 5 (the analytic boundary; 3× the real heterogeneity)
- S4 Gaussian, homoscedastic (theory anchor; reproduces 2/π, 0.75, 9/(5π))

**Main scenario S1 (all estimators).**

| estimator | sign acc | ρ² vs A\* | ρ² vs Z\* | ESS gain vs (a), A\* | ESS gain vs (a), Z\* | weight exp. | clip |
|---|---|---|---|---|---|---|---|
| (a) current | 0.829 | 0.602 [0.598, 0.608] | 0.623 [0.620, 0.627] | 0 | 0 | −1.00 | 0 |
| (b) mean-centred | 0.829 | **0.749** [0.747, 0.753] | 0.724 [0.721, 0.728] | +24.4 % [23.6, 25.3] | +16.1 % [15.6, 16.6] | 0.00 | 0 |
| (c) GRPO ddof 1 | 0.829 | 0.602 | 0.623 | 0 (≡ (a) up to √(3/4)) | 0 | −1.00 | 0 |
| (d1) LOO | 0.829 | **0.749** [0.747, 0.753] | 0.724 [0.721, 0.728] | +24.4 % (≡ (b) up to 4/3) | +16.1 % | 0.00 | 0 |
| (d2) fully LOO SD | 0.829 | 0.541 [0.538, 0.545] | 0.560 [0.557, 0.564] | −10.2 % [−10.6, −9.8] | −10.2 % | −1.00 | 5.07 % |
| (d3) LOO / group SD | 0.829 | 0.602 | 0.623 | 0 (≡ (c) up to 4/3) | 0 | −1.00 | 0 |
| (e0) pooled SD | 0.829 | 0.748 [0.745, 0.752] | 0.723 [0.719, 0.728] | +24.2 % [23.5, 24.9] | +16.0 % [15.5, 16.5] | 0.00 | 0.02 % |
| (e) EB-shrunk SD (d0 fitted) | 0.829 | 0.742 [0.739, 0.746] | **0.729** [0.726, 0.733] | +23.1 % [22.6, 23.7] | **+16.9 %** [16.5, 17.2] | −0.22 | 0 |
| (e) EB, d0 frozen at 16.4 | 0.829 | 0.742 [0.739, 0.746] | **0.729** [0.726, 0.733] | +23.1 % [22.5, 23.8] | +16.9 % [16.5, 17.2] | −0.22 | 0 |
| (f1) median-centred | 0.812 | 0.721 [0.717, 0.725] | 0.696 [0.693, 0.700] | +19.6 % [18.6, 21.0] | +11.7 % [11.0, 12.4] | 0.00 | 0 |
| (f2) median / popSD | 0.812 | 0.576 [0.572, 0.580] | 0.596 [0.594, 0.600] | −4.4 % | −4.4 % | −1.00 | 0 |
| (f3) LOO-median | 0.812 | 0.702 [0.699, 0.706] | 0.679 [0.675, 0.682] | +16.6 % | +8.9 % | 0.00 | 0 |
| (g) rank | 0.812 | 0.541 [0.536, 0.545] | 0.560 [0.557, 0.563] | −10.2 % [−10.3, −10.2] | −10.2 % | −1.00 | 0 |
| oracle σ_p (infeasible) | 0.829 | 0.724 | 0.749 | +20.2 % | +20.2 % | −1.00 | 0 |

Sign accuracy CIs: mean family 0.829 [0.827, 0.830], median family 0.812 [0.811, 0.814] (all members of a family are
identical, ESTIMATORS P3). Best feasible estimator across bootstrap replicates: vs A\* (b) 61.5 % / (d1) 38.5 %
(they are the same direction); vs Z\* EB (fitted or frozen d0) 100 %.

**Robustness across scenarios (point [95 % CI]; ESS gain of the estimator over (a)).**

| scenario | (a) ρ² A\* / Z\* | (e0) pooled: gain A\* / Z\* | (e) EB: gain A\* / Z\* | (e) EB frozen d0 16.4: gain A\* / Z\* | (f1) median: gain A\* / Z\* |
|---|---|---|---|---|---|
| S1 resampled, local | 0.602 / 0.623 | +24.2 % / +16.0 % | +23.1 % [22.6, 23.7] / +16.9 % [16.5, 17.2] | +23.1 % / +16.9 % | +19.6 % / +11.7 % |
| S2 skew-normal, local | 0.611 / 0.632 | +22.8 % / +14.5 % | +21.8 % [21.3, 22.2] / +15.5 % [15.2, 15.8] | +21.8 % / +15.5 % | +15.9 % / +8.1 % |
| S3 resampled, global | 0.602 / 0.625 | +24.4 % / +15.8 % | +23.2 % [22.8, 23.7] / +16.8 % [16.4, 17.1] | +23.3 % / +16.8 % | +19.7 % / +11.4 % |
| S5 stress d0 = 5 | 0.528 / 0.623 | +40.4 % / +3.6 % [3.2, 4.1] | +30.6 % [30.0, 31.0] / +12.0 % [11.7, 12.3] | +36.9 % / +9.9 % [9.5, 10.2] | +36.5 % / −2.1 % |
| S4 Gaussian homosc. | 0.637 / 0.637 | +17.8 % / +17.8 % | +17.8 % / +17.8 % | +17.2 % / +17.2 % | +10.7 % / +10.7 % |

Reading. (i) Every mean-centred estimator that avoids the per-group 3-df SD beats (a) by ≈ +16 – 24 % ESS in all
realistic scenarios, under either oracle; the CIs exclude 0 everywhere. (ii) Most of the gain is present even with
homoscedastic Gaussian noise (S4: +17.8 %): it is the cost of dividing by a noisy SD at G = 4, not a heterogeneity
effect. (iii) Pooled SD (e0) and EB (e) are statistically tied vs A\* (difference ≤ 0.007 in ρ²) and EB is best vs Z\*;
under 3× heterogeneity (S5) the pure pooled SD loses almost all its Z\* advantage (+3.6 %) while EB keeps +10 – 12 %,
even with d0 frozen at the old-RM value. (iv) Robust centring (f1, f3) helps only relative to (a) and is worse than
mean centring because the noise is near-Gaussian. (v) Rank (g) and fully-LOO SD (d2) are worse than (a).

## 7. Limitations

- ρ² is the gradient SNR under the weak-signal score model (ESTIMATORS §4); the translation of +23 % ESS into reward
  or quality in ACE-Step training is **not measured** [HYPOTHESIS]. It is a statement about per-update gradient noise.
- The heteroscedasticity fit assumes Gaussian within-prompt noise (limma) or a t-shape correction (moments); both give
  d0 ≈ 16-17. Without prompt ids, "prompt" heterogeneity is estimated from neighbouring updates, which mixes prompt
  and slow policy drift (the local fit controls the drift).
- The residual pool mixes prompt scales into the shape (heavier tails than the true noise); S2 (parametric) is the
  check, with the same conclusion.
- Old RM, 30-s clips only. A new RM with a different noise scale or much stronger prompt heterogeneity moves H; the
  S5 stress test covers 3× heterogeneity.

## 附註(2026-12-15 約 22:54,由主 session 加註，未重算)
DDPO/NFT 研究(`../ddpo_vs_nft/`)的作者指出：匯出的 log 包含以 `--fork-from` 續訓的 run。續訓 run 的前段與 parent 逐列相同，若兩者都計入，會重複計數 parent 的更新，使「run 數」與以 run 為單位的信賴區間偏樂觀。組內 / 組間變異的點估計受影響較小(重複列對兩者的權重相同)。尚未去重重算，結論標為「可能偏樂觀，待去重驗證」。
