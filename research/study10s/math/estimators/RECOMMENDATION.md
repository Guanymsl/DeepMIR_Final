# RECOMMENDATION: clip-level advantage estimator for the 10-s track (G = 4)

**Decision: KEEP the current estimator** (`credit.py:56-59`, popSD + 1e-4, clamp ±5) for the 10-s track's main
comparisons. **Proposed alternative**, only as a separately preregistered estimator study applied identically to NFT
and DDPO: an empirical-Bayes moderated SD with a lagged running pooled variance ("EB-running", below).
Evidence base: old-RM, 30-s logs + maths + semi-synthetic MC. Nothing here changes training code.

## Why keep (for now)

1. **The current estimator is safe.** |a| ≤ √3, so it never saturates and the ±5 clamp never binds; ε has no
   effect (≤ 0.023); each group gets advantage norm ≈ 2 (Σa² ≈ 4) [PROVEN + REAL-DATA, ESTIMATORS §3]. None of the
   instabilities in the logs (A5/A7 collapses around update 330 of 640) is linked to the advantage estimator
   (STABILITY §2, §6).
2. **The available gain is real but small in reward terms, and too small to measure with a realistic number of seeds.**
   Dividing by a 3-df group SD costs gradient efficiency. EB-running recovers
   **+23.1 % [22.6, 23.7] gradient ESS vs the raw-reward oracle and +16.9 % [16.5, 17.2] vs the standardised
   oracle** (semi-synthetic, real residuals, run-cluster bootstrap 200×; REAL_DATA_ESTIMATORS §6). Under Adam the
   expected effect on progress per update is roughly √1.23 ≈ +11 % at most [HYPOTHESIS, STABILITY §5]. With paired seeds
   the minimum detectable effect on the training-reward slope (α 0.05, power 0.8) is 47 % of A3's slope with 4 pairs,
   26 % with 8, 15 % with 20 and 10 % with 40 (`power_check.json`, paired SD 0.0096 per 100 updates from 19 A6/A3 pairs).
   An effect ≤ 11 % needs about 40 or more pairs per algorithm.
3. **A change would confound the 10-s track.** Temporal arms build on the global advantage (`credit.py:121-126`).
   EB changes per-group weights (group-norm CV 0.40 vs 0.0004 today) and breaks comparability with the 30-s history.
4. **Lower gradient noise means faster drift per update** [HYPOTHESIS, STABILITY §5(ii)]. A6 already showed that more
   progress per update came with about 12× the reference deviation and a quality loss (cited context, STABILITY §4).

## What the evidence says about the candidates (G = 4)

| estimator | verdict | key number |
|---|---|---|
| (a) current, (c) GRPO ddof 1, (d3) LOO-mean / group SD | same direction up to constants; safe; pays the 1/s0 noise | ρ²_A 0.602, ρ²_Z 0.623 (S1) |
| (b) mean-centred, (d1) LOO | best vs raw-reward oracle; RM-scale dependent (RMS 0.32), so needs a fixed rescale | ρ²_A 0.749 |
| (e0) pooled running SD | tied with (b) vs A\*; start-of-run spikes up to 16.8, clips 0.02 %; loses its Z\* gain if prompts are heteroscedastic (S5 +3.6 %) | ESS +24.2 % / +16.0 % |
| **(e) EB-running, d0 = 16** | best vs Z\*, near-best vs A\*; bounded ≤ √(d0+3); RMS 0.97–1.01; robust to 3× heterogeneity | ESS +23.1 % / +16.9 % |
| (f1) median, (f3) LOO-median | lower sign accuracy (0.812 vs 0.829); worse than mean centring on near-Gaussian noise | ESS +19.6 % / +11.7 % |
| (d2) fully LOO SD, (f2), (g) rank | worse than (a); (d2) has infinite variance (5.0 % clipped at 5) | ESS −10 % / −4 % / −10 % |

Not claimed anywhere: optimality or UMVUE.

## Risks of the alternative (if run)

- **Reward and quality transfer unknown.** ρ² is a gradient-SNR proxy under a weak-signal score model.
- **Heterogeneity of a new RM or 10-s clips.** With d0 frozen at 16, EB beats (a) vs Z\* only if the true d0 ≳ 3.2
  (`eb_margin_check.json`: −8 % at d0 = 2.5, −1 % at 3, +4.9 % at 4, +8 % at 5). It always beats (a) vs A\* (+17 % to +83 %).
  Old-RM 30-s: d0 = 10.4–46 across all stages and families (REAL_DATA_tables.md).
- **Drift per update rises** (≈ +11 % if the coherent-Adam picture holds), so compare at matched deviation.
- **Prompt weighting changes.** Objective weights move from 1/σ_p toward 1/σ_p^0.22, so high-variance prompts weigh
  more. If the RM is noisier on some prompts, those prompts gain influence.
- **Running statistic.** Lag and drift: within variance falls about 2 % per 100 updates, absorbed by decay 0.9. The first
  update equals (a) by construction.
- **DDPO.** Adam's ε is about 5 % of the step there, so a constant rescale is not exactly neutral. EB keeps RMS ≈ 1, so
  the effect is small. DDPO logs no reference deviation.

## Exact preregistration text (for an optional estimator study)

> **PREREG-EST-10S-v1.** Frozen before any 10-s run that uses the alternative estimator. Analysis code is
> `estimators.py` (sha256 prefix 6971312010146e79).
>
> **Question.** At G = 4, does replacing the group's population SD in the clip-level advantage with an empirical-Bayes
> moderated SD change held-out outcomes?
>
> **Arms.** For each algorithm in {NFT, standard config `configs/standard_nft.json`; DDPO, A1 config}:
> CONTROL = current advantage `a_i = (R_i − mean R)/(popSD(R) + 1e-4)`, clamp ±5.
> TREATMENT = `Â_i = (R_i − mean R) / (sqrt((16·v̄_t + 3·s0²)/19) + 1e-4)`, clamp ±5 (it never binds: |Â| ≤ √19).
> - s0² is the population variance of the group's 4 clip rewards.
> - v̄_t is the lagged EMA (decay 0.9) of the population variances of all previous groups in the same run, with
>   v̄ := s0² at update 1, so update 1 is identical to CONTROL.
> - d0 = 16 is frozen and is not refit.
> - The same Â is used for the NFT weight (`0.5 + Â/(2·adv_clip)`) and for the DDPO advantage.
>
> Everything else is identical across arms: lr, adv_clip, reference_coefficient, DDPO KL β, LoRA, prompts, seeds,
> update budget and evaluation chain.
>
> **Seeds.** n paired seeds per algorithm, with n fixed in advance (n ≥ 20 recommended; the MDE table in
> `power_check.json` is part of this text). A seed fixes the prompt order and the noise in both arms.
>
> **Pre-launch check.** On the CONTROL runs' first 40 updates (all seeds), compute the limma prior d0
> (`estimators.limma_fit` on log s1²). If d0 < 4, report it and do not run TREATMENT. Do not adapt d0.
>
> **Primary endpoint (per algorithm).** The paired difference TREATMENT − CONTROL in the 10-s track's frozen held-out
> RM score at the final update. Two-sided paired t-test, α = 0.05, Holm-adjusted over the two algorithms.
>
> **Co-primary safety.**
> 1. Audiobox PQ paired difference, non-inferiority margin −0.10.
> 2. (NFT) Geometric-mean ratio of excess reference deviation, TREATMENT/CONTROL. Excess = dev − mean of updates 2–20.
>    Report it with a seed-bootstrap 95 % CI.
>
> **Secondary.**
> - Training-reward slope per 100 updates (HAC SE).
> - Gradient-norm medians and the fraction of updates with gn > 1.
> - Matched-deviation comparison: TREATMENT's held-out score at the first checkpoint where its excess deviation
>   reaches CONTROL's final excess deviation.
> - Realised RMS(Â) and the clamp rate (expected 0).
>
> **Decision rule.** Adopt TREATMENT for future runs only if all of the following hold:
> - the primary endpoint is positive for at least one algorithm after Holm adjustment, and its point estimate is not
>   negative for the other;
> - PQ is non-inferior;
> - the upper 95 % CI of the deviation ratio is < 1.5.
>
> Otherwise keep CONTROL. A null or negative result is reported as such.
>
> **Labels.** All results are labelled with the RM and clip length. Old-RM 30-s evidence motivates this study but is
> not part of its test.

## What remains unverified

- Whether gradient-ESS gains translate into reward or quality gains in ACE-Step LoRA training.
- 10-s clips and any new RM: H, d0, noise shape and the RMS calibration must be re-measured (pre-launch check).
- Some lr and arm labels are inferred from run names or the config default (STABILITY header).
- The deviation floor explanation and the Adam drift-speed estimate are hypotheses.
