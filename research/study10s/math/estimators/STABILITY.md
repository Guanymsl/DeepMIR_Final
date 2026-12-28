# STABILITY: learning stability in the real training logs (descriptive)

**Label: old-RM, 30-s.** Source: `stability_analysis.py` → `stability_results.json`, `STABILITY_tables.md`
(284 runs, 75,034 rows; 5 smoke/parity runs excluded). Everything here is descriptive: no ranking of arms or
learning rates. CIs: Spearman with run bootstrap; slopes with Newey-West (HAC) standard errors within run.
Arm and lr labels come from launcher manifests/configs where available (130 manifest, 6 config, 6 doc, 6 name-inferred,
141 config default 1e-5; see `real_results.json → run_metadata`).

## 1. What the logs measure

- `gradient_norm` = total norm *before* clipping (`train.py:708`, max_grad_norm 1).
- `reference_deviation` = mean over the update's (sample, timestep) pairs of mean((v_θ − v_ref)²) in velocity
  space (`objective.py:35`, averaged at `train.py:704, 720`), v_ref = the LoRA **initial** state
  (`generator.py:27`, swapped in at `train.py:697`). DDPO runs do not log it.
- `R_mean` = mean training reward of the group (old RM).

**Deviation floor [REAL-DATA].** reference_deviation is exactly 0 at update 1 in every NFT run (B = 0 at init) and
from update 2 sits at a floor of 1.45e-4 (median over NFT runs; IQR 1.40e-4 – 1.56e-4), the same for lr from
2.5e-6 to 1e-4 (update-2 medians 1.47e-4 – 1.99e-4; update-40 log-log slope of dev vs lr 0.016 [−0.020, 0.043]
for A3). The first Adam step moves parameters by ≈ lr·sign(g) (§5), so a displacement-driven MSE would scale ≈ lr²
(1,600× over that range). [HYPOTHESIS] the floor is a numerical artefact of the bf16-autocast forward
(`generator.py:76`) once the LoRA branch is non-zero (RMS 0.012 ≈ accumulated bf16 rounding).
Consequence: values below ≈ 3e-4 do not measure displacement; below I use **excess = dev − run floor**
(median of updates 2-20), and only for t ≥ 160.

## 2. Gradient norm and clipping  [REAL-DATA]

| family, lr | updates | gn median | gn p90 | frac gn > 1 |
|---|---|---|---|---|
| NFT standard (A3), 1e-5 | 1-40 / 41-160 / 161-320 / 321-640 | 0.0062 / 0.0066 / 0.0083 / 0.0117 | 0.014 / 0.015 / 0.019 / 0.028 | 0 |
| NFT temporal variants, 1e-5 | same bins | 0.0092 / 0.0096 / 0.0122 / 0.0189 | 0.022 / 0.023 / 0.035 / 0.080 | 0 / 0 / 0.0002 / 0.075 |
| DDPO, 1e-5 … 6e-4 | all | 3.2e-4 – 5.6e-4 | ≤ 2.4e-3 | 0 |

- Gradient clipping (gn > 1) is active on 1.67 % of all updates, almost entirely in **four diverged 640-update runs**:
  A7 weekend_budget2560 s42/s43/s44 and A5 monday_budget2560 s42 (47-50 % of their updates clipped, gn max 46-67).
  Onset (rolling-20 median gn > 1) at updates 330-349; first gn > 1 at 313-334; final reference_deviation 2.4-2.9
  (≈ 2·10⁴ × floor); reward gain (last 20 % − first 20 %) −0.65 to −0.91. All other runs: ≤ 0.16 % clipped
  (three A6 long runs, gn max ≤ 1.35).
- gn grows slowly during normal training (A3 ×1.9 from 1-40 to 321-640). Typical gn ≈ 0.01 is 100× below the clip
  threshold: **the clip at 1 is not a stability control in normal runs**, and once runs diverge it does not stop the
  divergence (§5: under Adam a clip only rescales g_t; a sustained rescale is normalised away).
- DDPO gradients are ≈ 20× smaller than NFT gradients (different loss normalisation, `ddpo.py:145`); this matters for
  Adam's ε (§5).
- Within a run, Spearman(s0 of the group, gn) has median −0.109 (IQR −0.18, −0.03; 271 runs): the current
  estimator gives every group the same advantage norm, so gn does not grow with the reward spread (it would under
  raw mean-centring).

## 3. Reference deviation vs learning rate and arm  [REAL-DATA]

- A3 at lr 1e-5 (46 runs): dev at 160 = 1.46e-4 (at the floor), at 640 = 7.6e-4 (22 runs). Excess at 640 =
  6.3e-4; growth exponent of excess after 160: ≈ 3.0 (excess ∝ t³).
- Excess at 640, lr 1e-5: A3 6.3e-4 (22 runs) · A6 7.9e-3 (22) · A6_perm 2.8e-4 (17) · B1 2.8e-4 (3) ·
  A6 + reference controller 3.0e-4 (3) · A6 λ-schedule 3.8e-3 (2) · A5 2.39 (1) · A7 2.78 (3).
- Same-seed A6 vs A3 pairs at 640 (19 pairs): geometric-mean dev ratio 11.9 [10.2, 14.0]; reward slope difference
  +0.026 per 100 updates [0.022, 0.031]. (Different metric from the milestone's displacement ratio 9.72 [8.70, 10.89],
  `milestone_2026-12-15/BENCHMARK.md:270`; same direction and order.)
- Matched cumulative lr·t (one high-lr run per arm; weak): A3 lr 4e-5 at t = 160 excess 4.4e-4 vs lr 1e-5 at
  t = 640 6.3e-4 (IQR 4.6e-4 – 7.1e-4); A6 1.12e-2 vs 7.9e-3 (IQR 7.0e-3 – 1.11e-2). Deviation is approximately a
  function of lr·t, as predicted for Adam in the coherent-drift regime (§5); a pure gradient-noise random walk would
  predict a 4× larger value for the high-lr run.
- High lr: A6 lr 4e-5 dev at 160 = 1.1e-2 vs 1.8e-4 at 1e-5 (log-log slope over 45 runs 1.39 [0.002, 3.0]); lr 1e-4
  and 3e-4 runs leave the floor within 3-10 updates.

## 4. Reward progress vs deviation  [REAL-DATA, descriptive; not causal]

- Across the 75 long (640-update) runs: Spearman(R slope, dev640) = 0.58 [0.31, 0.81]. This is driven by arm
  composition (A6 high/high, A6_perm/B1 low/low) and the collapsed runs (A5/A7: highest dev, negative slope).
- Within arm: A3 ρ(R gain, excess640) = +0.42 [−0.01, 0.75]; A6_perm +0.51 [0.04, 0.84]; **A6 −0.48 [−0.75, −0.08]**:
  among A6 runs, the ones that drifted most gained the least training reward.
- At 160 updates (187 runs) R slope is unrelated to dev: ρ = 0.045 [−0.10, 0.19] (most runs still at the floor).
- Within arm, gn (161-640) tracks excess deviation: A3 ρ = 0.62 [0.25, 0.85], A6 0.65 [0.20, 0.90].
- Context, cited not recomputed: same-lr A6 has lower audio quality than A3 on the held-out benchmark, A6 − A3
  (s46, n = 24) PQ −0.477 [−0.71, −0.24], CE −0.890, CU −0.867, RM full −0.114 [−0.28, +0.04]
  (`milestone_2026-12-15/BENCHMARK.md:307`); long pair s43 PQ −0.298 [−0.562, −0.062] and displacement-matched
  DMA6 − A3 PQ −0.081 [−0.126, −0.036] (`controller_maintenance_2026-12-14/phase17b_candidate/VALUE_TRIAGE_P17B.md:20, 24`);
  "same lr is not the same update size", A6 displacement 10.8× A3
  (`analysis_package_2026-12-14/01_reports/RESEARCH_DIRECTIONS_2026-12-14.md:14`). Together with §3 this is the
  descriptive pattern "more training-reward progress per update comes with more drift, and drift costs quality".

## 5. AdamW derivation, checked against the logs

Optimiser: `torch.optim.AdamW(lora_params, lr, weight_decay)` (`train.py:421`), β1 = 0.9, β2 = 0.999, ε = 1e-8
(torch defaults), decoupled decay λ = 0.01, grad-clip 1 before the step.

Per coordinate: m_t = β1 m + (1−β1) g_t, v_t = β2 v + (1−β2) g_t², m̂ = m/(1−β1ᵗ), v̂ = v/(1−β2ᵗ),
θ ← θ − lr·(m̂/(√v̂ + ε) + λθ).  [STANDARD: Kingma & Ba 2015; Loshchilov & Hutter 2019]

| prediction [PROVEN unless noted] | log check [REAL-DATA] |
|---|---|
| Step 1: m̂ = g, v̂ = g², so Δθ = −lr·sign(g) on every coordinate with g ≠ 0 (ε negligible) | Preflight (5,505,024 LoRA params, lr 1e-5): one-step ‖ΔLoRA‖ = 0.015081 = lr·√(2.27·10⁶) ⇒ 41 % of coordinates moved by exactly lr. [HYPOTHESIS] only LoRA-B receives gradient at step 1 (B = 0 ⇒ ∂/∂A = 0); B is < 50 % of LoRA parameters when some adapted layers have d_in > d_out. |
| Scale invariance: g → c·g for all t ⇔ ε → ε/c; relative step change ≈ ε/√v̂ | Per-coordinate RMS gradient ≈ gn/√N: median 4.45e-6 = 445·ε (p01 15·ε). NFT 3.6e-6 – 5.1e-6 ⇒ ε effect ≈ 0.2 %; **DDPO 2.06e-7 = 21·ε ⇒ ≈ 5 %** (more on small coordinates). |
| Gradient magnitude does not set the step; ‖Δθ_j‖ ≤ ≈ 3.16·lr per step (bound (1−β1)/√(1−β2)) | Within A3 at fixed lr, gn is unrelated to dev160 (ρ = 0.02 [−0.31, 0.32]; log-log slope 0.06 [−0.15, 0.25]); the cross-arm correlation (ρ = 0.73 over 187 runs) comes from arm differences. |
| Displacement after T steps per coordinate ≈ lr·Σ m̂/√v̂: pure noise (E g = 0) ⇒ ∝ lr·√T (dev ∝ lr²T); coherent signal μ with noise σ ⇒ ∝ lr·T·μ/√(μ² + σ²) (dev ∝ (lr T)²) [derivation; constants HYPOTHESIS-level] | Deviation ≈ function of lr·t at matched lr·t (§3): favours the coherent regime. [NEGATIVE] neither regime explains the observed excess exponents (≈ 3 for A3, ≈ 3.8 for A6, ≈ 8 in collapses): velocity-space deviation on self-generated samples grows faster than parameter displacement. |
| Gradient clipping multiplies g_t by c_t ≤ 1; Adam divides by an RMS over ≈ 1/(1−β2) = 1000 steps, so a sustained clip is largely undone; a step-wise reweighting remains | A5/A7 diverged runs keep diverging with ≈ 50 % of updates clipped after the onset at ≈ update 330. |
| Decoupled weight decay pulls θ toward 0, i.e. toward B = 0 (the reference) only for B: per step factor 1 − lr·λ = 1 − 1e-7 | Negligible over 640 updates (6.4e-5 relative); A random init is pulled toward 0 as well. |

**What this implies for advantage estimators [PROVEN for the scale statement, HYPOTHESIS for the drift statement].**
(i) A constant rescale of the advantage changes NFT steps by ≈ 0.2 % and DDPO steps by ≈ 5 % via ε; it does change
the balance with adv_clip (NFT proximal term), reference_coefficient and the DDPO KL (ESTIMATORS §6.3).
(ii) An estimator with higher gradient SNR (lower σ at matched μ) makes Adam steps *more coherent*: in the coherent
regime the drift per update rises roughly like √(ρ²_new/ρ²_old); for +23 % ESS that is ≈ +11 % displacement per update
at the same lr. Lower gradient noise therefore means faster movement in *both* reward and deviation; a comparison at
equal lr and equal updates would conflate "better gradient" with "bigger step", exactly the A6 lesson.

## 6. Summary for the estimator question

1. The current estimator is numerically safe: bounded |a| ≤ √3, never clipped, ε irrelevant, constant per-group norm.
   No instability in the logs is attributable to the advantage estimator; the observed collapses (A5/A7, ≈ update 330 of
   640) are arm-specific temporal-credit variants and come with deviation growth, not with advantage saturation.
2. Instability signals worth monitoring in any estimator change: excess reference deviation (after the floor), rolling
   gn median > 1, and reward gain per unit deviation; DDPO has no deviation log (gap).
3. Any lower-noise estimator should be compared at matched deviation (or with the deviation reported alongside
   reward), not only at matched lr.
