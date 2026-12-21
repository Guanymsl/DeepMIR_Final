# Study 2: shrinkage and advantage estimation for any G (research record)

Status 2026-12-15: sections 1–9 and 12 are done. Sections 10–11 are pending because they need the new team RM.
Compute: local CPU only (Python 3.11.9, numpy 2.2.6, scipy 1.16.1), fixed seeds. The school CPU cluster could not be
reached, so nothing ran there. No GPU was used.
Tags: [PROVEN] [STANDARD RESULT + cite] [HYPOTHESIS] [SYNTHETIC] [REAL-DATA old RM] [NEGATIVE] [INCONCLUSIVE].
Every number below comes from a script in this folder (file named next to it), or from `../study1_group_size`.
This study extends the G = 4 study in `../../math/estimators/` and reuses its code; nothing is copied.

## 1. Research question

Setting: ACE-Step 1.5 + LoRA, 10-s instrumental clips, one scalar reward per clip, DiffusionNFT (A3) and DDPO (A1).
Both use group-relative advantages over G rollouts of one prompt. The code currently uses
a = (r − mean_g)/(popSD_g + 1e-4) (`tnft/credit.py:56-59`), and DDPO clamps a to ±5 (`tnft/ddpo.py:85`).

For G ∈ {2, 4, 8, 16, 32}, which within-group estimator should be used? Candidates: current, mean-centring without
an SD, pooled SD, shrinkage variance (empirical Bayes / limma), LOO baseline, LOO-SD, rank, and robust ones
(median, median/MAD, trimmed). Compare their bias, variance, MSE and correlation with the oracle advantage, and do the
same for the gradient (MSE, cosine alignment, SNR, sample efficiency). Derive the optimal shrinkage coefficient and
the conditions under which it is optimal. Keep two questions apart: "best variance estimator" and "best
policy-gradient estimator". Show where their answers differ.

## 2. Literature review (citations checked by WebSearch on 2026-12-15 unless marked [UNVERIFIED])

Already known:
- Group-relative advantages with per-group SD normalisation: GRPO (Shao et al. 2024, arXiv 2402.03300).
  Dr. GRPO (Liu et al. 2025, arXiv 2503.20783) drops the SD division and argues that it biases the objective toward
  low-variance (easy or hard) prompts. That is the A*-versus-Z* target distinction used here.
- Leave-one-out baselines: Kool, van Hoof, Welling 2019 (ICLR workshop, "Buy 4 REINFORCE samples, get a baseline for
  free"); RLOO (Ahmadian et al. 2024, arXiv 2402.14740, ACL 2024).
- Diffusion RL: DDPO (Black et al. 2023, arXiv 2305.13301); DiffusionNFT (Zheng et al. 2025, arXiv 2509.16117,
  ICLR 2026).
- Variance-reduction theory for baselines: Weaver & Tao 2001 (UAI, 538–545, optimal baseline); Greensmith, Bartlett,
  Baxter 2004 (JMLR 5:1471–1530).
- Shrinkage: James & Stein 1961 (Proc. 4th Berkeley Symp. 1:361–379); Efron & Morris 1973 (JASA 68:117–130) and 1975
  (JASA 70:311–319). Stein 1964 (Ann. Inst. Stat. Math. 16:155–160) improved on the usual variance estimator.
  Moderated variances: Smyth 2004 (limma, SAGMB 3(1) Art. 3, doi 10.2202/1544-6115.1027). Its posterior-variance
  weight d/(d0+d) is the w* of Theorem S2.1.
- Rank-based fitness shaping: Wierstra et al. 2014 (JMLR 15:949–980). Salimans et al. 2017 (arXiv 1703.03864) use
  rank transformation; the exact centred-rank detail was not confirmed.
- Very small groups: "It Takes Two" / 2-GRPO (Wu et al. 2025, arXiv 2510.00977).
- Samuelson's inequality for |a| ≤ √(G−1) (Samuelson 1968) [UNVERIFIED in this session; also re-derived below].

Possibly new (not found in the abstracts searched; novelty not established):
(i) For Gaussian noise and a scaled-inverse-χ² prior, per-group SD beats pooled SD against the standardised target
exactly when d0 < G + 1 (Theorem S2.0).
(ii) The Cauchy–Schwarz characterisation c* = E[σ^−α | e] of the optimal scale (Theorem S2.1). It yields a universal
shrinkage weight w* = d/(d0+d), and the optimal power α_eff depends on the score geometry and on γ.
(iii) Measured ranking reversals: the best variance estimator is not the best policy-gradient estimator.

## 3. Mathematical formulation

Rewards: r_pi = μ_p + σ_p ε_pi, i = 1..G, with ε i.i.d. (mean 0, variance 1).
Group statistics: e_i = r_i − r̄, s0² = Σe²/G, s1² = Σe²/(G−1), d = G − 1.
Prior on the prompt variances: σ_p² ~ Scaled-Inv-χ²(d0, s_pr²) (conjugate; d0 = ∞ means homoscedastic).
H := (Eσ)²/Eσ² ∈ (0, 1].

Estimators (`advlib.estimator_suite`):

| Name | Formula |
|---|---|
| current | e/(s0 + 1e-4) |
| grpo_ddof1 | e/s1, clamped to ±5 |
| mean | e |
| loo | e·G/(G−1) |
| loo_loosd | LOO mean and LOO SD (needs G ≥ 3) |
| pooled | e/s_pool |
| eb_limma | e/s̃, with s̃² = (d0 s_pr² + d s1²)/(d0 + d) and (d0, s_pr²) fitted by limma |
| median | r − median |
| trim25 | r − trimmed mean |
| loo_median | LOO median baseline |
| median_mad | (r − median)/(1.4826·MAD), clamped to ±5 |
| rank | centred ranks scaled to unit variance |
| oracle_sigma | e/σ (infeasible benchmark) |

Targets:
- A* = r − μ: the raw objective J = E r.
- Z* = (r − μ)/σ: the standardised objective. Each prompt is weighted by 1/σ_p. This is what the current estimator
  targets as G → ∞.
- General target family: T_α = σ^−α (r − μ).

Advantage-level metrics: ρ²(Â, T) pooled over prompts and samples. The fair MSE is 1 − ρ², i.e. the MSE after the best
rescaling. Also raw MSE, bias and sign accuracy.

Gradient model (weak-signal projection model):
- Per-sample score S_i ∈ R^D, with E[S_i | r_i, p] = b_p (r_i − μ_p) v_p and b_p = σ_p^−γ.
- The residual ξ_i is independent of all rewards, with trace T.
- Hence ∇J_p = b_p σ_p² v_p.
- Update: ĝ = (1/(BG)) Σ_p Σ_i Â_pi S_pi.

Gradient metrics:
- ρ²_g = ⟨g, Eĝ⟩²/(‖g‖² E‖ĝ‖²). This is the normalised one-step improvement with the best step size.
- cos_bias = cos(Eĝ, g); SNR = ‖Eĝ‖²/E‖ĝ − Eĝ‖².
- Sample efficiency: ESS ratio = ratio of ρ²_g between two estimators (paired Monte Carlo).

Two geometries:
- Parallel: v_p = v for every prompt.
- Orthogonal: the v_p are orthonormal, and the raw-objective target weights each prompt by ‖∇J_p‖ = b_p σ_p².

## 4. Assumptions

A1. Within a group, rewards are exchangeable i.i.d. draws from the prompt's reward law.
    Gaussianity is used only where stated (κ_G, conjugacy, S2.0).
A2. Prompt variances follow the conjugate prior (S2.0, S2.1). A non-conjugate prior keeps c* = E[σ^−α|e] but loses the
    closed power form (form not checked here).
A3. Gradient results use the weak-signal projection model. The residual score noise dominates and does not depend on
    rewards. The coupled (finite-signal) regime is studied only by Monte Carlo (`mc_gradient.py`).
A4. The ±5 clamp and ε = 1e-4 are ignored in proofs. P1 shows the clamp is inactive for G ≤ 26. The ε effect is
    < 0.5% once the group SD exceeds 0.05 (test).
A5. Real data: old RM scores of 10-s base-model clips (A0 pool). Main panel = 10 instrumental prompts × 16 clips; all
    20 prompts appear only as a sensitivity row. The new RM may change d0, H and skewness.

## 5. Derivations and proofs

P1 [PROVEN] (bound and exact law of the current advantage).
- With ε = 0, a = √G·u, where u = e/‖e‖ is a unit vector in the (G−1)-dimensional subspace orthogonal to 1.
- Hence |a_i| ≤ √(G−1) (Samuelson).
- Under spherical noise, u is uniform on that sphere, and a_i²/(G−1) = ⟨u, w⟩² with w a fixed unit vector in the
  subspace. So a_i²/(G−1) ~ Beta(1/2, (G−2)/2) and E a⁴ = 3(G−1)/(G+1).
- Consequences: the ±5 clamp cannot bind for G ≤ 26; at G = 32, P(|a| > 5) = 3.2e-12.
  The NFT weight range is 0.5 ± min(√(G−1), 5)/10.
- Checks (`closed_forms_G.json`): the Monte Carlo E a⁴ matches the formula; KS p-values for the Beta law are in
  0.049–0.98.

P2 [PROVEN] ρ²(mean, A*) = (G−1)/G for any noise law and any heterogeneity.
Reason: Cov(e_i, r_i − μ) = Var e_i = σ²(G−1)/G.

P3 [PROVEN] ρ²(current, Z*) = (E s0/σ)² for any noise law.
- Reason: Σ_i a_i Z_i = Σ e_i ε_i/s0 = Σ e_i²/(σ s0) = G s0/σ, and Σ a² = G.
- Under Gaussian noise this equals κ_G² = (2/G)(Γ(G/2)/Γ((G−1)/2))².
- Values for G = 2, 3, 4, 6, 8, 12, 16, 24, 32: 0.3183, 0.5236, 0.6366, 0.7545, 0.8149, 0.8760, 0.9068, 0.9377, 0.9533.
- κ_G is increasing and concave in G (checked for G = 2..32).

P4 [PROVEN] Under Gaussian noise (s0/σ is then independent of σ): ρ²(current, A*) = κ_G² H and
ρ²(pooled, Z*) = ((G−1)/G) H.

Theorem S2.0 [PROVEN identity; monotonicity of H checked numerically]. Assume a Gaussian law and a conjugate prior.
Per-group SD beats pooled SD against Z* iff H < κ_G² G/(G−1). For the conjugate prior,
H(d0) = ((d0−2)/2)(Γ((d0−1)/2)/Γ(d0/2))².
- Claim: H(G+1) = κ_G² G/(G−1) exactly. Proof: Γ((G+1)/2) = ((G−1)/2)Γ((G−1)/2), so
  H(G+1) = ((G−1)/2)·Γ(G/2)²/(((G−1)/2)² Γ((G−1)/2)²) = (2/(G−1))(Γ(G/2)/Γ((G−1)/2))² = κ_G² G/(G−1).
- H increases in d0. So **current beats pooled against Z* iff d0 < G + 1**. Boundaries for G = 2, 4, 8, 16, 32 are
  d0* = 3, 5, 9, 17, 33 (`test_boundary_d0_equals_G_plus_1`).
- Against A*, pooled ≥ current whenever (G−1)/G ≥ κ_G², which holds for every G (P2, P4 with H ≤ 1).

Theorem S2.1 [PROVEN] (optimal scale; the "optimal shrinkage coefficient").
Setup: estimators Â_i = c(e)·e_i, where c depends on the group only through e. This class contains current, pooled,
EB and mean. Use the target T_α.
- Since Σ_i e_i (r_i − μ) = Σ e_i² = G s0²:
  ρ²(cE, T_α) = (E[c s0² σ^−α])² / (E[c² s0²] · E[σ^(2−2α)]).
- Write E[c s0² σ^−α] = E[c s0 · s0 m_α(e)] with m_α(e) = E[σ^−α | e]. By Cauchy–Schwarz this is maximised iff
  **c*(e) ∝ E[σ^−α | e]**, for any noise law and any prior.
- With Gaussian noise and the conjugate prior, σ² | e ~ Scaled-Inv-χ²(d0 + d, s̃²), and the group depends on σ only
  through s1² (sufficiency; e/‖e‖ is ancillary). Then E[σ^−α | e] = const · s̃^−α with
  **s̃² = (1 − w*) s_pr² + w* s1², w* = d/(d0 + d) = (G−1)/(d0 + G − 1)**.
- Two cases:
  - α = 1 (Z*): the optimum is exactly the EB/limma estimator. Current (w = 1) is optimal only in the limit d0 → 0.
  - α = 0 (A*): c* is constant, i.e. mean-centring (or LOO) is optimal within the class.
- Quadrature check (d0 = 16, Gaussian): over grids w ∈ {0, …, 1} and β ∈ {0, 0.5, 1, 1.5}, the maximiser is
  (w*, α) (`test_optimal_scale_theorem_grid`). Values at old-RM 30-s d0 = 16.4, α = 1, current / optimum:
  G = 2: 0.3183 / 0.4858; 4: 0.6366 / 0.7309; 8: 0.8149 / 0.8565; 16: 0.9068 / 0.9227; 32: 0.9533 / 0.9586
  (`closed_forms_G.json`).
- Erratum: the quadrature in `closed_forms_G.json` prints 0.3197 for current at G = 2. That is an artefact of the
  √ singularity of the χ²_1 density. The exact value is κ_2² = 0.3183 (P3). The independent check reproduced 0.3183
  and every optimum value above.

Theorem S2.1′ [PROVEN under A3] (gradient level; geometry and γ). Under the projection model:
- E ĝ = (1/B) Σ_p b_p E[c s0² | σ_p] v_p.
- In the weak-signal limit, E‖ĝ‖² ≈ (T/(B²G)) Σ_p E[c² s0² | σ_p].

Parallel geometry: ρ²_g ∝ (E[c s0² σ^−γ])² / E[c² s0²], so α_eff = γ.

Orthogonal geometry with target weights t_p = σ_p^−α · ‖∇J_p‖:
- ρ²_g ∝ (Σ t_p b_p E[c s0²])² / (Σ t_p² · Σ E[c² s0²]).
- This gives **α_eff = 2γ + α − 2**.

The same Cauchy–Schwarz step then gives c* ∝ s̃^−α_eff with the same w*. So the shrinkage weight is universal, but
the power depends on the policy's score geometry and on γ.
- Neither the geometry nor γ can be identified from rewards.
- Examples:
  - Parallel, γ = 1 → current's power (1) is right.
  - Orthogonal, γ = 1, raw objective → α_eff = 0, i.e. mean-centring.
  - Orthogonal, γ = 0, raw objective → α_eff = −2, i.e. c ∝ s̃²: high-variance groups get *more* weight.
- Moment condition: E σ^(2·max(0, −α_eff)+2) < ∞ is sufficient. It is tight for α_eff ≤ 0; for 0 < α_eff < 1 only
  Eσ^(2−2α_eff) < ∞ is needed. With d0 = 5 and α_eff = −2 the condition needs Eσ⁶ < ∞, i.e. d0 > 6, so it fails.
- Hidden assumption, now explicit (independent check G1-a): the residual score-noise trace T is the same for every
  prompt and independent across rollouts. If T_p ∝ σ_p^τ, the same Cauchy–Schwarz step gives
  c* ∝ E[σ^−α_eff | e]/E[T_p | e] ∝ s̃^−(α_eff + τ). So the optimal power also depends on how score noise scales
  across prompts (τ). That is one more quantity that rewards cannot reveal.

Lemma S2.2 [PROVEN] (variance estimator vs policy-gradient estimator).
- Under the conjugate prior, the Bayes estimator of σ² under squared loss is the posterior mean,
  s̃² · (d0+d)/(d0+d−2).
- For any loss, the Bayes estimator is some function f_L(s̃²). It is linear in s̃² only for scale-equivariant losses
  (e.g. the posterior mode is s̃²(d0+d)/(d0+d+2)).
- So every Bayes variance estimator uses the same shrinkage weight w* through s̃², and differs only by the map f_L.
- The best PG estimator is e · s̃^−α_eff. It coincides with "divide by the best SD estimate" only when α_eff = 1.
- The two problems share w* but differ in the power. The power depends on (geometry, γ, target), and those cannot be
  read from rewards.

## 6. Theoretical predictions (before the Monte Carlo and real-data checks)

T1. Against A*, mean/LOO is optimal within the scale class for every G and every heterogeneity. The current estimator
    loses the factor κ_G² H/((G−1)/G). At G = 4 with Gaussian noise, d0 = 16: 0.6143/0.75 = 0.82.
T2. Against Z*, EB/limma with w* is optimal. Current beats pooled iff d0 < G + 1.
    Correction from the independent check (G1-s4): the current-vs-pooled gap does not shrink like 1/G. As G grows,
    ρ²(current, Z*) = κ_G² → 1 while ρ²(pooled, Z*) = ((G−1)/G)H → H, so the gap tends to 1 − H. The EB-vs-current gap at d0 = 16.4 shrinks
    faster than 1/G: 0.042, 0.016, 0.005 for G = 8, 16, 32.
T3. The ±5 clamp never binds for G ≤ 26. LOO-SD has a heavy-tailed advantage and behaves worst at small G.
    Rank loses information under Gaussian noise but is robust to strong skew.
T4. At the gradient level, rankings follow α_eff. With finite signal (coupling) they may deviate (A3 violated).

## 7. Monte Carlo verification [SYNTHETIC]

Advantage level (`mc_advantage.py` → `results/mc_advantage.{json,csv}`; 1.6M/G groups per cell). Scenario calib_gauss_d16:
Gaussian noise, d0 = 16, calibrated to the old RM.

| G | current A / Z | mean A / Z | EB A / Z |
|---|---|---|---|
| 2 | 0.308 / 0.319 | 0.500 / 0.482 | 0.500 / 0.483 |
| 4 | 0.615 / 0.637 | 0.750 / 0.724 | 0.745 / 0.731 |
| 8 | 0.787 / 0.815 | 0.875 / 0.845 | 0.864 / 0.857 |
| 16 | 0.876 / 0.907 | 0.938 / 0.905 | 0.920 / 0.923 |
| 32 | 0.920 / 0.953 | 0.969 / 0.935 | 0.945 / 0.959 |

Other estimators at G = 4, A target: rank 0.553, loo_loosd 0.538, median 0.705.
These match T1 and T2: the closed forms are 0.6143, 0.75 and 0.7433 at G = 4, and 0.9068 for Z at G = 16.

Ranking reversal (Lemma S2.2) at G = 16. Log-scale MSE as a variance estimator:
EB 0.017 < pooled 0.033 < per-group 0.036 < MAD 0.093. So per-group SD is the worse variance estimator, yet as a PG
estimator against Z it is the better one: 0.907 vs 0.905 (d0 = 16 < 17, as S2.0 predicts).
In hetero_gauss_d4 at G = 16 (Z target): current 0.907 > pooled 0.765, with EB at 0.914.

Gradient level, coupled regime (`mc_gradient.py` → `results/mc_gradient.{json,csv}`): D = 16, B = 8,
30 sets × 1000 reps. Values are paired ESS relative to current (target A / target Z).

| Scenario, G | mean | EB | pooled | rank | median | loo_loosd |
|---|---|---|---|---|---|---|
| calib, G = 2 | 1.446 / 1.349 | 1.467 / 1.386 | 1.446 / 1.349 | 0.996 / 0.996 | – | – |
| calib, G = 4 | 1.140 / 1.055 | 1.154 / 1.088 | 1.140 / 1.055 | 0.903 / 0.902 | 1.076 / 0.995 | 0.868 / 0.868 |
| calib, G = 16 | 1.001 / 0.894 | 1.028 / 0.973 | – | 0.933 / 0.931 | – | – |
| calib, G = 32 | 1.001 / 0.895 | 1.021 / 0.984 | – | – | – | – |
| homo, G = 16 | 0.942 / 0.942 | = mean | = mean | – | – | – |
| hetero_d4, G = 16 | 1.311 / 0.774 | 1.080 / 0.993 | – | – | – | – |
| strongskew, G = 4 | 0.610 / 0.560 | 1.062 / 1.043 | 0.712 / 0.658 | – | – | – |
| strongskew, G = 16 | 0.615 / 0.551 | 1.008 / 0.994 | – | 1.176 / 1.180 | – | – |
| strongskew, G = 32 | – | – | – | 1.269 / 1.282 | – | – |

Notes on the table:
- homo, G = 16: the finite-signal reversal [SYNTHETIC; mechanism HYPOTHESIS]. At the advantage level mean beats
  current, but here current beats mean.
- strongskew uses a lognormal link; limma fits d0 at only 1.4–3.5 there.
- Bias cosines (calib, G = 4): current 0.984, EB 0.999 against A.

Geometry check (`weak_limit_geometry.py` → `results/weak_limit_geometry.json`):
- Part A (quadrature, d0 = 16.4 and 21.16): the argmax power equals α_eff, and the argmax w equals w*, in every case
  (e.g. 0.15 vs 0.155, 0.48 vs 0.478).
- Part B (vector Monte Carlo, finite B = 8, exact geometries):
  - d0 = 16: the argmax power matches α_eff in **8/8** cells.
  - d0 = 5: 6/8. Both misses are orthogonal γ = 0, where the Monte Carlo gives −1 and theory −2. That is exactly the
    cell where the moment condition fails (Eσ⁶ = ∞) [NEGATIVE for the formula outside its conditions].
  - The Monte Carlo ESS ratios agree with the finite-batch formula within about 0.01–0.03.

## 8. Real-data offline verification [REAL-DATA old RM]

Data: `real_pool.py` → `results/real_pool.json`; ids are discarded at load. 10 instrumental prompts × 16 clips (10-s,
base model, old RM). All subsets of size G = 2, 4, 8 are enumerated. Two oracles: inclusive, and held-out (the other
16 − G clips). Pooled/EB priors use leave-one-prompt-out. Confidence intervals come from a prompt-cluster bootstrap
(2000 resamples).

Descriptive statistics:
- within variance 0.4025; between-prompt mean variance −0.0093 (ICC −0.024)
- limma d0 = 21.16, s_pr² = 0.3695; H_obs 0.949; CV of σ 0.244
- skewness of standardised residuals −0.640; E a⁴ (G = 16) 3.139 vs 2.647 for the Beta law
- all 20 prompts: d0 39.9, ICC 0.054

Held-out results, corrected to the true-oracle scale by Lemma S1.4 (`../study1_group_size/real_G_curve.py`). Real
values with 95% CI; the synthetic calib values are in brackets.

| G | current | mean | EB_lopo | rank | median |
|---|---|---|---|---|---|
| 2 | 0.296 [0.272, 0.318] (0.308) | 0.500 (0.500) | 0.499 | – | – |
| 4 | 0.601 [0.558, 0.643] (0.615) | 0.750 | 0.748 | 0.531 (0.553) | 0.726 (0.705) |
| 8 | 0.789 [0.743, 0.831] (0.787) | 0.875 | 0.873 | – | – |

- Mean-centring hits (G−1)/G exactly. This is an algebraic identity, not evidence.
- The real current values match the calibrated synthetic prediction within the CIs.
- Held-out Z target (uncorrected): G = 4 current 0.518 vs mean 0.637; G = 8: 0.611 vs 0.673.

Gradient geometry on real pools (`weak_limit_geometry.py` Part C; held-out oracle; relative to mean):

| Geometry | current at G = 2 / 4 / 8 |
|---|---|
| parallel γ = 0 | 0.591 / 0.802 / 0.901 |
| parallel γ = 1 | 0.660 / 0.893 / 1.001 |
| orthogonal γ = 0 | 0.473 / 0.645 / 0.732 |

Other estimators in Part C: pooled reaches 1.030 at orthogonal γ = 0; EB_lopo stays at about 0.99–1.01.

Sensitivity to other reward metrics [INCONCLUSIVE, exploratory]: the S2.0 rule (current vs pooled against Z) has the
predicted sign in 9/10 (metric, G) cells. limma d0 by metric: PQ 4.99, CE 8.56, CLAP 25.3, MuQ ∞. The PQ cell at
G = 4 sits on the boundary (d0 ≈ 5) and goes against the rule.

## 9. GPU experiment design (minimal; after the RM arrives)

Nothing here needs a GPU before the RM. Once the new RM exists:
- (a) Score the same A0 pool, 16 clips × 20 prompts (≈ 8 GPU-min generation if clips must be regenerated, plus RM
  time), and rerun `real_pool.py` and `weak_limit_geometry.py` Part C with the new metric column.
- (b) Formal training (needs approval): NFT A3, G = 4, current vs EB/limma (prior fitted on the pool), 160 updates,
  3 seeds each. That is about 6 runs × 19 min ≈ 115 GPU-min, using the TRAINING_PREP estimate (extrapolated).
- Primary endpoint: dev-split new-RM reward gain. Secondary: per-update gradient-norm SNR.
- Expected effect (S2.1/S2.1′): an ESS gain of 1.08–1.18 at G = 4 (synthetic calib, t5, left-skew). That is too small to separate with 3 seeds, so
  (b) is a "no harm" check, not a superiority test.

## 10. Formal training validation

Pending: needs the new RM.

## 11. Theory vs experiment

Pending: needs the new RM (offline replication (a) and training (b)).

## 12. Conclusions and negative results so far

1. [PROVEN] For the raw objective, mean-centring/LOO is optimal among scale estimators for every G. The current SD
   division costs a factor κ_G² H·G/(G−1): 0.82 at G = 4, falling to about 0.95 at G = 32. On real old-RM 10-s pools
   the factor is 0.80 at G = 4 [REAL-DATA old RM].
2. [PROVEN] For the standardised objective, the optimal estimator is e/s̃ with the limma weight w* = (G−1)/(d0+G−1).
   Current beats pooled exactly when d0 < G + 1. With the old RM, d0 ≈ 16–21, so pooled ≈ EB > current at G ≤ 8.
   Near G = 16 the two are indistinguishable.
3. [PROVEN under A3] At the gradient level the best power is α_eff = γ (parallel) or 2γ + α − 2 (orthogonal). The
   shrinkage weight is universal; the power cannot be identified from rewards. So the best variance estimator (limma
   s̃²) and the best PG estimator (e·s̃^−α_eff) differ unless α_eff = 1.
4. [SYNTHETIC] EB/limma is the most robust single choice. Its paired ESS relative to current is ≥ 0.97 in the
   calibrated, t5 and left-skew scenarios for G ≥ 4 and both targets, and 1.08–1.18 at G = 4 (calib, t5, left-skew). Its worst case is the
   homoscedastic coupled regime (0.93–0.94), where current wins.
5. [NEGATIVE] LOO-SD (ESS 0.87 at G = 4), median/MAD and rank are dominated under near-Gaussian rewards. Rank helps only
   under strong skew (1.18–1.28 at G ≥ 16). The formula for the orthogonal-γ0 optimum fails when Eσ⁶ = ∞.
6. Limits: everything uses old-RM scores. Gradient claims rest on a projection model whose geometry and γ are unknown
   for ACE-Step LoRA scores. No training run was done.

## Files

`advlib.py` (library), `mc_advantage.py`, `mc_gradient.py`, `real_pool.py`, `weak_limit_geometry.py`,
`test_advlib.py` (8/8 pass, including the privacy scan), `results/*`, `PREDICTIONS_PREREG.md` + `PREREG_HASH.txt`.
Run times: 155 s, 99 s, 105 s and 104 s on a laptop CPU.

## Independent check

Verdict: PASS (0 errors, 7 caveats, 5 style). The full text is in the section "Independent check (verbatim)" below.

---

## Independent check (verbatim)

Reviewer: independent Claude agent. It was a fresh read-only subagent. It saw only the records and the code, not how
the work was done. Run on 2026-12-15, covering Studies 1, 2 and 4. Its report is copied below without edits. The
corrections it prompted were applied to sections 5, 6, 8 and 12 of the Study 2 and Study 4 records, marked
"independent check". No prediction in the PREREG files depends on a corrected statement in a way that changes its
direction.

```
PASS: no mathematical errors found. 12 findings: 0 errors, 7 caveats, 5 style. Most severe first: G3-a, G3-b, G3-c, G3-d, G1-a, G2-a, G2-b.

**Group 1: Study 2 (S2.0, S2.1, S2.1′, S2.2). Verdict: CORRECT WITH CAVEATS**
The algebra holds as written:
- P3/P4.
- The H(d0) formula and H(G+1) = κ_G²·G/(G−1).
- The conjugate posterior and the Cauchy–Schwarz step c* ∝ E[σ^−α | e].
- The E ĝ and noise terms and both α_eff exponents (γ; 2γ+α−2).
- d0 > 6 for Eσ⁶.
- S2.2's posterior mean.

Findings:
- G1-a (caveat), S2.1′. Hidden assumption: the residual score-noise trace T is the same for every prompt and independent across rollouts. If T_p ∝ σ_p^τ, the same Cauchy–Schwarz step gives c* ∝ E[σ^−α_eff | e]/E[T_p | e], i.e. ∝ s̃^−(α_eff+τ). So the "universal power" claim also depends on how score noise varies across prompts. The assumption should be stated.
- G1-s1 (style), S2.1 numbers. "G=2 current 0.3197" contradicts the exact κ_2² = 0.3183 that P3 states (Gaussian, ε=0, any prior). It is a quadrature artefact (sqrt singularity at G=2). My independent quadrature gives 0.3183, and reproduces the optimum values 0.4858 / 0.7309 / 0.8565 / 0.9227 / 0.9586 exactly.
- G1-s2 (style), Lemma S2.2. "For any proper loss … limma s̃² for every use" overstates it. The Bayes estimator is f_L(s̃²), with f depending on the loss (linear only for scale-equivariant losses: posterior mean ν s̃²/(ν−2), mode ν s̃²/(ν+2)). Also the posterior mean equals s̃²(d0+d)/(d0+d−2); it is not just ∝. The shared-w* conclusion stands.
- G1-s3 (style), S2.1′ moment condition. Eσ^(2·max(0,−α_eff)+2) < ∞ is sufficient but not tight: for 0 < α_eff < 1 only Eσ^(2−2α_eff) is needed. It is correct for α_eff ≤ 0, including the d0=5 / α_eff=−2 failure.
- G1-s4 (style), §6 T2. "Their gap shrinks like 1/G" is wrong for current vs pooled (the gap tends to 1−H, it does not shrink). For EB vs current, the record's own numbers shrink about 3× per doubling of G (0.042 / 0.016 / 0.005), faster than 1/G.

**Group 2: Study 4 objective (S4.1, S4.2, S4.2′). Verdict: CORRECT WITH CAVEATS**
- S4.2 is correct: the LOO noise E ΣA² = n²σ²/(n−1), the Lagrange optimum (n_p−1) ∝ σ_p, and the 1/H_batch bound.
- S4.2′ is correct for parallel geometry with γ=1.

Findings:
- G2-a (caveat), S4.2′ "other geometries: optimum stays near equal". Exact enumeration of all 245,157 integer allocations (K=8, N=32), 40 prompt sets each:
  - d0=16.4: the optimum is equal allocation or at most 1.8% better.
  - orthogonal γ=0, d0=5: the optimum beats equal by 2.9% on average and up to 12.4%, with SD(n_p) up to 1.2.
  The claim holds only for moderate heterogeneity.
- G2-b (caveat), S4.1. Q maximises the descent-lemma lower bound, so "ΔJ* =" should read "guaranteed ΔJ ≥". Also Q does not change when ĝ is rescaled, so a bias factor common to all prompts is invisible to Q. "Penalises bias" applies only to bias that varies across prompts.

**Group 3: variable G and adaptive bias (S4.3, S4.3a, S4.4). Verdict: CORRECT WITH CAVEATS**
- S4.3 holds: the identity (1/n) Σ A_loo,i (r_i − μ) = s_n², and E ĝ_p = ∇J_p · E[s²_N]/σ_p².
- S4.3a holds as stated.
- S4.4(a), (b) and (d)'s formula ω_p ∝ b_p(n_p−1) are correct.

Findings:
- G3-a (caveat), S4.3a IPW and §8(b). The "known continuation probability" is unknowable for a deterministic pilot-threshold rule: π_p depends on the unknown σ_p. With a global median threshold, π = 0.26 / 0.50 / 0.63 at σ = 0.6 / 1 / 1.4. The §8(b) "valid split" used each prompt's oracle pool median (π = 1/2 by construction), so 0.996–1.007 does not validate a deployable rule.
- G3-b (caveat), S4.3a(ii). "Unbiased for any stage-2 count m ≥ 1" needs m to be fixed by the pilot alone. If stage 2 stops on its own rewards (sequential within stage 2), bias returns. Monte Carlo (4M groups): stopping after one stage-2 draw when its term exceeds σ² gives factor 1.271, vs 1.000 when m depends only on the pilot.
- G3-c (caveat), S4.4(c). Inverse-variance weights (n_p−1)/σ_p² are Q-optimal in parallel geometry only when all ∇J_p have equal magnitude (γ=2), which is consistent with (d). With K=8, N=32, d0=5 and Neyman n, Q of inverse-variance / Q-optimal = 0.68 (γ=0), 0.90 (γ=1), 1.000 (γ=2).
- G3-d (caveat), S4.4(d) and §12.4. "W2 beats W1 in parallel geometry" is true for γ=0 and can be proved: W2's vector is the optimal vector plus W1's, so it is never less aligned. It fails for γ=1: under Neyman n, W1 is exactly Q-optimal and W2/W1 = 0.95 on average (minimum 0.75, 200 sets). Statements need a "γ≈0" qualifier.
- G3-s5 (style), S4.4(a). The estimator is not named. Unbiasedness holds for LOO only; for the current estimator with variable n, W1 reweights prompts by κ_{n_p}.

Study 1, S1.1–S1.3 (read only): correct. G* = 1+√(V_w/V_b) follows from the derivative, the S1.2 rescaling is right, and S1.3's lower bound on G* follows from argmin monotonicity in V.

**Checked numerically** (independent Python, nothing imported from the study code):
- κ_G² table.
- H(G+1) identity: agrees to about 1e-14 for G = 2–100.
- H monotone in d0: float grid 2–2000, mpmath spot checks to 1e6. Boundary d0* = G+1.
- T1 factor: 0.819 at d0=16.
- S2.1 by log-grid quadrature: L-BFGS over (w, β) at G=4, d0=16 returns (w*=0.158, β=α) for α = 1 and 1.5 (for α=0, β=0, so w is irrelevant).
- S4.2 Lagrange: equal/optimal noise ratio = 1/H exactly.
- κ_n strictly concave for n = 2..199.
- S4.2′ exhaustive enumeration: equal allocation is optimal for parallel γ=1.
- S4.3 identity.
- Median-rule factor (Gaussian, 2M groups): 0.7145 / 1.2857, vs the record's 0.7148.
- Split+IPW 1.0007; naive split 0.786.
- The S4.4 weight comparisons above.

**Checked only by reading:** P3/P4, the conjugate posterior, the S2.1′ projection-model algebra, the moment condition, S2.2, the S4.1 descent lemma, S1.1–S1.3.

**Not verified:**
- Analytic proofs of H monotonicity and κ concavity (numerical evidence only).
- The Monte Carlo and real-data tables in §7–8 (not rerun).
- Literature and citation claims.

**Read-only compliance:** I edited no files. Scripts ran from stdin with python -B (no .pyc). One timed-out run left only the harness's own task-output file in my temp area. I opened nothing named frozen_candidate_list and nothing under results_private or data_private.
```
