# ESTIMATORS: clip-level group advantage at G = 4 (DiffusionNFT / DDPO)

Scope: maths and Monte Carlo. Real-data numbers are quoted from `REAL_DATA_ESTIMATORS.md` / `real_results.json`
(label **old-RM, 30-s**). Closed-form constants come from `closed_forms_G4.json` (`python estimators.py`);
MC checks are the fixed-seed tests in `test_estimators.py` (24 tests, all pass).

Tags: **[PROVEN]** full derivation here under the stated model · **[STANDARD]** known result + citation ·
**[MC-VERIFIED]** fixed-seed MC test (test name given) · **[REAL-DATA]** computed on the exported logs ·
**[HYPOTHESIS]** plausible, not shown · **[NEGATIVE]** a claim that does *not* hold / was not found.
Nothing below is called optimal or UMVUE: no such proof is given.

---

## 0. Summary

1. Today's estimator (both NFT and DDPO, B = 1): `a = (R - mean R) / (popSD(R) + 1e-4)`, clamp ±5. The clamp
   **never binds at G = 4** because |a| ≤ √3 [PROVEN]; the logged maximum is 1.73166 [REAL-DATA].
2. At G = 4 every mean-centred estimator (a, b, c, d1, d2, d3, e, e0) gives each sample the **same sign**, and
   a, b, c, d1, d3, e, e0 differ only by a **per-group positive scale** [PROVEN]. Sign accuracy can differ only
   between the mean family and the median/rank family.
3. Dividing by the group SD is a random per-group re-weighting: σ/s0 has CV 0.756 at G = 4 (Gaussian)
   [PROVEN]. It costs gradient SNR: ρ²(a, Z*) = (E s0/σ)² ≤ 3/4 = ρ²(b, Z*) for every noise law with
   homoscedastic prompts (Jensen) [PROVEN]; Gaussian 2/π = 0.637 vs 0.75.
4. Per-group SD pays off only if prompts are strongly heteroscedastic: against the standardised oracle,
   (a) beats a pooled SD iff H = (Eσ_p)²/Eσ_p² < (4/3)(E s0/σ)², i.e. 8/(3π) = 0.849 ⇔ prior d0 < 5 exactly
   (Gaussian) [PROVEN]. Real old-RM data: d0 ≈ 16, H ≈ 0.966 [REAL-DATA] → far on the pooled side.
5. LOO with the mean baseline is exactly (4/3)·(mean-centred) [PROVEN]; it is gradient-unbiased, the plain
   mean gives (G−1)/G = 3/4 of the gradient [STANDARD]. Fully-LOO SD scaling is direction-unbiased per prompt
   but has **infinite variance** at G = 4 (√(4/3)·t₂ law; clip 5 binds 4.94 %) [PROVEN, MC-VERIFIED].
6. Under AdamW a constant advantage rescale is (almost) a no-op on the step size; what changes is the balance
   with the advantage-independent loss terms (NFT: adv_clip acts as the proximal strength; DDPO: KL β)
   [PROVEN]. Fair comparisons must match RMS(Â) (or rescale adv_clip / reference_coefficient / KL β).

---

## 1. What the code does today (read-only, file:line)

TemporalDiffusionNFT, single-group path (B = 1; all G = 4 runs):

| step | location | content |
|---|---|---|
| clip reward | `tnft/credit.py:53-55` (mass `credit.py:7-11`, `credit.py:222-224`; call `scripts/train.py:660`) | R_i = Σ_k q_k r_ik, q = frame-fraction mass of each 1-s bin |
| global advantage | `tnft/credit.py:56-59` | `std = R.std(unbiased=False)`; `denom = std + 1e-4`; `ag = (R - R.mean()) / denom` (comment line 57: "Official population-normalized group advantage + epsilon") |
| NFT weight | `tnft/credit.py:60`, `:62-63` (standard ⇒ local = 0), `:121-126` | w = clamp(0.5 + a/(2·adv_clip), 0, 1) |
| NFT loss | `tnft/objective.py:24-36` | policy = (adv_clip/β)·avg(w·lp + (1−w)·ln) + reference_coefficient·‖v−v_ref‖² |
| DDPO advantage | `tnft/ddpo.py:85` | `adv = global_advantage.clamp(-adv_clip, adv_clip)` (same `credit_weights` stats, `scripts/train.py:664-667, 681`) |
| DDPO loss | `tnft/ddpo.py:50-56, 121, 141-145, 155`; defaults `ddpo.py:27` | PPO surrogate −adv·ρ (clip 1e-4), + 0.04·KL, /(n·T), 2 passes, grad-clip |
| optimiser | `scripts/train.py:421`; NFT step `:699-710` | `AdamW(lr, weight_decay)` (torch defaults β = (0.9, 0.999), ε = 1e-8); `clip_grad_norm_(…, 1.0)` |
| B > 1 rounds (R2 rubric runs, G = 32 = 8×4) | `scripts/train.py:201-251` | per-prompt centring, divided by popSD of all B·G rewards + 1e-4 (`batch_std='raw'`) |
| config | `configs/standard_nft.json` | group_size 4, adv_clip 5, lr 1e-5, wd 0.01, max_grad_norm 1, nft_beta 1, reference_coefficient 1e-4 |

- No per-prompt or running statistics enter the B = 1 path. A lagged running pooled-SD class
  (`RunningRewardStd`, `credit.py:427-466`, variance kinds `credit.py:412-424`) and `batch_credit_weights`
  (`credit.py:494-577`) exist but are **not used** by training: `scripts/train.py:17` imports only
  `credit_weights, frame_map, frame_mass`. [REAL-DATA: code read]
- Reconstruction on the logs: the formula above (fed with the exported clip means) reproduces the logged
  `global_advantage` with max |error| 8.0e-6 over every row except two R0-body runs; ddof = 1 would give
  0.232, ε = 0 would give 0.0226. B = 8 rows match the batch formula to 4.9e-7. [REAL-DATA, see
  REAL_DATA_ESTIMATORS.md §1]

## 2. Model and notation

Prompt p, G i.i.d. rollouts: r_pi = μ_p + σ_p z_pi, z i.i.d. with mean 0, variance 1, law F (fitted to real data
in REAL_DATA_ESTIMATORS.md). σ_p² ~ π (parametric choice: scaled-inverse-χ²(d0, s0²)); μ_p arbitrary.
e_i = r_i − r̄; s0² = Σe_i²/G (code's SD); s1² = Σe_i²/(G−1). Oracles: **A\*** = r_i − μ_p = σ_p z_i (the
task's oracle, raw reward scale) and **Z\*** = z_i (the standardised target that SD normalisation aims at).
Heterogeneity index H = (E σ_p)² / E σ_p² ∈ (0, 1], H = 1 iff homoscedastic.
For gradients: x_i ~ π_θ(·|p), S_i = ∇_θ log π_θ(x_i), E S_i = 0, ∇J_p = E[r S].

Estimators (all implemented in `estimators.py`): (a) current; (b) e_i; (c) e_i/(s1+ε); (d1) r_i − r̄₋ᵢ;
(d2) (r_i − r̄₋ᵢ)/s₋ᵢ (fully LOO, s₋ᵢ = ddof-1 SD of the other three); (d3) (r_i − r̄₋ᵢ)/s1; (e) e_i / s̃,
s̃² = (d0·s̄² + 3·s1²)/(d0+3) (§7); (e0) e_i / s̄ (pooled/running SD); (f1) r_i − median; (f2)
(r_i − median)/s0; (f3) r_i − median of the other three; (g) centred ranks / √((G²−1)/12).

## 3. Structural results at G = 4

**P1 Location equivariance.** Every estimator (a)–(g) is unchanged by r → r + c within a group, so μ_p and
the between-prompt variance τ² play no role [PROVEN]. Only a batch-raw SD across prompts
(`train.py:231`, B > 1) would depend on τ².

**P2 Exact proportionality.** With ε = 0: (c) = √(3/4)·(a); (d1) = (4/3)·(b) because r_i − r̄₋ᵢ =
(G/(G−1))(r_i − r̄); (d3) = (4/3)·(c); (a) = (b)/s0; (e) = (b)/s̃; (e0) = (b)/s̄ [PROVEN;
MC-VERIFIED `test_identities_and_signs`]. Within a group they all assign the *same relative weights*; they differ
only in the per-group scale c_p ∈ {1, 1/s0, 1/s̃, 1/s̄, constants}. (d2) is the only mean-family member that
re-weights samples inside a group.

**P3 Signs.** (a)(b)(c)(d1)(d2)(d3)(e)(e0) all have sign(r_i − r̄); (f1)(f2)(f3)(g) all have
sign(r_i − median) (G = 4, no ties: r_i is above the middle of the other three iff it is in the top two of four)
[PROVEN; MC-VERIFIED `test_identities_and_signs`]. Hence sign accuracy can differ only between these two
families. Real data: the two signs disagree on 8.95 % of samples [REAL-DATA], an upper bound on any sign-accuracy
difference. Gaussian sign accuracy of the mean family = ½ + arcsin(√((G−1)/G))/π = 5/6 (Sheppard's formula on
corr(e_i, ε_i) = √(3/4)) [PROVEN; MC-VERIFIED `test_sign_accuracy_sheppard_and_raw_mse`].

**P4 Boundedness; the clip at 5 never binds.** For any non-constant group, max_i |e_i|/s0 ≤ √(G−1)
(Samuelson/Laguerre inequality; equality for one outlier and G−1 equal values) [STANDARD: Samuelson 1968].
G = 4: |a| ≤ √3 = 1.732 (ddof 1: ≤ 1.5). The clamp ±5 can change a value only for G ≥ 27
[PROVEN; MC-VERIFIED `test_samuelson_bound_and_no_clipping`]. NFT weights therefore stay in
[0.5 − √3/10, 0.5 + √3/10] = [0.327, 0.673]. Real logs: max |a| = 1.73166, 0 values reach 5 [REAL-DATA].
(For the B = 8 batch path the bound is √(B(G−1)) = 4.90, noted at `credit.py:511-514`.)

**P5 Law of the current advantage.** If (z_1..z_4) is spherically symmetric (i.i.d. Gaussian is the i.i.d.
case), a_i ~ Uniform(−√3, √3) [PROVEN]: a = √G·e/‖e‖ is uniform on the sphere of radius √G in the 3-dim
subspace ⟂ 1; a_i = ⟨a, δ_i⟩ = √G·‖Pδ_i‖·cos θ = √3·cos θ, and cos θ is uniform on [−1, 1] by Archimedes'
hat-box theorem. Equivalently a_i²/3 ~ Beta(½, 1), the internally studentised residual law [STANDARD: Cook &
Weisberg 1982, §2.2]. E a⁴ = 9/5. MC: KS p > 0.01, also for a spherical multivariate-t; i.i.d. exponential noise
breaks it (KS p < 1e-6, E a⁴ = 1.842) [MC-VERIFIED `test_uniform_law_*`]. Real data: E a⁴ = 1.8029 (a recomputed with ε = 0; the
logged a gives 1.7997), KS D = 0.021 against the uniform using the first sample of each group (0.0117 pooling all four
samples; rejected at this n; mild left skew, E a³ = −0.054) [REAL-DATA].

**P6 Heavy tails of 1/s and their interaction with the clip.**
- Gaussian: G·s0²/σ² ~ χ²₃, so E[s0^{-k}] < ∞ iff k < G − 1 = 3. σE[1/s0] = 1.596, σ²E[1/s0²] = 4,
  E[1/s0³] = ∞; G = 4 is the smallest G for which 1/s has finite variance (G = 3: E[1/s²] = ∞) [PROVEN;
  MC-VERIFIED `test_inverse_sd_moments`]. The multiplier σ/s0 that (a) applies to group p has CV 0.756.
- For (a) this does **not** create heavy-tailed advantages (P4: the numerator scales with s0); it creates a
  random per-group *weight*. Under (a) every group's advantage vector has ‖a‖² = G·s0²/(s0+ε)² ≈ 4
  regardless of how informative the group is.
- When numerator and scale are decoupled the tail appears: (d2) = √(4/3)·T, T ~ t₂ under Gaussian noise
  (externally studentised residual) [STANDARD: Cook & Weisberg 1982]; Var = ∞; P(|d2| > 5) = 1 − x/√(x²+2) at
  x = 5√(3/4), = 0.0494 [PROVEN; MC-VERIFIED `test_loo_loosd_t2_tail_and_clip_rate`]. So for (d2) the clip
  at 5 is active ≈ 4.9 % of the time (real groups: see REAL_DATA_ESTIMATORS.md §5) and is what keeps its
  variance finite.
- ε = 1e-4 matters only when s0 ≲ 1e-3. Real minimum s0 = 0.0071 (median 0.276); ε changes a by at most
  0.0226 [REAL-DATA].

## 4. Bias and variance relative to the oracle

Raw-scale MSE is not a fair criterion because the estimators live on different scales (d1 = 4/3·b has the
larger raw MSE, σ²/3 vs σ²/4, but the identical direction [PROVEN; MC-VERIFIED
`test_sign_accuracy_sheppard_and_raw_mse`]). The scale-free criterion used throughout is

  ρ²(Â, O) = E[Â O]² / (E[Â²] E[O²]),  1 − ρ² = min_c E(cÂ − O)²/E O²,  c_fair = E[ÂO]/E[Â²].

**Why ρ² is the gradient SNR (stated model).** Suppose S_i = β_p A*_i + ξ_i with ξ independent of all rewards
of the group (weak-signal / joint-Gaussian projection of the score on the reward). Then for any reward-only
estimator E[ĝ] = (E[ÂA*]/E[A*²])·∇J_p and Var(ĝ) ≈ E[Â²]·Σ_ξ/G, so SNR ∝ ρ²(Â, A*); 1/ρ² is the gradient-noise
inflation at a matched expected step [PROVEN under this model; HYPOTHESIS that it transfers quantitatively to
ACE-Step LoRA training].

General results (i.i.d. noise with finite variance, ε = 0):

| quantity | value | tag |
|---|---|---|
| ρ²(b or d1 or e0, A\*) | (G−1)/G = 0.75, for every heterogeneity | [PROVEN; MC `test_heteroscedastic_rho2_formulas`] |
| ρ²(b, Z\*) | (G−1)/G · H | [PROVEN; MC same test] |
| ρ²(a or c or d3, Z\*) | κ_F² with κ_F = E[s0]/σ (shape only, independent of σ_p) | [PROVEN] |
| ρ²(a, A\*) | κ_F² · H | [PROVEN; MC same test] |
| Jensen bound | κ_F² ≤ E[s0²]/σ² = (G−1)/G, equality iff s0 is constant | [PROVEN; MC `test_jensen_*` for Gaussian, t₅, uniform, exponential] |
| oracle-σ estimator e/σ_p | ρ²(·, Z\*) = 0.75, ρ²(·, A\*) = 0.75·H | [PROVEN] |

Proof of the key step: Σ_i e_i ε_i = Σ_i e_i(e_i + ε̄) = Σ e_i² = G s0², so E[a_i z_i] = E[s0]/σ_p by
exchangeability; E[a²] = 1 (ε = 0). For (b): E[e_i ε_i] = (G−1)σ²/G, E[e_i²] = (G−1)σ²/G.

**Decision rule.** Against A\*, (b)/(e0) ≥ (a) always. Against Z\*, (a) beats a pooled SD iff
H < κ_F²·G/(G−1). Gaussian: κ_F² = 2/π, threshold 8/(3π) = 0.849; for a scaled-inverse-χ²(d0) prior
H(d0) = ((d0−2)/2)·(Γ((d0−1)/2)/Γ(d0/2))², and H(5) = (3/2)·16/(9π) = 8/(3π) exactly, so **(a) wins iff
d0 < 5** [PROVEN; the numerical root `decision_boundary_d0 = 5.000` is checked in `test_sign_accuracy_sheppard_and_raw_mse`;
MC-VERIFIED by `eb_margin_check.py` → `eb_margin_check.json` (Gaussian, 400,000 groups, known pooled variance): ESS gain of the
pooled SD over (a) vs Z\* = −7.3 % at d0 = 4, −0.1 % at d0 = 5, +8.5 % at d0 = 8].

Gaussian, homoscedastic table (closed forms; MC column = scenario S4 of the semi-synthetic run,
400,000 groups):

| estimator | bias of Â − A\* given z_i | raw MSE / σ² (vs A\*) | ρ² vs Z\* (closed form) | ρ² MC (S4) | sign acc |
|---|---|---|---|---|---|
| (b) mean-centred | −ε_i/G (shrinks by 3/4) | 1/G = 0.25 | 0.75 | 0.751 | 5/6 |
| (d1) LOO | 0 (conditionally unbiased) | 1/(G−1) = 0.333 | 0.75 | 0.751 | 5/6 |
| (a) current | vs Z\*: raw MSE 2 − 2κ = 0.404 | — | 2/π = 0.637 | 0.637 | 5/6 |
| (c) GRPO ddof 1 | = √(3/4)·(a) | — | 2/π | 0.637 | 5/6 |
| (d2) LOO/LOO-SD | — | ∞ unclipped | 0 unclipped (Var = ∞) | 0.557 (clipped at 5) | 5/6 |
| (f1) median | — | MC | — | 0.706 | 0.813 (MC) |
| (g) rank | — | — | 3(G−1)/(π(G+1)) = 9/(5π) = 0.573 (Stein's lemma) | 0.574 | 0.813 (MC) |

Rank derivation: rank_i − (G+1)/2 = Σ_{j≠i}(1[ε_i>ε_j] − ½); E[(Φ(Z) − ½)Z] = E φ(Z) = 1/(2√π) [PROVEN; MC
`test_rho2_closed_forms_gaussian`]. Median: under Gaussian noise median − ε̄ is ancillary, hence independent of
ε̄ (Basu), so Cov(median, ε_i) = σ²/G and E[(ε_i − median)ε_i] = (G−1)σ²/G, the same signal as (b) but with
larger E[(ε − median)²] [PROVEN for the covariance; the variance of the median of 4 is taken from MC].

## 5. Expected policy-gradient bias of each baseline

ĝ = (1/G)Σ_i Â_i S_i, expectations per prompt, ε = 0, no clipping.

| estimator | E ĝ | tag |
|---|---|---|
| (d1) LOO | ∇J_p exactly (baseline r̄₋ᵢ independent of x_i ⇒ E[r̄₋ᵢ S_i] = 0) | [STANDARD: Williams 1992; Kool, van Hoof & Welling 2019; MC `test_pg_bias_mean_and_loo_any_reward`] |
| (b) mean with self-inclusion | ((G−1)/G)·∇J_p = 0.75 ∇J_p, any reward law (since b = (3/4)·d1) | [PROVEN; MC same test, 3 reward functions] |
| (f3) LOO-median | ∇J_p exactly (same independence argument) | [PROVEN] |
| (d2) fully LOO | E[1/s₋ᵢ]·∇J_p for any continuous noise law with E[1/s₋ᵢ] < ∞ (independence; fails at ε = 0 for discrete rewards with possible ties); Gaussian σE[1/s₋ᵢ] = √π = 1.772; direction unbiased per prompt, prompt weight ∝ 1/σ_p, but Var = ∞ at G = 4 | [PROVEN under the stated condition; the MC test averages an infinite-variance estimator, so it is weak evidence] |
| (a)/(c)/(d3) | joint-Gaussian (r, S): E ĝ_a = (E s0/σ_r²)·∇J_p = 0.798·∇J_p/σ_p for (a); (c) = √(3/4)·(a) gives 0.691·∇J_p/σ_p, (d3) = (4/3)·(c) gives 0.921·∇J_p/σ_p ⇒ objective Σ_p J_p/σ_p (std-normalisation difficulty weighting) | [PROVEN under joint Gaussianity; MC `test_pg_bias_current_joint_gaussian`; cf. Liu et al. 2025 "Understanding R1-Zero-like training" (Dr. GRPO) for the std-normalisation bias] |
| (a) outside joint Gaussianity | no constant factor: measured ratio to the Gaussian prediction 1.150 (r = eˣ + noise), 0.978 (x + x²/2), 1.037 (x + x³/3) | [NEGATIVE; MC `test_pg_bias_current_not_constant_outside_joint_gaussian`] |
| (e) EB | per-prompt weight ∝ 1/s̃ (between 1 and 1/σ_p; semi-synthetic weight exponent ≈ −0.2) | [MC-VERIFIED, REAL_DATA_ESTIMATORS.md §4] |
| (f1) median with self-inclusion | ∇J_p − E[median·S_i]: not a constant multiple in general | [PROVEN that the extra term is non-zero in general; size not derived] |
| (g) rank (scaled by 1/c, c = √((G²−1)/12)) | ((G−1)/c)·∇_θ P(r(x) > r(x′)) = 2.683·∇_θ E_{x~π_θ}[F_old(r(x))] at G = 4 (x′ ~ π_old held fixed): the gradient of the win-rate against the current policy — a different objective | [PROVEN; constant corrected after the independent check, its MC: 0.75675 vs formula 0.75694 for r = x] |

So: LOO and mean differ by the constant (G−1)/G = 3/4, which is a pure step-size factor (§6). Under joint Gaussianity the
SD-normalised estimators follow Σ J_p/σ_p instead of Σ J_p; outside it they are not even aligned with ∇J_p within a single
prompt (independent check: 6.2° off in a 2-D toy, and the scalar ratio varies with θ and with the reward scale), and in every
case they add noise through s0 [NEGATIVE for a general objective statement]. The rank estimator follows a quantile objective.

## 6. Effective learning-rate rescaling and fair comparison

**6.1 SGD.** Â → κÂ is identical to lr → κ·lr. The expected-step-matched factor against the oracle is c_fair
(tabulated per estimator in REAL_DATA_ESTIMATORS.md §4) [PROVEN].

**6.2 AdamW (torch defaults, `train.py:421`).** m_t = β1 m + (1−β1)g, v_t = β2 v + (1−β2)g²,
Δθ = −η[m̂/(√v̂ + ε) + λθ] with bias correction m̂ = m/(1−β1ᵗ), v̂ = v/(1−β2ᵗ).
- Constant scale c for all steps: m̂ → c m̂, √v̂ → c √v̂, so Δθ(cg; ε) = Δθ(g; ε/c). Exactly invariant when
  ε = 0; per coordinate the relative change is (ε − ε/c)/(√v̂ + ε/c) [PROVEN; MC
  `test_adam_constant_scale_invariance_and_eps_regime`: < 1 % for c ∈ {0.75, 4/3, 10}, 1.7 % for c = 0.1 at
  per-coordinate RMS 1e-5].
- Real ε regime: per-coordinate RMS gradient ≈ gradient_norm/√N, N = 5,505,024 LoRA parameters (preflight
  `result.json`). Median 4.45e-6 = 445·ε overall; DDPO 2.06e-7 = 21·ε [REAL-DATA, STABILITY.md §5]. So for
  NFT a constant rescale changes steps by ≈ 0.2 %; for DDPO by up to ≈ 5 %, more for small-gradient coordinates.
- Time-varying scale c_t (e.g. 1/s0 per group): not normalised away; with β2 = 0.999 the denominator averages
  ~1000 steps and the numerator ~10, so step t is weighted ≈ c_t/RMS(c) [HYPOTHESIS-level approximation;
  MC `test_adam_time_varying_scale_is_a_reweighting` shows it is not invariant]. Under Adam the difference
  between (a) and (b) is therefore a re-allocation of the same step budget across groups, not a change of
  overall step size.
- Step bound |Δθ_j| ≲ η(1−β1)/√(1−β2) ≈ 3.16η per coordinate whatever the gradient size; first step = η·sign(g)
  [STANDARD: Kingma & Ba 2015, §2.1]. Gradient-norm clipping therefore does not cap the parameter step under Adam
  [PROVEN for the bound; consistent with the A5/A7 divergence despite ≈ 50 % clipped updates, STABILITY.md §2].

**6.3 What Adam does not normalise: the balance with advantage-independent terms.**
NFT, unclamped region (always, by P4): w·lp + (1−w)·ln = ½(lp+ln) + (a/(2·adv_clip))(lp−ln), so
policy = (adv_clip/(2β))(lp + ln) + (a/(2β))(lp − ln) [PROVEN; MC `test_nft_identity_and_onpolicy_gradient`].
At v_θ = v_old (xp = xn = x̂, dp = dn = d, both detached) ∂(lp+ln)/∂v = 0 and the gradient is
−2t·a·(x̂ − x0)/d, **independent of adv_clip and β** [PROVEN; same test]. Away from v_old the first term is a
proximal pull 2·adv_clip·β·t²(v − v_old)/d (dp ≈ dn). Hence in NFT **adv_clip is the proximal strength**, and
scaling the advantage by κ is equivalent to dividing adv_clip and reference_coefficient by κ.
DDPO: loss = −adv·ρ (PPO, `ddpo.py:54`) + 0.04·KL (`ddpo.py:141-142`); scaling adv by κ ≡ dividing ddpo_kl_beta
by κ. The PPO ratio clip (1e-4) is in ratio space and unaffected.

**Fair-comparison rule [PROVEN given ε ≪ √v̂].** An estimator Â' = κ·Â is a pure direction change iff
adv_clip' = κ·adv_clip, reference_coefficient' = κ·reference_coefficient (NFT), ddpo_kl_beta' = κ·ddpo_kl_beta
(DDPO) and lr is unchanged. Equivalently, keep all hyper-parameters and **normalise the new estimator to the
current RMS**: RMS(a) = 1 − O(ε/s0) on every group. Per-estimator factors:

| change | constant factor κ | fair action |
|---|---|---|
| ddof 0 → ddof 1 (c vs a) | √(3/4) = 0.866 | multiply by 1/0.866, or scale adv_clip, ref coef, KL β by 0.866 |
| mean → LOO (d1 vs b) | 4/3 | multiply by 3/4 |
| (a) → pooled SD (e0) with ddof-0 pooled variance | ≈ 1 (RMS 1.04 on real sequences) | none needed |
| (a) → EB (e) on the current scale | ≈ 1 (RMS 0.97–1.01 on real sequences) | none needed |
| (a) → raw (b) | 1/RMS(b) ≈ 3.08 on real groups | not recommended (RM-scale dependent) |

(Real RMS values: REAL_DATA_ESTIMATORS.md §5.) Equal-lr comparisons of estimators with different RMS are
therefore not fair even under Adam, because the proximal / reference / KL balance moves.

## 7. Empirical-Bayes shrinkage of the SD (estimator e)

Model [PROVEN under it]: s1²|σ_p² ~ σ_p²·χ²_d/d with d = G − 1 = 3 (Gaussian within-group noise) and
σ_p² ~ Scaled-Inv-χ²(d0, s0²) (conjugate). Then σ_p² | s1² ~ Scaled-Inv-χ²(d0 + d, s̃²) with

  s̃² = (d0·s0² + d·s1²)/(d0 + d),  weight on the group's own variance w = d/(d0 + d) = 3/(d0 + 3).

This is the moderated variance of Smyth (2004) [STANDARD: Smyth 2004, limma]; s0² and d0 are fitted from all
groups by the limma moment estimator (trigamma inversion) on log s1² (`estimators.limma_fit`, recovers d0 = 8 within
15 % in `test_limma_and_mom_recover_prior`). The kurtosis-corrected method-of-moments alternative uses
E s1⁴ = E σ⁴(1 + 2/(G−1) + γ₂/G) (`estimators.mom_fit`).
Limits: d0 = 0 → (c); d0 = ∞ → pooled (e0) [MC `test_eb_limits`]. Practical (running) form on the code's
scale, all quantities ddof 0:

  Â_i = e_i / sqrt((d0·v̄ + 3·s0²)/(d0 + 3)),  v̄ = lagged EMA of the batch_centered variance
  (`RunningRewardStd(kind="batch_centered", lagged=True)` semantics, `credit.py:412-466`).

**Bound [PROVEN; MC `test_eb_bound_sqrt_d0_plus_3`]:** s̃0² ≥ 3s0²/(d0+3) and |e_i| ≤ √3·s0 give
|Â_i| ≤ √(d0 + 3). With d0 ≤ 22 the clip at 5 can never bind; the NFT weight stays inside (0, 1).
Real fit: d0 ≈ 16.4 ⇒ w ≈ 0.154, bound 4.41 [REAL-DATA].
Not claimed: plugging the posterior scale into e_i/s̃ is not the posterior mean of Z\*, and no optimality is
claimed.

## 8. Monte Carlo verification index (`python -m pytest test_estimators.py`: 24 passed)

How it was run: the default Python 3.11 here (numpy 2.2.6, scipy 1.16.1) has no pytest, so the pure-Python pytest
packages were copied locally (no download) from an existing Anaconda install into a scratch folder and put on PYTHONPATH:
`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=<scratch>/pyshim python -m pytest -q test_estimators.py -p no:cacheprovider`
→ 24 passed (≈ 8 s). Without pytest, `python test_estimators.py` runs the same tests with its built-in runner.

| test | what it checks |
|---|---|
| test_reconstruct_logged_rows, test_reconstruct_batch_round_formula | 4 real G = 2..8 rows and a B = 8 row reproduced < 1e-5; ddof 1 does not reproduce |
| test_identities_and_signs, test_eb_limits, test_rank_ties | P2, P3, trimmed mean = median at G = 4, EB limits, ties |
| test_samuelson_bound_and_no_clipping | P4 incl. Cauchy noise and near-zero spreads |
| test_uniform_law_g4_gaussian, test_uniform_law_spherical_but_not_iid_nongaussian | P5 |
| test_inverse_sd_moments, test_loo_loosd_t2_tail_and_clip_rate | P6 |
| test_rho2_closed_forms_gaussian, test_jensen_*, test_heteroscedastic_rho2_formulas, test_sign_accuracy_sheppard_and_raw_mse | §4 |
| test_pg_bias_* (4 tests) | §5 incl. the negative result |
| test_limma_and_mom_recover_prior, test_t_shape_inversion, test_eb_bound_sqrt_d0_plus_3 | §7, shape fit |
| test_adam_*, test_nft_identity_and_onpolicy_gradient | §6 |
| `eb_margin_check.py` (script, not a test; output `eb_margin_check.json`) | decision boundary d0 = 5 by MC; robustness of EB with d0 frozen at 16 for true d0 from 2.5 to ∞ |

Two a-priori tolerances were loosened after the first run and the change is recorded in the test comments
(exponential-noise E a⁴ margin 0.1 → KS + 0.02; Adam c = 0.1 tolerance 1 % → 3 %). No other tolerance was tuned.

## 9. Negative results and what is not proven

- [NEGATIVE] No universal constant-factor gradient result for SD-normalised advantages outside joint Gaussianity
  (§5).
- [NEGATIVE] Rank (g), LOO-SD (d2) and median-centred-with-SD (f2) are below (a) in ρ² on Gaussian-like noise;
  the robust centres (f1, f3) do not beat the mean when the noise is near-Gaussian (they do beat (a) because they
  avoid the 1/s0 noise, not because of robustness).
- [HYPOTHESIS] ρ² (gradient SNR under the weak-signal score model) is a proxy; the mapping from a ρ² gain to a
  reward or quality gain in ACE-Step training is not established here.
- [HYPOTHESIS] The Adam "step ≈ c_t/RMS(c)" re-weighting is an approximation, not a theorem.
- [HYPOTHESIS] Results are for 30-s clips; for 10-s clips the within-prompt reward noise (fewer seconds averaged)
  and its shape may differ, which moves H and κ_F.
- Not claimed anywhere: optimality, UMVUE, minimax.

## References

Cook, R. D. & Weisberg, S. (1982). *Residuals and Influence in Regression*. Chapman & Hall.
Kingma, D. P. & Ba, J. (2015). Adam: A method for stochastic optimization. ICLR.
Kool, W., van Hoof, H. & Welling, M. (2019). Buy 4 REINFORCE samples, get a baseline for free! ICLR DeepRLStructPred workshop.
Liu, Z. et al. (2025). Understanding R1-Zero-like training: a critical perspective (Dr. GRPO). arXiv:2503.20783.
Samuelson, P. A. (1968). How deviant can you be? JASA 63, 1522-1525.
Shao, Z. et al. (2024). DeepSeekMath (GRPO). arXiv:2402.03300.
Smyth, G. K. (2004). Linear models and empirical Bayes methods for assessing differential expression in microarray experiments. SAGMB 3(1).
Williams, R. J. (1992). Simple statistical gradient-following algorithms for connectionist reinforcement learning. Machine Learning 8.
