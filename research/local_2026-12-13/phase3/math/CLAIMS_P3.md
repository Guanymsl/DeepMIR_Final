# Phase III claims to verify (draft by Claude, 2026-12-13 18:50)

These claims come from my derivations. The independent Monte Carlo has to confirm or refute
each one. Notation follows the pinned `vendor/credit_codex_worktree.py`:
- G samples per prompt, T = 30 bins, uniform mass q_t = 1/T;
- R_i = Σ_t q_t r_it;
- s = population std of the R_i (ddof 0), eps = 1e-4;
- global advantage a_i = (R_i − R̄)/(s + eps);
- A6 = `double_centered` credit with strength λ;
- weight w = clip(0.5 + c/(2L), 0, 1) with L = adv_clip = 5.

## K0 (identity, exact)
At fixed λ, with no clipping and eps ignored, the A6 combined credit is

  c_it = (1−λ) a_i + λ (r_it − r̄_t)/s,   where r̄_t = mean_i r_it.

Phase II proposition L1 already contains this identity, but it must be re-checked against the vendored code.

## K1 (gradient kernel decomposition, expectation)
Setup:
- h_it is the per-bin score contribution of sample i, so the first-order NFT/flow gradient of sample i is Σ_t c_it h_it.
- The full score of sample i is Σ_t h_it, with E[h_t] = 0.
- Γ_ut = Cov(r_u, h_t), a vector.
- s is replaced by a fixed σ, samples are i.i.d., and there is no clip.

Claim:

  E[(1/G) Σ_i Σ_t c_it h_it] = ((G−1)/G)(1/σ) Σ_t [ (1−λ) Σ_u q_u Γ_ut + λ Γ_tt ].

Consequences:
- λ = 0 gives the exact ∇E[R] direction, which uses every cross-time pair (u, t).
- λ = 1 keeps only the diagonal Γ_tt.
- Under locality (Γ_ut = 0 for u ≠ t) with uniform q, the expectation is (1 + λ(T−1)) times the λ = 0 expectation: a pure rescaling with no change of direction.
- The bias of A6 relative to ∇E[R] is λ Σ_t (Γ_tt − Σ_u q_u Γ_ut). It is the cross-time influence that local credit drops. Rewards alone cannot identify it; per-bin gradient covariances are needed.

Suggested numeric check: a linear-Gaussian policy.
- Shared parameters θ ∈ R^K through a basis B (T × K), mean m = Bθ, x = m + ξ with ξ ~ N(0, Σ_x) (AR(1) temporal covariance).
- h_t = B_tᵀ (Σ_x^{-1} ξ)_t is the bin-t share of the exact score Bᵀ Σ_x^{-1} ξ.
- Rewards r_t = f_t(x) + noise, with f_t local (a function of x_t only) or non-local (a function of x_{t−1}, x_t, x_{t+1}).
- Compare the MC mean gradient with the formula.

## K2 (one-step optimal λ: generalized Rayleigh quotient)
Write ĝ_λ = ĝ_G + λ ĝ_L, where:
- ĝ_G uses c = a_i (global only);
- ĝ_L uses c = (r_it − r̄_t)/σ − a_i.

For a target direction g* (true-quality gradient, unknown in practice), the best one-step SGD improvement maximizes

  ρ(λ) = (g*ᵀ μ_λ)² / E‖ĝ_λ‖².

Define:
- a = g*ᵀ E ĝ_G, b = g*ᵀ E ĝ_L;
- c = E‖ĝ_G‖², d = E⟨ĝ_G, ĝ_L⟩, e = E‖ĝ_L‖².

The stationary point is

  λ* = (b c − a d) / (a e − b d).

Using the proxy gradient for g* gives λ*_R. Using the true gradient gives λ*_Q. They differ when the RM bias projects differently onto the local and global channels. Check: the formula against a grid search, plus when the stationary point is a maximum.

## R1 (random group std, G ∈ {4, 8, 16, 32})
Assume R_i i.i.d. N(·, σ²) and population std s, so s² = σ² χ²_{G−1}/G.

(i) |a_i| ≤ √(G−1) exactly; this is 1.732 at G = 4.

(ii) Signal attenuation of the global term: E[a_i z_i] = E[s/σ] = √(2/G) Γ(G/2)/Γ((G−1)/2), with z standardized.

(iii) A local numerator independent of R (Gaussian; the part of r_it − R_i orthogonal to R) gets amplified by E[σ/s] = √(G/2) Γ((G−2)/2)/Γ((G−1)/2).

(iv) [CORRECTED 19:05] The identity E[σ/s]/E[s/σ] = G/(G−2) holds, but the effective λ inflation must include the fixed-scale centering factor (G−1)/G of the global term:

  κ_G = (G−1)/(G−2) — G = 4: 1.5, G = 8: 1.167, G = 16: 1.071, G = 32: 1.033.

  Superseded draft values (G/(G−2)):
  - G = 4: 2
  - G = 8: 1.333
  - G = 16: 1.143
  - G = 32: 1.067

So A6 at λ = 1 with G = 4 has the expected local/global balance of λ = 1.5 at a fixed scale (draft said 2).

(v) E[σ²/s²] = G/(G−3) (G = 4: 4, 8: 1.6, 16: 1.231, 32: 1.103), and E[σ⁴/s⁴] = G²/((G−3)(G−5)), which is infinite for G ≤ 5.

(vi) The independent local credit l/s is distributed as √(G/(G−1)) · t_{G−1}.
- At G = 4 that is t_3: its variance is finite, its kurtosis infinite.
- The global advantage stays bounded by √(G−1).

## C1 (clipping, Stein)
For jointly Gaussian (X, Y) with X ~ N(0, σ_X²),

  E[clip(X, −L, L) · Y] = P(|X| < L) · Cov(X, Y).

So with a fixed scale and Gaussian credit, clip mapping multiplies the expected gradient by κ_clip(λ) = 2Φ(L/σ_X(λ)) − 1, uniformly across directions.

Check:
- how far this departs under a random s (G = 4, t-tails);
- whether, under heavy-tailed reward noise (t_3 per bin), the attenuation becomes direction-dependent, i.e. the angle between the clipped and unclipped expected gradients.

## S1 (robust scales for the local term, G = 4, B = 8 prompts)
Compare these choices of ŝ:
- (a) group s;
- (b) pooled within-prompt std over B prompts (`batch_centered`);
- (c) lagged EMA of (b) with decay 0.9;
- (d) shrinkage √((1−α)s² + α ŝ_pool²) with α ∈ {0.25, 0.5};
- (e) floor max(s, f · ŝ_pool) with f ∈ {0.5, 0.75}.

Report:
- E[σ/ŝ] (λ inflation);
- Var and kurtosis of the local credit;
- the fraction of entries with |c| > L at λ = 1;
- the gradient SNR in the K1 model.

Prediction:
- (b) and (c) remove the inflation to within a few %, and the kurtosis becomes finite.
- With prompt-heterogeneous σ_b, (b) and (c) make the global advantage unbounded, so clipping increases.

## A1 (Adam amplifies localized components)
Model:
- One coordinate's gradient is g = m + σ_g ξ.
- The stationary Adam step mean is about lr · m / √(m² + σ_g² + v_drift); for small SNR it is ∝ lr · SNR.
- If temporal credit multiplies the SNR of a localized component, such as a tail-only RM bias, by k > 1 while leaving distributed components less amplified, the drift velocity along that component scales by about k until it saturates at lr.

Check: in the K1 shared-basis model with Adam,
- add a reward bias that touches only the last 5 bins;
- measure the displacement along the bias direction versus along the true-quality direction, as a function of λ;
- compare with SGD at a matched step size.
