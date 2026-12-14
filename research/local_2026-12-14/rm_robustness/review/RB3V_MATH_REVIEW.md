VERDICT: MINOR ISSUES

Independent review of RB3V_CORRELATED_MINIMAX.md (Prop. RB3-V (a)–(e), C1–C5, §3–§5), code/minimax_corr.py, minimax_signfree.py,
reward_cov.py and the JSON results. Reviewer: an independent Claude agent (Claude Opus 5.5). I did not write the note or the code.
**The proposition is correct.** Every number I checked in the tables and in §4 matches the JSON results.
The 4 MINOR findings are about the meaning of one reported number and two interpretive sentences. No result changes.

## What I re-derived (correct)
- (a) ∇²R = 2ddᵀ + 2V/n. (b) The KKT signs are right, and the clip fixed point is equivalent to KKT when S is fixed at S* and V_kk > 0.
  KKT is necessary (linear constraints) and sufficient (convexity). (c) ω° and R* = S²(1+nq) = A²/(1+nq) are right.
- (d) Both directions hold. ⇒ uses S* > 0. ⇐ uses ω*_k > 0 ⇒ d_k ≥ c_k + V_kk ω*_k/(nS*) > c_k, which needs V_kk > 0.
  S* > 0 (and B > 0 in (e)) holds automatically when V ≻ 0 and A > 0: S* = 0 forces ω_k(Vω)_k ≤ 0 for every k, so ωᵀVω ≤ 0,
  so ω = 0, so A = 0. The note could state this instead of assuming it.
- (e) Off the box the worst-case |bias| is Σ|1−ω_k|M_k + Σ|ω_k|β_k, so R̃ is right. A − ωᵀd is the worst case only on the box,
  where it is ≥ 0; the note restricts it correctly (L28). ∂φ_k(0) = [−M−β, −d] and ∂φ_k(1) = [−d, M+β] are right.
  ∂(g²) = 2g∂g holds, a separable sum has a Cartesian-product subdifferential, and the interior coordinates are smooth.
  Expanding 0 ∈ ∂R̃ gives nBd_k ≤ (Vω)_k ≤ nB(M_k+β_k) at ω_k = 0 and −nB(M_k+β_k) ≤ (Vω)_k ≤ nBd_k at ω_k = 1.
  R̃ is convex on ℝ^T, so this is exactly "box KKT + the two new conditions"; "necessary and sufficient" and the diagonal case are right.
- C3 recomputed: ω₂ = 0, 0.497512, 0. C4 (Sherman–Morrison) holds to ≤ 1e−14 over 200 random (T, ρ), including negative ρ.
- C5 recomputed exactly: box (0.5, 0), R = 0.5, slack −0.45. The exact sign-free optimum is (0.94776, −0.89552); on the piece
  0 < x < 1, y < 0 it has a closed form, R̃ = 13/134 = 0.097015, which matches SLSQP.
- "ρ_tail ≥ 1.5 ⇒ tail = 0" goes beyond the grid point 1.5 but holds. With tail weights 0, raising β_tail changes neither S nor the
  body gradient and only loosens the tail KKT inequality, so the optimum stays optimal. (The note does not give this argument.)

## Data and code checks
- §3 table: all 13 rows match reward_cov_d1x*.json (SEs and per-second correlations too); condition number 4.96e4 / 5.57e4.
- §4 table: all 18 cells match. I re-solved 243 configs × 5 V variants × 2 V estimates with an exact box-QP solver (bounded-variable
  least squares, BVLS). It agrees with their L-BFGS-B to ≤ 1.8e−8 in w_tail and relative risk. C2 (KKT ≤ 4.7e−9) is confirmed.
- "12/81 vs 2" is confirmed (2 is diag_real; E4diag gives 1/81). n = 4, sd_scale = 2 and M ratio = 0.5 each have 9 configs, confirmed.
  In the minimum config (0.17) only the last second has weight 1.
- Knife edge: covariance of the last second with the body sum is −0.325 ± 0.564 (44 groups) and +0.127 ± 0.561 (38), confirmed.
  The kept weight 0.629 = −Σ_b V_{29,b}/V_{29,29}. With d_tail = 0 the tail weights do not affect S, so this is a pure variance hedge,
  as described. With the 38-group V all tail weights are 0, confirmed.
- Certificate code: the box formula for B is valid (ω is in the box); the active sets, signs and fail tolerance match (e).
  I also solved the sign-free problem exactly as a BVLS with x = y + u − l. This lifted bias bounds Σφ from above and is tight at the
  optimum. The sign-free optimum gains nothing over the box optimum in all 243 × 5 × 2 cases (the note claims 243 × 3 × 2).
  "All pass" is independently confirmed.

## Findings
- **F1 [MINOR] "Minimum relative slack 0.16–0.20" (L13, L131; minimax_signfree.py L22/L45) is not a per-constraint margin.**
  The code divides the minimum slack by max_k|cap_k| over all coordinates. For diagonal V each active constraint has ≥ 100% slack,
  yet the code reports 0.204 = (1+0.02)/(2·(1+1.5)): the body cap over the largest tail cap (M ratio 2, ρ_tail 1.5, ρ_body 0.02).
  So the numbers cannot be compared across V versions and do not measure distance to failure.
  Per-coordinate minimum slack_k/cap_k: full V 0.237 (44 groups) / 0.197 (38); diagonal 1.00; tail–body −0.1: 0.80. The binding
  coordinates for full V are the zero-weight tail windows. Fix: report the per-coordinate measure. The pass verdict is unaffected.
- **F2 [MINOR] L46: "a window positively correlated with included ones has a negative off-diagonal entry in V⁻¹" is false in general.**
  The sign of a precision entry follows the partial correlation, not the marginal one; the rule holds only for T = 2.
  In the real V, 147/395 (44 groups) and 159/422 (38) positively correlated pairs have positive V⁻¹ entries. "Lowers the gain in q"
  also depends on the signs of d_j. Fix: say "positive partial correlation".
- **F3 [MINOR] L81 (C4): "positive common noise drops windows whose margin is below c·Σd" uses the wrong threshold.**
  c·Σd is where the unconstrained direction changes sign, not the box exclusion threshold. From (d) with equal variances, the box
  excludes k ⇔ d_k ≤ τ = ρΣ_jω*_j/(nS*). "Lowest margins go first" is right, but in 1310 of 2000 random equicorrelated instances
  the box exclusion set ≠ {d_k < cΣd}. Fix: state τ.
- **F4 [MINOR] The mechanism wording in L19 and L125 is wrong, although the attribution is right.** The estimator is a sum: including a
  window never averages noise away, and with d_tail > 0 a tail window lowers the worst-case bias by d_k (not 「帶進更多偏差」).
  The real mechanism is coherent variance: marginal cost V_kk + 2Σ_j V_kj ω_j versus nS·d_k. My ablations support the tail–tail
  attribution: tail–tail correlation only gives min 0.265 (12/81 below 0.99); body–body only gives 0.91 (2/81); the positive tail–body
  correlation accounts for 0.28 → 0.17 (HYP_0 → full V). Fix: cite this, or the HYP_0 row.
- **S1 [style]** L119 gives only the median body weight. The minimum is 0.82 (full V, ρ_tail = 0.7), 0.92 (ρ_tail = 1.5) and 0.65
  (HYP −0.1), so "the 0/1 conclusion is unchanged" (L134) is exact only for the tail. L135 is still fine: R0-body (body 1, tail 0) is
  within 0.01% of the optimal risk in all 81 configs with ρ_tail = 1.5, for both V estimates.
- **S2 [style]** (d) is endogenous: c_k depends on ω*_{−k}, so it cannot be applied before solving. L8 「也會被排除」 should be
  "is excluded if d_k ≤ c_k". C3 omits M = (1, 1) and β₁ = 0.
- **S3 [style]** L31 calls the within-prompt total covariance the "correct" V. That holds only if the n samples behind θ̂ share a prompt
  (group-relative centering); sampling across prompts adds between-prompt variance. State this. By L31's logic, L145 ("cannot
  separate the RM error") does not limit RB3-V's variance term.
- **S4 [style]** minimax_corr.py L33–35 computes "relative KKT" = viol/(max|nSd| + max|Vω|) through a tol·1e−6 round trip. It is correct
  but obscure, and a global maximum in the denominator could hide a small coordinate's violation; harmless given the exact-solver agreement.

## Overclaiming
The labels (V = total reward covariance, REAL; β/M and M scale assumed; analytic model, not training) are used consistently and repeated
in L104 and L145. Apart from F4 and S1, no sentence claims more than the evidence. L18, L122 and L131 should keep the qualifier
"for the estimated total-reward V (one checkpoint, 2 estimates) and the assumed β/M grid".

Ran (python 3, numpy 2.2.6, scipy 1.16.1); scripts in the reviewer's local scratch folder [path redacted for publication]:
- t_theory.py: (c) on 300 interior instances; (b) and (d) on 3000 random instances, 0 mismatches; C3, C4, C5.
- t_grid.py: exact BVLS grid, certificate with both slack measures, exact sign-free optimum.
- t_extra.py: correlation-block ablations, R0-body excess risk, precision-sign count.
The note, code and results were not modified.

## Author response (Claude, 2026-12-14)
- All four MINOR findings and the style items S1–S3 are fixed in RB3V_CORRELATED_MINIMAX.md v1.1:
  - F1: minimax_signfree.py now reports the per-constraint margin slack_k/cap_k. Rerun: full V 0.237 / 0.197, diagonal 1.00, HYP −0.1 0.80. R0-body excess risk at ρ_tail = 1.5 is ≤ 1.04e−4.
  - F2: the V⁻¹ sign now follows partial correlation; your 147/395 count is cited.
  - F3: the box threshold is now τ = σ²ρΣω*/(nS*); c·Σd is described only as the sign change of the unconstrained direction.
  - F4: the mechanism is now coherent variance (V_kk + 2Σ_j V_kj ω_j versus nS·d_k), with your ablations cited as yours.
- Also added: S* > 0 under V ≻ 0, A > 0, and the extension beyond ρ_tail = 1.5, both credited to you.
- S4 (obscure relative-KKT expression) is left as is; your exact-solver agreement covers it.
