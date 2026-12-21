VERDICT: MAJOR ISSUES
[Author note added for publication: the reviewer was an independent Claude agent (Claude Opus 5.5), not Codex.]

Independent review of RB4_MINIMAX_CONTROL_VARIATE.md and code/rb4_check.py (separate agent, did not write it). The proposition, proof, the
three-case comparison and the block reformulation are correct for the stated model. But the model measures error against a fixed-scale θ, which
makes "b = 0 ⇔ Θ₀" wrong and the §4 diagnostic uninformative.

## Findings
**R1 [OK] Proof.** I re-derived it.
- E‖ĝ_λ−θ‖² = ‖β+λδ‖² + V₀ + 2λC + λ²V. The sup over the balls is (a+|λ|b)², attained at aligned vectors, provided β and δ vary independently of
  (V₀, C, V).
- Convexity: g = a+|λ|b is convex and ≥ 0, and x² is convex and nondecreasing on ℝ₊, so g² is convex; with V > 0, f is strictly convex.
  L28 wording is garbled; use 「非負凸函數經 ℝ₊ 上遞增的凸函數 x² 複合」.
- f(λ)−f(−λ) = 4λC, so λC ≤ 0 at the minimiser; C = 0 gives λ* = 0. The half-line solution, including the kink at 0, is correct.
- Worth adding: with known β, δ the MSE optimum is the biased-CV coefficient −(C+⟨β,δ⟩)/(V+‖δ‖²); RB4 is that with ⟨β,δ⟩ = sign(λ)ab, ‖δ‖ = b.
- **R2 [OK]** The three cases against λ = 1 are right (C = 0 falls under the second).

**R3 [OK, notes] Block version.** The bound a+Σ|λ_k|b_k, convexity, the p−n splitting (p_k·n_k = 0 at the optimum when b_k > 0) and the step
constant 4‖b‖²+4λ_max(H) are all right.
- Uniqueness needs H ≻ 0. Six groups per checkpoint give rank(Ĥ) ≤ 5, so Ĥ is singular for K = 6 blocks; regularise it or use fewer blocks.
- "A large b_k pushes λ_k to 0" needs a > 0 or another active block.
- The numerical check covers K = 1 only.

**R4 [MAJOR] Counting δ_q as bias against a fixed-scale θ breaks the reading.**
- L is not mean-zero, so it is not a control variate in the U1′ sense. On Θ₀, RB2 gives E L = (1−1/T)·tr J. With zero RM bias that is
  δ = (T−1)θ: L points exactly along θ.
- RB4 counts that as bias of size 29‖θ‖, so λ* ≈ 0, although S+λL = (1+λ(T−1))θ + noise has the right direction and differs only in step size.
  Step size is absorbed by the learning rate and by gradient-norm clipping at 1.0.
- (a) §2 「b = 0(Θ₀ / U1′)」 is wrong: b = 0 needs identical rows of J, which is where local credit is pure noise. (b) §1 L14 states the choice
  but not its consequence: anything that only rescales θ is penalised as bias. (c) Even the oracle −C/(V+‖δ‖²) is ≪ 1 on Θ₀ with no RM bias.
- Fix: use a scale-free criterion: min over c of E‖ĝ_λ − cθ‖²; the worst-case ascent ratio ⟨Eĝ,θ⟩/√E‖ĝ‖² (listed in §3 as future work but
  needed here); or δ = κ(θ+β) + δ_⊥ with only δ_⊥ and β bounded.
- Until then, RB4 must not be used to judge λ = 1. Rename it "minimax shrinkage of a biased auxiliary term"; "control variate" fits only
  mean-zero terms, such as U1′'s out-of-band products.

**R5 [MAJOR] §4.1 overclaims.** By R4, λ* ≪ 1 at b = ‖δ̂‖ is close to guaranteed whenever L has any mean aligned with quality, biased RM or not.
"λ = 1 too large, consistent with the fade removal" therefore cannot be told apart from a scale effect. §3 already says D1 cannot split δ, so
"conservative b = ‖δ̂‖" means "λ* ≈ 0 by construction". Say so, and drop the inference or re-pose it scale-free.

**R6 [MINOR] Missing assumptions and the same-RM issue.**
- Estimating C, V, V₀ from the RM-based S and L is legitimate: they are the actual second moments of the estimator used, and RM bias moves means,
  not the meaning of the variances. The sup over (β, δ) with fixed second moments is the standard known-variance, bounded-bias setup.
- But state: (i) β and δ are linked through J^b (on Θ₀, δ_b = (T−1)β), so λ* is minimax over a relaxed superset; (ii) the plug-in λ̂* from 6
  noisy groups is not minimax (report its uncertainty; cross-fit or shrink); (iii) b = ‖δ̂‖ from the same data voids the guarantee; (iv) the
  Euclidean LoRA norm is a choice; (v) the result is per checkpoint, while training holds λ fixed.
- §2's "checkable condition |C| > ab" holds only given external budgets (a, b).

**R7 [MINOR] Literature; R8 [OK] numerics.** Donoho 1994 and Armstrong–Kolesár fit. Closer precedents (from memory; verify): Schmeiser, Taaffe & Wang (2001)
"Biased control-variate estimation" (IIE Transactions); Emsermann & Simon (2002) quasi-control variates; Gorodetsky et al. (2020) approximate
control variates. "不宣稱首創" is appropriate. rb4_check.py soundly checks the closed form (20k cases, max excess
1.8e-15), the alignment and the K = 1 reduction; it does not test R4.

## Suggested rewording
- §2: 「b = 0 只在各 bin 對所有視窗耦合相同時成立(局部項純雜訊);在 Θ₀ 上 E L = (T−1)θ ≠ 0。」
- §1: 「MSE 以固定尺度的 θ 為目標，會把只改變步長的成分算成偏差;RB4 不能用來評估 λ = 1,需改用尺度不變準則。」

Not verified: D1 estimators (d1_analysis.py §3) and real Gram values; the block solver for K > 1; the citations' exact content.

## v2 re-check
V2 VERDICT: MINOR ISSUES

v2 fixes the two MAJOR findings (R4, R5) and R1–R3, R6 and R7.
- Re-derived and correct: the identity (S+λL)/(1+λκ) = S + t(L−κS) (using 1 − κt = 1/(1+λκ)); E L_⊥ = δ_⊥, C′ = C − κV₀,
  V′ = V − 2κC + κ²V₀; and RB4′ as RB4a applied to (S, L_⊥, t).
- The Θ₀ check is right. With C = 0, t* = κV₀/(V+κ²V₀) gives λ* = κV₀/V, i.e. inverse-variance weights on S and L/κ. Also worth stating: at λ = 1
  the weight on L/κ is κ/(1+κ) ≈ 0.97, and λ = 1 is optimal (with C = 0) iff V = κV₀.
- The "relaxation" wording is correct but can be sharpened. For fixed θ, the aligned worst case is reachable iff ‖θ‖ ≥ a: pick e with ⟨θ,e⟩ = −a,
  so that θ+β ⟂ e. The bound is strict only when ‖θ‖ < a.
- d1_analysis.scale_free_stats matches the formulas: U-statistic means, variances as E‖X‖² − ‖EX‖²_U, and a = 0 for the b = ‖δ̂_⊥‖ case.

Remaining problems:
1. [MINOR] Domain of t.
   - Only t with 1 − κt > 0 corresponds to a λ with 1+λκ > 0 (t < 1/κ for κ > 0; t > −1/|κ| for κ < 0).
   - If t* falls outside, the minimum over feasible λ lies on the boundary: λ → ±∞, which in normalised form is L/κ alone.
   - The note says only 「若 1 − κt* > 0」. The code returns NaN, which also makes the jackknife SE NaN. State the boundary case and report it as
     "local-only" rather than NaN.
2. [MINOR] §1 states as fact that "步長由學習率與梯度範數裁切(1.0)吸收" (step size is absorbed by the learning rate and gradient-norm clipping).
   This is an assumption. Clipping divides by the realised ‖ĝ‖, not by 1+λκ, and whether it was active was never checked. If it was inactive,
   A6's mean step at fixed learning rate is about (1+κ) times larger than A3's, which could by itself speed up RM over-optimisation, and the
   scale-free criterion ignores that.
   Move the claim to §5, and check the pre-clip gradient_norm in the train logs for each arm.
3. [MINOR] Estimating κ̂ = ⟨ÊL,ÊS⟩_U / ‖ÊS‖²_U.
   - With 6 groups the denominator can be ≈ 0 or negative. κ̂, δ̂_⊥²/‖ÊS‖² and λ̂* then blow up or flip sign.
   - A jackknife SE of a ratio at n = 6 is unreliable.
   - Report κ̂ only when ‖ÊS‖²_U is clearly positive, e.g. using the existing sign-flip test (with n = 6 the smallest achievable p is 1/32).
     Otherwise label κ "not identified at this checkpoint".
4. [MINOR] §7 "明顯小於 1" (clearly below 1) needs a number set in advance. For example: the jackknife upper bound of λ*(b=0) is < 1 at ≥ 2
   checkpoints, and κ̂ passes the gate in item 3.
5. [MINOR] results/rb4_check.json is written before the RB4′ block runs, so it does not record the RB4′ PASS. Move json.dump to the end.

Not verified: D1 outputs on real data, and the block solver for K > 1.
