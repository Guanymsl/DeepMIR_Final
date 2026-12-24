# REVIEW M1: independent referee report on `math/theory.tex`

**Verdict: FAIL.** 1 BLOCKER, 14 MAJOR, 14 MINOR. The core algebra is right (section C). The failures are one false
sentence in Thm 4.8 that §7 and the G1b plan rely on, missing assumptions, a gap between the idealised tilt and the
real algorithm, and several overclaims in §7.

Numbering follows `theory.aux` (2.1–6.1). Date 2026-12-24. Method: every proof re-derived by hand; the loss read against
`expr4_math_wt/temporal_nft/tnft/objective.py`, `expr4/algorithms/diffusion_nft.py`, `expr4/configs/expr4.yaml`; small
numeric checks in `reviews/m1_tests/check.py` (output `check.out`). `theory.tex` was not edited.

## A. Findings: BLOCKER and MAJOR

**1. BLOCKER. Thm 4.8, last sentence ("no controller acting only below t_c can obtain more than the fraction
sqrt(1-R_r^2) of the reward gain", tagged exact).** False outside the Gaussian–linear model. The inequality (14) is fine;
the *ratio* does not follow, because (14) is only an upper bound for the restricted gain and the unrestricted gain is not
sqrt(2K Var r) in general. Counterexample (run): p_0=N(0,1), r=tanh(2x), t_c=0.6. Claimed cap 0.860; true ratio of optimal
gains at equal K: 0.860 (K=1e-4), 0.892 (K=0.6), 0.926 (K=1), 0.988 (K=2). For any bounded reward both gains saturate.
Same defect in "with t_c=1 the bound reads sqrt(2K Var r)": the proxy variance is >= the variance, not equal to it.
*Fix:* "In the Gaussian–linear model, or in the limit K→0, the ratio of the best gains at equal K is sqrt(1-R_r^2(t_c))";
keep (14) alone as the general statement. The reading rule in `G1B_PREREG.md` §5 ("at most 50 % per sqrt(KL)") needs the
same restriction before that file is stamped.

**2. MAJOR. Thm 4.1, regularity.** With phi, v, u only C^1 with bounded derivatives, Psi is differentiable but the remainder is
o(|g|), not O(|g|^2). Counterexample: N=1, h=1, v(y)=y, u=1, phi=|x|^{1.5} near 0 gives Psi(g)-Psi(0)=|g|^{1.5}. The proof
sentence "the second derivative is bounded" and the additivity defect O(|g||g'|) are not available either.
*Fix:* assume C^2 with bounded first and second derivatives in the discrete part and for the additivity statement, or write o(|g|).

**3. MAJOR. Remarks 2.6 and 4.2, "(i) and (ii) hold for" DDPO/NFT.** Linearity in r holds only for a *fixed* M. Real M is
Adam's, a function of the reward gradients; gradients are also globally clipped, and advantages are divided by a per-group
standard deviation. So rewards do not superpose and the slope is not exactly independent of the reward scale. The reference/KL
force also makes c_ref change the *direction* (it competes with the reward force mode by mode), so "magnitude knobs move the
model along a ray" is not a theorem for c_ref, and for the others it is instantaneous only (theta geometry changes).
*Fix:* state (i),(ii) for one step at fixed M without the reference force; call the empirical ray (§7) an observation.

**4. MAJOR. Prop 3.3(c), hypotheses and range.** Three separate problems.
(a) Inconsistent hypothesis: (b) assumes v_old is the exact velocity of the law of its own samples, but v_ref plus a tilt
field with non-constant eta(t) is not self-consistent. Then E[e|x_t]≠0 and a term E[A|x_t](D_net-D_true) appears, so the first
displayed equation ("satisfies") is not generally true. The extra term is second order in 1/c, so (9) survives to first order.
(b) "First order in 1/c" is far from the actual runs: eta(0.6)·sigma_r = t/(c a_t) is about 5400 at the default c=1e-4 and 1.8
at c=0.3 (unit background). The runs (125–200 Adam steps) are not at the fixed point either.
(c) A=(r-rbar)/sigma_r is not what the code does: the group size is G=4 (`expr4.yaml`), and the mean and standard deviation
come from those 4 clips. The effective reward is E[A|r_i], a bounded, saturating function of r (|A|<=sqrt 3), not an affine one.
*Fix:* derive (c) as a first-order statement around v_ref, give the size of eta for the runs, add the G=4 caveat, and say
that the used object is the *direction* (8), not the fixed point.

**5. MAJOR. Thm 5.1 "Reading" and §7 "no gate or re-weighting can do better than the smallest local slope".**
(a) The theorem covers multiplying the *field* by w(t). Re-weighting the *training loss* with shared LoRA weights changes
u(x,t) itself, so the bound does not apply to it. (b) The measured numbers are bin averages; the infimum in (17) is over
pointwise slopes, so a finer gate may beat the smallest bin slope. For weak_s44 the smallest reliable bin is (.4,.6] (0.71), not (.6,.8] (0.75); the (.4,.6] slopes (0.65, 0.71, 0.89) are not given in the text. (c) kappa_r>0 a.e. is assumed and nowhere justified for the
real adapter. (d) It holds to first order only.
*Fix:* "among gates built from these four bins, to first order, for this trained adapter"; delete "or re-weighting" (both places).

**6. MAJOR. Prop 5.3, "iff ... R_r(t_c) close to 1", tagged exact, no proof.** R_r≈1 is necessary. Sufficiency needs
corr(r~,rbar)≈1, which is not shown (it holds under the hypothesis of 4.6(iv)). *Fix:* replace the condition by
"corr(r~,rbar)·R_r ≈ 1, which requires R_r≈1", or add the hypothesis of 4.6(iv).

**7. MAJOR. Prop 6.1, "equals gamma only for an exact tilt".** False. In case (iii) of Thm 2.4 with phi representable,
Cov_K(r,phi)=Cov(r,phi) and Cov_K(phi,phi)=Var(phi), so gamma_K=gamma however badly r is represented (checked numerically with
73 % of the norm of r outside T). *Fix:* "in general differs from gamma; equal for an exact tilt and for a natural gradient with phi in T".

**8. MAJOR. §7 definition of "Pre-reg." and its use.** "Frozen before the data existed" is untrue for the CPU analyses. C5/C6/P9
re-use existing clips (their files say so: "only existing features"). For P9 the training outcomes (R0 darkens, R3 does not)
were known; only the pool correlation was blind (`C6_PREREG.md` §2). For C1, RESULTS §1 says the rule was in the script before
the run but after seeing some report numbers. *Fix:* "before the statistic was computed", with a column "what was already known".
P9's frozen label is CONSISTENT; use that word, not "supported".

**9. MAJOR. §7 row H1 (reward gain and darkening; "pre-reg., Supported 3/3").** H1 covers darkening only (`GPU_SPEC.md` l.179). Its
frozen scope note says it excludes only "equal contribution per step" and may *not* count as evidence for this theory. The
concentration of *reward* at high noise was not predicted; the frozen table said the opposite (27–45 % at t<=0.6).
*Fix:* split the row: darkening = H1, met, not evidence for the theory; reward = post-hoc observation contradicting the table.

**10. MAJOR. §7 row "slope does not depend on training strength" (33 arms, -732, r=-0.98).** The arms were selected by "CI of the
M3 gain > 0". RESULTS §2 also has 12 NFT arms without gain, 9 of them at -900 to -1190 Hz with no M3 gain, and the collapsed
formal seed (+0.47, -1080 Hz) is far off the line. RESULTS §12 gives -495 to -925 along one run. The ray holds only until
collapse. *Fix:* state the selection rule and the excluded arms in the row.

**11. MAJOR. §7 row on Cor 2.5.** (a) Exc=1-1/A, so A=2.1 gives 52 %, not 44 %; the lower end A=1.0 uses the -460 (best-of-32)
base while the upper end uses -430 (with -430 the range is 1.11–2.09, Exc 10–52 %). (b) The collapsed seed is left out. (c) Remark 2.6 says the
corollary is not guaranteed for NFT, so this row is a description, not a test. (d) 430/0.24^2=7465, not 7400.
*Fix:* one base slope, corrected range, "descriptive".

**12. MAJOR. §7 failed-table row, "the theorem is not contradicted, the auxiliary assumption about which modes carry M3 is".** The data
reject a conjunction: Gaussian latent, linear reward, single mode, adapter = tilt or NFT profile, first order. Nothing singles
out the mode assumption, and the variance implied by one mode changes with the gate width inside each checkpoint. The
centroid half of the failure (predicted 10–18 %, observed 4–7 %) is not quantified. *Fix:* "at least one of ... is wrong; the data do not say which", plus the centroid numbers.

**13. MAJOR. §7 R² bounds, one checkpoint shown.** R_r² belongs to the *base* model, so all checkpoints must give the same curve.
Under "uniform tilt" they do not: at t=0.6 ctl_s42 [0.887,0.943] and weak_s43 [0.773,0.861] are disjoint; at t=0.4 [0.963,0.987] and
[0.928,0.960] are disjoint. So uniform tilt + Gaussian–linear is already inconsistent across checkpoints (as far as the marginal gate
intervals can be read as hard constraints). Under NFT weighting (background 1) the three overlap only in a narrow band
([0.66,0.71] at 0.6, [0.34,0.39] at 0.8), while the text quotes the wide control interval. *Fix:* report all three checkpoints,
the inconsistency and the intersection.

**14. MAJOR. §7 "direct, model-free measurement of the attribution measure".** Only to first order. Additivity was tested for one split
(low06/high06), never for the bins; the shares in (.4,.6] and (.6,.8] are differences of separately run gates. For weak_s43 M3 the additivity
defect (0.12) exceeds the low06 share (0.10), and its dose curve is non-monotone (x0.75 gives more than full). The
(.4,.8] band was never run. The low08 gate had *higher* FAD at matched gain (+0.41, +0.71, +0.68) and this is not mentioned beside
the "0.61–0.76 of the darkening" sentence. *Fix:* "first-order estimate assuming additivity"; add the FAD and "never run" caveats.

**15. MAJOR. §7 last paragraph.** (a) "then Thm 4.8 limits every low-noise method" contradicts Remark 4.9: for deterministic completion
K is infinite and (14) is empty, and the deployed sampler is an ODE; it is also a statement per sqrt(KL) only. (b) "property
of the reward or of the algorithm" is not a dichotomy; the P-B band is a mixture of the two. (c) "The predictions and decision rule are frozen" is not
true yet: `G1B_PREREG.md` is headed draft v1, not stamped, not approved. *Fix:* "limits stochastic, KL-controlled low-noise methods, at small K"; "will be frozen".

## B. Findings: MINOR

16. 2.1: slope (4) needs Var_eta(r)>0; "unique maximiser" (setting) needs eta>0. "E_eta phi^2<∞" is enough.
17. 2.3: m is not identified by base data where q puts reward outside the base range; Exc then depends on the extrapolation. NFT exceeds best-of-32, so this happens.
18. 2.4, 2.5: written for one prompt, but LoRA weights are shared across prompts. Use prompt-averaged within-prompt covariances. rank <= m is vacuous for LoRA.
19. 2.5: the comparison with b is at p_theta=p_0 only; say so. A=1/rho^2 iff every element of T orthogonal to phi is uncorrelated with r.
20. 3.3(a),(b): not mentioned: the 1e-5 clamp on d and the optional frame mask. "Relative fluctuation O(n^{-1/2}) of d" does not by itself bound the error of the small covariance term.
21. 3.4: "exact minimiser" holds with d± frozen at Delta=0 only. Missing factors in "direction followed": the density of training noise levels (uniform grid here, hence harmless; say it) and the lag v_theta≠v_old (old decay <= 0.2 over 200 rounds, small; but not for the LAG arms).
22. 4.3 assumes r bounded, while the text applies it to linear r; add "or Gaussian–linear, by Thm 4.10(b)". 4.6 and 4.5 need Var(r)>0; 4.6(iv) cites the Gaussian–linear case under "r bounded".
23. 4.4: "normalise h by Z" and then dividing by Z is double. Name the noising SDE: dx=-x/(1-t)dt+sqrt(2t/(1-t))dW. Only its reversal samples p(x_0|x_tc); other SDEs with the right marginals do not (matters for G1b). The assumption that the tilted fields satisfy A2 should be in the statement.
24. 4.4 "Reading": under an ODE the reward is fully determined by x_tc; "not yet decided" is true only for posterior completion.
25. 4.10: require lambda_k>0 and a^TΣa>0; (e) uniqueness needs the whole curve and is a badly conditioned deconvolution; (g) combines an isotropic background with a non-isotropic spectrum (declare it an approximation).
26. 5.1: state 0<B<∫chi; "∫(...)>=0 pointwise in the integrand" is garbled; "iff the per-mode slope co-varies with the mode variance" should be "iff the pi-weighted slope, as a function of lambda, is not constant"; b_k/a_k undefined for a_k=0.
27. 5.2: if beta[1]<0 (true for the centroid) the interval endpoints swap.
28. Theorem numbers quoted in `G1B_PREREG.md` (4.6, 4.4, 4.7(e)) and in the comments of `g2_attribution.py` are stale; now 4.8, 4.6, 4.10(e).
29. §7 C5 row: add that the shuffled arms hardly moved in embedding space and that the projection onto g-hat largely restates the M3 gain (RESULTS §3, points 1 and 4).

## C. Re-derived and found correct (subject to the findings cited)

- 2.1 (16); 2.2; 2.3 (17); 2.4 including (iii) with pseudo-inverse (3, 18); 2.5 both bounds and equality cases (19). 2.6: its bilinearity claim holds at fixed M only (3).
- 3.1 (i)–(iii); 3.2 both forms and the first-order form; 3.3(a) agrees with the code line by line; 3.3(b); (9), a_t, ratio 6.97; 3.4 curvature and Delta*.
- 4.1 signs and formulas, discrete and continuous (2); 4.2 signs and constants (3); 4.3 both forms of kappa, both integrals, the PDE check; no circularity with 4.4(a).
- 4.4 (a)–(c) and H+L; 4.5; 4.6 (i)–(iv); 4.7; 4.8 inequality (14) and Gaussian attainment (1); 4.9 correct as written.
- 4.10 (a)–(g); numerically: closed form of phi_k for 9 (lambda,t_c) pairs, the ln 2 offset, the threshold s²=8.
- 5.1 mediant bound and Neyman–Pearson part (5, 26); 5.2 (27); 5.3 the two fractions (6); 6.1 first-order gain 1-rho², sqrt(1-rho²), Gaussian invariance (7); 6.2 correct and important, keep.
- Tags: [exact] must go from the last sentence of 4.8 and from the "iff" in 5.3; 4.1 should add "known" (standard sensitivity analysis); the others are right.
- §7 numbers that match RESULTS / JSON: C5 0.59/0.76/0.24; C1 signs and MIXED; P9 +0.04, +6 [-33,+39]; C6 NOT_SUPPORTED, ~12 %; 33 arms, -732, -0.98; -430, -460; additivity 1.01–1.04 and 1.005–1.12; bin shares; local slopes 1.06–1.19, 0.60–0.75; band 0.61–0.76, 20–32 %; control R² bounds under both weightings; reference 0.31/0.06. No null is called "falsified"; the failed table is reported as failed; the gate reading is labelled post hoc.

## D. Novelty labels

- 2.1 is correctly disclaimed. 3.2 is known (Doob transform). 4.1 is textbook. 4.4(c)-post and 4.6(ii) are the law of total (co)variance; `LIT_CHECK.md` asks to call this an application, not a theorem.
- Closest to new: 4.3 (13) for the ODE sampler, 4.6(iii)–(iv) with 4.7, 4.10(b),(e). `LIT_CHECK.md` does not cover 2.4/2.5 (natural-gradient/NTK style) or 4.7: 未驗證.
- "This is the improvement step of [zheng]" was checked against the abstract only: 未驗證; soften or read the paper.
- Listed in LIT_CHECK but missing from the bibliography: 2604.17415, 2609.13425, 2512.21829, 2508.04324, 2309.17400, the critical-window papers, Robertson 1966, Gao et al. 2210.10760. The value-function discussion of Adjoint Matching should be cited beside 4.8.

## E. What a top-venue theory section still lacks

1. A bridge from the tilt to the trained adapter. Every sharp result (4.3–4.10) is about a tilt; no result shows that LoRA + Adam + G=4 advantages realises one, not even with an error bound. A measured cosine between v_theta-v_ref and -Cov(x_0,r|x_t)/t per noise level would close most of the gap.
2. Validity of A1 (finite 50-step Euler, learned v) and A2 (bounded Jacobian of v down to t=0 fails for data near a manifold). Give an error term or a measured self-consistency check. CFG is off in training (guidance 1.0), which helps; say so.
3. A second-order term: the changes are 1–2 standard deviations, and the theory is first order. Bound the additivity defect.
4. Uncertainty for bin-level slopes (joint bootstrap), otherwise the frontier in §7 is anecdotal.
5. One successful quantitative prediction made in advance. The only one so far (gate table) failed; G1b must be stamped before it can fill this role.

## F. Not verified (未驗證)

- Novelty beyond `LIT_CHECK.md` (no network); content of the cited papers.
- Raw per-clip data behind §7 (only RESULTS.md, the pre-registration files and `g2_attribution.json` were read); cluster time stamps.
- The linear programme in `g2_attribution.py` was read, not re-run or re-implemented.
- That the runs behind §7 used the default `expr4.yaml` values other than c_ref (G=4, uniform grid, guidance 1.0); check the run configs. The size of finding 4(c) was not simulated.
- `verify_math.py` belongs to the numerical agent and was not read.
