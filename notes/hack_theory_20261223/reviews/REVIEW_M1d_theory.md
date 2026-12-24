# FAIL: 1 BLOCKER, 4 MAJOR, 9 MINOR (round 4: theory.tex rev 4, G1B_PREREG.md v2.0)
Corollary 4.13 is correct. The BLOCKER is how P1 uses it: the exact identity holds for the adapter's own weight, P1 tests `lin`. Checks: `m1_tests/check_d.py`, `check_e.py` (+`.out`). All five fixes are text or label logic; no change to the 960 clips.

## Part 1: round-3 items
B1, J1, MINOR 1-5 and the three verification points: resolved in the text; `by_floor` is in the script and JSON (uniform row identical at all floors, NFT lower ends fall towards 0). MINOR 6: one overfull box left (0.58 pt, lines 149-153), harmless.

## BLOCKER
**B1. P1 is not exact for a re-weighting at finite strength.** theory.tex l.1020: "for a re-weighting this comparison is exact at any strength"; prereg §6 ABOVE: "a larger share ... than any first-order re-weighting by the reward"; §7: "the one gate where the comparison is exact"; §1: "any method that only re-weights ... would show the same concentration". Cor 4.13 gives the share Cov(r',w)/Cov(r,w) for the weight w actually applied. It equals Q_r(lin) only if m_t is affine (4.13(iii)) or the strength is infinitesimal and w is linear in r. Even at first order, om4 has another share than lin.
*Counterexample with exact A1:* Gaussian latent, linear flow, r/sd = sqrt(1-b^2) z1 + b(z2^2-1)/sqrt2, regeneration correlations c1, c2, exact exp tilt with gain 0.607 (sd(r)=0.51, so eta*sd = 1.0-1.3). True shares above t:

| b, c1, c2 | lin | exp (= the adapter) | om4 | exp - lin |
|---|---|---|---|---|
| 0.2, .98, .5 | .951 | .937 | .952 | -.014 |
| 0.3, .99, .6 | .933 | .891 | .938 | -.042 |
| 0.4, .99, .8 | .934 | .884 | .939 | -.050 |
| -0.3, .99, .6 | .933 | .952 | .937 | +.018 |

General bound: |share_w - Q_lin| <= sqrt(1-Q^2) sqrt(1/corr(r,w)^2 - 1). For exp, Gaussian r and Q=.96 it is .10 / .24 / .31 at eta*sd = .5 / 1 / 1.19. It is 0 for lin; for om4 the gap was about .005 or less in these toys. The gap to exp can exceed the whole low share (.039).
*Effect on the label* (full design simulated, adapter = exact exp tilt): the lin rule says BELOW in 8 % / 26 % (b=.2 / .3) instead of 2.5 %, i.e. "contradicts the analysis" for a pure re-weighting; for b=-.3 it says ABOVE (= METHOD) in 6 %.
**Smallest fix.** ABOVE (BELOW) only if lin, exp AND om4 all give z < -1.96 (> 1.96); if at least one but not all reject in a direction: WEIGHT_DEPENDENT, no reading; none rejects: SELECTION_CONSISTENT. OMEGA_ROBUST then becomes the rule. Simulated with lin and exp only: false ABOVE <= 2.0 % in all five cases; false BELOW 1-2 %, but 4 % / 13 % for b=.2 / .3 (skewed exp ratio), so call the level approximate. Do not make exp alone primary: its z rule has 9-18 % total error. Replace "any" by "the three computed", and "exact" by "exact for the exp weight at matched strength, if the adapter is that tilt".

## MAJOR
**J1. R3 and the registered expectation are conditional on more than stated.** §2 R3, §6 "BELOW contradicts the analysis of the NFT weighting", theory.tex l.1021-1024. The Chebyshev argument is right, but needs all of: (i) first order; (ii) the deterministic density non-negative at every t, i.e. Q_r(t) non-increasing on (0,1) (for deterministic gates this is not automatic, unlike R_r^2; the three levels test it only partly); (iii) isotropic Gaussian background with s^2<=8, for a_t; (iv) trained adapter proportional to the initial descent direction; (v) the uniform reference uses the SAME selection function. NFT tilts by omega_G(r), so the reference is om4, not lin. *Fix:* list (i)-(v) in R3, name om4 as its reference, and write "BELOW rejects the conjunction (i)-(v)".

**J2. "so this is the matching definition" (§2) needs equal strength in every prompt.** The G2 fraction is sum gain_p Q_p / sum gain_p. The pooled Q weights by V_p (lin), or by the gains at one common eta (exp). An exact re-weighting with prompt-dependent eta_p gives another number: two prompts, Q_p=.90/1.00, equal V, gains 3:1: gate share .925, pooled Q .950. *Fix:* state "assumes one common strength for all prompts"; add as sensitivity the pooled share re-weighted by the G2 per-prompt gains (noisy, descriptive).

**J3. P2: bounds presented with too few assumptions, and too strong a word.** (a) §5 "First-order tilt bound without a distribution model" also needs gate additivity (it uses 1 - low), a uniform tilt linear in r, and A1. At t=.6 the direct gate gives R^2 >= .9499^2 = .902 without additivity. At finite strength it bounds R_w, not R_r. (b) "FALSIFIED if ...; this direction needs no assumption on the branch sampler": true for the sampler only; the bound itself comes from marginal 95 % intervals used as hard constraints, one Gaussian-linear model, first order, uniform tilt. *Fix:* list these; replace FALSIFIED by "REJECTED (conjunction)"; state that the 2 + 6 comparisons have no multiplicity control and no stated level.

**J4. P1 can hardly return the outcomes that would be informative; the pre-registration must say so.** Simulated (Gaussian r, 48x2 trunks, gate share .961): sd(Q_lin) = .054 / .046 / .029 / .015 at Q = .86 / .90 / .96 / .99. P(ABOVE) = .73 / .51 / .28 at Q = .80 / .86 / .90 (.48 / .32 / .15 with lin AND exp). P(BELOW) = .17 / .47 at Q = .98 / .99; since Q <= 1, the only outcome against R3 needs a true Q of about .99 or more. P(TIGHT) = .04 at Q=.96, at most .27 at any tested Q, so LOOSE is the expected result even if BASE is exactly true. TIGHT also allows |difference| up to .05, more than the whole low share .039, so §7 "is what re-weighting by the reward gives" is too strong.
*Fix:* add this table; §7 TIGHT -> "equal within 0.05"; say that LOOSE supports neither reading. More trunks per prompt is the only real cure (sd falls as 1/sqrt(J); ODE clips at t=.6 only would suffice for P1).

## MINOR
1. Prompt overlap (§9.2): independence is conservative only if the prompt-level covariance of Q and the G2 share is >= 0. Say so, or recompute high06 on the same 48 prompts with a joint bootstrap. Worst case: sd1 + sd2.
2. Cor 4.13 "(A1 for both models)": only the field of the noised p_0^w on [t,1] is needed. Say this; it also covers weights that vanish.
3. Cor 4.13 covers w >= 0. om4 is signed: it enters only at first order (w = 1 + eps*omega). Say so in §4.
4. Reading of (iv): the measured share bounds R_w (predictability of w(r)), not R_r. "the bound on the predictability curve" should name R_w.
5. (ii): Q_r = correlation and Q_r <= R_r use A1 through Var r(x_0') = Var r. Without A1 the lin ratio is a regression slope and can exceed 1; T3 then tests A1, not only the corollary. T3 also subtracts a plug-in square, bias -Var(Q).
6. A1_ODE compares means and variances only; A1 can fail in the coupling. If the flag is raised, METHOD/BASE should not be read.
7. §8: define beta relative to E Var(r | x_t), as the formula R2_tr = 1-(1+beta)(1-R^2) requires.
8. Excluding silent clips conditions the cells on the outcome; report the number excluded per level.
9. §7 "the first direct measurements": novelty claim, not supported in this file; delete or cite the search.

## Confirmed correct
- Thm 4.6(a) extends to any w >= 0 with 0 < E w < infinity: noised p_0^w = p_t h_w/E w; tower step; Cor 4.13 (i)-(iv); Prop 2.2(c) applies to m_t.
- corr(r, e^{eta r}) = (e-1)^{-1/2} = .763 for Gaussian r, eta*sd = 1. s^2 <= 8: derivative and minimum 8 at t = 2/3.
- §2 R1 and R2; a wrong label is possible only through B1, J1, J2, A1 or sampling error.
- Q = Qhat + (Qhat-1)/n: exact to O(1/n^2) for lin, same order for exp and om4 (by hand); simulated bias of lin and exp <= .011 (sd of exp .04-.10).
- R2_br = 1-gamma(1-R^2), R2_tr = 1-(1+beta)(1-R^2), R2_ex unbiased under exchangeability, R2_cov -1/n: simulated within .003.
- R2_tr is a lower bound in expectation for any branch sampler. BELOW logic: a false BELOW needs gamma > 1 and beta > 0 together.
- §5: all 8 fractions and intervals, the gain .6072979553, the sha256 and the 8 upper ends agree with the JSON files; .9603/.8862/.5423.
- Gate boundary (steps 0-19 adapter) matches regeneration from index 20. No circularity: no audit quantity uses adapter clips except the fixed constants.

## 未驗證
sd(r) = .51 is inferred from the best-of-32 gain (+1.06 / 2.07), not read from the pool (not found locally), so eta*sd = 1.2 is approximate. Skewness of M3 within prompts, hence the real size of the B1 gap (computable now from the existing pool). om4 in the full-design simulation. Sign of the covariance in MINOR 1. Analysis script and its tests (out of scope). Per-prompt G2 gains.
