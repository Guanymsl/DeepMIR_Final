FAIL: 0 BLOCKER, 4 MAJOR, 8 MINOR (G1B_PREREG.md v2.2, sha256 12448443..., phase 1: text only)
All fixes are text, plus one line of suffix logic (M1). The 960 clips do not change. Own code and outputs: reviews/g1b_r8/ (sim.py, run*.py, *.out).

## MAJOR
**M1. A1 can be rejected by the data (interval of VR(0.6) excludes 1) while a P1 label is still read without suffix.** Sec. 6: "Suffix _A1FLAG if A1_ODE(0.6) is raised, or if the label is ADAPTER_ABOVE_SELECTION or ADAPTER_BELOW_SELECTION and L(zn_lin, zn_exp, zn_om4) is not the same label".
P1n gets the suffix in this situation, P1 does not, although Sec. 2 says that neither Q_r nor Qn_r is then "the share of a well-defined re-weighting". Simulated: rho .90, VR .90: 14.4 % of audits give a clean P1 ABOVE (read as METHOD) next to a P1n label that may not be read. rho .90, VR 1.15: 84.6 % clean SELECTION_CONSISTENT, 47.5 points of them with VR significantly above 1, and L_min would be quoted "under A1".
Fix (all P1 labels, all levels): "Suffix _A1FLAG if A1_ODE(0.6) is raised, or if the 95 % interval of VR(0.6) does not contain 1, or if the label is directional and L(zn_lin, zn_exp, zn_om4) is not the same label (also when a Qn_r is UNSTABLE)." Cost under A1: about 7 % of audits get the suffix.
**M2. The ABOVE and P1n readings omit or misstate the condition A1.** Sec. 7: "the adapter creates a larger share ... than a denoising-consistent re-weighting with each of the three computed weights, with and without the variance normalisation (reading METHOD, for these weights)" and "if the regeneration preserves the reward variance (A1; ...)".
Q_r and Qn_r are the re-weighting's share only under A1. An inexact network that loses the coupling (lower rho, VR = 1) gives ABOVE with no suffix; normalisation cannot see it (Sec. 9 item 3 says so, Sec. 7 does not). Preserved variance does not imply A1.
Fix, ABOVE: "if A1 holds, the adapter creates a larger share of its reward gain above t = 0.6 than a denoising-consistent re-weighting with each of the three computed weights and the prompt weighting of Section 2; a loss of coupling at unchanged variance (failure of A1) would give the same label and is not excluded by any check here (reading METHOD, for these weights, conditional on A1)."
Fix, P1n: replace the condition by "if A1 holds (of which only the variance is checked; the interval of VR(0.6) is quoted with it)".
**M3. The level statement lacks a condition and is too low for BELOW.** Sec. 6: "If the adapter's weight is one of the three and A1 holds, a false directional label needs a false rejection for that weight, so the nominal level is 2.5 % per direction."
It also needs the adapter's strength pattern over prompts to be that of the pooled ratio, and an accurate bootstrap sd. See item 4: clean false BELOW up to 12 % (P1) and 14 % (P1n) in worlds built to satisfy the two stated conditions. False clean ABOVE stayed at or below 1.0 % (P1), 3.0 % (P1n).
Fix: "If the adapter's weight is one of the three, its strength follows the prompt pattern of the pooled ratio (Section 2) and A1 holds, a false directional label needs a false rejection for that weight; the nominal level is then 2.5 % per direction, if the bootstrap sd is accurate. If regeneration fails by rare large jumps, the false BELOW rate is higher (3 to 14 % in constructed cases, P1n slightly more than P1); a BELOW label and REJECTED of R3_CHECK are quoted with this caveat."
**M4. Wrong direction of the joint level.** Sec. 7: "The three one-sided statements have level 97.5 % each and 92.5 % jointly at best". Bonferroni gives a lower limit: jointly AT LEAST 92.5 % if each has 97.5 %. The real reservation is that each has less than 97.5 %.
Fix: "If each of the three one-sided statements had its nominal level 97.5 %, they would hold jointly with at least 92.5 %; percentile intervals from 48 prompts have less than the nominal level."

## MINOR
1. Sec. 7 BELOW: "rejects the conjunction of R3." Sec. 6 says "together with A1". Fix: "rejects the conjunction (i)-(v) of R3 together with A1."
2. Sec. 6 Validity: "every label is UNTESTABLE" does not say if suffixes remain. Fix: add "without suffix". Say also that NO_TEST keeps the suffix if A1_ODE is raised (or that it never carries one).
3. Sec. 6 P2: "A comparison whose statistic is UNSTABLE gets the label NO_TEST." The bounds at t = 0.6 use two or three statistics. Fix: "A comparison is NO_TEST if any statistic it uses at that level is UNSTABLE."
4. Sec. 6 P2: "only if the branch sampler is not both biased in the mean and over-dispersed (beta > 0 and gamma > 1)". By Sec. 8 both hold slightly (beta up to 3.2e-4, gamma 1.012-1.015), so the condition literally fails. Fix: "not both materially biased ... and materially over-dispersed (the discretisation alone moves R2_tr by at most 0.0003 and R2_br by at most 0.010)".
5. Sec. 7 gives no reading for RESPECTED, BELOW, OPEN_CONFLICT or the secondary labels. Fix, add: "RESPECTED and OPEN: no conclusion about the assumptions. BELOW: rejects the conjunction listed with the bound. OPEN_CONFLICT: R2_lo and the branch statistics disagree; no reading. Secondary labels are reported without a reading of BASE or METHOD."
6. Sec. 7 P1n, "when P1 is not directional": a directional P1 label with suffix is not covered. Fix: "when P1 is not directional or carries the suffix".
7. Sec. 5 om4 bounds treat kappa as known. Prompt bootstrap of kappa^2: sd 0.0125, interval 0.869-0.918, i.e. L_direct_om 0.784-0.828; it is computed on 48 prompts while the share is from 100. Fix, add: "kappa^2 has a bootstrap interval of 0.869 to 0.918 over prompts, which the bounds ignore."
8. Sec. 6 and 7 cite Section 8 for "the bootstrap sd is too small" for exp; Section 8 does not say it outside the missing table. Fix, add to Sec. 8: "For the exp weight the bootstrap sd is about 15 % below the true sd." (mine: .0293 against .0343 for Q_r, .0226 against .0274 for Qn_r).

## Item 2
(a) Correct for lin: simulated sd at rho .9614 is .0215 (Q_r) and .0063 (Qn_r); formulas .0198 and .0055 plus pool noise. Under A1 the pooled VR is 1, so both estimate the same share. The gain is small for exp (.034 to .027), and exp must agree, so it limits P1n; worth one clause in Sec. 2.
(b) P1 suffix: incomplete (M1). P1n, R3_CHECK, secondary comparisons, per-weight flags: implementable, no conflicting rules except MINOR 2, 3. Precedence OPEN_CONFLICT / RESPECTED / BELOW / OPEN is complete and exclusive; a conflict can only come through R2_lo. BELOW without suffix does imply R3 REJECTED without suffix.
(c) kappa = .945496, kappa^2 = .893964 reproduced; the four om4 bounds agree to 6e-7. The Cauchy-Schwarz step is right and needs A1 (sd r' = sd r). Zero mean of the leave-one-out values: verified (7e-16); the clip at 5 never binds because |z| <= sqrt(3) for four values. No silent pool clip in the 48 prompts (this case is not defined in the text, but does not occur).
(d) Overclaims: M2 (ABOVE, P1n), M4 (L_min), MINOR 1. WEIGHT_DEPENDENT: fair (I get 10-15 % in affine worlds). Sec. 9: item 3 is right and is what Sec. 7 must repeat; VR known to +-.08: confirmed (sd .044).

## Item 3 (1000 audits, 500 resamples, reference fixed; MC error <= 1.6 points, 0.3 at 1 %). Percent, in brackets without suffix
| rho, VR | P1 ABOVE | BELOW | CONSISTENT | WEIGHT_DEP | P1n ABOVE | BELOW | CONSISTENT | WEIGHT_DEP |
|---|---|---|---|---|---|---|---|---|
| .9614, 1 | 1.0 (0) | 0.7 (0) | 88.5 (88.5) | 9.8 (9.8) | 0 (0) | 0 (0) | 91.3 (85.5) | 8.7 (7.9) |
| .9614, .90 | 37.2 (0) | 0 (0) | 23.2 (23.2) | 39.6 (39.6) | 0 (0) | 0 (0) | 88.4 (27.0) | 11.6 (3.5) |
| .9614, .85 | 74.8 (0) | 0 (0) | 2.2 (2.2) | 23.0 (23.0) | 0 (0) | 0 (0) | 88.3 (4.1) | 11.7 (0.2) |
| .90, 1 | 21.7 (16.6) | 0 (0) | 43.7 (43.7) | 34.6 (34.6) | 41.7 (40.0) | 0 (0) | 0 (0) | 58.3 (53.5) |
The reproduction rule works: no clean directional P1 label at VR .90 or .85. Power at a true share of .90 is low (17 % P1, 40 % P1n). With a reference drawn with se_G2, row 1 gives clean P1 0 / 0 and P1n 0.1 / 0.2.

## Item 4: yes, for BELOW (1000 audits each, reference = true share + N(0, se_G2); clean rates, ABOVE / BELOW)
- Exact 1-D flow, A1 exact, two separated reward modes, reference = lin share. Mode distance 6.1 (share .957): P1 1.0 / 2.9, P1n 1.2 / 4.5. Distance 6.6 (share .969): P1 0.3 / 3.4, P1n 1.0 / 5.8. Few mode flips occur; when they are few by chance, Q is high and its bootstrap sd small, for all three weights at once.
- Jump world, real pool rewards: copy = original with probability .9614, else a fresh draw of the prompt (law kept, m_t affine): P1 0.0 / 11.6, P1n 0.0 / 13.6. That a flow with exactly this kernel exists is not shown.
- Weight lin with prompt strengths (cv .5) ordered against the prompt shares (sd of shares .05): P1 0.0 / 3.0, P1n 0.0 / 9.7; same order: P1 0.5 / 0, P1n 3.0 / 0. With sd .03: 0.0 / 0.6 and 0.0 / 3.5; same order 0.1 / 0 and 2.0 / 0.
I found no case in which A1 holds and a clean ABOVE is much more frequent than 2.5 %.

## Not verified
Whether the real model has rare jumps or such strength patterns; Section 5 constants other than kappa and the om4 bounds; Section 8 discretisation numbers; the 0.02 bias of item 14; the cluster facts of the appendix; theory.tex; the script and the power table (phase 2).
