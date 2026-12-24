# FAIL: 0 BLOCKER, 3 MAJOR, 8 MINOR (round 5: G1B_PREREG.md v2.1, file time 20:06:55 incl. the corrected time-value appendix)
All fixes are text or label logic; the 960 clips do not change. Checks: `m1_tests/check_f.py` (+ `.out`).

## MAJOR
**J1. The A1 band [0.80, 1.25] lets a variance contraction produce a false ADAPTER_ABOVE_SELECTION without a flag.** §6 flags, §7 "ABOVE (reading METHOD)".
Q_r(lin) = rho_r sqrt(VR). If regeneration only shrinks the reward spread (a failure of A1), Q falls while rho_r does not. Simulated: J = 4, three weights, Gaussian r, true rho_r(0.6) = .961 = adapter share:

| true VR | Q_r(lin) | P(ABOVE) | P(A1 flag from VR) |
|---|---|---|---|
| .95 | .937 | .13 | 0 |
| .90 | .912 | .46 | 0 |
| .85 | .886 | .82 | 0 |
| .80 | .860 | .96 | .04 |

*Smallest fix:* for each decision weight also compute z'_w with Q_r(0.6;w)/sqrt(VR(0.6)) (bootstrap sd of that ratio). If an ABOVE or BELOW label is not reproduced by the three z'_w, add the suffix _A1FLAG. Keep the band as a second trigger. Requiring z' for lin alone already reduced the false ABOVE rate to <= .03 in all four rows. Do the same per level for the secondary labels.

**J2. The om4 lower bounds have a missing factor.** §5 "For a first-order tilt by om4 the two lower bounds apply to the R^2 of the om4 reward instead"; used in §6 P2 ("and with ... the om4 reward alone"). The share is that of the gain in r: Cov(r',om)/Cov(r,om) <= R_om/corr(r,om). So R^2_om >= corr(r,om4)^2 (share)^2, not (share)^2. On the 48-prompt pool corr(r,om4) = .9455 (leave-one-out values, pooled), square .8940.
Correct om4 bounds: L_low .8585 / .7922 / .4848, L_direct .8067 (now .9603 / .8862 / .5423, .9024). Without the fix a correct model can be labelled BELOW. *Fix:* use these values for the om4 reward, or drop its bound labels.

**J3. Two false statements about the Gaussian-linear model.** (a) §2 R2: "in the Gaussian-linear model the two are equal" (rho_r^2 and R^2_r). With mode weights pi_k and correlations c_k, rho_r = sum pi_k c_k and R^2_r = sum pi_k c_k^2, so rho_r^2 <= R^2_r by Jensen, with equality only if all c_k are equal (one mode). (b) §5 U_tilt: "Gaussian with a linear reward (one mode)". `g2_attribution.py` optimises over arbitrary mixtures of modes. *Fix:* (a) "equal for a single mode"; (b) delete "(one mode)", write "any mixture of modes". No number or rule changes.

## MINOR
1. P2 precedence: RESPECTED (through R2_lo) and BELOW (through R2_tr and R2_br) can both be true at t = 0.6. State: if both, OPEN with the tag CONFLICT.
2. Undefined cases: R3_CHECK if om4 is UNSTABLE or A1_ODE(0.6) is raised (write NO_TEST / same suffix); NO_TEST for the secondary labels; whether T3_VIOLATED blocks BELOW, which uses R2_br.
3. Q_NOT_MONOTONE fires for any decision weight, but premise (ii) of R3 concerns om4 only. Report it per weight; link only om4 to R3.
4. §1 prior steering: the statement is right, but a velocity network starts from N(0, I) at t = 1, so it can only approach this sampler; it is reachable for t < 1 as a limit. Add "limiting".
5. §7 "which is the part of the concentration that reading BASE accounts for": add "under A1, for these weights"; "would account for". Three 97.5 % statements hold jointly at 92.5 % at least, less with the stated percentile under-coverage.
6. §5 "a Gaussian reward would need 0.96" compares a population value with a 32-clip pool value. With pools of 32 a Gaussian reward gives eta* = 1.66, i.e. 1.05. State that skewness and ESS use the sd with ddof 1 and that .34 is the pooled ESS (the mean over prompts is .43).
7. The flags for D and TVR rest on 96 cells; an interval entirely outside the band needs a very large deviation. Say that a missing A1_SDE flag is weak evidence.
8. POWER_TABLE_PLACEHOLDER must be replaced before the stamp and `g1b_power.py` stamped too. Say there that the world has VR = 1 and affine m_t, so the power for other worlds is not covered.

## Answers
**1. Round-4 items.** B1 yes. J1 yes. J2 yes. J3 yes for the wording; the added om4 sentence is wrong (new J2). J4 yes once the table is in. MINOR 1, 2, 3, 5, 7, 8, 9: yes. MINOR 6: in text yes, but the band weakens it (new J1). MINOR 4: theory.tex, open.
**2. Section 6.** Not circular. Implementable except for the undefined cases in MINOR 1-3.
**3. Overclaims.** §2 and §5: J3, J2. §7: ABOVE = METHOD while VR is unchecked at the relevant size (J1); MINOR 5. §1: MINOR 4. §9: none; add the variance-contraction risk to item 3.
**4. Section 5 numbers.** All correct: gates, L_low, L_direct, U_tilt, U_nft, both sha256 values, and the share-above-t references (1 - low). Exception: the om4 use of the lower bounds (J2).

## New items (a)-(f)
(a) R2_lo is right: r(x_0') is a function of x_t; it also holds pooled, and centring at mu_p with a mean shift only lowers it, so it stays conservative. (b) T3 reading right, up to sampling error. (c) R2_ex formula right (three pairs: (1+beta+gamma)/2 twice, gamma once). (d) see J1.
(e) Correct: r(Phi_{t->0}) is constant along the base ODE, so the state law p_t w(r(Phi))/Z at one level implies it at all levels, with output law p_0 w/Z and share 1. "Denoising-consistent re-weighting" is a fair name: it is the exact flow model of the re-weighted law.
(f) Pool facts reproduced: Vbar .4023, sd .634, cv .39, skewness -.66 (-2.3 to .8), kurtosis .54, eta* 2.304982, correlation .69, centroid 5.6 %.
*S_exp - S_lin with the real shape.* Two-mode family with skewness -.66 (eta*sd = 1.19): -.009 to +.015 at S_lin = .96, -.023 to +.039 at .90. Skewness -1.45 (eta*sd = 1.64): -.027 to +.015 and -.070 to +.038. One latent mode with the real pool quantiles: +.003 to +.012. The distribution-free bound at correlation .69 stays wide: .29 (Q = .96), .46 (Q = .90).
*Level of P1, J = 4, all three weights, adapter = exact exp tilt (500 runs per case):* skewness 0 to -.66 (5 cases): false ABOVE .004-.022, false BELOW .002-.018. The two older positive-b cases: ABOVE <= .002, BELOW .03 and .13. The §6 text is therefore fair, and pessimistic for the real negative skewness; replace the J = 2 numbers by these. WEIGHT_DEPENDENT occurs in 9-23 % of runs even for an exact tilt.

## 未驗證
Power of ABOVE after the J1 fix; real VR; om4 correction of the leave-one-out normaliser beyond the linear case; `g1b_power.py`; the analysis script; theory.tex.
