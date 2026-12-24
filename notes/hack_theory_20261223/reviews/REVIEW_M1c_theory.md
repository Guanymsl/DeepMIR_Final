# REVIEW M1c: theory.tex revision 3 (2026-12-24, narrow round 3)

**Verdict: FAIL. 1 BLOCKER, 1 MAJOR, 6 MINOR.** The round-2 findings are resolved and the new mathematics is correct.
Both serious findings are older text that I passed in rounds 1 and 2; they surfaced in `math/verify_math_out.txt`
(checks V14g and V6f), and I confirmed both with separate code (`m1_tests/check_c.py`, `check_c.out`).
## BLOCKER
**B1. Section 7, NFT rows of the R^2 table, and the formal prediction in "Planned blind test".** The text says "linear
programming over spectra consistent with the gate intervals". The lower ends of all nine NFT cells are set by an unstated
grid limit in `g2_attribution.py` (mode variance >= e^-8 = 3.4e-4), not by the data. Reason: under the NFT weight the total
effect of a mode tends to 0 as its variance tends to 0 (0.059 at 3.4e-4, 0.006 at 1e-6, background 1), so near-zero-variance
modes lower R^2 at almost no cost in the gate constraints. Control, t = .4/.6/.8, lower ends:

| variance floor | background 0.3 | background 1 | background 3 |
|---|---|---|---|
| 3.4e-2 | .81/.68/.36 | .87/.75/.39 | .91/.81/.44 |
| 3.4e-4 (used, unstated) | .63/.55/.28 | .75/.66/.34 | .83/.75/.41 |
| 1e-6 | .17/.15/.08 | .27/.25/.14 | .39/.37/.22 |
| 1e-8 | .03/.03/.02 | .05/.05/.03 | .09/.08/.05 |

Upper ends and the whole uniform-tilt row do not depend on the floor. What falls without a floor:
- the lower ends .63/.55/.28 of the union prediction, and "NFT weight [.55,.90] and [.28,.67]";
- "it excludes the one-mode values at t = .6 and .8" and "it excludes a reward that is decided late";
- the lower ends of the three NFT intersections, hence "nearly disjoint from one another".
The uniform-tilt disagreement between checkpoints stands. Fix, before the audit is frozen: either state a variance floor as a
model assumption, justify it (e.g. from measured latent variances) and show the sensitivity, or give only upper ends for NFT.
## MAJOR
**J1. Section 1, remark after A3:** "A2 holds for non-degenerate Gaussian mixtures" is false. With covariances diag(1,3) and
diag(3,1) the Jacobian of the score on the diagonal is 2.1, 277, 2.8e4 at |x| = 5, 50, 500 (quadratic growth), so A2's uniform
bound fails. It is true for a common covariance (the responsibilities are then functions of linear forms). Write "Gaussian
mixtures with a common non-degenerate covariance". No theorem uses the remark, only the claimed scope of A2.
## MINOR
1. Three interval ends are mis-rounded against the JSON: pooled reward share of (.6,.8] is [.17,.24] (0.1746), not [.18,.24];
   pooled centroid share of (.8,1] is [.78,.82] (0.8247), not .83; seed 43 half-dose relative slope is [.68,.96] (0.9647), not .97.
2. "Control is compatible with a linear and additive response in the reward": fair as "not rejected", not as evidence for
   linearity. The dose-0.125 fraction .081 [.0393,.12496] just misses .125; the others contain their dose (.25: .216 [.156,.278];
   .5: .474 [.411,.536]; .75: .731 [.677,.779]), but all four lie below the line. Add these. The control centroid is not exactly
   linear or additive: .088 [.074,.102] at .125, .780 [.755,.802] at .75, defect 1.0% [.6,1.4]. Small, but resolved.
3. "Only the control checkpoint is in a regime where the reading is admissible": say "is not clearly excluded" (see 2).
4. "The local slope is not constant" / "the band darkens less": the control alone is borderline: band [.606,1.003], (.8,1]
   [.998,1.130]; only (.6,.8] excludes 1, barely ([.581,.993]). Say that the pooled result leans on the two saturated checkpoints.
5. Prop 2.2: Cov(f, omega(r)) needs f and r square-integrable; state it. A tilt e^{eta r} is in L^2 only if 2 eta is in A3's range.
6. Several displays run 59-87 pt past the margin (`theory.log`, e.g. source lines 433, 472, 481, 914-924).
## Round-2 findings
M1, M2, M3, M4: resolved as intended (M4 is resolved as asked, but its union interval now falls under B1).
MINOR 1-11: resolved. 7: `VERIFY_REPORT.md` did not exist when I looked. 9: header now says Theorem 4.13(e). 10: stated as not audited.
## New mathematics (checked by hand): correct
Prop 2.2 (a)-(c) and the 1 + eps(omega - E omega) reading (bounded omega); Stein sentence, q = E omega_G'(r), and the interval
statement of Cor 4.12 (weights >= 0); K_max in Thm 4.10(b); t_min in Prop 4.3 and Thm 4.5(b).
## Section 7 numbers and script
Dose fractions, additivity defects, relative slopes, pooled shares, all 20 cells of the slope table and the band's reward shares
match the JSON, except MINOR 1. The union interval matches the control column of the table (but see B1).
`g2_bins_boot.py`: no logic error found. Resamples are shared across conditions and checkpoints; ratios are recomputed per
resample, with positivity guard; contrast > 0 does mean less darkening (the slope is negative). Self-test re-run: PASS.
Section 8 and Appendix A: no overstatement found.
## 未驗證
Per-clip data and the cluster run (the JSON records stamped inputs verified); the 33 arms' configs; the rest of `verify_math.py`
(I read its two FAIL lines, not its code); `G1B_PREREG.md` consistency with B1; novelty and citations; seed-to-seed variation.
