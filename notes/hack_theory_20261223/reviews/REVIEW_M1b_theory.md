# REVIEW M1b: second-round referee report on `math/theory.tex`, revision 2

**Verdict: FAIL.** 0 BLOCKER, 4 MAJOR, 11 MINOR. The round-1 BLOCKER is fixed. Every theorem in Sections 2–6 is now right
except for one missing hypothesis (M1) and one over-strong sentence (M2). The other two MAJORs are wording and numbers in §7.
All four are short text edits; no proof has to be rebuilt.

Numbering follows `theory.aux` (2.1–6.2). Date 2026-12-24. Method: re-derivation by hand, comparison with the code, the configs and
the JSON files, and a new script `reviews/m1_tests/check_b.py` (output `check_b.out`). `theory.tex` was not edited.

## A. MAJOR

**M1. Prop 4.2(iii), "In the Gaussian–linear model with a linear feature, H=0" (tagged exact).** Missing assumption. Theorem 4.1 and
4.2 allow any field u, and for a general u the statement is false. It holds when u does not depend on x, as for the tilt field
(any noise-level profile), which is what the cited Thm 4.13(b) covers. Check: 1-d Gaussian (mean 1, variance 2), 50 Euler
steps, linear feature, split at t=0.6: defect 0 for the tilt field, 0.0153 on a full effect of -0.280 for u=x/2.
*Fix:* "for the tilt field with any noise-level profile (u independent of x)". It matters because a trained adapter is not such a field.

**M2. Cor 4.12, last clause: eta_eff is "proportional to t/a_t for the NFT descent direction (8)" (tagged exact, first order).** Direction (8)
contains Cov(omega_G(r), x_0 | x_t), but eta_eff projects on the tilt field of r. So eta_eff(t) = (t/a_t)·q(t) up to a constant, with
q(t) = E<C_omega, C_r>/E|C_r|^2. q is constant if omega_G is affine on the range of r, or in the Gaussian–linear model (Stein);
in general it is not. Check with G=4, p_0=N(0,1), q relative to its value at t=0.9:

| r | t=.1 | .2 | .4 | .6 | .8 |
|---|---|---|---|---|---|
| x | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| tanh(3(x-1)) | 0.50 | 0.57 | 0.77 | 0.90 | 0.98 |
| exp(x) | 0.37 | 0.39 | 0.52 | 0.78 | 0.96 |

This is a factor of 2 or more, in the quantity meant to tell "uniform" from "t/a_t". (These r are deliberately strongly
non-linear; the size for M3 is unknown.)
*Fix:* define eta_eff with omega_G(r) in place of r (both numerator and denominator; omega_G can be computed from base rewards), or
state the affine condition. Then "constant for an exact tilt" refers to a tilt by the same transformed reward. Report both versions in the audit.

**M3. §7 "How linear is the response?" and table row 4: numbers and one inference.** The dose fractions and the slope ranges are correct
(checked against `g2_result.json`). Three statements are not:
(a) "the second-order term is of relative size 0.3–0.5 at full dose" does not follow from Prop 4.2 and is not reproducible. The quadratic
through the full dose and dose .125/.25/.5/.75 gives, relative to the full gain: control .40/.18/.10/.10; seed 43 -.58/-.87/-1.14/-1.50; seed 44
.08/-.15/-.46/-.41. Least squares: +0.16, -1.04, -0.30. A quadratic does not describe seed 44 (sigmoid) or the control, so
higher orders matter. *Fix:* delete the number or give this table and say that the second-order expansion itself is not adequate.
(b) "changes it by at most about ±10 %" is true only around the mid-range of each checkpoint. Relative to the full dose the changes
are up to +9 % (control), -18 % (seed 43) and +13 % (seed 44). *Fix:* give these.
(c) "First-order statements about slopes *and shares* are therefore better supported". The dose line supports slopes only. A share is a
ratio of *magnitudes*, and the last sentence of Prop 4.2 says that it is off by exactly the non-linearity found here. The only support for
shares is the single low06/high06 split. *Fix:* delete "and shares", or cite that split as the (limited) evidence.

**M4. §7 "What the gate data imply ..." and "Planned blind test": the model behind the prediction already fails, and the prediction is not one interval.**
In the Gaussian–linear model with a tilt of *any* noise-level profile, uniform or NFT-weighted, the dose response is exactly linear
(Thm 4.13(b)). The preceding paragraph reports 0.78 of the gain at half dose and a maximum below full dose for seed 43. The text
says only that *uniform* tilt is inconsistent, which reads as if the NFT weighting survived. Also, "the intersections above are the blind
prediction" names three nearly disjoint sets: at t=0.8 [.28,.35], [.34,.39], [.41,.44] for backgrounds 0.3, 1, 3.
*Fix:* (i) add one sentence that the measured dose curves contradict the model under every weighting (point estimates; most clearly seed 43), so
the bounds are a model-conditional guide, not a consequence of the data; (ii) name one primary interval per t, or the union, before
the pre-registration is stamped; (iii) say that a miss would reject the conjunction, not "the reward is unpredictable".

## B. MINOR

1. Prop 4.3 states only "u of linear growth, phi bounded" and does not cite A2. With only these two conditions the integral can diverge at t→0: take a
   bounded phi whose scale-2^-k martingale differences are of order 1/k, and u the unit vector along grad phibar_t. Under A2 for u (the global
   sentence in A2 covers it) and a bounded score this does not happen. Cite A2, or let g vanish below some t_min>0. Practical use (t ≥ 0.4) is unaffected.
2. Thm 4.10(b): "attained with one common lambda" holds for K below sup_lambda K(q_lambda), which can be finite (atom at the conditional maximum of r); it
   also needs E Var(r|x_tc)>0. The K→0 limit is unaffected.
3. Lemma 3.3: "(1/G) sum A_i^2 = 1" fails for ties (the code returns A=0) and for eps_A>0; write "≤ 1". The bound on Var is unaffected.
4. Prop 2.2 text: omega_G has mean zero and takes negative values, so it is not a weight with E omega=1. Say "covariance direction, weight 1+eps·omega_G";
   for eps_A=0 also continuous r. Remark 2.3 needs kappa_2>0.
5. Appendix A omits the closest overlap, T7 of the companion note (group-normalised policy gradient has expected direction grad E[R]/sd(R); feature slope through
   the correlation; Gaussian, population sd). It overlaps with 2.1, 2.2 and 3.3 and differs in using the population sd. T2, T8, T10, T13 and the FAD part of T11
   are also unmentioned; the final "no counterpart" sentence reads as complete. What is said about T1, T3–T6, T9, T11 and T12 is accurate
   (T3 equals 3.4(a), because e = t(v*-v_old)). T9's 1/c law is its large-c, non-Adam regime; say so.
6. §7 text: "control and seed 43 are disjoint at t=0.4 and 0.6". Control and seed 44 are disjoint as well (.9558<.9630, .8826<.8867), which two-digit
   rounding hides. These are marginal bootstrap intervals, so "inconsistent" is not a test at a stated level.
7. §8 cites `VERIFY_REPORT.md`; the file does not exist in the project folder at the time of this review.
8. `zheng2025nft` is in the bibliography but never cited, although the DiffusionNFT loss is the object of Prop 3.4. Cite it at (6).
9. `math/g2_attribution.py` header still says "Theorem 4.6 e" and "Theorem 4.6" for the spectral model; it is now 4.13(e) (rest of old finding 28).
10. "Each round uses one prompt" and G=4 are right for the default and the three gated checkpoints, but the project also has arms with 8 prompts per round
    and with G=24 or batch-std advantages. Say "in the default configuration" for both, and check whether any such arm is among the 33.
11. Prop 5.3, last clause: add "per unit of reward gain". Any prefix gate also removes some side effect by losing gain.

## C. Status of round-1 findings 1–29

- **Resolved as intended:** 1–27 and 29. In detail: 1 (new 4.10(b),(c), the finite-K sentence is correct); 2 (C^2, and o(.) for C^1); 3 (2.7, 4.4); 4 (H1/H2, sizes 5e3 and
  1.8, omega_G); 5 (both "re-weighting" claims scoped to the field); 6; 7; 8–12 (§7 table); 13 (three checkpoints, intersections); 14; 15; 16–27; 29 (C5 row).
- **Partly resolved:** 28. The numbers in `g2_attribution.py` are stale (B9). `G1B_PREREG.md` is out of scope for this round.
- **Resolved, but the new text brings a new problem:** 4(c) → M2 (omega_G introduced in 3.4 but not carried into 4.12); 10 → M3(b); 13 → M4; 14 → M3(c).
- Round-1 section D: the missing citations were added; novelty labels in §8 are now fair. Section E items 1 and 3 are acknowledged as open.

## D. Re-derived from scratch and found correct

- **2.2(c)**: Fubini under the stated integrability, k_omega ≥ 0, the ess inf/sup bracket. **2.3**: coefficient eta/(2 kappa_2)·Cov(m-br, (r-Er)^2).
- **3.3**: the algebra, |A| ≤ sqrt(G-1), G ≤ 26, monotonicity (also eps_A>0), Var ≤ 1, the limit; matches `group_advantages` (population sd) and `expr4.yaml`.
- **3.4(b),(c), 3.5**: sign, 1/a_t, eta=t/(c a_t), the ratio 7.0, Delta* and its uniform strength 1/(A_max beta), the sizes 5e3 and 1.8. Labelling (H2) uncontrolled is right.
- **4.1** with C^2; **4.2(i),(ii)**. **4.3**: factor 2 (drift contains 2v), sign, both forms, order of the two evolution families, need for t_max<1.
- **4.5(a),(b)**: bracket 2t/(1-t), -d/dt Var ≥ 0, consistency with 4.6(c) as t_max→1. **4.6**, **4.8**, **4.9**.
- **4.10(a)–(c)** and "ratio not bounded at finite K": for t_c>0 both gains saturate at the same value (round-1 numbers 0.892, 0.926, 0.988 agree).
- **4.12**: the kappa formula and the projection identity for eta_eff (exact); only the t/a_t clause fails (M2).
- **4.13(a)–(g)**, including the sandwich, ln 2, sqrt(3 lambda) and s^2 ≤ 8 at t=2/3. **5.1** (threshold proof, scope text), **5.2**, **5.3**, **6.1**, **6.2**.
- **§7 numbers that match the sources:** all 18 R² intervals; the intersections for backgrounds 0.3, 1 and 3; the reference .69/.31/.06; bin shares; local slopes; the band; additivity;
  -775 to -845, -610 to -744, -577 to -662; dose fractions; A=1.11–2.09 and Exc 10–52 %; FAD +0.41/+0.71/+0.68; "implied variance grows with gate width" (true for all six
  curves, 5.5 → 37). Table statuses agree with the pre-registrations. No null is called "falsified"; the failed table is reported as failed; post-hoc items are labelled.
- **Tags:** right except 4.2(iii) (M1) and the last clause of 4.12 (M2).

## E. Items "not done on purpose"

- Deleting the NFT "improvement step" claim: agree. Nothing depends on it.
- No bin-level intervals yet: acceptable for this document because the caveat is explicit. Not acceptable for the paper: the local slopes 0.60–0.89 and the
  band 0.61–0.76 must not be quoted there without a joint prompt bootstrap (shares and slopes from the same resample).

## F. Not verified (未驗證)

- Novelty and the content of cited papers (no network); per-clip data behind §7; cluster time stamps.
- The linear programme in `g2_attribution.py` was not re-implemented; its output was only compared with the text.
- Run configs of the 33 arms (B10). For the three gated checkpoints only the experiment files were read: 800 clips over 200 rounds (four per round), no guidance override.
- The size of the M2 effect for the real M3 reward distribution; computing omega_4 from the pool rewards would settle it.
- B1's divergence example is a pen-and-paper sketch, not a full proof.
- `verify_math.py` and the revised `G1B_PREREG.md` were not reviewed.
