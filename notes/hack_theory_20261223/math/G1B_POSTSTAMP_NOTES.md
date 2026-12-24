# G1b: notes recorded after the time stamp and before the analysis (2026-12-24, UTC)

Status. The pre-registration `G1B_PREREG.md` (sha256 d0a90ca1344d8124e8ccce9c1103f0222282633734f6ae6110c7ebc826eb339e)
was time-stamped on 2026-12-24T16:55:29Z and is not changed by this file. No rule, constant, estimator or label
changes. A seventh independent review, of the mathematical document (`REVIEW_M1f_theory.md`), finished after the
stamp. It found three points in the text of the pre-registration (N1-N3) and one point in the mathematical document
that bears on a reading of the pre-registration (N4). Each of them makes a reading weaker; none makes one stronger.
They are recorded here, with a cluster time stamp of this file, before the analysis script was run on any audit clip,
and they will be repeated with the result.

N1 (Section 2, R3, and the R3 check of Section 6; MAJOR). The premises (i)-(v) are not sufficient for
"adapter share >= S_om(t)". Three more are needed:
  (vi)   (H2) of Proposition 3.4(b) of `theory.tex`; without it t/a_t is not the noise-level weight of the NFT gradient
         (the document calls (H2) an uncontrolled approximation);
  (vii)  a training density of the noise level that does not reverse the increase of that weight (the descent
         direction of the loss integrates over the training density of t);
  (viii) the strength of the adapter follows the same pattern over prompts as the pooled ratio. Section 2 ("Prompts")
         states this condition, but R3 does not list it as a premise. Example of the reviewer: two prompts with shares
         0.95 and 0.60 and equal variance give the pooled ratio 0.775, while exact linear re-weightings with
         strengths 3:1 and 1:3 give the gate fractions 0.863 and 0.688.
  Consequence. R3_CHECK = REJECTED and the label ADAPTER_BELOW_SELECTION reject the conjunction of (i)-(viii) together
  with A1; they do not say which part fails. NOT_REJECTED is not affected: it supports nothing.

N2 (Section 2, R1; MINOR). The moment condition "E[|f| w] finite" is not the one the proof uses. Needed:
  E[|f(x_0')| w(r(x_0))] finite and E|f| finite (the square-integrability conditions of `theory.tex` suffice). The
  reward is bounded on the clips, so nothing changes.

N3 (Section 2, R2; MINOR). "rho_r(t)^2 <= R^2_r(t) with no assumption" needs 0 < Var r(x_0') < infinity.

N4 (Section 1, reading METHOD; finding M4 of the review, on the paragraph "Two ways to realise the same re-weighting"
  of `theory.tex`). "The adapter moves its samples earlier than such a re-weighting does" follows from a gate share
  above the selection value only if the output law of the adapter is that of the re-weighting (same weight, same
  weighting of prompts). The gate share is a ratio to the adapter's own full gain: an adapter whose change below t is
  weaker than that of the exact flow model has a larger share with an identical state at t (example of the reviewer:
  the same field above t = 0.6 and half of the change below gives the share 0.608 against 0.445).
  Consequence. The label ADAPTER_ABOVE_SELECTION will be described as in Section 7 ("creates a larger share of its
  reward gain above t = 0.6 than ..."). "Moves earlier" will be given as one of two explanations, the other being a
  smaller change at low noise than that of the exact flow model. The audit does not separate the two.

Not changed: Sections 3-6 and 8 (data, estimators, constants, rules, power), the analysis script, the tests, the
column map, and the wrapper of the formal run.
