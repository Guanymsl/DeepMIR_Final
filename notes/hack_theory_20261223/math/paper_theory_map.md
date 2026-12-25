# Map from `paper_theory_section.tex` to `theory.tex`

Compared with `theory.tex` revision 5.3 (final sha256 3cc1ec8d93cbeaab2ce35e3614bbbfeaaa86e247698584404819c3d588c7de90; the comparison and its independent confirmation were made on cae34be5b0cca49eb664d63dfd6a58ee26bf667b00ea9b9da45cb4ae52df8fab, after which only two sentences in the last item of the source's status section changed, which this section does not quote). "No." is the number in the paper section; statements share one counter. "Tag" is the tag in `theory.tex`.

| No. | Statement in the paper section | Source label | Source number | Source tag | Omitted or simplified |
|---|---|---|---|---|---|
| Theorem 1 | Selection identity | `thm:price` | Theorem 2.1 | exact; known | The KL derivative along the tilt path. |
| Proposition 2 | Selection on the reward alone | `prop:sel` | Proposition 2.2 | exact | Explicit weight formulas; the remark on affine curves. |
| Theorem 3 | Kernel selection identity | `thm:kernel` | Theorem 2.5 | exact | Explicit form of the kernel; extension to several prompts. |
| Corollary 4 | Amplification bounds | `cor:amp` | Corollary 2.6 | exact | Equivalent form of the bound, equality cases, formula without representability. |
| Remark 5 | Scope | `rem:alg`, `rem:bilinear` | Remarks 2.7 and 4.4 | none (remarks) | Two remarks merged; detail that rewards do not superpose exactly. |
| Proposition 6 | Velocity of the tilted model | `prop:tilt` | Proposition 3.2 | exact; known | Tilted posterior; integral and gradient forms. |
| Lemma 7 | Effective reward of group-standardised advantages | `lem:omegaG` | Lemma 3.3 | exact | Explicit formula for A_i; remark on the clip of the advantages; monotonicity for positive epsilon_A. |
| Proposition 8 | NFT gradient as a noise-weighted selection | `prop:nft` | Proposition 3.4 | (a) exact; (b) approx; (c) approx, formal | Closed form of a_t and numerical ratios. The text after it condenses `rem:weighting` (Remark 3.5) without its numbers. |
| Eq. (1) | DiffusionNFT loss | `eq:nftloss` | Section 3.1 | definition | Description of the training configuration around it. |
| Eq. (2) | Conditional NFT gradient | part of `prop:nft`(b) | Proposition 3.4(b) | approx | Nothing. |
| Theorem 9 | Linear response of gated deterministic sampling | `thm:lr` | Theorem 4.1 | exact; standard sensitivity analysis | Statement for the discrete sampler (mentioned in the idea line only, with `prop:lrsde`, Proposition 4.3). The marker "first order" is added. |
| Theorem 10 | Gate identities | `thm:gates` | Theorem 4.6 | exact | Pushforward form of the output law; the assumptions for the low-gate term are taken from `thm:attr` (Theorem 4.5), which is not stated separately. |
| Corollary 11 | Gains above a noise level | `cor:R2` (curve defined in `def:R2`, 4.7) | Corollary 4.8 | exact | Assumptions as in the source (stated there since revision 5.1), with those of `thm:attr` written out ((A2) for the base and tilted fields, (A3)). Omitted: bound on the feature part under posterior completion; the notation F for the low-gate fraction. Added: (ii) is called an application of the law of total variance, as Section 8 of the source says. |
| Corollary 12 | Regeneration identities | `cor:regen` | Corollary 4.13 | exact | Source item (i) (derivative form of the gate coefficients) together with its extra assumption (A3); R_r^2 as a correlation; lower bound R_r^2 <= Q_r under 4.8(iv); note that w may vanish. Items renumbered: (i) and (ii) here are source (ii), and (A3) appears in (i) where source (ii) uses it; (iii) is source (iii). (iv) is source (iv) of revision 5.2, with absolute values and for signed weights. The range of t, the variance condition and the condition for a share to be defined are stated as in the source. The example corr = 0.76 for a Gaussian reward (text after the source corollary) is omitted. |
| Eq. (3) | Gate effect as a covariance over regenerated pairs | part of `cor:regen` | Corollary 4.13 | exact | Nothing. |
| Remark 13 | Two ways to realise the same re-weighting | unlabelled paragraph of the same title | Section 4.4 | none (paragraph) | The construction of a network with standard-noise input that realises prior steering; the one-line derivation that the base flow carries q_t to q_s. All conditions of revision 5.2 are stated (base field below t; output law, weight and prompt weighting; non-increasing share). |
| Theorem 14 | KL budget of a stochastic low-noise controller | `thm:klbound`, `rem:det` | Theorem 4.10, Remark 4.11 | (a), (b) exact; (c) model | Statement on attainment by the conditional tilt (idea line only), small-budget asymptotics, equality in (c). |
| Theorem 15 | Gate trade-off | `thm:tradeoff` | Theorem 5.1 | exact | Explicit optimal gate, frontier sentence, Gaussian-linear reading. The marker "for first-order densities" repeats the assumption. |
| Proposition 16 | Decorrelated reward | `prop:decor`, `rem:decorlimits` | Proposition 6.1, Remark 6.2 | exact, first order; corollary of Theorem 2.1 | Vector version, fixed feature mean in the Gaussian-linear model, cases where the two coefficients coincide, Lagrangian remark. |
| Table 1 | Predictions against data | tables and text of `sec:data` | Section 7 | status given per row | Per-bin and per-seed tables, the linear-programming ranges for the predictability curve. The audit row gives the registered label and the three primary shares; the normalised shares, the z values other than that of omega_4 and the sensitivity row with equal prompt weights are omitted, as are the UNTESTABLE and NO_TEST labels. |
| Result of the audit | Registered label and measurements | unlabelled paragraph of the same title | Section 7 | label registered; one sentence post hoc description | Table of normalised shares; worst-case z values; pooled estimate of R_r^2 with its calibration caveat; bounds rho_r^2 at the three levels; the requirement 0.902 behind the open lower bounds; labels of the low-gate comparisons (not read in the source either). |
| Limitations | Limitations of the theory | `sec:status` | Section 8 | none | Revision history and referee record. |

Source statements not used in the section: `rem:cumulant` (2.3), `def:excess` (2.4), `lem:post` (3.1), `prop:second` (4.2),
`lem:comon` (4.9), `cor:align` (4.12), `thm:gauss` (4.14), `cor:sigma` (5.2), `prop:hybrid` (5.3).
Results of the Gaussian-linear model (4.14) are referred to only as model-conditional.

## Self-check

- [x] (i) The Price identity is known. After Theorem 1: "This is the covariance form of the response to selection, usually
  attributed to Robertson and Price [...]. We do not claim it as new."
- [x] (ii) The single-mode quantitative predictions failed. Text after Table 1: "The quantitative gate predictions from one
  Gaussian mode per quantity failed for both the reward and the centroid, and the concentration of the reward gain at high
  noise was not predicted." Table 1: "Failed for both quantities."
- [x] (iii) The regeneration identity is exact only for the applied weight. After Corollary 12: "The identity is exact only
  for the weight that is applied, and that weight is not known for a trained adapter; Q_r is in general the right
  reference only if the weight is linear or m_t is affine (item (iii))."
- [x] (iv) The amplification corollary is not guaranteed for NFT. Remark 5: "For DiffusionNFT the first-order effect of one
  step at fixed M is, without the reference term, bilinear in the feature and the transformed reward omega_G(r), but not
  symmetric, so Corollary 4 is not guaranteed for it."
- [x] (v) The audit result is reported with its tags. Label: "weight-dependent [...] there is no directional reading";
  "does not show that the shares of the three weights differ"; "It is also marginal", with the seed
  check (2 of 40); expectation "not rejected; this supports
  nothing". Measurements: (a) "a description, not a test of either reading"; (b) "Under (A1)", tilt strength stated, "For these weights and under (A1)", "does not show either that the
  adapter's concentration is produced by selection", "This sentence is a post hoc description";
  (c) "remains open"; "even a label 'above' would not show that the adapter commits earlier".
- [x] (vi) No phrase calls the audit planned, pending or future.

## Changes after review

### First check of the section (against revision 5.1)

- M1: Corollary 11 states the assumptions of items (ii)-(iv).
- M2: Corollary 12(iv) requires Cov(r, w(r)) > 0. The earlier text claimed it for all weights of (iii), which was too strong.
  Superseded by the absolute-value form below.
- M3: audit row and text after Table 1: no-label rule, power, weaker protection of the label "below", registered expectation.
- M4: Limitations: literature status; Corollary 11(ii) called an application.
- M5: rows "Gates add up" and "Local slope varies with t": additivity caveats.
- m-a: range of (A3) for tilts after Proposition 2. m-b: wording of "bilinear" in Remark 5.
- m-c: the loss is displayed as Eq. (1), so later equations moved by one; no frame mask; training samples are base samples to
  leading order.
- m-d: selection rule and fit through the origin in the per-unit row. m-e: (A1) not checked, three checkpoints from two recipes.
- m-f: two subsection titles. m-g: the reference on proxy-versus-gold over-optimisation is restored.
- m-h: one sentence at the start on the appendix and on the numbering of the full working document.

### Revision 5.2 of the source (seventh review of `theory.tex`)

- Corollary 12: hypotheses on t and Var(r); only the state law at t is used; a share needs Cov(r, w(r)) != 0; (i) for bounded r
  and small b, or under (A3) in the small-strength limit; (ii) needs 0 < Var r(x_0') < infinity; (iv) with absolute values,
  which covers the signed weights of (iii). The statement on signed weights in (iii) is unchanged; that review confirmed it.
- Remark 13: the base field below t is needed for the output law; the inference "commits earlier" is withdrawn and replaced by
  the conditional statement of the source; the effect of an increasing noise-level weight is first order and needs a
  non-increasing share.
- Audit row and text after Table 1: pooling over prompts; a share significantly below the value for omega_4 rejects the
  registered conjunction only together with (A1), (H2), a condition on the training density of the noise level, and the prompt
  weighting. The last three were found after the pre-registration was time-stamped. The "dated notes file" of the text is
  `G1B_POSTSTAMP_NOTES.md`.
- Limitations: Theorem 10(a),(b) and Corollary 12 are excepted from "first order".

### Revision 5.3 of the source (audit result)

- Remark 13: a weaker change below t "can give" (was "gives") the same sign.
- Table 1, audit row: result instead of "Pre-registered, pending"; the status separates the registered label from the
  descriptive measurements. The rule, power and pooling caveats stay.
- Text after Table 1: expectation in the past tense; wording on the three extra premises as in revision 5.3; new paragraph
  "Result of the audit". The list of what the label "above" would not exclude is taken from the end of the design paragraph of
  the source. The dated notes are `G1B_POSTSTAMP_NOTES.md` and `G1B_POSTSTAMP_NOTES_2.md`.
- Limitations: (A1) checked only through means and variances of regenerated rewards and centroids; one checkpoint, 48 prompts, one reward
  head, limited power, no trained checkpoint evaluated (Section 9 of `G1B_PREREG.md`); the label confirms neither reading.
- Source revisions 5.2 and 5.3 have not been refereed as a whole, as the source states.
- Re-check of the section (R1-R7): strength of the exponential tilt in the row and in (b); bounds on R^2 introduced, with their
  counts, the bias caveat and the tested conjunction; sign convention of z; conditions of the power figures; "rewards and
  centroids" in the limitations; (a) worded as a description; Table 1 entry of this map repaired and the two omissions put back.
- Later wording of the source (same revision number, hash above): "do not agree (only omega_4 rejects under the primary
  rule)"; 40 other bootstrap seeds; the concentration is not shown to be produced by selection; the low-gate comparisons assume
  first-order additivity. The pooled estimate of R_r^2 is not quoted, so its new caveat is not needed.
- The source status section reports that an independent implementation reproduced every number and label on the audit data
  (largest difference 2e-12 in the estimates) and that a further reviewer checked the result. Of this the section uses only the
  seed check.
