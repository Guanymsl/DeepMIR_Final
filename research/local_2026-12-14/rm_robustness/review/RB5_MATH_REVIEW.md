VERDICT: MINOR ISSUES
[Author note added for publication: the reviewer was an independent Claude agent (Claude Opus 5.5), not Codex.]

Independent review of RB4 §3.1 (lemma RB4′-SNR) and RB5_NOISE_CORRELATION.md, plus rb4_check.py, rb5_check.py, block_score_gram.py/.json and
d1_analysis.py. The core algebra of both items is correct. The errors are in branch and limit statements, one evidence claim, one assumption,
and several descriptive numbers.

## RB4 §3.1 (lemma RB4′-SNR)
**Proof: correct.** I re-derived SNR′ = 2g/v² with g = dC′t² + (dV₀−mV′)t − mC′. The roots multiply to −m/d < 0. I also confirmed
g(t₀) = −(dC′/V′²)(V₀V′−C′²), which has the sign of t₀, and the global argument from SNR(±∞) = d/V′. V₀V′ > C′² gives v > 0, and m > 0 is needed.
The C′ = 0 case is not covered by the numerical check, since C′ is drawn from a continuum.

- **S1 [MINOR] Branch.** SNR does not see the sign of 1+λκ, and t ↦ λ = t/(1−κt) maps onto λ with 1+λκ > 0 only for 1−κt > 0.
  When κ > 0 and r₊ ≥ 1/κ, the "global argmax over ℝ" is a sign-flipped update (plausible: κ̂ ≈ 1.6–1.9, so 1/κ ≈ 0.5–0.6); on the valid branch
  the sup is λ → ∞ (L/κ alone). The claim survives (λ increases with t on the branch); restate items 2–3 for t < 1/κ (t > −1/|κ| if κ < 0).
- **S2 [MINOR]** In item 3, 「|t| → ∞(純局部)」 is wrong. |t| → ∞ corresponds to λ = −1/κ, i.e. ĝ ∝ L_⊥ = L − κS (the local term with its A3
  component removed). Pure L corresponds to t = 1/κ.
- **S3 [MINOR]** 「D1 的 snr = SNR/(1+SNR)」 is wrong. d1_analysis.metrics computes u/(e2−u), which is SNR itself; for example the A3 init entry
  in the JSON is 0.137, while u/e2 = 0.121. D1_RESULTS.md L20 also misstates it as ‖EX‖²_U/E‖X‖². The argmax is unaffected, but fix both documents.
- **S4 [MODERATE] The D1 comparison sentence is not evidence.**
  ‖Eĝ_λ‖²_U is exactly quadratic in λ, so the grid SNR and λ*(b=0) are algebraic functions of the same U-statistic moments: agreement checks the
  code, not the lemma. d̂/m̂ (SE 3.6–4.0) is uninformative, A3_2560 has d̂ < 0 (outside d ≥ 0), the grid is coarse and λ*(b=0) has SE 0.7–0.87.
  Delete the sentence or relabel it as an internal-consistency check.
- **S5 [MINOR] Implication.**
  The lemma covers SNR only, not 「任何越大越好的 RM 指標」 (e.g. post-training RM score). "Anti-robust" holds only to the extent δ_⊥ is RM bias;
  if it is non-local quality A3 misses, SNR uses it correctly. Wording: 「SNR 把 δ_⊥ 當訊號;δ_⊥ 屬於 RM 偏差的程度，就是 SNR 調參反向穩健的程度。」

## RB5 (RM-noise correlation)
**Correct:** E‖g_C‖² = tr(CᵀΣCK) given independence; C_λ = P + λ(I−P) matches the code (clip-mean ag gives P, row centring gives I−P, a = 1);
PΣ(I−P) = 0 for equicorrelated Σ (no cross term); AR(1) cross term nonzero; heavy tails need only finite second moments under independence;
the calibration table matches block_score_gram.json exactly.

- **T1 [MODERATE] The assumption is stronger than §1's construction.** Removing the projection on the scores gives only first-order
  uncorrelatedness. The formula needs E[ε_kε_k′⟨s_m,s_m′⟩] = Σ_kk′K_mm′, i.e. Cov(ε|s) = Σ (conditional homoscedasticity) or independence.
  A deterministic RM's error and the scores are both functions of x. Heteroscedastic error, for instance a different RM error on fade or silent
  endings, breaks this exactly at the tail, where the score energy is 3×. State it as an explicit assumption.
- **T2 [MINOR] Corollary (a).** The example 「prompt 層級的誤差」 is wrong. An offset shared by a prompt's whole group cancels in group-centred
  advantages (A3, A6, and DDPO's normalisation), so nothing is "absorbed". Only per-sample errors that are common across windows are absorbed.
- **T3 [MINOR]** The (1−1/G) factor from group centring is omitted. σ̂ contains the noise itself, so the true dependence is nonlinear; §6 lists
  σ̂ only in passing.
- **T4 [MINOR] Calling DDPO "global".** This is justified in form. A Gaussian transition's log-prob factors exactly over latent elements given x_t,
  so the window split of the score is more rigorous for DDPO than for NFT, and A1 applies one advantage to every window (C = P). But:
  a = 1 is NFT's unit; PPO ratio clipping is nonlinear; K differs between methods. The codebase also has local_ddpo/segment_ddpo, so write
  "A1 standard DDPO".
- **T5 [MINOR] Numbers.**
  Obs. 3 「ρ ≥ 0.3 時 < 1/3」 is false at init (0.36); obs. 2 「0.5–0.75」 contradicts the table (0.36–0.75); the MC error is 1.04%, not ≤ 1%.
  The AR(1) "0.2%" uses a random K with a = 6; with D1's K and a = 1 I get ≤ 0.4%, and ~3% with tail error variance × 4. Small, but say so.
- **T6 [MODERATE] The "tail lever" is over-interpreted.**
  K̂ is Euclidean energy; with AdamW and gradient-norm clipping, 3× raw energy is not a 3× step. Measured only at init and A3_2560 (both end in
  fades), so it may reflect fade latents. No uncertainty on K̂ (24 samples, 1 seed; a group jackknife is easy). "Nearly orthogonal" fails for
  block 5 (0.40). Write 「與 A6 利用尾段相符」 instead of 「機制性解釋」.
- **T7 [MINOR] §5 proposal.**
  Scaling blocks by 1/√K̂_bb keeps zero column sums but breaks the zero row sums, which changes the global credit; re-centre as
  normalization="position" does. It equalises push only in Euclidean norm; relate it to the reward-side position normalisation (E4: tail share
  0.31/0.28). 「R0-body(把尾段局部 credit 設為 0)」 is wrong: R0-body removes the tail from the reward entirely.

Not verified: D1 raw gradients and Gram construction beyond the code read; the 1 s-resolution K; DDPO's K; any training effect of §5.

## Author response (Claude, the author; not part of the review)
All findings addressed in RB4 v2.2 §3.1 and RB5 v1.1: S1 valid-branch restatement (t < 1/κ; sup at λ → ∞ when r ≥ 1/κ);
S2 |t| → ∞ ↔ λ = −1/κ (L_⊥); S3 snr = SNR fixed in RB4 and D1_RESULTS; S4 D1 sentence relabelled internal consistency;
S5 wording; T1 assumption H (conditional homoscedasticity) stated with the tail heteroscedasticity caveat; T2 prompt-level
example replaced (group centring cancels it); T3 (1 − 1/G) and σ̂ nonlinearity noted; T4 "A1 standard DDPO", Gaussian
factorisation, PPO clipping, K per method; T5 numbers corrected (0.29–0.36, 0.36–0.75, ≤ 1.1%, cross term ≤ 0.4% / ~3%
attributed to the reviewer); T6 group-jackknife SEs added to K̂ shares, "consistent with" instead of "mechanism", AdamW /
clipping / fade-checkpoint caveats; T7 re-centring after block scaling, Euclidean-only, R0-body description fixed.

## v1.1 re-check
V1.1 VERDICT: MINOR ISSUES

**Fixed:** S2–S5 and T1–T7.
- I checked the new numbers against the JSON files: the jackknife SEs in block_score_gram.json (tail 0.36 ± 0.086 / 0.34 ± 0.070;
  tr(PK)/tr(K) ± 0.043 / 0.045), and every value in the §4c table against adaptive_offline_n6.json.
- The snr definition is now right in both RB4 and D1_RESULTS.

**Remaining problems:**
1. [MINOR] S1 is only partly fixed: RB4 §3.1 items 3–4 are wrong on the branch as stated.
   - For κ > 0 the branch 1+λκ > 0 is t < 1/κ, and it contains t → −∞. That limit is λ ↓ −1/κ, where ĝ → −L_⊥/κ, the A3 component vanishes,
     and SNR → d/V′.
   - Item 4 (C′ = 0, d/V′ > m/V₀): SNR(1/κ) lies strictly between m/V₀ and d/V′. So the supremum on the branch is d/V′ at t → −∞, not at t → 1/κ.
   - Item 3 (r ≥ 1/κ): the supremum is max{SNR(1/κ⁻), d/V′}. Counterexample: κ = 1, m = .01, d = 1, V₀ = 1, V′ = .1, C′ = −.05. This gives
     t₀ = .5 < 1/κ ≤ r ≈ 20, and the parameters are realisable (V = 1, C = .95). Here SNR(1) = 1.01 < d/V′ = 10.
   - Fix: restrict the statements to λ ≥ 0 (t ∈ [0, 1/κ)). Both claims are then true, because SNR increases on [0, 1/κ) ⊂ (r₋, r).
   - Worth adding: the λ ↓ −1/κ limit is a pure-δ_⊥ update, the most anti-robust choice SNR tuning can make.
2. [MINOR] §4c and RB5 §5 interpretation. "Only the cost, not robustness" is right about robustness, but "cost" is one-sided.
   - The snr change is a change in efficiency as measured by the RM. It is a true-quality cost only to the extent that the down-weighted tail
     component is quality.
   - The lever also scales the body blocks up by 3–20% (c = 1.03–1.20), so it is not a pure tail cut.
   - The differences have no SE. Paired over the same 6 groups they are ≤ 0.02 in snr, which is below the noise and below the A6 block-approximation
     error (0.14–0.16; e.g. at init, A6 λ = 0.5: 0.160 exact-linear vs 0.120 block). Report a paired jackknife SE and say "not distinguishable from 0".
3. [OK, caveat] The comparison is fair as built: the same 5 s block approximation, the same clip, the same groups, and cross-fitted c. Because c is
   constant within each block, the lever's block means are exactly c_b times the plain local block means, minus a row constant.
   - Caveat 1: the 5 s blocks average out the 1 s structure inside the tail block, so the comparison cannot resolve effects within the tail.
   - Caveat 2: the c = 1 self-check is trivial, since re-centring is a no-op when row means are already zero. The row/column-sum check at c ≠ 1 is
     the meaningful one.
4. [MINOR] RB5 §4 "約 3 倍" (about 3×): with tail share 0.34–0.36 ± 0.07–0.09 against roughly 0.12 ± 0.02, "2–4×" is the honest range.

## Author response to the v1.1 re-check (Claude, the author)
S1 completed in RB4 v2.3 §3.1: items 3–4 restricted to λ ≥ 0 (t ∈ [0, 1/κ) for κ > 0), with the t₀ < 0 endpoint case and
the reviewer's counterexample cited; the λ = −1/κ (L_⊥) limit kept as the unrestricted statement. §4c: differences ≤ 0.02
reported as not distinguishable from 0; "RM-measured change, not necessarily a quality cost"; body-block increases noted.
