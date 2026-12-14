VERDICT: MAJOR ISSUES
Reviewer: independent Claude agent (Claude Opus 5.5). Not Codex, not the author.
Scope: RB8_DIVERSITY.md, code/rb8_check.py, results/rb8_check.json; context RM_ROBUSTNESS.md §2 (Lemma RB2), local_eval_2026-12-14/BENCHMARK_2560_RESULTS.md (cited in the note as `local_eval/...`), local_eval_2026-12-14/results/diversity_ci.json, local_eval_2026-12-14/results/benchmark_summary.json.
Summary: The algebra of Proposition RB8 (a)–(c) is correct inside the fixed-σ Gaussian toy, given a few unstated non-degeneracy conditions. Two interpretive claims are wrong. First, the headline restates condition (c) as "the bias is more local than quality", which the formula does not say. Second, the "fingerprint" claim does not carry over to the diversity estimator actually used, because the toy fixes σ and so rules out the channel that dominates that estimator. The quoted 2560 numbers are correct.
Counts: MAJOR 2, MINOR 6, STYLE 4.

## Verified correct
- (a) J_c is −½(β + m_q α_q + m_b α_b)‖μ‖² + linear terms. If that coefficient is positive, the stationary point is the stated μ*_c. The Gaussian part is exact: E‖x − m‖² = ‖μ − m‖² + dσ². With fixed σ, KL(N(μ,σ²I) ‖ N(μ⁰,σ²I)) = ‖μ − μ⁰‖²/(2σ²), so the quadratic anchor is exact in the toy, with β = β_KL/σ².
- (b) If μ⁰_c = m_c, then μ*_c = κ m_c + (1 − κ) m*. Centring gives D = κ² D⁰, with D⁰ = tr Cov_c(m_c). With α_b = 0 we get κ = 1.
- (c) For α_b > 0: κ_A6 < κ_A3 ⇔ m_b α_b/(β + m_q α_q) > α_b/(β + α_q) ⇔ m_b(β + α_q) > β + α_q m_q. The right-hand side is the weighted average of 1 and m_q, with weights β and α_q. As β → 0 the condition becomes m_b > m_q, which is ℓ_b > ℓ_q for λ > 0, the RB2 condition.
- RB2 mapping: under S (J_km = W_km g) and with the same constant in "E[A3] ∝ (1/T)1ᵀJ1" and "E[A6] = (1−λ)E[A3] + λ tr J", E[A6]/E[A3] = (1−λ) + λ T trW/1ᵀW1 per component. Fully local (W diagonal) gives ℓ = T. Fully global (identical rows, W = 1wᵀ, as in RB2 corollary (a)) gives ℓ = 1.
- Re-running `python code/rb8_check.py <scratch>.json` reproduces results/rb8_check.json bit-for-bit (all four fields). The numbers in §2 (1.8e−15, 8.4e−16, 100/100, 2.2e−16) match.
- The 2560 numbers in §0 item 3 match diversity_ci.json and BENCHMARK §2: A6 − A3 = −0.160 [−0.210, −0.117] (s42) and −0.128 [−0.174, −0.084] (s45), permutation p = 0.0005. A3 vs base: PQ +0.17 [+0.08, +0.27] / +0.13 [+0.01, +0.28]. Diversity A0 − A3 = −0.012 [−0.042, +0.017] / +0.006 [−0.019, +0.029]. A6 − A3 PQ is −0.42 / −0.38 (RM_ROBUSTNESS §0.1).
- Not verifiable by this reviewer: the 640-sample dev-panel numbers (−0.264 [−0.320, −0.201]; 0.25 vs 0.52). They are not in the files listed above.

## Findings

1. **MAJOR — §0 item 1 (line 4) gets condition (c) wrong in words.**
   - The formula is right. The paraphrase "與 prompt 無關的成分比 prompt 相關的成分更局部,並且超過 KL 錨點造成的門檻" (a conjunction of two conditions) is not what the formula says.
   - The threshold (β + α_q m_q)/(β + α_q) lies between 1 and m_q. So "bias more local than quality" (m_b > m_q) is:
     - not necessary when m_q > 1, which is the realistic case for ℓ_q ≥ 1 and λ > 0;
     - not sufficient when m_q < 1.
   - Counterexamples (β = α_q = α_b = 1, aligned reference):
     - equal locality, m_q = m_b = 2: D_A6/D_A3 = 0.81 (compresses);
     - bias less local than quality, m_q = 3, m_b = 2.5: ratio 0.852 (compresses).
   - The check's own random draws contain 4 compressing trials with m_b < m_q.
   - With m_b = m_q = m > 1 the condition reduces to m > 1. That is only "A6 acts like a larger reward scale, or a weaker KL". So a diversity drop under A6 is not evidence for H-loc. Only in the β → 0 limit does locality alone decide.
   - Fix: replace item 1's condition sentence with
     「條件是 m_b 超過 1(KL 錨點)與 m_q 的加權平均(權重 β、α_q)。m_q ≥ 1 時，「偏差比品質更局部」是充分但非必要條件:等局部(m_b = m_q > 1)也會壓縮，這部分只是 A6 等效於較強的獎勵 / 較弱的 KL。只有 β → 0 時條件才只取決於局部性。」
   - Also add to §4 that a diversity drop does not identify H-loc.

2. **MAJOR — The "fingerprint" claim (§0 item 2, §0 item 3 last bullet, §4 bullets 1–2) does not apply to the REAL estimator.**
   - (i) What the estimator measures:
     - The REAL metric is the mean pairwise MuQ cosine distance, one clip per prompt (`eval_std/diversity_ci.py`).
     - For unit vectors, 1 − cos = ½‖u − v‖². So E[metric] = ½·mean_{c≠c'}‖ū_c − ū_c'‖² + mean_c tr Cov(u | c), that is, between-prompt spread plus within-prompt variance.
     - RB8's D is only the first term, and σ is fixed by construction.
   - (ii) Free σ breaks it, even in the same toy:
     - Let σ be free and use the exact Gaussian KL. Then σ*² = σ₀² β/(β + m_q α_q + m_b α_b), and μ* is unchanged from (a). I checked this numerically: BFGS matches the formula to 1e−9.
     - With α_b = 0 and an aligned reference, D is unchanged. But the within-prompt variance ratio A6/A3 = (β + α_q)/(β + m_q α_q) < 1 whenever m_q > 1.
     - So amplifying quality alone lowers the estimator that was used. "只有 prompt 相關成分時多樣性不變" holds only for D, not for the metric reported.
   - (iii) The data point the same way:
     - For the base model (same model, same prompts, different generation seed), the same-prompt distance is 0.410 (benchmark_summary.json, floor_A0). The across-prompt distance is 0.467 / 0.480.
     - So the between-prompt part is only ≈ 0.06–0.07, about 13–15% of the metric.
     - If A3's within-model same-prompt distance is close to the base value (A3 ≈ A0 on diversity), A3's between part is ≈ 0.06–0.07. That is smaller than the observed A6 − A3 drop of 0.128–0.160.
     - So most of the drop cannot come from between-prompt contraction of means, which is the only mechanism in RB8. It must involve lower within-prompt variability (or a joint collapse).
     - Caveat: the A3/A6 same-prompt values 0.419 / 0.298 come from different training seeds, so they only upper-bound the within-model distance. The within-model distance for A3/A6 was not measured.
   - (iv) Embedding space:
     - D lives in policy-mean space, and MuQ sees only some directions.
     - The note's own data show A3 raising a prompt-independent quantity (PQ +0.17 / +0.13) with no detectable change in diversity. So "no diversity drop" cannot certify that no prompt-independent component was optimized.
   - Fix:
     - (a) State the fingerprint as a toy statement about between-prompt spread of means with σ fixed. Add the σ-free result to §2 or §3.
     - (b) For REAL, generate ≥ 2 clips per prompt per model. Report between = across − same-prompt (same model), with a prompt-bootstrap CI. Apply the fingerprint reading only to that component.
     - (c) Reword §0 item 3 to say the observation is consistent with RB8 but equally consistent with within-prompt collapse caused by amplified prompt-dependent reward.
     - (d) In §4, base the monitoring rule on the between-prompt component.

3. **MINOR — Proposition (b)–(c) needs explicit non-degeneracy conditions.**
   - Existence and uniqueness need β + m_q α_q + m_b α_b > 0.
   - "D 隨 m_b α_b 嚴格遞減" needs D⁰ > 0 and β + m_q α_q > 0.
   - The "⇔" in (c) needs:
     - α_b > 0. At α_b = 0 both κ equal 1, while the right-hand inequality can still hold, so "⇐" fails.
     - D⁰ > 0. Otherwise both D are 0.
     - β + m_q α_q ≥ 0, so that κ_A6 ≥ 0 and the order of κ matches the order of κ². This can fail because ℓ is unbounded below; see #4.
   - At β = 0 with α_q m_q = 0, the threshold is 0/0.
   - Fix: add 「設 α_b > 0、D⁰ > 0、β + α_q > 0、β + m_q α_q > 0」 to (b)–(c).

4. **MINOR — §1 does not say that ℓ is unbounded in general.**
   - ℓ = T trW/1ᵀW1 equals T or 1 only at the two endpoints.
   - Given 1ᵀW1 > 0, ℓ ≤ T holds exactly when the off-diagonal sum is ≥ 0. ℓ ≥ 1 holds if W is PSD, since 1ᵀW1 ≤ Tλ_max ≤ T trW.
   - Entrywise-nonnegative W with a weak diagonal gives ℓ < 1 (zero diagonal gives ℓ = 0, so m = 1 − λ).
   - If 1ᵀW1 ≤ 0, ℓ is undefined or negative, and the multiplicative form breaks: the A3 update for that component is zero or reversed, while A6 still has λ trJ.
   - This matters for the real model. D1 reports the tail window as locally positive but negatively coupled to the body (RM_ROBUSTNESS §0 item 6), which pushes ℓ_b above T or makes it undefined. On trained A3, A3's mean gradient is undetectable while A6's is detectable.
   - Fix:
     - State "W 非對角和 ≥ 0 且 PSD ⇒ ℓ ∈ [1, T];一般情況 ℓ 無界".
     - Parametrize the toy by per-arm effective weights instead: a^A3 = α·1ᵀW1/T and a^A6 = α[(1−λ)1ᵀW1/T + λ trW]. Condition (c) becomes a_b^6/(β + a_q^6) > a_b^3/(β + a_q^3), with no division by 1ᵀW1.

5. **MINOR — §1 "與 RB2 的連結" turns RB2's single-step statement into a fixed point.**
   - RB2 assumption (v) covers only the single-step expected update.
   - Using μ* as A6's endpoint needs two more things:
     - S holds along the whole trajectory with θ-independent W^q and W^b, so ℓ is constant and the m-weighted field is the gradient of the effective objective;
     - the run converges to it, with no saturation or clipping.
   - Fix: list both as explicit assumptions in §1 and in §3 bullet 2.

6. **MINOR — The assumption that β does not depend on credit is load-bearing but buried (§1 last bullet).**
   - In the real pipeline, each arm's advantage is σ̂-normalized (RB2 gap list). That rescales reward against the KL differently per arm, which amounts to an arm-specific β.
   - General condition (α_b > 0): κ_A6 < κ_A3 ⇔ m_b > (β_6 + α_q m_q)/(β_3 + α_q).
   - Fix: make it a named assumption, quote the general formula, and mention it in §3. Also note that the quadratic KL is exact in the toy, so 「近似」 applies only to the real model.

7. **MINOR — The numerical check tests (c) only weakly.**
   - Of the 100 aligned trials, 97 satisfy the condition and only 3 do not (margins −2.40, −1.36, −0.14). The smallest |margin| is 0.14.
   - The ranges m_q ∈ [1, 5] and m_b ∈ [1, 30] exclude m < 1 and β = 0. The filter `ab > 1e-9` does nothing, because ab ~ U(0, 2).
   - Both "contracts" and "cond" are computed from the closed form; gradient ascent validates only (a). So the (c) agreement is an algebra-consistency check.
   - The quality-only check gives κ ≡ 1 identically, so it is exact trivially.
   - Fix:
     - Sample m_b = thr·(1 ± U(0.01, 0.5)), with ≥ 50 trials on each side.
     - Add m_q < 1 cases and equal-locality m_b = m_q > 1 cases (these document #1).
     - Add an α_b = 0 case to show the iff needs α_b > 0.
     - Compute spreads from the gradient-ascent output.
     - Report the side counts in §2 (e.g. "97 符合 / 3 不符").

8. **MINOR — The model does not imply the falsifiable prediction (§0 item 4) as stated.**
   - R0-body × A6 brings D back to the A3 level only if every prompt-independent component with m above the threshold lives in the replaced tail window.
   - Body components such as the generic quality behind A3's PQ gain would still compress through the equal-locality route in #1.
   - With σ free (#2), amplified body quality shrinks within-prompt variance even at α_b = 0.
   - The comparator is also unclear: A3 under R0 or under R0-body?
   - Fix: state the extra assumption and name the comparator(s). Say that non-recovery falsifies RB8 only when measured on the between-prompt component.

9. **STYLE — Notation.**
   - 「J^q = g_q w_qᵀ」 reads as an outer product of two vectors, but ℓ uses trW of a T×T matrix. Write J^q_km = W^q_km g_q.
   - D⁰ is never defined. Define D⁰ = tr Cov_c(μ⁰_c).
   - Say that the m-ratio needs the same positive constant in RB2's "∝" for A3 and in its tr J term.
   - The two 「平均」 in (b) are different averages. Write μ̄* and m̄.

10. **STYLE — §3 bullet 3 (non-aligned reference).**
    - With α_b = 0, μ* = (1−t)μ⁰ + t m, so D(t) = (1−t)²D⁰ + t²D_m + 2t(1−t)C, where C = tr Cov(μ⁰_c, m_c).
    - D(t) can dip below both endpoints, so 「往 m_c 的分散程度移動」 is not exact.
    - Also say explicitly that A6 with m_q > 1 pushes t toward 1. So with D_m < D⁰, A6 can compress diversity without any prompt-independent component.

11. **STYLE — Wording around the REAL numbers.**
    - p = 0.0005 is the floor 1/(B+1) for B = 2000. Write 「p = 0.0005(B = 2000 的下限)」.
    - 「A3 相對 base 多樣性不變」 should be 「無可偵測差異」, with the A0 − A3 CIs.
    - Check that `fairness_panel/DEV_PANEL_ATLAS.md` actually contains the 640-sample numbers.

12. **STYLE — Novelty statement (§4 last bullet).**
    - The statement is already modest, but part of (c) is known. In the equal-locality case it is the standard tradeoff "stronger reward or weaker KL ⇒ less diversity". Shrinkage toward a shared quadratic attractor is elementary.
    - Only the mapping from the per-component multiplier to the locality ratio ℓ (via RB2 under S) is possibly new.
    - The search was at abstract level only. Write 「未查到前例(僅摘要層級搜尋)」 rather than asserting the content is new.

## Author response (Claude, 2026-12-14)
- MAJOR 1 accepted: §0 item 1 now states (c) as "m_b above the weighted average of 1 and m_q"; equal locality also compresses; a diversity drop is stated not to identify H-loc (§0, §4).
- MAJOR 2 accepted: the free-σ result is added as (d) and checked numerically; the fingerprint claim is retracted for the real estimator; §0 item 3 now says most of the observed drop must involve within-prompt collapse, with your between/within numbers; measuring the between-prompt part needs ≥ 2 clips per prompt (listed as future data). The monitoring rule in §4 is withdrawn (no evidence that diversity leads PQ; added the 1280 vs 2560 timing data).
- MINOR 3–8: non-degeneracy conditions added; ℓ range (PSD + nonnegative off-diagonal ⇒ [1, T]; unbounded otherwise) and the effective-weight parametrisation stated; the fixed-point and θ-independence assumptions listed; (c′) with arm-specific β added; rb8_check.py rewritten (balanced 60/60 sides incl. m_q < 1, equal-locality cases, α_b = 0 case, spreads from gradient ascent, free-σ BFGS check); the R0-body prediction now states that the toy does not decide it, names both comparators, and explains what H5b discriminates.
- STYLE 9–12: notation J_km = W_km g, D⁰ defined, μ̄*/m̄; the non-aligned-reference bullet was removed rather than repaired (not needed for v1.1); p = 0.0005 marked as the B = 2000 floor; "no detectable difference" wording; novelty restated as "not found in an abstract-level search", with the equal-locality case identified as the known reward-vs-KL tradeoff. The 640-sample panel numbers were moved out of RB8 (they will appear in DEV_PANEL_ATLAS with their source file).
