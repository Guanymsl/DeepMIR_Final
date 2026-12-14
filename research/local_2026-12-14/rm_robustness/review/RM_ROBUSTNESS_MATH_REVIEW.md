VERDICT: MAJOR ISSUES

Independent review (separate agent, did not write the note). Scope: RM_ROBUSTNESS.md §0–§3, code/amplification.py, code/minimax_weights.py,
results/*.json, against tnft/credit.py, tnft/objective.py, scripts/train.py, scripts/weekend_worker.py (A3/A6/A6_perm definitions) and MATH_PHASE4 U1/U1′.
Short version: the RB2 algebra and the RB3 KKT are correct in their idealised models, and the §0 numbers reproduce from the JSON (tiny rounding
differences only). But the verbal reading of RB2 is not what the formula says, RB1 is missing a needed assumption, RB3 is applied to the wrong
object, the direction test comes almost entirely from one feature, and the A6 − A6_perm decomposition rests on one training seed.

## Findings

**F1 [MAJOR] RB2: the formula is right, but its reading (§0.3, §2 corollary (a), prediction (i)) is wrong.**
- Derivation from the code. credit.py L55–77 and L121–126, with uniform q: local_ik = (r_ik − r̄_i· − r̄_·k + r̄_··)/(σ̂+1e-4). The per-frame
  advantage is a_ik = ag_i + λ·local_ik, and nft_loss averages over frames (common 1/T). Let J_mk := E[r_m s_k] (s_k = score part of latent window k).
  Then E[A3] ∝ (1/T)·1ᵀJ1, E[L] ∝ tr J − (1/T)·1ᵀJ1 = Σ_k[J_kk − (1/T)Σ_m J_mk]. That is the stated formula, including the sign and the 1/T
  term. A compact equivalent: **E[A6] = (1−λ)·E[A3] + λ·tr J**.
- The same operator acts on q: E[A6] − E[A3] = λ[Δ(J^q) + Δ(J^b)] with Δ(J) = tr J − (1/T)1ᵀJ1. Δ measures how much of the reward–score coupling
  sits on the diagonal (locality). It does not measure how non-uniform the bias is over time.
  Counterexample to the gloss: a bias of constant size that each second produces from its own audio (J^b = gI, e.g. "each second rewards its own
  noise or loudness") gives Δ = (T−1)g, which is maximal amplification, although the bias is "temporally uniform".
- Corollary (a) holds only for b_k(x) ≡ b̄(x) (identical rows of J^b: every bin outputs the same clip-level number). The "overall loudness" example
  does not satisfy this for a per-second RM with 5 s pooling (E1). E3's whole-clip noise bias is also per-second local, so RB2 predicts A6 amplifies it.
- Under strict locality for both q and b (Θ_0, the U1 model): A6 = (1−λ)A3 + λT·band0, so E[A6] = (1+λ(T−1))·E[A3]. That is the same direction
  with a larger step, and no tilt toward bias. A6 tilts toward bias only if the bias coupling is more diagonal than the quality coupling:
  tr J^b / 1ᵀJ^b1 > tr J^q / 1ᵀJ^q1. The data fit "RM tail bias is more local than true quality". RB2 alone does not explain §0.1–0.2,
  because this assumption is added and not measured.
- Corrected statement: "In the linearised, unsaturated model, A6 adds λ[tr J − (1/T)1ᵀJ1] to A3 for every reward component. It shifts the expected
  update toward the RM bias iff the bias's diagonal (same-window) share exceeds that of true quality. It is immune to biases that are identical
  across bins (b_k = b̄(x)). It is not immune to biases that each bin produces locally, even if their size is uniform over time."
- Prediction (i) should read: "if R1's bias coupling is less local relative to its quality coupling, the A6 − A3 DI gap should shrink". It should
  not depend on whether the bias is "more uniform in time".

**F2 [MAJOR] RB1: an assumption is missing, the normalisation is off, and the list of departures is inconsistent.**
- Normalisation. The U1/U1′ estimand is (1/T)Σ_{k,m}Σ_{r_k s_m} = ∇E R with R = clip mean (credit.py L55). RB1's "∇E Σ_k r_k" is T times larger.
  Under the code's scaling, A3's exposure is ∇E b̄.
- The U1 class is unbiased only on Θ_B (Cov(r_k, s_m) = 0 for |k−m| > B). For a member δ_c:
  E_b(δ_c) = (1/T)Σ_in-band D^b + Σ_out-of-band c_km·D^b_km.
  This is the same for all members **iff the bias also lies in Θ_B**. A 5 s pooled RM plus a decoder with global attention can couple outside the
  band. In that case the choice of credit does change the expected bias exposure.
- Band credit is a member of the class (U1′: c = 0), so listing it as a departure contradicts U1′. On Θ_0, A6 is also a member up to the scalar
  1+λ(T−1).
- Further assumptions to state:
  (i) samples in a group are iid and E[s_m] = 0;
  (ii) Σ_m s_m equals the true score. NFT uses a flow-matching/ELBO surrogate, and log p of a globally attending DiT does not factor over latent
  windows, so ∂_m E f has to be defined as E[f·s_m];
  (iii) the credit is linear (no σ̂, no clip);
  (iv) b ∈ Θ_B;
  (v) the result concerns the one-step expected update. "只影響變異" (only variance changes) does not hold for the trajectory, because of gradient
  clipping, non-convexity and KL.

**F3 [MODERATE] RB2 versus what A6 actually runs.**
- What the code does for A6: method double_centered, mapping 'clip', λ = 1, adv_clip = 5, G = 4, normalisation 'global'.
  - credit is routed with frame_map 'segment', so B = 0 holds for routing (correct);
  - at θ = θ_old the NFT gradient is ∝ (2w−1)/d_i × the per-frame denoising gradient, where d_i is a detached per-sample denominator
    (objective.py L29–34).
- How RB2 must be qualified:
  (a) A6 = A3 + λL holds in advantage space, but in weight space only when unsaturated. E4 saturation is 1.6–2.3% (small, concentrated in the
  tail). A3 never saturates (|ag| ≤ √3).
  (b) With fixed-scale credit, finite G only gives the common factor (1−1/G). G → ∞ is needed only to replace σ̂ (std of 4 clip means, which depends
  on the same samples) with a constant.
  (c) Weighting by 1/d_i breaks Σ_i a_i = 0.
  (d) Gradient-norm clipping at 1.0 makes direction, not magnitude, the operative quantity. I did not check whether it was active.
- Fix: label RB2 as a property of the linearised, unsaturated, fixed-scale first-order update.

**F4 [MINOR] Corollaries (b) and (c).**
- (b): if J^b is diagonal on S, the amplification is λ(1−1/T)Σ_{k∈S}∂_k E b_k. The factor (1−|S|/T) needs J^b to be constant on the block S×S,
  with ∂_S E b_S := Σ_{k∈S}∂_k E b_k. E1 (±2–3 s spread) supports the block model, but the note should say this is the assumption.
- The figure "0.8λ" is relative to Σ_S, not to A3. Relative to A3, the A6 exposure on this bias is 1+λ(T/|S|−1) = 5 (block model) or
  1+λ(T−1) = 30 (diagonal model). Report that ratio instead.
- (c) is correct. The local term is exactly 0 in expectation over the per-update uniform permutation (one π per group), not "≈ 0", and the
  permuted credit is still double-centred.

**F5 [MAJOR] RB3: the maths is correct, but it is applied to the wrong object.**
- Verified correct:
  - the worst case over independent boxes is Σ[(1−ω_k)M_k + ω_kβ_k], for β, M ≥ 0;
  - restricting ω to [0,1] loses nothing (going outside raises both bias and variance), so this is the minimax linear estimator;
  - R is strictly convex (square of an affine function plus a positive-definite quadratic);
  - ω_k = clip(nS(M_k−β_k)/v_k, 0, 1) at the fixed point S is necessary and sufficient, and unique;
  - numerical KKT error is 1.5e-15.
- The model assumes window noise is independent across windows. E1 shows correlation over ±2–3 s, so the variance term should be ωᵀVω/n.
- Mismatch: in the model, ω_k = 0 drops window k from the estimate of Σθ, both its signal and its bias. A6-R multiplies only the local credit, so
  the tail reward and its bias still enter through ag (the A3 part). That fixed floor, (1/T)1ᵀJ^b1, cannot be removed by any ω.
  As written, RB3 is a result about **aggregation weights** (R0-tw, body-only, E3), not about local-credit multipliers. Either relabel it, or
  re-derive it with the A3 term held fixed.
- Calibration:
  - The ρ grid is not computed from the edit numbers by any stated formula, and RM and PQ are in different units. A sign reversal along an edit
    direction shows only β > |θ| along that direction, not β ≥ M.
  - ρ = 1 is the analytic boundary (ω = 0 without any numerics), so 162 of the 243 configurations are 0 by construction. The bang-bang pattern comes
    from the model (nSM/v ≫ 1 under an arbitrary v/M unit match), not from data.
  - The claim "β/M ≤ 0.7 → 0.98–1" is extrapolated beyond the grid and is not monotone: I get 0.92 at ρ = 0.
- §0.4 "可證明的穩健修正" (provable robust correction) should become "a minimax aggregation weight in a stylised worst-case model".
- Citations (from memory; verify): Donoho (1994, Ann. Statist. 22:238–270) fits (minimax affine estimation of a linear functional over a convex
  symmetric set; RB3 is a special case). Armstrong–Kolesár (2018, Econometrica 86:655–683) fits for bias-aware inference. Closest match:
  Armstrong–Kolesár (2021, Quantitative Economics), "Sensitivity analysis using approximate moment condition models".

**F6 [MODERATE] The direction test (amplification.py L101–112, §0.2) is almost a one-feature test.**
- last1_rel_db supplies 93–94% of the squared norm of the standardised A6 − A3 and A6 − A6_perm shifts, and 77–97% of each edit vector. A cosine of
  0.90–0.98 therefore says little more than "both remove the fade-out".
- last1_rel_db is bimodal:
  - A0/A3/B1/A6_perm: median ≈ −43 dB; ≤ 2.5% of clips are within 10 dB of the body;
  - A6: median ≈ −1 dB; 88–93% of clips are within 10 dB of the body.
  Report these proportions rather than "+38.8 dB", which is mostly the fade depth of the base model.
- The Audiobox+MuQ-only variant reproduces from the JSON means (A6 − A0: 0.26–0.47; A3 − A0: −0.81 to +0.67). But:
  - it is not in the code or the JSON and has no CI;
  - in that subspace A6_perm − A3 scores +0.73/+0.65/+0.44 on three edits, higher than A6, and A6 − A3 is ≈ 0 for repeat10. So the subspace picks up
    generic Audiobox degradation, not an RM-specific direction.
- "A6_perm 約為 0 或負" is not accurate for A6_perm − A3: +0.32 [+0.02, +0.52] on pink noise.
- The cosine bootstrap resamples only the arm side; the edit vector and the SDs are held fixed, so the CIs are too narrow.

**F7 [MODERATE] How far the §0.1 inference reaches.**
- A6_perm exists only for training seed 45 (amplification.py docstring; manifest). The "temporal alignment" decomposition is therefore one pair of
  runs.
- The prompt-bootstrap CIs are conditional on the trained checkpoints (40 prompts × 1 generation each) and exclude training-seed variance. A6 − A3
  has 2 seeds.
- Given the size of the effect, the qualitative conclusion is plausible. Still, label the CIs as conditional, and write "consistent with an
  alignment effect (one seed)".
- There is no multiplicity control over 12 contrasts × ~20 outcomes, and §0 reports selected highlights.
- Audiobox and MuQ are not human ratings, and Audiobox PQ may itself penalise endings that do not fade (a second proxy bias).

**F8 [MINOR] Numbers and wording (checked against rm_amplification.json).**
- Matches: A6 − A3 PQ (both seeds); A6 − A6_perm last1/trailing silence; A6_perm − A3 RM −0.095, PQ −0.069, DI −0.117; H1 values +0.548/+0.630 (an
  exact difference of the A0-referenced DIs).
- Rounding drift (regenerate from the JSON):
  - s45 RM CI upper is +0.147, not +0.145;
  - s42 RM upper is +0.063;
  - A6 − A6_perm PQ CI is [−0.508, −0.126];
  - A6 − A6_perm DI lower bound is +0.45.
- "RM 分數相同" (identical RM scores) → "無可偵測差異 (CI ±0.1–0.13)" (no detectable difference).
- A3 is not tail-neutral: tail RM +0.62/+0.53 and trailing silence −0.5 s versus A0.
- The docstring calls DI_z "proxy-independent". It is an RM-versus-PQ divergence, scaled by the A0 between-clip SD.
- §3 body range is −0.013 to +0.049. §2 A3 − A0 DI is 0.28/0.42.
- NaN handling: flatness_end is dropped per outcome (≤ 6/40, missing in a way that carries information), and n is not printed in the tables.

**F9 [MINOR] §6 step 2.** The audio-domain counterfactual audit measures the RM's Jacobian with respect to audio. Δ(J) needs the reward–score coupling
through the generator, so it should be estimated from per-window LoRA gradients (the Phase III real-gradient data) or from per-window latent
perturbations.

## Suggested §0 wording
- 0.1: 「REAL(2 個訓練 seed;A6_perm 只有 s45):A6 在 88–93% 的 clip 取消結尾淡出(其他臂 ≤2.5%),RM 尾段 +0.56/+0.88,平均 RM 與 A3 無可偵測差異,
  Audiobox PQ 低 0.42/0.38。CI 只含 prompt 抽樣，不含訓練隨機性;A6−A6_perm 為單一 seed。」
- 0.2: 「與 4 種 RM 偏好編輯的 cosine 0.90–0.98,約 94% 來自 last1_rel_db 單一特徵(取消淡出);只用 Audiobox+MuQ 時為 0.26–0.47,且無法與 A6_perm−A3 區分。」
- 0.3: 「RB2(線性化、未飽和):A6 對品質與偏差一視同仁地加上 λ[tr J − (1/T)1ᵀJ1];只有當 RM 偏差的 reward–score 耦合比真實品質更局部時才偏向偏差。
  對各 bin 相同的整段偏差免疫，對逐秒局部產生的偏差不免疫。」
- 0.4: 「簡化 worst-case 模型下的 minimax 聚合權重;尚未推廣到 local credit 乘數。」

## Not verified
- Whether gradient-norm clipping was active in the 2560 runs, and the actual saturation and σ̂ values: the training logs are not available locally.
- Per-window score correlations (J off-diagonals): no gradient data were inspected.
- The audio itself, the caches beyond loading them, prompt selection, the citations' exact content, the §4/§5 compute plan and synthetic claims.
- I re-ran no bootstrap. Cosine subsets and the last1_rel_db distribution were recomputed from the JSON and the caches.

## v2 re-check
V2 VERDICT: MINOR ISSUES

v2 fixes F1–F7, and the RB1/RB2/RB3 statements are now correct as stated. Checked against the two JSON files: fade-removal shares
(92.5/87.5% vs ≤ 2.5%) and paired differences; A6 − A3 body RM −0.18/−0.19 (CIs < 0) and tail RM CIs; evaluator-only cosine +0.52 to +0.66
(CI lower bound 0.339); shift norms 1.60/1.37/0.25/0.15; compute 6 runs × 55–95 min ≈ 450 + 30 = 480 GPU-min.

Remaining problems:
1. [MODERATE] R0-body is not defined precisely enough to test H2 and prediction (ii).
   - In credit.py the double-centred local credit starts from raw r: local = (r − R)/σ̂. Only the row centring uses q.
   - So if the tail is "dropped" by giving it zero aggregation mass while its mask stays True, the tail RM still drives A6's local credit on the tail
     frames. The R0-body arm would then still optimise the tail.
   - Pre-register one of two implementations: mask the tail bins (tail frames then leave the NFT loss in every arm), or replace the tail rewards.
     Add a unit test that tail local credit is 0.
2. [MINOR] H-loc measurement.
   - D1's Ĵ measures J^RM = J^q + J^b, not J^b. Restate H-loc as "locality of J^RM is greater than locality of J^eval".
   - Compare at the same time resolution: MuQ uses 10 s windows, so pool the RM to the same windows first.
   - J entries are vectors in parameter space, so the ratio tr J / 1ᵀJ1 needs a projection onto a common direction (e.g. the unit-credit d_ib
     projections). The tilt condition also assumes the projected sums are positive. Say both.
3. [MINOR] Correction to my own review: "saturation concentrated in the tail" was my inference. E4 reports only overall rates of 1.6–2.3%. Delete it
   from §2 or verify it from the E4 replay.
4. [MINOR] §0.2.
   - The positive cosines for A6_perm − A3 and B1 − A3 (+0.44 to +0.81) hold only for the 3 noise edits (repeat10: −0.57, −0.29). Shifts with norm
     0.15–0.25 give unstable cosines (CI lower bounds 0.01–0.22), and the shift norms have no CI.
   - A larger evaluator-space shift shows that A6 lowers the evaluator scores more. It does not show the shift is RM-specific; the RM-specific evidence
     is fade removal plus tail RM up and body RM down. Suggested heading: 「A6 沿同一退化方向走得遠得多;RM 特異證據是取消淡出與尾段↑/body↓」.
5. [MINOR] §0.3 cites E1 and the tail edits as support for local RM bias. These show the RM is local in the audio domain. That is only indirect
   evidence that J^b is local in the score domain, because the generator uses global attention. Write 「間接相符」 (indirectly consistent).
6. [MINOR] §3 dropped the caveat about correlated window noise. With noise correlated over ±2–3 s (E1) the variance term is ωᵀVω/n. Add it back.
7. [MINOR] §5 hypotheses.
   - H1 was observed at 2560 samples, but the factorial runs 1280. Call it a replication at a different budget.
   - H2 must say which RM defines DI under R0-body. I suggest the R0 30 s mean for every cell, with body-only as a secondary measure.
   - H3: non-inferiority at −0.1 PQ with 40 prompts × 1 seed is underpowered. The observed A6 − A3 PQ CI half-width is about 0.13–0.18, and the CI
     covers prompts only. Make the s43/s44 seeds part of the decision rule.
8. [MINOR] §4: "A6 over-optimises most under E3" also depends on how local the true-quality coupling is in that synthetic environment, i.e. H-loc
   applied to the synthetic setting. State that condition.

Not re-verified in v2: the D1/D1b design details, §6, and whether the v1 superseded file is marked as such everywhere it is cited.
