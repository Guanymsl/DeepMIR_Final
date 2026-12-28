# Study 1: group size G (research record)

Status 2026-12-15: sections 1–9 and 12 are done. Sections 10–11 are pending because they need the new team RM.
Compute: local CPU only, fixed seeds. The school CPU cluster could not be reached, so nothing ran there. No GPU was
used.
Tags: [PROVEN] [STANDARD RESULT + cite] [HYPOTHESIS] [SYNTHETIC] [REAL-DATA old RM] [NEGATIVE] [INCONCLUSIVE].
Shared library: `../study2_shrinkage_advantage/advlib.py`, which imports `../../math/estimators/estimators.py`.
**Timing at G ≠ 4 for 10-s clips is EXTRAPOLATED until the GPU test in section 9 is run.**

## 1. Research question

For G ∈ {2, 4, 8, 16, 32} rollouts per prompt (10-s clips, whole-clip reward, NFT A3 / DDPO A1):
- How do the advantage-estimation error and the gradient efficiency depend on G?
- Which G is best under (a) a fixed rollout budget (G × prompts per update = constant) and (b) a fixed GPU-minute
  budget, using a cost model fitted to real timings?
- How does G interact with the number of optimizer updates, gradient accumulation and prompt coverage?

Non-goal: claiming the optimal G for formal RL. That needs training with the new RM.

## 2. Literature review (citations checked by WebSearch on 2026-12-15 unless marked [UNVERIFIED])

Already known:
- Critical batch size and gradient noise scale: McCandlish et al. 2018 (arXiv 1812.06162). Below the noise scale,
  extra samples per update are nearly as useful as extra updates.
- Adam's square-root learning-rate scaling with batch size: Malladi et al. 2022 (NeurIPS; arXiv 2205.10287).
- Group-based policy gradients use G as a hyperparameter: GRPO (Shao et al. 2024, arXiv 2402.03300); RLOO
  (Ahmadian et al. 2024, arXiv 2402.14740); Kool et al. 2019 (ICLR workshop).
- 2-GRPO (Wu et al. 2025, arXiv 2510.00977) argues that G = 2 suffices.
- DAPO (Yu et al. 2025, arXiv 2503.14476, NeurIPS 2025) uses dynamic sampling.
- GVM-RAFT (Yao et al. 2025, arXiv 2505.02391, NeurIPS 2025) allocates samples per prompt to reduce gradient variance.
- IsoCompute Playbook (arXiv 2603.12151): the compute-optimal number of rollouts per prompt grows with the budget,
  then saturates. Only the abstract was checked.
- DDPO (Black et al. 2023, arXiv 2305.13301) and DiffusionNFT (Zheng et al. 2025, arXiv 2509.16117) are the base
  algorithms.

Possibly new (not found in the abstracts searched; novelty not established):
(i) The closed-form fixed-budget optimum G* = 1 + √(V_w/V_b) for LOO and its SD-normalised analogue. These are
variants of the standard bias–variance argument, adapted to group baselines.
(ii) The exact law of the current advantage for any G, and the proof that the ±5 clamp is inactive for G ≤ 26.
(iii) The held-out-oracle correction (Lemma S1.4).

## 3. Mathematical formulation

Budget notation: per update, N = B·G rollouts (B prompts × G clips). Total budget N_tot, so there are
U = N_tot/N updates and the run covers N_tot/G prompts.

Gradient model: the projection model of Study 2 (E[S_i | r_i] = b_p (r_i − μ_p) v_p, residual score-noise trace T).
- Between-prompt gradient variance: V_b = tr Var_p(∇J_p).
- Within-prompt per-sample noise: V_w = E[σ_p²] T.
- For the SD-normalised (current) estimator use the standardised analogues V_bZ and T.

Error metrics: per-update MSE against the population gradient; ρ² of advantages (Study 2); ρ²_g of gradients.

Cost model: T_update = c0 + B·G·(t_gen + t_other).
- t_gen = generation time per clip.
- t_other = reward + NFT/DDPO training time per clip.
- c0 = per-update overhead.

## 4. Assumptions

A1. Weak-signal projection model (Study 2, A3). Rewards are i.i.d. within a group.
A2. Per-update MSE is the right proxy for progress per update. This is reasonable for SGD-like dynamics; under Adam
    the effective step depends on the noise level (Malladi et al. 2022), so the proxy is weaker there [HYPOTHESIS].
A3. The 30-s timing logs come from three machines ("lanes") of unknown GPU. Comparisons are lane-matched. 10-s timing is
    measured only for base-model generation (RTX 5070 Ti, 1.484 s/clip); t_other is unmeasured.
A4. The code generates clips sequentially, one seed per call (`scripts/train.py:520-720`). Training runs with
    microbatch 1, so generation time is linear in G unless a batched generator is introduced.

## 5. Derivations

Lemma S1.1 [PROVEN; weak-signal limit] (fixed N, LOO).
- The per-prompt LOO gradient is unbiased: E ĝ_p = ∇J_p.
- Its noise: (1/G²) E Σ A_i² · T = σ_p² T/(G−1), because E Σ A_LOO² = G²σ²/(G−1).
- Averaging B = N/G sampled prompts: MSE = (1/B)[V_b + V_w/(G−1)] = (G/N)[V_b + V_w/(G−1)].
- Minimising over G gives **G* = 1 + √(V_w/V_b)**.
- Exact finite-signal correction: the projection model adds 2E‖∇J_p‖²/(G−1). This was checked by Monte Carlo to 2% in
  `test_loo_mse_formula_by_mc`.
- Interpretation: when prompts differ little in their gradients relative to within-prompt noise, larger G wins at
  fixed N. When prompts differ a lot, more prompts per update win.

Lemma S1.2 [PROVEN; Gaussian; ε = 0] (fixed N, current estimator).
- Per prompt: E ĝ_p = κ_G ∇J^Z_p, and the noise is (1/G²) Σ a_i² T = T/G (since Σ a² = G).
- After the fair rescale 1/κ_G: MSE = (G/N)[V_bZ + T/(G κ_G²)].
- G*_cur = argmin over G of {G V_bZ + T/κ_G²} (`glib.gstar_current`).

Lemma S1.3 [PROVEN] (B = 1 logs identify an upper bound on the signal).
- With B = 1 and the current estimator: E‖ĝ‖² = κ_G² A + C/G, where A = E‖∇J^Z_p‖² ≥ V_bZ and C = T.
- Fitting y(G) = mean squared gradient norm across G therefore gives A_hi ≥ V_bZ, and so
  G*_cur ≥ gstar_current(A_hi, C).
- The gradient noise scale (McCandlish et al. 2018) in clips is B_noise = C/‖g‖² ≥ C/A_hi.

Lemma S1.4 [PROVEN; i.i.d. clips] (held-out oracle correction).
- Scoring advantages of a G-subset against A_ho = r − mean(other 16 − G clips) adds independent noise of variance
  σ_p²/(16 − G) to the oracle.
- Hence ρ²(Â, A*) = ρ²(Â, A_ho)·(1 + 1/(16 − G)).
- Check: on the real pool, mean-centring returns (G−1)/G exactly after correction (`test_heldout_correction...`).

Updates, accumulation and coverage [PROVEN, bookkeeping]:
- At fixed N_tot and fixed N = B·G, U is independent of G. Changing G only moves rollouts between prompts and clips per
  prompt; coverage is N_tot/G.
- At fixed B = 1 (the current config), U = N_tot/G. G = 2 gives twice the updates of G = 4, each noisier, and covers
  twice as many prompts.
- Gradient accumulation over B prompt groups in `train.py` (NFT only) sums loss/(B·G·t). With equal G this is the same
  as averaging per-prompt gradients (Study 4, W1 = W2), so fixed-N comparisons reduce to Lemma S1.1. Caveat: the B > 1
  path applies its own advantage normalisation (`train.py:121-200`). That must be checked before any fixed-N GPU
  comparison.

Cost [REAL-DATA old RM, 30-s; 10-s EXTRAPOLATED]:
- If c0 is small relative to the per-clip cost, GPU time is proportional to rollouts, and "fixed rollouts" ≈
  "fixed GPU-min".

## 6. Theoretical predictions

T1. Advantage quality vs G follows the closed forms:
    - ρ²(mean, A*) = (G−1)/G.
    - ρ²(current, Z*) = κ_G²: 0.318, 0.637, 0.815, 0.907, 0.953 for G = 2, 4, 8, 16, 32.
    - The cost of SD normalisation relative to mean against Z, homoscedastic: 0.637, 0.849, 0.931, 0.967, 0.984.
T2. At fixed N, G* = 1 + √(V_w/V_b). G = 2 is optimal only if V_w/V_b < 1, i.e. when gradients differ more between
    prompts than within them.
T3. With sequential generation, update time is linear in G with a small intercept. So the fixed-rollout and
    fixed-GPU-min rankings coincide.

## 7. Monte Carlo verification [SYNTHETIC]

Closed forms vs Monte Carlo (`closed_forms_G.py` → `results/closed_forms_G.json`, 9 values of G):
- E a⁴ matches 3(G−1)/(G+1); KS p-values for the Beta law are in 0.049–0.98.
- P(|a| > 5) = 0 for G ≤ 26; at G = 32 it is 3.2e-12.
- LOO-SD advantage tails: P(|d| > 5) = 0.153 (G = 3), 0.049 (G = 4), 0.0034 (G = 8), 2.9e-5 (G = 32).
- Rank ρ² runs from 0.318 to 0.897; sign accuracy from 0.75 to 0.943.

Advantage quality vs G: see the Study 2 table. For example, current against A in the calibrated scenario:
0.308, 0.615, 0.787, 0.876, 0.920 for G = 2, 4, 8, 16, 32.

Fixed-N G* (`gstar_mc.py` → `results/gstar_mc.json`; N = 32 rollouts per update; 40k updates; 7 configurations
(D, ρ_w)):
- The grid argmin over G ∈ {2, 4, 8, 16, 32} agrees with the prediction in 6/7 configurations for LOO and 6/7 for
  current.
- The two misses lie on flat stretches: (4, 0.97) LOO, Monte Carlo 8 vs predicted 16, MSE 0.0270 vs 0.0277;
  (4, 0.9) current, 8 vs 16.
- Continuous G* for V_w/V_b = 6.0, 20.3, 53.5, 105, 155, 18, 289: 3.45, 5.50, 8.31, 11.25, 13.44, 5.24, 17.99.
- The predicted MSE levels run high: by 5–17% for LOO, and by up to about 70% for current at G = 2, because of
  coupling. Only the argmin is used.

## 8. Real-data offline verification [REAL-DATA old RM]

(a) Advantage quality on 10-s pools (`real_G_curve.py` → `results/real_G_curve.json`; held-out corrected):

| G | current [95% CI] | mean |
|---|---|---|
| 2 | 0.296 [0.272, 0.318] | 0.500 |
| 4 | 0.601 [0.558, 0.643] | 0.750 |
| 8 | 0.789 [0.743, 0.831] | 0.875 |

- EB_lopo: 0.499, 0.748, 0.873.
- All are consistent with the synthetic calibration: 0.308, 0.615, 0.787.
- All 20 prompts (sensitivity): current 0.299, 0.605, 0.791.

(b) Timing, 30-s logs (`real_logs_G.py` → `results/real_logs_G.json`). G screens: 160 rollouts each, B = 1. Each is
matched to the G = 4 screen of the same lane and seed (40 updates).

| Comparison | median update-time ratio T_G/T_4 | G/4 |
|---|---|---|
| G = 2, lane 0 | 0.546 | 0.5 |
| G = 8, lane 1 | 2.012 | 2 |
| G = 16, lane 2 | 4.010 | 4 |

- Two-point fits: c1 = 2.23, 4.02, 3.95 s per clip; c0 = 0.90, −0.19, −0.05 s per update.
- So update time is linear in G with a negligible intercept (T3 confirmed for the sequential code).
- Per-lane G = 4 screen medians: lane 0 9.8–10.8 s, lane 1 15.9–16.7 s, lane 2 15.7–15.8 s.
- Across all G = 4 updates, the median is 11.78 s for DDPO (n = 1381) and 15.70 s for NFT (n = 73519). Lane mix
  differs, so this is not a like-for-like comparison.

(c) VRAM, 30-s:
- Median peak 8.66, 8.63, 8.60, 8.60 GiB for G = 2, 4, 8, 16 (B = 1). It is flat in G because generation and training
  are per clip.
- The B = 8 × G = 4 path peaks at 8.91 GiB. VRAM does not limit G in the current code.

(d) Gradient-norm scaling, 30-s NFT, B = 1 (Lemma S1.3; gradient clipping at 1.0 is inactive since norms are about
0.01):
- Median norms: 0.0178 (G = 2), 0.0090 (G = 4; 3 lanes, 120 updates), 0.0086 (G = 8, 20 updates),
  0.0062 (G = 16, 10 updates).

| Fit | A | C | Implied bounds |
|---|---|---|---|
| Robust (median²) | 2.1e-5 (95% CI 4.4e-6 to 3.6e-5) | 3.0e-4 | G*_cur ≥ 5; B_noise ≥ 8.4 clips |
| Mean of squares | 8.2e-6 (CI −1.0e-5 to 2.8e-5; includes 0) | 5.4e-4 | G* ≥ 7; B_noise ≥ 19 |

- Upper-bound per-update SNR at G = 4: 0.30 (robust fit), 0.13 (mean fit).
- The mean fit is misspecified: the G = 2 vs G = 16 norm ratio is 3.82, while the model allows at most √8 = 2.83. That
  points to heavy-tailed G = 2 updates. The median ratio is 2.86, consistent with noise-dominated updates.
- [INCONCLUSIVE] The G = 8 and G = 16 screens are short (20 and 10 updates), come from single lanes, and the gradient is
  the NFT LoRA gradient rather than the pure score-function estimator.

(e) Cost model, 10-s, EXTRAPOLATED (`real_logs_G.json` "cost_model_10s_EXTRAPOLATED"):
- t_gen = 1.484 s/clip (sd 0.029, n = 320, base model, 5070 Ti). Scenarios (t_other, c0): low (0.5, 0), mid (1.5, 0.5),
  high (3.0, 0.9).
- B = 1, N_tot = 640: GPU-min at G = 2 vs G = 32 is 21.2 vs 21.2 (low), 34.5 vs 32.0 (mid), 52.6 vs 48.1 (high).
- At the GPU-min of G = 4 (mid), affordable rollouts are 615 (G = 2) to 663 (G = 32). So the fixed-GPU-min and
  fixed-rollout budgets differ by ≤ 4% for G = 2..32 (≤ 8% between G = 2 and G = 32 in the high scenario).
- Inconsistency to resolve on GPU: TRAINING_PREP.md estimates 6.5 s per 10-s NFT update at G = 4. But 4 × 1.484 s of
  measured generation alone is 5.9 s, which leaves only 0.15 s/clip for reward plus training.

## 9. GPU experiment design

### 9a. Timing test (before or independent of the RM; ≤ 30 GPU-min on the RTX 5070 Ti)

- T1, generation scaling (≈ 10 min):
  - Base model, 10-s, 3 prompts × 2 repeats after one warm-up call.
  - For b ∈ {1, 2, 4, 8, 16, 32}: (i) the current path, b sequential `gen.sample(caption, [seed])` calls; (ii) one
    batched `gen.sample(caption, seeds[:b])` call, if the list argument is supported.
  - Record wall time after `torch.cuda.synchronize()` and `torch.cuda.max_memory_allocated()`. Catch OOM; on OOM, skip
    larger b and record it.
- T2, training phases (≈ 11 min):
  - `train.py` NFT A3 with G ∈ {2, 8, 32}, B = 1, 3 updates each, on a scratch output folder.
  - Read the per-phase `time_*` fields that `PhaseTimer` already writes to `train_log.jsonl`, plus peak VRAM.
  - The rollout, reward and train phases give t_gen, t_other and c0 directly.
- T3, DDPO VRAM (≈ 8 min): G ∈ {2, 4, 8}, one update each, to check that trajectory storage stays below the 16 GiB of
  the card.
- T4 (when the RM is delivered): reward time per clip, folded into the T2 rerun.
- Decision rules:
  - If the batched/sequential slope ratio is < 0.7 → refit the cost model (larger G becomes cheaper per rollout) and
    rank G by GPU-min.
  - Otherwise → fixed rollouts ≈ fixed GPU-min stands.
  - If DDPO peak VRAM at G = 8 is > 15 GiB → cap DDPO at G = 4.

### 9b. Minimal formal comparison (after the RM; needs approval)

- NFT A3, B = 1, G ∈ {2, 4, 8} at a fixed N_tot = 640 rollouts, so U = 320, 160, 80. Same learning rate. 2 seeds per G.
  About 6 runs × 20–25 min (extrapolated).
- Primary endpoint: dev-split new-RM reward at matched rollouts. Secondary: gradient-norm fit (Lemma S1.3) with the
  new RM.

## 10. Formal training validation

Pending: needs the new RM.

## 11. Theory vs experiment

Pending: needs the new RM.

## 12. Conclusions and negative results so far

1. [PROVEN] Advantage quality rises with G along closed forms. The ±5 clamp is inactive up to G = 26. The SD
   normalisation costs 15% (G = 4) to 2% (G = 32) against the standardised target, and 18% (G = 4) to 5% (G = 32)
   against the raw target at d0 ≈ 16 (20% on real pools at G = 4). On real 10-s pools the current estimator reaches 0.30, 0.60, 0.79 at G = 2, 4, 8
   [REAL-DATA old RM].
2. [PROVEN] At fixed rollouts per update, G* = 1 + √(V_w/V_b). G = 2 is optimal only when between-prompt gradient
   variation exceeds within-prompt noise.
3. [REAL-DATA old RM, 30-s] The logs bound the noise scale from below: ≥ 8 clips (robust fit). That implies G*_cur ≥ 5
   for B = 1 at fixed N. This mildly favours G ≥ 4 over G = 2, but [INCONCLUSIVE]: the G = 8 and G = 16 screens are short
   and the model is misspecified at G = 2.
4. [REAL-DATA old RM, 30-s] With the current sequential generator, update time is exactly linear in G
   (intercept < 1 s) and VRAM is flat. So fixed-rollout and fixed-GPU-min budgets rank G the same way, within 4–8%
   (10-s extrapolated). Only batched generation (T1) could change this.
5. [NEGATIVE] This study cannot name an optimal G for formal RL. The new RM's V_w/V_b is unknown, and Adam's effective
   step changes with the noise level. Under a fixed B = 1, changing G also changes the number of updates and the
   prompt coverage. That confound is not removable offline.

## Files

`glib.py`, `closed_forms_G.py`, `gstar_mc.py`, `real_logs_G.py`, `real_G_curve.py`, `test_glib.py` (7/7 pass),
`results/*`, `PREDICTIONS_PREREG.md` + `PREREG_HASH.txt`.

## Independent check

Verdict: PASS (0 errors, 7 caveats, 5 style). The full text is in the section "Independent check (verbatim)" below.

---

## Independent check (verbatim)

Reviewer: independent Claude agent. It was a fresh read-only subagent. It saw only the records and the code, not how
the work was done. Run on 2026-12-15, covering Studies 1, 2 and 4. Its report is copied below without edits. The
corrections it prompted were applied to sections 5, 6, 8 and 12 of the Study 2 and Study 4 records, marked
"independent check". No prediction in the PREREG files depends on a corrected statement in a way that changes its
direction.

```
PASS: no mathematical errors found. 12 findings: 0 errors, 7 caveats, 5 style. Most severe first: G3-a, G3-b, G3-c, G3-d, G1-a, G2-a, G2-b.

**Group 1: Study 2 (S2.0, S2.1, S2.1′, S2.2). Verdict: CORRECT WITH CAVEATS**
The algebra holds as written:
- P3/P4.
- The H(d0) formula and H(G+1) = κ_G²·G/(G−1).
- The conjugate posterior and the Cauchy–Schwarz step c* ∝ E[σ^−α | e].
- The E ĝ and noise terms and both α_eff exponents (γ; 2γ+α−2).
- d0 > 6 for Eσ⁶.
- S2.2's posterior mean.

Findings:
- G1-a (caveat), S2.1′. Hidden assumption: the residual score-noise trace T is the same for every prompt and independent across rollouts. If T_p ∝ σ_p^τ, the same Cauchy–Schwarz step gives c* ∝ E[σ^−α_eff | e]/E[T_p | e], i.e. ∝ s̃^−(α_eff+τ). So the "universal power" claim also depends on how score noise varies across prompts. The assumption should be stated.
- G1-s1 (style), S2.1 numbers. "G=2 current 0.3197" contradicts the exact κ_2² = 0.3183 that P3 states (Gaussian, ε=0, any prior). It is a quadrature artefact (sqrt singularity at G=2). My independent quadrature gives 0.3183, and reproduces the optimum values 0.4858 / 0.7309 / 0.8565 / 0.9227 / 0.9586 exactly.
- G1-s2 (style), Lemma S2.2. "For any proper loss … limma s̃² for every use" overstates it. The Bayes estimator is f_L(s̃²), with f depending on the loss (linear only for scale-equivariant losses: posterior mean ν s̃²/(ν−2), mode ν s̃²/(ν+2)). Also the posterior mean equals s̃²(d0+d)/(d0+d−2); it is not just ∝. The shared-w* conclusion stands.
- G1-s3 (style), S2.1′ moment condition. Eσ^(2·max(0,−α_eff)+2) < ∞ is sufficient but not tight: for 0 < α_eff < 1 only Eσ^(2−2α_eff) is needed. It is correct for α_eff ≤ 0, including the d0=5 / α_eff=−2 failure.
- G1-s4 (style), §6 T2. "Their gap shrinks like 1/G" is wrong for current vs pooled (the gap tends to 1−H, it does not shrink). For EB vs current, the record's own numbers shrink about 3× per doubling of G (0.042 / 0.016 / 0.005), faster than 1/G.

**Group 2: Study 4 objective (S4.1, S4.2, S4.2′). Verdict: CORRECT WITH CAVEATS**
- S4.2 is correct: the LOO noise E ΣA² = n²σ²/(n−1), the Lagrange optimum (n_p−1) ∝ σ_p, and the 1/H_batch bound.
- S4.2′ is correct for parallel geometry with γ=1.

Findings:
- G2-a (caveat), S4.2′ "other geometries: optimum stays near equal". Exact enumeration of all 245,157 integer allocations (K=8, N=32), 40 prompt sets each:
  - d0=16.4: the optimum is equal allocation or at most 1.8% better.
  - orthogonal γ=0, d0=5: the optimum beats equal by 2.9% on average and up to 12.4%, with SD(n_p) up to 1.2.
  The claim holds only for moderate heterogeneity.
- G2-b (caveat), S4.1. Q maximises the descent-lemma lower bound, so "ΔJ* =" should read "guaranteed ΔJ ≥". Also Q does not change when ĝ is rescaled, so a bias factor common to all prompts is invisible to Q. "Penalises bias" applies only to bias that varies across prompts.

**Group 3: variable G and adaptive bias (S4.3, S4.3a, S4.4). Verdict: CORRECT WITH CAVEATS**
- S4.3 holds: the identity (1/n) Σ A_loo,i (r_i − μ) = s_n², and E ĝ_p = ∇J_p · E[s²_N]/σ_p².
- S4.3a holds as stated.
- S4.4(a), (b) and (d)'s formula ω_p ∝ b_p(n_p−1) are correct.

Findings:
- G3-a (caveat), S4.3a IPW and §8(b). The "known continuation probability" is unknowable for a deterministic pilot-threshold rule: π_p depends on the unknown σ_p. With a global median threshold, π = 0.26 / 0.50 / 0.63 at σ = 0.6 / 1 / 1.4. The §8(b) "valid split" used each prompt's oracle pool median (π = 1/2 by construction), so 0.996–1.007 does not validate a deployable rule.
- G3-b (caveat), S4.3a(ii). "Unbiased for any stage-2 count m ≥ 1" needs m to be fixed by the pilot alone. If stage 2 stops on its own rewards (sequential within stage 2), bias returns. Monte Carlo (4M groups): stopping after one stage-2 draw when its term exceeds σ² gives factor 1.271, vs 1.000 when m depends only on the pilot.
- G3-c (caveat), S4.4(c). Inverse-variance weights (n_p−1)/σ_p² are Q-optimal in parallel geometry only when all ∇J_p have equal magnitude (γ=2), which is consistent with (d). With K=8, N=32, d0=5 and Neyman n, Q of inverse-variance / Q-optimal = 0.68 (γ=0), 0.90 (γ=1), 1.000 (γ=2).
- G3-d (caveat), S4.4(d) and §12.4. "W2 beats W1 in parallel geometry" is true for γ=0 and can be proved: W2's vector is the optimal vector plus W1's, so it is never less aligned. It fails for γ=1: under Neyman n, W1 is exactly Q-optimal and W2/W1 = 0.95 on average (minimum 0.75, 200 sets). Statements need a "γ≈0" qualifier.
- G3-s5 (style), S4.4(a). The estimator is not named. Unbiasedness holds for LOO only; for the current estimator with variable n, W1 reweights prompts by κ_{n_p}.

Study 1, S1.1–S1.3 (read only): correct. G* = 1+√(V_w/V_b) follows from the derivative, the S1.2 rescaling is right, and S1.3's lower bound on G* follows from argmin monotonicity in V.

**Checked numerically** (independent Python, nothing imported from the study code):
- κ_G² table.
- H(G+1) identity: agrees to about 1e-14 for G = 2–100.
- H monotone in d0: float grid 2–2000, mpmath spot checks to 1e6. Boundary d0* = G+1.
- T1 factor: 0.819 at d0=16.
- S2.1 by log-grid quadrature: L-BFGS over (w, β) at G=4, d0=16 returns (w*=0.158, β=α) for α = 1 and 1.5 (for α=0, β=0, so w is irrelevant).
- S4.2 Lagrange: equal/optimal noise ratio = 1/H exactly.
- κ_n strictly concave for n = 2..199.
- S4.2′ exhaustive enumeration: equal allocation is optimal for parallel γ=1.
- S4.3 identity.
- Median-rule factor (Gaussian, 2M groups): 0.7145 / 1.2857, vs the record's 0.7148.
- Split+IPW 1.0007; naive split 0.786.
- The S4.4 weight comparisons above.

**Checked only by reading:** P3/P4, the conjugate posterior, the S2.1′ projection-model algebra, the moment condition, S2.2, the S4.1 descent lemma, S1.1–S1.3.

**Not verified:**
- Analytic proofs of H monotonicity and κ concavity (numerical evidence only).
- The Monte Carlo and real-data tables in §7–8 (not rerun).
- Literature and citation claims.

**Read-only compliance:** I edited no files. Scripts ran from stdin with python -B (no .pyc). One timed-out run left only the harness's own task-output file in my temp area. I opened nothing named frozen_candidate_list and nothing under results_private or data_private.
```
