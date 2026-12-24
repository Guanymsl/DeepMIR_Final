# Study 4: adaptive group size under a fixed rollout budget (research record)

Status 2026-12-15: sections 1–9 and 12 are done. Sections 10–11 are pending because they need the new team RM.
Compute: local CPU only, fixed seeds. The school CPU cluster could not be reached, so nothing ran there. No GPU was
used.
Tags: [PROVEN] [STANDARD RESULT + cite] [HYPOTHESIS] [SYNTHETIC] [REAL-DATA old RM] [NEGATIVE] [INCONCLUSIVE].
Shared library: `../study2_shrinkage_advantage/advlib.py`.

## 1. Research question

Each update has a fixed total of N rollouts, spread over K prompts (here K = 8, N = 32, mean G = 4). Can a non-uniform,
possibly data-dependent allocation n_p beat fixed G?

Strategies compared:
- fixed G
- random allocation
- reward-variance-based
- uncertainty-based (EB)
- gradient-variance-based
- sequential sampling
- Neyman-inspired (oracle)

We first derive what should be optimised. We do **not** assume that higher reward variance ⇒ more samples. Topics:
- the bias created by adaptive stopping
- how to weight gradients when G varies
- exploration vs exploitation
- the per-prompt learning value

Everything is simulated on synthetic groups and on real resampled groups.

## 2. Literature review (citations checked by WebSearch on 2026-12-15 unless marked [UNVERIFIED])

Already known:
- Optimal allocation in stratified sampling: Neyman 1934 (JRSS 97(4):558–625), with priority to Tchuprow 1923.
- Two-stage sampling with a pilot variance estimate: Stein 1945 (Ann. Math. Stat. 16(3):243–258).
- Sequential tests: Wald 1945 (Ann. Math. Stat. 16(2):117–186).
- Optimal computing-budget allocation: Chen, Lin, Yücesan, Chick 2000 (DEDS 10:251–270).
- Bias of adaptively collected data: Nie, Tian, Taylor, Zou 2018 (AISTATS, PMLR 84:1261–1269) show a negative bias of
  sample means under adaptive sampling. Shi et al. (arXiv 1905.11397) show that adaptive stopping can bias upward.
- Prompt or sample allocation in LLM RL:
  - DAPO dynamic sampling (Yu et al. 2025, arXiv 2503.14476) filters zero-variance groups.
  - GVM-RAFT (Yao et al. 2025, arXiv 2505.02391, NeurIPS 2025) allocates samples per prompt to minimise gradient
    variance. Closest prior work.
  - VIP: variance-informed rollout allocation (arXiv 2602.01601, ICLR 2026).
  - AERO (arXiv 2602.14338), Pilot-Commit (arXiv 2605.26606), AR3PO (arXiv 2509.25808).
  - IsoCompute Playbook (arXiv 2603.12151).
  - The 2026 items were verified to exist via search; their content was read from abstracts only.
- One-step improvement from the descent lemma under L-smoothness: standard optimisation background [UNVERIFIED
  citation; derived below].

Possibly new (not found in the abstracts searched; novelty not established):
(i) The exact adaptive-allocation bias factor E[s²_N]/σ² for LOO group baselines, and its repair by a fixed-weight
pilot plus an IPW/split stage 2.
(ii) With SD-normalised advantages, σ_p drops out of the per-prompt noise, so equal allocation is optimal in the
parallel γ = 1 geometry. Neyman-by-σ then *loses*.
(iii) The W1/W2 weighting analysis tied to score geometry. It is the same phenomenon as Study 2's α_eff.

## 3. Mathematical formulation

Per-update estimator:
- Prompts p = 1..K; sizes n_p ≥ 2 with Σ n_p = N.
- Per-prompt estimator ĝ_p(n_p): LOO (raw) or current (SD-normalised).
- Update: ĝ = Σ_p ω_p ĝ_p. Weightings: W1, ω_p = 1/K (per-prompt mean); W2, ω_p = n_p/N (per-sample mean, i.e. what a
  loss averaged over all samples gives).

Gradient model: the Study 2 projection model, ∇J_p = b_p σ_p² v_p with b_p = σ_p^−γ. The objective's target is
g = (1/K) Σ_p ∇J_p.

Allocation rules (`alloc_sim.py`; all except fixed and oracle start from a pilot of n0 = 2 per prompt):

| Rule | Description |
|---|---|
| random | Multinomial on the remaining 16 rollouts |
| var_prop | proportional to the pilot variance s² |
| eb_neyman | greedy Neyman on the limma posterior variance |
| gradvar | greedy on the estimator's own estimated gradient variance: s² for LOO, a constant for current |
| sequential | one rollout at a time to the largest estimated marginal gain, re-estimated after each draw |
| neyman_oracle | greedy Neyman on the true σ² |
| split_eb | eb_neyman with ≥ 1 stage-2 rollout per prompt and the split estimator of Corollary S4.3a |

Bookkeeping: u_p = (1/n_p) Σ_i A_pi (r_pi − μ_p) and a2_p = (1/n_p²) Σ_i A_pi².

## 4. Assumptions

A1. Projection model with weak signal (Study 2, A3). The residual score noise is independent of all rewards and all
    allocation decisions, because decisions look only at rewards.
A2. Within a prompt, rewards are i.i.d. Synthetic prompt variances: σ² ~ Scaled-Inv-χ²(d0, 0.123) with d0 = 16.4
    (old-RM 30-s calibration) or d0 = 5 (strong heterogeneity).
    Real data: groups resampled with replacement from each prompt's 16 old-RM 10-s clips. μ_p and σ_p are that pool's
    empirical moments, and the prior is fitted by limma: d0 = 21.16 for the 10 instrumental prompts, 39.9 for all 20.
A3. One update. Multi-step effects such as drift of σ_p, prompt revisits and Adam state are not modelled (see
    section 12).

## 5. Derivations

Theorem S4.1 [PROVEN; L-smooth, isotropic curvature] (what to optimise).
- Second-order expansion: J(θ + ηĝ) ≥ J + η⟨g, ĝ⟩ − (L/2)η²‖ĝ‖².
- Take the expectation over sampling and the best η = ⟨g, Eĝ⟩/(L E‖ĝ‖²).
- Result: the guaranteed improvement is ΔJ ≥ ⟨g, Eĝ⟩²/(2L E‖ĝ‖²). This is a lower bound from the descent lemma, not
  an equality. So the allocation should maximise **Q = ⟨g, Eĝ⟩²/E‖ĝ‖²**.
- Q penalises variance through E‖ĝ‖², and penalises bias through ⟨g, Eĝ⟩ only when the bias varies across prompts.
- Q does not change when ĝ is rescaled. A bias factor common to all prompts is therefore invisible to Q; under a
  tuned step size it is harmless.
- "Minimise variance" is the right goal only for unbiased estimators with a fixed mean.

Theorem S4.2 [PROVEN] (raw / LOO estimator, W1, non-adaptive n_p).
- E ĝ = g, so the signal does not depend on n_p.
- Noise: E‖ĝ − Eĝ‖² = (T/K²) Σ_p σ_p²/(n_p − 1), using E Σ A_LOO² = n²σ²/(n − 1).
- Minimising Σ σ_p²/(n_p − 1) subject to Σ (n_p − 1) = N − K (Lagrange) gives **(n_p − 1) ∝ σ_p**; if the noise trace
  T_p varies by prompt, (n_p − 1) ∝ σ_p √T_p.
- Noise reduction relative to equal allocation = K Σσ²/(Σσ)² = 1/H_batch ≥ 1. The gain in Q is at most this.
- Allocation goes by the **SD**, not the variance. Allocating ∝ s² ("higher variance ⇒ more samples") over-allocates.
- Integer check (`theory_checks`): predicted ratio 1.0962 vs Monte Carlo 1.0989, below the continuous bound 1.1040.

Theorem S4.2′ [PROVEN for parallel γ = 1; numerical otherwise] (current estimator).
- Σ a² = n, so the per-prompt noise is (1/n²) Σ a² T = T/n_p. **It does not depend on σ_p.**
- Signal: b_p κ_{n_p} σ_p (Gaussian), so Q ∝ (Σ_p c_p κ_{n_p})²/Σ_p 1/n_p.
- Parallel γ = 1 makes c_p constant. κ_n is concave and 1/n convex, so both the numerator and the denominator are
  optimised by equal n (Jensen). So fixed G is optimal, and Neyman-by-σ is not.
- For other geometries the σ-dependence enters only through κ′(n).
- The independent check enumerated all 245,157 integer allocations (K = 8, N = 32, 40 prompt sets):
  - d0 = 16.4: the optimum is equal allocation or at most 1.8% better.
  - orthogonal γ = 0, d0 = 5: the optimum beats equal by 2.9% on average and by up to 12.4%, with SD(n_p) up to 1.2.
- So "near equal" holds only for moderate heterogeneity.

Theorem S4.3 [PROVEN] (adaptive-allocation bias).
- Let n_p be any allocation or stopping rule that depends on rewards only.
- Then E[ĝ_p | rewards, n] = b_p v_p u_p.
- For LOO: u_p = s²_{n_p} exactly, for any μ (the identity (1/n) Σ A_LOO,i (r_i − μ) = s²_n).
- Hence **E ĝ_p = ∇J_p · E[s²_{N_p}]/σ_p²**. This equals ∇J_p for fixed n; under adaptive n it generally does not
  (s²_n is not a martingale, so optional stopping gives no protection).
- For the current estimator: u_p = s0²/(s0 + ε) ≈ s0_{N_p}.
- The factor depends on where the rule's threshold sits relative to σ_p. So it varies across prompts and also bends the
  direction, not only the scale.
- Rule "continue iff pilot s² > its median":
  - Groups that stop keep a low pilot variance.
  - Groups that continue regress toward σ².
  - Net effect: downward bias. The opposite rule gives upward bias.

Corollary S4.3a [PROVEN] (valid designs).
- (i) Allocation that uses only information independent of the current group's rewards (earlier epochs, prompt
  features) is unbiased.
- (ii) Sample splitting.
  - The pilot term enters with a **fixed** weight.
  - Each stage-2 rollout uses the pilot mean as baseline. Then E[(r_i − r̄_pil)(r_i − μ) | pilot] = σ².
  - So the stage-2 mean is unbiased for any stage-2 count m ≥ 1 that is fixed **by the pilot alone**.
  - If stage 2 stops on its own rewards, the bias returns. The independent check found a factor of 1.271 when
    stopping after one stage-2 draw if its term exceeds σ².
- Deployable forms:
  - Give every prompt m ≥ 1, as in split_eb; no weighting is needed.
  - Or continue randomly with a designed, known probability π(pilot) ∈ (0, 1] and weight the stage-2 term by
    1/π(pilot).
  - A deterministic threshold rule has a continuation probability that depends on the unknown σ_p. So IPW is not
    available for it.
- A "naive split", whose pilot weight depends on the stopping decision, stays biased.

Theorem S4.4 [PROVEN] (weighting with variable G; n_p non-adaptive).
- (a) W1 with the LOO estimator: E ĝ = (1/K) Σ ∇J_p. This is unbiased for the batch objective. For the current
  estimator with variable n, W1 reweights prompts by κ_{n_p}.
- (b) W2: E ĝ = Σ (n_p/N) ∇J_p. The objective is reweighted toward prompts with more rollouts. It is unbiased on
  average over the allocation only if n_p is independent of the prompt. With Neyman allocation it up-weights
  high-σ prompts.
- (c) Inverse-variance weights ω_p ∝ (n_p − 1)/σ_p² are Q-optimal in the parallel geometry only when every ∇J_p
  has the same magnitude (γ = 2). This is consistent with (d).
  The independent check computed Q(inverse-variance)/Q(optimal) for K = 8, N = 32, d0 = 5 with Neyman n:
  0.68 (γ = 0), 0.90 (γ = 1), 1.000 (γ = 2).
- (d) Q-optimal weights in the parallel geometry, noise-dominated: maximise
  (Σ ω_p b_p σ_p²)²/(Σ ω_p² σ_p²/(n_p − 1)). This gives ω_p ∝ b_p (n_p − 1), which is W2-like for γ = 0.
- That is why, under unequal n and γ ≈ 0, W2 beats W1 in the parallel geometry.
- This does not hold for γ = 1. With Neyman n, W1 is then exactly Q-optimal, and the independent check found
  W2/W1 = 0.95 on average (minimum 0.75).
- In the orthogonal geometry, W2's extra Q comes from reweighting toward prompts with large ‖∇J_p‖, at the cost of
  cos(Eĝ, g) < 1. This is the same mechanism as the α_eff < 0 optimum in Study 2.

Per-prompt learning value.
- The marginal value of one more rollout for prompt p is ∝ σ_p² [1/(n_p − 1) − 1/n_p] (LOO, W1).
- It must be estimated from noisy pilots. With a strong prior (d0 ≈ 16–21), the Bayes plug-in (EB) is close to
  constant, so the Bayes rule allocates nearly equally (exploitation of a flat posterior).

## 6. Theoretical predictions

P1. LOO, W1: the oracle-Neyman gain is ≤ 1/H_batch. That is small when d0 ≈ 16–21 (a few %) and larger when d0 = 5
    (about 10%). Allocation ∝ s² and pilot-reusing rules lose, because of the S4.3 bias plus over-allocation.
P2. Current: no σ-driven rule beats fixed G under W1 (S4.2′). gradvar for current equals fixed.
P3. Rules that reuse the pilot are biased by E[s²_N]/σ² (S4.3). The valid split is unbiased but pays for the noisier
    baseline.
P4. Random variable G loses under W1 (the noise is convex in 1/n_p) but hardly under W2 (S4.4(d)).

## 7. Monte Carlo verification [SYNTHETIC]

Theorem checks (`alloc_sim.py` → `results/alloc_sim.json` "theory_checks"):

S4.3 with simulated scores, D = 4, 400k groups, half the reward variance independent of the score:

| Reward link | E ĝ / ∇J (Monte Carlo) | Predicted E s²_N / σ² |
|---|---|---|
| linear (theorem applies) | 0.7138 ± 0.0016 | 0.7148 |
| lognormal (theorem not guaranteed) | 0.7258 ± 0.0026 | 0.7276 |

The fixed n = 4 control gives E s² = 1.001.

Allocation table: Q relative to fixed/W1 of the same estimator, parallel γ = 0. Columns: synthetic d0 = 16.4 /
synthetic d0 = 5 / real pool10. 60 prompt sets × 2000 replicates each; standard errors ≤ 0.04.

| Rule | LOO W1 | current W1 | LOO bias factor |
|---|---|---|---|
| random | 0.789 / 0.789 / 0.791 | 0.828 / 0.829 / 0.837 | 1.00 / 1.00 / 1.00 |
| var_prop (∝ s²) | 0.743 / 0.834 / 0.723 | 0.444 / 0.450 / 0.431 | 0.69 / 0.70 / 0.66 |
| eb_neyman | 1.000 / 1.009 / 1.000 | 0.999 / 0.949 / 1.000 | 1.00 / 0.97 / 1.00 |
| gradvar | 0.832 / 0.930 / 0.819 | 1.000 / 1.000 / 1.000 | 0.72 / 0.73 / 0.69 |
| sequential | 0.999 / 1.048 / 1.000 | 0.995 / 0.872 / 0.998 | 1.00 / 0.91 / 1.00 |
| neyman_oracle | 1.021 / 1.127 / 1.039 | 0.975 / 0.944 / 0.991 | 1.00 / 1.00 / 1.00 |
| split_eb | 0.762 / 0.761 / 0.762 | – | 1.00 / 1.00 / 1.00 |

- With d0 ≥ 16, eb_neyman and sequential allocate exactly or nearly equally: the SD of n_p is 0.00 and 0.02.
- W2: random 0.984 (LOO) and 0.996 (current) at d0 = 16.4, confirming P4.
- Under the orthogonal geometry with γ = 0, W2 shows large apparent gains (var_prop LOO 1.177 / 1.720 / 1.229).
  These come with cos(Eĝ, g) = 0.989 / 0.984 / 0.989: the objective is reweighted, not denoised.
- The all-20 real panel (d0 = 39.9) gives the same picture: oracle LOO 1.037, current 0.971, var_prop 0.728.

Learning-value identifiability (`value_estimation`): Spearman correlation of the pilot s² with the true σ:

| Pilot size | synthetic d0 = 16.4 | synthetic d0 = 5 | real pool10 |
|---|---|---|---|
| n0 = 2 | 0.18 | 0.31 | 0.18 |
| n0 = 4 | 0.32 | 0.53 | 0.34 |
| n0 = 8 | 0.48 | 0.67 | 0.51 |

- The highest-σ prompt is identified with probability 0.26 at n0 = 2 on the real pool (chance 0.125).
- EB shrinkage does not change the ranks at equal n0. It only flattens the allocation.

## 8. Real-data offline verification [REAL-DATA old RM]

(a) 30-s logs, G = 4 groups (`adaptive_bias_real.py` → `results/adaptive_bias_real.json`; n = 73614 groups;
smoke/parity and R0-body runs excluded). Emulated two-stage rules: pilot = the first 2 clips, continue to 4 by rule.
Ratios are against the non-adaptive control with the same size mix.

| Rule | LOO | current |
|---|---|---|
| continue iff pilot s² > median | 0.711 | 0.854 |
| continue iff pilot s² ≤ median | 1.289 | 1.146 |
| random continuation | 0.998 | 0.998 |

(b) 10-s pool, 10 instrumental prompts. Per-prompt resampling, 200k groups per prompt.
- Each prompt's own oracle pool median is used, so P(continue) = 1/2 by construction.
- That makes the IPW column a check of the identity, not of a deployable rule (independent check G3-a). With a global
  threshold, π_p depends on the unknown σ_p (π = 0.26 / 0.50 / 0.63 at σ = 0.6 / 1 / 1.4).

| Rule | LOO factor (range over prompts) | naive split | valid split (fixed pilot weight + IPW) |
|---|---|---|---|
| high | 0.698 (0.659–0.722) | 0.776 | 0.996 |
| low | 1.305 (1.283–1.339) | 1.227 | 1.007 |
| random | 0.999 | 0.999 | 0.999 |

(c) The resampled real-pool allocation results are in section 7 (column "real pool10").

## 9. GPU experiment design

- Variable-G training needs a new code path in `train.py`: per-prompt group sizes inside one update, and explicit
  W1/W2 weights. The brief forbids editing core code, so no GPU training experiment is proposed now.
- Minimal post-RM design, offline only (≤ 10 GPU-min plus RM scoring):
  - Score the 16-clip A0 pools with the new RM.
  - Rerun `alloc_sim.py real_resampled` and `adaptive_bias_real.py part_pool` on the new metric column.
- Decision rule:
  - Oracle-Neyman LOO gain < 1.05 → close the topic (no training run).
  - Gain ≥ 1.10 → propose a history-based (unbiased) Neyman allocation for a LOO-type estimator, which needs approval
    for a code change. Pilot-reusing rules stay excluded unless split/IPW is used.

## 10. Formal training validation

Pending: needs the new RM.

## 11. Theory vs experiment

Pending: needs the new RM.

## 12. Conclusions and negative results so far

1. [PROVEN] The right objective is Q = ⟨g, Eĝ⟩²/E‖ĝ‖² (one-step improvement), not variance alone.
   - LOO: the optimal non-adaptive allocation is (n_p − 1) ∝ σ_p, by the SD, with gain ≤ 1/H_batch.
   - Current: σ_p drops out of the per-prompt noise, so fixed G is optimal (parallel γ = 1).
   - "Higher variance ⇒ more samples" is wrong in both cases [NEGATIVE: var_prop W1 0.72–0.83 (LOO) and 0.43–0.45
     (current)].
2. [PROVEN + REAL-DATA old RM] Reward-dependent allocation with pilot reuse biases the gradient by E[s²_N]/σ². The
   size is 0.70–0.71 or 1.29–1.31 for median rules on real 30-s and 10-s groups. The sign depends on the rule; this
   matches the adaptive-data literature.
   - Splitting removes the bias. The m ≥ 1 split in the simulation (deployable) gives a factor of 1.000 but costs
     about 24% of Q.
   - The IPW split on real pools (0.996–1.007) used per-prompt oracle medians, so its continuation probability was
     known only by construction. It is not a deployable rule.
3. [REAL-DATA old RM] At the old RM's heterogeneity (d0 ≈ 21–40), even oracle Neyman gains only ≤ 4% for LOO, and it
   loses 1–3% for the current estimator. Every feasible rule is ≤ 1.00 [NEGATIVE]. Strong heterogeneity (d0 = 5) is
   needed for a ~5% gain from feasible rules (sequential, LOO, W1).
4. [PROVEN] When G varies, the weighting matters as much as the allocation.
   - W1 is unbiased for the batch objective (LOO).
   - W2 (per-sample mean) is close to Q-optimal only in the parallel geometry with γ ≈ 0. With γ = 1 and Neyman n,
     W1 is optimal. Elsewhere W2 changes the objective (cos < 1).
   - Random variable G costs 21% (LOO) and 17% (current) under W1.
5. [HYPOTHESIS] Multi-step exploration/exploitation (allocation from earlier epochs' rewards, which is unbiased by
   S4.3a(i)) could gain more over training. It was not simulated, because σ_p drifts as the policy changes.
6. Recommendation for the course project: keep fixed G. Revisit only if the new RM shows d0 ≲ 8.

## Files

`alloclib.py`, `alloc_sim.py` (52 s), `adaptive_bias_real.py` (2 s), `test_alloclib.py` (8/8 pass), `results/*`,
`PREDICTIONS_PREREG.md` + `PREREG_HASH.txt`.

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
