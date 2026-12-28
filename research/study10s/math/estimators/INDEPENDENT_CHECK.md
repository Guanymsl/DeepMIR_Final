# INDEPENDENT_CHECK

- **Reviewer:** independent Claude agent. It started from a fresh context, worked read-only, and had no access to this
  folder's conclusions before doing its own derivations.
- **Brief:** re-derive (i) the G = 4 SD-normalisation law, variance and tail results, and (ii) the LOO-vs-mean
  policy-gradient bias. Then (iii) audit the reconstruction of the logged advantage with its own script. Only after
  that, compare with ESTIMATORS.md §3–5 and REAL_DATA_ESTIMATORS.md §1.
- **Reviewer's scratch files:** derivations and MC scripts, outside this folder:
  a local scratch directory
  (DERIVATIONS.txt, task_i_mc.py, task_ii_mc.py, task_iii_audit.py, task_iii_extra.py, task_iii_bad.py,
  rank_and_table_mc.py).

## Verdict (verbatim)

```
FAIL (low severity only). Items (i), (ii) and (iii) all pass. I found one real but minor formula error in ESTIMATORS.md §5 (the rank row, off by a constant factor), plus some tags and wording that overstate what is shown. None of these changes a conclusion.

VERDICT
- (i) PASS. I derived and Monte-Carlo-checked all five results (4e6 groups, seed 12345), and §3/§4 match them:
  - Largest possible |a| is √3 = 1.73205. MC max is 1.7320507, and 0 values have |a| > 5. The ±5 clamp can only bind when G ≥ 27.
  - Under Gaussian noise, a_i ~ Uniform(−√3, √3). Var = 1, E a⁴ = 9/5 (MC 0.9992 and 1.7978; KS p = 0.68).
  - E[s^-k] is finite only for k < 3. σE[1/s] = √(8/π) = 1.5958 (MC 1.5961). σ²E[1/s²] = 4 (MC 4.006).
  - d2 follows √(4/3)·t₂, so its variance is infinite. P(|d2| > 5) = 0.049414 (MC 0.049349).
  - ρ²(a, z) = 2/π = 0.6366 (MC 0.6365). ρ²(e, z) = 3/4 (MC 0.7499).
- (ii) PASS. E ĝ is 0.75·∇J for the self-included mean (MC ratio 0.750–0.754 across 3 toys) and exactly ∇J for LOO (MC 1.000–1.005).
  - After dividing by the group SD there is no constant factor in general. In a 1-D toy, the ratio to ∇J is 1.004, 0.518 and 0.281 at θ = 0, 0.5, 1.5. Multiplying the reward by 10 changes the ratio from 0.518 to 0.052.
  - In a 2-D toy (r = x1 + x2², θ = (0,1)) the expected gradient points 6.2° away from ∇J. The docs agree: their joint-Gaussian result is correct, and their NEGATIVE row says there is no constant factor outside joint Gaussianity.
- (iii) PASS. My own recomputation (popSD + 1e-4) matches the logged global_advantage on the 73,615 G = 4 rows outside the two R0 runs, max abs error 8.0e-6.
  - ddof = 1 gives max 0.232 (median 0.203). ε = 0 gives max 0.0226 (median 5.4e-4). So the code uses population SD with the 1e-4.
  - Only two runs fail: fact_r0_a3_lane1_s46_R0A3 and fact_r0_a6_x_s46_R0A6, 640 rows each, max error 2.89 and 3.18. Their logged advantages still sum to about 0 (≤ 1.7e-6) with Σa² in [3.967, 3.999]. But R_mean is on average 0.294 above the mean of r0..r3, while every other run agrees to ≤ 3e-7. So these advantages were computed from a different training reward.
  - 5 rows of fair_ddpo_s46_lane1_A1 (updates 404–408) have no wide rewards.
  - `reconstruct()` is a genuine recomputation, not circular: it takes R from the group_rewards CSV, recomputes with `E.current`, and compares against the trainlog's global_advantage.
  - Every number in REAL_DATA §1 reproduces, including the G = 2/8/16 rows, the G = 32 batch rows (4.9e-7), p99 5.8e-7, |Σa| ≤ 8.2e-6, and the Σa² gap ≤ 1.3e-6. The test suite passes (24 tests).

FINDINGS
1. ESTIMATORS.md §5, row (g) rank: E ĝ is given as (G−1)·∇P. §2 defines (g) as centred ranks divided by √((G²−1)/12), so the correct value is (G−1)/√((G²−1)/12)·∇P = 2.683·∇P at G = 4.
   - Scenario: r = x, θ = 0. MC gives E ĝ = 0.75675; the corrected formula gives 0.75694 and the doc's formula gives 0.8463.
   - Real error, constant factor only; the "different objective" claim still holds. Severity: low.
2. ESTIMATORS.md §4, decision rule (d0 < 5): it cites "MC `test_sign_accuracy_sheppard_and_raw_mse`". That test only checks the numerically solved root (`closed_form_table`) against 5.0 and 8/(3π). No MC compares (a) with a pooled SD under an inverse-χ² prior. The algebra itself is correct; I re-derived H(5) = 8/(3π). The MC label overstates what is shown. Severity: low.
3. ESTIMATORS.md §5, closing sentence: "SD-normalised estimators change which objective is followed (Σ J_p/σ_p)". This holds only under joint Gaussianity. Otherwise (a) is not even aligned with ∇J_p within a single prompt (finding (ii): 6.2° off in 2-D). The NEGATIVE row checks only a scalar ratio, so the sentence over-generalises. Wording; severity: low.
4. ESTIMATORS.md §5, row (d2):
   - "E[1/s₋ᵢ]·∇J_p for any noise law" needs E[1/s₋ᵢ] < ∞. That fails at ε = 0 for discrete rewards with possible ties.
   - Its MC test averages an estimator with infinite variance and takes E[1/s₋ᵢ] from the same sample, so it is weak evidence.
   - Severity: low.
5. ESTIMATORS.md §5, row "(a)/(c)/(d3)": it states one constant, 0.798. That value is right only for (a); (c) gives 0.691 and (d3) gives 0.921. Wording; severity: low.
6. ESTIMATORS.md §3 P5, real-data figures:
   - E a⁴ = 1.8029 uses a recomputed with ε = 0; the logged a gives 1.7997.
   - KS D = 0.021 uses only the first sample of each group; pooling all four samples gives D = 0.0117.
   - Both reproduce exactly, but the doc does not state either choice. Wording; severity: low.
Everything else I checked in §3/§4/§5 and REAL_DATA §1 agrees with my derivations. That includes the sign accuracy of 5/6, ρ²(rank) = 9/(5π), CV 0.756, σE[1/s₋ᵢ] = √π, the 8.95% sign disagreement, min s0 = 0.0071, and max logged |a| = 1.73166.

Nothing under math/estimators or TemporalDiffusionNFT was modified; pytest ran with caching and bytecode writing turned off.
```

## Fixes applied after the check (all six findings were valid)

| # | fix | where |
|---|---|---|
| 1 | Rank row corrected to ((G−1)/c)·∇P = 2.683·∇P (c = √((G²−1)/12)), citing the reviewer's MC | ESTIMATORS.md §5 |
| 2 | Decision-rule tag changed to "numerical root checked in the test". Real MC evidence added: `eb_margin_check.py` → `eb_margin_check.json` gives a pooled-vs-(a) ESS gain against Z\* of −7.3 % at d0 = 4, −0.1 % at d0 = 5 and +8.5 % at d0 = 8 | ESTIMATORS.md §4, §8 |
| 3 | Closing sentence restricted to joint Gaussianity; outside it, misalignment tagged [NEGATIVE] (6.2° toy) | ESTIMATORS.md §5 |
| 4 | (d2) row now requires a continuous law with E[1/s₋ᵢ] < ∞; the MC test is labelled weak evidence | ESTIMATORS.md §5 |
| 5 | Separate constants: 0.798 for (a), 0.691 for (c), 0.921 for (d3) | ESTIMATORS.md §5 |
| 6 | Computation choices stated: a recomputed with ε = 0 (logged a gives 1.7997); KS uses the first sample per group (0.0117 when the four are pooled) | ESTIMATORS.md §3 P5; REAL_DATA_ESTIMATORS.md §3 |

No conclusion changed. After the fixes the test suite was re-run (see the final report). STABILITY.md and
RECOMMENDATION.md were not part of the reviewer's brief and have not been independently checked.
