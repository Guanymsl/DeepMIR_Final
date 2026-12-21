# REAL_CHECK: descriptive checks of DDPO (A1) vs DiffusionNFT (A3) on real training logs

**Status: descriptive only; nothing here ranks the methods.** Every number below comes from
`real_check.py` (this folder), written to `real_check_results.json` and `REAL_CHECK_tables.md`. Tables there are the
authority; this file is the reading guide.

- Data: the exported per-update training logs used by `../estimators/` (`trainlog_noids.csv`, read through
  `../estimators/real_estimators_analysis.py`, imported read-only). They come from the **old RM** and **30-s clips**.
  No 10-s training log exists yet, so nothing here is a 10-s measurement.
- Run: `python -B real_check.py` takes about 4 s on CPU and writes no bytecode into sibling folders.
- Settings: fixed seed 20261215; percentile bootstrap with B = 10000. Resampling is over independent runs, or uses a
  20-update block bootstrap within a run.
- GPU type comes from the run name only: lane0 = RTX 5090, lanes 1–2 = RTX 5070 Ti
  (`TemporalDiffusionNFT/docs/report_parts/COMMON_RULES.md:32`). Runs without a lane in their name are excluded from
  same-GPU ratios and listed separately.

Tags as in `DDPO_VS_NFT.md`: [REAL-DATA] computed here · [PROVEN] arithmetic/derivation · [HYPOTHESIS] ·
[NEGATIVE].

## 0. De-duplication (affects every count)

Forked runs copy the parent's log rows (`TemporalDiffusionNFT/scripts/train.py:452`), and same-seed reruns are
bit-identical (identical gradient-norm sequences). A naive count therefore treats one trajectory as several
independent runs.

`real_check.py` handles this in three steps:
1. groups runs by the fingerprint of their first 10 gradient norms (212 trajectory groups in the CSV);
2. keeps the longest run per group for the gradient-norm and deviation analyses;
3. for timing, drops any prefix copied verbatim from another run (matching both gradient norm and update seconds).

In section A this turns 56 candidate runs into 34 independent trajectories [REAL-DATA].

Caveat [HYPOTHESIS]: the sibling analyses in `../estimators/` (`ESTIMATORS.md`, `STABILITY.md`) may have counted
forks as separate runs. Their point estimates are unaffected, but their run counts and CIs may be optimistic. I did
not edit that folder.

## A. Gradient-norm scale (pre-clip, updates 1-160)

Geometric mean of run-median gradient norms [REAL-DATA]:

| arm @ lr | trajectories | gn |
|---|---|---|
| DDPO @ 1e-5 | 3 | 3.31e-4 |
| DDPO @ 1e-4 | 1 | 3.27e-4 |
| DDPO @ 3e-4 | 2 | 4.48e-4 |
| DDPO @ 6e-4 | 1 | 4.59e-4 |
| NFT A3 @ 2.5e-6 | 1 | 7.53e-3 |
| NFT A3 @ 1e-5 | 25 | 6.51e-3 |
| NFT A3 @ 4e-5 | 1 | 8.99e-3 |

NFT/DDPO ratios [REAL-DATA]:
- NFT (lr 1e-5) / DDPO pooled over all DDPO lrs: **17.2 [15.2, 19.5]**;
- per DDPO lr: 19.7 [18.3, 21.0] at 1e-5, 19.9 [19.1, 20.8] at 1e-4, 14.5 [13.5, 15.6] at 3e-4, 14.2 [13.6, 14.8] at 6e-4;
- formal pairs at the same lr (1e-5), same seed and lane: s42/lane0 21.7 [17.4, 28.1], s43/lane1 20.4 [18.4, 22.9],
  s44/lane2 20.8 [18.0, 23.3].

What this means:
- The **grad-norm clip at 1.0 never acts** in these windows. The maximum gn is 0.075 (NFT) and 0.0056 (DDPO), and
  the fraction of updates with gn > 1 is 0 in every group [REAL-DATA].
- **Tail shape** [REAL-DATA; NEGATIVE for the heavy-tail prediction]. `DDPO_VS_NFT.md` §4 predicts a heavier tail
  for DDPO from its uneven step weights. The data do not show a clear one: DDPO/NFT p90/p50 = 1.19 [0.95, 1.42] and
  sd(log10 gn) = 0.93 [0.76, 1.09].
- **Per-coordinate RMS gradient** (gn/√5,505,024 LoRA parameters) [REAL-DATA]: DDPO 1.39e-7 – 1.96e-7, i.e.
  14–20× Adam's ε = 1e-8; NFT 2.77e-6 – 3.83e-6, i.e. 277–383× ε. The ε damping 1 − ε/r_g is therefore at least about
  5–7 % for DDPO (a lower bound, because r_g is an across-coordinate RMS) and under 0.5 % for NFT [PROVEN form, REAL-DATA inputs].
- **Under AdamW the 17–20× scale gap does not translate into a 17–20× step-size gap.** This is why lr grids differ
  between methods (`DDPO_VS_NFT.md` §5) [PROVEN].

## B. Seconds per update and peak VRAM, same GPU type

Mean of run medians, update 1 dropped, 30-s [REAL-DATA]:

| | RTX 5090 | RTX 5070 Ti |
|---|---|---|
| NFT A3 (26 trajectories each) | 9.837 s | 15.84 s |
| DDPO A1 (3 runs each) | 11.49 s | 17.47 s |
| DDPO/NFT seconds | **1.168 [1.150, 1.198]** | **1.103 [1.096, 1.109]** |
| DDPO − NFT | 1.657 s | 1.63 s |
| DDPO/NFT peak VRAM | 0.9975 [0.9975, 0.9976] | 0.9999 [0.9995, 1.000] |
| formal triplets (same seed, lane and campaign) | s42: 1.197 [1.195, 1.198] | s43: 1.093 [1.092, 1.095]; s44: 1.105 [1.102, 1.108] |
| minutes per 160 updates = 640 rollouts | NFT 26.2 / DDPO 30.6 | NFT 42.2 / DDPO 46.6 |
| NFT rollouts in DDPO's time for 640 | 748 | 706 |

- The 5070 Ti DDPO set includes the seed-46 fairness run (17.53 s/update, 408 exported updates).
- **GPU-type dependence** [REAL-DATA]: NFT 5070 Ti/5090 = 1.61 [1.603, 1.619]; DDPO 5070 Ti/5090 = 1.52
  [1.485, 1.546]. The DDPO/NFT ratio differs by GPU type, so a fair comparison must fix the GPU type, not just the
  lane count.
- Peak VRAM is about 8.62–8.66 GiB for both, so memory is not a differentiator at 30 s.
- Unlabelled runs, excluded from the ratios above: DDPO lr 3e-4/1e-4/6e-4 at 11.49/11.81/11.44 s and NFT high/low lr
  at 9.83/9.78 s. Their timings are close to the RTX 5090 values, but the GPU cannot be inferred from the name.

## C. What the time difference is made of

- Analytic pass counts per update (G = 4, J = 4, guidance 1), with the same 200 rollout forwards [PROVEN, code
  references in `DDPO_VS_NFT.md` §7]: NFT 48 training forwards + 16 backwards + 1 AdamW step; DDPO 64 + 32 + 2.
  Counting a backward as 2 forwards, that is 1.171× in total and 1.6× in the training part.
- Fit to the NFT t-scan (seconds vs training timesteps t ∈ {4, 8, 16}) [REAL-DATA]:
  - RTX 5090: slope 0.663 s per timestep and intercept 7.13 s, so training is 0.271 of an update at t = 4. Assuming
    B = 2F, the predicted DDPO time is 11.38 s vs 11.49 s observed.
  - RTX 5070 Ti: slope 0.862 and intercept 12.28, training share 0.219; predicted 17.80 vs observed 17.37.
- **[NEGATIVE]** The forward/backward split is not identified. Solving for F and B from "NFT slope + DDPO extra" gives
  B/F = 2.56 on one GPU and 0.82 on the other. Also, DDPO's absolute extra (about 1.65 s) is the same on two GPUs whose
  NFT times differ by 1.61×. Non-GPU work, such as DDPO's trajectory handling or NFT's LoRA-state swaps, is a likely
  contributor [HYPOTHESIS].
- G-scan [REAL-DATA]: time per update is proportional to G (G2/G4 0.546, G8/G4 2.01, G16/G4 4.01).

## D. Reference-deviation growth vs lr

Data: A3, standard configuration, logged avg (v_θ − v_ref)², after de-duplication [REAL-DATA].

| lr | trajectories | floor | dev@160 | excess@160 |
|---|---|---|---|---|
| 2.5e-6 | 1 | 1.48e-4 | 1.83e-4 | 3.5e-5 |
| 1e-5 | 28 (25 reach 160) | 1.45e-4 | 1.48e-4 | median 5.3e-6; mean 7.2e-6 [1.2e-6, 1.37e-5] |
| 4e-5 | 1 | 1.66e-4 | 8.82e-4 | 7.16e-4 |
| 5e-6 / 2e-5 | 1 each | — | only 40 / 29 updates, at the floor | — |

- At lr 1e-5 the deviation stays at the numerical floor for 160 updates. At 4e-5 it leaves the floor between update
  80 and 160 [REAL-DATA].
- The jump from 1e-5 to 4e-5 (about 100× in excess for 4× in lr) is far steeper than the ∝ lr² of a random walk. This
  is consistent with the nonlinear growth noted in `../estimators/STABILITY.md` §5 [HYPOTHESIS: n = 1 at 4e-5].
- **Is NFT's reference coefficient doing anything?** In the screen_H runs (lr 1e-5, 40 updates), λ ∈ {0, 1e-3, 1e-2}
  and the default 1e-4 give mean deviations of 1.49e-4 – 1.66e-4 over updates 21-40. Nothing has moved, so there is
  nothing to constrain [REAL-DATA, weak].
- **DDPO** [NEGATIVE]. The CSV has **no** KL, clip-fraction or ratio columns for DDPO, so DDPO deviation growth vs lr
  cannot be measured here. The only proxy is mean loss/0.04: 4.9e-5 – 6.9e-5 at lr 1e-5, 9.8e-5 at 1e-4,
  1.9e-4 – 2.5e-4 at 3e-4 and 5.4e-4 at 6e-4. It is monotone in lr but mixes the PPO term with the KL, so **it is not
  the KL** [HYPOTHESIS-level proxy only].

## E. Constants of the Flow-SDE grid (K = 50, noise level a = 0.7)

These are exact numerical evaluations of formulas in `DDPO_VS_NFT.md` §2.2. They are not log data.

- κ_k, the per-element KL per unit velocity MSE: mean 0.111, median 0.0304, range 4.08e-4 – 1.55. The last 5 steps
  carry 62.4 % of Σκ.
- DDPO's policy-gradient weight w_k: range 0.0286 – 1.76 (max/min 61.6). The identity w_k² = 2κ_k holds to 1.1e-16.
  The probability that a 4-of-50 draw contains one of the last 5 steps is 0.353.
- Effective DDPO reference coefficient on velocity MSE, 0.04·κ_k: mean 4.43e-3, range 1.6e-5 – 0.062. That is
  44.3× NFT's 1e-4 on average.
- KL thresholds converted to velocity MSE, **assuming a step-uniform deviation**: 0.05 → 0.452, 0.02 → 0.181,
  2e-4 → 1.81e-3.
- The PPO clip ε = 1e-4 on the per-element mean is a joint log-ratio bound of 1.6 nats at 10 s (N = 16,000) and
  4.8 nats at 30 s (N = 48,000).

## F. `train/screen_rules.py` applied to real A3 logs (first 160 updates)

Counts of flags out of all trajectories at each lr [REAL-DATA]:

| lr | trajectories | NOT_MOVING | UNSTABLE |
|---|---|---|---|
| 2.5e-6 | 1 | 0 | 0 |
| 5e-6 | 1 (40 updates) | 1 | 0 |
| 1e-5 | 28 | 26 | 0 |
| 4e-5 | 1 | 0 | 0 |

- One non-standard illustration run (rubric configuration, lr 1e-4, 80 rows) is not flagged: its deviation goes
  5.29e-4 → 4.53e-3 between the first and last 20 rows.
- [NEGATIVE] The A1 branch of the rules cannot be applied, because there are no DDPO KL or clip columns (section D).
- Section F of `FAIR_COMPARISON_SPEC.md` lists the rule disagreements found by reading the code.

## G. NFT's proximal term (order of magnitude)

[HYPOTHESIS-level: assumes a Gaussian residual and m⁺ = m⁻]
- Median loss of A3 at lr 1e-5 over updates 1-20 (25 trajectories): 2.86. This implies m ≈ 0.713 at mean t = 0.51.
- The proximal coefficient C·β·t/m is then ≈ 3.58, so λ/proximal ≈ 2.8e-5. NFT's per-round anchor is effectively
  the old (EMA) policy, not the reference.

## Not checked here

- Any 10-s measurement: none exists yet. The 10-s runs must report the per-phase timers (`time_rollout`,
  `time_reward`, `time_credit`, `time_forward_backward`, `time_optimizer`; `TemporalDiffusionNFT/scripts/train.py:254-269,
  725`).
- Gradient SNR for DDPO: no measurement in the project. NFT per-group SNR is 0.005–0.079
  (`real_gradient_d1_2026-12-14/D1X_RESULTS.md:25, 93, 103`, quoted, not recomputed).
- The seed-46 evaluation results (`rm_robustness_2026-12-14/ddpo_s46/DDPO_S46_RESULTS.md`) are quoted for context in
  `DDPO_VS_NFT.md` §8 only. This check computes nothing from them.
