# NEXT_ACTIONS (2026-12-14, Claude; updated at each push)

> **Status update 2026-12-14 16:34 (Taiwan time; supersedes older status lines below, which are kept as history).**
> - User approvals at about 16:10: fairness cap 1650 -> 2130 (+480 = R0-body factorial 270 + 210), diagnostic cap 150 -> 195 (D1b 30 + 25),
>   plus a conditional 300 GPU-min confirmatory budget if R0-body passes FACTORIAL_PREREG section 5.
> - Both launchers were reviewed by independent Claude agents (ADOPT; not Codex) and deployed as controller phase 8 at 16:30.
>   The factorial runs at 2560 samples (not 1280). D1b stores audio on the lab cluster for local scoring (not "no audio").
>   The superseded item d1_gram_s45_A6_2560 was retired (its review moved aside, not deleted).
> - D1-ext A6@2560 has PASSED. The Phase IV p4lr grid is complete (60 synthetic runs).
> - H1-H5 of RM_ROBUSTNESS section 5 are superseded by FACTORIAL_PREREG F1-F7 / section 5; H2 and H5b are kept as
>   secondary contrasts in FACTORIAL_PREREG section 7.1.
> - New: rm_robustness/update_scale/UPDATE_SCALE.md (at the same lr, A6's final logged reference_deviation - the
>   controller's gate statistic, not KL - is 10.8x that of A3) and rm_robustness/RESEARCH_DIRECTIONS_2026-12-14.md
>   (constrained / multi-objective / robust objectives; proposal).
> - Update 17:16: rm_robustness/mo_offline/ holds R1 (MGDA on real gradients: not estimable at A3@2560, degenerate at
>   A6@2560 for global-credit block objectives; late checkpoints only) and R2 (robust soft-min aggregation: negative,
>   it moves weight onto the tail). The factorial analysis scripts are pinned (FACTORIAL_PREREG 7.6-7.7, v2).
> - Update 17:50: the user approved 260 GPU-min for T3, a drift-matched A6 test (rm_robustness/update_scale/T3_PREREG.md:
>   PDA6 = constrained NFT with a dual-controlled reference coefficient, DMA6 = lr 6.3e-6 after the review). The fairness
>   cap is now 2390. The first independent review REJECTED the launcher (two design findings); revision 2 was ADOPTED
>   by a second independent review (all six checks PASS) and deployed as controller phase 9 at 17:40. It runs on the
>   RTX 5090 after the seed-42 factorial job (about 06:50-11:10 on 12/15). A T3 arm is usable for the H-over / H-dir
>   reading only if its final-20 deviation is inside both the eps window and the drift-ratio rule ([7.71e-4, 3.0e-3]).
> - Update 17:36: E5 (SYNTHETIC) is complete; see rm_robustness/E5_BA_PREREG.md (selection rule P1-P3 hold with small
>   effects; the mechanism prediction E5-M fails). Phase IV p4lr: the sweep script's docstring describes 90 runs
>   (including an A6_l0.05 arm), but the queue held 60 p4lr jobs (A3 and A6 only: 5 lr x 3 envs x 2 seeds) and all
>   60 finished and are published. The earlier "35 of 64" was a progress count whose 64 cannot be reconciled with
>   the queue; 60 is the final count.
> - The P-lists below are kept as history: the factorial and D1b items marked NEEDS APPROVAL were approved and are
>   QUEUED / RUNNING in the controller (phase 8); Phase IV p4lr is complete (60 runs).

Status legend: RUNNING / QUEUED (in the controller) / REVIEW (launcher under independent review) / WAITING (needs
an input) / NEEDS APPROVAL (extra compute beyond the user-approved caps). All formal GPU work goes through the single
existing controller (no second executor). Reviews of Claude-written launchers are by an independent Claude agent and
are recorded as such (never as Codex).

## P0 — fair baselines and evaluation
| # | item | hardware | compute | status |
|---|---|---|---|---|
| 1 | A1 DDPO continuation 640 → 2560 samples (lr 3e-4, s42), KL guard 0.05, paired 1280/2560 panels vs same-seed A3 | 5090 | 160 min | **PASS** (retry1; worst 20-update transition-KL window 0.0010 ≤ 0.05; 24 pairs: A1 − A3 training RM +0.18 at 1280, −0.065 at 2560 — descriptive; trailing silence +0.2 / +0.4 s) |
| 2a | NFT LR high / low (A3/A6, s42; Codex launcher, 160 updates, marked exploratory) | 5090 | 2 × 120 min | high (4e-5) **PASS**: A6 − A3 on the 24 development pairs: mean RM +0.03 (n.s.), worst second +1.39, trailing silence −1.25 s, Audiobox PQ −0.33 [−0.51, −0.17], CU −0.66, CE −0.57, PC +0.49 (fairness_panel/DEV_PANEL_ATLAS.md); low (2.5e-6) **PASS**: both arms stay at the near-base checkpoint (R −0.226 / −0.225 vs −0.224), A6 − A3 R +0.001 [−0.002, +0.005] — the rate barely moves the model in 640 samples |
| 2b | DDPO LR screen 1e-4 / 6e-4 at 1280 samples (fresh, same trainer snapshot and config as the archived 3e-4 parent; 3e-4 comes from #1) | 5090 (same card type as the 3e-4 point and the A3 control) | 2 × 100 min | ADOPTED and deployed (v1 rejected: card type and gate verdict check; v2 independent review ADOPT); gate opened by #1 = PASS |
| 2c | LR selection per method | CPU | — | Section 7 needs 320 + 640 updates per LR point (≈ 35–41 GPU-h): not feasible inside the approved cap, and the 160-update screens are exploratory by section 7's own rule. Decision (pre-registered before the low-LR result): long pairs use the same LR (1e-5) as all existing formal pairs; the screens are reported descriptively. |
| 2d | Long pairs s43 / s44, same LR 1e-5, 2560 samples per arm, milestones 640 / 1280 / 1920 (new items fair_long_pair_5090_s43/s44; the Codex placeholders stay untouched and gated) | 5090 (same card type as the existing formal pairs) | 2 × 275 min | **QUEUED** (deployed 06:26 UTC after an independent review: ADOPT, all six PASS; accepted by the next real tick, waits for lane 0 behind the DDPO screens; the reserved 20:00 job is on another node). 5070 Ti was ruled out: 16 s/update there means a pair cannot finish in one slot. |
| 3 | Standard benchmark (all metrics computable from local caches; standard definitions kept, corrected variants labelled) | CPU | — | DONE for the regenerated 2560-sample models (evaluation/BENCHMARK_2560_RESULTS.md); standard FAD still blocked (no real-music reference set) |
| 4 | D1 real-gradient block Gram / covariance, s45 init + A3@2560 + A6@2560 | 5070 Ti × 2 | 3 × 40 min (separate diagnostic cap 150) | init **PASS**, A3@2560 **PASS** (about 3 min of GPU each); the n = 6 A6@2560 item is now held by the diagnostic cap (superseded by 4y); results: real_gradient_d1/D1_RESULTS.md (n = 6, descriptive) |
| 4x | D1-ext: same A3@2560 checkpoint, up to 48 prompt groups (hybrid Gram), pre-registered predictions in D1X_PREREG.md | 5070 Ti | 30 min, inside the existing diagnostic cap | **PASS** (44 groups, 38 confirmatory; R1 reproducibility ≤ 5e-4). Confirmed: P2 (local term has nonzero mean, permuted placebo does not → A6 is not a control variate of A3 here), P3, P5. Not confirmed: P1 (not estimable), P4 and P8 (opposite sign), P9. real_gradient_d1/D1X_RESULTS.md |
| 4y | D1-ext at the second checkpoint A6@2560 (controller phase 7, independent review ADOPT), pre-registered in D1X_A6_PREREG.md before deployment | 5070 Ti | 30 min, inside the diagnostic cap | **PASS** (job 1480, 44 groups). Pre-registered Q1, Q2, Q3 do NOT hold; Q5 holds (real_gradient_d1/D1X_RESULTS.md, A6 section): at A6@2560 the local/tail signal is used up (L mean p = 0.34, tail energy share 0.174, tail/body variance ratio 1.02 vs 3.04), while the body signal remains (A3 snr 0.079, p < 1e-4; unchanged under R0-body). Mirror image of A3@2560 |
| 5 | Phase IV synthetic runs (96 GPU + 18 CPU) and summary | local | — | RUNNING; then summary + over-optimisation curves per RM type |

Fairness budget: cap 1650 GPU-min (user-approved), reserved 785 (350 of them by three failed attempts, kept).
Planned: + 200 (2b) + 550 (2d, deployed) = 1535; 115 left, so a failed long pair cannot be retried without approval. Diagnostic cap 150: reserved 140 (D1-ext A6 included); the old 40-min n = 6 A6 item is held by the cap.

## P1 — robustness to an imperfect RM (see rm_robustness/RM_ROBUSTNESS.md)
- Done on existing audio (REAL; 2 training seeds, shuffled control for one seed, prompt-only CIs): A6@2560
  removes the ending fade-out in 88–93% of clips (A0/A3/B1/A6_perm ≤ 2.5%), tail RM +0.56/+0.88 vs A3 with no
  detectable mean-RM gain, Audiobox PQ −0.38/−0.42. Theory (linearised): E[A6] = (1−λ)E[A3] + λ tr J — double
  centring amplifies any reward component whose coupling is more local than average (quality or bias alike); whether
  the RM is more local than independent evaluators (H-loc) is not yet measured. Minimax aggregation weights in a
  stylised worst-case model give a threshold rule (drop windows whose bias budget ≥ signal) — an aggregation rule, not
  a local-credit multiplier.
- APPROVED, QUEUED/RUNNING (phase 8): pre-registered factorial reward aggregation {R0, R0-body (tail per-second rewards replaced by the
  clip's body mean; tail local credit exactly 0)} × credit {A1, A3, A6} × s42 at 1280 samples ≈ 480 GPU-min
  (+ 300 confirmation seeds; + 225 when the teammate's new RM arrives).
- D1 (REAL, n = 6, exploratory; the SNR ordering and the negative tail–body coupling were NOT confirmed by D1-ext,
  where SNR rises monotonically with λ and the tail–body coupling is positive): intermediate λ (0.25–0.5) had the highest gradient SNR at both checkpoints;
  pooled-std / shrinkage / Huber / R0-body do not raise SNR; the tail reward window couples locally (+) and to the body
  (−). RB4 rewritten scale-free after an independent MAJOR-ISSUES review (v2.1; re-check MINOR, fixed): λ*(b=0) =
  0.21 ± 0.87 / 0.52 ± 0.70, not estimable by the pre-written rule at n = 6. New lemma (proved, checked; reviewed MINOR,
  fixed): tuning λ by gradient SNR picks a larger λ than the variance optimum whenever the local term has an off-A3
  mean; to the extent that component is RM bias, SNR tuning is anti-robust. RB5 (reviewed MINOR, fixed): under
  conditional homoscedasticity, RM error common to a sample's windows loads on global credit (DDPO/NFT) and cancels in
  the local term, anti-correlated error does the opposite; the last 5-s block carries ≈ 3× the Euclidean gradient
  energy per unit credit (0.34–0.36 ± 0.07–0.09 vs ≈ 0.12; D1-ext 0.327 ± 0.044) — consistent with A6's tail exploitation, not a mechanism. Cross-fitted adaptive λ at n = 6 is worse than any fixed λ
  (exploratory; re-run on D1-ext).
- E4 toy (SYNTHETIC, pre-registered): with non-local true quality and a local tail RM bias, A6 − A3 true quality is +0.047
  (3 seeds), not below E3's +0.044, and both arms exploit the tail bias equally → P1, P2 and the strong form fail:
  locality mismatch alone does not make A6 amplify RM bias in this toy. P3 holds (bias 0: A6 − A3 +0.052 vs E0 +0.057,
  all 3 seeds below): a less local true quality shrinks A6's advantage, as RB2 predicts.
- D1-ext (REAL, confirmatory): at the trained A3 checkpoint the A3 mean gradient is no longer detectable (p = 0.19)
  while A6's is (p = 0.003); replacing the last 6 s of reward by the body mean removes all detectable signal for both
  (exploratory) — what this RM can still push is in the tail. The n = 6 SNR levels were inflated about tenfold and the
  tail-cancellation story is retracted.
- APPROVED, QUEUED (phase 8): D1b evaluator-side coupling (regenerate the D1 / D1-ext samples, score per-window Audiobox / MuQ;
  no audio stored) — the only real-model test of H-loc; ≈ 45 GPU-min on a 5070 Ti, diagnostic cap 150 → 195
  (real_gradient_d1/D1B_DESIGN.md).
- D1-ext at A6@2560 (REAL, same seed / prompts / noise as the A3@2560 run): each method uses up the component its credit
  sees best. A3 used up the body and left a tail-only local signal; A6 used up the tail/local signal and left the body.
  Together with the benchmark (A3's body gain comes with better independent metrics, A6's tail gain with worse ones), this is
  consistent with the valuable RM signal being mainly in the body, but does not show it (D1 measures the whole RM; A6's
  pattern also fits generic amplification). It motivates R0-body; the factorial (FACTORIAL_PREREG.md) and D1b test it.
- Across-prompt diversity drop of A6 is present in all three 10 s windows, not only at the ending (evaluation/
  BENCHMARK_2560_RESULTS.md §2). RB8 v1.1 (THEORY, Gaussian toy; independent review MAJOR ISSUES, two v1.0 claims
  retracted): A6 acts like a stronger reward / weaker KL, so a diversity drop identifies neither H-loc nor RM bias, and
  with free sigma even quality-only amplification shrinks within-prompt variance; most of the observed drop must involve
  within-prompt collapse. A6 - A3 has a reproducible prompt-common shift direction (common fraction 0.26 / 0.19, cosine
  0.92 across seeds; placebos small). At 1280 samples the tail RM gain is already present but PQ and diversity are
  unchanged; both drop by 2560, so diversity is not an early-warning signal on this grid. H5 (diversity) stays in the
  factorial pre-registration; H5b now discriminates tail-driven vs generic-amplification-driven collapse.
- Benchmark (REAL, regenerated 2560-sample models, 40 development prompts x 2 seeds): A3 and A6 raise the training RM by
  similar amounts versus base, but A6's gain is almost all in the last 6 s, while its Audiobox PQ/CE/CU, MuQ text
  alignment and across-prompt diversity drop (diversity A6 - A3 = -0.16 / -0.13, permutation p = 0.0005; about -30%).
  A3 and both time-permutation placebos show none of this. This is the most direct evidence so far that time-aligned
  local credit amplifies the RM tail bias. The R0-body x A6 cell of the factorial should test whether removing the
  tail reward removes the diversity and PQ drops.
- RB7 v1.1 (THEORY + REAL check; independent math review MAJOR ISSUES, fixed): one reward spike erases the other samples'
  information in group-standardized credit (O(1/|Δ|)), and A6's local credit concentrates on the spike second (limit
  (T − 1)√(G − 1) ≈ 50). The local credit itself is unbounded (1/s, spike or not); v1.0 wrongly called the spike limit a
  bound. The real D1-ext per-second rewards show no isolated-spike tails against a Gaussian null with the same covariance
  (kurtosis p 0.55–0.67), but the check has low power against moderate tails. Run rm_robustness/code/heavy_tail_check.py on
  the new RM before training.
- E5 (SYNTHETIC, COMPLETE - results in rm_robustness/E5_BA_PREREG.md; pre-registered, hashes pinned before any run): R0-body × A6 and the ρ_tail
  selection rule in the E4 toy (bias 0 / 1 / 3, 24 CPU runs). Complete: 24 of 24 runs.
- D1-ext at A6@2560: judge script and subset wrapper pinned before data (real_gradient_d1/D1X_A6_PREREG.md addendum,
  results/D1X_A6_PREREG_HASHES.txt).
- phase4/results/p4lr and the newer phase4/results/p4 JSONs are SYNTHETIC runs from the Phase IV LR pool, which was still
  running at an earlier push (see the p4lr count note in the banner above: 60 p4lr runs, all published; the 30 A6_l0.05
  jobs were deferred and are listed in phase4/synth/p4_gpu_deferred.json). Do not read them as real results.
- RB3-V (THEORY + REAL V; independent math review MINOR ISSUES, all fixed in v1.1): with correlated window noise the minimax aggregation
  threshold moves (a window can be dropped although its bias is below its signal, or kept as a noise hedge although
  its bias is larger), and the [0,1] restriction is no longer free in general (exact certificate + counterexample).
  With the measured per-second reward covariance (within-body 0.70, within-tail 0.84, tail–body 0.11 ± 0.07) the tail
  weight is still 0 whenever bias/signal ≥ 1.5, partial weights shrink because the tail windows share noise, and the
  certificate passes in all 243 configurations.
- Adaptive credit (P1 #6, exploratory on D1-ext): a cross-fitted λ̂ (mean 0.77, SD 0.25 across folds) gives snr 0.019,
  below every fixed λ ≥ 0.5; pooled std / shrinkage / Huber give no gain (P1 #7). Not pursued further.
- Algorithm selection (P1 #9, rm_robustness/RB6_ALGORITHM_SELECTION.md): first choice bias-aware reward aggregation +
  temporal credit (R0-body / minimax weights × A6), second an RM-saturation stopping rule; tested by the factorial
  above (needs approval).
- Next without new compute: over-optimisation curves per synthetic RM type once the Phase IV LR pool ends.
- Cross-RM protocol (when the new RM is delivered and frozen): counterfactual audit of the new RM, re-score the
  existing 2560 panels, then the three new-RM factorial cells.

## Never
Frozen prompts 301–600, paid compute, force push, merging formal branches, editing formal train/credit code or
running snapshots, taking over RM training.
