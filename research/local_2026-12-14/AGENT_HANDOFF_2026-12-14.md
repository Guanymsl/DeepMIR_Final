# AGENT_HANDOFF (2026-12-14, Claude)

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

For the next agent or teammate (Codex or Claude). Start with `NEXT_ACTIONS.md`. Every claim below is labelled as
REAL (real model or audio), THEORY or SYNTHETIC/CALIBRATED.

## What is in this folder
| folder | content | status |
|---|---|---|
| `evaluation/` | Standardised evaluation pipeline: manifest validation, cached extractors, metrics with standard and labelled corrected variants, Monte Carlo reliability, tests | Pipeline and tests pass; benchmark for the regenerated 2560-sample models done (`BENCHMARK_2560_RESULTS.md`): A6 raises the RM only in the tail while independent metrics and across-prompt diversity (-30%) drop; A3 and the placebos do not |
| `phase4/` | Phase IV research: estimation theory (U1/U1′: unbiased quadratic credit class, no UMVQUE, CV/BLUE/MIVQUE/REML equivalences), novelty audit (downgraded where prior work overlaps), synthetic runs, minimax control-variate Monte Carlo (t6; the t3 run is invalid and kept with a label) | Synthetic GPU runs complete (all queued outputs exist; deferred jobs listed separately); summaries are descriptive only |
| `rm_robustness/` | Imperfect-RM study: counterfactual bias map, amplification analysis on existing audio, bias decomposition (RB1/RB2), minimax aggregation weights (RB3), pre-registered factorial | v2 after an independent math review (v1 had major issues and is kept as superseded) |
| `real_gradient_d1/` | D1 real-gradient diagnostics: exploratory n = 6 (D1_RESULTS.md, partly retracted) and the pre-registered confirmatory D1-ext (D1X_PREREG.md, D1X_RESULTS.md, 38 groups at A3@2560); analysis code with tests | D1-ext done (A3@2560 and A6@2560); D1b queued (phase 8) |
| `fairness_panel/` | Atlas of every checkpoint already evaluated on the 24 development validation prompts, with paired prompt-bootstrap CIs; independent Audiobox/MuQ scores for the LR screen and s42 reference panels | REAL, existing audio only |
| `CONTROLLER_MAINTENANCE_2026-12-14.md` | Public summary of the controller repair and of the independent-review gate | Deployed; full record with hashes is kept next to the controller |

## Key results so far
- **REAL:** at 2560 samples A6 removes the ending fade-out in 88–93% of clips (A0/A3/B1/A6_perm ≤ 2.5%).
  - Compared with A3, A6 raises the tail RM by +0.56/+0.88 and gives no detectable mean-RM gain.
  - Audiobox PQ is 0.38–0.42 lower.
  - The time-shuffled control does not show this.
  - Limits: two training seeds; the shuffled control exists for one seed only; Audiobox is not a human rating.
- **THEORY:** linearised, E[A6] = (1−λ)E[A3] + λ tr J.
  - Double centring adds the diagonal part of the reward–score coupling.
  - It amplifies any reward component (quality or bias) whose coupling is more local than average.
  - It is immune only to a bias that every second shares.
  - Whether the RM bias is more local than true quality (H-loc) is not yet measured. The D1 gradient diagnostic measures the RM side.
- **Fair baselines:**
  - The A2 smoke test passed (max transition KL 0.00095).
  - The A1 DDPO continuation passed (worst KL window 0.0010). Against the same-seed A3, training RM was +0.18 at 1280 and −0.065 at 2560 (24 pairs, descriptive).
  - The DDPO LR screen (1e-4 / 6e-4, 5090) and the D1 / D1-ext diagnostics (5070 Ti) are deployed through the single controller.
  - Budget: fairness cap 1650 GPU-min, reserved 885 (DDPO 1e-4 screen included), planned 1535 with the long pairs; separate diagnostic cap 150, reserved 140 after D1-ext A6 (controller phase 7, PASS).
  - One self-inflicted incident (a check on a controller copy submitted a job that failed in 0 s, no cost) is recorded in CONTROLLER_MAINTENANCE.
- **REAL, D1-ext (confirmatory, pre-registered, A3@2560, 38 groups):**
  - A6's local term has a clearly nonzero mean, and the time-permuted placebo does not. So A6 is not a control-variate version of A3 there: it changes the expected update.
  - At this trained A3 checkpoint the A3 mean gradient is no longer detectable (p = 0.19), while A6's is (p = 0.003).
  - With the last 6 s of reward replaced by the body mean, neither shows any detectable signal (exploratory).
  - The tail block carries about 3× the Euclidean gradient energy per unit credit.
  - Not confirmed: λ* < 1 (not estimable), the tail-cancellation and tail-guard effects (both retracted), and an SNR peak at intermediate λ.
- **REAL, D1-ext at A6@2560 (pre-registered; same seed, prompts and noise):** Q1, Q2, Q3 do not hold, Q5 holds. A6 has used up its local/tail signal (L mean not detectable, p = 0.34; tail energy share 0.174; tail/body reward variance ratio 1.02 vs 3.04 at A3), while the body signal remains (A3 snr 0.079, p < 1e-4, unchanged under R0-body). Mirror image of A3@2560. The two checkpoints differ in training method, not progress; at A6@2560 E L is not detectable but λ = 1 raises MSE by ~11%, so A6 is not a variance-reducing control variate at either checkpoint.
- **REAL, benchmark (regenerated 2560-sample models, 2 seeds):** A6's RM gain is in the last 6 s while Audiobox PQ/CE/CU, MuQ text alignment and across-prompt diversity drop (diversity -30%, in all three 10 s windows); A3 and both placebos show none of this. RB8 v1.1 (THEORY, Gaussian toy; review MAJOR ISSUES, two v1.0 claims retracted): a diversity drop identifies neither H-loc nor RM bias (A6 acts like a stronger reward / weaker KL; most of the drop is within-prompt collapse). Diversity stays in the factorial pre-registration (H5).
- **SYNTHETIC, E4:** non-local true quality plus a local tail RM bias does not make A6 worse than A3 (both exploit the bias equally). The pre-registered hypothesis is falsified in this toy. P3 holds: a less local true quality shrinks A6's advantage (+0.052 vs +0.057, all 3 seeds).
- **SYNTHETIC, E5 (complete, results in the file; pre-registered `rm_robustness/E5_BA_PREREG.md`):** tests R0-body × A6 and the ρ_tail selection rule in the E4 toy at bias 0 / 1 / 3.
- **REAL, development panel:** at LR 2.5e-6 both arms barely move from near-base (A6 − A3 R +0.001). At LR 4e-5 / 640 samples, A6 − A3 gives Audiobox PQ −0.33 [−0.51, −0.17] with no mean-RM gain, and A6 already removes all trailing silence. At 2560, A6 lowers CLAP versus near-base by 0.039 (CI < 0), while A3 and A1 do not.
- **Long pairs:** s43/s44, same LR 1e-5, RTX 5090. Deployed (controller phase 6) after an independent review; queued behind the DDPO screens. Per-method LR tuning per the fairness protocol does not fit the approved budget, and this is stated as a decision.
- **THEORY + REAL V, RB3-V:** the minimax reward-aggregation weights under correlated window noise. The tail weight stays 0 when bias/signal ≥ 1.5. The tail windows share noise (within-tail correlation 0.84), so partial weights shrink. Negative weights do not help with the measured covariance.
- **THEORY + REAL check, RB7 v1.1 (independent review MAJOR ISSUES, fixed):** a single reward spike erases the information in group-standardized credit, and A6's local credit concentrates on the spike second. A6's local credit is unbounded (1/s); v1.0 wrongly stated a bound. The real D1-ext per-second rewards show no isolated spikes against a Gaussian null with the same covariance, but the check has low power against moderate tails.
- **Algorithm choice:** `rm_robustness/RB6_ALGORITHM_SELECTION.md`. First choice: bias-aware reward aggregation plus temporal credit. Credit-side adaptivity and robust estimators show no gain on real gradients.
- **D1 analysis tooling:** `real_gradient_d1/`.
  - Any block-constant credit design is evaluated exactly from the stored Gram.
  - It computes the U1′ control-variate test (is A6's local term mean-zero? CV-optimal λ*), pooled/shrinkage/Huber/body-only estimators, block-wise λ*, and RM-side locality along the A3 direction.

## Process facts that matter
- One controller is the only formal submitter, and it pauses with a HOLD file.
- Claude-written launchers are admitted only after an independent Claude-agent review. The pinned report must start with `DISPOSITION: ADOPT` and the all-PASS `CHECKS:` line, and must name the bundle hash.
- The reviewer is recorded as `Claude-independent`. The first DDPO screen version was rejected (card-type mismatch; the gate did not read the verdict), fixed, and adopted.
- Failed attempts and their budget reservations are kept, not refunded.
- Never touch the frozen final prompts, retrain the RM (a teammate owns it), or edit formal train/credit code or running snapshots.
