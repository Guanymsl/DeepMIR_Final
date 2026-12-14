# AGENT_HANDOFF (2026-12-14, Claude)

For the next agent or teammate (Codex or Claude). Start with `NEXT_ACTIONS.md`. Every claim below is labelled as
REAL (real model or audio), THEORY or SYNTHETIC/CALIBRATED.

## What is in this folder
| folder | content | status |
|---|---|---|
| `evaluation/` | Standardised evaluation pipeline: manifest validation, cached extractors, metrics with standard and labelled corrected variants, Monte Carlo reliability, tests | Pipeline and tests pass; the benchmark report is still being built (local CPU) |
| `phase4/` | Phase IV research: estimation theory (U1/U1′: unbiased quadratic credit class, no UMVQUE, CV/BLUE/MIVQUE/REML equivalences), novelty audit (downgraded where prior work overlaps), synthetic runs, minimax control-variate Monte Carlo (t6; the t3 run is invalid and kept with a label) | Synthetic GPU runs still running; summaries are partial and descriptive only |
| `rm_robustness/` | Imperfect-RM study: counterfactual bias map, amplification analysis on existing audio, bias decomposition (RB1/RB2), minimax aggregation weights (RB3), pre-registered factorial | v2 after an independent math review (v1 had major issues and is kept as superseded) |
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
  - The DDPO LR screen (1e-4 / 6e-4, 5090) and the D1 diagnostic (5070 Ti) are deployed through the single controller.
  - Budget: fairness cap 1650 GPU-min, 1625 planned; separate diagnostic cap 150.
- **D1 analysis tooling:** `real_gradient_d1/` (added when results exist).
  - Any block-constant credit design is evaluated exactly from the stored Gram.
  - It computes the U1′ control-variate test (is A6's local term mean-zero? CV-optimal λ*), pooled/shrinkage/Huber/body-only estimators, block-wise λ*, and RM-side locality along the A3 direction.

## Process facts that matter
- One controller is the only formal submitter, and it pauses with a HOLD file.
- Claude-written launchers are admitted only after an independent Claude-agent review. The pinned report must start with `DISPOSITION: ADOPT` and the all-PASS `CHECKS:` line, and must name the bundle hash.
- The reviewer is recorded as `Claude-independent`. The first DDPO screen version was rejected (card-type mismatch; the gate did not read the verdict), fixed, and adopted.
- Failed attempts and their budget reservations are kept, not refunded.
- Never touch the frozen final prompts, retrain the RM (a teammate owns it), or edit formal train/credit code or running snapshots.
