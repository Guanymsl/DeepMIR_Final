# NEXT_ACTIONS (2026-12-14, Claude; updated at each push)

Status legend: RUNNING / QUEUED (in the controller) / REVIEW (launcher under independent review) / WAITING (needs
an input) / NEEDS APPROVAL (extra compute beyond the user-approved caps). All formal GPU work goes through the single
existing controller (no second executor). Reviews of Claude-written launchers are by an independent Claude agent and
are recorded as such (never as Codex).

## P0 — fair baselines and evaluation
| # | item | hardware | compute | status |
|---|---|---|---|---|
| 1 | A1 DDPO continuation 640 → 2560 samples (lr 3e-4, s42), KL guard 0.05, paired 1280/2560 panels vs same-seed A3 | 5090 | 160 min | **PASS** (retry1; worst 20-update transition-KL window 0.0010 ≤ 0.05; 24 pairs: A1 − A3 training RM +0.18 at 1280, −0.065 at 2560 — descriptive; trailing silence +0.2 / +0.4 s) |
| 2a | NFT LR high / low (A3/A6, s42) | 5090 | 2 × 120 min | QUEUED (one job per lane; starts after #1) |
| 2b | DDPO LR screen 1e-4 / 6e-4 at 1280 samples (fresh, same trainer snapshot and config as the archived 3e-4 parent; 3e-4 comes from #1) | 5090 (same card type as the 3e-4 point and the A3 control) | 2 × 100 min | ADOPTED and deployed (v1 rejected: card type and gate verdict check; v2 independent review ADOPT); gate opened by #1 = PASS |
| 2c | LR selection per method (independent CLAP/Audiobox regression gate first, ties → lower LR; development prompts only) | CPU | — | WAITING for #2a/#2b |
| 2d | Long pairs s43 / s44 (exact paired schedules, 2560 samples) | 5070 Ti lanes | 2 × 320 min | WAITING for #2c; launcher to be written and reviewed |
| 3 | Standard benchmark (all metrics computable from local caches; standard definitions kept, corrected variants labelled) | CPU | — | RUNNING (report / benchmark build) |
| 4 | D1 real-gradient block Gram / covariance, s45 init + A3@2560 + A6@2560 | 5070 Ti × 2 | 3 × 40 min (separate diagnostic cap 150) | ADOPTED and deployed (v1 rejected: imported an unpinned copy of a module; v2 ADOPT); queued on the 5070 Ti lanes |
| 5 | Phase IV synthetic runs (96 GPU + 18 CPU) and summary | local | — | RUNNING; then summary + over-optimisation curves per RM type |

Fairness budget: cap 1650 GPU-min (user-approved), reserved 545 (350 of them by the three failed attempts, kept).
Planned: + 240 (2a) + 200 (2b) + 640 (2d) = 1625.

## P1 — robustness to an imperfect RM (see rm_robustness/RM_ROBUSTNESS.md)
- Done on existing audio (REAL; 2 training seeds, shuffled control for one seed, prompt-only CIs): A6@2560
  removes the ending fade-out in 88–93% of clips (A0/A3/B1/A6_perm ≤ 2.5%), tail RM +0.56/+0.88 vs A3 with no
  detectable mean-RM gain, Audiobox PQ −0.38/−0.42. Theory (linearised): E[A6] = (1−λ)E[A3] + λ tr J — double
  centring amplifies any reward component whose coupling is more local than average (quality or bias alike); whether
  the RM is more local than independent evaluators (H-loc) is not yet measured. Minimax aggregation weights in a
  stylised worst-case model give a threshold rule (drop windows whose bias budget ≥ signal) — an aggregation rule, not
  a local-credit multiplier.
- NEEDS APPROVAL: pre-registered factorial reward aggregation {R0, R0-body (tail per-second rewards replaced by the
  clip's body mean; tail local credit exactly 0)} × credit {A1, A3, A6} × s42 at 1280 samples ≈ 480 GPU-min
  (+ 300 confirmation seeds; + 225 when the teammate's new RM arrives).
- Next without new compute: offline adaptive credit from the D1 Gram; pooled-std / shrinkage / Huber / min-MSE
  estimators on D1; test U1′ on D1 (is A6 on the control-variate line?); minimax for T > 2 with group centring;
  over-optimisation curves per synthetic RM type (prediction: worst for the tail-bias environment).
- Cross-RM protocol (when the new RM is delivered and frozen): counterfactual audit of the new RM, re-score the
  existing 2560 panels, then the three new-RM factorial cells.

## Never
Frozen prompts 301–600, paid compute, force push, merging formal branches, editing formal train/credit code or
running snapshots, taking over RM training.
