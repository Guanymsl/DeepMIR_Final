# BENCHMARK_10S_AUTO — Track A (10-s instrumental, reward = M3 (gate NOT_ACCEPTED; licence fields pending))

Generated 2026-12-16T13:23:04Z by `code/export_bundle10s.py` from controller outcomes. Do not edit by hand.

Paired mean difference vs A0 (ACE-Step, same prompts and seeds) [95% CI], d_z. 20 prompts × 16 clips per side; one training seed (42).

| Method | upd | Status | M3 | CLAP | MQA | PQ | CE | CU | PC | MuQ | Div. ratio | bw30 (Hz) | bw30<4k share | train GPU-h |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ACE-Step A0 (absolute means) | 0 | Completed | -0.758 | 0.247 | not run | 7.672 | 6.396 | 7.637 | 4.378 | 0.166 | 1.00 | 5406 | 0.519 | 0 |
| Standard DiffusionNFT (A3) | 160 | Completed | +0.613 [+0.510, +0.729], 2.41 | -0.004 [-0.030, +0.021], -0.06 | not run | +0.092 [+0.014, +0.177], 0.48 | +0.427 [+0.307, +0.558], 1.46 | +0.258 [+0.174, +0.351], 1.25 | -0.140 [-0.226, -0.048], -0.66 | -0.005 [-0.030, +0.019], -0.09 | 0.82 | -1799 [-2131, -1474], -2.31 | 0.728 | 0.42 |
| Standard DiffusionNFT (A3) | 640 | Stopped by rule (A3 u160 DEGENERATE; SCREEN_GUARD_PREREG N2) | — | — | — | — | — | — | — | — | — | — | — | — |
| Standard DDPO (A1) | 160 | Completed | +0.085 [+0.013, +0.169], 0.47 | -0.020 [-0.036, -0.005], -0.55 | not run | -0.136 [-0.226, -0.043], -0.63 | -0.089 [-0.191, +0.012], -0.37 | -0.256 [-0.348, -0.166], -1.20 | -0.057 [-0.121, -0.002], -0.40 | -0.029 [-0.048, -0.011], -0.68 | 1.00 | -41.821 [-252, +144], -0.09 | 0.487 | 0.50 |
| Standard DDPO (A1) | 640 | Completed | +0.680 [+0.525, +0.850], 1.82 | -0.039 [-0.064, -0.016], -0.70 | not run | +0.324 [+0.183, +0.485], 0.93 | +0.645 [+0.432, +0.874], 1.26 | +0.467 [+0.321, +0.637], 1.27 | +0.402 [+0.250, +0.554], 1.13 | -0.069 [-0.091, -0.045], -1.29 | 0.85 | +173 [-117, +477], 0.25 | 0.397 | 2.06 |

Flags (REWARD_HACKING_MONITOR_PREREG):

- Standard DiffusionNFT (A3) u160: REWARD_RISES, OVEROPT_SUSPECT, DEGENERATE; overopt conditions 3_bandwidth
- Standard DDPO (A1) u160: REWARD_RISES, OVEROPT_SUSPECT; overopt conditions 1_clap, 2_pq_or_ce, 3_bandwidth
- Standard DDPO (A1) u640: REWARD_RISES, OVEROPT_SUSPECT; overopt conditions 1_clap, 3_bandwidth

## LR screening (78 dev_screen_instr prompts, ΔM3 vs A0, pre-registered selection)

| arm | lr | ΔM3 | guard_ok | train reward first20 → last20 | selected |
|---|---|---|---|---|---|
| A3 | 1e-5 | +0.009 | True | -0.910 → -0.939 |  |
| A3 | 4e-5 | +0.116 | True | -0.911 → -0.833 |  |
| A3 | 1e-4 | +0.572 | True | -0.906 → -0.320 | yes (grid edge) |
| A1 | 1e-4 | -0.007 | True | -1.024 → -1.053 |  |
| A1 | 3e-4 | -0.013 | True | -1.067 → -1.015 |  |
| A1 | 6e-4 | +0.099 | True | -1.077 → -1.353 | yes (grid edge) |

## Item status

| item | status | elapsed (s) |
|---|---|---|
| t22_a0_screenref | Completed | 166 |
| t22_screen_a3_lr1em5 | Completed | 1724 |
| t22_screen_a3_lr4em5 | Completed | 1749 |
| t22_screen_a3_lr1em4 | Completed | 1703 |
| t22_panel_a3_u160 | Completed | 567 |
| t22_eval_a3_u160 | Failed | 74 |
| t22_eval_a3_u160_r2 | Completed | 155 |
| t22_formal_a3 | Stopped by rule (A3 u160 DEGENERATE; SCREEN_GUARD_PREREG N2) | — |
| t22_panel_a3_u640 | Stopped by rule (A3 u160 DEGENERATE; SCREEN_GUARD_PREREG N2) | — |
| t22_eval_a3_u640 | Stopped by rule (A3 u160 DEGENERATE; SCREEN_GUARD_PREREG N2) | — |
| t22_screen_a1_lr1em4 | Completed | 2051 |
| t22_screen_a1_lr3em4 | Completed | 2054 |
| t22_screen_a1_lr6em4 | Completed | 1992 |
| t22_panel_a1_u160 | Completed | 564 |
| t22_eval_a1_u160 | Completed | 125 |
| t22_formal_a1 | Failed | 2226 |
| t22_formal_a1_r2 | Completed | 5640 |
| t22_panel_a1_u640 | Completed | 576 |
| t22_eval_a1_u640 | Completed | 128 |
| t22bon_gen_a0 | Completed | 525 |
| t22bon_gen_a3_u160 | Completed | 526 |
| t22bon_gen_a1_u160 | Completed | 523 |
| t22bon_score_a0 | Completed | 112 |
| t22bon_score_a3_u160 | Completed | 108 |
| t22bon_score_a1_u160 | Completed | 106 |
| t22bon_gen_a1_u640 | Failed | 0 |
| t22bon_score_a1_u640 | Pending | — |
| t22bon_gen_a1_u640_r2 | Running | — |
| t22bon_score_a1_u640_r2 | Pending | — |

Notes:
- single training seed (42): CIs cover prompt and sampling variation, not training-seed variation
- 20 dev_panel_instr prompts x k=16 per side; paired vs A0 with prompt-cluster bootstrap B=10000
- the frozen final holdout was never opened
- MQAScore omitted in Phase 22 by pre-registration (N6); run separately if needed
- CLAP and M3 share a CLAP encoder: CLAP is not fully independent evidence
