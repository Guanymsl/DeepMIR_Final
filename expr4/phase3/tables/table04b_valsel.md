# Table 04b: validation-selected EMA checkpoints (secondary)

- Prereg §7 rule, fixed before any test result: EMA candidates {10, 20, 25, 30, 40, 50} with validation ΔCLAP ≥ −0.01 and ΔKL-PaSST ≤ +0.05 vs Base; highest validation mean (z_M3 + z_AB)/2; ties to the earlier update. Base: see table04.
- ↑ higher is better, ↓ lower is better; centroid / rolloff are diagnostics without a direction.
- 100 TEST prompts, one clip per prompt, CFG 1, 50 steps, 10 s, seed rule formal_test, all clips generated and scored on the same RTX 5090 with one evaluator (prereg §8, A2.2).
- Seed 42 is primary (A4); seeds 43 / 44 are replications. CIs (CSV columns *_ci_low/_ci_high) are unpaired prompt-bootstrap CIs of each mean; for arm differences use the paired table05.
- M3, CE, PQ, AB z, R1, R2 are optimized rewards, not independent quality evidence. The test set selected nothing.
- comparability_status: comparable (RTX 5090, formal_test seeds, same evaluator) for every row; B1-B3 rows are recipe-level comparisons only.

| arm | seed | update | checkpoint_type | n_prompts | M3 ↑ | CE ↑ | PQ ↑ | AB z ↑ | R1 ↑ | R2 ↑ | CLAP ↑ | FAD ↓ | KL-PaSST ↓ | comparability_status | centroid Hz (diag.) | rolloff85 Hz (diag.) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R0 | 42 | 30 | ema | 100 | -0.878 | 6.149 | 7.457 | 0.066 | 0.022 | -0.351 | 0.249 | 6.36 | 1.522 | comparable | 2166.919 | 4092.428 |
| R0 | 43 | 10 | ema | 100 | -0.880 | 6.158 | 7.459 | 0.071 | 0.024 | -0.349 | 0.249 | 6.35 | 1.515 | comparable | 2167.394 | 4093.694 |
| R0 | 44 | 40 | ema | 100 | -0.879 | 6.159 | 7.456 | 0.069 | 0.024 | -0.348 | 0.248 | 6.37 | 1.521 | comparable | 2167.641 | 4095.317 |
| R1 | 42 | 25 | ema | 100 | -0.877 | 6.158 | 7.456 | 0.069 | 0.025 | -0.350 | 0.250 | 6.34 | 1.519 | comparable | 2167.001 | 4093.348 |
| R1 | 43 | 10 | ema | 100 | -0.877 | 6.157 | 7.459 | 0.070 | 0.026 | -0.345 | 0.249 | 6.34 | 1.518 | comparable | 2167.625 | 4095.117 |
| R1 | 44 | 20 | ema | 100 | -0.875 | 6.159 | 7.459 | 0.071 | 0.027 | -0.345 | 0.249 | 6.35 | 1.523 | comparable | 2167.609 | 4093.781 |
| R2 | 42 | 40 | ema | 100 | -0.877 | 6.154 | 7.458 | 0.069 | 0.025 | -0.348 | 0.251 | 6.35 | 1.515 | comparable | 2167.072 | 4092.474 |
| R2 | 43 | 40 | ema | 100 | -0.876 | 6.159 | 7.456 | 0.069 | 0.025 | -0.348 | 0.249 | 6.34 | 1.518 | comparable | 2167.197 | 4094.152 |
| R2 | 44 | 20 | ema | 100 | -0.876 | 6.155 | 7.457 | 0.068 | 0.025 | -0.347 | 0.249 | 6.35 | 1.521 | comparable | 2167.266 | 4093.562 |
