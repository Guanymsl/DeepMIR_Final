# Table 04: final test metrics (primary: update-50 EMA)

- Primary fixed checkpoint: EMA at update 50 for R0/R1/R2. B0 = Base; B1/B2/B3 = existing raw r200 weights (no EMA), seed 42.
- ↑ higher is better, ↓ lower is better; centroid / rolloff are diagnostics without a direction.
- 100 TEST prompts, one clip per prompt, CFG 1, 50 steps, 10 s, seed rule formal_test, all clips generated and scored on the same RTX 5090 with one evaluator (prereg §8, A2.2).
- Seed 42 is primary (A4); seeds 43 / 44 are replications. CIs (CSV columns *_ci_low/_ci_high) are unpaired prompt-bootstrap CIs of each mean; for arm differences use the paired table05.
- M3, CE, PQ, AB z, R1, R2 are optimized rewards, not independent quality evidence. The test set selected nothing.
- comparability_status: comparable (RTX 5090, formal_test seeds, same evaluator) for every row; B1-B3 rows are recipe-level comparisons only.

| arm | seed | update | checkpoint_type | n_prompts | M3 ↑ | CE ↑ | PQ ↑ | AB z ↑ | R1 ↑ | R2 ↑ | CLAP ↑ | FAD ↓ | KL-PaSST ↓ | comparability_status | centroid Hz (diag.) | rolloff85 Hz (diag.) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B0 | NA | 0 | base | 100 | -0.880 | 6.154 | 7.455 | 0.066 | 0.022 | -0.350 | 0.249 | 6.34 | 1.520 | comparable | 2167.186 | 4093.507 |
| B1 | 42 | 200 | raw r200 (existing) | 100 | -0.888 | 6.058 | 7.402 | -0.012 | -0.023 | -0.428 | 0.231 | 6.29 | 1.504 | comparable, recipe-level | 2214.187 | 4205.183 |
| B2 | 42 | 200 | raw r200 (existing) | 100 | -0.568 | 5.972 | 6.703 | -0.546 | -0.082 | -0.604 | 0.135 | 12.23 | 2.043 | comparable, recipe-level | 631.772 | 867.619 |
| B3 | 42 | 200 | raw r200 (existing) | 100 | -0.673 | 6.433 | 7.581 | 0.277 | 0.261 | -0.110 | 0.256 | 6.80 | 1.539 | comparable, recipe-level | 1969.791 | 3702.110 |
| R0 | 42 | 50 | ema | 100 | -0.874 | 6.165 | 7.461 | 0.075 | 0.030 | -0.343 | 0.249 | 6.34 | 1.513 | comparable | 2167.041 | 4093.664 |
| R0 | 43 | 50 | ema | 100 | -0.879 | 6.161 | 7.458 | 0.072 | 0.025 | -0.350 | 0.247 | 6.37 | 1.517 | comparable | 2167.537 | 4093.913 |
| R0 | 44 | 50 | ema | 100 | -0.877 | 6.161 | 7.456 | 0.070 | 0.025 | -0.346 | 0.250 | 6.34 | 1.517 | comparable | 2166.653 | 4093.136 |
| R1 | 42 | 50 | ema | 100 | -0.876 | 6.163 | 7.456 | 0.071 | 0.026 | -0.346 | 0.248 | 6.34 | 1.516 | comparable | 2167.211 | 4094.662 |
| R1 | 43 | 50 | ema | 100 | -0.878 | 6.162 | 7.457 | 0.072 | 0.025 | -0.347 | 0.250 | 6.35 | 1.520 | comparable | 2167.780 | 4095.448 |
| R1 | 44 | 50 | ema | 100 | -0.878 | 6.158 | 7.457 | 0.070 | 0.025 | -0.346 | 0.247 | 6.35 | 1.516 | comparable | 2166.990 | 4094.708 |
| R2 | 42 | 50 | ema | 100 | -0.874 | 6.165 | 7.458 | 0.074 | 0.029 | -0.342 | 0.249 | 6.35 | 1.518 | comparable | 2166.642 | 4093.107 |
| R2 | 43 | 50 | ema | 100 | -0.877 | 6.160 | 7.461 | 0.073 | 0.027 | -0.348 | 0.247 | 6.36 | 1.518 | comparable | 2167.320 | 4094.579 |
| R2 | 44 | 50 | ema | 100 | -0.875 | 6.164 | 7.458 | 0.073 | 0.028 | -0.343 | 0.250 | 6.35 | 1.516 | comparable | 2167.356 | 4094.482 |
