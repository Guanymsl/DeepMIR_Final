# Table 04c: raw (non-EMA) weights at update 50 (secondary)

- Raw LoRA weights at update 50 (the rollout policy's trainable weights, not the EMA). Base: see table04.
- ↑ higher is better, ↓ lower is better; centroid / rolloff are diagnostics without a direction.
- 100 TEST prompts, one clip per prompt, CFG 1, 50 steps, 10 s, seed rule formal_test, all clips generated and scored on the same RTX 5090 with one evaluator (prereg §8, A2.2).
- Seed 42 is primary (A4); seeds 43 / 44 are replications. CIs (CSV columns *_ci_low/_ci_high) are unpaired prompt-bootstrap CIs of each mean; for arm differences use the paired table05.
- M3, CE, PQ, AB z, R1, R2 are optimized rewards, not independent quality evidence. The test set selected nothing.
- comparability_status: comparable (RTX 5090, formal_test seeds, same evaluator) for every row; B1-B3 rows are recipe-level comparisons only.

| arm | seed | update | checkpoint_type | n_prompts | M3 ↑ | CE ↑ | PQ ↑ | AB z ↑ | R1 ↑ | R2 ↑ | CLAP ↑ | FAD ↓ | KL-PaSST ↓ | comparability_status | centroid Hz (diag.) | rolloff85 Hz (diag.) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R0 | 42 | 50 | raw | 100 | -0.867 | 6.190 | 7.464 | 0.088 | 0.041 | -0.332 | 0.249 | 6.40 | 1.524 | comparable | 2148.404 | 4058.844 |
| R0 | 43 | 50 | raw | 100 | -0.867 | 6.195 | 7.445 | 0.077 | 0.036 | -0.341 | 0.247 | 6.34 | 1.514 | comparable | 2122.678 | 4014.925 |
| R0 | 44 | 50 | raw | 100 | -0.863 | 6.205 | 7.455 | 0.089 | 0.044 | -0.336 | 0.248 | 6.38 | 1.523 | comparable | 2134.329 | 4043.565 |
| R1 | 42 | 50 | raw | 100 | -0.865 | 6.196 | 7.475 | 0.099 | 0.048 | -0.329 | 0.249 | 6.41 | 1.519 | comparable | 2152.880 | 4068.639 |
| R1 | 43 | 50 | raw | 100 | -0.884 | 6.195 | 7.449 | 0.080 | 0.026 | -0.352 | 0.246 | 6.37 | 1.514 | comparable | 2160.091 | 4093.441 |
| R1 | 44 | 50 | raw | 100 | -0.858 | 6.213 | 7.458 | 0.094 | 0.049 | -0.329 | 0.246 | 6.42 | 1.523 | comparable | 2151.602 | 4076.304 |
| R2 | 42 | 50 | raw | 100 | -0.867 | 6.172 | 7.471 | 0.085 | 0.039 | -0.334 | 0.247 | 6.41 | 1.522 | comparable | 2159.174 | 4080.724 |
| R2 | 43 | 50 | raw | 100 | -0.871 | 6.201 | 7.455 | 0.087 | 0.037 | -0.340 | 0.250 | 6.38 | 1.515 | comparable | 2165.208 | 4096.214 |
| R2 | 44 | 50 | raw | 100 | -0.865 | 6.213 | 7.455 | 0.091 | 0.043 | -0.338 | 0.247 | 6.42 | 1.522 | comparable | 2145.287 | 4068.383 |
