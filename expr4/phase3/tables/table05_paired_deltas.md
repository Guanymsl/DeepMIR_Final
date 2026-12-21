# Table 05: paired test deltas vs Base and vs R0 (copied from the test-statistics files)

- delta = arm − comparator, per prompt, over the 100 TEST prompts. ↑ / ↓ give the metric's good direction (centroid / rolloff: diagnostic).
- Numbers are copied from ext/P3_TEST_STATS (seed 42) and ext/P3X_TEST_STATS_s43 / _s44 p3_test_stats.json; nothing is re-bootstrapped here.
- Per-prompt metrics: paired prompt bootstrap of per-prompt deltas, 4000 draws, percentile 95%, numpy default_rng(42) (ext/p3_math.paired_bootstrap via ext/p3_eval.run_test_stats). KL-PaSST is a per-prompt metric (reference of the same prompt) and is bootstrapped like the others.
- FAD (distribution level): FAD difference recomputed in each prompt resample (both generated sets and the references resampled jointly), 1000 draws, percentile 95%, numpy default_rng(42) (ext/score.fad_paired).
- Comparator R0 = R0 EMA u50 of the same training seed. Seed 42 is primary (A4). CIs are prompt uncertainty within one training seed, not seed variability.
- gq_vs_base (CSV): prereg §8 quality gate; NONINF = non-inferior without improvement, which is not equivalence.

| arm | checkpoint | seed | comparator | metric | n_prompts | delta | ci_low | ci_high | GQ vs Base | ci_method |
|---|---|---|---|---|---|---|---|---|---|---|
| B1 | B1 | 42 | Base | M3 ↑ | 100 | -0.009 | -0.076 | 0.056 | FAIL | paired prompt bootstrap (4000) |
| B1 | B1 | 42 | Base | CE ↑ | 100 | -0.095 | -0.224 | 0.024 | FAIL | paired prompt bootstrap (4000) |
| B1 | B1 | 42 | Base | PQ ↑ | 100 | -0.053 | -0.132 | 0.015 | FAIL | paired prompt bootstrap (4000) |
| B1 | B1 | 42 | Base | z_M3 ↑ | 100 | -0.012 | -0.099 | 0.072 | FAIL | paired prompt bootstrap (4000) |
| B1 | B1 | 42 | Base | AB z ↑ | 100 | -0.079 | -0.180 | 0.011 | FAIL | paired prompt bootstrap (4000) |
| B1 | B1 | 42 | Base | R1 ↑ | 100 | -0.045 | -0.132 | 0.035 | FAIL | paired prompt bootstrap (4000) |
| B1 | B1 | 42 | Base | R2 ↑ | 100 | -0.078 | -0.175 | 0.016 | FAIL | paired prompt bootstrap (4000) |
| B1 | B1 | 42 | Base | CLAP ↑ | 100 | -0.018 | -0.030 | -0.007 | FAIL | paired prompt bootstrap (4000) |
| B1 | B1 | 42 | Base | FAD ↓ | 100 | -0.05 | -0.30 | 0.17 | FAIL | FAD resample (1000) |
| B1 | B1 | 42 | Base | KL-PaSST ↓ | 100 | -0.016 | -0.102 | 0.057 | FAIL | paired prompt bootstrap (4000) |
| B1 | B1 | 42 | Base | centroid Hz (diag.) | 100 | 47.001 | 11.882 | 79.817 | FAIL | paired prompt bootstrap (4000) |
| B1 | B1 | 42 | Base | rolloff85 Hz (diag.) | 100 | 111.676 | 44.983 | 186.456 | FAIL | paired prompt bootstrap (4000) |
| B2 | B2 | 42 | Base | M3 ↑ | 100 | 0.312 | -0.004 | 0.640 | FAIL | paired prompt bootstrap (4000) |
| B2 | B2 | 42 | Base | CE ↑ | 100 | -0.181 | -0.597 | 0.233 | FAIL | paired prompt bootstrap (4000) |
| B2 | B2 | 42 | Base | PQ ↑ | 100 | -0.752 | -1.021 | -0.480 | FAIL | paired prompt bootstrap (4000) |
| B2 | B2 | 42 | Base | z_M3 ↑ | 100 | 0.404 | -0.005 | 0.828 | FAIL | paired prompt bootstrap (4000) |
| B2 | B2 | 42 | Base | AB z ↑ | 100 | -0.612 | -0.969 | -0.257 | FAIL | paired prompt bootstrap (4000) |
| B2 | B2 | 42 | Base | R1 ↑ | 100 | -0.104 | -0.485 | 0.274 | FAIL | paired prompt bootstrap (4000) |
| B2 | B2 | 42 | Base | R2 ↑ | 100 | -0.254 | -0.616 | 0.113 | FAIL | paired prompt bootstrap (4000) |
| B2 | B2 | 42 | Base | CLAP ↑ | 100 | -0.114 | -0.140 | -0.087 | FAIL | paired prompt bootstrap (4000) |
| B2 | B2 | 42 | Base | FAD ↓ | 100 | 5.89 | 4.15 | 7.07 | FAIL | FAD resample (1000) |
| B2 | B2 | 42 | Base | KL-PaSST ↓ | 100 | 0.523 | 0.339 | 0.717 | FAIL | paired prompt bootstrap (4000) |
| B2 | B2 | 42 | Base | centroid Hz (diag.) | 100 | -1535.414 | -1779.637 | -1310.826 | FAIL | paired prompt bootstrap (4000) |
| B2 | B2 | 42 | Base | rolloff85 Hz (diag.) | 100 | -3225.888 | -3738.213 | -2744.761 | FAIL | paired prompt bootstrap (4000) |
| B3 | B3 | 42 | Base | M3 ↑ | 100 | 0.207 | 0.165 | 0.250 | FAIL | paired prompt bootstrap (4000) |
| B3 | B3 | 42 | Base | CE ↑ | 100 | 0.280 | 0.201 | 0.365 | FAIL | paired prompt bootstrap (4000) |
| B3 | B3 | 42 | Base | PQ ↑ | 100 | 0.126 | 0.069 | 0.183 | FAIL | paired prompt bootstrap (4000) |
| B3 | B3 | 42 | Base | z_M3 ↑ | 100 | 0.268 | 0.213 | 0.324 | FAIL | paired prompt bootstrap (4000) |
| B3 | B3 | 42 | Base | AB z ↑ | 100 | 0.210 | 0.150 | 0.276 | FAIL | paired prompt bootstrap (4000) |
| B3 | B3 | 42 | Base | R1 ↑ | 100 | 0.239 | 0.191 | 0.291 | FAIL | paired prompt bootstrap (4000) |
| B3 | B3 | 42 | Base | R2 ↑ | 100 | 0.239 | 0.179 | 0.307 | FAIL | paired prompt bootstrap (4000) |
| B3 | B3 | 42 | Base | CLAP ↑ | 100 | 0.007 | -0.001 | 0.015 | FAIL | paired prompt bootstrap (4000) |
| B3 | B3 | 42 | Base | FAD ↓ | 100 | 0.46 | 0.14 | 0.73 | FAIL | FAD resample (1000) |
| B3 | B3 | 42 | Base | KL-PaSST ↓ | 100 | 0.019 | -0.030 | 0.073 | FAIL | paired prompt bootstrap (4000) |
| B3 | B3 | 42 | Base | centroid Hz (diag.) | 100 | -197.395 | -227.057 | -170.014 | FAIL | paired prompt bootstrap (4000) |
| B3 | B3 | 42 | Base | rolloff85 Hz (diag.) | 100 | -391.396 | -467.808 | -325.287 | FAIL | paired prompt bootstrap (4000) |
| R0 | R0_ema_u50 | 42 | Base | M3 ↑ | 100 | 0.005 | -0.001 | 0.012 | PASS | paired prompt bootstrap (4000) |
| R0 | R0_ema_u50 | 42 | Base | CE ↑ | 100 | 0.011 | 0.000 | 0.024 | PASS | paired prompt bootstrap (4000) |
| R0 | R0_ema_u50 | 42 | Base | PQ ↑ | 100 | 0.006 | 0.000 | 0.012 | PASS | paired prompt bootstrap (4000) |
| R0 | R0_ema_u50 | 42 | Base | z_M3 ↑ | 100 | 0.007 | -0.002 | 0.016 | PASS | paired prompt bootstrap (4000) |
| R0 | R0_ema_u50 | 42 | Base | AB z ↑ | 100 | 0.009 | 0.001 | 0.018 | PASS | paired prompt bootstrap (4000) |
| R0 | R0_ema_u50 | 42 | Base | R1 ↑ | 100 | 0.008 | 0.002 | 0.014 | PASS | paired prompt bootstrap (4000) |
| R0 | R0_ema_u50 | 42 | Base | R2 ↑ | 100 | 0.007 | -0.001 | 0.015 | PASS | paired prompt bootstrap (4000) |
| R0 | R0_ema_u50 | 42 | Base | CLAP ↑ | 100 | 0.000 | -0.003 | 0.003 | PASS | paired prompt bootstrap (4000) |
| R0 | R0_ema_u50 | 42 | Base | FAD ↓ | 100 | 0.00 | -0.04 | 0.04 | PASS | FAD resample (1000) |
| R0 | R0_ema_u50 | 42 | Base | KL-PaSST ↓ | 100 | -0.008 | -0.015 | -0.001 | PASS | paired prompt bootstrap (4000) |
| R0 | R0_ema_u50 | 42 | Base | centroid Hz (diag.) | 100 | -0.145 | -1.381 | 1.233 | PASS | paired prompt bootstrap (4000) |
| R0 | R0_ema_u50 | 42 | Base | rolloff85 Hz (diag.) | 100 | 0.157 | -2.570 | 3.329 | PASS | paired prompt bootstrap (4000) |
| R0 | R0_valsel_ema_u30 | 42 | Base | M3 ↑ | 100 | 0.002 | -0.004 | 0.008 | NONINF | paired prompt bootstrap (4000) |
| R0 | R0_valsel_ema_u30 | 42 | Base | CE ↑ | 100 | -0.005 | -0.012 | 0.002 | NONINF | paired prompt bootstrap (4000) |
| R0 | R0_valsel_ema_u30 | 42 | Base | PQ ↑ | 100 | 0.002 | -0.004 | 0.007 | NONINF | paired prompt bootstrap (4000) |
| R0 | R0_valsel_ema_u30 | 42 | Base | z_M3 ↑ | 100 | 0.002 | -0.006 | 0.010 | NONINF | paired prompt bootstrap (4000) |
| R0 | R0_valsel_ema_u30 | 42 | Base | AB z ↑ | 100 | -0.001 | -0.007 | 0.005 | NONINF | paired prompt bootstrap (4000) |
| R0 | R0_valsel_ema_u30 | 42 | Base | R1 ↑ | 100 | 0.001 | -0.005 | 0.006 | NONINF | paired prompt bootstrap (4000) |
| R0 | R0_valsel_ema_u30 | 42 | Base | R2 ↑ | 100 | -0.001 | -0.008 | 0.006 | NONINF | paired prompt bootstrap (4000) |
| R0 | R0_valsel_ema_u30 | 42 | Base | CLAP ↑ | 100 | 0.001 | -0.002 | 0.003 | NONINF | paired prompt bootstrap (4000) |
| R0 | R0_valsel_ema_u30 | 42 | Base | FAD ↓ | 100 | 0.02 | -0.02 | 0.05 | NONINF | FAD resample (1000) |
| R0 | R0_valsel_ema_u30 | 42 | Base | KL-PaSST ↓ | 100 | 0.002 | -0.004 | 0.008 | NONINF | paired prompt bootstrap (4000) |
| R0 | R0_valsel_ema_u30 | 42 | Base | centroid Hz (diag.) | 100 | -0.267 | -1.113 | 0.618 | NONINF | paired prompt bootstrap (4000) |
| R0 | R0_valsel_ema_u30 | 42 | Base | rolloff85 Hz (diag.) | 100 | -1.079 | -2.919 | 0.744 | NONINF | paired prompt bootstrap (4000) |
| R0 | R0_raw_u50 | 42 | Base | M3 ↑ | 100 | 0.013 | 0.004 | 0.021 | NONINF | paired prompt bootstrap (4000) |
| R0 | R0_raw_u50 | 42 | Base | CE ↑ | 100 | 0.037 | 0.017 | 0.062 | NONINF | paired prompt bootstrap (4000) |
| R0 | R0_raw_u50 | 42 | Base | PQ ↑ | 100 | 0.008 | -0.001 | 0.017 | NONINF | paired prompt bootstrap (4000) |
| R0 | R0_raw_u50 | 42 | Base | z_M3 ↑ | 100 | 0.016 | 0.005 | 0.027 | NONINF | paired prompt bootstrap (4000) |
| R0 | R0_raw_u50 | 42 | Base | AB z ↑ | 100 | 0.022 | 0.012 | 0.033 | NONINF | paired prompt bootstrap (4000) |
| R0 | R0_raw_u50 | 42 | Base | R1 ↑ | 100 | 0.019 | 0.011 | 0.028 | NONINF | paired prompt bootstrap (4000) |
| R0 | R0_raw_u50 | 42 | Base | R2 ↑ | 100 | 0.018 | 0.008 | 0.028 | NONINF | paired prompt bootstrap (4000) |
| R0 | R0_raw_u50 | 42 | Base | CLAP ↑ | 100 | 0.000 | -0.003 | 0.003 | NONINF | paired prompt bootstrap (4000) |
| R0 | R0_raw_u50 | 42 | Base | FAD ↓ | 100 | 0.06 | 0.01 | 0.12 | NONINF | FAD resample (1000) |
| R0 | R0_raw_u50 | 42 | Base | KL-PaSST ↓ | 100 | 0.004 | -0.004 | 0.013 | NONINF | paired prompt bootstrap (4000) |
| R0 | R0_raw_u50 | 42 | Base | centroid Hz (diag.) | 100 | -18.782 | -23.529 | -14.335 | NONINF | paired prompt bootstrap (4000) |
| R0 | R0_raw_u50 | 42 | Base | rolloff85 Hz (diag.) | 100 | -34.663 | -42.607 | -26.916 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_ema_u50 | 42 | Base | M3 ↑ | 100 | 0.003 | -0.003 | 0.010 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_ema_u50 | 42 | Base | CE ↑ | 100 | 0.009 | -0.002 | 0.022 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_ema_u50 | 42 | Base | PQ ↑ | 100 | 0.001 | -0.006 | 0.008 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_ema_u50 | 42 | Base | z_M3 ↑ | 100 | 0.004 | -0.004 | 0.013 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_ema_u50 | 42 | Base | AB z ↑ | 100 | 0.005 | -0.004 | 0.014 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_ema_u50 | 42 | Base | R1 ↑ | 100 | 0.004 | -0.002 | 0.011 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_ema_u50 | 42 | Base | R2 ↑ | 100 | 0.004 | -0.005 | 0.013 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_ema_u50 | 42 | Base | CLAP ↑ | 100 | -0.001 | -0.004 | 0.002 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_ema_u50 | 42 | Base | FAD ↓ | 100 | 0.00 | -0.03 | 0.04 | NONINF | FAD resample (1000) |
| R1 | R1_ema_u50 | 42 | Base | KL-PaSST ↓ | 100 | -0.005 | -0.012 | 0.002 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_ema_u50 | 42 | Base | centroid Hz (diag.) | 100 | 0.025 | -1.390 | 1.769 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_ema_u50 | 42 | Base | rolloff85 Hz (diag.) | 100 | 1.155 | -1.639 | 4.999 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_valsel_ema_u25 | 42 | Base | M3 ↑ | 100 | 0.002 | -0.004 | 0.009 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_valsel_ema_u25 | 42 | Base | CE ↑ | 100 | 0.005 | -0.004 | 0.015 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_valsel_ema_u25 | 42 | Base | PQ ↑ | 100 | 0.001 | -0.005 | 0.007 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_valsel_ema_u25 | 42 | Base | z_M3 ↑ | 100 | 0.003 | -0.006 | 0.011 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_valsel_ema_u25 | 42 | Base | AB z ↑ | 100 | 0.003 | -0.004 | 0.011 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_valsel_ema_u25 | 42 | Base | R1 ↑ | 100 | 0.003 | -0.003 | 0.009 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_valsel_ema_u25 | 42 | Base | R2 ↑ | 100 | -0.001 | -0.009 | 0.008 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_valsel_ema_u25 | 42 | Base | CLAP ↑ | 100 | 0.001 | -0.002 | 0.004 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_valsel_ema_u25 | 42 | Base | FAD ↓ | 100 | 0.00 | -0.04 | 0.03 | NONINF | FAD resample (1000) |
| R1 | R1_valsel_ema_u25 | 42 | Base | KL-PaSST ↓ | 100 | -0.002 | -0.008 | 0.005 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_valsel_ema_u25 | 42 | Base | centroid Hz (diag.) | 100 | -0.185 | -1.274 | 1.074 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_valsel_ema_u25 | 42 | Base | rolloff85 Hz (diag.) | 100 | -0.159 | -2.736 | 2.923 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_raw_u50 | 42 | Base | M3 ↑ | 100 | 0.015 | 0.007 | 0.023 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_raw_u50 | 42 | Base | CE ↑ | 100 | 0.042 | 0.023 | 0.066 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_raw_u50 | 42 | Base | PQ ↑ | 100 | 0.020 | 0.014 | 0.026 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_raw_u50 | 42 | Base | z_M3 ↑ | 100 | 0.019 | 0.009 | 0.030 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_raw_u50 | 42 | Base | AB z ↑ | 100 | 0.032 | 0.022 | 0.044 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_raw_u50 | 42 | Base | R1 ↑ | 100 | 0.026 | 0.018 | 0.034 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_raw_u50 | 42 | Base | R2 ↑ | 100 | 0.021 | 0.009 | 0.033 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_raw_u50 | 42 | Base | CLAP ↑ | 100 | 0.000 | -0.003 | 0.003 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_raw_u50 | 42 | Base | FAD ↓ | 100 | 0.07 | 0.01 | 0.13 | NONINF | FAD resample (1000) |
| R1 | R1_raw_u50 | 42 | Base | KL-PaSST ↓ | 100 | -0.001 | -0.009 | 0.007 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_raw_u50 | 42 | Base | centroid Hz (diag.) | 100 | -14.306 | -17.837 | -10.941 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_raw_u50 | 42 | Base | rolloff85 Hz (diag.) | 100 | -24.868 | -30.965 | -18.992 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_ema_u50 | 42 | Base | M3 ↑ | 100 | 0.005 | 0.000 | 0.011 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_ema_u50 | 42 | Base | CE ↑ | 100 | 0.012 | 0.003 | 0.022 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_ema_u50 | 42 | Base | PQ ↑ | 100 | 0.003 | -0.004 | 0.010 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_ema_u50 | 42 | Base | z_M3 ↑ | 100 | 0.007 | 0.000 | 0.014 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_ema_u50 | 42 | Base | AB z ↑ | 100 | 0.007 | -0.001 | 0.015 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_ema_u50 | 42 | Base | R1 ↑ | 100 | 0.007 | 0.002 | 0.013 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_ema_u50 | 42 | Base | R2 ↑ | 100 | 0.007 | 0.000 | 0.015 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_ema_u50 | 42 | Base | CLAP ↑ | 100 | 0.001 | -0.002 | 0.004 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_ema_u50 | 42 | Base | FAD ↓ | 100 | 0.01 | -0.02 | 0.04 | NONINF | FAD resample (1000) |
| R2 | R2_ema_u50 | 42 | Base | KL-PaSST ↓ | 100 | -0.002 | -0.009 | 0.003 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_ema_u50 | 42 | Base | centroid Hz (diag.) | 100 | -0.544 | -1.778 | 0.786 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_ema_u50 | 42 | Base | rolloff85 Hz (diag.) | 100 | -0.400 | -2.704 | 2.445 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_valsel_ema_u40 | 42 | Base | M3 ↑ | 100 | 0.003 | -0.003 | 0.009 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_valsel_ema_u40 | 42 | Base | CE ↑ | 100 | 0.000 | -0.007 | 0.008 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_valsel_ema_u40 | 42 | Base | PQ ↑ | 100 | 0.003 | -0.003 | 0.010 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_valsel_ema_u40 | 42 | Base | z_M3 ↑ | 100 | 0.003 | -0.004 | 0.011 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_valsel_ema_u40 | 42 | Base | AB z ↑ | 100 | 0.002 | -0.005 | 0.009 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_valsel_ema_u40 | 42 | Base | R1 ↑ | 100 | 0.003 | -0.002 | 0.008 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_valsel_ema_u40 | 42 | Base | R2 ↑ | 100 | 0.002 | -0.006 | 0.009 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_valsel_ema_u40 | 42 | Base | CLAP ↑ | 100 | 0.002 | 0.000 | 0.005 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_valsel_ema_u40 | 42 | Base | FAD ↓ | 100 | 0.02 | -0.02 | 0.05 | NONINF | FAD resample (1000) |
| R2 | R2_valsel_ema_u40 | 42 | Base | KL-PaSST ↓ | 100 | -0.005 | -0.012 | 0.001 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_valsel_ema_u40 | 42 | Base | centroid Hz (diag.) | 100 | -0.114 | -0.894 | 0.686 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_valsel_ema_u40 | 42 | Base | rolloff85 Hz (diag.) | 100 | -1.032 | -3.031 | 0.933 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_raw_u50 | 42 | Base | M3 ↑ | 100 | 0.012 | 0.006 | 0.019 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_raw_u50 | 42 | Base | CE ↑ | 100 | 0.018 | 0.006 | 0.032 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_raw_u50 | 42 | Base | PQ ↑ | 100 | 0.015 | 0.009 | 0.022 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_raw_u50 | 42 | Base | z_M3 ↑ | 100 | 0.016 | 0.007 | 0.025 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_raw_u50 | 42 | Base | AB z ↑ | 100 | 0.019 | 0.010 | 0.028 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_raw_u50 | 42 | Base | R1 ↑ | 100 | 0.017 | 0.012 | 0.023 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_raw_u50 | 42 | Base | R2 ↑ | 100 | 0.015 | 0.006 | 0.026 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_raw_u50 | 42 | Base | CLAP ↑ | 100 | -0.001 | -0.004 | 0.001 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_raw_u50 | 42 | Base | FAD ↓ | 100 | 0.07 | 0.02 | 0.11 | NONINF | FAD resample (1000) |
| R2 | R2_raw_u50 | 42 | Base | KL-PaSST ↓ | 100 | 0.001 | -0.006 | 0.009 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_raw_u50 | 42 | Base | centroid Hz (diag.) | 100 | -8.012 | -10.263 | -6.001 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_raw_u50 | 42 | Base | rolloff85 Hz (diag.) | 100 | -12.783 | -17.189 | -8.884 | NONINF | paired prompt bootstrap (4000) |
| R0 | R0_ema_u50 | 43 | Base | M3 ↑ | 100 | 0.000 | -0.005 | 0.006 | NONINF | paired prompt bootstrap (4000) |
| R0 | R0_ema_u50 | 43 | Base | CE ↑ | 100 | 0.008 | -0.002 | 0.019 | NONINF | paired prompt bootstrap (4000) |
| R0 | R0_ema_u50 | 43 | Base | PQ ↑ | 100 | 0.003 | -0.003 | 0.009 | NONINF | paired prompt bootstrap (4000) |
| R0 | R0_ema_u50 | 43 | Base | z_M3 ↑ | 100 | 0.000 | -0.007 | 0.008 | NONINF | paired prompt bootstrap (4000) |
| R0 | R0_ema_u50 | 43 | Base | AB z ↑ | 100 | 0.006 | -0.002 | 0.014 | NONINF | paired prompt bootstrap (4000) |
| R0 | R0_ema_u50 | 43 | Base | R1 ↑ | 100 | 0.003 | -0.002 | 0.008 | NONINF | paired prompt bootstrap (4000) |
| R0 | R0_ema_u50 | 43 | Base | R2 ↑ | 100 | 0.000 | -0.008 | 0.007 | NONINF | paired prompt bootstrap (4000) |
| R0 | R0_ema_u50 | 43 | Base | CLAP ↑ | 100 | -0.001 | -0.004 | 0.001 | NONINF | paired prompt bootstrap (4000) |
| R0 | R0_ema_u50 | 43 | Base | FAD ↓ | 100 | 0.03 | -0.01 | 0.07 | NONINF | FAD resample (1000) |
| R0 | R0_ema_u50 | 43 | Base | KL-PaSST ↓ | 100 | -0.003 | -0.010 | 0.003 | NONINF | paired prompt bootstrap (4000) |
| R0 | R0_ema_u50 | 43 | Base | centroid Hz (diag.) | 100 | 0.352 | -1.018 | 2.026 | NONINF | paired prompt bootstrap (4000) |
| R0 | R0_ema_u50 | 43 | Base | rolloff85 Hz (diag.) | 100 | 0.406 | -2.303 | 3.938 | NONINF | paired prompt bootstrap (4000) |
| R0 | R0_valsel_ema_u10 | 43 | Base | M3 ↑ | 100 | 0.000 | -0.005 | 0.004 | NONINF | paired prompt bootstrap (4000) |
| R0 | R0_valsel_ema_u10 | 43 | Base | CE ↑ | 100 | 0.005 | -0.004 | 0.015 | NONINF | paired prompt bootstrap (4000) |
| R0 | R0_valsel_ema_u10 | 43 | Base | PQ ↑ | 100 | 0.004 | -0.002 | 0.009 | NONINF | paired prompt bootstrap (4000) |
| R0 | R0_valsel_ema_u10 | 43 | Base | z_M3 ↑ | 100 | 0.000 | -0.006 | 0.006 | NONINF | paired prompt bootstrap (4000) |
| R0 | R0_valsel_ema_u10 | 43 | Base | AB z ↑ | 100 | 0.005 | -0.002 | 0.012 | NONINF | paired prompt bootstrap (4000) |
| R0 | R0_valsel_ema_u10 | 43 | Base | R1 ↑ | 100 | 0.002 | -0.002 | 0.007 | NONINF | paired prompt bootstrap (4000) |
| R0 | R0_valsel_ema_u10 | 43 | Base | R2 ↑ | 100 | 0.001 | -0.005 | 0.007 | NONINF | paired prompt bootstrap (4000) |
| R0 | R0_valsel_ema_u10 | 43 | Base | CLAP ↑ | 100 | 0.001 | -0.002 | 0.004 | NONINF | paired prompt bootstrap (4000) |
| R0 | R0_valsel_ema_u10 | 43 | Base | FAD ↓ | 100 | 0.01 | -0.02 | 0.05 | NONINF | FAD resample (1000) |
| R0 | R0_valsel_ema_u10 | 43 | Base | KL-PaSST ↓ | 100 | -0.005 | -0.012 | 0.001 | NONINF | paired prompt bootstrap (4000) |
| R0 | R0_valsel_ema_u10 | 43 | Base | centroid Hz (diag.) | 100 | 0.209 | -0.401 | 0.820 | NONINF | paired prompt bootstrap (4000) |
| R0 | R0_valsel_ema_u10 | 43 | Base | rolloff85 Hz (diag.) | 100 | 0.187 | -1.371 | 1.706 | NONINF | paired prompt bootstrap (4000) |
| R0 | R0_raw_u50 | 43 | Base | M3 ↑ | 100 | 0.013 | -0.009 | 0.034 | NONINF | paired prompt bootstrap (4000) |
| R0 | R0_raw_u50 | 43 | Base | CE ↑ | 100 | 0.041 | 0.003 | 0.082 | NONINF | paired prompt bootstrap (4000) |
| R0 | R0_raw_u50 | 43 | Base | PQ ↑ | 100 | -0.010 | -0.038 | 0.015 | NONINF | paired prompt bootstrap (4000) |
| R0 | R0_raw_u50 | 43 | Base | z_M3 ↑ | 100 | 0.017 | -0.011 | 0.044 | NONINF | paired prompt bootstrap (4000) |
| R0 | R0_raw_u50 | 43 | Base | AB z ↑ | 100 | 0.011 | -0.013 | 0.031 | NONINF | paired prompt bootstrap (4000) |
| R0 | R0_raw_u50 | 43 | Base | R1 ↑ | 100 | 0.014 | -0.010 | 0.035 | NONINF | paired prompt bootstrap (4000) |
| R0 | R0_raw_u50 | 43 | Base | R2 ↑ | 100 | 0.009 | -0.019 | 0.035 | NONINF | paired prompt bootstrap (4000) |
| R0 | R0_raw_u50 | 43 | Base | CLAP ↑ | 100 | -0.002 | -0.006 | 0.003 | NONINF | paired prompt bootstrap (4000) |
| R0 | R0_raw_u50 | 43 | Base | FAD ↓ | 100 | 0.00 | -0.09 | 0.09 | NONINF | FAD resample (1000) |
| R0 | R0_raw_u50 | 43 | Base | KL-PaSST ↓ | 100 | -0.006 | -0.024 | 0.011 | NONINF | paired prompt bootstrap (4000) |
| R0 | R0_raw_u50 | 43 | Base | centroid Hz (diag.) | 100 | -44.508 | -65.351 | -29.734 | NONINF | paired prompt bootstrap (4000) |
| R0 | R0_raw_u50 | 43 | Base | rolloff85 Hz (diag.) | 100 | -78.582 | -103.963 | -55.181 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_ema_u50 | 43 | Base | M3 ↑ | 100 | 0.002 | -0.004 | 0.007 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_ema_u50 | 43 | Base | CE ↑ | 100 | 0.009 | -0.001 | 0.019 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_ema_u50 | 43 | Base | PQ ↑ | 100 | 0.002 | -0.004 | 0.008 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_ema_u50 | 43 | Base | z_M3 ↑ | 100 | 0.002 | -0.005 | 0.009 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_ema_u50 | 43 | Base | AB z ↑ | 100 | 0.005 | -0.002 | 0.013 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_ema_u50 | 43 | Base | R1 ↑ | 100 | 0.004 | -0.001 | 0.009 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_ema_u50 | 43 | Base | R2 ↑ | 100 | 0.002 | -0.005 | 0.009 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_ema_u50 | 43 | Base | CLAP ↑ | 100 | 0.001 | -0.001 | 0.004 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_ema_u50 | 43 | Base | FAD ↓ | 100 | 0.01 | -0.03 | 0.04 | NONINF | FAD resample (1000) |
| R1 | R1_ema_u50 | 43 | Base | KL-PaSST ↓ | 100 | -0.001 | -0.007 | 0.005 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_ema_u50 | 43 | Base | centroid Hz (diag.) | 100 | 0.594 | -0.512 | 1.874 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_ema_u50 | 43 | Base | rolloff85 Hz (diag.) | 100 | 1.941 | -0.452 | 4.987 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_valsel_ema_u10 | 43 | Base | M3 ↑ | 100 | 0.003 | -0.002 | 0.008 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_valsel_ema_u10 | 43 | Base | CE ↑ | 100 | 0.004 | -0.006 | 0.014 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_valsel_ema_u10 | 43 | Base | PQ ↑ | 100 | 0.003 | -0.003 | 0.010 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_valsel_ema_u10 | 43 | Base | z_M3 ↑ | 100 | 0.003 | -0.003 | 0.010 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_valsel_ema_u10 | 43 | Base | AB z ↑ | 100 | 0.004 | -0.004 | 0.012 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_valsel_ema_u10 | 43 | Base | R1 ↑ | 100 | 0.004 | -0.001 | 0.009 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_valsel_ema_u10 | 43 | Base | R2 ↑ | 100 | 0.004 | -0.003 | 0.012 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_valsel_ema_u10 | 43 | Base | CLAP ↑ | 100 | 0.001 | -0.002 | 0.003 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_valsel_ema_u10 | 43 | Base | FAD ↓ | 100 | 0.00 | -0.03 | 0.04 | NONINF | FAD resample (1000) |
| R1 | R1_valsel_ema_u10 | 43 | Base | KL-PaSST ↓ | 100 | -0.002 | -0.008 | 0.004 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_valsel_ema_u10 | 43 | Base | centroid Hz (diag.) | 100 | 0.439 | -0.448 | 1.481 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_valsel_ema_u10 | 43 | Base | rolloff85 Hz (diag.) | 100 | 1.610 | -0.604 | 4.256 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_raw_u50 | 43 | Base | M3 ↑ | 100 | -0.004 | -0.030 | 0.017 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_raw_u50 | 43 | Base | CE ↑ | 100 | 0.041 | 0.003 | 0.083 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_raw_u50 | 43 | Base | PQ ↑ | 100 | -0.007 | -0.033 | 0.016 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_raw_u50 | 43 | Base | z_M3 ↑ | 100 | -0.005 | -0.039 | 0.022 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_raw_u50 | 43 | Base | AB z ↑ | 100 | 0.013 | -0.010 | 0.033 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_raw_u50 | 43 | Base | R1 ↑ | 100 | 0.004 | -0.024 | 0.025 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_raw_u50 | 43 | Base | R2 ↑ | 100 | -0.002 | -0.037 | 0.025 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_raw_u50 | 43 | Base | CLAP ↑ | 100 | -0.002 | -0.007 | 0.001 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_raw_u50 | 43 | Base | FAD ↓ | 100 | 0.03 | -0.05 | 0.11 | NONINF | FAD resample (1000) |
| R1 | R1_raw_u50 | 43 | Base | KL-PaSST ↓ | 100 | -0.007 | -0.024 | 0.008 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_raw_u50 | 43 | Base | centroid Hz (diag.) | 100 | -7.095 | -17.091 | 1.121 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_raw_u50 | 43 | Base | rolloff85 Hz (diag.) | 100 | -0.066 | -11.917 | 13.274 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_ema_u50 | 43 | Base | M3 ↑ | 100 | 0.003 | -0.003 | 0.009 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_ema_u50 | 43 | Base | CE ↑ | 100 | 0.006 | -0.003 | 0.018 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_ema_u50 | 43 | Base | PQ ↑ | 100 | 0.006 | 0.000 | 0.011 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_ema_u50 | 43 | Base | z_M3 ↑ | 100 | 0.003 | -0.004 | 0.011 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_ema_u50 | 43 | Base | AB z ↑ | 100 | 0.007 | 0.000 | 0.014 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_ema_u50 | 43 | Base | R1 ↑ | 100 | 0.005 | 0.000 | 0.011 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_ema_u50 | 43 | Base | R2 ↑ | 100 | 0.002 | -0.005 | 0.009 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_ema_u50 | 43 | Base | CLAP ↑ | 100 | -0.002 | -0.005 | 0.001 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_ema_u50 | 43 | Base | FAD ↓ | 100 | 0.02 | -0.02 | 0.06 | NONINF | FAD resample (1000) |
| R2 | R2_ema_u50 | 43 | Base | KL-PaSST ↓ | 100 | -0.002 | -0.009 | 0.005 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_ema_u50 | 43 | Base | centroid Hz (diag.) | 100 | 0.134 | -1.003 | 1.315 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_ema_u50 | 43 | Base | rolloff85 Hz (diag.) | 100 | 1.073 | -1.310 | 3.740 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_valsel_ema_u40 | 43 | Base | M3 ↑ | 100 | 0.003 | -0.002 | 0.010 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_valsel_ema_u40 | 43 | Base | CE ↑ | 100 | 0.005 | -0.005 | 0.017 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_valsel_ema_u40 | 43 | Base | PQ ↑ | 100 | 0.001 | -0.004 | 0.006 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_valsel_ema_u40 | 43 | Base | z_M3 ↑ | 100 | 0.004 | -0.003 | 0.013 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_valsel_ema_u40 | 43 | Base | AB z ↑ | 100 | 0.003 | -0.004 | 0.011 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_valsel_ema_u40 | 43 | Base | R1 ↑ | 100 | 0.004 | -0.002 | 0.010 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_valsel_ema_u40 | 43 | Base | R2 ↑ | 100 | 0.002 | -0.006 | 0.010 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_valsel_ema_u40 | 43 | Base | CLAP ↑ | 100 | 0.000 | -0.002 | 0.003 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_valsel_ema_u40 | 43 | Base | FAD ↓ | 100 | 0.00 | -0.03 | 0.04 | NONINF | FAD resample (1000) |
| R2 | R2_valsel_ema_u40 | 43 | Base | KL-PaSST ↓ | 100 | -0.002 | -0.008 | 0.003 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_valsel_ema_u40 | 43 | Base | centroid Hz (diag.) | 100 | 0.011 | -1.094 | 1.311 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_valsel_ema_u40 | 43 | Base | rolloff85 Hz (diag.) | 100 | 0.645 | -1.750 | 3.603 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_raw_u50 | 43 | Base | M3 ↑ | 100 | 0.008 | -0.003 | 0.019 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_raw_u50 | 43 | Base | CE ↑ | 100 | 0.047 | 0.019 | 0.084 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_raw_u50 | 43 | Base | PQ ↑ | 100 | 0.000 | -0.021 | 0.017 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_raw_u50 | 43 | Base | z_M3 ↑ | 100 | 0.011 | -0.004 | 0.025 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_raw_u50 | 43 | Base | AB z ↑ | 100 | 0.020 | 0.005 | 0.036 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_raw_u50 | 43 | Base | R1 ↑ | 100 | 0.015 | 0.004 | 0.027 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_raw_u50 | 43 | Base | R2 ↑ | 100 | 0.010 | -0.005 | 0.025 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_raw_u50 | 43 | Base | CLAP ↑ | 100 | 0.001 | -0.002 | 0.004 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_raw_u50 | 43 | Base | FAD ↓ | 100 | 0.04 | -0.03 | 0.10 | NONINF | FAD resample (1000) |
| R2 | R2_raw_u50 | 43 | Base | KL-PaSST ↓ | 100 | -0.005 | -0.019 | 0.008 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_raw_u50 | 43 | Base | centroid Hz (diag.) | 100 | -1.978 | -6.813 | 2.990 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_raw_u50 | 43 | Base | rolloff85 Hz (diag.) | 100 | 2.708 | -6.153 | 12.778 | NONINF | paired prompt bootstrap (4000) |
| R0 | R0_ema_u50 | 44 | Base | M3 ↑ | 100 | 0.003 | -0.003 | 0.008 | NONINF | paired prompt bootstrap (4000) |
| R0 | R0_ema_u50 | 44 | Base | CE ↑ | 100 | 0.008 | -0.001 | 0.017 | NONINF | paired prompt bootstrap (4000) |
| R0 | R0_ema_u50 | 44 | Base | PQ ↑ | 100 | 0.001 | -0.005 | 0.007 | NONINF | paired prompt bootstrap (4000) |
| R0 | R0_ema_u50 | 44 | Base | z_M3 ↑ | 100 | 0.003 | -0.004 | 0.010 | NONINF | paired prompt bootstrap (4000) |
| R0 | R0_ema_u50 | 44 | Base | AB z ↑ | 100 | 0.004 | -0.003 | 0.011 | NONINF | paired prompt bootstrap (4000) |
| R0 | R0_ema_u50 | 44 | Base | R1 ↑ | 100 | 0.004 | -0.001 | 0.008 | NONINF | paired prompt bootstrap (4000) |
| R0 | R0_ema_u50 | 44 | Base | R2 ↑ | 100 | 0.003 | -0.004 | 0.010 | NONINF | paired prompt bootstrap (4000) |
| R0 | R0_ema_u50 | 44 | Base | CLAP ↑ | 100 | 0.001 | -0.002 | 0.004 | NONINF | paired prompt bootstrap (4000) |
| R0 | R0_ema_u50 | 44 | Base | FAD ↓ | 100 | 0.00 | -0.04 | 0.04 | NONINF | FAD resample (1000) |
| R0 | R0_ema_u50 | 44 | Base | KL-PaSST ↓ | 100 | -0.003 | -0.010 | 0.003 | NONINF | paired prompt bootstrap (4000) |
| R0 | R0_ema_u50 | 44 | Base | centroid Hz (diag.) | 100 | -0.533 | -1.404 | 0.337 | NONINF | paired prompt bootstrap (4000) |
| R0 | R0_ema_u50 | 44 | Base | rolloff85 Hz (diag.) | 100 | -0.371 | -2.064 | 1.354 | NONINF | paired prompt bootstrap (4000) |
| R0 | R0_valsel_ema_u40 | 44 | Base | M3 ↑ | 100 | 0.001 | -0.005 | 0.007 | NONINF | paired prompt bootstrap (4000) |
| R0 | R0_valsel_ema_u40 | 44 | Base | CE ↑ | 100 | 0.006 | -0.003 | 0.015 | NONINF | paired prompt bootstrap (4000) |
| R0 | R0_valsel_ema_u40 | 44 | Base | PQ ↑ | 100 | 0.001 | -0.005 | 0.007 | NONINF | paired prompt bootstrap (4000) |
| R0 | R0_valsel_ema_u40 | 44 | Base | z_M3 ↑ | 100 | 0.001 | -0.006 | 0.009 | NONINF | paired prompt bootstrap (4000) |
| R0 | R0_valsel_ema_u40 | 44 | Base | AB z ↑ | 100 | 0.003 | -0.004 | 0.011 | NONINF | paired prompt bootstrap (4000) |
| R0 | R0_valsel_ema_u40 | 44 | Base | R1 ↑ | 100 | 0.002 | -0.003 | 0.007 | NONINF | paired prompt bootstrap (4000) |
| R0 | R0_valsel_ema_u40 | 44 | Base | R2 ↑ | 100 | 0.002 | -0.005 | 0.009 | NONINF | paired prompt bootstrap (4000) |
| R0 | R0_valsel_ema_u40 | 44 | Base | CLAP ↑ | 100 | 0.000 | -0.003 | 0.002 | NONINF | paired prompt bootstrap (4000) |
| R0 | R0_valsel_ema_u40 | 44 | Base | FAD ↓ | 100 | 0.03 | -0.01 | 0.07 | NONINF | FAD resample (1000) |
| R0 | R0_valsel_ema_u40 | 44 | Base | KL-PaSST ↓ | 100 | 0.001 | -0.005 | 0.006 | NONINF | paired prompt bootstrap (4000) |
| R0 | R0_valsel_ema_u40 | 44 | Base | centroid Hz (diag.) | 100 | 0.455 | -0.585 | 1.689 | NONINF | paired prompt bootstrap (4000) |
| R0 | R0_valsel_ema_u40 | 44 | Base | rolloff85 Hz (diag.) | 100 | 1.810 | -0.569 | 4.801 | NONINF | paired prompt bootstrap (4000) |
| R0 | R0_raw_u50 | 44 | Base | M3 ↑ | 100 | 0.016 | -0.011 | 0.040 | NONINF | paired prompt bootstrap (4000) |
| R0 | R0_raw_u50 | 44 | Base | CE ↑ | 100 | 0.052 | 0.014 | 0.092 | NONINF | paired prompt bootstrap (4000) |
| R0 | R0_raw_u50 | 44 | Base | PQ ↑ | 100 | 0.000 | -0.030 | 0.027 | NONINF | paired prompt bootstrap (4000) |
| R0 | R0_raw_u50 | 44 | Base | z_M3 ↑ | 100 | 0.021 | -0.014 | 0.051 | NONINF | paired prompt bootstrap (4000) |
| R0 | R0_raw_u50 | 44 | Base | AB z ↑ | 100 | 0.022 | -0.003 | 0.046 | NONINF | paired prompt bootstrap (4000) |
| R0 | R0_raw_u50 | 44 | Base | R1 ↑ | 100 | 0.022 | -0.006 | 0.045 | NONINF | paired prompt bootstrap (4000) |
| R0 | R0_raw_u50 | 44 | Base | R2 ↑ | 100 | 0.014 | -0.022 | 0.045 | NONINF | paired prompt bootstrap (4000) |
| R0 | R0_raw_u50 | 44 | Base | CLAP ↑ | 100 | -0.001 | -0.006 | 0.004 | NONINF | paired prompt bootstrap (4000) |
| R0 | R0_raw_u50 | 44 | Base | FAD ↓ | 100 | 0.05 | -0.06 | 0.14 | NONINF | FAD resample (1000) |
| R0 | R0_raw_u50 | 44 | Base | KL-PaSST ↓ | 100 | 0.003 | -0.015 | 0.021 | NONINF | paired prompt bootstrap (4000) |
| R0 | R0_raw_u50 | 44 | Base | centroid Hz (diag.) | 100 | -32.857 | -44.244 | -22.307 | NONINF | paired prompt bootstrap (4000) |
| R0 | R0_raw_u50 | 44 | Base | rolloff85 Hz (diag.) | 100 | -49.942 | -66.318 | -32.291 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_ema_u50 | 44 | Base | M3 ↑ | 100 | 0.002 | -0.004 | 0.008 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_ema_u50 | 44 | Base | CE ↑ | 100 | 0.005 | -0.006 | 0.016 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_ema_u50 | 44 | Base | PQ ↑ | 100 | 0.002 | -0.004 | 0.008 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_ema_u50 | 44 | Base | z_M3 ↑ | 100 | 0.003 | -0.005 | 0.010 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_ema_u50 | 44 | Base | AB z ↑ | 100 | 0.003 | -0.004 | 0.012 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_ema_u50 | 44 | Base | R1 ↑ | 100 | 0.003 | -0.002 | 0.009 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_ema_u50 | 44 | Base | R2 ↑ | 100 | 0.004 | -0.003 | 0.011 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_ema_u50 | 44 | Base | CLAP ↑ | 100 | -0.001 | -0.004 | 0.002 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_ema_u50 | 44 | Base | FAD ↓ | 100 | 0.01 | -0.03 | 0.05 | NONINF | FAD resample (1000) |
| R1 | R1_ema_u50 | 44 | Base | KL-PaSST ↓ | 100 | -0.004 | -0.011 | 0.002 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_ema_u50 | 44 | Base | centroid Hz (diag.) | 100 | -0.196 | -1.294 | 0.915 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_ema_u50 | 44 | Base | rolloff85 Hz (diag.) | 100 | 1.202 | -1.034 | 3.604 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_valsel_ema_u20 | 44 | Base | M3 ↑ | 100 | 0.005 | -0.002 | 0.012 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_valsel_ema_u20 | 44 | Base | CE ↑ | 100 | 0.005 | -0.004 | 0.016 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_valsel_ema_u20 | 44 | Base | PQ ↑ | 100 | 0.003 | -0.002 | 0.009 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_valsel_ema_u20 | 44 | Base | z_M3 ↑ | 100 | 0.006 | -0.003 | 0.016 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_valsel_ema_u20 | 44 | Base | AB z ↑ | 100 | 0.005 | -0.002 | 0.012 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_valsel_ema_u20 | 44 | Base | R1 ↑ | 100 | 0.005 | -0.001 | 0.012 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_valsel_ema_u20 | 44 | Base | R2 ↑ | 100 | 0.005 | -0.003 | 0.014 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_valsel_ema_u20 | 44 | Base | CLAP ↑ | 100 | 0.000 | -0.002 | 0.002 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_valsel_ema_u20 | 44 | Base | FAD ↓ | 100 | 0.02 | -0.03 | 0.05 | NONINF | FAD resample (1000) |
| R1 | R1_valsel_ema_u20 | 44 | Base | KL-PaSST ↓ | 100 | 0.002 | -0.005 | 0.010 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_valsel_ema_u20 | 44 | Base | centroid Hz (diag.) | 100 | 0.423 | -0.616 | 1.619 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_valsel_ema_u20 | 44 | Base | rolloff85 Hz (diag.) | 100 | 0.274 | -1.669 | 2.102 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_raw_u50 | 44 | Base | M3 ↑ | 100 | 0.021 | 0.003 | 0.039 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_raw_u50 | 44 | Base | CE ↑ | 100 | 0.060 | 0.029 | 0.098 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_raw_u50 | 44 | Base | PQ ↑ | 100 | 0.003 | -0.024 | 0.026 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_raw_u50 | 44 | Base | z_M3 ↑ | 100 | 0.027 | 0.004 | 0.050 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_raw_u50 | 44 | Base | AB z ↑ | 100 | 0.028 | 0.010 | 0.046 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_raw_u50 | 44 | Base | R1 ↑ | 100 | 0.028 | 0.010 | 0.044 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_raw_u50 | 44 | Base | R2 ↑ | 100 | 0.021 | -0.002 | 0.043 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_raw_u50 | 44 | Base | CLAP ↑ | 100 | -0.003 | -0.007 | 0.002 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_raw_u50 | 44 | Base | FAD ↓ | 100 | 0.08 | -0.02 | 0.16 | NONINF | FAD resample (1000) |
| R1 | R1_raw_u50 | 44 | Base | KL-PaSST ↓ | 100 | 0.002 | -0.013 | 0.017 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_raw_u50 | 44 | Base | centroid Hz (diag.) | 100 | -15.584 | -22.482 | -8.653 | NONINF | paired prompt bootstrap (4000) |
| R1 | R1_raw_u50 | 44 | Base | rolloff85 Hz (diag.) | 100 | -17.203 | -32.012 | -2.239 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_ema_u50 | 44 | Base | M3 ↑ | 100 | 0.005 | -0.001 | 0.010 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_ema_u50 | 44 | Base | CE ↑ | 100 | 0.011 | 0.000 | 0.023 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_ema_u50 | 44 | Base | PQ ↑ | 100 | 0.003 | -0.004 | 0.010 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_ema_u50 | 44 | Base | z_M3 ↑ | 100 | 0.006 | -0.001 | 0.013 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_ema_u50 | 44 | Base | AB z ↑ | 100 | 0.007 | -0.002 | 0.016 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_ema_u50 | 44 | Base | R1 ↑ | 100 | 0.006 | 0.000 | 0.013 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_ema_u50 | 44 | Base | R2 ↑ | 100 | 0.007 | -0.001 | 0.014 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_ema_u50 | 44 | Base | CLAP ↑ | 100 | 0.001 | -0.001 | 0.004 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_ema_u50 | 44 | Base | FAD ↓ | 100 | 0.01 | -0.02 | 0.04 | NONINF | FAD resample (1000) |
| R2 | R2_ema_u50 | 44 | Base | KL-PaSST ↓ | 100 | -0.004 | -0.011 | 0.002 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_ema_u50 | 44 | Base | centroid Hz (diag.) | 100 | 0.171 | -1.013 | 1.399 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_ema_u50 | 44 | Base | rolloff85 Hz (diag.) | 100 | 0.975 | -1.631 | 3.986 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_valsel_ema_u20 | 44 | Base | M3 ↑ | 100 | 0.004 | -0.002 | 0.010 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_valsel_ema_u20 | 44 | Base | CE ↑ | 100 | 0.001 | -0.007 | 0.010 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_valsel_ema_u20 | 44 | Base | PQ ↑ | 100 | 0.002 | -0.004 | 0.007 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_valsel_ema_u20 | 44 | Base | z_M3 ↑ | 100 | 0.005 | -0.003 | 0.013 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_valsel_ema_u20 | 44 | Base | AB z ↑ | 100 | 0.002 | -0.005 | 0.008 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_valsel_ema_u20 | 44 | Base | R1 ↑ | 100 | 0.003 | -0.002 | 0.009 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_valsel_ema_u20 | 44 | Base | R2 ↑ | 100 | 0.003 | -0.004 | 0.010 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_valsel_ema_u20 | 44 | Base | CLAP ↑ | 100 | 0.001 | -0.002 | 0.003 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_valsel_ema_u20 | 44 | Base | FAD ↓ | 100 | 0.01 | -0.02 | 0.05 | NONINF | FAD resample (1000) |
| R2 | R2_valsel_ema_u20 | 44 | Base | KL-PaSST ↓ | 100 | 0.000 | -0.006 | 0.007 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_valsel_ema_u20 | 44 | Base | centroid Hz (diag.) | 100 | 0.080 | -0.747 | 0.854 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_valsel_ema_u20 | 44 | Base | rolloff85 Hz (diag.) | 100 | 0.055 | -1.791 | 1.829 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_raw_u50 | 44 | Base | M3 ↑ | 100 | 0.014 | -0.006 | 0.033 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_raw_u50 | 44 | Base | CE ↑ | 100 | 0.059 | 0.022 | 0.101 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_raw_u50 | 44 | Base | PQ ↑ | 100 | -0.001 | -0.030 | 0.026 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_raw_u50 | 44 | Base | z_M3 ↑ | 100 | 0.018 | -0.008 | 0.043 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_raw_u50 | 44 | Base | AB z ↑ | 100 | 0.025 | 0.000 | 0.048 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_raw_u50 | 44 | Base | R1 ↑ | 100 | 0.022 | 0.000 | 0.041 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_raw_u50 | 44 | Base | R2 ↑ | 100 | 0.011 | -0.015 | 0.036 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_raw_u50 | 44 | Base | CLAP ↑ | 100 | -0.001 | -0.006 | 0.003 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_raw_u50 | 44 | Base | FAD ↓ | 100 | 0.08 | -0.02 | 0.15 | NONINF | FAD resample (1000) |
| R2 | R2_raw_u50 | 44 | Base | KL-PaSST ↓ | 100 | 0.002 | -0.017 | 0.020 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_raw_u50 | 44 | Base | centroid Hz (diag.) | 100 | -21.899 | -42.093 | -8.568 | NONINF | paired prompt bootstrap (4000) |
| R2 | R2_raw_u50 | 44 | Base | rolloff85 Hz (diag.) | 100 | -25.124 | -49.157 | -4.497 | NONINF | paired prompt bootstrap (4000) |
| B0 | B0 | 42 | R0 | M3 ↑ | 100 | -0.005 | -0.012 | 0.001 | NA | paired prompt bootstrap (4000) |
| B0 | B0 | 42 | R0 | CE ↑ | 100 | -0.011 | -0.024 | 0.000 | NA | paired prompt bootstrap (4000) |
| B0 | B0 | 42 | R0 | PQ ↑ | 100 | -0.006 | -0.012 | 0.000 | NA | paired prompt bootstrap (4000) |
| B0 | B0 | 42 | R0 | z_M3 ↑ | 100 | -0.007 | -0.016 | 0.002 | NA | paired prompt bootstrap (4000) |
| B0 | B0 | 42 | R0 | AB z ↑ | 100 | -0.009 | -0.018 | -0.001 | NA | paired prompt bootstrap (4000) |
| B0 | B0 | 42 | R0 | R1 ↑ | 100 | -0.008 | -0.014 | -0.002 | NA | paired prompt bootstrap (4000) |
| B0 | B0 | 42 | R0 | R2 ↑ | 100 | -0.007 | -0.015 | 0.001 | NA | paired prompt bootstrap (4000) |
| B0 | B0 | 42 | R0 | CLAP ↑ | 100 | 0.000 | -0.003 | 0.003 | NA | paired prompt bootstrap (4000) |
| B0 | B0 | 42 | R0 | FAD ↓ | 100 | 0.00 | -0.04 | 0.04 | NA | FAD resample (1000) |
| B0 | B0 | 42 | R0 | KL-PaSST ↓ | 100 | 0.008 | 0.001 | 0.015 | NA | paired prompt bootstrap (4000) |
| B0 | B0 | 42 | R0 | centroid Hz (diag.) | 100 | 0.145 | -1.233 | 1.381 | NA | paired prompt bootstrap (4000) |
| B0 | B0 | 42 | R0 | rolloff85 Hz (diag.) | 100 | -0.157 | -3.329 | 2.570 | NA | paired prompt bootstrap (4000) |
| B1 | B1 | 42 | R0 | M3 ↑ | 100 | -0.014 | -0.081 | 0.050 | NA | paired prompt bootstrap (4000) |
| B1 | B1 | 42 | R0 | CE ↑ | 100 | -0.106 | -0.237 | 0.014 | NA | paired prompt bootstrap (4000) |
| B1 | B1 | 42 | R0 | PQ ↑ | 100 | -0.059 | -0.137 | 0.010 | NA | paired prompt bootstrap (4000) |
| B1 | B1 | 42 | R0 | z_M3 ↑ | 100 | -0.019 | -0.105 | 0.065 | NA | paired prompt bootstrap (4000) |
| B1 | B1 | 42 | R0 | AB z ↑ | 100 | -0.088 | -0.189 | 0.004 | NA | paired prompt bootstrap (4000) |
| B1 | B1 | 42 | R0 | R1 ↑ | 100 | -0.053 | -0.140 | 0.027 | NA | paired prompt bootstrap (4000) |
| B1 | B1 | 42 | R0 | R2 ↑ | 100 | -0.085 | -0.183 | 0.008 | NA | paired prompt bootstrap (4000) |
| B1 | B1 | 42 | R0 | CLAP ↑ | 100 | -0.018 | -0.030 | -0.007 | NA | paired prompt bootstrap (4000) |
| B1 | B1 | 42 | R0 | FAD ↓ | 100 | -0.06 | -0.30 | 0.15 | NA | FAD resample (1000) |
| B1 | B1 | 42 | R0 | KL-PaSST ↓ | 100 | -0.008 | -0.092 | 0.062 | NA | paired prompt bootstrap (4000) |
| B1 | B1 | 42 | R0 | centroid Hz (diag.) | 100 | 47.145 | 12.516 | 79.610 | NA | paired prompt bootstrap (4000) |
| B1 | B1 | 42 | R0 | rolloff85 Hz (diag.) | 100 | 111.518 | 45.704 | 185.280 | NA | paired prompt bootstrap (4000) |
| B2 | B2 | 42 | R0 | M3 ↑ | 100 | 0.307 | -0.010 | 0.634 | NA | paired prompt bootstrap (4000) |
| B2 | B2 | 42 | R0 | CE ↑ | 100 | -0.192 | -0.609 | 0.224 | NA | paired prompt bootstrap (4000) |
| B2 | B2 | 42 | R0 | PQ ↑ | 100 | -0.758 | -1.026 | -0.486 | NA | paired prompt bootstrap (4000) |
| B2 | B2 | 42 | R0 | z_M3 ↑ | 100 | 0.397 | -0.013 | 0.821 | NA | paired prompt bootstrap (4000) |
| B2 | B2 | 42 | R0 | AB z ↑ | 100 | -0.621 | -0.979 | -0.265 | NA | paired prompt bootstrap (4000) |
| B2 | B2 | 42 | R0 | R1 ↑ | 100 | -0.112 | -0.494 | 0.268 | NA | paired prompt bootstrap (4000) |
| B2 | B2 | 42 | R0 | R2 ↑ | 100 | -0.261 | -0.622 | 0.104 | NA | paired prompt bootstrap (4000) |
| B2 | B2 | 42 | R0 | CLAP ↑ | 100 | -0.114 | -0.141 | -0.086 | NA | paired prompt bootstrap (4000) |
| B2 | B2 | 42 | R0 | FAD ↓ | 100 | 5.89 | 4.13 | 7.07 | NA | FAD resample (1000) |
| B2 | B2 | 42 | R0 | KL-PaSST ↓ | 100 | 0.530 | 0.345 | 0.725 | NA | paired prompt bootstrap (4000) |
| B2 | B2 | 42 | R0 | centroid Hz (diag.) | 100 | -1535.269 | -1779.422 | -1310.549 | NA | paired prompt bootstrap (4000) |
| B2 | B2 | 42 | R0 | rolloff85 Hz (diag.) | 100 | -3226.046 | -3737.085 | -2744.805 | NA | paired prompt bootstrap (4000) |
| B3 | B3 | 42 | R0 | M3 ↑ | 100 | 0.202 | 0.161 | 0.244 | NA | paired prompt bootstrap (4000) |
| B3 | B3 | 42 | R0 | CE ↑ | 100 | 0.269 | 0.191 | 0.354 | NA | paired prompt bootstrap (4000) |
| B3 | B3 | 42 | R0 | PQ ↑ | 100 | 0.120 | 0.063 | 0.177 | NA | paired prompt bootstrap (4000) |
| B3 | B3 | 42 | R0 | z_M3 ↑ | 100 | 0.261 | 0.209 | 0.316 | NA | paired prompt bootstrap (4000) |
| B3 | B3 | 42 | R0 | AB z ↑ | 100 | 0.201 | 0.142 | 0.267 | NA | paired prompt bootstrap (4000) |
| B3 | B3 | 42 | R0 | R1 ↑ | 100 | 0.231 | 0.184 | 0.283 | NA | paired prompt bootstrap (4000) |
| B3 | B3 | 42 | R0 | R2 ↑ | 100 | 0.233 | 0.172 | 0.298 | NA | paired prompt bootstrap (4000) |
| B3 | B3 | 42 | R0 | CLAP ↑ | 100 | 0.007 | -0.001 | 0.015 | NA | paired prompt bootstrap (4000) |
| B3 | B3 | 42 | R0 | FAD ↓ | 100 | 0.46 | 0.13 | 0.72 | NA | FAD resample (1000) |
| B3 | B3 | 42 | R0 | KL-PaSST ↓ | 100 | 0.026 | -0.023 | 0.082 | NA | paired prompt bootstrap (4000) |
| B3 | B3 | 42 | R0 | centroid Hz (diag.) | 100 | -197.251 | -226.636 | -170.053 | NA | paired prompt bootstrap (4000) |
| B3 | B3 | 42 | R0 | rolloff85 Hz (diag.) | 100 | -391.554 | -467.610 | -326.030 | NA | paired prompt bootstrap (4000) |
| R0 | R0_valsel_ema_u30 | 42 | R0 | M3 ↑ | 100 | -0.004 | -0.011 | 0.003 | NA | paired prompt bootstrap (4000) |
| R0 | R0_valsel_ema_u30 | 42 | R0 | CE ↑ | 100 | -0.016 | -0.029 | -0.004 | NA | paired prompt bootstrap (4000) |
| R0 | R0_valsel_ema_u30 | 42 | R0 | PQ ↑ | 100 | -0.004 | -0.011 | 0.002 | NA | paired prompt bootstrap (4000) |
| R0 | R0_valsel_ema_u30 | 42 | R0 | z_M3 ↑ | 100 | -0.005 | -0.015 | 0.004 | NA | paired prompt bootstrap (4000) |
| R0 | R0_valsel_ema_u30 | 42 | R0 | AB z ↑ | 100 | -0.010 | -0.020 | -0.001 | NA | paired prompt bootstrap (4000) |
| R0 | R0_valsel_ema_u30 | 42 | R0 | R1 ↑ | 100 | -0.007 | -0.014 | -0.001 | NA | paired prompt bootstrap (4000) |
| R0 | R0_valsel_ema_u30 | 42 | R0 | R2 ↑ | 100 | -0.008 | -0.017 | 0.001 | NA | paired prompt bootstrap (4000) |
| R0 | R0_valsel_ema_u30 | 42 | R0 | CLAP ↑ | 100 | 0.001 | -0.002 | 0.003 | NA | paired prompt bootstrap (4000) |
| R0 | R0_valsel_ema_u30 | 42 | R0 | FAD ↓ | 100 | 0.01 | -0.02 | 0.05 | NA | FAD resample (1000) |
| R0 | R0_valsel_ema_u30 | 42 | R0 | KL-PaSST ↓ | 100 | 0.010 | 0.003 | 0.016 | NA | paired prompt bootstrap (4000) |
| R0 | R0_valsel_ema_u30 | 42 | R0 | centroid Hz (diag.) | 100 | -0.122 | -1.509 | 1.018 | NA | paired prompt bootstrap (4000) |
| R0 | R0_valsel_ema_u30 | 42 | R0 | rolloff85 Hz (diag.) | 100 | -1.236 | -4.543 | 1.431 | NA | paired prompt bootstrap (4000) |
| R0 | R0_raw_u50 | 42 | R0 | M3 ↑ | 100 | 0.007 | -0.003 | 0.017 | NA | paired prompt bootstrap (4000) |
| R0 | R0_raw_u50 | 42 | R0 | CE ↑ | 100 | 0.026 | 0.009 | 0.046 | NA | paired prompt bootstrap (4000) |
| R0 | R0_raw_u50 | 42 | R0 | PQ ↑ | 100 | 0.002 | -0.007 | 0.012 | NA | paired prompt bootstrap (4000) |
| R0 | R0_raw_u50 | 42 | R0 | z_M3 ↑ | 100 | 0.009 | -0.004 | 0.022 | NA | paired prompt bootstrap (4000) |
| R0 | R0_raw_u50 | 42 | R0 | AB z ↑ | 100 | 0.013 | 0.003 | 0.023 | NA | paired prompt bootstrap (4000) |
| R0 | R0_raw_u50 | 42 | R0 | R1 ↑ | 100 | 0.011 | 0.002 | 0.020 | NA | paired prompt bootstrap (4000) |
| R0 | R0_raw_u50 | 42 | R0 | R2 ↑ | 100 | 0.011 | -0.001 | 0.023 | NA | paired prompt bootstrap (4000) |
| R0 | R0_raw_u50 | 42 | R0 | CLAP ↑ | 100 | 0.000 | -0.004 | 0.003 | NA | paired prompt bootstrap (4000) |
| R0 | R0_raw_u50 | 42 | R0 | FAD ↓ | 100 | 0.06 | 0.00 | 0.12 | NA | FAD resample (1000) |
| R0 | R0_raw_u50 | 42 | R0 | KL-PaSST ↓ | 100 | 0.012 | 0.003 | 0.021 | NA | paired prompt bootstrap (4000) |
| R0 | R0_raw_u50 | 42 | R0 | centroid Hz (diag.) | 100 | -18.637 | -22.830 | -14.641 | NA | paired prompt bootstrap (4000) |
| R0 | R0_raw_u50 | 42 | R0 | rolloff85 Hz (diag.) | 100 | -34.820 | -42.355 | -27.219 | NA | paired prompt bootstrap (4000) |
| R1 | R1_ema_u50 | 42 | R0 | M3 ↑ | 100 | -0.002 | -0.008 | 0.003 | NA | paired prompt bootstrap (4000) |
| R1 | R1_ema_u50 | 42 | R0 | CE ↑ | 100 | -0.002 | -0.010 | 0.006 | NA | paired prompt bootstrap (4000) |
| R1 | R1_ema_u50 | 42 | R0 | PQ ↑ | 100 | -0.005 | -0.010 | 0.000 | NA | paired prompt bootstrap (4000) |
| R1 | R1_ema_u50 | 42 | R0 | z_M3 ↑ | 100 | -0.003 | -0.010 | 0.004 | NA | paired prompt bootstrap (4000) |
| R1 | R1_ema_u50 | 42 | R0 | AB z ↑ | 100 | -0.004 | -0.011 | 0.002 | NA | paired prompt bootstrap (4000) |
| R1 | R1_ema_u50 | 42 | R0 | R1 ↑ | 100 | -0.003 | -0.008 | 0.001 | NA | paired prompt bootstrap (4000) |
| R1 | R1_ema_u50 | 42 | R0 | R2 ↑ | 100 | -0.003 | -0.010 | 0.005 | NA | paired prompt bootstrap (4000) |
| R1 | R1_ema_u50 | 42 | R0 | CLAP ↑ | 100 | -0.001 | -0.004 | 0.002 | NA | paired prompt bootstrap (4000) |
| R1 | R1_ema_u50 | 42 | R0 | FAD ↓ | 100 | 0.00 | -0.03 | 0.03 | NA | FAD resample (1000) |
| R1 | R1_ema_u50 | 42 | R0 | KL-PaSST ↓ | 100 | 0.003 | -0.005 | 0.010 | NA | paired prompt bootstrap (4000) |
| R1 | R1_ema_u50 | 42 | R0 | centroid Hz (diag.) | 100 | 0.169 | -0.663 | 1.073 | NA | paired prompt bootstrap (4000) |
| R1 | R1_ema_u50 | 42 | R0 | rolloff85 Hz (diag.) | 100 | 0.998 | -0.992 | 3.207 | NA | paired prompt bootstrap (4000) |
| R1 | R1_valsel_ema_u25 | 42 | R0 | M3 ↑ | 100 | -0.003 | -0.010 | 0.003 | NA | paired prompt bootstrap (4000) |
| R1 | R1_valsel_ema_u25 | 42 | R0 | CE ↑ | 100 | -0.006 | -0.014 | 0.002 | NA | paired prompt bootstrap (4000) |
| R1 | R1_valsel_ema_u25 | 42 | R0 | PQ ↑ | 100 | -0.005 | -0.011 | 0.001 | NA | paired prompt bootstrap (4000) |
| R1 | R1_valsel_ema_u25 | 42 | R0 | z_M3 ↑ | 100 | -0.004 | -0.013 | 0.004 | NA | paired prompt bootstrap (4000) |
| R1 | R1_valsel_ema_u25 | 42 | R0 | AB z ↑ | 100 | -0.006 | -0.013 | 0.000 | NA | paired prompt bootstrap (4000) |
| R1 | R1_valsel_ema_u25 | 42 | R0 | R1 ↑ | 100 | -0.005 | -0.011 | 0.000 | NA | paired prompt bootstrap (4000) |
| R1 | R1_valsel_ema_u25 | 42 | R0 | R2 ↑ | 100 | -0.007 | -0.016 | 0.001 | NA | paired prompt bootstrap (4000) |
| R1 | R1_valsel_ema_u25 | 42 | R0 | CLAP ↑ | 100 | 0.001 | -0.001 | 0.004 | NA | paired prompt bootstrap (4000) |
| R1 | R1_valsel_ema_u25 | 42 | R0 | FAD ↓ | 100 | 0.00 | -0.05 | 0.04 | NA | FAD resample (1000) |
| R1 | R1_valsel_ema_u25 | 42 | R0 | KL-PaSST ↓ | 100 | 0.006 | -0.001 | 0.013 | NA | paired prompt bootstrap (4000) |
| R1 | R1_valsel_ema_u25 | 42 | R0 | centroid Hz (diag.) | 100 | -0.040 | -0.823 | 0.754 | NA | paired prompt bootstrap (4000) |
| R1 | R1_valsel_ema_u25 | 42 | R0 | rolloff85 Hz (diag.) | 100 | -0.316 | -2.238 | 1.429 | NA | paired prompt bootstrap (4000) |
| R1 | R1_raw_u50 | 42 | R0 | M3 ↑ | 100 | 0.009 | 0.001 | 0.018 | NA | paired prompt bootstrap (4000) |
| R1 | R1_raw_u50 | 42 | R0 | CE ↑ | 100 | 0.031 | 0.015 | 0.051 | NA | paired prompt bootstrap (4000) |
| R1 | R1_raw_u50 | 42 | R0 | PQ ↑ | 100 | 0.014 | 0.005 | 0.022 | NA | paired prompt bootstrap (4000) |
| R1 | R1_raw_u50 | 42 | R0 | z_M3 ↑ | 100 | 0.012 | 0.001 | 0.023 | NA | paired prompt bootstrap (4000) |
| R1 | R1_raw_u50 | 42 | R0 | AB z ↑ | 100 | 0.023 | 0.013 | 0.035 | NA | paired prompt bootstrap (4000) |
| R1 | R1_raw_u50 | 42 | R0 | R1 ↑ | 100 | 0.018 | 0.010 | 0.026 | NA | paired prompt bootstrap (4000) |
| R1 | R1_raw_u50 | 42 | R0 | R2 ↑ | 100 | 0.014 | 0.001 | 0.027 | NA | paired prompt bootstrap (4000) |
| R1 | R1_raw_u50 | 42 | R0 | CLAP ↑ | 100 | 0.000 | -0.003 | 0.003 | NA | paired prompt bootstrap (4000) |
| R1 | R1_raw_u50 | 42 | R0 | FAD ↓ | 100 | 0.06 | 0.00 | 0.13 | NA | FAD resample (1000) |
| R1 | R1_raw_u50 | 42 | R0 | KL-PaSST ↓ | 100 | 0.007 | -0.002 | 0.016 | NA | paired prompt bootstrap (4000) |
| R1 | R1_raw_u50 | 42 | R0 | centroid Hz (diag.) | 100 | -14.161 | -17.181 | -11.200 | NA | paired prompt bootstrap (4000) |
| R1 | R1_raw_u50 | 42 | R0 | rolloff85 Hz (diag.) | 100 | -25.025 | -30.906 | -19.570 | NA | paired prompt bootstrap (4000) |
| R2 | R2_ema_u50 | 42 | R0 | M3 ↑ | 100 | 0.000 | -0.005 | 0.005 | NA | paired prompt bootstrap (4000) |
| R2 | R2_ema_u50 | 42 | R0 | CE ↑ | 100 | 0.001 | -0.008 | 0.009 | NA | paired prompt bootstrap (4000) |
| R2 | R2_ema_u50 | 42 | R0 | PQ ↑ | 100 | -0.003 | -0.007 | 0.001 | NA | paired prompt bootstrap (4000) |
| R2 | R2_ema_u50 | 42 | R0 | z_M3 ↑ | 100 | 0.000 | -0.007 | 0.006 | NA | paired prompt bootstrap (4000) |
| R2 | R2_ema_u50 | 42 | R0 | AB z ↑ | 100 | -0.002 | -0.008 | 0.004 | NA | paired prompt bootstrap (4000) |
| R2 | R2_ema_u50 | 42 | R0 | R1 ↑ | 100 | -0.001 | -0.006 | 0.004 | NA | paired prompt bootstrap (4000) |
| R2 | R2_ema_u50 | 42 | R0 | R2 ↑ | 100 | 0.001 | -0.006 | 0.007 | NA | paired prompt bootstrap (4000) |
| R2 | R2_ema_u50 | 42 | R0 | CLAP ↑ | 100 | 0.001 | -0.001 | 0.003 | NA | paired prompt bootstrap (4000) |
| R2 | R2_ema_u50 | 42 | R0 | FAD ↓ | 100 | 0.01 | -0.03 | 0.05 | NA | FAD resample (1000) |
| R2 | R2_ema_u50 | 42 | R0 | KL-PaSST ↓ | 100 | 0.005 | -0.002 | 0.012 | NA | paired prompt bootstrap (4000) |
| R2 | R2_ema_u50 | 42 | R0 | centroid Hz (diag.) | 100 | -0.399 | -1.257 | 0.390 | NA | paired prompt bootstrap (4000) |
| R2 | R2_ema_u50 | 42 | R0 | rolloff85 Hz (diag.) | 100 | -0.557 | -2.828 | 1.579 | NA | paired prompt bootstrap (4000) |
| R2 | R2_valsel_ema_u40 | 42 | R0 | M3 ↑ | 100 | -0.003 | -0.008 | 0.002 | NA | paired prompt bootstrap (4000) |
| R2 | R2_valsel_ema_u40 | 42 | R0 | CE ↑ | 100 | -0.011 | -0.020 | -0.002 | NA | paired prompt bootstrap (4000) |
| R2 | R2_valsel_ema_u40 | 42 | R0 | PQ ↑ | 100 | -0.003 | -0.008 | 0.003 | NA | paired prompt bootstrap (4000) |
| R2 | R2_valsel_ema_u40 | 42 | R0 | z_M3 ↑ | 100 | -0.004 | -0.010 | 0.003 | NA | paired prompt bootstrap (4000) |
| R2 | R2_valsel_ema_u40 | 42 | R0 | AB z ↑ | 100 | -0.007 | -0.013 | 0.000 | NA | paired prompt bootstrap (4000) |
| R2 | R2_valsel_ema_u40 | 42 | R0 | R1 ↑ | 100 | -0.005 | -0.010 | 0.000 | NA | paired prompt bootstrap (4000) |
| R2 | R2_valsel_ema_u40 | 42 | R0 | R2 ↑ | 100 | -0.005 | -0.011 | 0.001 | NA | paired prompt bootstrap (4000) |
| R2 | R2_valsel_ema_u40 | 42 | R0 | CLAP ↑ | 100 | 0.002 | -0.001 | 0.005 | NA | paired prompt bootstrap (4000) |
| R2 | R2_valsel_ema_u40 | 42 | R0 | FAD ↓ | 100 | 0.01 | -0.02 | 0.04 | NA | FAD resample (1000) |
| R2 | R2_valsel_ema_u40 | 42 | R0 | KL-PaSST ↓ | 100 | 0.002 | -0.005 | 0.009 | NA | paired prompt bootstrap (4000) |
| R2 | R2_valsel_ema_u40 | 42 | R0 | centroid Hz (diag.) | 100 | 0.031 | -1.209 | 1.193 | NA | paired prompt bootstrap (4000) |
| R2 | R2_valsel_ema_u40 | 42 | R0 | rolloff85 Hz (diag.) | 100 | -1.190 | -4.315 | 1.569 | NA | paired prompt bootstrap (4000) |
| R2 | R2_raw_u50 | 42 | R0 | M3 ↑ | 100 | 0.007 | -0.002 | 0.016 | NA | paired prompt bootstrap (4000) |
| R2 | R2_raw_u50 | 42 | R0 | CE ↑ | 100 | 0.007 | -0.004 | 0.018 | NA | paired prompt bootstrap (4000) |
| R2 | R2_raw_u50 | 42 | R0 | PQ ↑ | 100 | 0.010 | 0.001 | 0.018 | NA | paired prompt bootstrap (4000) |
| R2 | R2_raw_u50 | 42 | R0 | z_M3 ↑ | 100 | 0.009 | -0.003 | 0.021 | NA | paired prompt bootstrap (4000) |
| R2 | R2_raw_u50 | 42 | R0 | AB z ↑ | 100 | 0.010 | 0.001 | 0.019 | NA | paired prompt bootstrap (4000) |
| R2 | R2_raw_u50 | 42 | R0 | R1 ↑ | 100 | 0.009 | 0.002 | 0.017 | NA | paired prompt bootstrap (4000) |
| R2 | R2_raw_u50 | 42 | R0 | R2 ↑ | 100 | 0.009 | -0.003 | 0.021 | NA | paired prompt bootstrap (4000) |
| R2 | R2_raw_u50 | 42 | R0 | CLAP ↑ | 100 | -0.001 | -0.004 | 0.001 | NA | paired prompt bootstrap (4000) |
| R2 | R2_raw_u50 | 42 | R0 | FAD ↓ | 100 | 0.06 | 0.01 | 0.10 | NA | FAD resample (1000) |
| R2 | R2_raw_u50 | 42 | R0 | KL-PaSST ↓ | 100 | 0.009 | 0.002 | 0.016 | NA | paired prompt bootstrap (4000) |
| R2 | R2_raw_u50 | 42 | R0 | centroid Hz (diag.) | 100 | -7.867 | -9.945 | -5.967 | NA | paired prompt bootstrap (4000) |
| R2 | R2_raw_u50 | 42 | R0 | rolloff85 Hz (diag.) | 100 | -12.940 | -17.768 | -8.710 | NA | paired prompt bootstrap (4000) |
| B0 | B0 | 43 | R0 | M3 ↑ | 100 | 0.000 | -0.006 | 0.005 | NA | paired prompt bootstrap (4000) |
| B0 | B0 | 43 | R0 | CE ↑ | 100 | -0.008 | -0.019 | 0.002 | NA | paired prompt bootstrap (4000) |
| B0 | B0 | 43 | R0 | PQ ↑ | 100 | -0.003 | -0.009 | 0.003 | NA | paired prompt bootstrap (4000) |
| B0 | B0 | 43 | R0 | z_M3 ↑ | 100 | 0.000 | -0.008 | 0.007 | NA | paired prompt bootstrap (4000) |
| B0 | B0 | 43 | R0 | AB z ↑ | 100 | -0.006 | -0.014 | 0.002 | NA | paired prompt bootstrap (4000) |
| B0 | B0 | 43 | R0 | R1 ↑ | 100 | -0.003 | -0.008 | 0.002 | NA | paired prompt bootstrap (4000) |
| B0 | B0 | 43 | R0 | R2 ↑ | 100 | 0.000 | -0.007 | 0.008 | NA | paired prompt bootstrap (4000) |
| B0 | B0 | 43 | R0 | CLAP ↑ | 100 | 0.001 | -0.001 | 0.004 | NA | paired prompt bootstrap (4000) |
| B0 | B0 | 43 | R0 | FAD ↓ | 100 | -0.03 | -0.07 | 0.01 | NA | FAD resample (1000) |
| B0 | B0 | 43 | R0 | KL-PaSST ↓ | 100 | 0.003 | -0.003 | 0.010 | NA | paired prompt bootstrap (4000) |
| B0 | B0 | 43 | R0 | centroid Hz (diag.) | 100 | -0.352 | -2.026 | 1.018 | NA | paired prompt bootstrap (4000) |
| B0 | B0 | 43 | R0 | rolloff85 Hz (diag.) | 100 | -0.406 | -3.938 | 2.303 | NA | paired prompt bootstrap (4000) |
| R0 | R0_valsel_ema_u10 | 43 | R0 | M3 ↑ | 100 | -0.001 | -0.006 | 0.005 | NA | paired prompt bootstrap (4000) |
| R0 | R0_valsel_ema_u10 | 43 | R0 | CE ↑ | 100 | -0.003 | -0.014 | 0.007 | NA | paired prompt bootstrap (4000) |
| R0 | R0_valsel_ema_u10 | 43 | R0 | PQ ↑ | 100 | 0.000 | -0.006 | 0.006 | NA | paired prompt bootstrap (4000) |
| R0 | R0_valsel_ema_u10 | 43 | R0 | z_M3 ↑ | 100 | -0.001 | -0.008 | 0.007 | NA | paired prompt bootstrap (4000) |
| R0 | R0_valsel_ema_u10 | 43 | R0 | AB z ↑ | 100 | -0.001 | -0.009 | 0.007 | NA | paired prompt bootstrap (4000) |
| R0 | R0_valsel_ema_u10 | 43 | R0 | R1 ↑ | 100 | -0.001 | -0.006 | 0.004 | NA | paired prompt bootstrap (4000) |
| R0 | R0_valsel_ema_u10 | 43 | R0 | R2 ↑ | 100 | 0.001 | -0.006 | 0.008 | NA | paired prompt bootstrap (4000) |
| R0 | R0_valsel_ema_u10 | 43 | R0 | CLAP ↑ | 100 | 0.002 | -0.001 | 0.005 | NA | paired prompt bootstrap (4000) |
| R0 | R0_valsel_ema_u10 | 43 | R0 | FAD ↓ | 100 | -0.01 | -0.06 | 0.03 | NA | FAD resample (1000) |
| R0 | R0_valsel_ema_u10 | 43 | R0 | KL-PaSST ↓ | 100 | -0.002 | -0.010 | 0.007 | NA | paired prompt bootstrap (4000) |
| R0 | R0_valsel_ema_u10 | 43 | R0 | centroid Hz (diag.) | 100 | -0.143 | -1.661 | 1.098 | NA | paired prompt bootstrap (4000) |
| R0 | R0_valsel_ema_u10 | 43 | R0 | rolloff85 Hz (diag.) | 100 | -0.219 | -3.643 | 2.476 | NA | paired prompt bootstrap (4000) |
| R0 | R0_raw_u50 | 43 | R0 | M3 ↑ | 100 | 0.013 | -0.008 | 0.033 | NA | paired prompt bootstrap (4000) |
| R0 | R0_raw_u50 | 43 | R0 | CE ↑ | 100 | 0.033 | -0.006 | 0.075 | NA | paired prompt bootstrap (4000) |
| R0 | R0_raw_u50 | 43 | R0 | PQ ↑ | 100 | -0.013 | -0.042 | 0.012 | NA | paired prompt bootstrap (4000) |
| R0 | R0_raw_u50 | 43 | R0 | z_M3 ↑ | 100 | 0.016 | -0.010 | 0.042 | NA | paired prompt bootstrap (4000) |
| R0 | R0_raw_u50 | 43 | R0 | AB z ↑ | 100 | 0.005 | -0.021 | 0.027 | NA | paired prompt bootstrap (4000) |
| R0 | R0_raw_u50 | 43 | R0 | R1 ↑ | 100 | 0.011 | -0.013 | 0.032 | NA | paired prompt bootstrap (4000) |
| R0 | R0_raw_u50 | 43 | R0 | R2 ↑ | 100 | 0.009 | -0.018 | 0.034 | NA | paired prompt bootstrap (4000) |
| R0 | R0_raw_u50 | 43 | R0 | CLAP ↑ | 100 | 0.000 | -0.004 | 0.003 | NA | paired prompt bootstrap (4000) |
| R0 | R0_raw_u50 | 43 | R0 | FAD ↓ | 100 | -0.03 | -0.12 | 0.06 | NA | FAD resample (1000) |
| R0 | R0_raw_u50 | 43 | R0 | KL-PaSST ↓ | 100 | -0.003 | -0.021 | 0.014 | NA | paired prompt bootstrap (4000) |
| R0 | R0_raw_u50 | 43 | R0 | centroid Hz (diag.) | 100 | -44.860 | -65.707 | -30.395 | NA | paired prompt bootstrap (4000) |
| R0 | R0_raw_u50 | 43 | R0 | rolloff85 Hz (diag.) | 100 | -78.988 | -103.623 | -56.580 | NA | paired prompt bootstrap (4000) |
| R1 | R1_ema_u50 | 43 | R0 | M3 ↑ | 100 | 0.001 | -0.004 | 0.007 | NA | paired prompt bootstrap (4000) |
| R1 | R1_ema_u50 | 43 | R0 | CE ↑ | 100 | 0.001 | -0.007 | 0.009 | NA | paired prompt bootstrap (4000) |
| R1 | R1_ema_u50 | 43 | R0 | PQ ↑ | 100 | -0.001 | -0.006 | 0.003 | NA | paired prompt bootstrap (4000) |
| R1 | R1_ema_u50 | 43 | R0 | z_M3 ↑ | 100 | 0.002 | -0.005 | 0.009 | NA | paired prompt bootstrap (4000) |
| R1 | R1_ema_u50 | 43 | R0 | AB z ↑ | 100 | -0.001 | -0.006 | 0.005 | NA | paired prompt bootstrap (4000) |
| R1 | R1_ema_u50 | 43 | R0 | R1 ↑ | 100 | 0.001 | -0.004 | 0.005 | NA | paired prompt bootstrap (4000) |
| R1 | R1_ema_u50 | 43 | R0 | R2 ↑ | 100 | 0.003 | -0.004 | 0.010 | NA | paired prompt bootstrap (4000) |
| R1 | R1_ema_u50 | 43 | R0 | CLAP ↑ | 100 | 0.003 | 0.000 | 0.005 | NA | paired prompt bootstrap (4000) |
| R1 | R1_ema_u50 | 43 | R0 | FAD ↓ | 100 | -0.02 | -0.06 | 0.02 | NA | FAD resample (1000) |
| R1 | R1_ema_u50 | 43 | R0 | KL-PaSST ↓ | 100 | 0.003 | -0.006 | 0.011 | NA | paired prompt bootstrap (4000) |
| R1 | R1_ema_u50 | 43 | R0 | centroid Hz (diag.) | 100 | 0.242 | -0.829 | 1.234 | NA | paired prompt bootstrap (4000) |
| R1 | R1_ema_u50 | 43 | R0 | rolloff85 Hz (diag.) | 100 | 1.535 | -0.525 | 3.608 | NA | paired prompt bootstrap (4000) |
| R1 | R1_valsel_ema_u10 | 43 | R0 | M3 ↑ | 100 | 0.002 | -0.003 | 0.008 | NA | paired prompt bootstrap (4000) |
| R1 | R1_valsel_ema_u10 | 43 | R0 | CE ↑ | 100 | -0.004 | -0.014 | 0.005 | NA | paired prompt bootstrap (4000) |
| R1 | R1_valsel_ema_u10 | 43 | R0 | PQ ↑ | 100 | 0.000 | -0.006 | 0.007 | NA | paired prompt bootstrap (4000) |
| R1 | R1_valsel_ema_u10 | 43 | R0 | z_M3 ↑ | 100 | 0.003 | -0.004 | 0.011 | NA | paired prompt bootstrap (4000) |
| R1 | R1_valsel_ema_u10 | 43 | R0 | AB z ↑ | 100 | -0.002 | -0.009 | 0.006 | NA | paired prompt bootstrap (4000) |
| R1 | R1_valsel_ema_u10 | 43 | R0 | R1 ↑ | 100 | 0.001 | -0.004 | 0.005 | NA | paired prompt bootstrap (4000) |
| R1 | R1_valsel_ema_u10 | 43 | R0 | R2 ↑ | 100 | 0.005 | -0.003 | 0.013 | NA | paired prompt bootstrap (4000) |
| R1 | R1_valsel_ema_u10 | 43 | R0 | CLAP ↑ | 100 | 0.002 | -0.001 | 0.004 | NA | paired prompt bootstrap (4000) |
| R1 | R1_valsel_ema_u10 | 43 | R0 | FAD ↓ | 100 | -0.03 | -0.07 | 0.02 | NA | FAD resample (1000) |
| R1 | R1_valsel_ema_u10 | 43 | R0 | KL-PaSST ↓ | 100 | 0.002 | -0.006 | 0.009 | NA | paired prompt bootstrap (4000) |
| R1 | R1_valsel_ema_u10 | 43 | R0 | centroid Hz (diag.) | 100 | 0.087 | -1.079 | 1.097 | NA | paired prompt bootstrap (4000) |
| R1 | R1_valsel_ema_u10 | 43 | R0 | rolloff85 Hz (diag.) | 100 | 1.204 | -0.822 | 3.102 | NA | paired prompt bootstrap (4000) |
| R1 | R1_raw_u50 | 43 | R0 | M3 ↑ | 100 | -0.004 | -0.030 | 0.016 | NA | paired prompt bootstrap (4000) |
| R1 | R1_raw_u50 | 43 | R0 | CE ↑ | 100 | 0.033 | -0.005 | 0.075 | NA | paired prompt bootstrap (4000) |
| R1 | R1_raw_u50 | 43 | R0 | PQ ↑ | 100 | -0.010 | -0.036 | 0.013 | NA | paired prompt bootstrap (4000) |
| R1 | R1_raw_u50 | 43 | R0 | z_M3 ↑ | 100 | -0.006 | -0.039 | 0.021 | NA | paired prompt bootstrap (4000) |
| R1 | R1_raw_u50 | 43 | R0 | AB z ↑ | 100 | 0.007 | -0.017 | 0.029 | NA | paired prompt bootstrap (4000) |
| R1 | R1_raw_u50 | 43 | R0 | R1 ↑ | 100 | 0.001 | -0.027 | 0.023 | NA | paired prompt bootstrap (4000) |
| R1 | R1_raw_u50 | 43 | R0 | R2 ↑ | 100 | -0.002 | -0.037 | 0.025 | NA | paired prompt bootstrap (4000) |
| R1 | R1_raw_u50 | 43 | R0 | CLAP ↑ | 100 | -0.001 | -0.005 | 0.002 | NA | paired prompt bootstrap (4000) |
| R1 | R1_raw_u50 | 43 | R0 | FAD ↓ | 100 | 0.01 | -0.07 | 0.09 | NA | FAD resample (1000) |
| R1 | R1_raw_u50 | 43 | R0 | KL-PaSST ↓ | 100 | -0.003 | -0.021 | 0.012 | NA | paired prompt bootstrap (4000) |
| R1 | R1_raw_u50 | 43 | R0 | centroid Hz (diag.) | 100 | -7.447 | -17.569 | 0.452 | NA | paired prompt bootstrap (4000) |
| R1 | R1_raw_u50 | 43 | R0 | rolloff85 Hz (diag.) | 100 | -0.472 | -11.796 | 11.597 | NA | paired prompt bootstrap (4000) |
| R2 | R2_ema_u50 | 43 | R0 | M3 ↑ | 100 | 0.002 | -0.003 | 0.008 | NA | paired prompt bootstrap (4000) |
| R2 | R2_ema_u50 | 43 | R0 | CE ↑ | 100 | -0.001 | -0.008 | 0.006 | NA | paired prompt bootstrap (4000) |
| R2 | R2_ema_u50 | 43 | R0 | PQ ↑ | 100 | 0.003 | -0.003 | 0.009 | NA | paired prompt bootstrap (4000) |
| R2 | R2_ema_u50 | 43 | R0 | z_M3 ↑ | 100 | 0.003 | -0.004 | 0.010 | NA | paired prompt bootstrap (4000) |
| R2 | R2_ema_u50 | 43 | R0 | AB z ↑ | 100 | 0.001 | -0.005 | 0.008 | NA | paired prompt bootstrap (4000) |
| R2 | R2_ema_u50 | 43 | R0 | R1 ↑ | 100 | 0.002 | -0.002 | 0.006 | NA | paired prompt bootstrap (4000) |
| R2 | R2_ema_u50 | 43 | R0 | R2 ↑ | 100 | 0.002 | -0.005 | 0.009 | NA | paired prompt bootstrap (4000) |
| R2 | R2_ema_u50 | 43 | R0 | CLAP ↑ | 100 | -0.001 | -0.003 | 0.001 | NA | paired prompt bootstrap (4000) |
| R2 | R2_ema_u50 | 43 | R0 | FAD ↓ | 100 | -0.01 | -0.05 | 0.03 | NA | FAD resample (1000) |
| R2 | R2_ema_u50 | 43 | R0 | KL-PaSST ↓ | 100 | 0.001 | -0.006 | 0.008 | NA | paired prompt bootstrap (4000) |
| R2 | R2_ema_u50 | 43 | R0 | centroid Hz (diag.) | 100 | -0.217 | -1.398 | 0.731 | NA | paired prompt bootstrap (4000) |
| R2 | R2_ema_u50 | 43 | R0 | rolloff85 Hz (diag.) | 100 | 0.667 | -1.437 | 2.599 | NA | paired prompt bootstrap (4000) |
| R2 | R2_valsel_ema_u40 | 43 | R0 | M3 ↑ | 100 | 0.003 | -0.003 | 0.010 | NA | paired prompt bootstrap (4000) |
| R2 | R2_valsel_ema_u40 | 43 | R0 | CE ↑ | 100 | -0.003 | -0.009 | 0.004 | NA | paired prompt bootstrap (4000) |
| R2 | R2_valsel_ema_u40 | 43 | R0 | PQ ↑ | 100 | -0.002 | -0.008 | 0.003 | NA | paired prompt bootstrap (4000) |
| R2 | R2_valsel_ema_u40 | 43 | R0 | z_M3 ↑ | 100 | 0.004 | -0.004 | 0.013 | NA | paired prompt bootstrap (4000) |
| R2 | R2_valsel_ema_u40 | 43 | R0 | AB z ↑ | 100 | -0.003 | -0.009 | 0.003 | NA | paired prompt bootstrap (4000) |
| R2 | R2_valsel_ema_u40 | 43 | R0 | R1 ↑ | 100 | 0.001 | -0.004 | 0.005 | NA | paired prompt bootstrap (4000) |
| R2 | R2_valsel_ema_u40 | 43 | R0 | R2 ↑ | 100 | 0.002 | -0.006 | 0.010 | NA | paired prompt bootstrap (4000) |
| R2 | R2_valsel_ema_u40 | 43 | R0 | CLAP ↑ | 100 | 0.001 | -0.001 | 0.003 | NA | paired prompt bootstrap (4000) |
| R2 | R2_valsel_ema_u40 | 43 | R0 | FAD ↓ | 100 | -0.02 | -0.06 | 0.02 | NA | FAD resample (1000) |
| R2 | R2_valsel_ema_u40 | 43 | R0 | KL-PaSST ↓ | 100 | 0.001 | -0.005 | 0.007 | NA | paired prompt bootstrap (4000) |
| R2 | R2_valsel_ema_u40 | 43 | R0 | centroid Hz (diag.) | 100 | -0.341 | -1.615 | 0.809 | NA | paired prompt bootstrap (4000) |
| R2 | R2_valsel_ema_u40 | 43 | R0 | rolloff85 Hz (diag.) | 100 | 0.239 | -2.059 | 2.362 | NA | paired prompt bootstrap (4000) |
| R2 | R2_raw_u50 | 43 | R0 | M3 ↑ | 100 | 0.008 | -0.002 | 0.018 | NA | paired prompt bootstrap (4000) |
| R2 | R2_raw_u50 | 43 | R0 | CE ↑ | 100 | 0.040 | 0.014 | 0.075 | NA | paired prompt bootstrap (4000) |
| R2 | R2_raw_u50 | 43 | R0 | PQ ↑ | 100 | -0.003 | -0.024 | 0.013 | NA | paired prompt bootstrap (4000) |
| R2 | R2_raw_u50 | 43 | R0 | z_M3 ↑ | 100 | 0.010 | -0.003 | 0.023 | NA | paired prompt bootstrap (4000) |
| R2 | R2_raw_u50 | 43 | R0 | AB z ↑ | 100 | 0.015 | 0.000 | 0.029 | NA | paired prompt bootstrap (4000) |
| R2 | R2_raw_u50 | 43 | R0 | R1 ↑ | 100 | 0.012 | 0.001 | 0.024 | NA | paired prompt bootstrap (4000) |
| R2 | R2_raw_u50 | 43 | R0 | R2 ↑ | 100 | 0.010 | -0.004 | 0.024 | NA | paired prompt bootstrap (4000) |
| R2 | R2_raw_u50 | 43 | R0 | CLAP ↑ | 100 | 0.002 | -0.001 | 0.005 | NA | paired prompt bootstrap (4000) |
| R2 | R2_raw_u50 | 43 | R0 | FAD ↓ | 100 | 0.01 | -0.06 | 0.07 | NA | FAD resample (1000) |
| R2 | R2_raw_u50 | 43 | R0 | KL-PaSST ↓ | 100 | -0.002 | -0.014 | 0.009 | NA | paired prompt bootstrap (4000) |
| R2 | R2_raw_u50 | 43 | R0 | centroid Hz (diag.) | 100 | -2.329 | -6.890 | 2.344 | NA | paired prompt bootstrap (4000) |
| R2 | R2_raw_u50 | 43 | R0 | rolloff85 Hz (diag.) | 100 | 2.302 | -6.652 | 12.220 | NA | paired prompt bootstrap (4000) |
| B0 | B0 | 44 | R0 | M3 ↑ | 100 | -0.003 | -0.008 | 0.003 | NA | paired prompt bootstrap (4000) |
| B0 | B0 | 44 | R0 | CE ↑ | 100 | -0.008 | -0.017 | 0.001 | NA | paired prompt bootstrap (4000) |
| B0 | B0 | 44 | R0 | PQ ↑ | 100 | -0.001 | -0.007 | 0.005 | NA | paired prompt bootstrap (4000) |
| B0 | B0 | 44 | R0 | z_M3 ↑ | 100 | -0.003 | -0.010 | 0.004 | NA | paired prompt bootstrap (4000) |
| B0 | B0 | 44 | R0 | AB z ↑ | 100 | -0.004 | -0.011 | 0.003 | NA | paired prompt bootstrap (4000) |
| B0 | B0 | 44 | R0 | R1 ↑ | 100 | -0.004 | -0.008 | 0.001 | NA | paired prompt bootstrap (4000) |
| B0 | B0 | 44 | R0 | R2 ↑ | 100 | -0.003 | -0.010 | 0.004 | NA | paired prompt bootstrap (4000) |
| B0 | B0 | 44 | R0 | CLAP ↑ | 100 | -0.001 | -0.004 | 0.002 | NA | paired prompt bootstrap (4000) |
| B0 | B0 | 44 | R0 | FAD ↓ | 100 | 0.00 | -0.04 | 0.04 | NA | FAD resample (1000) |
| B0 | B0 | 44 | R0 | KL-PaSST ↓ | 100 | 0.003 | -0.003 | 0.010 | NA | paired prompt bootstrap (4000) |
| B0 | B0 | 44 | R0 | centroid Hz (diag.) | 100 | 0.533 | -0.337 | 1.404 | NA | paired prompt bootstrap (4000) |
| B0 | B0 | 44 | R0 | rolloff85 Hz (diag.) | 100 | 0.371 | -1.354 | 2.064 | NA | paired prompt bootstrap (4000) |
| R0 | R0_valsel_ema_u40 | 44 | R0 | M3 ↑ | 100 | -0.002 | -0.008 | 0.005 | NA | paired prompt bootstrap (4000) |
| R0 | R0_valsel_ema_u40 | 44 | R0 | CE ↑ | 100 | -0.002 | -0.013 | 0.009 | NA | paired prompt bootstrap (4000) |
| R0 | R0_valsel_ema_u40 | 44 | R0 | PQ ↑ | 100 | 0.000 | -0.006 | 0.006 | NA | paired prompt bootstrap (4000) |
| R0 | R0_valsel_ema_u40 | 44 | R0 | z_M3 ↑ | 100 | -0.002 | -0.010 | 0.006 | NA | paired prompt bootstrap (4000) |
| R0 | R0_valsel_ema_u40 | 44 | R0 | AB z ↑ | 100 | -0.001 | -0.008 | 0.007 | NA | paired prompt bootstrap (4000) |
| R0 | R0_valsel_ema_u40 | 44 | R0 | R1 ↑ | 100 | -0.002 | -0.007 | 0.004 | NA | paired prompt bootstrap (4000) |
| R0 | R0_valsel_ema_u40 | 44 | R0 | R2 ↑ | 100 | -0.001 | -0.009 | 0.007 | NA | paired prompt bootstrap (4000) |
| R0 | R0_valsel_ema_u40 | 44 | R0 | CLAP ↑ | 100 | -0.001 | -0.004 | 0.001 | NA | paired prompt bootstrap (4000) |
| R0 | R0_valsel_ema_u40 | 44 | R0 | FAD ↓ | 100 | 0.03 | 0.00 | 0.06 | NA | FAD resample (1000) |
| R0 | R0_valsel_ema_u40 | 44 | R0 | KL-PaSST ↓ | 100 | 0.004 | -0.003 | 0.011 | NA | paired prompt bootstrap (4000) |
| R0 | R0_valsel_ema_u40 | 44 | R0 | centroid Hz (diag.) | 100 | 0.988 | -0.071 | 2.333 | NA | paired prompt bootstrap (4000) |
| R0 | R0_valsel_ema_u40 | 44 | R0 | rolloff85 Hz (diag.) | 100 | 2.181 | -0.399 | 5.489 | NA | paired prompt bootstrap (4000) |
| R0 | R0_raw_u50 | 44 | R0 | M3 ↑ | 100 | 0.014 | -0.014 | 0.037 | NA | paired prompt bootstrap (4000) |
| R0 | R0_raw_u50 | 44 | R0 | CE ↑ | 100 | 0.044 | 0.006 | 0.085 | NA | paired prompt bootstrap (4000) |
| R0 | R0_raw_u50 | 44 | R0 | PQ ↑ | 100 | -0.001 | -0.030 | 0.025 | NA | paired prompt bootstrap (4000) |
| R0 | R0_raw_u50 | 44 | R0 | z_M3 ↑ | 100 | 0.018 | -0.018 | 0.048 | NA | paired prompt bootstrap (4000) |
| R0 | R0_raw_u50 | 44 | R0 | AB z ↑ | 100 | 0.019 | -0.007 | 0.043 | NA | paired prompt bootstrap (4000) |
| R0 | R0_raw_u50 | 44 | R0 | R1 ↑ | 100 | 0.018 | -0.011 | 0.042 | NA | paired prompt bootstrap (4000) |
| R0 | R0_raw_u50 | 44 | R0 | R2 ↑ | 100 | 0.011 | -0.026 | 0.042 | NA | paired prompt bootstrap (4000) |
| R0 | R0_raw_u50 | 44 | R0 | CLAP ↑ | 100 | -0.002 | -0.007 | 0.003 | NA | paired prompt bootstrap (4000) |
| R0 | R0_raw_u50 | 44 | R0 | FAD ↓ | 100 | 0.05 | -0.06 | 0.15 | NA | FAD resample (1000) |
| R0 | R0_raw_u50 | 44 | R0 | KL-PaSST ↓ | 100 | 0.006 | -0.013 | 0.026 | NA | paired prompt bootstrap (4000) |
| R0 | R0_raw_u50 | 44 | R0 | centroid Hz (diag.) | 100 | -32.324 | -43.396 | -22.177 | NA | paired prompt bootstrap (4000) |
| R0 | R0_raw_u50 | 44 | R0 | rolloff85 Hz (diag.) | 100 | -49.571 | -66.090 | -32.301 | NA | paired prompt bootstrap (4000) |
| R1 | R1_ema_u50 | 44 | R0 | M3 ↑ | 100 | -0.001 | -0.007 | 0.006 | NA | paired prompt bootstrap (4000) |
| R1 | R1_ema_u50 | 44 | R0 | CE ↑ | 100 | -0.003 | -0.013 | 0.007 | NA | paired prompt bootstrap (4000) |
| R1 | R1_ema_u50 | 44 | R0 | PQ ↑ | 100 | 0.001 | -0.004 | 0.007 | NA | paired prompt bootstrap (4000) |
| R1 | R1_ema_u50 | 44 | R0 | z_M3 ↑ | 100 | -0.001 | -0.009 | 0.008 | NA | paired prompt bootstrap (4000) |
| R1 | R1_ema_u50 | 44 | R0 | AB z ↑ | 100 | 0.000 | -0.008 | 0.007 | NA | paired prompt bootstrap (4000) |
| R1 | R1_ema_u50 | 44 | R0 | R1 ↑ | 100 | -0.001 | -0.006 | 0.005 | NA | paired prompt bootstrap (4000) |
| R1 | R1_ema_u50 | 44 | R0 | R2 ↑ | 100 | 0.000 | -0.007 | 0.009 | NA | paired prompt bootstrap (4000) |
| R1 | R1_ema_u50 | 44 | R0 | CLAP ↑ | 100 | -0.002 | -0.005 | 0.000 | NA | paired prompt bootstrap (4000) |
| R1 | R1_ema_u50 | 44 | R0 | FAD ↓ | 100 | 0.01 | -0.03 | 0.06 | NA | FAD resample (1000) |
| R1 | R1_ema_u50 | 44 | R0 | KL-PaSST ↓ | 100 | -0.001 | -0.008 | 0.006 | NA | paired prompt bootstrap (4000) |
| R1 | R1_ema_u50 | 44 | R0 | centroid Hz (diag.) | 100 | 0.337 | -0.488 | 1.326 | NA | paired prompt bootstrap (4000) |
| R1 | R1_ema_u50 | 44 | R0 | rolloff85 Hz (diag.) | 100 | 1.572 | -0.723 | 4.094 | NA | paired prompt bootstrap (4000) |
| R1 | R1_valsel_ema_u20 | 44 | R0 | M3 ↑ | 100 | 0.002 | -0.005 | 0.010 | NA | paired prompt bootstrap (4000) |
| R1 | R1_valsel_ema_u20 | 44 | R0 | CE ↑ | 100 | -0.002 | -0.013 | 0.009 | NA | paired prompt bootstrap (4000) |
| R1 | R1_valsel_ema_u20 | 44 | R0 | PQ ↑ | 100 | 0.003 | -0.003 | 0.008 | NA | paired prompt bootstrap (4000) |
| R1 | R1_valsel_ema_u20 | 44 | R0 | z_M3 ↑ | 100 | 0.003 | -0.007 | 0.013 | NA | paired prompt bootstrap (4000) |
| R1 | R1_valsel_ema_u20 | 44 | R0 | AB z ↑ | 100 | 0.001 | -0.006 | 0.008 | NA | paired prompt bootstrap (4000) |
| R1 | R1_valsel_ema_u20 | 44 | R0 | R1 ↑ | 100 | 0.002 | -0.004 | 0.008 | NA | paired prompt bootstrap (4000) |
| R1 | R1_valsel_ema_u20 | 44 | R0 | R2 ↑ | 100 | 0.001 | -0.008 | 0.012 | NA | paired prompt bootstrap (4000) |
| R1 | R1_valsel_ema_u20 | 44 | R0 | CLAP ↑ | 100 | -0.001 | -0.004 | 0.002 | NA | paired prompt bootstrap (4000) |
| R1 | R1_valsel_ema_u20 | 44 | R0 | FAD ↓ | 100 | 0.02 | -0.03 | 0.06 | NA | FAD resample (1000) |
| R1 | R1_valsel_ema_u20 | 44 | R0 | KL-PaSST ↓ | 100 | 0.005 | -0.002 | 0.014 | NA | paired prompt bootstrap (4000) |
| R1 | R1_valsel_ema_u20 | 44 | R0 | centroid Hz (diag.) | 100 | 0.956 | 0.129 | 1.856 | NA | paired prompt bootstrap (4000) |
| R1 | R1_valsel_ema_u20 | 44 | R0 | rolloff85 Hz (diag.) | 100 | 0.645 | -1.466 | 2.620 | NA | paired prompt bootstrap (4000) |
| R1 | R1_raw_u50 | 44 | R0 | M3 ↑ | 100 | 0.019 | -0.001 | 0.037 | NA | paired prompt bootstrap (4000) |
| R1 | R1_raw_u50 | 44 | R0 | CE ↑ | 100 | 0.052 | 0.021 | 0.091 | NA | paired prompt bootstrap (4000) |
| R1 | R1_raw_u50 | 44 | R0 | PQ ↑ | 100 | 0.002 | -0.024 | 0.025 | NA | paired prompt bootstrap (4000) |
| R1 | R1_raw_u50 | 44 | R0 | z_M3 ↑ | 100 | 0.024 | -0.001 | 0.047 | NA | paired prompt bootstrap (4000) |
| R1 | R1_raw_u50 | 44 | R0 | AB z ↑ | 100 | 0.024 | 0.005 | 0.043 | NA | paired prompt bootstrap (4000) |
| R1 | R1_raw_u50 | 44 | R0 | R1 ↑ | 100 | 0.024 | 0.006 | 0.042 | NA | paired prompt bootstrap (4000) |
| R1 | R1_raw_u50 | 44 | R0 | R2 ↑ | 100 | 0.017 | -0.006 | 0.040 | NA | paired prompt bootstrap (4000) |
| R1 | R1_raw_u50 | 44 | R0 | CLAP ↑ | 100 | -0.004 | -0.009 | 0.001 | NA | paired prompt bootstrap (4000) |
| R1 | R1_raw_u50 | 44 | R0 | FAD ↓ | 100 | 0.08 | -0.02 | 0.17 | NA | FAD resample (1000) |
| R1 | R1_raw_u50 | 44 | R0 | KL-PaSST ↓ | 100 | 0.006 | -0.011 | 0.022 | NA | paired prompt bootstrap (4000) |
| R1 | R1_raw_u50 | 44 | R0 | centroid Hz (diag.) | 100 | -15.051 | -21.570 | -8.323 | NA | paired prompt bootstrap (4000) |
| R1 | R1_raw_u50 | 44 | R0 | rolloff85 Hz (diag.) | 100 | -16.833 | -31.590 | -1.882 | NA | paired prompt bootstrap (4000) |
| R2 | R2_ema_u50 | 44 | R0 | M3 ↑ | 100 | 0.002 | -0.004 | 0.009 | NA | paired prompt bootstrap (4000) |
| R2 | R2_ema_u50 | 44 | R0 | CE ↑ | 100 | 0.003 | -0.006 | 0.014 | NA | paired prompt bootstrap (4000) |
| R2 | R2_ema_u50 | 44 | R0 | PQ ↑ | 100 | 0.002 | -0.006 | 0.009 | NA | paired prompt bootstrap (4000) |
| R2 | R2_ema_u50 | 44 | R0 | z_M3 ↑ | 100 | 0.003 | -0.005 | 0.012 | NA | paired prompt bootstrap (4000) |
| R2 | R2_ema_u50 | 44 | R0 | AB z ↑ | 100 | 0.003 | -0.006 | 0.012 | NA | paired prompt bootstrap (4000) |
| R2 | R2_ema_u50 | 44 | R0 | R1 ↑ | 100 | 0.003 | -0.003 | 0.009 | NA | paired prompt bootstrap (4000) |
| R2 | R2_ema_u50 | 44 | R0 | R2 ↑ | 100 | 0.003 | -0.006 | 0.013 | NA | paired prompt bootstrap (4000) |
| R2 | R2_ema_u50 | 44 | R0 | CLAP ↑ | 100 | 0.000 | -0.003 | 0.003 | NA | paired prompt bootstrap (4000) |
| R2 | R2_ema_u50 | 44 | R0 | FAD ↓ | 100 | 0.01 | -0.03 | 0.05 | NA | FAD resample (1000) |
| R2 | R2_ema_u50 | 44 | R0 | KL-PaSST ↓ | 100 | -0.001 | -0.005 | 0.004 | NA | paired prompt bootstrap (4000) |
| R2 | R2_ema_u50 | 44 | R0 | centroid Hz (diag.) | 100 | 0.703 | -0.324 | 1.863 | NA | paired prompt bootstrap (4000) |
| R2 | R2_ema_u50 | 44 | R0 | rolloff85 Hz (diag.) | 100 | 1.346 | -1.169 | 4.265 | NA | paired prompt bootstrap (4000) |
| R2 | R2_valsel_ema_u20 | 44 | R0 | M3 ↑ | 100 | 0.001 | -0.006 | 0.009 | NA | paired prompt bootstrap (4000) |
| R2 | R2_valsel_ema_u20 | 44 | R0 | CE ↑ | 100 | -0.006 | -0.015 | 0.003 | NA | paired prompt bootstrap (4000) |
| R2 | R2_valsel_ema_u20 | 44 | R0 | PQ ↑ | 100 | 0.001 | -0.005 | 0.006 | NA | paired prompt bootstrap (4000) |
| R2 | R2_valsel_ema_u20 | 44 | R0 | z_M3 ↑ | 100 | 0.002 | -0.007 | 0.011 | NA | paired prompt bootstrap (4000) |
| R2 | R2_valsel_ema_u20 | 44 | R0 | AB z ↑ | 100 | -0.002 | -0.008 | 0.004 | NA | paired prompt bootstrap (4000) |
| R2 | R2_valsel_ema_u20 | 44 | R0 | R1 ↑ | 100 | 0.000 | -0.006 | 0.005 | NA | paired prompt bootstrap (4000) |
| R2 | R2_valsel_ema_u20 | 44 | R0 | R2 ↑ | 100 | 0.000 | -0.008 | 0.008 | NA | paired prompt bootstrap (4000) |
| R2 | R2_valsel_ema_u20 | 44 | R0 | CLAP ↑ | 100 | 0.000 | -0.003 | 0.002 | NA | paired prompt bootstrap (4000) |
| R2 | R2_valsel_ema_u20 | 44 | R0 | FAD ↓ | 100 | 0.02 | -0.03 | 0.05 | NA | FAD resample (1000) |
| R2 | R2_valsel_ema_u20 | 44 | R0 | KL-PaSST ↓ | 100 | 0.004 | -0.002 | 0.009 | NA | paired prompt bootstrap (4000) |
| R2 | R2_valsel_ema_u20 | 44 | R0 | centroid Hz (diag.) | 100 | 0.613 | -0.138 | 1.386 | NA | paired prompt bootstrap (4000) |
| R2 | R2_valsel_ema_u20 | 44 | R0 | rolloff85 Hz (diag.) | 100 | 0.426 | -1.713 | 2.603 | NA | paired prompt bootstrap (4000) |
| R2 | R2_raw_u50 | 44 | R0 | M3 ↑ | 100 | 0.012 | -0.009 | 0.031 | NA | paired prompt bootstrap (4000) |
| R2 | R2_raw_u50 | 44 | R0 | CE ↑ | 100 | 0.052 | 0.014 | 0.094 | NA | paired prompt bootstrap (4000) |
| R2 | R2_raw_u50 | 44 | R0 | PQ ↑ | 100 | -0.002 | -0.030 | 0.024 | NA | paired prompt bootstrap (4000) |
| R2 | R2_raw_u50 | 44 | R0 | z_M3 ↑ | 100 | 0.015 | -0.011 | 0.040 | NA | paired prompt bootstrap (4000) |
| R2 | R2_raw_u50 | 44 | R0 | AB z ↑ | 100 | 0.021 | -0.005 | 0.046 | NA | paired prompt bootstrap (4000) |
| R2 | R2_raw_u50 | 44 | R0 | R1 ↑ | 100 | 0.018 | -0.005 | 0.039 | NA | paired prompt bootstrap (4000) |
| R2 | R2_raw_u50 | 44 | R0 | R2 ↑ | 100 | 0.008 | -0.018 | 0.032 | NA | paired prompt bootstrap (4000) |
| R2 | R2_raw_u50 | 44 | R0 | CLAP ↑ | 100 | -0.002 | -0.007 | 0.002 | NA | paired prompt bootstrap (4000) |
| R2 | R2_raw_u50 | 44 | R0 | FAD ↓ | 100 | 0.08 | -0.02 | 0.17 | NA | FAD resample (1000) |
| R2 | R2_raw_u50 | 44 | R0 | KL-PaSST ↓ | 100 | 0.005 | -0.014 | 0.025 | NA | paired prompt bootstrap (4000) |
| R2 | R2_raw_u50 | 44 | R0 | centroid Hz (diag.) | 100 | -21.366 | -41.164 | -8.427 | NA | paired prompt bootstrap (4000) |
| R2 | R2_raw_u50 | 44 | R0 | rolloff85 Hz (diag.) | 100 | -24.753 | -48.713 | -4.216 | NA | paired prompt bootstrap (4000) |
