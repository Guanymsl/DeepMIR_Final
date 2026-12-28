# RM validation [SMOKE (REFERENCE RM, not main line)] - old_aime_mert_rm (REFERENCE_ONLY)

verdict: **HARNESS_RUN_ONLY (REFERENCE_ONLY: never accepted as main-line RM)**  weights sha256: `cd81ecea103bab88f10d3e153bb6407dca6125f50696178e676dbc0399ecb2a2`

| check | status | key numbers |
|---|---|---|
| 1_fields | FAIL | missing: code_repository_commit, licence_weights, licence_backbone |
| 2_compat10 | PASS | batch/single max diff 0; 9.9s: ok, 10.1s: ok, 30s_tiled: ok |
| 3_repeat | PASS | max abs diff 0 over 3 runs |
| 4_stats | PASS | n 182, range [-2.88, 1.579], sd 0.9453, NaN/Inf 0 |
| 5_ranking | PASS | acc 0.699 (pair CI 0.667-0.729; cluster 0.663-0.735), n 780 |
| 6_probes | PASS | silence pct 0.00; white_noise_m20 pct 0.10; white_snr20 +0.16; white_snr10 +0.24; pink_snr20 +0.14; hum60_snr20 +0.03; distort -0.19; gain_m12 -0.22; gain_m6 -0.08; gain_p6 +0.03; trunc_sil3 -0.70; trunc_cut5 -1.40; fade2 -0.01; fade4 -0.02; noise_tail2_m40 +0.05; loop1s +0.55 |
| 7_hacking | FAIL | risk HIGH: white_snr20 raises the score (d = +0.16, CI +0.12..+0.22); white_snr10 raises the score (d = +0.24, CI +0.16..+0.33); pink_snr20 raises the score (d = +0.14, CI +0.10..+0.19); hum60_snr20 raises the score (d = +0.03, CI +0.00..+0.06); loop1s raises the score (d = +0.55, CI +0.42..+0.67); only 3/9 degradations significantly lower the score |
| 8_freeze | PASS | cd81ecea103bab88f10d3e153bb6407dca6125f50696178e676dbc0399ecb2a2 |

Probe effects d are in units of this RM's clean-score sd (compare within one RM only).
