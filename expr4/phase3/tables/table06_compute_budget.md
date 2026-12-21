# Table 06: compute budget (measured wall time, GPU memory)

- Timing categories are disjoint (no double counting):
- training_wall_hours = Σ over updates of rollout generation + NFT backward / optimizer / EMA (training_log.csv seconds_rollout + seconds_update);
- reward_inference_hours = Σ over updates of reward scoring of the 16 training rollouts (seconds_reward; for the shared row: the calibration item). Per update, training + reward = the logged `seconds`;
- evaluation_wall_hours = in-stage time outside the updates (in-chain validation of Base / EMA / raw, model load, checkpoint saves: Σ stage-item elapsed − Σ update seconds) + the arm's test item (3 records × 100 clips) + its lane-1 RAWEMA items (RTX 5070 Ti). Components are in the CSV.
- peak_vram_gib = max torch.cuda.max_memory_allocated of the training process over the 50 updates (GiB); peak_gpu_used_gib = item-level peak GPU memory (max of the torch peak and the device-level used memory, STATUS peak_vram_gb) over the stage items, incl. the reward-model subprocesses.
- Failed attempts are listed in failure_reason; their time is included only in the shared rows where they occurred.

| arm | seed | items | status | optimizer_updates | rollouts | sample_timestep_terms | training h | reward inference h | evaluation h | peak VRAM GiB (torch) | peak GPU used GiB (device) | gpu_model | failure_reason |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B0 | NA | P3_TEST_B0 | existing Base (not trained) | 0 | 0 | 0 | NA | NA | 0.06 | NA | 14.01 | RTX 5090 | none |
| B1 | 42 | P3_TEST_B123 (shared row) | existing weights reused (trained in Phase 1/2) | 200 | 800 | 3200 | NA | NA | NA | NA | NA | RTX 5070 Ti (original training); test on RTX 5090 | none |
| B2 | 42 | P3_TEST_B123 (shared row) | existing weights reused (trained in Phase 1/2) | 200 | 800 | 3200 | NA | NA | NA | NA | NA | RTX 5070 Ti (original training); test on RTX 5090 | none |
| B3 | 42 | P3_TEST_B123 (shared row) | existing weights reused (trained in Phase 1/2) | 200 | 800 | 3200 | NA | NA | NA | NA | NA | RTX 5090 (original training); test on RTX 5090 | none |
| R0 | 42 | P3_R0_S1, P3_R0_S2, P3_R0_S3 | complete (50/50 updates) | 50 | 800 | 3200 | 0.48 | 0.01 | 0.62 | 7.44 | 14.17 | RTX 5090 (train, in-chain val, test) + RTX 5070 Ti (RAWEMA) | none |
| R0 | 43 | P3X_R0_s43_S1, P3X_R0_s43_S2, P3X_R0_s43_S3 | complete (50/50 updates) | 50 | 800 | 3200 | 0.49 | 0.01 | 0.58 | 7.44 | 12.90 | RTX 5090 (train, in-chain val, test) + RTX 5070 Ti (RAWEMA) | none |
| R0 | 44 | P3X_R0_s44_S1, P3X_R0_s44_S2, P3X_R0_s44_S3 | complete (50/50 updates) | 50 | 800 | 3200 | 0.47 | 0.01 | 0.58 | 7.44 | 12.90 | RTX 5090 (train, in-chain val, test) + RTX 5070 Ti (RAWEMA) | none |
| R1 | 42 | P3_R1_S1, P3_R1_S2, P3_R1_S3 | complete (50/50 updates) | 50 | 800 | 3200 | 0.47 | 0.01 | 0.62 | 7.44 | 14.35 | RTX 5090 (train, in-chain val, test) + RTX 5070 Ti (RAWEMA) | none |
| R1 | 43 | P3X_R1_s43_S1, P3X_R1_s43_S2, P3X_R1_s43_S3 | complete (50/50 updates) | 50 | 800 | 3200 | 0.49 | 0.01 | 0.59 | 7.44 | 14.30 | RTX 5090 (train, in-chain val, test) + RTX 5070 Ti (RAWEMA) | none |
| R1 | 44 | P3X_R1_s44_S1, P3X_R1_s44_S2, P3X_R1_s44_S3 | complete (50/50 updates) | 50 | 800 | 3200 | 0.47 | 0.01 | 0.58 | 7.44 | 14.38 | RTX 5090 (train, in-chain val, test) + RTX 5070 Ti (RAWEMA) | none |
| R2 | 42 | P3_R2_S1, P3_R2_S2, P3_R2_S3 | complete (50/50 updates) | 50 | 800 | 3200 | 0.48 | 0.01 | 0.63 | 7.44 | 14.15 | RTX 5090 (train, in-chain val, test) + RTX 5070 Ti (RAWEMA) | none |
| R2 | 43 | P3X_R2_s43_S1, P3X_R2_s43_S2, P3X_R2_s43_S3 | complete (50/50 updates) | 50 | 800 | 3200 | 0.48 | 0.01 | 0.58 | 7.44 | 14.31 | RTX 5090 (train, in-chain val, test) + RTX 5070 Ti (RAWEMA) | none |
| R2 | 44 | P3X_R2_s44_S1, P3X_R2_s44_S2, P3X_R2_s44_S3 | complete (50/50 updates) | 50 | 800 | 3200 | 0.48 | 0.01 | 0.58 | 7.44 | 12.90 | RTX 5090 (train, in-chain val, test) + RTX 5070 Ti (RAWEMA) | none |
| shared | NA | P3_CAL | PASS | NA | NA | NA | NA | 0.10 | NA | NA | 4.80 | RTX 5070 Ti | P3_CAL attempt FAIL (343 s): FileNotFoundError: EXPR4_AUDIOBOX_PYLIB must hold audiobox_aesthetics/ and vendor_rm/audiobox_features.py |
| shared | NA | P3_VALREF | PASS | NA | NA | NA | NA | NA | 0.01 | NA | 0.75 | RTX 5070 Ti | P3_VALREF attempt FAIL (8 s): EvalError: extractor 'clap' failed in <LAB_SHARE>/robust_rm_m3/venv/bin/python (exit 1) |
| shared | NA | P3_TEST_B123 | PASS | NA | NA | NA | NA | NA | 0.16 | NA | 12.52 | RTX 5090 | none |
| shared | NA | P3_TEST_STATS | PASS | NA | NA | NA | NA | NA | 0.02 | NA | 0.00 | RTX 5070 Ti | none |
| shared | NA | P3X_TEST_STATS_s43 | PASS | NA | NA | NA | NA | NA | 0.01 | NA | 0.00 | RTX 5070 Ti | none |
| shared | NA | P3X_TEST_STATS_s44 | PASS | NA | NA | NA | NA | NA | 0.01 | NA | 0.00 | RTX 5070 Ti | none |
| TOTAL | NA | NA | Phase 3 R0/R1/R2 x 3 seeds + shared items | 450 | 7200 | 28800 | 4.31 | 0.19 | 5.62 | 7.44 | NA | RTX 5090 (lane 0) + RTX 5070 Ti (lane 1) | NA |
