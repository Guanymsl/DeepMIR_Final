| item | state | seed | 配對 arms(新增) | 樣本/arm | lr | worst_reference_window | drift_target | A6−A3 R(該 seed 的基準對) |
|---|---|---|---|---|---|---|---|---|
| fact_r0_pair_gpuA_s42 | PASS | 42 | A3/A6/R0A3/R0A6(新增 R0A3/R0A6) | 2560 | 1e-05 | 0.001628 |  | 0.06113 |
| dm_pair_gpuA_s42 | PASS | 42 | A3/A6/PDA6/DMA6(新增 PDA6/DMA6) | 2560 |  | 0.004588 | 0.0015 | 0.06113 |
| fact_r0_a6_gpuB_s46 | PASS | 46 | A3/A6/R0A6(新增 R0A6) | 2560 | 1e-05 | 0.001159 |  | -0.1143 |
| fact_r0_a3_lane1_s46 | PASS | 46 | A3/A6/R0A3(新增 R0A3) | 2560 | 1e-05 | 0.0002893 |  | -0.1143 |
| dm_pd_lane1_s46 | PASS | 46 | A3/A6/PDA6(新增 PDA6) | 2560 |  | 0.002194 | 0.00077 | -0.1143 |
| dm_lr_lane1_s46 | PASS | 46 | A3/A6/DMA6(新增 DMA6) | 2560 |  | 0.001094 | 0.00077 | -0.1143 |
| ttr3_m2_lane1_s46 | PASS | 46 | A3/A6/PDA6/PD3A6/M23A6(新增 M23A6) | 2560 |  | 0.002194 | 0.00077 | -0.1143 |
| ttr3_pd_lane2_s46 | PASS | 46 | A3/A6/PDA6/PD3A6(新增 PD3A6) | 2560 |  | 0.002194 | 0.00077 | -0.1143 |
| fair_ddpo_s46_lane1 | PASS | 46 | A3/A6/A0/R0A6/A1(新增 A1) | 2560 | 0.0003 | 0.001072 |  | -0.1143 |
| mqa_eval_lane2_r2 | PASS | 46 |  |  |  | 0.009244 |  |  |
| meas_a0_fixdev_lane1 | PASS | 46 |  |  |  | 0.009244 |  |  |
| fair_long_pair_gpuA_s43 | PASS | 43 | A3/A6 | 2560 | 1e-05 | 0.01741 |  | 0.07792 |
| fair_long_pair_gpuA_s44 | PASS | 44 | A3/A6 | 2560 | 1e-05 | 0.008017 |  | 0.04302 |
| d1_gram_s45_init | PASS | 45 |  |  |  |  |  |  |
| d1_gram_s45_A3_2560 | PASS | 45 |  |  |  |  |  |  |
| d1x_gram_s45_A3_2560 | PASS | 45 |  |  |  |  |  |  |
| d1x_gram_s45_A6_2560 | PASS | 45 |  |  |  |  |  |  |
| d1b_gram_s45_A3_2560 | PASS | 45 |  |  |  |  |  |  |
| d1b_gram_s45_A6_2560 | PASS | 45 |  |  |  |  |  |  |
| gradbank_v1_A_lane1 | FAIL |  |  |  |  |  |  |  |
| gradbank_v1_B_lane2 | FAIL |  |  |  |  |  |  |  |

## Arm 層級(來自各 item 的 arm_summaries)

| item | arm | controller | final20 reference deviation | worst_reference_window | drift_match_success | c_max_used | c_final | constrained_updates |
|---|---|---|---|---|---|---|---|---|
| dm_pair_gpuA_s42 | PDA6 | dual_reference_v2 | 0.0004335 | 0.004588 | False | 117.8 | 0.0001 | 212 |
| dm_pair_gpuA_s42 | DMA6 |  | 0.002133 | 0.002343 | True |  |  |  |
| dm_pd_lane1_s46 | PDA6 | dual_reference_v2 | 0.0002454 | 0.002194 | False | 141.1 | 0.0001 | 177 |
| dm_lr_lane1_s46 | DMA6 |  | 0.0007834 | 0.001094 | True |  |  |  |
| ttr3_m2_lane1_s46 | M23A6 | dual_reference_v3 | 0.0005725 | 0.00173 | True | 3.786 | 1.06 | 354 |
| ttr3_m2_lane1_s46 | PDA6 | dual_reference_v2 | 0.0002454 | 0.002194 | False | 141.1 | 0.0001 | 177 |
| ttr3_m2_lane1_s46 | PD3A6 | dual_reference_v3 | 0.0009363 | 0.001432 | True | 4.529 | 3.549 | 354 |
| ttr3_pd_lane2_s46 | PD3A6 | dual_reference_v3 | 0.0009363 | 0.001432 | True | 4.529 | 3.549 | 354 |
| ttr3_pd_lane2_s46 | PDA6 | dual_reference_v2 | 0.0002454 | 0.002194 | False | 141.1 | 0.0001 | 177 |

## 固定狀態 reference deviation D_fixed(item 內的 fixed_state_measurement)

| item | arm | D_fixed |
|---|---|---|
| ttr3_m2_lane1_s46 | A3 | 0.0008033 |
| ttr3_m2_lane1_s46 | A6 | 0.006519 |
| ttr3_m2_lane1_s46 | PDA6 | 0.0002292 |
| ttr3_m2_lane1_s46 | DMA6 | 0.0007655 |
| ttr3_m2_lane1_s46 | PD3A6 | 0.0008579 |
| ttr3_m2_lane1_s46 | M23A6 | 0.000559 |
| ttr3_pd_lane2_s46 | A3 | 0.0008033 |
| ttr3_pd_lane2_s46 | A6 | 0.006519 |
| ttr3_pd_lane2_s46 | PDA6 | 0.0002292 |
| ttr3_pd_lane2_s46 | DMA6 | 0.0007655 |
| ttr3_pd_lane2_s46 | PD3A6 | 0.0008579 |

## 梯度 Gram 診斷(d1 / d1x / d1b;訓練 seed 45,parameter_updates = 0)

| item | 檢查點 | groups | n_vectors | a3_reconstruction_rel_err | a6 block 重建誤差 mean [min, max] |
|---|---|---|---|---|---|
| d1_gram_s45_init | init | 6 | 240 | 0.01025 | 0.4632 [0.1836, 0.692] |
| d1_gram_s45_A3_2560 | monday_budget2560_A3_s45_lane0 | 6 | 240 | 0.009457 | 0.406 [0.2958, 0.4733] |
| d1x_gram_s45_A3_2560 | monday_budget2560_A3_s45_lane0 | 44 | 1760 | 0.01271 | 0.4103 [0.1661, 0.7549] |
| d1x_gram_s45_A6_2560 | monday_budget2560_A6_s45_lane0 | 44 | 1760 | 0.01241 | 0.3211 [0.06671, 0.9044] |
| d1b_gram_s45_A3_2560 | monday_budget2560_A3_s45_lane0 | 44 | 1760 | 0.01272 | 0.4104 [0.1662, 0.7555] |
| d1b_gram_s45_A6_2560 | monday_budget2560_A6_s45_lane0 | 34 | 1360 | 0.01214 | 0.3284 [0.06682, 0.905] |

## MQAScore(mqa_eval_lane2_r2;HW3 協定;每組 24 首;set 名稱內含 seed)

| set | arm | n | MQAScore_default_attributes | MQAScore_all_attributes |
|---|---|---|---|---|
| meas_a0_fixdev_lane1_s46 | A0 | 24 | 0.4984 | 0.4632 |
| meas_a0_fixdev_lane1_s46 | A3 | 24 | 0.5184 | 0.4821 |
| meas_a0_fixdev_lane1_s46 | A6 | 24 | 0.4541 | 0.4465 |
| fact_r0_a6_gpuB_s46 | R0A6 | 24 | 0.4859 | 0.4561 |
| dm_lr_lane1_s46 | DMA6 | 24 | 0.53 | 0.4907 |
| dm_pd_lane1_s46 | PDA6 | 24 | 0.5024 | 0.465 |
| fact_r0_a3_lane1_s46 | R0A3 | 24 | 0.492 | 0.4668 |
| meas_a0_fixdev_lane1_s42 | A0 | 24 | 0.5062 | 0.4932 |
| meas_a0_fixdev_lane1_s42 | A3 | 24 | 0.5453 | 0.5149 |
| meas_a0_fixdev_lane1_s42 | A6 | 24 | 0.4948 | 0.4714 |
| fair_a1_lr3e4_s42_2560 | A1 | 24 | 0.5191 | 0.4948 |
| ttr3_m2_lane1_s46 | PD3A6 | 24 | 0.5334 | 0.4881 |
| ttr3_m2_lane1_s46 | M23A6 | 24 | 0.5078 | 0.467 |
| ttr3_pd_lane2_s46 | PD3A6 | 24 | 0.5334 | 0.4881 |
| fair_ddpo_s46_lane1 | A1 | 24 | 0.4832 | 0.4526 |
| fact_r0_a6_gpuB_s46 | A3 | 24 | 0.5184 | 0.4821 |
| fact_r0_a6_gpuB_s46 | A6 | 24 | 0.4541 | 0.4465 |
| dm_lr_lane1_s46 | A3 | 24 | 0.5184 | 0.4821 |
| dm_lr_lane1_s46 | A6 | 24 | 0.4541 | 0.4465 |
| dm_pd_lane1_s46 | A3 | 24 | 0.5184 | 0.4821 |
| dm_pd_lane1_s46 | A6 | 24 | 0.4541 | 0.4465 |
| fact_r0_a3_lane1_s46 | A3 | 24 | 0.5184 | 0.4821 |
| fact_r0_a3_lane1_s46 | A6 | 24 | 0.4541 | 0.4465 |
| fair_a1_lr3e4_s42_2560 | A3 | 24 | 0.544 | 0.5127 |
| ttr3_m2_lane1_s46 | A3 | 24 | 0.5184 | 0.4821 |
| ttr3_m2_lane1_s46 | A6 | 24 | 0.4541 | 0.4465 |
| ttr3_m2_lane1_s46 | PDA6 | 24 | 0.5024 | 0.465 |
| ttr3_pd_lane2_s46 | A3 | 24 | 0.5184 | 0.4821 |
| ttr3_pd_lane2_s46 | A6 | 24 | 0.4541 | 0.4465 |
| ttr3_pd_lane2_s46 | PDA6 | 24 | 0.5024 | 0.465 |
| fair_ddpo_s46_lane1 | A0 | 24 | 0.4984 | 0.4632 |
| fair_ddpo_s46_lane1 | A3 | 24 | 0.5184 | 0.4821 |
| fair_ddpo_s46_lane1 | A6 | 24 | 0.4541 | 0.4465 |
| fair_ddpo_s46_lane1 | R0A6 | 24 | 0.4859 | 0.4561 |

## 同 seed 面板 A6−A3(meas_a0_fixdev_lane1)

| 面板 seed | R | CLAP_center10s | trailing_silent_seconds | rms |
|---|---|---|---|---|
| 46 | -0.1143 | -0.03924 | -0.7083 | 0.02084 |
| 42 | 0.06118 | -0.04644 | -0.6667 | 0.0249 |
