
### A. RTX 5090(lane 0,主節點)

| # | 狀態 | 項目 | priority | Slurm | 開始(TW) | 結束(TW) | 估計 GPU-min(低–高) | 依據 |
|---|---|---|---|---|---|---|---|---|
| 1 | **執行中(實際)** | `P3E_R0_s44_S4` | 120 | 2079 | 12-22 01:06 (實際) | 12-22 01:40 | 34.0 (33.0–36.0) | measured P3E S4 s42 (33.6-34.8) |
| 2 | Slurm 已排隊(實際) | `P3E_R1_s43_S4` | 120 | 2083 | 12-22 01:40 | 12-22 02:14 | 34.0 (33.0–36.0) | measured P3E S4 s42 (33.6-34.8) |
| 3 | 可啟動,等空位 | `P3E_R1_s44_S4` | 120 |  | 12-22 02:15 | 12-22 02:49 | 34.0 (33.0–36.0) | measured P3E S4 s42 (33.6-34.8) |
| 4 | 可啟動,等空位 | `P3E_R2_s43_S4` | 120 |  | 12-22 02:49 | 12-22 03:23 | 34.0 (33.0–36.0) | measured P3E S4 s42 (33.6-34.8) |
| 5 | 可啟動,等空位 | `P3E_R2_s44_S4` | 120 |  | 12-22 03:24 | 12-22 03:58 | 34.0 (33.0–36.0) | measured P3E S4 s42 (33.6-34.8) |
| 6 | 可啟動,等空位 | `P3E_R3_s42_S4` | 120 |  | 12-22 03:58 | 12-22 04:32 | 34.0 (33.0–36.0) | measured P3E S4 s42 (33.6-34.8) |
| 7 | 可啟動,等空位 | `P3E_R3_s43_S4` | 120 |  | 12-22 04:33 | 12-22 05:07 | 34.0 (33.0–36.0) | measured P3E S4 s42 (33.6-34.8) |
| 8 | 等依賴(條件) / S5 gate | `P3E_R0_s42_S5` | 120 |  | 12-22 05:07 | 12-22 06:15 | 68.0 (60.0–100.0) | 2x measured S4 (100 updates); 1 min if gate closed |
| 9 | 等依賴(條件) / S5 gate | `P3E_R0_s43_S5` | 120 |  | 12-22 06:16 | 12-22 07:24 | 68.0 (60.0–100.0) | 2x measured S4 (100 updates); 1 min if gate closed |
| 10 | 等依賴(條件) / S5 gate | `P3E_R1_s42_S5` | 120 |  | 12-22 07:24 | 12-22 08:32 | 68.0 (60.0–100.0) | 2x measured S4 (100 updates); 1 min if gate closed |
| 11 | 等依賴(條件) / S5 gate | `P3E_R1_s43_S5` | 120 |  | 12-22 08:33 | 12-22 09:41 | 68.0 (60.0–100.0) | 2x measured S4 (100 updates); 1 min if gate closed |
| 12 | 等依賴(條件) / S5 gate | `P3E_R2_s42_S5` | 120 |  | 12-22 09:41 | 12-22 10:49 | 68.0 (60.0–100.0) | 2x measured S4 (100 updates); 1 min if gate closed |
| 13 | 等依賴(條件) / S5 gate | `P3E_R2_s43_S5` | 120 |  | 12-22 10:50 | 12-22 11:58 | 68.0 (60.0–100.0) | 2x measured S4 (100 updates); 1 min if gate closed |
| 14 | 等依賴(條件) / S5 gate | `P3E_R3_s42_S5` | 120 |  | 12-22 11:58 | 12-22 13:06 | 68.0 (60.0–100.0) | 2x measured S4 (100 updates); 1 min if gate closed |
| 15 | 等依賴(條件) / S5 gate | `P3E_R3_s43_S5` | 120 |  | 12-22 13:07 | 12-22 14:15 | 68.0 (60.0–100.0) | 2x measured S4 (100 updates); 1 min if gate closed |
| 16 | 可啟動,等空位 | `P3E_R3_s44_S4` | 120 |  | 12-22 14:15 | 12-22 14:49 | 34.0 (33.0–36.0) | measured P3E S4 s42 (33.6-34.8) |
| 17 | 等依賴(條件) / S5 gate | `P3E_TEST_R0_s42` | 120 |  | 12-22 14:50 | 12-22 15:09 | 19.0 (9.5–30.0) | TEST50 measured 9.4 (one ckpt); final test raw+EMA ~2x |
| 18 | 等依賴(條件) / S5 gate | `P3E_TEST_R0_s43` | 120 |  | 12-22 15:09 | 12-22 15:28 | 19.0 (9.5–30.0) | TEST50 measured 9.4 (one ckpt); final test raw+EMA ~2x |
| 19 | 等依賴(條件) / S5 gate | `P3E_TEST_R1_s42` | 120 |  | 12-22 15:29 | 12-22 15:48 | 19.0 (9.5–30.0) | TEST50 measured 9.4 (one ckpt); final test raw+EMA ~2x |
| 20 | 等依賴(條件) / S5 gate | `P3E_TEST_R1_s43` | 120 |  | 12-22 15:48 | 12-22 16:07 | 19.0 (9.5–30.0) | TEST50 measured 9.4 (one ckpt); final test raw+EMA ~2x |
| 21 | 等依賴(條件) / S5 gate | `P3E_TEST_R2_s42` | 120 |  | 12-22 16:08 | 12-22 16:27 | 19.0 (9.5–30.0) | TEST50 measured 9.4 (one ckpt); final test raw+EMA ~2x |
| 22 | 等依賴(條件) / S5 gate | `P3E_TEST_R2_s43` | 120 |  | 12-22 16:27 | 12-22 16:46 | 19.0 (9.5–30.0) | TEST50 measured 9.4 (one ckpt); final test raw+EMA ~2x |
| 23 | 等依賴(條件) / S5 gate | `P3E_TEST_R3_s42` | 120 |  | 12-22 16:47 | 12-22 17:06 | 19.0 (9.5–30.0) | TEST50 measured 9.4 (one ckpt); final test raw+EMA ~2x |
| 24 | 等依賴(條件) / S5 gate | `P3E_TEST_R3_s43` | 120 |  | 12-22 17:06 | 12-22 17:25 | 19.0 (9.5–30.0) | TEST50 measured 9.4 (one ckpt); final test raw+EMA ~2x |
| 25 | 可啟動,等空位 | `P2_XM_nft_c4428em6_s42` | 150 |  | 12-22 17:26 | 12-22 18:01 | 35.7 (25.5–51.0) | 0.7 x planner estimate 51 (calibration: measured/est 0.53-0.77) |
| 26 | 等依賴(條件) / S5 gate | `P3E_R0_s44_S5` | 120 |  | 12-22 18:02 | 12-22 19:10 | 68.0 (60.0–100.0) | 2x measured S4 (100 updates); 1 min if gate closed |
| 27 | 等依賴(條件) / S5 gate | `P3E_R1_s44_S5` | 120 |  | 12-22 19:10 | 12-22 20:18 | 68.0 (60.0–100.0) | 2x measured S4 (100 updates); 1 min if gate closed |
| 28 | 等依賴(條件) / S5 gate | `P3E_R2_s44_S5` | 120 |  | 12-22 20:19 | 12-22 21:27 | 68.0 (60.0–100.0) | 2x measured S4 (100 updates); 1 min if gate closed |
| 29 | 等依賴(條件) / S5 gate | `P3E_R3_s44_S5` | 120 |  | 12-22 21:27 | 12-22 22:35 | 68.0 (60.0–100.0) | 2x measured S4 (100 updates); 1 min if gate closed |
| 30 | 等依賴(條件) / S5 gate | `P3E_TEST_R0_s44` | 120 |  | 12-22 22:36 | 12-22 22:55 | 19.0 (9.5–30.0) | TEST50 measured 9.4 (one ckpt); final test raw+EMA ~2x |
| 31 | 等依賴(條件) / S5 gate | `P3E_TEST_R1_s44` | 120 |  | 12-22 22:55 | 12-22 23:14 | 19.0 (9.5–30.0) | TEST50 measured 9.4 (one ckpt); final test raw+EMA ~2x |
| 32 | 等依賴(條件) / S5 gate | `P3E_TEST_R2_s44` | 120 |  | 12-22 23:15 | 12-22 23:34 | 19.0 (9.5–30.0) | TEST50 measured 9.4 (one ckpt); final test raw+EMA ~2x |
| 33 | 等依賴(條件) / S5 gate | `P3E_TEST_R3_s44` | 120 |  | 12-22 23:34 | 12-22 23:53 | 19.0 (9.5–30.0) | TEST50 measured 9.4 (one ckpt); final test raw+EMA ~2x |
| 34 | 可啟動,等空位 | `P2_XM_ddpo_b903em6_s42` | 151 |  | 12-22 23:54 | 12-23 00:27 | 33.6 (24.0–48.0) | 0.7 x planner estimate 48 (calibration: measured/est 0.53-0.77) |
| 35 | 可啟動,等空位 | `P2_V1D_smoke` | 152 |  | 12-23 00:28 | 12-23 00:35 | 7.0 (5.0–10.0) | 0.7 x planner estimate 10 (calibration: measured/est 0.53-0.77) |
| 36 | 等依賴(條件) | `P2_V1D_ddpo_formal_s42` | 153 |  | 12-23 00:35 | 12-23 01:14 | 38.5 (27.5–55.0) | 0.7 x planner estimate 55 (calibration: measured/est 0.53-0.77) |
| 37 | 等依賴(條件) | `P2_V1D_ddpo_formal_s43` | 154 |  | 12-23 01:14 | 12-23 01:53 | 38.5 (27.5–55.0) | 0.7 x planner estimate 55 (calibration: measured/est 0.53-0.77) |
| 38 | 等依賴(條件) | `P2_V1D_ddpo_formal_s44` | 155 |  | 12-23 01:53 | 12-23 02:32 | 38.5 (27.5–55.0) | 0.7 x planner estimate 55 (calibration: measured/est 0.53-0.77) |
| 39 | 可啟動,等空位 | `P2X_REG_smoke` | 180 |  | 12-23 02:32 | 12-23 02:50 | 17.5 (12.5–25.0) | 0.7 x planner estimate 25 (calibration: measured/est 0.53-0.77) |
| 40 | 等依賴(條件) | `P2X_REG_ddpo_kl_s42` | 181 |  | 12-23 02:50 | 12-23 03:20 | 29.4 (21.0–42.0) | 0.7 x planner estimate 42 (calibration: measured/est 0.53-0.77) |
| 41 | 等依賴(條件) | `P2X_REG_ddpo_mse_s42` | 182 |  | 12-23 03:20 | 12-23 03:50 | 29.4 (21.0–42.0) | 0.7 x planner estimate 42 (calibration: measured/est 0.53-0.77) |
| 42 | 等依賴(條件) | `P2X_REG_ddpo_wmse_s42` | 183 |  | 12-23 03:50 | 12-23 04:20 | 29.4 (21.0–42.0) | 0.7 x planner estimate 42 (calibration: measured/est 0.53-0.77) |
| 43 | 等依賴(條件) | `P2X_REG_nft_mse_s42` | 184 |  | 12-23 04:20 | 12-23 04:48 | 28.0 (20.0–40.0) | 0.7 x planner estimate 40 (calibration: measured/est 0.53-0.77) |
| 44 | 等依賴(條件) | `P2X_REG_nft_wmse_s42` | 185 |  | 12-23 04:49 | 12-23 05:17 | 28.0 (20.0–40.0) | 0.7 x planner estimate 40 (calibration: measured/est 0.53-0.77) |
| 45 | 等依賴(條件) | `P2X_REG_ckpt_diag` | 186 |  | 12-23 05:17 | 12-23 05:38 | 21.0 (15.0–30.0) | 0.7 x planner estimate 30 (calibration: measured/est 0.53-0.77) |
| 46 | 可啟動,等空位 | `P2X_RUB_smoke_full` | 187 |  | 12-23 05:39 | 12-23 05:56 | 17.5 (12.5–25.0) | 0.7 x planner estimate 25 (calibration: measured/est 0.53-0.77) |
| 47 | 等依賴(條件) | `P2X_RUB_base4030_5090` | 188 |  | 12-23 05:57 | 12-23 06:05 | 8.4 (6.0–12.0) | 0.7 x planner estimate 12 (calibration: measured/est 0.53-0.77) |
| 48 | 等依賴(條件) | `P2X_RUB_full_pilot25_s42` | 189 |  | 12-23 06:05 | 12-23 07:33 | 87.5 (62.5–125.0) | 0.7 x planner estimate 125 (calibration: measured/est 0.53-0.77) |
| 49 | 等依賴(條件) | `P2X_RUB_full_gate` | 190 |  | 12-23 07:33 | 12-23 07:34 | 0.2 (0.1–5.0) | gate/collect ~0.1 |
| 50 | 等依賴(條件) | `P2_XM_nft_c4428em6_s43` | 200 |  | 12-23 07:34 | 12-23 08:10 | 35.7 (25.5–51.0) | 0.7 x planner estimate 51 (calibration: measured/est 0.53-0.77) |
| 51 | 等依賴(條件) | `P2_XM_ddpo_b903em6_s43` | 201 |  | 12-23 08:10 | 12-23 08:44 | 33.6 (24.0–48.0) | 0.7 x planner estimate 48 (calibration: measured/est 0.53-0.77) |
| 52 | 等依賴(條件) | `P2_XM_nft_c4428em6_s44` | 202 |  | 12-23 08:44 | 12-23 09:20 | 35.7 (25.5–51.0) | 0.7 x planner estimate 51 (calibration: measured/est 0.53-0.77) |
| 53 | 等依賴(條件) | `P2_XM_ddpo_b903em6_s44` | 203 |  | 12-23 09:21 | 12-23 09:54 | 33.6 (24.0–48.0) | 0.7 x planner estimate 48 (calibration: measured/est 0.53-0.77) |
| 54 | 等依賴(條件) / 複驗 gate | `P2X_REG_rep_gate_ddpo` | 204 |  | 12-23 09:55 | 12-23 09:55 | 0.2 (0.1–5.0) | gate/collect ~0.1 |
| 55 | 等依賴(條件) / 複驗 gate | `P2X_REG_rep_gate_nft` | 205 |  | 12-23 09:55 | 12-23 09:56 | 0.2 (0.1–5.0) | gate/collect ~0.1 |
| 56 | 等依賴(條件) / 複驗 gate | `P2X_REG_ddpo_mse_s43` | 206 |  | 12-23 09:56 | 12-23 10:26 | 29.4 (21.0–42.0) | 0.7 x planner estimate 42 (calibration: measured/est 0.53-0.77) |
| 57 | 等依賴(條件) / 複驗 gate | `P2X_REG_ddpo_kl_s43` | 207 |  | 12-23 10:26 | 12-23 10:55 | 29.4 (21.0–42.0) | 0.7 x planner estimate 42 (calibration: measured/est 0.53-0.77) |
| 58 | 等依賴(條件) / 複驗 gate | `P2X_REG_ddpo_mse_s44` | 208 |  | 12-23 10:56 | 12-23 11:25 | 29.4 (21.0–42.0) | 0.7 x planner estimate 42 (calibration: measured/est 0.53-0.77) |
| 59 | 等依賴(條件) / 複驗 gate | `P2X_REG_ddpo_kl_s44` | 209 |  | 12-23 11:26 | 12-23 11:55 | 29.4 (21.0–42.0) | 0.7 x planner estimate 42 (calibration: measured/est 0.53-0.77) |
| 60 | 等依賴(條件) / 複驗 gate | `P2X_REG_nft_wmse_s43` | 210 |  | 12-23 11:56 | 12-23 12:24 | 28.0 (20.0–40.0) | 0.7 x planner estimate 40 (calibration: measured/est 0.53-0.77) |
| 61 | 等依賴(條件) / 複驗 gate | `P2X_REG_nft_mse_s43` | 211 |  | 12-23 12:24 | 12-23 12:52 | 28.0 (20.0–40.0) | 0.7 x planner estimate 40 (calibration: measured/est 0.53-0.77) |
| 62 | 等依賴(條件) / 複驗 gate | `P2X_REG_nft_wmse_s44` | 212 |  | 12-23 12:53 | 12-23 13:21 | 28.0 (20.0–40.0) | 0.7 x planner estimate 40 (calibration: measured/est 0.53-0.77) |
| 63 | 等依賴(條件) / 複驗 gate | `P2X_REG_nft_mse_s44` | 213 |  | 12-23 13:21 | 12-23 13:49 | 28.0 (20.0–40.0) | 0.7 x planner estimate 40 (calibration: measured/est 0.53-0.77) |

小計(點估計,含執行中項目全長):36.2 GPU-h;模擬剩餘 36.2 GPU-h;最後一項結束 12-23 13:49(TW)。


### B. RTX 5070 Ti(lane 1,ws2)

| # | 狀態 | 項目 | priority | Slurm | 開始(TW) | 結束(TW) | 估計 GPU-min(低–高) | 依據 |
|---|---|---|---|---|---|---|---|---|
| 1 | **執行中(實際)** | `P2X_AR2_ctl_pi_d12_s42` | 164 | 2077 | 12-22 00:47 (實際) | 12-22 01:26 | 39.5 (39.0–41.0) | measured AR2 5070Ti 39.2-40.2 |
| 2 | Slurm 已排隊(實際) | `P2X_AR2_ctl_dual_d12_s42` | 165 | 2081 | 12-22 01:26 | 12-22 02:06 | 39.5 (39.0–41.0) | measured AR2 5070Ti 39.2-40.2 |
| 3 | 可啟動,等空位 | `P3E_CK_R0_s43_S4` | 85 |  | 12-22 02:06 | 12-22 02:11 | 4.6 (4.5–8.0) | measured CK S4 s42 4.5-4.6 |
| 4 | 等依賴(條件) | `P3E_CK_R0_s44_S4` | 85 |  | 12-22 02:11 | 12-22 02:16 | 4.6 (4.5–8.0) | measured CK S4 s42 4.5-4.6 |
| 5 | 等依賴(條件) | `P3E_CK_R1_s43_S4` | 85 |  | 12-22 02:16 | 12-22 02:21 | 4.6 (4.5–8.0) | measured CK S4 s42 4.5-4.6 |
| 6 | 可啟動,等空位 | `P2X_AR2_ctl_prop_d12_s42` | 166 |  | 12-22 02:21 | 12-22 03:01 | 39.5 (39.0–41.0) | measured AR2 5070Ti 39.2-40.2 |
| 7 | 等依賴(條件) | `P3E_CK_R1_s44_S4` | 85 |  | 12-22 03:01 | 12-22 03:06 | 4.6 (4.5–8.0) | measured CK S4 s42 4.5-4.6 |
| 8 | 可啟動,等空位 | `P2X_RUB_smoke_ws2` | 192 |  | 12-22 03:06 | 12-22 03:17 | 10.5 (7.5–15.0) | 0.7 x planner estimate 15 (calibration: measured/est 0.53-0.77) |
| 9 | 等依賴(條件) | `P2X_RUB_base4030_ws2` | 193 |  | 12-22 03:17 | 12-22 03:26 | 8.4 (6.0–12.0) | 0.7 x planner estimate 12 (calibration: measured/est 0.53-0.77) |
| 10 | 等依賴(條件) | `P3E_CK_R2_s43_S4` | 85 |  | 12-22 03:26 | 12-22 03:31 | 4.6 (4.5–8.0) | measured CK S4 s42 4.5-4.6 |
| 11 | 等依賴(條件) | `P2X_RUB_r32a64g_s42` | 194 |  | 12-22 03:31 | 12-22 04:10 | 38.5 (27.5–55.0) | 0.7 x planner estimate 55 (calibration: measured/est 0.53-0.77) |
| 12 | 等依賴(條件) | `P3E_CK_R2_s44_S4` | 85 |  | 12-22 04:10 | 12-22 04:15 | 4.6 (4.5–8.0) | measured CK S4 s42 4.5-4.6 |
| 13 | 等依賴(條件) | `P2X_RUB_k40s3_s42` | 195 |  | 12-22 04:16 | 12-22 04:51 | 35.0 (25.0–50.0) | 0.7 x planner estimate 50 (calibration: measured/est 0.53-0.77) |
| 14 | 等依賴(條件) | `P3E_CK_R3_s42_S4` | 85 |  | 12-22 04:51 | 12-22 04:56 | 4.6 (4.5–8.0) | measured CK S4 s42 4.5-4.6 |
| 15 | 等依賴(條件) / S5 gate | `P3E_GATE_S5_s42` | 85 |  | 12-22 04:56 | 12-22 04:56 | 0.2 (0.1–3.0) | measured gates ~0.1 |
| 16 | 等依賴(條件) | `P2X_RUB_ema09_s42` | 196 |  | 12-22 04:57 | 12-22 05:39 | 42.0 (30.0–60.0) | 0.7 x planner estimate 60 (calibration: measured/est 0.53-0.77) |
| 17 | 等依賴(條件) | `P3E_CK_R3_s43_S4` | 85 |  | 12-22 05:39 | 12-22 05:44 | 4.6 (4.5–8.0) | measured CK S4 s42 4.5-4.6 |
| 18 | 等依賴(條件) / S5 gate | `P3E_GATE_S5_s43` | 85 |  | 12-22 05:44 | 12-22 05:45 | 0.2 (0.1–3.0) | measured gates ~0.1 |
| 19 | 等依賴(條件) / 複驗 gate | `P2X_AR2_rep_gate_pirl` | 214 |  | 12-22 05:45 | 12-22 05:45 | 0.2 (0.1–5.0) | gate/collect ~0.1 |
| 20 | 等依賴(條件) / 複驗 gate | `P2X_AR2_rep_gate_piemadb` | 215 |  | 12-22 05:46 | 12-22 05:46 | 0.2 (0.1–5.0) | gate/collect ~0.1 |
| 21 | 等依賴(條件) / 複驗 gate | `P2X_AR2_pirl_d12_s43` | 216 |  | 12-22 05:47 | 12-22 06:26 | 39.5 (39.0–41.0) | measured AR2 5070Ti 39.2-40.2 |
| 22 | 等依賴(條件) / S5 gate | `P3E_CK_R0_s42_S5` | 85 |  | 12-22 06:27 | 12-22 06:36 | 9.0 (6.0–28.0) | ~2x CK S4 |
| 23 | 等依賴(條件) / 複驗 gate | `P2X_AR2_pirl_d12_s44` | 217 |  | 12-22 06:36 | 12-22 07:16 | 39.5 (39.0–41.0) | measured AR2 5070Ti 39.2-40.2 |
| 24 | 等依賴(條件) / 複驗 gate | `P2X_AR2_piemadb_d12_s43` | 218 |  | 12-22 07:16 | 12-22 07:56 | 39.5 (39.0–41.0) | measured AR2 5070Ti 39.2-40.2 |
| 25 | 等依賴(條件) / S5 gate | `P3E_CK_R0_s43_S5` | 85 |  | 12-22 07:56 | 12-22 08:05 | 9.0 (6.0–28.0) | ~2x CK S4 |
| 26 | 等依賴(條件) / 複驗 gate | `P2X_AR2_piemadb_d12_s44` | 219 |  | 12-22 08:06 | 12-22 08:45 | 39.5 (39.0–41.0) | measured AR2 5070Ti 39.2-40.2 |
| 27 | 等依賴(條件) / S5 gate | `P3E_CK_R1_s42_S5` | 85 |  | 12-22 08:46 | 12-22 08:55 | 9.0 (6.0–28.0) | ~2x CK S4 |
| 28 | 可啟動,等空位 | `P2_RSF_base_s43` | 220 |  | 12-22 08:55 | 12-22 09:22 | 26.6 (26.0–28.0) | measured RSF s42 26.3-26.9 |
| 29 | 等依賴(條件) | `P2X_RUB_r32a64g_s43` | 221 |  | 12-22 09:22 | 12-22 10:01 | 38.5 (27.5–55.0) | 0.7 x planner estimate 55 (calibration: measured/est 0.53-0.77) |
| 30 | 等依賴(條件) / S5 gate | `P3E_CK_R1_s43_S5` | 85 |  | 12-22 10:01 | 12-22 10:10 | 9.0 (6.0–28.0) | ~2x CK S4 |
| 31 | 等依賴(條件) | `P2X_RUB_k40s3_s43` | 222 |  | 12-22 10:11 | 12-22 10:46 | 35.0 (25.0–50.0) | 0.7 x planner estimate 50 (calibration: measured/est 0.53-0.77) |
| 32 | 等依賴(條件) | `P2X_RUB_ema09_s43` | 223 |  | 12-22 10:46 | 12-22 11:28 | 42.0 (30.0–60.0) | 0.7 x planner estimate 60 (calibration: measured/est 0.53-0.77) |
| 33 | 等依賴(條件) / S5 gate | `P3E_CK_R2_s42_S5` | 85 |  | 12-22 11:29 | 12-22 11:38 | 9.0 (6.0–28.0) | ~2x CK S4 |
| 34 | 可啟動,等空位 | `P2_RSF_pooled_s43` | 224 |  | 12-22 11:38 | 12-22 12:05 | 26.6 (26.0–28.0) | measured RSF s42 26.3-26.9 |
| 35 | 等依賴(條件) / S5 gate | `P3E_CK_R2_s43_S5` | 85 |  | 12-22 12:05 | 12-22 12:14 | 9.0 (6.0–28.0) | ~2x CK S4 |
| 36 | 可啟動,等空位 | `P2_RSF_lr3e4_s43` | 225 |  | 12-22 12:15 | 12-22 12:41 | 26.6 (26.0–28.0) | measured RSF s42 26.3-26.9 |
| 37 | 可啟動,等空位 | `P2_RSF_cref1e3_s43` | 226 |  | 12-22 12:42 | 12-22 13:08 | 26.6 (26.0–28.0) | measured RSF s42 26.3-26.9 |
| 38 | 等依賴(條件) / S5 gate | `P3E_CK_R3_s42_S5` | 85 |  | 12-22 13:09 | 12-22 13:18 | 9.0 (6.0–28.0) | ~2x CK S4 |
| 39 | 等依賴(條件) / S5 gate | `P3E_MATCHED` | 85 |  | 12-22 13:18 | 12-22 13:23 | 5.0 (2.0–15.0) | CPU analysis; est 15 |
| 40 | 可啟動,等空位 | `P2_RSF_ts39_s43` | 227 |  | 12-22 13:24 | 12-22 14:39 | 75.5 (74.0–80.0) | measured ts39 s42 75.5 |
| 41 | 等依賴(條件) / S5 gate | `P3E_CK_R3_s43_S5` | 85 |  | 12-22 14:40 | 12-22 14:49 | 9.0 (6.0–28.0) | ~2x CK S4 |
| 42 | 可啟動,等空位 | `P2_RSF_p8bstd_s43` | 228 |  | 12-22 14:49 | 12-22 17:30 | 161.0 (158.0–170.0) | measured p8bstd s42 160.8 |
| 43 | 等依賴(條件) | `P3E_CK_R3_s44_S4` | 85 |  | 12-22 17:31 | 12-22 17:36 | 4.6 (4.5–8.0) | measured CK S4 s42 4.5-4.6 |
| 44 | 等依賴(條件) / S5 gate | `P3E_GATE_S5_s44` | 85 |  | 12-22 17:36 | 12-22 17:36 | 0.2 (0.1–3.0) | measured gates ~0.1 |
| 45 | 等依賴(條件) / S5 gate | `P3E_TEST_STATS_s42` | 85 |  | 12-22 17:37 | 12-22 17:38 | 1.0 (0.9–3.0) | measured 0.9-1.0 |
| 46 | 等依賴(條件) / S5 gate | `P3E_TEST_STATS_s43` | 85 |  | 12-22 17:38 | 12-22 17:39 | 1.0 (0.9–3.0) | measured 0.9-1.0 |
| 47 | 可啟動,等空位 | `P2_RSF_base_s44` | 229 |  | 12-22 17:40 | 12-22 18:06 | 26.6 (26.0–28.0) | measured RSF s42 26.3-26.9 |
| 48 | 等依賴(條件) | `P2X_RUB_r32a64g_s44` | 230 |  | 12-22 18:07 | 12-22 18:45 | 38.5 (27.5–55.0) | 0.7 x planner estimate 55 (calibration: measured/est 0.53-0.77) |
| 49 | 等依賴(條件) | `P2X_RUB_k40s3_s44` | 231 |  | 12-22 18:46 | 12-22 19:21 | 35.0 (25.0–50.0) | 0.7 x planner estimate 50 (calibration: measured/est 0.53-0.77) |
| 50 | 等依賴(條件) / S5 gate | `P3E_CK_R0_s44_S5` | 85 |  | 12-22 19:21 | 12-22 19:30 | 9.0 (6.0–28.0) | ~2x CK S4 |
| 51 | 等依賴(條件) | `P2X_RUB_ema09_s44` | 232 |  | 12-22 19:31 | 12-22 20:13 | 42.0 (30.0–60.0) | 0.7 x planner estimate 60 (calibration: measured/est 0.53-0.77) |
| 52 | 可啟動,等空位 | `P2_RSF_pooled_s44` | 233 |  | 12-22 20:13 | 12-22 20:40 | 26.6 (26.0–28.0) | measured RSF s42 26.3-26.9 |
| 53 | 等依賴(條件) / S5 gate | `P3E_CK_R1_s44_S5` | 85 |  | 12-22 20:40 | 12-22 20:49 | 9.0 (6.0–28.0) | ~2x CK S4 |
| 54 | 可啟動,等空位 | `P2_RSF_lr3e4_s44` | 234 |  | 12-22 20:50 | 12-22 21:17 | 26.6 (26.0–28.0) | measured RSF s42 26.3-26.9 |
| 55 | 可啟動,等空位 | `P2_RSF_cref1e3_s44` | 235 |  | 12-22 21:17 | 12-22 21:44 | 26.6 (26.0–28.0) | measured RSF s42 26.3-26.9 |
| 56 | 等依賴(條件) / S5 gate | `P3E_CK_R2_s44_S5` | 85 |  | 12-22 21:44 | 12-22 21:53 | 9.0 (6.0–28.0) | ~2x CK S4 |
| 57 | 可啟動,等空位 | `P2_RSF_ts39_s44` | 236 |  | 12-22 21:54 | 12-22 23:09 | 75.5 (74.0–80.0) | measured ts39 s42 75.5 |
| 58 | 等依賴(條件) / S5 gate | `P3E_CK_R3_s44_S5` | 85 |  | 12-22 23:10 | 12-22 23:19 | 9.0 (6.0–28.0) | ~2x CK S4 |
| 59 | 可啟動,等空位 | `P2_RSF_p8bstd_s44` | 237 |  | 12-22 23:19 | 12-23 02:00 | 161.0 (158.0–170.0) | measured p8bstd s42 160.8 |
| 60 | 等依賴(條件) / S5 gate | `P3E_TEST_STATS_s44` | 85 |  | 12-23 02:01 | 12-23 02:02 | 1.0 (0.9–3.0) | measured 0.9-1.0 |
| 61 | 可啟動,等空位 | `P2_RSL_lr3e4_c1_s42` | 238 |  | 12-23 02:02 | 12-23 02:29 | 26.6 (26.0–50.0) | = RSF 125-update 5070Ti family (measured 26.6); est 50 |
| 62 | 可啟動,等空位 | `P2_RSL_lr3e4_c1e2_s42` | 239 |  | 12-23 02:29 | 12-23 02:56 | 26.6 (26.0–50.0) | = RSF 125-update 5070Ti family (measured 26.6); est 50 |
| 63 | 可啟動,等空位 | `P2_RSL_lr2e4_s42` | 240 |  | 12-23 02:56 | 12-23 03:23 | 26.6 (26.0–50.0) | = RSF 125-update 5070Ti family (measured 26.6); est 50 |
| 64 | 等依賴(條件) | `P2_RSL_lr3e4_c1_s43` | 241 |  | 12-23 03:23 | 12-23 03:50 | 26.6 (26.0–50.0) | = RSF 125-update 5070Ti family (measured 26.6); est 50 |
| 65 | 等依賴(條件) | `P2_RSL_lr3e4_c1e2_s43` | 242 |  | 12-23 03:51 | 12-23 04:17 | 26.6 (26.0–50.0) | = RSF 125-update 5070Ti family (measured 26.6); est 50 |
| 66 | 等依賴(條件) | `P2_RSL_lr2e4_s43` | 243 |  | 12-23 04:18 | 12-23 04:44 | 26.6 (26.0–50.0) | = RSF 125-update 5070Ti family (measured 26.6); est 50 |
| 67 | 等依賴(條件) | `P2_RSL_lr3e4_c1_s44` | 244 |  | 12-23 04:45 | 12-23 05:11 | 26.6 (26.0–50.0) | = RSF 125-update 5070Ti family (measured 26.6); est 50 |
| 68 | 等依賴(條件) | `P2_RSL_lr3e4_c1e2_s44` | 245 |  | 12-23 05:12 | 12-23 05:38 | 26.6 (26.0–50.0) | = RSF 125-update 5070Ti family (measured 26.6); est 50 |
| 69 | 等依賴(條件) | `P2_RSL_lr2e4_s44` | 246 |  | 12-23 05:39 | 12-23 06:06 | 26.6 (26.0–50.0) | = RSF 125-update 5070Ti family (measured 26.6); est 50 |

小計(點估計,含執行中項目全長):28.8 GPU-h;模擬剩餘 28.4 GPU-h;最後一項結束 12-23 06:06(TW)。
