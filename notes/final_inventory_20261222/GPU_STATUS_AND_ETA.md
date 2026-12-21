# GPU_STATUS_AND_ETA — 實驗室即時狀態與完成時間估計

**結論(一句話)：** 兩張 GPU 都在依預註冊排程自動執行，沒有失敗中的工作、沒有需要立即人工處理的阻塞。
- 所有已部署、可執行的 GPU 工作，點估計 **12/23 13:49(台灣)** 全部完成：5090 是最後一張。
- 合理範圍 12/23 06:06 – 12/24 05:03。
- 若所有條件式 gate 都關閉，最早 12/23 01:44 完成。
- 剩餘約 **65 GPU-h**(範圍 54–92):5090 約 36 h、5070 Ti 約 28 h。

快照時間：controller `state.json` 2026-12-21T17:07:01Z = **12/22 01:07(台灣)**;squeue / 執行 log 讀取於 01:07–01:08(台灣)。
全部時間為台灣時間(UTC+8)。表中標「(實際)」的是紀錄值，其餘都是估算。

## 0. 資料來源與方法

| 來源 | 內容 | 性質 |
|---|---|---|
| `squeue`、`scontrol show node -d` | 目前 Slurm 工作與 GPU 佔用 | 實際 |
| controller `after10/plan.json`(551 項)、`state.json`(`jobs`、`gates`) | 每項的 lane、priority、依賴、時限、紀錄狀態、等待理由 | 實際 |
| `ext/<ID>/STATUS.json`、`run_ext.log` | 開始時間、目前 round | 實際 |
| `data/scripts/sim_eta.py` | 依 controller 規則(每 lane 1 執行 + 1 排隊、priority 升冪、同 priority 依 plan 順序、`after` 需 PASS、`after_ended` 需結束)做事件模擬 | 估算 |
| 單項時長 | 同類已完成項目的實測時長(STATUS started→updated)優先；沒有實測時用 0.7 × 規劃估計(`minutes_estimate`)。實測/規劃比例為 0.53–0.77,低–高範圍取 0.5×–1.0× | 估算 |

注意事項：
- 模擬沒有計入 controller 每 10 分鐘一次 tick 的延遲。當下一項不在 Slurm 排隊中時，實際開始最多晚約 10 分鐘。
- 失敗重試、其他使用者佔卡也都沒有計入。叢集 FIFO、無 preemption。目前沒有外部使用者排隊。
- Slurm accounting 已停用，沒有 sacct。已結束工作的成敗以 STATUS.json 與 state.json 為準。

## 1. 叢集與 controller 現況(實際)

| 項目 | 狀態 |
|---|---|
| RTX 5090(lane 0) | MIXED,GresUsed gpu:1;執行 `P3E_R0_s44_S4`(Slurm 2079),排隊 `P3E_R1_s43_S4`(2083) |
| RTX 5070 Ti(lane 1,ws2) | MIXED,GresUsed gpu:1;執行 `P2X_AR2_ctl_pi_d12_s42`(2077),排隊 `P2X_AR2_ctl_dual_d12_s42`(2081) |
| 第三張卡(5070 Ti,ws3) | **IDLE,沒有被 Expr4 使用**。controller 只用 lane 0/1(`gates.py`:「lane 2 is never used」)。依規定不改排程，只記錄可用 |
| controller | cron 每 10 分鐘(`7,17,…,57`);`state.json` 17:07:01Z 更新;`stopped=false`;active 4;紀錄 PASS 348 / FAIL 26 / REVIEW 4 / ATTEMPT 4;未啟動 169 |
| 報告管線 | cron `1,11,…,51` → `expr4_report_auto/driver.sh`;最新建置 job 2082(16:51Z)success,114 arms,GQ 計數 FAIL 50 / NONINF 8 / PASS 4 |
| 阻塞監控 | `phase3_monitor/BLOCKED_REPORT.md` 每 20 分鐘,16:45Z 判 OK |
| 已耗 GPU 時間(Expr4 類，STATUS 起訖加總，下界) | 5090 88.1 h(190 項)、5070 Ti 29.8 h(104 項)。其中 Phase 3/P3E:5090 12.9 h、5070 Ti 2.9 h |

**筆電關機後的持續性：** 研究完全由叢集上的 cron controller、Slurm 和報告管線推進，不依賴本機或任何 Claude session。
- 新結果會自動進 `expr4_report_auto/out/LATEST`。
- 本次盤點沒有改動任何排程或 controller 檔案。

## 2. 目前執行中的實驗與完成百分比

| GPU | 項目 | Slurm | 開始(實際) | 進度(實際，執行 log) | 完成 %(估) | 預計結束(估) |
|---|---|---|---|---|---|---|
| 5090 | `P3E_R0_s44_S4`(R0 = M3-only,s44,updates 51–100) | 2079 | 12/22 01:06 | round 51/100(17:07:31Z) | ≈ 2 % | 01:40 |
| 5070 Ti | `P2X_AR2_ctl_pi_d12_s42`(AR2 同卡對照，舊 PI 控制器) | 2077 | 12/22 00:47 | round 116/200(17:07:38Z) | ≈ 55 %(訓練部分 58 %) | 01:26 |

## 3. 各 GPU 的完整佇列(執行順序 = 模擬順序)

狀態欄說明：
- 「Slurm 已排隊」:已送進 Slurm。
- 「可啟動，等空位」:依賴已滿足，只差 queue depth。
- 「等依賴(條件)」:已部署，但還要等前置項目結束；其中標 gate 的會被 gate 決定是否實際訓練。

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


## 4. 已部署但尚未符合啟動條件的實驗(條件式)

| 條件 | 受影響項目 | 若條件不成立 |
|---|---|---|
| P3E S4→S5 gate(`P3E_GATE_S5_s42/43/44`,lane 1):R0–R2 任一 raw drift 75→100 增加 ≥10 % 或 raw val M3(100) > M3(50)(P3E_PREREG §5) | 12 個 `P3E_*_S5`(各約 68 分)+ 12 個 `CK_*_S5` | S5 以 `skipped_by_gate` PASS(約 1 分)、test 改用 u100;prereg 自己寫明此 gate「幾乎必然打開」 |
| P3E test 要等各 seed 的 S5 結束 | 12 個 `P3E_TEST_*` + 3 個 `TEST_STATS` + `P3E_MATCHED` | 不會卡住(closed gate 也 PASS) |
| REG 複驗 gate(`P2X_REG_rep_gate_ddpo/nft`,lane 0) | 8 個 REG s43/s44 | gate NOT_QUALIFIED → 8 項永不啟動(約 −3.9 GPU-h) |
| AR2 複驗 gate(`P2X_AR2_rep_gate_pirl/piemadb`,lane 1) | 4 個 AR2 s43/s44 | 同上(約 −2.6 GPU-h) |
| Rubric full pilot gate(`P2X_RUB_full_gate`) | 不放行下游；本 plan 中無後續訓練項目 | — |
| 各 smoke(`P2_V1D_smoke`、`P2X_REG_smoke`、`P2X_RUB_smoke_full`、`P2X_RUB_smoke_ws2`) | v1 DDPO 3 seeds、REG 5 臂、Rubric full/port 各臂 | smoke FAIL → 下游停止，需要審查過的 `_r2` |
| s42 PASS 才跑 s43/s44(XM、V1D、RUB port) | 對應的 s43/s44 | s42 FAIL → 停止 |

## 5. 全部完成時間(估算)

| 情境 | 5090 最後結束 | 5070 Ti 最後結束 | 全部結束 | 剩餘 GPU-h(5090 / 5070 Ti) |
|---|---|---|---|---|
| 點估計(gate 全開) | 12/23 13:49 | 12/23 06:06 | **12/23 13:49** | 36.2 / 28.4 = 64.6 |
| 樂觀(時長取低) | 12/23 06:06 | 12/23 03:18 | 12/23 06:06 | 28.5 / 25.6 = 54.1 |
| 保守(時長取高 = 規劃估計) | 12/24 05:03 | 12/23 17:54 | 12/24 05:03 | 51.4 / 40.2 = 91.6 |
| 條件 gate 全關(S5、REG、AR2 複驗不放行) | 12/22 20:32 | 12/23 01:44 | 12/23 01:44 | 19.0 / 24.1 = 43.1 |

里程碑(點估計；括號內為樂觀–保守):
- P3E S5 gate:s42 約 04:56、s43 約 05:45、s44 約 17:36。s44 晚，是因為 `P3E_R3_s44_S4` 在 plan 順序中排在 s42/s43 的 S5 之後。
- P3E S4 全部完成：12/22 14:49(13:37–19:21)。
- P3E S5 完成:s42 13:06、s43 14:15、s44 22:35(12/22 19:50 – 12/23 03:35)。
- P3E test100 + 統計完成:s42/s43 12/22 17:39(15:49 – 12/23 10:16);s44 12/23 02:02(12/22 20:41 – 12/23 10:20)。

需要注意的排程：
- 5070 Ti 有兩個 `P2_RSF_p8bstd` 各約 161 分，以及兩個 `ts39` 各約 75 分，排在 priority 228/237/227/236。
- RSL(26l)9 項排在最後，約 12/23 02:00–06:06。

## 6. 不會自動啟動的項目(41 項，實際)

分類：
1. **預註冊科學停止**(gate 判 NOT_QUALIFIED,有 `D100_GATE.json`,不是當機):
   - Q4 600 輪 8 項 + s45 6 項：低/高 LR 的 long-entry gate NOT_QUALIFIED。
   - matched-LR s43/s44 6 項：DDPO 1e-4、DDPO 4e-5、NFT 6e-4 strong 的複驗 gate NOT_QUALIFIED。
2. **舊研究線(TNFT / study10s)的 held、待審查 launcher 項目**:`fair_*`、`replicate_*`、`norm_*`、`lambda05_s58`、`weighted_projection`、`local_only`、`phase4`、`r2_low_lr_pair`、`d1_gram_*`。都需要使用者決定才會啟動，本次不建議重啟。
3. **study10s 停止的臂**:A3 u160 DEGENERATE → `t22_formal_a3`、panel/eval 停止;`t22bon_score_a1_u640`(生成 FAIL、不重試)。
4. 「not needed」的重試項目(原項已 PASS)。

| 項目 | lane | priority | controller 理由(state.json gates) |
|---|---|---|---|
| `d1_gram_s45_A6_2560` | 2 | 6 | Held: phase 20: lane-2 diagnostic released only by the GPU-minute uncap; deferred behind the user's Track A priority list; releasable by the user |
| `P2_LR_ddpo_lr1e4_s43` | 0 | 126 | e4x_P2_LR_ddpo_lr1e4_s43 stopped: dependency e4x_P2_LR_rep_gate_ddpo_lr1e4 has no accepted PASS (a reviewed retry e4x_P2_LR_rep_gate_ddpo_lr1e4_rN is  |
| `P2_LR_ddpo_lr1e4_s44` | 0 | 127 | e4x_P2_LR_ddpo_lr1e4_s44 stopped: dependency e4x_P2_LR_rep_gate_ddpo_lr1e4 has no accepted PASS (a reviewed retry e4x_P2_LR_rep_gate_ddpo_lr1e4_rN is  |
| `P2_LR_ddpo_lr4e5_s43` | 0 | 132 | e4x_P2_LR_ddpo_lr4e5_s43 stopped: dependency e4x_P2_LR_rep_gate_ddpo_lr4e5 has no accepted PASS (a reviewed retry e4x_P2_LR_rep_gate_ddpo_lr4e5_rN is  |
| `P2_LR_ddpo_lr4e5_s44` | 0 | 133 | e4x_P2_LR_ddpo_lr4e5_s44 stopped: dependency e4x_P2_LR_rep_gate_ddpo_lr4e5 has no accepted PASS (a reviewed retry e4x_P2_LR_rep_gate_ddpo_lr4e5_rN is  |
| `P2_LR_nft_lr6e4_strong_s43` | 0 | 130 | e4x_P2_LR_nft_lr6e4_strong_s43 stopped: dependency e4x_P2_LR_rep_gate_nft_lr6e4_strong has no accepted PASS (a reviewed retry e4x_P2_LR_rep_gate_nft_l |
| `P2_LR_nft_lr6e4_strong_s44` | 0 | 131 | e4x_P2_LR_nft_lr6e4_strong_s44 stopped: dependency e4x_P2_LR_rep_gate_nft_lr6e4_strong has no accepted PASS (a reviewed retry e4x_P2_LR_rep_gate_nft_l |
| `P2_Q4_high_s45_gate` | 0 | 93 | e4x_P2_Q4_high_s45_gate waits for e4x_P2_Q4_high_strong_s43_u600 |
| `P2_Q4_high_strong_s43_u600` | 0 | 90 | e4x_P2_Q4_high_strong_s43_u600 stopped: dependency e4x_P2_Q4_high_u600_gate has no accepted PASS (a reviewed retry e4x_P2_Q4_high_u600_gate_rN is need |
| `P2_Q4_high_strong_s44_u600` | 0 | 92 | e4x_P2_Q4_high_strong_s44_u600 stopped: dependency e4x_P2_Q4_high_u600_gate has no accepted PASS (a reviewed retry e4x_P2_Q4_high_u600_gate_rN is need |
| `P2_Q4_high_strong_s45_u600` | 0 | 95 | e4x_P2_Q4_high_strong_s45_u600 waits for e4x_P2_Q4_high_s45_gate |
| `P2_Q4_high_weak_s43_u600` | 0 | 89 | e4x_P2_Q4_high_weak_s43_u600 stopped: dependency e4x_P2_Q4_high_u600_gate has no accepted PASS (a reviewed retry e4x_P2_Q4_high_u600_gate_rN is needed |
| `P2_Q4_high_weak_s44_u600` | 0 | 91 | e4x_P2_Q4_high_weak_s44_u600 stopped: dependency e4x_P2_Q4_high_u600_gate has no accepted PASS (a reviewed retry e4x_P2_Q4_high_u600_gate_rN is needed |
| `P2_Q4_high_weak_s45_u600` | 0 | 94 | e4x_P2_Q4_high_weak_s45_u600 waits for e4x_P2_Q4_high_s45_gate |
| `P2_Q4_low_s45_gate` | 0 | 85 | e4x_P2_Q4_low_s45_gate waits for e4x_P2_Q4_low_strong_s43_u600 |
| `P2_Q4_low_strong_s43_u600` | 0 | 82 | e4x_P2_Q4_low_strong_s43_u600 stopped: dependency e4x_P2_Q4_low_u600_gate has no accepted PASS (a reviewed retry e4x_P2_Q4_low_u600_gate_rN is needed) |
| `P2_Q4_low_strong_s44_u600` | 0 | 84 | e4x_P2_Q4_low_strong_s44_u600 stopped: dependency e4x_P2_Q4_low_u600_gate has no accepted PASS (a reviewed retry e4x_P2_Q4_low_u600_gate_rN is needed) |
| `P2_Q4_low_strong_s45_u600` | 0 | 87 | e4x_P2_Q4_low_strong_s45_u600 waits for e4x_P2_Q4_low_s45_gate |
| `P2_Q4_low_weak_s43_u600` | 0 | 81 | e4x_P2_Q4_low_weak_s43_u600 stopped: dependency e4x_P2_Q4_low_u600_gate has no accepted PASS (a reviewed retry e4x_P2_Q4_low_u600_gate_rN is needed) |
| `P2_Q4_low_weak_s44_u600` | 0 | 83 | e4x_P2_Q4_low_weak_s44_u600 stopped: dependency e4x_P2_Q4_low_u600_gate has no accepted PASS (a reviewed retry e4x_P2_Q4_low_u600_gate_rN is needed) |
| `P2_Q4_low_weak_s45_u600` | 0 | 86 | e4x_P2_Q4_low_weak_s45_u600 waits for e4x_P2_Q4_low_s45_gate |
| `R01_nft_rep5070_r2` | 1 | 5 | e4x_R01_nft_rep5070_r2 not needed: e4x_R01_nft_rep5070 PASS |
| `R02_ddpo_rep5070_r2` | 1 | 6 | e4x_R02_ddpo_rep5070_r2 not needed: e4x_R02_ddpo_rep5070 PASS |
| `R03_nft_rep5090_r2` | 0 | 7 | e4x_R03_nft_rep5090_r2 not needed: e4x_R03_nft_rep5090 PASS |
| `R04_ddpo_rep5090_r2` | 0 | 8 | e4x_R04_ddpo_rep5090_r2 not needed: e4x_R04_ddpo_rep5090 PASS |
| `fair_ddpo_screen_s42` | 0 | 7 | Requires independently reviewed immutable launcher |
| `fair_long_pair_s43` | 1 | 8 | Held: phase 20: second-hardware replicate (its 5090 version PASSED); 5070 Ti lanes go to the user's Track A priority list; releasable by the user |
| `fair_long_pair_s44` | 2 | 9 | Held: phase 20: second-hardware replicate (its 5090 version PASSED); 5070 Ti lanes go to the user's Track A priority list; releasable by the user |
| `lambda05_s58` | 2 | 30 | Await early/late same-rollout lambda=0.5 evidence |
| `local_only` | 1 | 51 | Requires independently reviewed immutable launcher |
| `norm_pilot` | 2 | 20 | Matched RMS, early/late gradients and AdamW have not passed |
| `norm_x_lambda` | 2 | 31 | Matched RMS, early/late gradients and AdamW have not passed |
| `phase4` | 0 | 60 | Requires independently reviewed immutable launcher |
| `r2_low_lr_pair` | 0 | 40 | Requires completed true-model equivalence, stability and resume |
| `replicate_s51` | 1 | 10 | Await independently qualifying one nonzero lambda candidate |
| `replicate_s55` | 2 | 11 | First additional seed must complete safely |
| `t22_eval_a3_u640` | 1 | 2 | Arm A3 u640 eval waits for t22_panel_a3_u640 |
| `t22_formal_a3` | 1 | 2 | Arm A3 stopped: u160 checkpoint DEGENERATE (REWARD_HACKING_MONITOR_PREREG:37,45; N2) |
| `t22_panel_a3_u640` | 1 | 2 | Arm A3 u640 panel waits for t22_formal_a3 |
| `t22bon_score_a1_u640` | 0 | 2 | Best-of-N scoring of a1_u640 stopped: t22bon_gen_a1_u640 ended FAIL (no retry; recorded in results/t22bon_gen_a1_u640.json) |
| `weighted_projection` | 1 | 50 | Requires independently reviewed immutable launcher |

## 7. 失敗、受阻與需要人工介入的事項

| # | 事項 | 影響 | 需要的動作 |
|---|---|---|---|
| 1 | **無執行中失敗**。26 個 FAIL 紀錄都已結案(依 `data/snapshot/state_dump2.json`):8 筆是科學 gate 紀錄，其中 7 筆最終 NOT_QUALIFIED(Q4 600 輪 2、matched-LR 複驗 3、其 `_r2` 重評 2),1 筆(`P2_LR_rep_gate_nft_lr6e4_weak`)第一次紀錄 FAIL、state 最終為 PASS(它的 s43/s44 複驗已跑完);其餘是早期 smoke/路徑問題，已由審查過的 `_r2` 修復並 PASS(例如 `P3_CAL_r2`、`P3_VALREF_r2`、`P2_WS2_recover_X01b_r2`),或依規定不重跑(`P2_B3_DDPO_s42_R04` gradient_linearity) | 無 | 無 |
| 2 | 阻塞監控把 ATTEMPT(執行中)項目和 NOT_QUALIFIED gate 都列成「failed dependency, class unknown」 | 只是誤報，報告仍判 OK | 可選：修 `blocked_monitor.py` 的分類(不影響實驗) |
| 3 | controller 不會自己寫 `DONE`:有 17+ 個舊研究線項目永遠沒有紀錄。佇列清空後 cron 仍每 10 分鐘空轉 | 無資源佔用 | 全部完成且最終收集後，由使用者 `touch after10/HOLD` 或 `DONE`(不要改 crontab) |
| 4 | 報告管線不含 Phase 3 / P3E arms(Phase 3 表由 Phase 3 deliverables builder 另行產生) | P3E 結果出來後不會自動進總表 | P3E test 統計全部完成後(點估計 12/23 02:02)需要 session 重建 Phase 3 表 |
| 5 | P3E test 數字依 prereg §7「每個 seed 的 test 項目全部結束前保持關閉」 | 本盤點只報 VAL(CK)結果 | 等 s42/s43 test 統計(點估計 12/22 17:39)、s44(12/23 02:02) |
| 6 | 真人盲聽未凍結、樣本不足(見 FINAL_RESULTS_SUMMARY.md) | 自動指標無法以人評佐證 | 需要盲聽 session 與招募 |
| 7 | ws3 閒置 | 少用一張 16 GB 卡 | 若要使用，需審查過的 controller 變更(本次不做) |

## 8. 重現本頁

1. `bash data/scripts/dump_state.sh`(以 `ssh <cluster> 'bash -s'` 執行，需設定 `SHARED_ROOT` 與 `HOME`;唯讀),輸出 `state_dump*.json`。
2. `python data/scripts/sim_eta.py state_dump2.json eta_v2.json`。
3. `python data/scripts/render_gpu_tables.py`。

原始快照在 `data/snapshot/state_dump2.json`、`data/snapshot/eta_v2.json`,帳號路徑已遮蔽。
