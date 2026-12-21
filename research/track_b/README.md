# track_b:30 秒 Track B 控制器項目的彙總表(aggregated, not yet interpreted)

**這裡全部是 30 秒、舊 AIME RM 的結果(development 面板 24 首、單一訓練 seed 為主),不是 10 秒 M3 結果。**
10 秒(M3 reward)請看 `../study10s/`;兩邊的數字不可混用、不可互比。

這個資料夾**只是把 controller 已完成項目的 outcome JSON 去識別化、彙總成表**,不含新分析、不含新解讀。
有既有解讀的項目,下表連到已公開的文件;沒有就標「未解讀」。

## 檔案

| 檔案 | 內容 |
|---|---|
| `TRACK_B_ITEMS_TABLE.md` | 彙總表:item、state、seed、arms、樣本數、lr、worst_reference_window、drift_target;arm 層級(controller、final20 deviation、drift_match_success、c_max_used…);固定狀態 D_fixed;梯度 Gram 診斷;MQAScore;同 seed 面板 A6−A3 |
| `track_b_items.json` | 同上的 JSON(每個 item 一筆 headline) |
| `items/*.json` | 每個 item 去識別化後的 outcome 全文(只刪路徑、雜湊、硬體型號、檔案清單;長陣列改為 n/mean/min/max) |
| `sanitize_outcomes.py`、`build_table.py` | 產生上述檔案的程式(前者需要原始 controller 結果,不在 repo;後者只讀 `items/`,可直接重跑) |

## 來源與處理

- 來源:controller 對每個項目寫出的 outcome JSON(PASS/FAIL 狀態與其內的評估摘要)。表中每個數字都出自對應的 `items/<item>.json`。
- 沒有刪改數值。刪除的只有:檔案路徑、sha256、bundle/imported 檔案清單、GPU 型號、音檔資料夾。
- 機器代號已改名:item 名稱中的兩個機器代號以 `gpuA`、`gpuB` 取代(`lane0/1/2` 為 lane 名稱,保留)。對照表只在本機。
- `validation_A6_minus_A3` 是**該 seed 的 A3、A6 基準配對**在 24 個 development prompt 上的差,在同 seed 的各項目中重複出現,**不是新增 arm 的結果**;新增 arm 的指標在 `arm_summaries`、MQAScore 表與既有解讀文件。
- `state = PASS` 的意思是 controller 的驗證通過(檢查點完整、配對評估完成),**不代表**方法有效。
- `gradbank_v1_A_lane1`、`gradbank_v1_B_lane2` 的 state 是 **FAIL**(原因欄:"Custom run has no complete checkpoint, safe trajectory or development pairing")。Phase 21 梯度庫沒有產出 controller 預期的 checkpoint/軌跡/配對格式,其資料尚未檢查;見 `../study10s/docs/STUDIES_REMAINING_WORK.md`。

## 項目與既有解讀(都在已公開的 repo 內)

| item | 內容 | 既有解讀(相對 `research/`) |
|---|---|---|
| `fact_r0_pair_gpuA_s42` | seed 42:R0A3、R0A6 對 A3/A6 的因子配對 | `local_2026-12-14/rm_robustness/FACTORIAL_RESULTS_S46_FULL.md`(seed 46 的完整版);seed 42 本項:未解讀 |
| `fact_r0_a6_gpuB_s46`、`fact_r0_a3_lane1_s46` | seed 46:R0A6、R0A3 | `local_2026-12-14/rm_robustness/FACTORIAL_RESULTS_S46_FULL.md`、`FACTORIAL_RESULTS_S46_JOB1.md` |
| `dm_pair_gpuA_s42`、`dm_pd_lane1_s46`、`dm_lr_lane1_s46` | drift-matched:PDA6(對偶約束)、DMA6(降低 lr) | `local_2026-12-14/reports/TEMPORAL_DEVIATION_REPORT_2026-12-14_2136.md`、`local_2026-12-14/NEXT_ACTIONS.md` 有提及;逐項專屬解讀:未解讀 |
| `ttr3_m2_lane1_s46`、`ttr3_pd_lane2_s46` | 時間信任域:PD3A6、M23A6 | `study10s/track_b_s46/TTR_PAIR_RESULTS.md`、`REVIEW_TTR_PAIR_RESULTS.md`、`local_2026-12-14/rm_robustness/TEMPORAL_TRUST_REGION.md`、`ttr/` |
| `fair_ddpo_s46_lane1` | DDPO(A1)seed 46 公平基準 | `study10s/track_b_s46/DDPO_S46_RESULTS.md` |
| `mqa_eval_lane2_r2` | MQAScore 評估(HW3 協定) | `study10s/track_b_s46/MQA_EVAL_PLAN.md`、`mqa_s46_paired.txt` |
| `meas_a0_fixdev_lane1` | A0 面板與固定狀態 deviation 的量測(無參數更新) | `local_2026-12-14/rm_robustness/MEASUREMENT_RESULTS.md`、`TEMPORAL_PROFILE_RESULTS.md` |
| `fair_long_pair_gpuA_s43`、`fair_long_pair_gpuA_s44` | 同 lr 長訓練 A3/A6 配對(seed 43、44) | 未找到專屬解讀(`local_2026-12-14/evaluation/review/BASELINE_FAIRNESS_REVIEW.md` 有提及) |
| `d1_gram_*`、`d1x_gram_*`、`d1b_gram_*` | 真實梯度 block Gram 診斷(seed 45;無訓練) | `local_2026-12-14/real_gradient_d1/D1_RESULTS.md`、`D1X_RESULTS.md`、`D1B_RESULTS.md` |
| `gradbank_v1_*` | 梯度庫(Phase 21) | FAIL;無資料 |

「既有解讀」欄只是指向文件,**是否與本表數字逐項一致沒有在這裡重新核對**;以各 item 的 `items/*.json` 為準。
