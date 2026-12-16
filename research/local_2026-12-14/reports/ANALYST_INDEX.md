# 分析資料包索引(2026-12-14 16:35 台灣時間)

**專案:** 固定 ACE-Step base 與原推論協議，只改 RL 訓練目標。比較:
- DDPO(A1)
- 標準 DiffusionNFT(A3)
- Temporal NFT(A6,逐秒 credit)
- 偏差修正版 BA-TNFT / R0-body(R0A3、R0A6)

**標示規則:**
- **REAL** = 真實 ACE-Step 訓練、真實梯度或真實音訊;
- **SYNTHETIC** = 玩具模型。兩者不混用。

所有數字都是自動指標(RM、Audiobox、MuQ 等),沒有人工聽測。

## 建議閱讀順序
1. `01_reports/PROGRESS_REPORT_2026-12-14.md`:現況、排查結果、主要數字、待決事項。
2. `01_reports/EXPERIMENT_PLAN_AND_TIMELINE.md`:接下來的 GPU / CPU 工作、預估時間、預算、風險。
3. `02_real_results/UPDATE_SCALE.md`:新發現，同 lr 下 A6 的位移是 A3 的 10.8 倍。
4. `02_real_results/DEV_PANEL_ATLAS.md` §5 / §5.1:s42 面板，含 DDPO、LR 篩選與低 LR 面板。
5. `02_real_results/BENCHMARK_2560_RESULTS.md`:兩個 seed、40 個 prompt 的獨立指標 benchmark。
6. `03_preregistration/FACTORIAL_PREREG.md`:正在跑的 R0-body factorial,預測與驗收規則(含 §7 增補)。
7. `01_reports/RESEARCH_DIRECTIONS_2026-12-14.md`:約束式 RL、多目標、穩健獎勵的提案(尚未審查)。

## 各檔案
| 檔案 | 類型 | 內容 |
|---|---|---|
| 01_reports/NEXT_ACTIONS.md | 狀態 | 研究待辦清單(英文;開頭是最新狀態，下面是歷史紀錄) |
| 02_real_results/RM_ROBUSTNESS.md | REAL + SYNTHETIC(分段標示) | RM 可靠度、尾段偏差、R0-body 的動機 |
| 02_real_results/RB8_DIVERSITY.md | REAL + 數學 | 多樣性下降的機制 |
| 02_real_results/mo_offline/R1_RESULTS.md | REAL 梯度 + rollout | 多目標(MGDA)離線分析與尾段占比(16:43 新增) |
| 02_real_results/D1X_RESULTS.md | REAL 梯度 | 真實 ACE-Step 梯度的區塊 Gram 與時間耦合 |
| 02_real_results/panel_quality.json | REAL 數據 | 面板每個對比的數字(只有標籤與數字) |
| 02_real_results/update_scale_logs.json | REAL 數據 | 54 個 2560 樣本 run 的訓練紀錄統計 |
| 03_preregistration/D1B_DESIGN.md | 預先登記 | 評估器端時間耦合(D1b)的設計與判讀規則 |
| 04_evaluation/* | 評估協議 | 指標定義、可靠度、阻塞、HW3 評估資源重用計畫、baseline 公平性審查 |
| 05_code/* | 程式 | 面板統計與更新尺度統計的分析程式(可重算 JSON) |

## 希望分析者特別看的問題
1. A6 的品質損失是「更新過度」還是「方向有害」?
   - UPDATE_SCALE §3 的資料不能區分;T1 / T3 的設計是否足以區分?
2. benchmark(相對真正的 base A0、40 個 prompt)說 A3 的 PQ 上升 +0.17 / +0.13;面板(相對 A1 smoke、24 個 prompt)說 −0.10。哪個比較可信?怎麼解決?
3. DDPO 用自己篩選的 lr(3e-4),NFT 用 1e-5:baseline 比較是否公平?下一步的 lr 調整怎麼設計最省?
4. FACTORIAL_PREREG 的驗收規則(兩個 seed、單一 prompt 面板)是否太寬或太嚴?
5. RESEARCH_DIRECTIONS 的三類方法，哪個最值得先上 GPU?

## 不在這個包裡的
- 音訊、checkpoint、prompt / clip 的識別資訊、caption;
- 控制器程式與叢集設定;
- 最終保留集的任何資訊。

完整的公開研究資料在 GitHub 研究分支(draft PR)。
