# 運算資源盤點與分配(2026-12-15 13:40 台灣時間實測)

結論：所有免費資源都已排上有研究價值的工作。實驗室 GPU 只跑 RL 訓練與 Music Flamingo;評估與數學驗證分流到 CPU、A12 與筆電 GPU。沒有租卡。

## 1. 盤點(實測值)

| 資源 | 規格 | 13:40 的使用狀況 | 分配 |
|---|---|---|---|
| RTX 5090(實驗室節點 1:20 執行緒 / 110 GB) | 32 GB | 其他使用者時限 7 天的 job(已跑 12.7 小時) | 等待。空出時跑 factorial seed 42(270 分鐘，正式驗收需要) |
| RTX 5070 Ti #1(節點 2:20 執行緒 / 55 GB) | 16 GB | M23A6 訓練(job 1494),約 15:45 結束 | 接著跑 DDPO seed 46(已部署，約 201 分鐘) |
| RTX 5070 Ti #2(節點 3:20 執行緒 / 27 GB) | 16 GB | PD3A6 訓練(job 1493),約 15:45 結束 | 接著跑 MQAScore / Music Flamingo(打包中，需獨立審查;上限 120 分鐘) |
| 實驗室主機 CPU | 20 執行緒、125 GB RAM | 負載約 9:我的 MQAScore 標籤前處理約 5.5 核、其他使用者約 2 核、我的自動評分 watcher 閒置待命 | 新增 CLAP 2×2 歸因與結尾時頻分析(最多 4 執行緒、nice 15;負載 > 14 時自動等待) |
| A12 CPU 叢集 | standard 分割區 56 個閒置節點 × 144 核;short 上限 1 天;沒有 NumPy | 只跑過 meta-analysis 獨立重算(已完成) | 新增 3 項研究:robust reward estimator、temporal credit 離線檢驗、Adam 尖峰模擬。上限 2 節點或 256 核，每個 job 2 小時內 |
| 筆電 RTX 4050 | 6 GB VRAM | 13:40 閒置(0%) | 細時間解析的 Audiobox 品質剖面(5 秒窗、2.5 秒 hop)vs RM 逐秒 reward |
| 筆電 CPU | 16 核 / 22 執行緒、23 GB(約 7 GB 可用) | 瀏覽器等背景程式約 76% | 我(分析、報告、獨立審查調度)+ 背景 agent 的程式開發 |

## 2. 新增工作(13:45 起部署)

| # | 資源 | 工作 | 要回答的問題 | 對應審查意見 |
|---|---|---|---|---|
| 1 | 筆電 GPU | Audiobox 5 秒窗剖面 vs RM 逐秒 reward(seed 46 七臂) | RM 對結尾淡出的重罰，獨立品質模型是否也看得到？看不到 = RM 尾段偏差(支持 R0-body 的前提) | R0-body 原創性 / 是否只是修 RM |
| 2 | 實驗室 CPU | CLAP 2×2:checkpoint(通用 vs 音樂)× 前處理(float vs int16 / fadtk) | 兩個 CLAP 在 seed 46 A3 上的分歧來自哪個因素 | 第 2 點 |
| 3 | 實驗室 CPU | 結尾時頻分析:RMS 包絡、衰減斜率、硬切比例、頻譜質心 / 平坦度、onset 密度 | A6 的「不淡出」是突兀截斷，還是持續到底 | 試聽包的聽感量化 |
| 4 | A12 | Robust reward estimator:平均、body24(= R0-body)、位置去偏、截尾平均、中位數、下 CVaR、尾段封頂 | 哪個估計量在同一 prompt 內最符合獨立品質，最不容易被 A6 那種策略騙 | 新方法研究 |
| 5 | A12 | Temporal credit 離線檢驗:A6 雙中心 credit、R0-body 輸入、位置基準 credit | 位置基準 credit 能否保留時間資訊、去掉系統性的淡出懲罰 | 下一代 credit |
| 6 | A12 | Adam 二階動差尖峰的蒙地卡羅模擬(TOY,與 REAL 分開) | 驗證更正後的 F(t) 與恢復步數;懲罰係數若緩升，凍結會不會減輕 | 第 5 點、控制器設計 |

## 3. 不做的事
- 不為了提高使用率而重跑已有結果的評估。FAD(VGGish / MERT / CLAP)已由叢集 CPU 評估算完。
- 筆電 GPU 跑不了 Music Flamingo(6 GB),所以 MQAScore 留在實驗室 GPU。本機也沒有兩個 CLAP checkpoint,所以 CLAP 2×2 放在已有權重的實驗室 CPU。
- 不在 A12 放任何 example id、caption、路徑或模型權重，只傳匿名化的數值。
- 不改任何已登記的驗收條件。
