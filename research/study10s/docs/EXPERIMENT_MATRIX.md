# EXPERIMENT_MATRIX:10 秒正式專題與七項非時間研究(2026-12-16 晚更新)

**狀態用詞與數字來源**
- 狀態用詞固定為：Completed、Running、Pending、Failed、Stopped by rule、Stopped by evidence、Blocked、Inconclusive、N/A。
- 數字一律以 `results/auto/benchmark_10s.json` 為準(由 controller 結果自動產生)。

**共同設定**
- 10 秒，純器樂。
- ACE-Step 1.5 base 固定，只訓練 LoRA(r 8、α 8,q/k/v/o)。
- G = 4,整段 reward。不使用時間 credit、double centering 或 temporal trust region。
- 訓練 prompt 1314 題(train_instr)。LR 篩選 78 題(dev_screen_instr)。開發面板 20 題 × k = 0..15(dev_panel_instr,每邊 320 首)。
- 訓練種子 42。
- RM = M3(gate NOT_ACCEPTED,授權欄位待補)。
- 凍結的最終集從未開啟。

## 主表：方法 × 模型
| Method | ACE-Step | NFT | DDPO |
|---|---|---|---|
| Standard | **Completed**(A0) | **u160:Completed;u640:Stopped by rule**(u160 DEGENERATE,N2) | **u160:Completed;u640:Completed**(第一次在 u349 工程中止，重跑 PASS) |
| Group Size | N/A | Pending | Pending |
| Shrinkage Advantage | N/A | Pending | Pending |
| Best-of-N | **N ≤ 32:Completed**(phase22d) | u160 候選池:Completed | u160 / u640 候選池:Completed(u640 經 phase 22e 重試) |
| Adaptive Group Size | N/A | Pending | Pending |
| Reward Uncertainty | 選曲：Pending | Pending | Pending |
| Adaptive Reference Constraint | N/A | Pending | Pending |
| Prompt Sampling | N/A | Pending | Pending |
| Combined | N/A | Blocked(要先有個別方法的實證) | Blocked |

**phase22d(Best-of-N 擴池)**
- 對象：A0、A3 u160、A1 u160、A1 u640。每題擴到 32 首：k = 16..31 在 RTX 5090 上生成，逐首標記硬體。
- 全部 640 首在同一張卡上重新評分，再離線算 N = 1..32 的精確期望。
- 預先登記 `PREREG_P22D_BON.md` 在任何 k = 16..31 資料出現前寫定;獨立審查 ADOPT;2026-12-16 18:51(+08)部署，執行中。

**為什麼「NFT / DDPO + 方法 X」都還是 Pending**
- 這些項目都還沒打包成 controller 項目。每一項都需要新的實驗 ID、預先登記與獨立審查。NFT 項目另外要先有新的監測協定(`NFT_MONITOR_V2_DESIGN.md`)。
- 原始 NFT 在 u160 就停止。
- 七項研究的 GPU 驗證原本要靠 Phase 21 梯度庫，而梯度庫 Failed(見下)。

## 七項研究：各層級的狀態
| # | 研究 | 理論 / MC | 實 reward 資料 | 梯度庫 | 真實訓練 | 推論 / 成本 |
|---|---|---|---|---|---|---|
| 1 | Group size G = 2…32 | Completed(第一輪) | 舊 RM:Completed;M3:Pending | Failed(Phase 21) | Pending | **Completed**(G-bench,見下) |
| 2 | Shrinkage advantage 與其他估計器 | Completed | 舊 RM:Completed(建議維持現行估計器);M3:Pending | Failed | Pending | N/A |
| 3 | Best-of-N | Completed(order statistics、預先登記預測) | M3 選曲 N ≤ 16:Completed(見下) | N/A | N/A | N = 32 與 NFT / DDPO 候選池:Completed(`results/PHASE22D_RESULTS.md`) |
| 4 | Adaptive group size | Completed(結論：維持固定 G,NEGATIVE) | 舊 RM 離線:Completed | Failed | Pending | Pending |
| 5 | Reward uncertainty(MC dropout,BatchNorm 凍結) | Completed(第一輪) | Pending | Failed | Pending | Pending |
| 6 | Adaptive reference constraint(只做全域) | Completed(第一輪) | 30 秒舊 log:Completed;10 秒 M3:Pending | N/A | Pending | N/A |
| 7 | Prompt sampling | Completed(第一輪) | 離線:Completed;splits v2 重跑:Pending | N/A | Pending | N/A |

**G-bench(Study 1 的推論成本，RTX 5070 Ti,依序生成;來源：控制器 G-bench 項目的 outcome 紀錄，只在叢集，原始計時資料未放進 repo)**
- 每首 1.51–1.52 s,G = 2…32 都一樣。
- 峰值記憶體 6.53 GiB。
- G = 32 一組要 48.7 s。成本對 G 線性，沒有批次收益。

**梯度庫失敗(Phase 21:gradbank_v1_A / B)**
- controller 的通用驗收規則判 FAIL,理由是「custom run has no complete checkpoint, safe trajectory or development pairing」。也就是這兩個項目沒有交出 controller 要求的產物格式。
- 梯度庫本身有沒有寫出可用資料，**尚未檢查**。
- 修法列在 `../TAKEOVER_RUNBOOK.md` §C。

**A0 + M3 Best-of-N(N ≤ 16)**

| N | 2 | 4 | 8 | 16 |
|---|---|---|---|---|
| 標準化 M3 增益 R(N) | 0.560 | 0.969 | 1.283 | 1.538 |
| PQ | +0.191 | +0.349 | +0.484 | +0.589 |
| CE | +0.362 | +0.648 | +0.895 | +1.140 |
| CU | +0.239 | +0.387 | +0.503 | +0.568 |

- 來源：`math/bon/bon_m3_primary_instr20.json`。
- 這些是 320 首候選池上的離線期望選曲增益，不是單一種子的分數。

## 公平性與預算
- **同預算比較:**NFT u160 對 DDPO u160。兩者都是 160 次更新、G = 4、RTX 5070 Ti。
- **DDPO u640:**更新次數是 4 倍。和 NFT u160 比較時要寫明預算差異與停止規則，不能拿來說明演算法本身較好。
- **跨 GPU:**phase22d 的 k = 16..31 在 RTX 5090 上生成，逐首標記。GPU 時間只在同一型號內比較。
- **統計:**320 首來自同一個訓練種子，不是 320 個獨立的訓練實驗。CI 只涵蓋 prompt 與取樣變異，不涵蓋訓練種子變異。

## 30 秒 Temporal(Track B,不混用)
- 已有的結果與預先登記判讀在 `track_b_s46/` 與 `../milestone/BENCHMARK.md`。
- controller 紀錄顯示以下 GPU 項目都已 PASS:
  - seed-42 RTX 5090 的 R0-body factorial(`fact_r0_pair_5090_s42`)與 drift-match(`dm_pair_5090_s42`);
  - seed-46 的 R0 factorial、drift-match、TTR3 M2 / PD、DDPO 公平基準;
  - MQAScore 評估(r2)。
- seed-42 這兩項的**判讀與文件化：Pending**。目前 controller 中沒有排隊中的 Track B GPU 項目。
