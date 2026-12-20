# 預註冊：ACE-Step v1 vs 1.5 的 DiffusionNFT 對照，及設定因子分解（2026-12-20 約 14:00 台灣時間）

**目標：** 區分 NFT 品質劣化與以下四類因素的關係——ACE-Step 模型版本、Reward Model、reference 正則化、其他訓練設定（批次、advantage 正規化、timestep、更新次數、LR）。

**固定條件：** M3 Reward Model 不變，資料仍限 D100 開發集，最終保留集維持凍結，GQ 門檻不變。

## 依據

### 程式稽核（`NFT_OFFICIAL_RUBRIC_AUDIT.md`）

**與官方一致的部分：** 我們的 NFT loss 與官方 NVlabs/DiffusionNFT（`cbb14f84`）逐行一致，包括 v±、r 映射、adv clip 5、adaptive weighting、old-policy decay、梯度裁剪與 reference 項的形式。

**差異在設定：**

| 項目 | 我們 | Rubric 論文 | 官方 |
| --- | --- | --- | --- |
| 每步平均項數 | 16 | 約 1,248 | 約 10,368 |
| advantage 正規化 | 每組 4 clip 的組內 std | 跨 prompt std | 跨 prompt std |
| 訓練長度 | 200 輪 | 125 次更新（並自陳 50–100 次後會劣化） | — |
| timestep | 4/50 | 39/40 | 9/10 |
| c_ref | 1e-4 | 1e-3 | — |
| 評估權重 | 無 EMA | — | EMA |

### 既有矩陣（D100 EVD 絕對 FAD；Base 在 5090 為 6.70、5070 Ti 為 6.77）

- **正式 NFT 1686：** 18.0。
- **固定 c=1：** 7.2。
- **群組大小（rollout 數相同）：** T18（G16、50 輪）6.6；T24（G32、25 輪）6.4；T17（G8、100 輪）8.6。
- **群組大小（輪數相同）：** T20（G8、200 輪）15.6；T22（G2、400 輪）12.3。
- **timestep：** T43（16 個）19.9；T45（8 個）12.6。
- **advantage 估計：** T26 shrink 13.2；T28 rank 12.6。
- **c_ref：** T41（0）18.6；T42（1e-3）14.5。

**解讀：** 劣化主要隨「更新次數」累積。只降低每步雜訊（更多 timestep 或更大 G、但輪數相同）並不能避免劣化。因此官方稽核排名第一的「梯度雜訊」假說已被既有資料部分否證，本研究不再單獨重做雜訊因子。

### ACE-Step v1 盤點（`V1_INVENTORY.md`，本機）

- 叢集上沒有 v1 資產。先前的 Temporal DiffusionNFT 跑在 1.5 SFT 上，並非 v1。
- v1 需重新部署：權重來自 HF `ACE-Music/ACE-Step-v1-3.5B` @82cd0d7b（Apache-2.0）；程式來自 `ace-step/ACE-Step` @2571b814；另需新的 policy backend。

## A. 1.5 設定組（wave 25m，只用既有 override，不改程式）

| ID | 卡 | 設定 |
| --- | --- | --- |
| `P2_RUB_approx_ws2_s42` | 5070 Ti | **Rubric 近似組：** advantage pooled、LR 3e-4、c_ref 1e-3、每 clip 39 個 timestep、125 次更新，checkpoint 0／50／100／125 |
| `P2_OFF_light_s42` | 5090 | **官方近似（輕量）：** G 24、advantage pooled、LR 3e-4、16 個分層 timestep、100 次更新、c_ref 1e-4，checkpoint 0／50／100 |

**無法對齊（必須記錄）：**

- 我們的 trainer 每次更新只用 1 個 prompt。Rubric 是 8 個 prompt 一批，官方是 48 個。
- pooled 正規化缺少 prompt 間變異，|A| 會比官方與 Rubric 大。
- LoRA 為 r8/α8，Rubric／官方為 r32/α64；沒有 EMA 評估。
- clip 長度 10 s，Rubric 為 30 s。
- RM 是 M3，不是 Rubric 的 rubric RM。

**命名限制：** 因此 Rubric 組只能稱為「近似組」，**不得宣稱完整復現**。

**比較方式：** 對同卡 Base 做 GQ 判讀；與同卡正式 NFT、固定 c=1 做配對比較。val M3 與 drift 的逐輪軌跡也一併報告。

## B. ACE-Step v1 組（實作完成並通過獨立審查後部署）

### 環境驗證與 smoke

- **S1：** 兩張卡各做 import、載入、LoRA 零效果檢查、生成 10 s，並量 VRAM。
- **S2：** 用 M3 評 v1 音訊，量同卡含 M3 server 的峰值。
- **S3：** 3 輪 NFT 加 resume；先用 mock RM，再用 M3；5070 Ti 峰值須 ≤ 15 GB。

### 實驗組

| ID | 內容 |
| --- | --- |
| `P2_V1_base_evd` | v1 Base 的 D100 EVD，在 5090 上生成與評分 |
| `P2_V1_nft_formal_s42` | v1 正式 NFT，c_ref 1e-4，200 輪 |
| `P2_V1_nft_strong_s42` | v1 強 reference，c_ref 1，200 輪 |

### 對齊與無法對齊

**已對齊：** prompts（訓練集、D100）、seed 方案（`seed_for`）、CFG 1（只用 conditional）、50 步、評估流程與指標。

**無法對齊：**

- 架構與規模：v1 為 3.5B linear-attn DiT，文字編碼器是 UMT5；1.5 為 GQA DiT，文字編碼器是 Qwen3-Embedding。
- LoRA 參數數量不同。
- v1 vocoder 的頻寬上限是 16 kHz，會影響 centroid／rolloff。
- shift 3.0 寫死在 v1 pipeline（1.5 為 1.0）。
- Euler omega 設為 0。
- v1 需生成 108 frame（10.031 s）再裁掉尾端約 31 ms，這違反 Expr4 的「不裁切」原則，記錄為預註冊偏差。
- 相同 seed 不代表相同 noise。

### v1 判讀

- 比較「v1 NFT − v1 Base」與「1.5 NFT − 1.5 Base」的劣化型態：FAD、KL、centroid、M3。
- 若 v1 正式 NFT 也劣化，且強 reference 也能把品質拉回 Base，則劣化與模型版本無關，主要來自 reference 強度與更新累積。
- 若 v1 不劣化，則劣化與 1.5 有關。

## 擴展 gate（預先寫定，由 controller 依 `after` 自動接續）

- **短程 → 200 輪：** v1 正式組與強 reference 組，只在 S1–S3 全部 PASS 且 v1 Base EVD 完整時送出。
- **200 輪 → 多 seed（s43／s44）：** 任一組對同卡 Base 通過 GQ，或其劣化型態與 1.5 方向相反（例如 v1 正式 NFT 的 FAD 上界 ≤ +.50）時，才加 seed。
- **長程（400／600 輪）：** 只對多 seed 都通過 GQ 的組進行。
- **否定結果：** 不擴大 seed 重試同一設定，以免為了用掉 GPU 而重跑已否證的設定。

## 勘誤與補充（wave 25m 獨立審查後，部署於 2026-12-20 05:14Z）

**1. T22 歸類錯誤。** T22（G2、400 輪）的 rollout 數與正式相同，輪數並不相同。它在兩倍更新次數下 FAD 只有 12.3，不符合「劣化只隨更新次數累積」的單純解讀。因此「依據」一節的結論修正為：

- 更新次數是主要因素之一，但不是唯一因素；
- 只靠降低每步雜訊（timestep 或 G）不足以避免劣化。

**2. 重跑變異已知。** 同設定的正式 NFT 重跑得到 FAD 13.63（5090）與 13.39（5070 Ti），1686 則為 18.0。

- 「依據」所列的 200 輪 FAD 多半落在這個重跑範圍內，不能據此區分設定差異。
- 正式的單一 seed 差異判讀，以 wave 25k 的卡內 run 間變異為準。

**3. 中止規則。** 本波兩臂採用 trainer 既有的正式 guard，只發出警告，不會中止訓練，並跑到預定輪數。

- 若 drift 失控，結果照實記為劣化。
- 不另設中止門檻。

**4. Rubric 組的 timestep 數。** 取 39，對齊論文的每 clip timestep「數量」（39/40）。若改為對齊比例，應取 49/50。兩者每步的平均項數相近，選擇 39 是為了不超過論文的總計算量。

**5. 表格補值。** 官方的 c_ref 為 1e-4（官方論文未提此項）；評估權重方面，官方使用 EMA，Rubric 是否使用不明確。

**6. 比較時的更新次數差異。** 兩臂分別在第 125 次與第 100 次更新評估，正式組是 200 次。與正式組的差異因此混入更新次數，判讀時一併參照：

- T17（100 次更新）；
- 兩臂各自在第 50、100 輪的 val 軌跡。

## Part B 部署紀錄（wave 25p，獨立審查 ADOPT，部署於 2026-12-20 08:25Z）

**項目與排序：**
- `P2_V1_smoke_ws2`：5070 Ti，排在 PI s44 之後。
- `P2_V1_smoke_5090`、`P2_V1_base_evd`、`P2_V1_nft_formal_s42`（c=1e-4）、`P2_V1_nft_strong_s42`（c=1）：5090，排在 wave 25o 之後。
- 兩個 v1 訓練臂必須等兩張卡的 smoke 與 v1 Base EVD 都 PASS 才會開始。

**判讀與阻塞規則：**
- v1 只有單一 seed，結果一律標為 DESCRIPTIVE。5090 同設定重跑的 FAD 全距為 4.4。
- 比較一律相對於 v1 自身的 Base。
- 若 5070 Ti 的 smoke 僅因 VRAM 失敗，訓練臂會被阻塞。要改變依賴，必須先修訂預註冊並重新審查，而且要在任何 v1 結果產生前完成。
- v1 結果可能趕不上 12/21 18:00 的凍結，但不阻塞主要報告。

**已知不相關失敗：** 測試 `test_handlers_cover_contract` 在 25o 時就已失敗（列舉 handler 的清單過時），與 v1 無關。
