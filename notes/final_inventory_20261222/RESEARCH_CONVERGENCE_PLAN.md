# RESEARCH_CONVERGENCE_PLAN — 研究收斂計畫 V2(2026-12-22 修正)

**結論。** 研究進入收斂階段：不新增方向、不新增 seed、不做新的 hyperparameter sweep,只完成已預註冊的工作，再補兩項確認性工作。
- **主線不變：**P3E R0–R3 × 3 seeds × u200。依預註冊,最終 update 的 EMA 是主結果,raw 是次要結果。
- **確認 1(V1C):**用凍結的 test100 獨立確認 ACE-Step v1 已完成的 NFT checkpoint。在第三張 GPU 上執行，不重新訓練。
- **確認 2(P3EL):**生成 P3E R1 u200 的公開盲聽音檔，其餘比較重用既有音檔。
- **成功標準改為三層：**A 客觀指標改善、B 品質不劣、C 真人偏好。reward 上升不算成功,NONINF 不等於改善(§1)。

前提:
- 時間為台灣時間。
- 時間估計見 `GPU_STATUS_AND_ETA.md`(以最新快照為準)。
- 括號內是樂觀–保守範圍。

## 0. 使用者的收斂決定(12/22)

| # | 決定 | 本計畫的處理 |
|---|---|---|
| 1 | 不新增 R1 seed 45、46 | 已從計畫移除；P3E 只有 s42–s44 |
| 2 | 完成 P3E R0–R3 × 3 seeds × u200;EMA 為主、raw 為次 | 已排程，不變更(§3) |
| 3 | v1 已完成 NFT checkpoint 的獨立確認測試，使用凍結且未參與選擇的資料，不重訓 | V1C,第三張 GPU(§2、§3) |
| 4 | 確認 v1 NFT、P3E R1、Base 是否有可公開的匹配盲聽音檔，優先重用 | §4 |
| 5 | 保留已部署的 v1 DDPO、XM、Rubric / LoRA 容量實驗及其 gate | 不變更 |
| 6 | 不再增加 AR、RSF、RSL 等延伸方向或新的 sweep | 不新增。已排入但尚未開始的項目怎麼處理，列在 §6 |
| 7 | test 結果不用來臨時挑選 checkpoint 或增加 seed | checkpoint 與複驗定義由 P3E prereg §7 / §10 固定;V1C 的規則寫在 `V1C_PREREG.md`(提交 job 前 commit);下面的「≥ 2/3 seed」報告規則由本計畫在 test 解封前寫定 |

## 1. 成功標準(三層，分開判定)

定義見 `COMPLETE_RESEARCH_REPORT.md` §0.5。摘要如下。

| 層 | 判定 | 主候選 A(P3E R1)需要的證據 | 不足時怎麼寫 |
|---|---|---|---|
| reward(不算成功) | M3、z_AB 對 Base 上升 | test100 ΔM3 三個 seed 同號，且 s42 的 CI 不含 0(prereg §10 的複驗定義) | 「reward 沒有可複驗的上升」 |
| A 客觀指標改善 | GQ PASS:不劣三界全過，且 FAD / KL-PaSST / CLAP 至少一項顯著改善。只靠 CLAP 的標 A(CLAP),因為 CLAP 和 M3 共用編碼器；R1 的 reward 含 CE 與 PQ,它們不算獨立指標 | test100 EMA u200 GQ PASS 在 ≥ 2/3 seed。「A 且複驗」= 另外，帶來改善的那項指標三個 seed 同號且 s42 CI 不含 0 | 只有 NONINF →「reward 上升，客觀指標不劣」,不能寫改善 |
| B 品質不劣 | 不劣三界全過(PASS 或 NONINF) | test100 EMA u200 在 ≥ 2/3 seed 不劣 | GQ FAIL 在 ≥ 2/3 seed →「reward 上升但品質未保持」 |
| 頻譜監測 | centroid / rolloff 對 Base 的下降 | < 5 % 不註記 | 5–10 % 註記數值;≥ 10 % 在結果旁標示低通風險 |
| C 真人偏好 | 依 pair1 事先登記的分析(`analyze_pairs.py`):聽者層級 Wilcoxon,Holm 校正 p < .05 才判方向；不顯著且 95% CI 在 0.5 ± 0.10 內判「差不多」;其餘「無定論」 | 主比較「R1 EMA u200 vs 同卡 Base」 | 未達 SAMPLE_MET(≥ 20 位納入聽者、每對 ≥ 60 題)一律標 PRELIMINARY,只報描述統計 |

補充:
- 「≥ 2/3 seed」是本計畫在 test 解封前寫定的報告規則，**不是預註冊的一部分**。P3E prereg §10 只規定逐 seed 報告，跨 seed 合併只做描述。
- V1C 用同一套標準，比較對象改為 v1 Base(同卡、同 backbone)。v1 與 1.5 的絕對值只作描述。

## 2. 主候選與備案

| 角色 | 模型 | 目前證據(層級) | 還缺什麼 |
|---|---|---|---|
| **主候選 A** | P3E **R1**(mean(z_M3, z_AB))。test 評估 **EMA u200**(主)、raw u200(次)與驗證集選出的 EMA checkpoint(也會測，但不當頭條)。頭條在 test 解封前固定為 EMA u200 | VAL20 s42 raw u100:ΔM3 +0.098 [+0.041, +0.166](reward 層);ΔCLAP +0.008 [−0.004, +0.020] 含 0;ΔKL 上界超過 +0.05;FAD 沒有 CI → A、B 都未判定 | test100 三個 seed;真人 |
| 主候選 A′ | P3E **R2**(min(z_M3, z_AB)) | VAL20 s42 u100:ΔM3 +0.086、ΔCLAP +0.010、centroid −42 Hz | 同上；若 R1 FAIL、R2 PASS,R2 只能寫成探索性結果 |
| 對照 | P3E R0(只用 M3) | ΔM3 +0.121、centroid −80 Hz(低通最多) | 用來檢驗「加 Audiobox 是否減少 hacking」 |
| 備案 B | NFT c_ref 1 r200(B3,已在 test100) | M3 +0.21,但 GQ FAIL(FAD +0.46 [+0.14, +0.73];KL-PaSST 上界 +0.073)→ 只到 reward 層 | 真人 |
| 備案 C | v1 原版 NFT | 開發集 3/3 seed GQ PASS(A 層，只限開發集)。改善來自 FAD / KL-PaSST,伴隨 centroid 下降約 30–38 %(推算值，低通警示) | **V1C 正式測試**;真人 |

## 3. 三張 GPU 的工作分配與時間表

| GPU | 角色 | 主要工作 | 點估計完成 |
|---|---|---|---|
| RTX 5090(lane 0) | P3E 主線(關鍵路徑) | P3E S5 剩 11 臂(1 個執行中，各約 68 分)→ P3E test100 12 項(各約 19 分)→ XM、v1 DDPO、REG、Rubric full pilot | 最後一個 P3E test 12/23 00:38(12/22 21:16 – 12/23 08:42);全部 12/23 15:10(12/23 07:43 – 12/24 05:36) |
| RTX 5070 Ti(lane 1,ws2) | P3E CK 驗證 + 已在佇列的解釋性實驗 | P3E CK S5、RSF s43/s44、Rubric 容量 s44、RSL × 9、P3E 統計 | P3E 統計 12/23 00:41(12/22 21:27 – 12/23 09:24);全部 12/23 02:56(12/23 01:26 – 11:56) |
| RTX 5070 Ti(lane 2,ws3) | **確認性評估與盲聽音檔**(新) | 依序：P3EL(R1 s42 S5 結束後最優先)→ V1C | WS3_LANE2_END |

以上 lane 0 / 1 時間取自 12/22 08:31 快照的模擬。

**為什麼第三張卡不分擔 P3E:**
- P3E 的訓練與 test 都必須和既有的 5090 Base / B0 在同一張卡上；同 seed 在不同卡上會得到不同音訊(`ARM_INVENTORY`:median |Δ| 0.08)。
- 搬到 ws3 會引入卡別混淆。關鍵路徑因此仍是 5090 上的 P3E S5 序列(約 11 × 68 分)。

**為什麼 ws3 先做 P3EL:**
- 真人資料要累積到 SAMPLE_MET,是整份報告最慢的依賴。
- P3EL 只要十幾分鐘 GPU,它的前置(R1 s42 S5)約 09:20 結束。
- 依「整體完成時間優先、短的下游依賴先做」的排程原則,P3EL 的優先權高於 V1C 的各個 seed 項目。

**第三張卡的記憶體防護(詳見 `GPU_STATUS_AND_ETA.md` §1):**
- **這是軟體防護，不是 cgroup 硬限制。** 這個叢集的 Slurm 不強制 `--mem`(沒有 cgroup 記憶體限制)。
- job 自己的 watchdog 每 0.5 秒取樣一次 process tree RSS(含子程序),每 1 秒取樣一次 GPU 記憶體：
  - RSS ≥ 14 GiB → 寫入預警；
  - RSS ≥ 16 GiB → 終止自己的 process group;
  - GPU 記憶體 ≥ 85 % → 終止自己的 process group,不碰其他使用者的程序；
  - 節點 MemAvailable < 6 GiB → 終止自己的 process group。
- 終止時保存進度與錯誤紀錄，結果為 FAIL,不自動重試，不降低 batch。
- 生成可續跑：已寫出且 sha256 驗證過的 clip 會被重用。
- 若 smoke test 顯示防護不可靠，ws3 只執行實測記憶體餘裕充足的 inference / evaluation(V1C 與 P3EL 都屬於這一類)。

### 24 小時內(→ 12/23 08:30)

| 項目 | 必做 / 保留 | 點估計完成 | 成功標準 | 停止條件 |
|---|---|---|---|---|
| P3EL:R1 EMA / raw u200 + ws3 Base 的 D100 音檔(s42) | **必做** | WS3_P3EL_END | 12 個盲聽 prompt 都有可驗證的 wav 與 sha256 | R1 S5 不是 PASS → 不生成；watchdog 觸發 → FAIL |
| V1C:v1 Base + v1 NFT formal s42–s44 + c=1 s42–s44 的 test100,同卡 | **必做** | WS3_V1C_END | §1(對 v1 Base) | watchdog 觸發 → FAIL,不自動重試；備援依 `V1C_PREREG.md`(整組同卡重跑一次) |
| P3E S5 全部 + test100 + 統計 | 必做 | 12/23 00:41 | §1 | 預註冊停止規則 |
| 真人：凍結並分析既有資料(pair1 / pick1 / pick2) | 必做 | 0 GPU | §1 C 層 | 未達 SAMPLE_MET → PRELIMINARY |
| ws2 已在佇列的 RSF / RSL / Rubric 容量 | 已排入(見 §6) | 12/23 02:56 | 各自預註冊的 GQ | 各自的 gate |

### 48 小時內(→ 12/24 08:30)

| 項目 | 決定 | 成功標準 | 停止條件 |
|---|---|---|---|
| P3E 三 seed 合併判讀 | **必做** | §1;每個 seed 分開報告對 B0 與對 R0 的差 | — |
| V1C 判讀 | **必做** | §1(對 v1 Base) | — |
| 盲聽上線:R1 u200 vs 1.5 Base(ws3 同卡)、v1 NFT vs v1 Base(既有) | **必做**(交給盲聽平台 session) | §1 C 層 | 未達 SAMPLE_MET → PRELIMINARY |
| v1 DDPO、XM、REG、Rubric full pilot(5090) | 保留 | 各自的 gate | 各自的 gate |
| 報告整合(依三層重寫結論) | **必做** | 每個結論標明資料級與層級 | — |

### 72 小時內(→ 12/25 08:30)

- 72 小時內以收尾與報告為主。
- **放棄：**新的延長(u300 以上)、新的 reward、新的 sweep、新的 seed。
- **最終凍結：**真人資料 `--final`(加 SHA-256)、Phase 3 / P3E / V1C 表重建、報告 PDF。

## 4. 公開盲聽音檔(重用優先)

12 個盲聽 prompt 全部取自 D100 開發集(MusicCaps 公開 caption,不是 test 集):
`x_dev_001 004 008 010 026 030 048 061 066 074 077 079`。
每個 prompt 的 seed 都由同一規則產生:`seed_for("expr4x_gen", pid, "0")`。

| 比較 | 音檔 | 卡 | 狀態 |
|---|---|---|---|
| v1 NFT formal / c=1(s42 r200)vs v1 Base | `ext/P2_V1_*`(12/12,sha256 已核對) | 5090 | **已有，重用**;pair1 S3 已用這些檔案建題(12/21),盤點時沒有可推論的回應。目前線上版本以盲聽平台 session 為準 |
| v1 NFT formal s43 / s44、c=1 s43 / s44 | 同上(12/12 each) | 5090 | 已有，可加入 |
| P3 R1 EMA u50 vs 1.5 Base(X01) | P3D_EVD_s42 交付包(12 primary + 60 optional) | 5090 | **已有，重用**;但 u50 ≈ Base,不是主候選的 checkpoint |
| **P3E R1 EMA u200(主)/ raw u200 vs 1.5 Base** | 無 | — | **新生成:P3EL**(ws3,同卡 Base 一起生成；並和 ws2 的 Base 比對 sha256,檢查 ws2 / ws3 是否一致) |

規則:
- 每個模型只和同 backbone、同一張卡的 Base 比較。
- v1 組與 1.5 組分開出題。
- v1 未做峰值限制(peak 0.42–0.62),所以要保留音量正規化。

## 5. 報告的結局(事先寫定，依三層)

1. **A 成立：**R1 EMA u200 在 test100 ≥ 2/3 seed GQ PASS,且 ΔM3 三 seed 同號。
   - 可以寫「〈某指標〉改善，其他不劣，reward 上升」,並寫明改善指標是 FAD / KL-PaSST,還是只有 CLAP(A(CLAP))。
   - 「A 且複驗」另需改善指標三 seed 同號且 s42 CI 不含 0。
   - 真人資料另外報告。
2. **只有 B:**≥ 2/3 seed NONINF 或 PASS,但沒有達到 A。只能寫「reward 上升，在三項客觀指標上不劣」,不能寫改善。
3. **B 不成立：**≥ 2/3 seed GQ FAIL。寫「reward 上升但品質未保持」,並以原版 NFT 的 hacking 機制、劑量反應、低通作為主軸。
4. **V1C:**依同樣三層分開報告，只對 v1 Base;不和 1.5 Base 做結論性比較。
5. 不論哪種結局，只要沒有 C 層資料，就不能寫「聽起來更好」。

## 6. 仍需使用者決定的事項

1. 真人盲聽未達 SAMPLE_MET 時，報告是否以 PRELIMINARY 形式納入。
2. **已排入、尚未開始的解釋性項目要照跑還是取消?**(RSF s44 與 RSL × 9,約 4–8 GPU-h,在 ws2)
   - 預設照跑，因為它們不在關鍵路徑上，而且使用者要求不擅自改變排程。
   - 取消要改 plan,屬於排程變更。
3. 若 P3EL 證實 ws2 / ws3 對同一 Base 的輸出完全一致，是否把 ws2 佇列中的解釋性實驗移到 ws3,讓 ws2 更早結束。這是排程變更，本次沒有做。
