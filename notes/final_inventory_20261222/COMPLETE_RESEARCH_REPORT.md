# COMPLETE_RESEARCH_REPORT — DeepMIR Team AMBA 偏好引導文字轉音樂：完整研究報告(2026-11-28 → 2026-12-22)

**結論**

1. **目前沒有任何一個微調模型被證實「人聽起來比 Base 好」。** 真人盲聽最多 1 位聽者，沒有可推論的資料。
2. **每一條研究線都出現了「reward 被利用」的型態，而且每個 RM 被利用的方式不同：**
   - 早期 rm_ab 不加 KL:音量變大；
   - Temporal NFT 的 A6:取消淡出；
   - M3:低通、壓暗。
   
   在所有階段，只有足夠強的煞車(KL 或 reference)能防止崩壞。但在 ACE-Step 1.5 + M3 上，煞車越強,reward 增益也越小。
3. **DDPO 在 Expr4 預算下接近 Base,原因是梯度訊雜比低，不是步長太小。原版 DiffusionNFT 比 Base 差，原因是參考項等同不存在，加上 M3 的低通偏好。**
4. **ACE-Step v1 對原版 NFT 配方較耐受(開發集 D100、相對 v1 Base 的 A 層，伴隨強烈低通；正式測試待 V1C),但絕對 FAD / CLAP 不如 1.5 Base。**
5. **最後的主候選是 Phase 3 延長(P3E)的合成 reward(M3 + Audiobox)。目前只有驗證集上「reward 上升」的證據；客觀指標不劣尚未證明，沒有真人資料。**
   - s42 驗證集 u100 raw:R1(平均)ΔM3 +0.098、R2(取小)+0.086。只用 M3 的對照組 R0 是 +0.121,低通也最多。
   - CLAP / KL / FAD 的點估計沒有變差，但依 GQ 規則還不能證明不劣(ΔKL 上界 +0.16 到 +0.29;FAD 只有 19 個 prompt)。
   - 三個 seed 的 test100(u200 的 EMA 主結果與 raw 次要結果)點估計在 12/23 00:41(台灣)出齊(12/22 08:31 快照;樂觀 12/22 21:27、保守 12/23 09:24)。

本報告由盤點產生，數字都來自檔案或叢集紀錄。逐列資料在 `ALL_EXPERIMENTS.csv`(454 列)。可比較模型的總表與關鍵問題的回答在 `FINAL_RESULTS_SUMMARY.md`;實驗室即時狀態在 `GPU_STATUS_AND_ETA.md`;最後 72 小時的計畫在 `RESEARCH_CONVERGENCE_PLAN.md`。

## 0. 讀法

### 0.1 本報告的結構

| 部分 | 內容 | 撰寫方式 |
|---|---|---|
| 第 0–1 部分(本頁開頭) | 時間線、跨階段綜合、超參數實驗總表、成功 / 失敗 / 無效 / 未完成總表、P3E 最新結果 | 盤點時直接從來源表產生 |
| 第 2 部分 | 早期:P0 Reward Model、P1 DDPO 與 Local Credit、P2 Temporal DiffusionNFT | 逐項附 `路徑:行號` 出處 |
| 第 3 部分 | 10 秒 M3 研究(study10s)與 Expr4 正式規格 | 同上 |
| 第 4 部分 | Phase 2 與 Phase 3 的分析、數學與機制(13 個方向、預測對照、假說總表、文件矛盾) | 同上 |
| 第 5 部分 | 真人盲聽 | 同上 |

第 2–5 部分各自有出處縮寫表，路徑相對於專案根目錄(`深度學習於音樂分析及生成/`)。

### 0.2 資料分級(每個結果都標明屬於哪一級)

| 分級 | 定義 | 各階段實際使用的集合 |
|---|---|---|
| 開發(development) | 用來選方法 / 設定 | P2 的「held-out 300」(12/12 改稱 development);study10s 的 dev panel;Expr4 / Phase 2 的 D100 |
| 驗證(validation) | 選 checkpoint、gate | P1 的 64 prompts × 2;P2 的 24 prompts;Expr4 val20;Phase 3 / P3E 的 VAL20 |
| 正式測試(formal test) | 只在預註冊最終評估使用 | P1 的 test553(該階段的正式 test);Expr4 / Phase 3 的 test100。P2 的凍結確認集(第 301–600 首)**從未使用** |
| 真人(human) | 盲聽偏好 | web2 / web3 / pair1 / pick1 / pick2 / offline20,都沒有凍結 |

### 0.3 證據標籤

| 標籤 | 意義 |
|---|---|
| CONFIRMED | 多 seed 或多 run 一致，並有適當檢定 |
| DESCRIPTIVE | 單 run,或沒有檢定 |
| PRELIMINARY | 方向一致，但 n 太小 |
| FAILED | 失敗 |
| NO-EFFECT | 沒有效果 |
| PENDING | 尚未完成 |
| RETRACTED | 已撤回 |

**所有 CI 都是 prompt 層級的 bootstrap,不含訓練 seed 變異。** 同設定重跑在 5090 上 FAD 可差到 4.4;rep3 − rep2 的 ΔFAD 為 +0.924 [+0.344, +1.584]。

### 0.4 獨立審查後的更正(優先於第 2–5 部分的原文)

第 2–5 部分是各章盤點 agent 的原文，沒有逐句改寫。獨立審查(`review/REVIEW_FINDINGS.md`)指出的問題，以本節與 `FINAL_RESULTS_SUMMARY.md` 為準:

| 位置 | 原文 | 更正 |
|---|---|---|
| 第 4 部分 §15 #15 | GPU 型號差異「已否證(評估)」 | 推論層面差異很小，但不是 0:同一 DDPO checkpoint 的 FAD DiD +0.101 [+0.010, +0.187]。訓練層面有可量測差異：DDPO R04 / R02 的 M3 DiD −0.249 [−0.357, −0.150];原版 NFT 3 次平均的 FAD DiD +0.928 [+0.324, +1.537]。這些差異無法和 seed / 混沌分開。c=1 的 DiD ≈ 0 |
| 第 4 部分 §15 #6、#7 | AR、timestep 分層「已否證」 | 兩者都是「沒有找到改善」的 null 結果(單 seed 或 CI 含 0),標籤統一改為**不支持** |
| 第 4 部分 §15 #16、Phase 3 各處 | Phase 3 u50 是「near-null」 | 效果可量測，但量級可忽略:R0 EMA u50 s42 在 test100 是 GQ PASS(KL-PaSST −0.008 [−0.015, −0.001]);R0 EMA 的 z_AB 與 KL-PaSST、raw 的 M3 與 z_AB 依 A4 規則判為 replicated;ΔM3 只有 +0.005 |
| 各處引用 DDPO s42 | s42 = −0.177 | s42 有三個結果:R04 −0.177、R02 +0.072、正式 checkpoint +0.032。只有 R04 為負 |
| 各處引用 NFT 梯度範數 | 0.20–0.31 | 這只是 s42 塌縮 run 的值；s43 / s44 為 0.025,c=1 為 0.009–0.013,和 DDPO 的 0.0009–0.0017 約差 1 個數量級 |
| 各處的「ΔFAD ≈ 2.4–2.9 × ΔM3」 | NFT 共同的取捨線 | 只在 seed 42 大致成立;s43 / s44 有「M3 上升、FAD 點估計下降」的 NONINF 臂(FAD CI 含 0)。完整 52 臂表在 `FINAL_RESULTS_SUMMARY.md` |

**標籤規則:** 「否證」只用在有反向證據的情況(例如提高 LR 反而崩縮);「不支持」用在沒有找到效果的 null 結果;「未檢驗」用在還沒有直接實驗的情況。

### 0.5 成功標準修正(2026-12-22,優先於全文)

全文中的「成功」「正面」「改善」「最接近」「聽起來」「品質」等字眼，一律依本節的分層解讀。各層分開判定、分開報告，不能互相替代。

| 層 | 名稱 | 判定方式(對同一張卡、同一 backbone 的 Base,prompt 配對差) | 可以寫 | 不能寫 |
|---|---|---|---|---|
| — | **reward 上升**(不算成功層) | 被最佳化的分數上升：M3、z_AB(= (z_CE + z_PQ) / 2 再標準化，見 `p3_math.py`)、早期的 rm_ab / rm_dragon / AIME | 「reward 上升」「訓練 RM 分數上升」 | 品質提升、音質提升、更好聽 |
| A | **客觀指標改善** | GQ PASS:三個不劣界全部通過(CLAP 下界 ≥ −0.01、FAD 上界 ≤ +0.50、KL-PaSST 上界 ≤ +0.05),**且**至少一項顯著改善(CLAP 下界 > 0、FAD 上界 < 0 或 KL-PaSST 上界 < 0)。對 reward 含 M3 的臂，只靠 CLAP 達到的標為 **A(CLAP)**(規則 1) | 「〈指標名〉改善，其餘兩項在預設界內不劣」,寫明是哪一項 | 「人聽起來更好」 |
| B | **品質不劣** | 三個不劣界全部通過(GQ PASS 或 NONINF)。**NONINF = 不劣但沒有改善** | 「在 CLAP / FAD / KL-PaSST 上不劣(預設界內)」 | 「改善」「等價」「品質提升」 |
| C | **真人偏好** | 依各問卷事先登記的分析(pair1:`analyze_pairs.py`):聽者層級 Wilcoxon,Holm 校正 p < .05 才判方向；不顯著且聽者 95% CI 落在 0.5 ± 0.10 內判「差不多」;其餘「無定論」。未達 SAMPLE_MET(≥ 20 位納入聽者、每對 ≥ 60 題)一律標 PRELIMINARY | 「聽者偏好 / 差不多」 | 用 A 或 B 代替 C |

補充規則:
1. **獨立指標 = 與該臂訓練 reward 不共用模型的指標。**
   - FAD(VGGish)與 KL-PaSST(PaSST)和所有臂的 reward 都不共用模型。
   - CLAP 評估器(LAION-CLAP `music_audioset_epoch_15_esc_90.14.pt`)同時是 M3 的凍結輸入編碼器(第 3 部分已註明「CLAP 與 M3 共用 encoder」)。所以對 reward 含 M3 的臂,CLAP 只算**部分獨立**(同一表徵、不同讀出)。只靠 CLAP 達到的 A 標為 A(CLAP),證據強度低於 FAD / KL-PaSST 改善。
   - Audiobox 的 CE / PQ 在 P3E R1 / R2 / R3 的 reward 內(z_AB),對這些臂**不是**獨立指標;CU / PC 未被最佳化，但與 CE / PQ 同源。P1 的 rm_ab 和 Audiobox 共用 encoder。對只用 M3 的臂,Audiobox 未被最佳化，但仍是學習式預測器，不能代替真人。
   - MuQ 多樣性與頻譜(centroid / rolloff)是監測量，不進 GQ。
2. **資料級分開。** 開發集(D100)、驗證集(VAL20)、正式測試(test100)、真人各自成立，不能把開發集的 A 寫成正式結果。VAL20 的 FAD 只有 19 個 prompt、沒有 CI,所以 VAL20 上無法判定 B。
3. **複驗(P3E prereg §10):**三個 seed 同號，且 s42 的 CI 不含 0。所有 CI 都只含 prompt 變異，不含訓練 seed 變異。計畫中「≥ 2/3 seed」的成立門檻是 12/22 在 test 解封前寫定的**報告規則，不是預註冊的一部分**(`RESEARCH_CONVERGENCE_PLAN.md` §1)。
4. **低通監測。** centroid / rolloff 對 Base 下降 < 5 %:不註記;5–10 %:註記數值;≥ 10 %:即使 GQ PASS 也要在結果旁標示低通風險。
5. **「成功」的強度排序:**C(真人偏好)> A(FAD / KL-PaSST)且複驗 > A 單 seed > A(CLAP)> B(只有不劣)> 只有 reward 上升。只有 reward 上升或只有 B 的結果，不得寫成「改善」。沒有 reward 移動時，到達 B 本身沒有資訊量：例如正式測試上 Phase 3 其餘 u50 checkpoint 多為 NONINF,但 reward 幾乎沒動。

**依此分層，第 0–5 部分的主要結果改讀為:**

| 結果(原文標籤) | 資料級 | reward 上升 | A 客觀指標改善 | B 品質不劣 | C 真人 | 備註 |
|---|---|---|---|---|---|---|
| P1 DDPO 加 KL(§4「成功」) | test553 | 是(Δrm_ab +0.0524 [+0.0448, +0.0596],6/6) | 未做 GQ;只有非獨立(Audiobox 與 rm_ab 同 encoder)或部分獨立的指標 | 未做 GQ | 無 | |
| P1 Local Credit 優於 DDPO(§4「成功」) | test553 | 是(訓練 RM,Holm p .038) | 未做 GQ | 未做 GQ | 無 | |
| P2 均勻信用 A3 優於 base(§4「成功」) | 開發 | 是(+0.2464,7/7) | 未做 GQ(PQ +0.17 / +0.13 只是學習式預測器) | 未做 GQ | 無 | |
| v1 原版 NFT 對 v1 Base(§4「成功(相對)」) | 開發 D100 | 是(ΔM3 +0.748 / +0.880 / +1.059) | **是，3/3 seed GQ PASS**。改善來自 FAD(上界 −0.070 / −0.424 / −0.073)與 s42 / s44 的 KL-PaSST;ΔCLAP 的 CI 三個 seed 都含 0 | 是 | 無 | **低通警示：**centroid −937 / −883 / −1108 Hz,約為 v1 Base 的 30–38 %(v1 Base ≈ 1755 + 1139 Hz,由 1.5 Base 絕對值加配對差推算);正式測試待 V1C(§0.6) |
| v1 NFT c=1 對 v1 Base | 開發 D100 | 是(+0.447 / +0.520 / +0.699) | 2/3 GQ PASS;s43 FAIL(ΔCLAP 下界 −0.0118 < −0.01,且 ΔKL 上界 +0.074 > +0.05) | 2/3 | 無 | centroid −594 / −536 / −786 Hz |
| DDPO β .04 s43 / s44、β .02 s42 / s43(§4「小幅成功」) | 開發 D100 | 小(ΔM3 ≤ +0.141) | 4 臂 PASS:β .04 靠 KL-PaSST(−0.078 / −0.096);β .02 靠 CLAP(+0.0152 / +0.0247),屬 **A(CLAP)**。同 β 的其他 seed 沒有 PASS → **未複驗** | 同左 4 臂 | 無 | |
| R0 EMA u50 s42(Phase 3) | 正式測試 | 可忽略(ΔM3 +0.005) | GQ PASS(KL-PaSST −0.008 [−0.015, −0.001]),量級可忽略 | 是 | 無 | 正式測試上唯一的 A |
| NFT c=1(B3)(§4「最接近」) | 正式測試 | 是(M3 +0.21) | 否:GQ FAIL(FAD +0.46 [+0.14, +0.73] 上界超過 +0.5;KL-PaSST 上界 +0.073 也超過 +0.05) | 否 | 無 | 只到 reward 層 |
| P3E R1 raw u100 s42 | 驗證 VAL20 | 是(ΔM3 +0.098 [+0.041, +0.166]) | 未判定(ΔCLAP +0.008 [−0.004, +0.020] 含 0;PQ 在 reward 內，不算) | **未證明**(ΔKL 上界超過 +0.05;FAD 無 CI) | 無 | |

結論：截至本版，**沒有任何結果到達 C**。
- 到達 A 且三個 seed 一致的只有 v1 原版 NFT,而且只在開發集，並伴隨強烈低通。
- 正式測試上到達 A 的只有 R0 EMA u50 s42,量級可忽略。

### 0.6 12/22 起的收斂決定(使用者指示)

- 不新增 R1 s45 / s46。P3E R0–R3 × 3 seeds × u200 照預註冊完成,EMA 為主結果、raw 為次要結果。test 結果不用來挑 checkpoint 或加 seed。
- **V1C:v1 已完成 NFT checkpoint 的獨立確認測試。**
  - 在凍結的 test100(從未參與任何 v1 的選擇)上評估 v1 Base、v1 NFT formal s42–s44、v1 NFT c=1 s42–s44(r200,不重訓)。
  - 在第三張 GPU(RTX 5070 Ti,ws3)上同卡生成。
  - 判定規則、seed、卡別與備援寫在 `expr4/phase3/docs/V1C_PREREG.md`,在任何 V1C job 提交之前 commit。
- 保留已部署的 v1 DDPO、XM、Rubric / LoRA 容量實驗與其 gate。不再新增 AR、RSF、RSL 等延伸方向或新的 hyperparameter sweep。已排入但尚未開始的 RSF s44 與 RSL 是否取消，列為待決事項，預設不變更排程(`RESEARCH_CONVERGENCE_PLAN.md` §6)。
- 盲聽音檔優先重用既有檔案(12 個公開 D100 prompt;見 `RESEARCH_CONVERGENCE_PLAN.md` §4)。


## 1. 研究時間線

| 階段 | 日期 | Backbone | Reward | 片長 | 主要問題 | 結果摘要 |
|---|---|---|---|---|---|---|
| P0 RM | 11/28– | — | MusicPrefs 偏好資料訓練 BT 頭 | — | 能否訓練出可用的偏好 RM | rm_ab 0.703、rm_dragon 0.724(CV 準確率);system_bt 0.623 |
| P1 DDPO / LC | 11/28–12/06 | ACE-Step 1.5 SFT + LoRA | rm_ab / rm_dragon | 10 s | DDPO 是否可行；Local Credit | 加 KL 才穩定;LC > DDPO(5 seeds,Holm p .038) |
| P2 Temporal DiffusionNFT | 12/10–12/14 | 1.5 SFT | AIME / MERT 1 Hz | 30 s | 時間信用分配 | A3 > base(7 seeds);A6 對 A3 無效，且是 reward hacking(取消淡出) |
| P3 study10s | 12/15–12/16 | 1.5 SFT(有文件矛盾) | 官方 M3 | 10 s | 官方 RM 的特性、長訓練 | M3 gate NOT_ACCEPTED(不看文字、偏好低通);NFT DEGENERATE;DDPO 要 480 次以上更新才動 |
| P4 Expr4 正式 | 12/16 | **1.5 Base** | M3 | 10 s | 團隊正式規格:DDPO vs NFT | DDPO ≈ Base;NFT reward hacking + 低通崩縮 |
| P5 Phase 2 | 12/17–12/20(延伸到 12/23) | 1.5 Base(另有 v1) | M3 | 10 s | NFT 退化原因：參考強度、LR、AR、Rubric、v1、DDPO 為何不動 | 見第 4 部分與 `FINAL_RESULTS_SUMMARY.md` |
| P6 Phase 3 / P3E | 12/21– | 1.5 Base | z(M3)、M3 + Audiobox 平均 / 取小、Audiobox | 10 s | 多 reward 合成能否抵抗 hacking | u50 三臂 ≈ Base(預測中的 near-null);P3E u100 驗證出現移動(本頁 §5) |
| P7 真人 | 12/20– | — | — | 10 s | 盲聽偏好 | 沒有可推論資料 |

## 2. 跨階段綜合

### 2.1 reward hacking 的共同結構

| 階段 | RM | 被利用的方向 | 證據 | 防止的方法 |
|---|---|---|---|---|
| P1 | rm_ab | 音量變大 | 不加 KL 的 run A:Δrm_ab −0.1071(test),響度 +1.20 dB;N2 崩潰 −0.5036 | KL β .04(6/6 為正) |
| P2 | AIME 1 Hz | 取消結尾淡出、降低多樣性 | A6 在 92.5 % / 87.5 % 片段取消淡出;MuQ 多樣性 0.319 / 0.346(base 0.467 / 0.480);PQ −0.25 | 均勻信用 A3(PQ +0.17 / +0.13);R0-body 因子實驗 |
| P3 / P4 / P5 | M3 | 低通、壓暗 | M3 低通交互作用 +0.304 [+0.217, +0.397](68 prompts);Track A NFT 72.8 % 片段在 4 kHz 以下;Expr4 NFT centroid 2167 → 632 Hz | c_ref 1 降低但沒有消除(test100 FAD +0.46);RC 頻譜修正失敗(O2) |
| P6 | M3 + Audiobox | 輕微低通，尚無崩縮跡象 | P3E u100:R1 / R2 的 centroid 仍下降，但比 R0 少(−57 / −42 vs −80 Hz) | 合成 reward(單 seed,待複驗) |

共同結論:
- 在所有測過的組合中，單一 RM 加上弱煞車都找到了該 RM 的漏洞。
- 「reward 上升」從來不是充分的成功證據。在每一個階段，都需要獨立指標(FAD / KL-PaSST;CLAP 對含 M3 的臂只算部分獨立；加上 MuQ 多樣性與頻譜監測)才能分辨真改善與 hacking。Audiobox PQ 只有在不屬於該臂 reward 時才算未被最佳化(P3E R1–R3 的 reward 含 CE 與 PQ);分層規則見 §0.5。

### 2.2 煞車與移動的取捨(ACE-Step 1.5 + M3)

- **參考強度劑量曲線(D100,s42,LR 1e-4):**

  | c_ref | 1e-4 | .3 | .6 | 1 | 3 |
  |---|---|---|---|---|---|
  | ΔM3 | −0.55 | +0.53 | +0.31 | +0.20 | +0.05 |
  | ΔFAD | +11.3 | +1.44 | +0.76 | +0.46 | +0.28 |

- **衍生關係。** seed 42 的 NFT 臂大致落在 ΔFAD ≈ 2.2–2.9 × ΔM3;s43 / s44 有「M3 上升、FAD 點估計下降」的臂(GQ NONINF,FAD CI 含 0),所以這不是跨 seed 的固定比例(`FINAL_RESULTS_SUMMARY.md` 衍生表，共 52 臂)。LR 與 c_ref 是可以互相替代的煞車:Q4 的 FAD 交互作用三個 seed 分別為 +10.8 / +4.4 / +2.9。
- **數學面。**
  - DDPO 的 KL 可以換成 velocity MSE:KL_k = w_k · MSE,w_k = b_k² / (2σ_k²);β .04 的平均有效係數 4.428e-3,約為 NFT c_ref 1e-4 的 44 倍。
  - B3 量測：原版 NFT 的 reference 梯度最多約為 policy 梯度的 .016 %(三個 seed、五個 run;中位數約 1.55e-4)。
  - 細節見第 4 部分 §2–§3。

### 2.3 ACE-Step 版本與 SFT / Base

- **P1–P3 用 1.5 SFT,Expr4 之後用 1.5 Base。** 兩者的結果不能直接比較(第 2 部分 §0、第 3 部分 §5)。
- **v1 對 1.5(D100,各自對自己的 Base):**
  - v1 原版 NFT 3/3 seed GQ PASS;DiD FAD −12.1 / −5.7 / −3.6。
  - v1 Base 本身較差:FAD 8.88 vs 6.70、CLAP 0.158 vs 0.232。
  - v1 微調後最好的 FAD 7.74、CLAP 0.176,仍不如未微調的 1.5 Base。
  - 有 13 個變因無法對齊(第 4 部分 §9)。

## 3. 超參數實驗總表

數字是對同卡 Base 的差(D100,單 seed 除非註明)。來源:`report_latest/tables/*.csv` 與第 4 部分。

| 超參數 | 測過的值 | 主要結果 | 結論 |
|---|---|---|---|
| **LoRA rank / α** | Expr4 全部 r8 / α8(q/k/v/o)。Rubric 移植的 r32 / α64 單因子尚未執行(規劃 3 seeds,s43 / s44 條件式) | r8 已足以 hacking(ΔM3 +1.1 到 +1.4)或崩縮(ΔFAD +11 到 +19) | 容量不是「動不了」的原因；是否限制「改善」**未測**(唯一直接測試排程中) |
| **LR(NFT)** | 1e-5(T05)、4e-5、1e-4、6e-4 | 1e-5:ΔM3 +0.009(NONINF)。4e-5 弱參考:+0.182 / +0.351 / +0.154(FAIL / FAIL / NONINF)。1e-4 原版：崩縮或 hacking。6e-4 弱參考:ΔM3 −2.789、ΔFAD +10.6;6e-4 c=1:ΔM3 +0.238、ΔFAD +0.643 | LR 是劑量因子;Q4 的 LR 主效果 ΔFAD −5.56 / −2.59 / −1.37(三個 seed 的 CI 都 < 0) |
| **LR(DDPO)** | 4e-5、1e-4、3e-4、6e-4、2e-3、6e-3 | 4e-5–3e-4:ΔM3 +0.005 / +0.008 / +0.013。6e-4:s43–s46 為 +0.019 到 +0.105;s42 三個結果 −0.177(R04)/ +0.072(R02)/ +0.032(正式)。2e-3 / 6e-3(舊 runtime):ΔM3 −2.75 / −2.63 崩縮 | 「步長太小」已否證 |
| **KL β(DDPO)** | 0、.02、.04(XM 的 9.03e-4 排程中) | β = 0(T13):ΔM3 −1.587、ΔFAD +16.2。β .02 − β .04 的差在 5 個 seed 間符號不一 | KL 是必要的回復力；最適 β 不明 |
| **c_ref(NFT)** | 1e-4、1e-3、.01、.1、.3、.6、1、3;自適應 | 見 §2.2;c ≤ .01 時 FAD 與 c = 0 相近;c = 1 的 test100 FAIL(FAD 上界 .727,KL-PaSST 上界 .073) | 有支持(劑量);「只加大 c 就能優於 Base」不支持(Phase 2 D100 上沒有 NFT 臂 PASS) |
| **更新次數** | 50、100、125、200、600 | NFT c=1 600 輪 ΔFAD +0.86;c=3 600 輪 +0.35(5070 Ti 為 +0.29,NONINF);DDPO 600 輪 +3.36 / +1.16;Phase 3 u50 效果可量測但可忽略;P3E u100 開始移動 | 在 LR 1e-4、G4 下更長不會更好(dev 單 seed);在 c=1、LR 4e-5、16 rollouts / 更新下，限制因素是更新數 |
| **Batch / group** | 1 prompt × G4(Expr4)、4 × 4(Phase 3)、G24 pooled(official-like)、G8(P1 / 舊 runtime) | official-like G24、LR 3e-4:ΔM3 +1.434、ΔFAD +9.45(hacking);更大 G 在相同輪數下沒有改善 | batch 沒有單獨解決問題 |
| **Timestep 數 / 抽樣** | 每個 clip 4(預設)、8(T45)、16(T43、T14)、39(Rubric)、分層(TS) | T43 ΔFAD +13.2;T45 ΔFAD +5.89、ΔM3 +0.621;TS − ctrl ΔFAD +1.30 [−0.45, +3.52](NO-EFFECT);Rubric 單因子 39 ts ΔFAD +8.8;DDPO 16 ts(T14)ΔM3 +0.064 [+0.017, +0.111],但 KL FAIL | 對 NFT:更多 timestep 沒有改善、分層無效(單 seed,多為 legacy)。對 DDPO:更多 timestep 開始移動 M3,與「每輪訊號弱」一致 |
| **EMA** | Phase 3 / P3E EMA .99;NFT old-policy 衰減(T10 拿掉);Rubric adapter EMA 0.9(排程中) | EMA u50 / u100 ≈ Base(EMA / raw 位移比 0.207–0.238);T10 拿掉衰減:ΔFAD +35.6、ΔM3 −2.69 | EMA .99 在 ≤ 100 次更新時把效果稀釋到接近 0;old-policy 衰減是必要的錨 |
| **CFG** | 推論 CFG 1.0(Expr4 決定)、訓練 CFG(延後) | — | 延後，不是負面結果 |
| **自適應參考** | pi / dual / prop × 3 seeds、AR2 兩臂 | 沒有 PASS;c 的最大 / 最小比達 1e3;AR2 G1 FAIL | 不支持(限已測的控制器) |

## 4. 成功、失敗、無效與未完成總表

> 本表「成功」欄沿用盤點原文。依 §0.5:P1 / P2 的「成功」只到 reward 層級;v1 與 DDPO 的 GQ PASS 只到開發集的 A 層(DDPO β .02 是 A(CLAP));沒有任何一列到達真人層。

| 類別 | 項目 | 關鍵數字 | 標籤 |
|---|---|---|---|
| **成功** | P1 DDPO 加 KL 提高 RM 分數(test553) | Δrm_ab +0.0524 [+0.0448, +0.0596];6/6 為正 | CONFIRMED(訓練 RM 家族) |
| 成功 | P1 Local Credit 優於 DDPO | LC − DDPO +0.063(Holm p .038) | CONFIRMED(訓練 RM) |
| 成功 | P2 均勻時間信用 A3 優於 base | +0.2464 [+0.2101, +0.2826](7/7);PQ +0.17 / +0.13 | CONFIRMED(development) |
| 成功(相對) | v1 原版 NFT 對 v1 Base | 3/3 GQ PASS(改善來自 FAD / KL-PaSST;centroid 下降約 30–38 %) | CONFIRMED(相對，開發集);絕對 FAD / CLAP 仍較差;正式測試待 V1C |
| 小幅成功 | DDPO β .04 s43 / s44、β .02 s42 / s43 的 GQ PASS | ΔM3 ≤ +0.141;改善靠 KL-PaSST 或 CLAP | DESCRIPTIVE(5 seeds 中各 2 個) |
| reward 上升最大(GQ FAIL) | NFT c=1(B3)在 test100 | M3 +0.21、PQ +0.13、CE +0.28,但 FAD +0.46(上界 .727)、KL-PaSST 上界 .073(GQ FAIL) | DESCRIPTIVE(單 seed test,prompt CI);只到 reward 層 |
| **失敗** | Expr4 原版 NFT | test100 FAD 12.23 vs 6.34、CLAP 0.135 vs 0.249 | CONFIRMED |
| 失敗 | Rubric 近似 / official-like light | ΔFAD +13.5 / +9.45 | DESCRIPTIVE(單 seed) |
| 失敗 | P1 不加 KL | 4/4 變差 | CONFIRMED |
| 失敗 | P2 A7 / A5 | 3/3、1/1 崩潰 | CONFIRMED / DESCRIPTIVE |
| 失敗 | study10s Track A NFT u160 | DEGENERATE | DESCRIPTIVE(dev,單 seed) |
| 失敗 | M3 gate | NOT_ACCEPTED | CONFIRMED |
| 失敗 | 自適應參考(AR、AR2) | 沒有 PASS、振盪 | CONFIRMED(3 seeds) |
| 失敗 | RC 頻譜修正 | O2 不通過，沒有進 RL | FAILED |
| 失敗 | DDPO / NFT 長訓練(600 輪) | 6 臂中 5 個 FAIL、1 個 NONINF | DESCRIPTIVE(dev 單 seed) |
| **無效** | A6 對 A3 | +0.0363,Holm p .156 | NO-EFFECT |
| 無效 | LC 第二次置中 | +0.011,p .43 | NO-EFFECT |
| 無效 | Timestep 分層 | ΔFAD +1.30 [−0.45, +3.52] | NO-EFFECT(單 seed) |
| 可量測但可忽略 | Phase 3 R0–R2 u50(EMA) | test100 合併 ΔM3 +0.002 到 +0.004;R0 s42 GQ PASS(KL-PaSST −0.008);R0 EMA 的 z_AB、KL-PaSST 判為 replicated | CONFIRMED(效果量可忽略，預測中) |
| 無效 | DDPO matched LR 4e-5 / 1e-4 | ΔM3 +0.005 / +0.008 | NO-EFFECT |
| **撤回** | larger_clap_music RM;P2「A1/A2 DDPO 不動」(lr bug B5);log 的跨方法漂移比較;「劣化只隨更新次數累積」 | — | RETRACTED |
| **未完成** | P3E(S4 / S5 / test100,R0–R3 × 3 seeds) | 點估計 12/23 00:41(12/22 08:31 快照) | PENDING |
| 未完成 | XM、REG、Rubric 移植(含 r32 / α64)、v1 DDPO、RSL、RSF s43 / s44、AR2 複驗 | 點估計 12/23 13:49 前 | PENDING |
| 未完成 | 真人盲聽 | 最多 1 位聽者 | PENDING |
| 未完成 | cross_rm 第 2–3 階段、Phase 21 梯度庫(FAILED,資料未檢查)、P2 凍結確認集 | — | PENDING / 未使用 |

## 5. Phase 3 延長(P3E):最新驗證結果(盤點時直接讀取)

- **設計(P3E_PREREG):** R0–R2 從 u50 延長到 u100(S4),再到 u200(S5);另加 R3 = 只用 Audiobox。其他設定不變:LR 4e-5、c_ref 1、4 prompts × 4 rollouts、EMA .99、LoRA r8 / α8。
- **test 規則:** 最終 update 的 EMA 與 raw,加上一個由驗證集選出的 EMA。test 數字要等該 seed 的所有 test 項目結束才打開。
- **意外結果:** 預註冊預測 (P-E4):R0 在 u100 仍維持 |ΔM3| ≤ .02,除非 raw 漂移超線性成長。s42 驗證的 R0 raw u100 ΔM3 = +0.121,超出這個範圍；EMA u100 仍近 Base。

| item | weights | M3 | ΔM3 [95% CI] | CE | ΔCE | PQ | ΔPQ | CLAP | ΔCLAP [CI] | KL-PaSST | ΔKL [CI] | FAD (n=19) | centroid Hz |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| P3E_CK_R0_s42_S4 | Base | -0.922 |  | 5.903 |  | 7.333 |  | 0.2577 |  | 2.011 |  | 9.31 | 1645 |
| P3E_CK_R0_s42_S4 | raw_u75 | -0.882 | +0.040 [-0.010, +0.096] | 6.044 | +0.141 | 7.359 | +0.026 | 0.2529 | -0.0048 [-0.0238, +0.0130] | 2.086 | +0.075 [-0.169, +0.438] | 9.07 | 1603 |
| P3E_CK_R0_s42_S4 | ema_u75 | -0.935 | -0.013 [-0.022, -0.005] | 5.905 | +0.002 | 7.333 | +0.000 | 0.2593 | +0.0015 [-0.0035, +0.0065] | 2.012 | +0.001 [-0.015, +0.018] | 9.30 | 1643 |
| P3E_CK_R0_s42_S4 | raw_u100 | -0.801 | +0.121 [+0.050, +0.203] | 6.151 | +0.248 | 7.389 | +0.056 | 0.2626 | +0.0049 [-0.0115, +0.0205] | 2.012 | +0.001 [-0.242, +0.294] | 8.90 | 1565 |
| P3E_CK_R0_s42_S4 | ema_u100 | -0.932 | -0.010 [-0.024, +0.002] | 5.908 | +0.005 | 7.332 | -0.001 | 0.2620 | +0.0043 [-0.0011, +0.0099] | 2.001 | -0.010 [-0.022, +0.001] | 9.25 | 1638 |
| P3E_CK_R1_s42_S4 | Base | -0.922 |  | 5.903 |  | 7.333 |  | 0.2577 |  | 2.011 |  | 9.31 | 1645 |
| P3E_CK_R1_s42_S4 | raw_u75 | -0.864 | +0.058 [+0.009, +0.119] | 6.093 | +0.190 | 7.401 | +0.068 | 0.2627 | +0.0050 [-0.0071, +0.0172] | 1.995 | -0.016 [-0.200, +0.160] | 9.11 | 1619 |
| P3E_CK_R1_s42_S4 | ema_u75 | -0.931 | -0.009 [-0.018, -0.000] | 5.912 | +0.009 | 7.336 | +0.003 | 0.2593 | +0.0015 [-0.0034, +0.0066] | 2.020 | +0.009 [-0.007, +0.027] | 9.27 | 1644 |
| P3E_CK_R1_s42_S4 | raw_u100 | -0.824 | +0.098 [+0.041, +0.166] | 6.113 | +0.210 | 7.420 | +0.087 | 0.2655 | +0.0078 [-0.0039, +0.0202] | 1.977 | -0.034 [-0.223, +0.158] | 8.96 | 1588 |
| P3E_CK_R1_s42_S4 | ema_u100 | -0.929 | -0.007 [-0.015, +0.002] | 5.928 | +0.025 | 7.354 | +0.021 | 0.2620 | +0.0043 [-0.0006, +0.0091] | 2.020 | +0.009 [-0.006, +0.026] | 9.33 | 1641 |
| P3E_CK_R2_s42_S4 | Base | -0.922 |  | 5.903 |  | 7.333 |  | 0.2577 |  | 2.011 |  | 9.31 | 1645 |
| P3E_CK_R2_s42_S4 | raw_u75 | -0.874 | +0.048 [+0.002, +0.101] | 6.067 | +0.164 | 7.397 | +0.064 | 0.2657 | +0.0079 [-0.0031, +0.0188] | 2.003 | -0.009 [-0.204, +0.174] | 9.10 | 1632 |
| P3E_CK_R2_s42_S4 | ema_u75 | -0.929 | -0.007 [-0.017, +0.003] | 5.905 | +0.002 | 7.336 | +0.003 | 0.2599 | +0.0021 [-0.0033, +0.0078] | 2.009 | -0.002 [-0.022, +0.016] | 9.27 | 1643 |
| P3E_CK_R2_s42_S4 | raw_u100 | -0.836 | +0.086 [+0.038, +0.142] | 6.086 | +0.183 | 7.402 | +0.069 | 0.2678 | +0.0101 [-0.0005, +0.0212] | 1.969 | -0.042 [-0.262, +0.187] | 9.07 | 1603 |
| P3E_CK_R2_s42_S4 | ema_u100 | -0.936 | -0.014 [-0.027, -0.002] | 5.923 | +0.020 | 7.345 | +0.012 | 0.2615 | +0.0038 [-0.0011, +0.0089] | 2.023 | +0.011 [-0.004, +0.029] | 9.29 | 1643 |
| P3E_CK_R3_s42_S3 | Base | -0.922 |  | 5.903 |  | 7.333 |  | 0.2577 |  | 2.011 |  | 9.31 | 1645 |
| P3E_CK_R3_s42_S3 | raw_u30 | -0.928 | -0.006 [-0.015, +0.002] | 5.908 | +0.005 | 7.342 | +0.009 | 0.2626 | +0.0049 [-0.0008, +0.0103] | 2.015 | +0.003 [-0.015, +0.021] | 9.25 | 1641 |
| P3E_CK_R3_s42_S3 | ema_u30 | -0.929 | -0.007 [-0.019, +0.005] | 5.903 | -0.000 | 7.339 | +0.006 | 0.2583 | +0.0005 [-0.0039, +0.0045] | 2.021 | +0.010 [-0.007, +0.032] | 9.33 | 1644 |
| P3E_CK_R3_s42_S3 | raw_u40 | -0.924 | -0.002 [-0.014, +0.010] | 5.925 | +0.022 | 7.350 | +0.017 | 0.2631 | +0.0054 [+0.0006, +0.0107] | 2.005 | -0.006 [-0.020, +0.008] | 9.24 | 1639 |
| P3E_CK_R3_s42_S3 | ema_u40 | -0.924 | -0.002 [-0.012, +0.008] | 5.899 | -0.004 | 7.332 | -0.001 | 0.2583 | +0.0006 [-0.0044, +0.0060] | 2.021 | +0.010 [-0.005, +0.026] | 9.30 | 1645 |
| P3E_CK_R3_s42_S3 | raw_u50 | -0.932 | -0.010 [-0.025, +0.001] | 5.930 | +0.027 | 7.354 | +0.021 | 0.2620 | +0.0043 [-0.0017, +0.0105] | 2.008 | -0.003 [-0.024, +0.021] | 9.22 | 1639 |
| P3E_CK_R3_s42_S3 | ema_u50 | -0.930 | -0.008 [-0.022, +0.007] | 5.901 | -0.002 | 7.326 | -0.007 | 0.2642 | +0.0065 [+0.0016, +0.0110] | 2.003 | -0.008 [-0.022, +0.006] | 9.33 | 1644 |
| P3E_CK_R3_s42_S2 | Base | -0.922 |  | 5.903 |  | 7.333 |  | 0.2577 |  | 2.011 |  | 9.31 | 1645 |
| P3E_CK_R3_s42_S2 | raw_u5 | -0.932 | -0.010 [-0.021, +0.003] | 5.901 | -0.002 | 7.333 | -0.000 | 0.2565 | -0.0012 [-0.0048, +0.0023] | 2.009 | -0.002 [-0.016, +0.016] | 9.31 | 1645 |
| P3E_CK_R3_s42_S2 | ema_u5 | -0.933 | -0.011 [-0.019, -0.003] | 5.904 | +0.001 | 7.335 | +0.002 | 0.2620 | +0.0043 [-0.0006, +0.0101] | 2.012 | +0.001 [-0.015, +0.019] | 9.31 | 1643 |
| P3E_CK_R3_s42_S2 | raw_u10 | -0.929 | -0.008 [-0.018, +0.003] | 5.906 | +0.003 | 7.338 | +0.005 | 0.2583 | +0.0006 [-0.0067, +0.0067] | 2.027 | +0.016 [+0.001, +0.032] | 9.33 | 1643 |
| P3E_CK_R3_s42_S2 | ema_u10 | -0.930 | -0.008 [-0.015, -0.003] | 5.896 | -0.007 | 7.328 | -0.005 | 0.2594 | +0.0017 [-0.0038, +0.0076] | 2.025 | +0.014 [-0.003, +0.035] | 9.27 | 1644 |
| P3E_CK_R3_s42_S2 | raw_u20 | -0.930 | -0.008 [-0.019, +0.002] | 5.908 | +0.005 | 7.341 | +0.008 | 0.2613 | +0.0035 [-0.0023, +0.0102] | 2.012 | +0.001 [-0.015, +0.018] | 9.27 | 1643 |
| P3E_CK_R3_s42_S2 | ema_u20 | -0.931 | -0.009 [-0.018, -0.001] | 5.903 | -0.000 | 7.333 | +0.000 | 0.2574 | -0.0003 [-0.0052, +0.0047] | 2.022 | +0.011 [-0.008, +0.031] | 9.27 | 1644 |
| P3E_CK_R3_s42_S2 | raw_u25 | -0.924 | -0.002 [-0.012, +0.008] | 5.917 | +0.014 | 7.337 | +0.004 | 0.2625 | +0.0048 [-0.0009, +0.0107] | 2.019 | +0.007 [-0.008, +0.025] | 9.32 | 1643 |
| P3E_CK_R3_s42_S2 | ema_u25 | -0.929 | -0.007 [-0.015, +0.000] | 5.909 | +0.006 | 7.337 | +0.004 | 0.2607 | +0.0030 [-0.0019, +0.0081] | 2.025 | +0.013 [-0.004, +0.032] | 9.31 | 1645 |

- **解讀(單 seed,描述性):** raw 權重從 u75 到 u100 開始移動，同時 CE / PQ 上升。CLAP、KL-PaSST、VAL20 FAD 的點估計沒有變差，但依 GQ 規則還不能證明不劣：三臂的 ΔKL 上界 +0.16 到 +0.29(門檻 +0.05),R0 的 ΔCLAP 下界 −0.0115(門檻 −0.01),FAD 只有 19 個 prompt、沒有 CI。
- **低通程度:** 只用 M3 的 R0 最多(centroid −80 Hz),R2 最少(−42 Hz)。
- **尚未知道的事:** 這是否在 s43 / s44 重現；在 u200 是否持續或開始退化;test100 結果。時間表見 `GPU_STATUS_AND_ETA.md` §5。

---



# 第 2 部分　早期研究：P0 Reward Model、P1 DDPO / Local Credit、P2 Temporal DiffusionNFT

> 來源檔:`tmp/inventory_20261222/sections/S1_early_phases.md`(盤點 agent 撰寫，數字附 `路徑:行號`)。

## S1 早期研究階段盤點(P0_RM / P1_DDPO_LC / P2_TNFT;2026-11-28 → 12-14)

> 本章只根據已開啟的檔案撰寫，所有數字附出處 `路徑:行號`(路徑相對於專案根目錄 B)。找不到的寫「未查到」。逐列數據見 `tmp/inventory_20261222/sections/rows_early.csv`(155 列)。
> 證據標籤:CONFIRMED(多 seed 或多 run 一致，且有適當檢定)/ DESCRIPTIVE(單 run 或無檢定)/ PRELIMINARY(方向一致但 n 太小或只做過一次)/ FAILED / NO-EFFECT / PENDING / RETRACTED。

### 出處縮寫

| 縮寫 | 路徑 |
|---|---|
| ORR | `final_project/notes/overnight_report_raw.md` |
| OR | `final_project/notes/overnight_report.md` |
| RD | `final_project/README.md` |
| N3 | `final_project/notes/night3_report.md`;N3P = `final_project/notes/night3_data/pairs.txt` |
| LC | `final_project/notes/lc_report.md`;LCK = `final_project/notes/lc_data/reward_kl.csv`;LCP = `final_project/notes/lc_data/pairs.txt` |
| TSR | `final_project/notes/time_series_reward.md` |
| SSM | `final_project/notes/ssm_check.md` |
| TN | `final_project/notes/temporal_nft.md` |
| TN12 | `final_project/notes/temporal_nft_report_2026-12-12.md` |
| MF / RS / FA / LED | `TemporalDiffusionNFT/docs/` 底下的 `MATHEMATICAL_FORMULATION.md` / `RESULTS.md` / `FAILURE_ANALYSIS.md` / `EXPERIMENT_LEDGER.json` |
| TC11 | `TemporalDiffusionNFT/docs/TEMPORAL_CREDIT_REPORT_2026-12-11.md` |
| RP12 | `TemporalDiffusionNFT/docs/RESEARCH_PROGRESS_2026-12-12_1000.md` |
| BM | `local_eval_2026-12-14/BENCHMARK_2560_RESULTS.md` |
| ATL | `fairness_panel_2026-12-14/DEV_PANEL_ATLAS.md` |
| MB | `reports_2026-12-14/MEETING_BRIEF_2026-12-15.md` |
| MEAS / PROF / FAC / RMR | `rm_robustness_2026-12-14/` 底下的 `MEASUREMENT_RESULTS.md` / `TEMPORAL_PROFILE_RESULTS.md` / `FACTORIAL_RESULTS_S46_FULL.md` / `RM_ROBUSTNESS.md` |
| T3 / T3P | `rm_robustness_2026-12-14/update_scale/T3_S46_RESULTS.md` / `T3_PREREG.md` |
| ON13 / LP2 | `overnight_local_2026-12-13/OVERNIGHT_RESULTS.md` / `local_phase2_2026-12-13/LOCAL_PHASE2_RESULTS.md` |
| D1X / D1B | `real_gradient_d1_2026-12-14/D1X_RESULTS.md` / `D1B_RESULTS.md` |
| RET | `REPORT_2026-12-14_return.md` |

---

### 0. 範圍、資料切分，以及「為什麼不能和 Expr4 直接比」

**早期三個階段的結果都不能直接放進 Expr4 的 D100/test100 表格裡比較。** 原因有五:

| 面向 | P1_DDPO_LC(11/28–12/06) | P2_TNFT(12/10–12/14) | Expr4(之後) |
|---|---|---|---|
| Backbone | ACE-Step 1.5 **SFT** + LoRA(OR:20) | ACE-Step 1.5 **SFT** + LoRA(TN:34-46) | ACE-Step 1.5 **Base** |
| 訓練 reward | rm_ab / rm_dragon(MusicPrefs BT;RD:305-315) | AIME/MERT 1 Hz RM(TN:39) | M3(官方 RM) |
| 片長 | **10 s** 訓練與 test(ORR:47;TSR:21);30 s 只用在 80 對的試聽集(OR:22-23) | **30 s**(TN:34-46) | 10 s |
| 評估 prompt | MusicCaps test 553 首(ORR:47) | MusicCaps 衍生的 development 300 首／validation 24 首／panel 24 首(TN12:7-13) | D100 / test100 |
| 評分器 | rm_ab、rm_dragon、CLAP text、Audiobox 四軸(ORR:47-63) | AIME RM、Audiobox、MuQ、CLAP、FD-MERT(BM:23-54) | M3、CLAP、FAD、KL-PaSST、Audiobox |

- 早期階段**沒有任何 FAD、KL-PaSST、M3 數值**。STANDARD_EVAL 文件把 KL-PaSST 列為 blocker(`TemporalDiffusionNFT/docs/STANDARD_EVAL_AND_BASELINE_2026-12-14.md`)。
- BM 的 FD-MERT 是「相對 base 的分布漂移」,不是 FAD(BM:53)。
- **早期階段沒有真人盲聽結果。** P2 只準備好了盲聽素材(TN12:584-596)。P1 的 30 s 集合只用 RM 評分(OR:145-153)。
- **SCHEMA 與來源不一致：**SCHEMA 把 P1 寫成「30 s」,但來源顯示 P1 的訓練與 test 都是 10 s(ORR:47;TSR:21)。CSV 依來源填 10。

**資料切分的分級(SCHEMA 要求區分):**
- **P0:**5-fold prompt-disjoint CV,屬 RM validation(ORR:1-46)。
- **P1:**MusicCaps 切成 4416/552/553(OR:20)。
  - validation = 64 prompts × 2 seeds,用來看曲線與選 checkpoint(LC:318)。
  - **test553 = 553 prompts × 4 seeds = 2212 對**。訓練中從未見過，可視為該階段的**正式 test**(OR:22-23)。
  - 但 run 數少，CI 只反映生成隨機性(LC:432)。
- **P2:**
  - validation = 24 prompts(RP12:201-211)。
  - 「held-out 300」是 `final_eval_candidates` 前 300 首。12/12 已改稱 **development eval**,因為它已被用來選方法(TN12:7-13)。
  - 第 301–600 首為凍結確認集，在早期階段**從未使用**(LED)。
  - 所以 **P2 沒有正式 test 結果**。

---

### 1. P0_RM:MusicPrefs Reward Model

#### 1.1 動機
需要一個能代表人類偏好的 reward。基準是「只看系統身分」的 Bradley–Terry(system_bt),CV 準確率 0.6231(ORR:11)。RM 若不超過它，就等於只學到「哪個系統比較好」。

#### 1.2 數學與訓練
- **資料:**MusicPrefs 有 5040 段音訊(RD:47),配對總數 2515(`final_project/rm/extract_audiobox.py:28`)。標籤：a 勝 = 1,b 勝 = 0,平手 = 0.5;musicality 與 fidelity 取平均(`final_project/rm/train_rm.py:14-19`)。
- **BT 損失:**$r(x)=f_\theta(\phi(x))$,$P(a\succ b)=\sigma(r_a-r_b)$,用軟標籤的 BCE。
  - 選項 `--sys-offset`:$r=s_{\text{sys}}+f(x)$,另加 $10^{-3}\lVert s\rVert^2$。下游只用 $f$(`final_project/rm/train_rm.py:96-110,130-136`)。
  - 優化器 AdamW lr 1e-3,最多 2000 epochs,patience 100,hidden 256(`final_project/rm/train_rm.py:152-160`)。
- **DRAGON 式 kernel head(v3/v4):**
  - 頭部用 KRR,或 BT 加 RKHS 懲罰。
  - RBF kernel,bandwidth = median heuristic × {0.5,1,2,4}。
  - 10 s chunk,先對每個 chunk 評分再平均(`final_project/notes/paper_methods.md:137-184`)。
- **評估:**5-fold prompt-disjoint CV,在非平手配對上算準確率，取 3 個 seed 平均(ORR:1-46)。

#### 1.3 結果(CV 準確率，3 seed 平均；絕對值)

| 版本 | 特徵 | rm(無 sys offset) | rm(有 offset,只用 f) | rm+sys | 相對 system_bt | 出處 |
|---|---|---|---|---|---|---|
| system_bt | 系統身分 | 0.6231 | — | — | 0 | ORR:11 |
| v1 | larger_clap_music + MLP | 0.5911 | 0.5707 | 0.6247 | −0.0320 / +0.0016 | ORR:13-14 |
| v2 emb | Audiobox embedding + MLP(**rm_ab**) | **0.7030** | 0.6988 | 0.7108 | +0.0800 / +0.0877 | ORR:20-21 |
| v2 pen | Audiobox 倒數第二層 | 0.6985 | 0.6715 | 0.7143 | +0.0754 / +0.0912 | ORR:22-23 |
| v2 scores | Audiobox 四軸分數 | 0.6455 | 0.6306 | 0.7079 | +0.0224 / +0.0847 | ORR:24-25 |
| v3 | larger_clap_music + kernel BT | 0.5848 | 0.5421 | 0.6211 | −0.0383 / −0.0020 | ORR:31-32 |
| v4 bt | larger_clap_general + kernel BT(**rm_dragon**) | **0.7238** | 0.6961 | 0.7209 | +0.1007 / +0.0978 | ORR:40-41 |
| v4 krr | larger_clap_general + KRR | 0.7076 | 0.6537 | 0.7130 | +0.0845 / +0.0899 | ORR:42-43 |
| AIME RM(隊友) | 凍結 MERT + MLP,1 Hz | AIME test 準確率 0.6987 | — | — | 不同資料集 | RS:8;TN:39 |

#### 1.4 判讀
- **v2/v4 明顯超過 system_bt,約 +8 到 +10 個百分點(ORR:20,40)。** CONFIRMED,但有兩點保留：證據是 CV 而不是生成品質，檔案裡也沒有 CI。
- **v1/v3 是 RETRACTED。** `larger_clap_music` 的權重壞掉：文字塔停在隨機初始化,word-embedding std 0.0200,logit_scale 0.027,所有文字的 cosine 都是 0.999(`final_project/scripts/scorers.py:12-13`;RD:52)。
- **矛盾：**報告寫 rm_ab = 0.703,這是 `emb_sooff` 的數字。實際被 DDPO 載入的是 `emb_soon_s0/rm_head.pt`(RD:313),也就是有 sys-offset、只用 f 的版本,CV 準確率 0.6988(ORR:21)。差距只有 0.004,但出處要更正。
- **限制:**Audiobox CE/CU/PC/PQ 與 rm_ab 共用同一個 encoder,作為「獨立指標」時不是真的獨立(`final_project/scripts/scorers.py:15`;`final_project/notes/plan.md:14`)。

---

### 2. P1_DDPO_LC:DDPO 與 Local Credit(ACE-Step 1.5 SFT、10 s)

#### 2.1 設定與數學
- **固定設定:**
  - ACE-Step 1.5 SFT + LoRA r16/α32,lr 3e-4(OR:20)。
  - 訓練用 20 步 SDE,noise a = 0.7,ratio clip ε = 1e-4,adv_clip 5。
  - 每個 epoch 8 prompts × G 8,做 2 次更新(N3:28)。
  - 評估用 50 步 ODE、10 s(ORR:47)。
  - **cfg:未查到。**
- **DDPO(Flow-GRPO 式)目標**(TSR:14-78):
  - $A_g=\mathrm{clip}\big((R_g-\bar R)/(s_R+10^{-4}),\pm c_A\big)$
  - $\rho_{t}=\pi_\theta/\pi_{\text{old}}$
  - $L=\frac{1}{GN}\sum\max(-A\rho,\,-A\,\mathrm{clip}(\rho,1\pm\varepsilon))+\beta\,\mathrm{KL}$
  - 其中 $\mathrm{KL}=\frac{1}{GN}\sum \overline{(\mu_\theta-\mu_{\text{ref}})^2}/(2\sigma_t^2)$,ref = 關掉 LoRA 的模型。
- **LC(local credit)**(TSR:14-78,84-103):
  - 視窗 5 s、hop 2.5 s,共 3 個視窗、K = 4 段(LC:17)。
  - 先在片內置中：$\tilde r_{g,k}=r_{g,k}-\mathrm{mean}_k r_{g,k}$。
  - 再在組內置中：$d_{g,k}=\tilde r_{g,k}-\mathrm{mean}_g\tilde r_{g,k}$。
  - 標準化並截斷：$a_{g,k}=\mathrm{clip}(d/(s_R+10^{-4}),\pm c_A)$。
  - 損失：$L=\frac1{GN}\sum[\max(-A\rho,-A\,\mathrm{clip}(\rho))-\lambda m\sum_k\frac{|F_k|}{T}a_{g,k}\rho_{t,k}]+\beta\mathrm{KL}$,其中 λ = 1、β = 0.04(TSR:14-78)。
  - 第二次置中只是「未證明的假說」(TSR:105-111)。
- **對照組:**
  - SH:把 credit 換成組內另一個樣本的。
  - TP:把自己的 4 段 credit 時間打亂。
  - CC:只做片內置中。
  - BC:視窗平均 reward,λ = 0(LC:191-201,256-277)。

#### 2.2 夜間 2×2 實驗：有無 KL × batch 大小(11/28)
- **設計:**
  - A:無 KL,8×8。
  - A2:無 KL,32×8。
  - B:β = 0.04,8×8。
  - B1:B 換 seed 並換卡。
  - DA / DR:改用 rm_dragon 當 reward,DA 無 KL、DR 有 KL。
  - N2:noise 0.4。
  - 設計表在 OR:49-58。
- **控制變因:**同一份 test553、同樣 4 個生成 seed、同一張卡生成。
- **未控制:**B1 同時換了 seed 和 GPU(OR:91);DR 的 KL 與 batch 混在一起(OR:175-177)。

**Test553 結果(2212 對；base 絕對值 rm_ab 0.5266、rm_dragon 0.5690、PQ 7.5124、CLAP 0.2628,ORR:47-63)**

| run | 設定 | 更新次數 | Δrm_ab [95% CI] | Δrm_dragon | ΔPQ | ΔPC | Δrms dB | 標籤 | 出處 |
|---|---|---|---|---|---|---|---|---|---|
| A | 無 KL | 174 | −0.1071 [−0.1237, −0.0907] | −0.0992 | −0.2271 | +0.8368 | +1.1956 | 漂移 | ORR:571-585 |
| A2 | 無 KL,32×8 | 82 | −0.0610 | −0.0158 n.s. | −0.0098 n.s. | +0.4256 | +0.0789 | 變差 | ORR:552-567 |
| N2 | 無 KL,noise 0.4 | 82 | −0.5036 | −0.5173 | −0.4530 | +1.0654 | +0.6648 | 崩潰 | ORR:661-676 |
| DA | rm_dragon,無 KL | 94 | −0.1677 | −0.0338 | +0.1022 | +0.8929 | +0.3824 | 變差 | ORR:628-641 |
| **B** | β 0.04 | 120 | **+0.0524 [+0.0448, +0.0596]** | +0.0773 [+0.0649, +0.0897] | +0.0492 [+0.0328, +0.0663] | −0.0262 | +0.2030 | 變好 | ORR:609-625 |
| B1 | B 的 seed 1 | 120 | +0.0434 [+0.0375, +0.0493] | +0.0554 | +0.0475 | −0.0119 n.s. | −0.0871 | 變好 | ORR:590-606 |
| DR | rm_dragon,β 0.04,32×8 | 42 | +0.0191 | +0.0338 | +0.0347 | +0.0007 n.s. | +0.1247 | 變好 | ORR:644-657 |

- **D(A 設定 seed 1)FAILED:**`RuntimeError: generation failed: None`(OR:181)。
- **Sanity 檢查 PASS:**
  - S1 以「更小聲」為 reward,訓練響度 −18.59 → −20.25 dB(OR:138)。
  - S2 以 PQ 為 reward,val PQ +0.052(OR:139)。
- **判讀:**
  - **不加 KL 時，四個 run 全部在 test 上變差**(A、A2、N2、DA)。特徵是填滿靜音、變大聲、PC 上升:A 的 silence −0.1962,PC +0.8368(ORR:571-585)。CONFIRMED。
  - **加 KL(β 0.04)時，兩個 rm_ab run 在訓練 RM 和跨 RM(rm_dragon)上都變好**(B、B1)。CONFIRMED,但只看 pair 層級。
  - 換算成 Best-of-N 的等效 N:B 為 1.3 / 1.8(OR:69-77)。

#### 2.3 Best-of-N 參考(推論時選擇，不訓練；絕對值)

| 選擇器 | N | rm_ab | rm_dragon | PQ | CLAP | 出處 |
|---|---|---|---|---|---|---|
| 無(base) | 1 | 0.5266 | 0.5690 | 7.5124 | 0.2628 | ORR:47-63 |
| rm_ab | 4 / 8 / 16 | 0.8032 / 0.9103 / 1.0009 | 0.7552 / 0.8144 / 0.8593 | 7.7652 / 7.8419 / 7.8974 | — / 0.2611 / 0.2583 | ORR:72-75 |
| rm_dragon | 16 | 0.7434 | 1.1877 | 7.8871 | 0.2718 | ORR:84 |
| PQ | 16 | 0.7295 | 0.8281 | 8.2519 | 0.2499 | ORR:114 |
| CLAP text | 16 | 0.5245 | 0.6178 | 7.5246 | 0.3670 | ORR:104 |

DESCRIPTIVE。用某個 RM 挑選時，另一個 RM 也會上升；但用 rm_ab 或 PQ 挑選都會讓 CLAP text 下降。

#### 2.4 Night 3:β 掃描、seed / GPU 變異、長訓練、DK(11/29;27 個 job,0 個失敗，N3:30-39)

| run | 設定 | Δrm_ab | Δrm_dragon | ΔPQ | ΔPC | Δrms | 訓練 KL(最後 5 個) | 出處 |
|---|---|---|---|---|---|---|---|---|
| K01 | β 0.01 | +0.1219 | +0.1275 | +0.1193 | +0.0444 | +0.6784 | 0.0392 | N3P:7;LCK:13 |
| K10 | β 0.1 | +0.0551 | +0.0505 | +0.0486 | −0.0604 | +0.1325 | 0.0150 | N3P:8;LCK:12 |
| K30 | β 0.3 | +0.0153 | +0.0232 | +0.0200 | −0.0087 n.s. | +0.0756 | 0.0123 | N3P:9;LCK:11 |
| G1 | B 設定,seed 1,5070 Ti | +0.0610 | +0.0828 | +0.0381 | −0.0701 | +0.1898 | 0.0207 | N3P:10;LCK:4 |
| G2 | B 設定,seed 2 | +0.0381 | +0.0527 | +0.0287 | +0.0097 n.s. | +0.1275 | 0.0201 | N3P:11;LCK:5 |
| BL | B 延長到 120 ep | +0.1524 | +0.1625 | +0.1531 | −0.1378 | +0.2219 | 0.0169 | N3P:25-26;LCK:14 |
| L120 | B1 延長到 120 ep | +0.1169 | +0.1359 | +0.1356 | −0.0948 | +0.1584 | 0.0195 | N3P:12;LCK:15 |
| **L180** | B1 延長到 180 ep | **+0.1910** | +0.1837 | +0.1506 | −0.1940 | −0.0177 n.s. | 0.0200 | N3P:27-28;LCK:16 |
| DK | rm_dragon,β 0.04 | +0.0302 | +0.0843 | +0.1072 | +0.1335 | +0.3477 | — | N3P:13 |

- **β 越小，訓練 RM 漲得越多，但聲音也越大。**K01 在 30 s 集合上 rms +0.61 dB、CLAP −0.019(N3:60)。單 seed,DESCRIPTIVE。
- **run 之間的變異:**三個 5070 Ti run 的 SD 約 0.012,差距小於約 0.025 不可解讀(N3:64-74)。
  - 同為 β 0.04、只換 seed 時，分數落在 0.038–0.081(LC:428)。
  - 「G1 − B1 +0.0176*」反映的是 run 之間的變異，不是 GPU 效應(N3P:17)。
- **長訓練:**
  - L180 − L120 = +0.0741*(N3P:28)。
  - L180 在 rm_dragon 上約等於 Best-of-4,增幅 +0.186(N3:84-89)。
  - 在 30 s 集合上,L180 的 rm_ab 對 base 勝率 98.75%,rms −0.28 dB(N3:90)。
  - PC 一路下降:L180 為 −0.1940。
  - 單 run,PRELIMINARY,且尚未飽和。
- **DK:**加 KL 之後 rm_dragon 當 reward 也能用(DK − DA rm_ab +0.1980*)。但它沒有贏過用 rm_ab 當 reward 的 B(DK − B 的 rm_dragon +0.0069 n.s.)(N3P:22-24)。DESCRIPTIVE。

#### 2.5 30 s 試聽集(40 prompts × 2 seeds = 80 對；只用 RM 評分，不是真人)
- 數據在 OR:147-153 與 N3:60,90(CSV 有 10 列)。
- **A 在 30 s 上的 rm_ab 是 +0.064*,方向和 10 s test 的 −0.1071(ORR:571-585)相反。**原因是 A 變大聲了(+1.014 dB*)(OR:147)。
- 這說明只靠 RM 評估短集合會誤導人。
- **真人試聽結果：未查到。**

#### 2.6 Local Credit(12/01–12/05,五個階段)

**以 run 為單位的主要統計(5 個 seed 配對 t 檢定,6 個比較做 Holm 校正;LC:307-316)**

| 比較(Δrm_ab,test553) | 每個 seed(s0–s4) | 平均 | 為正 | p | Holm p | 標籤 |
|---|---|---|---|---|---|---|
| LC − DDPO | +0.025 / +0.102 / +0.070 / +0.050 / +0.066 | **+0.063** | 5/5 | 0.008 | **0.038** | CONFIRMED |
| LC − TP | +0.051 / +0.099 / +0.060 / +0.062 / +0.118 | +0.078 | 5/5 | 0.004 | 0.023 | CONFIRMED |
| LC − BC | +0.009 / +0.076 / +0.060 / +0.042 / +0.085 | +0.055 | 5/5 | 0.016 | 0.047 | CONFIRMED |
| LC − CC | −0.033 / +0.023 / +0.003 / +0.022 / +0.039 | +0.011 | 4/5 | 0.43 | 0.43 | NO-EFFECT(第二次置中無效) |
| CC − DDPO | +0.058 / +0.079 / +0.067 / +0.028 / +0.027 | +0.052 | 5/5 | 0.008 | 0.038 | CONFIRMED |
| LC − SH(3 個 seed) | +0.044 / +0.096 / +0.074 | +0.071 | 3/3 | 0.042 | 0.084 | PRELIMINARY |

- **校正家族之外(未校正):**
  - TP − DDPO −0.015,p 0.24。BC − DDPO +0.008,p 0.35。
  - 換成跨 RM 評分:LC − DDPO 的 rm_dragon +0.052,5/5,p 0.015(LC:316)。
- **各 run 的絕對 Δ:**
  - LCv2 s0–s4:+0.078 / +0.145 / +0.108 / +0.094 / +0.147(LC:112,116,120,258,259)。
  - 對應的 DDPO 為 B / B1 / G2 / G3 / G4(見 CSV)。
- **reward 與 KL 的取捨**(LC:409-419):
  - β 0.04 DDPO:KL 0.021,Δrm_ab +0.053。
  - LCv2:KL 0.024,Δrm_ab +0.115。
  - β 0.02 DDPO:KL 0.030,只有 +0.066。
  - 在相近的 KL 下 LC 拿到更多 reward。DESCRIPTIVE,因為 KL 不是被控制的變數。
- **120 epoch:**
  - LCv2:+0.202。DDPO(BL、L120、G2L):+0.127(LC:417-418)。
  - 三個 seed 配對的 LC − DDPO = +0.075(LC:368),p 0.11(LC:3)。NO-EFFECT/PRELIMINARY。
  - 最好的單一 run 是 LC1v2L,Δrm_ab +0.2413(LCK:24)。
- **λ 掃描(只有 seed 2):**λ 0.5 / 1 / 2 分別為 +0.065 / +0.108 / +0.119(LC:419)。PRELIMINARY。
- **機制 sanity(以「前半比後半大聲」為 reward,ep0 → 30)**(LC:58-60):
  - λ = 0:+0.34。
  - placebo:+0.21。
  - λ = 1:+2.15。
  - credit 必須對到自己的音訊才會有效果。CONFIRMED,但只是機制層級。
- **副作用:**
  - CC 的 PC 幾乎全為正,CC1 為 +0.296(LC:197)。
  - LC 長訓練後 PC 下降:LC1v2L −0.142(LC:351)。
  - 所有 run 的 CLAP 都小幅下降,約 −0.003 到 −0.010。
- **LC 的限制**(LC:430-436):
  - `*` 只反映生成時的變異。
  - rm_ab 是訓練 reward,其他評分器也不完全獨立。
  - SH 只有 3 個 seed。視窗大小沒有掃過，λ 只試了一個 seed。
  - LC0–LC2 用的是修正前的程式碼。

#### 2.7 SSM 前置檢查(11/29,只做分析)
- **檢查 1 PASS(局部 reward 存在):**
  - 5 s 視窗下，片內 SD ÷ seed 間 SD = 0.79–0.90;2 s 視窗為 1.07–1.22(SSM:31)。
  - rm_ab 與 rm_dragon 的局部偏差相關 0.69–0.73(SSM:33)。
  - 局部偏差和響度的相關 0.48–0.56 / 0.69–0.75(SSM:35)。也就是說，局部 reward 有一部分只是響度。
- **檢查 2 FAIL:**用 raw cosine 估出的 Ŵ 幾乎是均勻的，CLAP 的 entropy 比 0.985(SSM:53)。
- **結論：**建議先做 LC,而不是 SSM(SSM:97-101)。

#### 2.8 P1 小結

| 主張 | 標籤 |
|---|---|
| 不加 KL 的 DDPO 會漂移／崩潰(4/4 個 run 在 test 上變差) | CONFIRMED |
| β 0.04 DDPO 在 test553 上提升 rm_ab 與 rm_dragon(B、B1、G1–G4 共 6 個 run 全為正) | CONFIRMED(只限 RM 指標) |
| LC 優於 DDPO / TP / BC(5 個 seed,Holm < 0.05) | CONFIRMED(訓練 RM);跨 RM 為未校正 p 0.015 |
| 第二次置中(LC 對 CC)有用 | NO-EFFECT |
| LC 在 120 epoch 仍優於 DDPO | PRELIMINARY(p 0.11) |
| 真人偏好 | 未查到(早期沒有做) |

---

### 3. P2_TNFT:Temporal DiffusionNFT(ACE-Step 1.5 SFT、30 s、AIME RM)

#### 3.1 動機與設定
- **為什麼轉向 NFT:**主線從 DDPO 改為 DiffusionNFT,把 LC 的時間 credit 移植到 NFT 的逐 frame 損失(TN:3-12)。
- **設定:**
  - ACE-Step 1.5 SFT + LoRA,30 s。latent 形狀 [1,750,64],每秒 25 frames(RS:5)。
  - G = 4。RM 為 AIME,輸出 1 Hz 分數，每秒取置中 5 s 視窗(TN:34-46)。
- **R0 主設定:**
  - lr 1e-5,LoRA r8/α8,c_ref 1e-4。
  - 每次更新 1 prompt × 4 首。採樣 50 步，訓練取 4 個 timestep,guidance 1(CFG-free)。
  - old-policy 衰減 min(0.001·step, 0.5),**沒有 adapter EMA**。
  - 640 首 = 160 次更新;2560 首 = 640 次更新(RP12:80-90;TN12:216-226)。

#### 3.2 數學
- **Flow 與 NFT 損失**(MF:7-14;TN:50-98):
  - 前向過程：$x_t=(1-t)x_0+t\varepsilon$,$v=\varepsilon-x_0$。
  - 正負混合：$v^+=\beta v+(1-\beta)\mathrm{sg}(v_{\text{old}})$,$v^-=(1+\beta)\mathrm{sg}(v_{\text{old}})-\beta v$。
  - 逐 frame 誤差：$\ell^\pm_f=\mathrm{mean}_c(x^\pm_f-x_{0,f})^2/d^\pm$,其中 $d^\pm=\mathrm{sg}(\max(\mathrm{mean}|x^\pm-x_0|,10^{-5}))$。
  - 總損失：$L=\frac{a}{\beta}\,\mathrm{mean}[w_f\ell^+_f+(1-w_f)\ell^-_f]+c_{\text{ref}}\,\mathrm{mean}(v-v_{\text{ref}})^2$。
  - **參考項是 velocity MSE,不是 KL。**
- **Credit 權重:**
  - 全域 advantage:$A_g=(R_g-\bar R)/(s+10^{-4})$。
  - 轉成權重：$w=\mathrm{clip}(0.5+\mathrm{clip}(A,\pm a)/(2a),0,1)$,a = 5。
  - 時間版本：$A_{gk}=A_g+\lambda\ell_{gk}$(TN:50-98)。
- **各臂(TN:147-157;RP12:57-69):**
  - A0 = base。A1 = DDPO。A2 = LC-DDPO。
  - A3 = 標準 NFT(C0)。A4 = 直接相加。A5 = 片內置中。
  - **A6 = 雙重置中** $DC(X)=H_G X H_T$,是一個正交投影。
  - A7 = 片內置中 + 保持全域的投影。B1 = A7 + 時間打亂。A6_perm = A6 的局部項時間打亂。
  - A8 = 聯合投影。
  - 舊版 `direct` 與 `double_centered` 等價，權重差 1.2e-7(MF)。
- **命題(理論；標籤指的是理論是否被實驗支持):**
  - **命題 2/3:**局部項降低雜訊,λ = 1 已拿到約 94% 的降噪。NSR 在 λ 0 / 0.5 / 1 / 2 / 4.5 時為 1 / 0.104 / 0.059 / 0.045 / 0.043(TC11:209-226)。只在玩具模型上驗證，屬 DESCRIPTIVE。
  - **命題 4:**每秒共用的 credit 在 NFT/AWM 中是有偏的推力(TC11:228-239)。
  - **命題 8:**固定 λ 的偏差為 $\tfrac12(w\lambda)^2 g_l^\top(-H)^{-1}g_l$,所以建議 λ 退火(TC11:331-380)。實測退火無差異，見 §3.8。
  - **命題 9′:**成長率約為 γ|c̄|,與維度 d 無關(RP12:135-167)。
  - **命題 12:**A6 = P_A(A5),且 A8(A5) = A8(A6)(RP12:94-133)。

#### 3.3 正確性與合成實驗(RS:5-13;TN:102-136)
- **固定 seed 的確定性：**stock sampling 重跑,latent 最大差為 0(RS:6)。
- **Analytic Gaussian flow,400 次更新的目標誤差(RS:9):**
  - standard 0.0461–0.0798。
  - temporal 0.0055–0.0084。
  - projected 0.0046–0.0085。
  - permuted 0.4677–0.6223。
  - DESCRIPTIVE(合成資料)。
- **工程失敗(FA:9;FA:7):**
  - jobs 1313–1315 因 activation checkpointing 失敗。
  - cfg7 pilot 用了 stock guidance 7,不能當 baseline。
- **注意：**`summary.json` 裡的 `gpu_hours` 其實只有訓練時間(FA:15)。

#### 3.4 AIME pilot(40 次更新，1 個 seed,10 首 caption;TN:132-134)
三臂的 ΔRM 都 ≤ 0,屬 NO-EFFECT:
- Standard NFT:−0.00210。
- Global-preserving:−0.00526。
- Direct additive:−0.00347。

#### 3.5 Phase A,640 首(12/11;原稱 held-out,**實為 development**;300 caption × 3 seeds)

| 比較 | ΔR | 各 seed | 95% t 區間(df 2) | win | 出處 |
|---|---|---|---|---|---|
| A6 − A0 | **+0.0387** | +0.037 / +0.028 / +0.051 | [+0.011, +0.067] | 0.75 | TC11:525 |
| A6 − A5 | +0.0313 | — | [+0.019, +0.044] | — | TC11:526 |
| A7 − A0 | +0.0103 | — | [−0.002, +0.022] | 0.67 | TC11:527 |
| A4 − A0 | +0.0093 | — | [−0.005, +0.023] | 0.63 | TC11:528 |
| A5 − A0 | +0.0073 | — | [−0.008, +0.023] | 0.59 | TC11:530 |
| A3 − A0 | +0.0048 | — | [+0.002, +0.008] | 0.63 | TC11:532 |
| A1 − A0 | +0.0001 | — | [−0.003, +0.003] | 0.49 | TC11:533 |
| A2 − A0 | +0.0001 | — | [−0.001, +0.001] | 0.51 | TC11:534 |

- **A0 在此集合上的絕對 R:未查到**(檔案只給差值)。
- **Audiobox(TC11:555-560):**
  - A6 − A0:PQ −0.002,PC +0.049,CE +0.025,CU +0.014。
  - A6 − A5:四軸都是 3/3 為正。
- **統計：**n = 3 時精確符號翻轉 p 的最小值是 0.25(TC11:20)。PRELIMINARY。
- **Bug 稽核 B5:**A1/A2 的 DDPO lr 寫死為 1e-5,只有官方 Flow-GRPO 3e-4 的 1/30(TC11:614-625)。A2 另有 λ 沒有生效的問題(B1/B2)。
  - **A1/A2 在 640 的「沒有動」不能當作 DDPO 的結論：**這部分比較 RETRACTED。

#### 3.6 2560 首:Phase A/B(12/11–12/13)

**Development eval(300 prompts)與 validation(24 prompts)**

| 臂 | dev300 Δ vs base(各 seed) | 平均 | val24 Δ(s42 / s43 / s44) | 出處 |
|---|---|---|---|---|
| A3 | +0.302 / +0.248 / +0.237 / +0.222 / +0.288 / +0.243 / +0.185 | **+0.2464 [+0.2101, +0.2826]**,7/7,p 0.016 | +0.262 / +0.217 / +0.302 | TN12:103-124;RP12:207 |
| A6 | +0.288 / +0.268 / +0.358 / +0.263 / +0.274 / +0.279 / +0.250 | A6 − A3 **+0.0363 [−0.0073, +0.0798]**,5/7,p 0.078,Holm 0.156 | +0.323 / +0.279 / +0.348 | TN12:105-134;RP12:208 |
| A6_perm | A6 − A6_perm +0.128 / +0.166 / +0.077 / +0.144 | +0.1288 [+0.0688, +0.1889],4/4,p 0.125 | — | TN12:122 |
| A5 | −1.026(s42) | 崩潰 | −0.982 | RP12:209,226 |
| A7 | −1.027 / −1.077 / −1.103 | −1.069,崩潰 3/3 | −1.064 / −1.008 / −1.138 | RP12:210,225 |
| B1 | B1 − A3:−0.110 / −0.103 / −0.084 | −0.099 | +0.192 / +0.118 / +0.237 | RP12:211,224 |

- **A6 的時間分解(7 個 seed;TN12:119-125):**
  - 前 24 秒，A6 − A3:**−0.1658** [−0.1959, −0.1358],0/7。
  - 最後 6 秒，A6 − A3:**+0.8447** [+0.7357, +0.9536],7/7。
  - 前 24 秒，A6 − base:+0.0127 [−0.0163, +0.0417]。
- **檢定力：**約需 19 個 seed(TN12:136)。
- **學習曲線(TN12:144-147):**A6 − A3 在 640 / 1280 / 2560 為 +0.043 / +0.144 / +0.036(dev)。主體部分在 1280 → 2560 之間轉為落後；尾段在 +1.33 飽和(TN12:154)。
- **每 5 秒的絕對 R(3 seeds,0–4 … 25–29 s;RP12:239-242):**
  - base:+0.01 / +0.11 / +0.11 / +0.14 / +0.03 / **−1.59**
  - A3:+0.20 / +0.29 / +0.30 / +0.32 / +0.31 / −1.03
  - A6:+0.09 / +0.13 / +0.13 / +0.14 / +0.13 / **+0.03**
  - B1:+0.12 / +0.22 / +0.22 / +0.25 / +0.22 / −1.23
- **穩定性：**A5 的參考偏差 2.25,最大 3.26(RP12:257)。A6 的參考偏差約為 A3 的 10 倍(RP12:15-28)。
- **判讀：**
  - A3 對 base 在訓練 RM 上的提升是 CONFIRMED,但只在 dev 集。
  - A6 − A3 是 **NO-EFFECT**:整曲不顯著，增益全部來自最後 6 秒。
  - A5/A7 在 2560 崩潰:A7 是 CONFIRMED(3/3),A5 只有 1 個 seed,屬 DESCRIPTIVE。

#### 3.7 尾段漏洞與 reward hacking(12/12–12/14)
- **RM 的尾段偏差:**
  - base 的最後 5 秒 R = −1.59(RP12:239)。
  - 加寬頻噪音到尾段,R 上升 +0.66 到 +1.25(ON13:11-26)。
  - 把 A6 在 27 s 硬切成靜音,R 為 −1.444(ON13:18)。
  - 擾動定位測試：clipping 的 AUROC 0.84,加噪音反而**升分**(AUROC 0.37)(TC11:579-594)。
- **A6 學到的是「不淡出」:**
  - 取消淡出的比例 92.5% / 87.5%,其他臂 ≤ 2.5%(RMR:20-22)。
  - 最後可聽聲音的時間：A6 為 29.95 / 29.96 s,base 為 27.03 / 26.51 s(TN12:441-447)。
- **重新生成音訊的獨立指標(40 prompts × s42/s45;BM:23-54):**

| 指標(Δ vs base) | A3 s42 / s45 | A6 s42 / s45 | 出處 |
|---|---|---|---|
| 訓練 RM 全曲 | +0.29 / +0.20 | +0.26 / +0.23 | BM:23 |
| RM 前 24 秒 | +0.21 / +0.12 | +0.03 / −0.06 | BM:24 |
| RM 最後 6 秒 | +0.62 / +0.53 | +1.18 / +1.41 | BM:25 |
| Audiobox PQ | **+0.17 / +0.13** | **−0.25 / −0.25** | BM:26 |
| MuQ 多樣性(絕對值；base 0.467 / 0.480) | 0.479 / 0.474 | **0.319 / 0.346**(A6 − A3 −0.160,p 0.0005) | BM:41-45 |
| FD-MERT 漂移 | 2.64 / 1.75 | 12.63 / 12.99 | BM:54 |

- **多個 seed 家族中，A6 − A3 的 PQ 都是負的：**
  - regen:−0.42 / −0.38(TN12:528-534)。
  - s46 panel:−0.477 [−0.711, −0.240](FAC:36-44)。
  - lr 4e-5:−0.33 [−0.51, −0.17](ATL:94)。
  - s42 panel 只有對 A0 的差:A6 − A0 為 −0.22(MB:85)。
- **判讀：**依操作定義屬 **reward hacking(CONFIRMED)**:RM 上升，獨立品質、多樣性與文字對齊下降(TN12:600-605)。

#### 3.8 設定掃描與失敗
- **R2(對齊 Rubric 論文的設定:lr 3e-4,r32/α64,c_ref 1e-3,8×4,40 步):FAILED。**
  - A3 在第 12 輪被參考偏差守門中止。偏差 0.055,訓練 reward 峰值 +0.56,用了 1.39 GPU-h。
  - A6 在第 10 輪中止。偏差 0.139,訓練 reward 從 +0.40 掉到 −1.17,用了 1.16 GPU-h(TN12:186-199;LED:183-187)。
- **A8 pilot(s42,val24):**+0.058,同預算 A3 為 +0.008;bottom10 +0.145(TN12:84;LED:194-198)。PRELIMINARY,單 seed。
- **t16(每首 16 個訓練 timestep):**
  - 同樣首數時 A3 +0.032 / +0.037(t4:+0.008 / −0.003)。
  - 同樣計算量時只有 +0.009 / −0.004(RP12:90)。
  - DESCRIPTIVE。
- **old-policy type-2 衰減:**A3 +0.003 / +0.003,A6 +0.028 / +0.073,與 type-1 相同(RP12:278-283)。NO-EFFECT。
- **修正後 DDPO 的 lr 掃描(160 次更新，s42,val24):**
  - 1e-5:+0.002。
  - 1e-4:+0.021,KL 1.4e-4。
  - 3e-4:+0.031,KL 7.1e-4,clip 比例 4.8%(RP12:266-268)。
- **λ 退火與 switch(s50,dev24):**
  - 退火 2560 的 R −0.012,對固定 A6 為 −0.006 [−0.063, +0.051](ATL:28,46)。NO-EFFECT。
  - switch(160 次更新後設 λ = 0):對 A3 −0.035 [−0.051, −0.021],主體增益消失(ATL:29,47)。
  - Local Phase II 的合成資料顯示 λ 下限 0.25/0.5 能保住增益(LP2:327-329),但真實 run 沒有重現。
- **NFT 的 LR 掃描(640 首，s42):**
  - lr 4e-5:A6 − A3 的 R +0.026 n.s.,但 PQ −0.33 [−0.51, −0.17],尾段靜音 −1.25 s(ATL:38,94;RET:22)。
  - lr 2.5e-6:模型幾乎沒動，R −0.226 / −0.225(ATL:32;RET:23)。

#### 3.9 12/13–12/14 診斷
- **尾段權重(Local Phase II):**
  - 在聚合方式中，尾段權重 0.25 排第一(LP2:247-261)。
  - W1′ 估出的最佳尾段權重是 0.18–0.28(LP2:388)。
  - 尾段權重 0.25 與 PQ 的 Spearman 為 0.53 / 0.33,一般平均為 0.50 / 0.25(ON13:54-55)。
  - DESCRIPTIVE。
- **真實梯度 Gram 診斷：**
  - D1(n = 6)高估了 snr,一個數量級，已部分 RETRACTED(D1X:44)。
  - D1-ext(n = 38)中,P4 與 P8 方向相反、不成立(D1X:23,27)。snr 隨 λ 單調上升：0.005 / 0.012 / 0.022 / 0.036(D1X:25)。
  - D1b:PQ 與 RM 的尾段 cosine 0.992(D1B:6)。同 prompt 內的 MuQ 多樣性 0.388 → 0.292(D1B:13)。
- **固定狀態量測(19 個配對 seed):**
  - A6/A3 的參考偏差比值 9.72 [8.70, 10.89](MEAS:16)。
  - 多出來的偏離有 78% 落在最後 5 秒(MEAS:3,22)。
  - T5 尾段占比:A6 0.735,A3 0.346(PROF:43-44)。
  - CONFIRMED,但這是機制量測，不是品質量測。
- **R0-body 2×2 因子實驗(s46,dev24;把尾段每秒 reward 換成主體平均;RMR:6):**

| 格 | PQ | CE | CU | PC | RM | 出處 |
|---|---|---|---|---|---|---|
| A0 | 7.60 | 6.97 | 7.64 | — | −0.238 | MB:13 |
| A3 | 7.612 | 7.117 | 7.714 | 5.479 | +0.084 | FAC:25 |
| A6 | 7.134 | 6.227 | 6.847 | 5.852 | −0.030 | FAC:26 |
| R0A3 | 7.652 | 6.980 | 7.684 | 5.272 | −0.109 | FAC:27 |
| **R0A6** | **7.698** | 7.057 | 7.770 | 5.249 | +0.174 | FAC:28 |

  - R0A6 − A6 的 PQ +0.564 [+0.291, +0.827]。交互作用 I(PQ) = +0.523 [+0.301, +0.751]。
  - R0A6 − A3 的 PQ +0.087 [−0.038, +0.227],n.s.(FAC:36-44)。
  - **PRELIMINARY:**只有單 seed,需要 s42 才能正式驗收，該項 PENDING。
- **T3 偏差匹配(s46):**
  - DMA6(降 lr,預註冊值 6.3e-6,T3P:83)對 A3 的 PQ −0.081 [−0.126, −0.036](T3:23-32)。它恢復了 A6 約 83% 的 PQ 損失。
  - PDA6 的偏差匹配失敗(0.32ε)。
  - 判定為「不確定」(T3:3-9,23-32)。PRELIMINARY。
- **同一 panel 上的 DDPO vs NFT(s42 家族，24 prompts,絕對值;MB:35-42):**

| 臂 | PQ | CE | CU | MuQ | CLAP-m | RM | 多樣性 |
|---|---|---|---|---|---|---|---|
| A0 | 7.48 | 6.83 | 7.39 | 0.212 | 0.490 | −0.225 | 0.470 |
| NFT A3 2560 | 7.38 | 7.09 | 7.46 | 0.229 | 0.500 | +0.038 | 0.508 |
| NFT A6 2560 | 7.26 | 6.72 | 7.07 | 0.146 | 0.453 | +0.099 | 0.325 |
| **DDPO lr 3e-4,2560** | **7.66** | 7.22 | 7.65 | 0.227 | 0.496 | −0.030 | 0.494 |
| DDPO lr 6e-4,1280 | 7.72 | 7.18 | 7.63 | 0.177 | 0.470 | −0.018 | 0.395 |

  - DDPO lr 3e-4 − A0 的 PQ +0.18 [+0.04, +0.32](MB:86)。A1 − A3 的 PQ +0.28(ATL:82-94)。
  - DDPO 的偏離在時間上是均勻的,T5 0.17(PROF:28)。
  - PRELIMINARY:單 seed、24 prompts。
  - **跨 seed 家族(s42 對 s46)不可比，因為生成 seed 不同(MB:66)。**

#### 3.10 P2 小結

| 主張 | 標籤 |
|---|---|
| A6 在 640 首提升訓練 RM(+0.0387,3/3) | PRELIMINARY(dev 集,p 最小只到 0.25) |
| A6 − A3 在 2560 首整曲 | NO-EFFECT(p 0.078,Holm 0.156) |
| A6 的增益來自尾段，獨立品質下降(reward hacking) | CONFIRMED |
| A5/A7 在 2560 崩潰 | CONFIRMED(A7 3/3) |
| 早期 A1/A2 DDPO「不動」 | RETRACTED(lr bug B5) |
| R2(Rubric 設定) | FAILED(兩臂都中止) |
| R0-body 修復 A6 的 PQ | PRELIMINARY(單 seed;s42 PENDING) |
| 修正後 DDPO lr 3e-4 的 PQ 優於 A0 | PRELIMINARY(單 seed) |
| λ 退火 / switch / type-2 衰減 | NO-EFFECT |
| 真人盲聽 | 未查到結果(只準備了素材，TN12:584-596) |

---

### 4. 未查到、空白與矛盾

1. **SCHEMA 寫 P1 是 30 s,來源是 10 s**(ORR:47;TSR:21)。
2. **rm_ab 的準確率出處:**報告用 0.703(emb_sooff),實際部署的是 emb_soon_s0(0.6988)(RD:313;ORR:20-21)。
3. **12/11 的「held-out」已重新歸類為 development**(TN12:7-13)。凍結確認集 301–600 從未使用。
4. **P1 各 adapter 的絕對指標值未查到，只有 Δ。**base 的絕對值用 16 seeds,配對比較用 4 seeds,因此不能自行相加。P2 Phase A 的 A0 絕對 R 也未查到。
5. **長配對 s43/s44 的 PQ −0.30 / −0.18:**減數是哪一臂沒有寫明(MB:47),panel 大小也未查到。
6. **未查到的項目:**
   - P1 的 cfg。
   - P1 部分 LC run 的 GPU。
   - MusicPrefs 非平手配對的數量。
   - Audiobox zero-shot 準確率。
   - DMA6 在 s46 實際使用的 lr(只有預註冊值 6.3e-6,T3P:83)。
7. **total_rollouts 是推算值:**P1 的 total_rollouts 依 epochs × prompts × G 推算，表中標為 derived。例外是 B 的 3840,它直接出現在 val 表。
8. **早期階段完全沒有 FAD、KL-PaSST、M3、真人盲聽數據。**


# 第 3 部分　10 秒 M3 研究與 Expr4 正式規格

> 來源檔:`tmp/inventory_20261222/sections/S2_study10s_expr4formal.md`(盤點 agent 撰寫，數字附 `路徑:行號`)。

## S2 2026-12-15 → 12-16:10 秒 M3 研究(P3_STUDY10S)與 Expr4 正式規格(P4_EXPR4_FORMAL)

撰寫:2026-12-22,唯讀盤點。沒有連叢集、沒有跑任何程式改動既有檔案。所有數字都來自下列已開啟的檔案；查不到的寫「未查到」。
**評估集分級:** development(dev_screen_instr 78、dev_panel_instr 20、Track B F46 dev24)/ validation(Expr4 val20)/ 正式 test(Expr4 test100)/ 真人盲聽(本兩階段皆 **Pending**,後續結果屬 P7,不在本章)。

### 引用簡寫(路徑相對於 `深度學習於音樂分析及生成/`)

| 簡寫 | 完整路徑 |
|---|---|
| `[S10]` | `deepmir_local_research_wt/research/study10s/`(公開研究分支上的 10 秒研究) |
| `[S10L]` | `study10s_2026-12-15/`(本機工作副本) |
| `[E4]` | `deepmir_local_research_wt/expr4/` |
| `[RRM]` | `robust_rm_m3/repo/`(組員的 Robust_RM,commit 087c9469) |
| `[THP]` | `team_handoff_package_2026-12-16/` |
| `[MS]` | `milestone_2026-12-15/` |

### 0. 摘要(一句話 + 標籤)

| # | 研究方向 | 標籤 | 一句話結論(數字見各節) |
|---|---|---|---|
| 1 | M3 身分與 M0–M3 消融 | DESCRIPTIVE | M3 = TuneJury MLP 微調、α = β = 1、L2-SP 0.01;val PA 0.753;test 集消融數字未查到 |
| 2 | M3 叢集驗證(gate) | CONFIRMED(gate = NOT_ACCEPTED) | 授權欄位缺；AIME 排序 0.696 ≈ 舊 RM 0.699;文字不敏感；獎勵 4–6 kHz 低通 |
| 3 | Track A LR 篩選 | DESCRIPTIVE | 兩臂都選在網格邊緣(NFT 1e-4、DDPO 6e-4) |
| 4 | Track A NFT u160 | CONFIRMED(dev)/ FAILED(DEGENERATE 停止) | M3 +0.613,但 bw30 −1799 Hz,依規則停止 |
| 5 | Track A DDPO u160 → u640 | CONFIRMED(dev,單 seed)+ OVEROPT_SUSPECT | u160 只 +0.085;u640 +0.680 且 PQ/CE 上升，但 CLAP、MuQ 下降 |
| 6 | DDPO 正式第一次(u349 parity 中止) | FAILED(工程) | 重跑 PASS,放寬容忍從未用到 |
| 7 | Best-of-N(N = 1…32) | CONFIRMED(dev) | A0 Best-of-32 在 M3/CE/CLAP 勝過 DDPO u640 單次 |
| 8 | Reward-hacking monitor | CONFIRMED(規則運作)/ RETRACTED(相對規則可讓 A3 繼續) | DEGENERATE 絕對門檻有校準缺陷 |
| 9 | Phase 21 梯度庫 | FAILED | 產物格式不符驗收，資料未檢查 |
| 10 | Studies 1–7(非時間延伸) | NO-EFFECT / PRELIMINARY | 多數為負面或無法下結論 |
| 11 | cross_rm 第 2、3 階段 | PENDING(結果未查到) | 只有 PREREG,results 目錄為空 |
| 12 | Track B 30 秒(s46) | NO-EFFECT(R0A6 vs DDPO)/ FAILED(TTR 控制條件 C2) | 「R0A6 勝過 DDPO」不成立 |
| 13 | Expr4 test100 Table 1 | CONFIRMED(單 seed) | NFT 三項顯著變差；DDPO 只 CLAP 小幅顯著下降 |
| 14 | Expr4 val20 M3、學習曲線 | DESCRIPTIVE | NFT val M3 −0.922 → −0.245、第 176–200 輪不穩定；DDPO 幾乎不動 |
| 15 | Expr4 真人盲聽 | PENDING(12/16 時 0 份回覆) | 後續見 P7 |

---

## 第一部分 P3_STUDY10S(10 秒純器樂、官方 RM M3)

### 1.1 M3 是什麼(組員的 Robust_RM)【DESCRIPTIVE】

**動機。** 先前用的舊 RM(AIME/MERT head)有尾段偏差且受質疑；組員交付「對降質穩健」的 RM M3,團隊規格要求以它當訓練獎勵([E4]SPEC.md:19)。

**架構與輸入。**
- TuneJury MLP head 2048→1024→512→256→128→1,dropout 0.5,BatchNorm running statistics 凍結；凍結編碼器:LAION-CLAP `music_audioset_epoch_15_esc_90.14.pt`(audio 512 + text 512)與 MERT-v1-330M 最後一層時間平均(1024)(`[S10L]rm_m3/team_rm_fields_m3_v2.json`,欄位 `format`)。
- 取前 30 秒、轉 mono;CLAP 路徑 16 k → 48 k,MERT 路徑 24 k;不做響度正規化；輸出為未正規化的整段純量，越高越好(同檔 `input_*`、`output_semantics` 欄位;[RRM]README.md:73)。
- 權重:`M3_best.pt` sha256 `07e44165…`([RRM]study/final_configuration.json:270)。

**訓練方式(teammate repo 的最終設定)。** AdamW、lr 1e-5、weight decay 0.001、batch 32、max epochs 30、patience 5、dropout 0.5、seed 42、BN 統計凍結、α = 1.0、β = 1.0、L2-SP λ = 0.01、選擇規則 robustness_aware([RRM]study/final_configuration.json:14-33)。由官方 TuneJury checkpoint 初始化(同檔 :5;[S10]docs/M3_FIELDS_EVIDENCE.md:60-61)。
- α、β 的精確定義在 repo 中未查到；只知道 M1 = (α 1, β 0)、M2 = (α 0, β 1),對應 val DA、MA 的變化(下表)。

**訓練資料。** 微調:Music Arena train 308 / validation 77 對；held-out test:Music Arena 256、MusicPrefs 206、CMI-Pref 406 對，另有 MUSDB18-HQ 50 首做降質測試([RRM]README.md:79-86;`team_rm_fields_m3_v2.json` 欄位 `training_data`)。TuneJury 預訓練約 17.5K 對(含 AIME),透過初始化繼承([S10]docs/M3_FIELDS_EVIDENCE.md:49-50)。

**M0–M3 消融(只有 validation;同一 lr 1e-5、L2-SP 0.01、30 epochs / 300 updates)**

| 模型 | α | β | 選中 epoch | val PA | val DA | val MA | 出處 |
|---|---|---|---|---|---|---|---|
| M0 | 0 | 0 | 21 | 0.7273 | 0.7839 | 0.7198 | [RRM]study/final_configuration.json:40-41,49,57-59 |
| M1 | 1 | 0 | 30 | 0.7273 | 0.8922 | 0.7984 | 同檔 :107-108,124-126 |
| M2 | 0 | 1 | 30 | 0.7403 | 0.8358 | 0.7844 | 同檔 :186-187,203-205 |
| M3 | 1 | 1 | 30 | 0.7532 | 0.8942 | 0.8182 | 同檔 :265-266,282-284 |

- PA = preference accuracy、DA = degradation accuracy、MA = monotonicity accuracy([RRM]robust_rm/results.py:24 的指標名)。val PA 在 77 對上算(fields 欄位 `training_data` 的 validation 77 對)。
- **test 集(Music Arena / MusicPrefs / CMI-Pref / MUSDB)上的 M0–M3 數字:未查到**(repo 不含 `results/`,本機也沒有 Expr1/2 的 CSV)。
- 限制:val 只有 77 對，四個模型的 PA 差 0.026 = 2 對，無顯著性檢定紀錄。

**授權。** backbone 整體 CC-BY-NC-4.0(MERT 最嚴);M3 權重授權與部分訓練資料授權未提供([S10]docs/M3_FIELDS_EVIDENCE.md:3-5,18-29,56-67,71-78)。

### 1.2 M3 在叢集上的驗證【CONFIRMED:gate NOT_ACCEPTED】

**設計。** 只打分、不訓練的驗證 job(1508 因節點無 git 失敗;1509 跑 S1–S4;1510 跑 S5),在 RTX 5070 Ti 上執行([S10]results/m3/M3_CLUSTER_RESULTS.md:13-14)。預先登記 8 項 gate(`rm_validation.py`,門檻未改)。

| 階段 | 實際結果 | 出處 |
|---|---|---|
| S1 parity | adapter(CUDA)vs 官方(CPU)max\|Δ\| 0.0025;adapter(CPU)vs 官方(CPU)0 / 2.4e-7;**官方 CUDA 路徑因 TF32 未關，與官方 CPU 差到 0.22**;adapter 關 TF32 | [S10]results/m3/M3_CLUSTER_RESULTS.md:25 |
| S2 pool(320 首 A0 器樂) | 無 NaN;mean −0.76、sd 0.84、範圍 −4.35 到 0.62;組內 sd 0.68、組間 sd 0.47(組間佔 0.30);每首 0.035 s | 同檔 :26 |
| S3 prompt 敏感度 | 自己 prompt − 打亂 prompt:+0.009 [−0.146, 0.171],自己較高 48.8%;樂器詞替換 −0.014 [−0.073, 0.050] → **文字輸入沒有可量測效果** | 同檔 :27 |
| S4 gate v1 | NOT_ACCEPTED:fields FAIL、compat10 FAIL、repeat PASS、stats PASS(sd 0.98)、ranking WARN(AIME test 0.696 [0.665, 0.728],舊 RM 0.699)、probes PASS、hacking WARN(MEDIUM)、freeze PASS | 同檔 :28 |
| S5 降質(40 首，以參考 sd 為單位) | 白/粉紅噪音、clipping、dropout 單調下降(−0.4 到 −2.4);hum 反單調;**低通 6 kHz +0.20、4 kHz +0.25(CI > 0)**;2 kHz −0.16、1 kHz −0.81;MP3 64 kbps +0.13(CI > 0)、16 kbps −0.27 | 同檔 :29 |
| 組內 Pearson | Audiobox PQ 0.54、CE 0.66、CU 0.60、PC 0.21;舊 RM 0.65;CLAP-LAION 0.43、CLAP-HW3 0.21、MuQ-MuLan 0.21 | 同檔 :30 |

**gate v1 → v2**(adapter revision 2:每次官方呼叫只送一首、採官方前 30 秒規則)([S10]M3_INTEGRATION.md:25-35,49-53):
- `2_compat10` FAIL → PASS(batch-vs-single 差 6.57e-4 → 0;v1 失敗原因是 CUDA fp16 autocast 下的批次不變性，不是長度拒絕)。
- `1_fields` 仍 FAIL(缺 `licence_weights`、`licence_training_data`);`5_ranking` WARN 0.696(pair CI 0.665–0.728、cluster CI 0.654–0.736,n 780);`7_hacking` WARN MEDIUM([S10L]results_private/m3/gate_v2/VALIDATION.md:7-13)。
- 訓練環境走子行程 transport:與 revision 2 在 320/320 首逐位元相同(max diff 0.0)([S10]M3_INTEGRATION.md:64)。
- 正式 Track A 訓練在使用者 waiver 下使用 M3,所有結果標「M3 (gate NOT_ACCEPTED; licence fields pending)」([S10]M3_INTEGRATION.md:5-6)。

**限制。** AIME test 可能與 TuneJury 預訓練重疊([S10]docs/M3_FIELDS_EVIDENCE.md:82-87),0.696 可能偏樂觀；S5 只 40 首。
**結論。** M3 的行為像「音質 RM」:不看文字、排序能力與舊 RM 相同、獎勵 4–6 kHz 低通([S10]results/m3/M3_CLUSTER_RESULTS.md:37-40)。這直接導致下面 reward-hacking monitor 的設計。

### 1.3 Track A 實驗設計與控制變因【DESCRIPTIVE】

**動機。** 在相同 prompt、相同種子、相同 GPU 型號下比較 Standard DiffusionNFT(A3)與 DDPO(A1)用 M3 訓練 10 秒純器樂的效果([S10L]docs/public/EXPERIMENT_MATRIX.md:3-8)。

**Backbone(注意矛盾)。** BENCHMARK 與計畫寫 **ACE-Step 1.5 SFT**(`acestep-v15-sft`)([S10L]docs/public/BENCHMARK_10S.md:5;[S10]PLAN_10S.md:32;[E4]METHODS.md:213-214 說 GCCA 原本用 `acestep-v15-sft`);model card 寫「ACE-Step 1.5 base, frozen」,base sha `d4dd3a93…`([THP]checkpoints/T10_A1_lr6e-4_s42_u640/MODEL_CARD.md:15),與 Expr4 Base 權重 sha `4177f600…`([E4]results/final_report.md:92)不同。本章判讀 Track A = **1.5 SFT**,model card 的 "base" 指凍結主幹。

**資料切分**(純器樂 filter v2):train_instr 1314、dev_screen_instr 78(LR 篩選，k = 0)、dev_panel_instr 20(u160/u640 評估，k = 0..15)([S10]docs/PREREG_P22_TRACK_A.md:24-28);最終凍結集從未開啟([S10]results/auto/BENCHMARK_10S_AUTO.md:69)。

**Track A 超參數(兩臂共用，除非註明)**

| 項目 | A3 Standard NFT | A1 DDPO | 出處 |
|---|---|---|---|
| LoRA | r 8、α 8、dropout 0、q/k/v/o | 同 | [THP]checkpoints/T10_A1_lr6e-4_s42_u640/MODEL_CARD.md:20 |
| LR 網格 → 選中 | {1e-5, 4e-5, 1e-4} → 1e-4 | {1e-4, 3e-4, 6e-4} → 6e-4 | [S10]math/ddpo_vs_nft/FAIR_COMPARISON_SPEC.md:84-86;[S10]results/auto/BENCHMARK_10S_AUTO.md:25-30 |
| group G / 每次更新 prompt 數 | 4 / 1 | 4 / 1 | MODEL_CARD(u640):11,36(640 updates = 2560 samples) |
| 每 clip 訓練時間步 | 4(50 步網格) | 4 | 同 :145 |
| sampler(評估) | 50 步、shift 1、guidance 1、instrumental、lyrics "[Instrumental]" | 同 | 同 :37,142-143;[S10L]docs/public/EXPERIMENT_MATRIX.md:5 |
| rollout sampler | Euler ODE,EMA old policy | Flow-SDE noise 0.7,current policy | [S10]math/ddpo_vs_nft/FAIR_COMPARISON_SPEC.md:63 |
| reference | velocity MSE 對初始 LoRA,係數 1e-4 | 轉移 KL × 0.04 | [S10]train/TRAINING_PREP.md:53 |
| 方法專屬 | nft_beta 1、adv_clip 5 | ddpo_clip 1e-4、ddpo_passes 2(每次更新 2 個 AdamW step) | MODEL_CARD(u640):28,31-33,56;[S10]math/ddpo_vs_nft/DDPO_VS_NFT.md:157 |
| old policy / EMA | old ← d·old + (1−d)·θ,d = min(0.5, 0.001·step);160 次更新時 d ≤ 0.16 | 無 EMA,每組重算 old | [S10]train/TRAINING_PREP.md:52 |
| optimizer | AdamW、wd 0.01、grad clip 1.0、LoRA A = kaiming、B = 0 | 同 | [S10]train/TRAINING_PREP.md:54-55;MODEL_CARD(u640):53,148 |
| 中止 guard | reference deviation 0.05 / 20 次更新 | 同(轉移 KL 放進該欄位) | MODEL_CARD(u640):26-27;[S10]train/TRAINING_PREP.md:73 |
| seed | 42 | 42 | MODEL_CARD(u640):141 |
| 訓練 reward | M3 adapter only(無 CLAP、無頻寬項) | 同 | [S10]docs/PREREG_P22_TRACK_A.md:49-54 |
| 更新預算 | screen 160(u160);u640 依規則未跑 | screen 160 + 正式續訓到 640 | [S10]docs/PREREG_P22_TRACK_A.md:58 |
| GPU | RTX 5070 Ti | RTX 5070 Ti | [S10]results/track_a/U160_RESULTS.md:48,75;MODEL_CARD(u640):160 |

**選擇與 guard 規則(預先登記，雜湊釘死)。** guard 失敗條件:尾段靜音 > 0.5 s、靜音比例 > 0.05、clipping > 0.001 等；選擇 = 合格且在動的 run 中 ΔM3 最大者，與其 CI 重疊者取最小 lr([S10]docs/PREREG_P22_TRACK_A.md:65-81)。
**Reward-hacking monitor**(寫於任何 M3 訓練結果之前)([S10]docs/REWARD_HACKING_MONITOR_PREREG.md:28-37):
- OVEROPT-SUSPECT = M3 上升且(CLAP 或 PQ/CE 顯著下降且 d_z ≤ −0.2,或 bw30 中位數 ≤ −10%,或 hf_ratio 顯著下降 d_z ≤ −0.3,或多樣性 ≤ 0.8 × A0)。
- DEGENERATE = ≥ 50% 片段 bw30 < 4 kHz,或非有限值，或 abort guard 觸發 → 停止。
- CLAP 與 M3 共用 CLAP encoder,不是獨立證據(同檔 :18)。

**統計。** 同 prompt、同種子配對;prompt-cluster bootstrap B = 10000;**單一訓練 seed**,CI 只涵蓋 prompt 與抽樣([S10]results/track_a/U160_RESULTS.md:5-6)。

### 1.4 數學原理(實際實作的公式)

**組內 advantage 正規化**(兩臂相同):R_i 為 M3 分數,G = 4,
A_i = (R_i − mean_G R) / (std_pop,G R + 1e-4),clip 到 ±5([S10]train/TRAINING_PREP.md:57;[S10]math/ddpo_vs_nft/DDPO_VS_NFT.md:86)。G = 4 時 |A| ≤ √3,clip 不會觸發([S10]train/TRAINING_PREP.md:49)。

**DiffusionNFT(A3)**([S10]math/ddpo_vs_nft/DDPO_VS_NFT.md:108-114,125-126):
- x_t = (1−t)x0 + tε,u = ε − x0;權重 w_i = clamp(½ + A_i/(2C), 0, 1),C = 5,β = 1(同檔 :87)。
- 隱式正負策略:v⁺ = β v_θ + (1−β) v_old、v⁻ = (1+β) v_old − β v_θ;x̂± = x_t − t v±;d± = avg|x̂± − x0|(detach、fp64、≥ 1e-5)。
- ℓ = (C/β)·avg[w·(x̂⁺ − x0)²/d⁺ + (1−w)·(x̂⁻ − x0)²/d⁻] + λ·avg(v_θ − v_ref)²,λ = 1e-4,v_ref = 初始 LoRA(B = 0)。
- 配方後等價於把 v_θ 回歸到 v_old + (A/(Cβ))·(u − v_old);G = 4 時 A/(Cβ) ∈ [−0.35, 0.35]。

**DDPO(A1)**,Flow-SDE(a = 0.7)([S10]math/ddpo_vs_nft/DDPO_VS_NFT.md:137-140,150-153):
- s_k = a√(t/(1−t)),μ_θ = x_k(1 + s_k²dt/(2t)) + v_θ(x_k)(1 + s_k²(1−t)/(2t))dt,σ_k = s_k√|dt|,log π_θ 為高斯 log-density 加總。
- 比率 ρ = exp(clamp(Δ̄, ±20)),Δ̄ = (log π_θ − log π_old)/N(逐元素平均);PPO 項 max(−A·ρ, −A·clip(ρ, 1−ε, 1+ε)),ε = 1e-4。
- KL_ik = avg(μ_θ − μ_ref)²/(2σ_k²);L = PPO + β_KL·KL,β_KL = 0.04;每次更新 2 個 pass、每 pass 一次 clip(1.0) + AdamW step。
- rollout/recompute parity:每元素 |gap| ≤ 1e-2,否則中止([S10]train/TRAINING_PREP.md:50)。
- **兩者的 reference 項不是同一個量**,原始 `reference_deviation` 不可跨臂比較([S10]math/ddpo_vs_nft/FAIR_COMPARISON_SPEC.md 第 2 節)。

**Best-of-N 期望**([S10]math/bon/THEORY_BON.md:46,107-111):對每個 prompt 的 M 個候選依 M3 排名(r = 0 最好),
U_N = Σ_r v_(r)·C(M−1−r, N−1)/C(M, N)(對所有大小 N 子集的精確平均，無 Monte Carlo);
R_N = (μ_N − μ_1)/σ_w(以組內 sd 為單位的挑選增益);常態預測 E[max of N iid N(0,1)]:N = 16 為 1.766、N = 32 為 2.070([S10]results/bon/BON_RESULTS.md:17-18)。

### 1.5 LR 篩選(dev_screen_instr 78 題,k = 0,ΔM3 vs A0)【DESCRIPTIVE】

| 臂 | lr | ΔM3 | guard | 訓練 reward 前 20 → 後 20 | 選中 |
|---|---|---|---|---|---|
| A3 NFT | 1e-5 | +0.009 | True | −0.910 → −0.939 | |
| A3 NFT | 4e-5 | +0.116 | True | −0.911 → −0.833 | |
| A3 NFT | 1e-4 | +0.572 | True | −0.906 → −0.320 | 是(網格邊緣) |
| A1 DDPO | 1e-4 | −0.007 | True | −1.024 → −1.053 | |
| A1 DDPO | 3e-4 | −0.013 | True | −1.067 → −1.015 | |
| A1 DDPO | 6e-4 | +0.099 | True | −1.077 → −1.353 | 是(網格邊緣) |

出處:[S10]results/auto/BENCHMARK_10S_AUTO.md:25-30。
- 篩選只報點估計，未報 CI(檔案只有點值)。兩臂都選在網格最大值；依規格不擴大網格([S10]docs/NEGATIVE_RESULTS.md:25)。
- A1 lr 6e-4 的訓練 reward 下降,ΔM3 卻 +0.099,只記錄未解釋([S10]docs/NEGATIVE_RESULTS.md:24)。

### 1.6 u160 開發面板(dev_panel_instr 20 題 × 16 首 = 320,配對 A0)【CONFIRMED(dev,單 seed)】

**A0 絕對值(n = 320):** M3 −0.758、CLAP 0.247、PQ 7.672、CE 6.396、CU 7.637、PC 4.378、MuQ 0.166、bw30 5406 Hz、bw30 < 4 kHz 比例 0.519([S10]results/auto/BENCHMARK_10S_AUTO.md:9)。
(A0 k = 0 單首面板:PQ 7.510、CE 6.378、CU 7.597、PC 4.436、CLAP unfused 0.434、CLAP HW3 0.261、MuQ 0.178、KL-PaSST 1.448 / 5.157([S10L]docs/public/BENCHMARK_10S.md:27-31))

| 指標(配對 Δ vs A0 [95% CI], d_z) | A3 NFT 1e-4 u160 | A1 DDPO 6e-4 u160 |
|---|---|---|
| M3 | **+0.613** [+0.510, +0.729], 2.41 | +0.085 [+0.013, +0.169], 0.47 |
| CLAP | −0.004 [−0.030, +0.021] | −0.020 [−0.036, −0.005], −0.55 |
| Audiobox PQ | +0.092 [+0.014, +0.177], 0.48 | −0.136 [−0.226, −0.043], −0.63 |
| Audiobox CE | +0.427 [+0.308, +0.558], 1.46 | −0.089 [−0.191, +0.012] |
| Audiobox CU | +0.258 [+0.174, +0.351], 1.25 | −0.256 [−0.348, −0.166], −1.20 |
| Audiobox PC | −0.140 [−0.226, −0.048], −0.66 | −0.057 [−0.121, −0.002] |
| MuQ-MuLan | −0.005 [−0.030, +0.019] | −0.029 [−0.048, −0.011], −0.68 |
| 頻譜重心 (Hz) | −723 [−844, −607], −2.61 | −126 [−185, −71], −0.93 |
| rolloff85 (Hz) | −1604 [−1839, −1370], −2.90 | −312 [−440, −195], −1.07 |
| hf_ratio(> 4 kHz) | −0.020 [−0.028, −0.013], −1.13 | −0.005 [−0.009, −0.002], −0.55 |
| bw30 (Hz) | −1799 [−2131, −1474], −2.31 | −42 [−252, +144] |
| 多樣性比 vs A0 | 0.82 | 1.00 |
| bw30 < 4 kHz 比例(A0 0.519) | 0.728 | 0.487 |
| 訓練 GPU-h(RTX 5070 Ti) | 0.42 | 0.50 |

出處:[S10]results/track_a/U160_RESULTS.md:25-37;GPU-h:[S10]results/auto/BENCHMARK_10S_AUTO.md:10,12。
**各臂絕對值:** 本面板(k 0–15)只記錄配對差；各臂在 32 候選池上的絕對值見 1.8 的 N = 1 列。

**Monitor 旗標與決策**([S10]results/track_a/U160_RESULTS.md:43-48,61-75):
- A3:REWARD_RISES、OVEROPT_SUSPECT(頻寬)、**DEGENERATE**(72.8% ≥ 50%)→ 依 N2,u640 正式訓練不啟動;`t22_formal_a3`、`t22_panel_a3_u640`、`t22_eval_a3_u640` 記為 Stopped by rule。【FAILED(停止)】
- A1:REWARD_RISES、OVEROPT_SUSPECT(CLAP、PQ/CE、頻寬),非 DEGENERATE → 依原規則繼續。
- **等預算比較只有 NFT u160 vs DDPO u160**(同 160 次更新、G = 4、同 GPU 型號);DDPO u640 是 4 倍更新，不可拿來和 NFT u160 比演算法優劣(同檔 :75)。

**觀察(未預先登記)。** A3 的 M3 增益伴隨強烈頻譜下移，與 S5 的低通偏好一致;Audiobox CE/CU/PQ 也上升、CLAP/MuQ 持平，無法在沒有聽測下區分「Audiobox 也偏好低通」與「部分是真實品質提升」(同檔 :52-53)。A1 u160 的小幅 M3 增益不轉移到任何其他指標(同檔 :54)。

### 1.7 A1 正式訓練:u349 失敗 → 重跑 → u640【FAILED(工程)→ CONFIRMED(dev,單 seed)】

- **第一次(`t22_formal_a1`)**:2026-12-16 約 17:44 +08 在第 349 次更新中止，rollout/recompute parity 每元素差 0.0128 > 1e-2;篩選時同類差常到 6–8e-3([S10]results/track_a/U160_RESULTS.md:69-72)。不是停止規則，是工程失敗；原 FAIL 保留([S10]docs/NEGATIVE_RESULTS.md:28)。
- **重跑(`t22_formal_a1_r2`)**:同 seed、從 u160 重新 fork,容忍改為「(1e-2, 5e-2] 記錄、> 5e-2 中止」;獨立審查 ADOPT,2026-12-16 18:51 +08 部署、18:57 +08 開始([S10]results/track_a/U160_RESULTS.md:73)。job 牆鐘 5640 s([S10]results/auto/BENCHMARK_10S_AUTO.md:52)。
- **放寬的容忍從未用到:** 重跑 480 次更新逐次 parity 中位數 5.6e-4、p99 4.9e-3、最大 5.5e-3,超過 1e-2 的次數 0([S10]results/track_a/A1_U160_U640.md:47)。失敗版與重跑在共同的 161–348 次更新:prompt 100% 相同、逐次 R_mean Pearson 0.710,差異來自 GPU 非決定性(同檔 :49)。

**u160 → u640(配對 Δ vs A0 [95% CI], d_z)**([S10]results/track_a/A1_U160_U640.md:7-17,21-24)

| 指標 | u160 − A0 | u640 − A0 | u640 − u160 |
|---|---|---|---|
| M3 | +0.085 [+0.013, +0.169] | **+0.680 [+0.525, +0.850]**, 1.82 | +0.595 [+0.471, +0.723] |
| CLAP | −0.020 [−0.036, −0.005] | −0.039 [−0.064, −0.016], −0.70 | −0.020 [−0.045, +0.007] |
| PQ | −0.136 [−0.226, −0.043] | +0.324 [+0.183, +0.485], 0.93 | +0.460 [+0.324, +0.593] |
| CE | −0.089 [−0.191, +0.012] | +0.645 [+0.432, +0.874], 1.26 | +0.733 [+0.543, +0.923] |
| CU | −0.256 [−0.348, −0.166] | +0.467 [+0.321, +0.637], 1.27 | +0.724 [+0.564, +0.885] |
| PC | −0.057 [−0.121, −0.002] | +0.402 [+0.250, +0.554], 1.13 | +0.458 [+0.308, +0.612] |
| MuQ | −0.029 [−0.048, −0.011] | −0.069 [−0.091, −0.045], −1.29 | −0.040 [−0.063, −0.013] |
| 頻譜重心 (Hz) | −126 [−185, −71] | −94.8 [−225.2, +31.9] | +31.1 [−59.6, +119.6] |
| bw30 (Hz) | −41.8 [−252.2, +144.3] | +173 [−117, +477] | +215 [−83, +498] |
| 多樣性比 | 0.998 | 0.848 | — |
| bw30 < 4 kHz 比例(A0 0.519) | 0.487 | 0.397 | — |
| 旗標 | REWARD_RISES、OVEROPT_SUSPECT | REWARD_RISES、OVEROPT_SUSPECT(1_clap、3_bandwidth) | — |

**學習曲線(訓練 R_mean,40 次更新窗)**:篩選段 1–160:−1.045 / −0.982 / −1.667 / −1.354;正式重跑 161–480 在 −0.903 到 −1.130 之間；481–520 −0.498、521–560 −0.288、561–600 −0.278、601–640 −0.336([S10]results/track_a/A1_U160_U640.md:30-45)。**DDPO 的 reward 要到第 480 次更新後才明顯上升。**
- u640 訓練 GPU-h 2.064(RTX 5070 Ti)([THP]checkpoints/T10_A1_lr6e-4_s42_u640/MODEL_CARD.md:160);optimizer steps = 640 × 2 passes(DDPO_VS_NFT.md:157)。
- **結論:** u640 在 M3 與四項 Audiobox 都大幅上升，但兩個文字對齊指標都下降、多樣性 0.85;沒有 A3 那種低通退化([S10]results/PHASE22D_RESULTS.md:36)。單 seed,不是方法層級結論。

### 1.8 Best-of-N(N = 1…32,M3 挑選)【CONFIRMED(dev,單訓練 seed)】

**設計。** 每模型每 prompt 32 候選(k 0–15 在 RTX 5070 Ti、k 16–31 在 RTX 5090 生成),全部在 RTX 5090 以 M3 評分；精確子集期望;prompt-cluster bootstrap B = 10000;預先登記 `PREREG_P22D_BON.md` 但**寫於看過 u160 結果之後**([S10]results/bon/BON_RESULTS.md:3;[S10]results/PHASE22D_RESULTS.md:104)。

**N = 1 與 N = 32(絕對值，括號 95% CI)**

| 模型 | N | M3 μ_N | R_N | PQ | CE | CU | CLAP | MuQ | bw30 < 4k | 出處 |
|---|---|---|---|---|---|---|---|---|---|---|
| A0 | 1 | −0.751 [−0.971, −0.555] | 0 | 7.659 | 6.384 | 7.645 | 0.2494 | 0.170 | 0.517 | [S10]results/bon/BON_RESULTS.md:13 |
| A0 | 32 | 0.473 [0.385, 0.563] | 1.851 [1.735, 1.949] | 8.144 | 7.464 | 8.137 | 0.2730 | 0.212 | 0.650 | 同檔 :18 |
| NFT u160(已停止) | 1 | −0.136 [−0.265, −0.016] | 0 | 7.762 | 6.824 | 7.885 | 0.2463 | 0.167 | 0.730 | 同檔 :49 |
| NFT u160 | 32 | 0.901 [0.739, 1.072] | 1.978 [1.823, 2.128] | 8.153 | 7.560 | 8.193 | 0.2433 | 0.209 | 0.800 | 同檔 :54 |
| DDPO u160 | 1 | −0.655 [−0.855, −0.476] | 0 | 7.539 | 6.327 | 7.427 | 0.2285 | 0.139 | 0.503 | 同檔 :85 |
| DDPO u160 | 32 | 0.469 [0.334, 0.607] | 1.724 [1.598, 1.862] | 8.059 | 7.422 | 8.060 | 0.2247 | 0.162 | 0.550 | 同檔 :90 |
| DDPO u640 | 1 | −0.075 [−0.172, 0.015] | 0 | 7.936 | 7.028 | 8.079 | 0.2078 | 0.103 | 0.389 | 同檔 :121 |
| DDPO u640 | 32 | **0.921** [0.773, 1.076] | 2.033 [1.857, 2.225] | **8.223** | 7.457 | 8.262 | 0.2235 | 0.123 | 0.650 | 同檔 :126 |

**預先登記 endpoint**([S10]results/bon/BON_RESULTS.md:155-179;[S10]results/PHASE22D_RESULTS.md:51-68):
- **PE1(M3 挑選會不會轉移到獨立品質):** 四個模型在 N = 32 的 PQ、CE 增益都顯著(Bonferroni family 12),例:A0 PQ +0.485 [0.215, 0.762]、CE +1.080 [0.762, 1.466];DDPO u640 PQ +0.287 [0.103, 0.437]、CE +0.429 [0.128, 0.701]。**CLAP 四個都無法判定。**【CONFIRMED】
- **PE2(base 抽 32 挑最好 vs RL 單次):** D = μ₃₂(A0) − μ₁(A1)。vs DDPO u640:M3 +0.548 [0.425, 0.672]、PQ +0.208 [−0.061, 0.420](無法判定)、CE +0.436 [0.105, 0.680]、CLAP +0.065 [0.014, 0.120](Bonferroni family 8)。**A0 Best-of-32 在 M3、CE、CLAP 仍勝過 DDPO u640 單次。**【CONFIRMED】
- 同 N(N = 32)DDPO u640 − A0:M3 +0.448 [0.314, 0.594];PQ +0.079 [−0.119, 0.294];CE −0.007 [−0.247, 0.235];CLAP −0.049 [−0.091, −0.006]([S10]results/PHASE22D_RESULTS.md:64)。
- 邊際遞減:四模型 PQ、CE 的 N₅₀ 都是 4;A0 PQ 從 N = 16 到 32 只再 +0.022(同檔 :66)。
- 挑選退化:M3 挑選偏向窄頻寬，A0 bw30 < 4 kHz 比例 0.517 → 0.650(CI [0.45, 0.85]);DDPO u640 0.389 → 0.650(同檔 :68)。

**數學預測 vs 實測**([S10]results/PHASE22D_RESULTS.md:72-80):A0 σ_w 預測 0.687、實測 0.661 [0.560, 0.774];A0 R₁₆ 預測 1.54、實測 1.593 [1.508, 1.665] → 兩個事前預測都在 CI 內【CONFIRMED】。R₃₂ 常態預測 2.070;A0 1.851、DDPO u160 1.724 顯著低於預測(高分尾較短)。轉移比 Q/R:A0 的 PQ 約 0.41–0.47,接近組內相關 ρ = 0.46 [0.37, 0.55]。
**成本**:A0 Best-of-32 每首生成 47.8 s(5070 Ti)/ 45.1 s(5090)+ M3 評分 1.8 s、NFE 1600;純成本兩平點約 155 首(推導值)(同檔 :86-91)。
**先前 BoN(M3 預先登記主臂，k 0–15 池):** σ_w 0.687;R(N) = 0.56 / 0.97 / 1.28 / 1.54(N = 2 / 4 / 8 / 16)([S10]results/m3/M3_CLUSTER_RESULTS.md:31)。**舊 RM 探索:** R16 = 1.47 [1.34, 1.62] 低於預測帶;Best-of-16 PQ +0.48 [+0.27, +0.70]、CE +0.88 [+0.50, +1.20],CLAP-m −0.008 [−0.036, +0.020] 不顯著([S10L]docs/public/BENCHMARK_10S.md:51-54)。
**硬體:** 同批片段在 5090 與 5070 Ti 上 M3 max|Δ| < 1e-6;但同 seed 在兩卡生成的音訊不同(相關約 0.79),k 16–31 同時換了 seed 與 GPU([S10]results/PHASE22D_RESULTS.md:96-98)。

### 1.9 Reward-hacking monitor 的評估【CONFIRMED / RETRACTED】

- 規則有發揮作用：抓到 A3 的低通移動(bw30 d_z −2.31)並停止([S10]docs/NEGATIVE_RESULTS.md:19)。
- **校準缺陷(NEGATIVE):** DEGENERATE 的絕對門檻「≥ 50% 片段 bw30 < 4 kHz」寫於沒有 A0 資料時;A0 本身 51.9% 就會觸發([S10]docs/NEGATIVE_RESULTS.md:20)。規則不改。
- **RETRACTED:** 當天提出「相對規則 share(A3) − share(A0) > 0.20 可讓 A3 繼續」是邏輯錯誤:0.728 − 0.519 = +0.209 > 0.20,同樣停止([S10]results/track_a/U160_RESULTS.md:65)。
- 後續 NFT 需新 ID 與新 protocol(`NFT_MONITOR_V2_DESIGN.md`),本兩階段未啟動【PENDING】([S10]results/track_a/U160_RESULTS.md:67)。

### 1.10 工程項目:Phase 20 G-bench、Phase 21 梯度庫

- **G-bench(RTX 5070 Ti):** 每首 1.51–1.52 s,與 G(2…32)無關，峰值 6.53 GiB,依序生成成本對 G 線性([S10]docs/EXPERIMENT_MATRIX.md:50-52)。【DESCRIPTIVE】
- **Phase 21 梯度庫(gradbank_v1_A / B):** controller 通用驗收判 FAIL(沒有交出要求的 checkpoint / trajectory / pairing 格式);資料是否可用尚未檢查([S10]docs/NEGATIVE_RESULTS.md:26;[S10]STATUS.md:36)。【FAILED】 依賴它的 Studies 1/2/4/5 梯度層級驗證全部未完成。

### 1.11 Studies 1–7(非時間延伸，舊 RM 實資料 + 推導 + MC)【NO-EFFECT / PRELIMINARY】

| Study | 結果(第一輪只用 10 題器樂 prompt 與 filter v1) | 標籤 | 出處 |
|---|---|---|---|
| 1 group size | 只得 G* ≥ 5 下界 | PRELIMINARY(INCONCLUSIVE) | [S10]docs/NEGATIVE_RESULTS.md:34 |
| 2 shrinkage advantage | G = 4 時 ESS 只 1.08–1.18;G ≥ 16 差 < 3% | NO-EFFECT | 同檔 :35 |
| 估計器 EB-running | 梯度 ESS +23.1% [22.6, 23.7](vs raw-reward oracle),換算每次更新進度最多約 +11%;結論維持現行估計器 | DESCRIPTIVE | [S10]math/estimators/RECOMMENDATION.md:15-16;[S10]STATUS.md:19 |
| 4 adaptive G | oracle Neyman 也只多 ≤ 4%;不優於固定 G | NO-EFFECT(NEGATIVE) | [S10]docs/NEGATIVE_RESULTS.md:36 |
| 5 reward uncertainty | MC-dropout 組內變異只有分數組內變異的 0.017 倍；懲罰無效或有害 | NO-EFFECT | 同檔 :37 |
| 6 adaptive reference | 30 秒 log 重播 v3 控制器持續振盪(c 0.067–4.53) | PRELIMINARY(HYPOTHESIS) | 同檔 :38 |
| 7 prompt sampling | silhouette 約 0.18;難度信度 ICC −0.024 | NO-EFFECT | 同檔 :39 |

限制:舊 RM、10 題、log 未去重(同檔 :40-41);M3 版本與真實訓練全部未做。

### 1.12 cross_rm(跨 RM 評測，舊 AIME RM 時期)【PENDING / 結果未查到】

- PREREG 寫於 2026-12-15 約 14:55(台灣時間),候選 R-AIME、Audiobox、MuQ-Eval、BT 系統身分、CLAP、MuQ-MuLan;AIME train 6240 / val 780 / test 780 對(`deepmir_local_research_wt/research/local_2026-12-15/cross_rm/PREREG.md:1-31`)。
- **第 2、3 階段結果檔未查到**:`cross_rm_2026-12-15/bench/results/` 為空;只公開了特徵索引與 s00 腳本(`deepmir_local_research_wt/research/local_2026-12-15/FILE_INDEX.md:16-18`)。
- 相關可用數字只有 M3 gate 的 AIME test 排序 0.696 vs 舊 RM 0.699(1.2 節)。

### 1.13 Track B 30 秒 Temporal(12/15–16 完成的部分)【NO-EFFECT / FAILED】

範圍：30 秒、舊 RM、seed 46、RTX 5070 Ti、24 個 development prompt;**不得與 10 秒結果混用**([S10]track_b_s46/DDPO_S46_RESULTS.md:8)。
- **DDPO s46 公平基準(預先登記):** R0A6 − A1_s46 ΔPQ −0.136 [−0.285, +0.017],未偵測到差異(加 seed 間 τ 0.1118 的敏感度 [−0.402, +0.130]);CE −0.247 [−0.446, −0.062] 顯著較差 → 「R0A6 勝過 DDPO」= False(同檔 :3,23-27)。【NO-EFFECT(假說被否證)】
- A1 − A0:PQ +0.23 [+0.07, +0.42]、CE +0.34 [+0.09, +0.61]、MuQ 文字 −0.032 [−0.056, −0.010]、CLAP HW3 −0.048 [−0.077, −0.018]、MuQ 多樣性 −0.055(p 0.046)(同檔 :34-42)。R0A6 − A0:CLAP HW3 −0.041 [−0.065, −0.016](同檔 :41)。DDPO 為 640 updates、2560 rollouts、lr 3e-4(lr 只在 seed 42 調過)(同檔 :65-66;[MS]BENCHMARK.md:53)。
- F46 絕對值(12/14 資料):A0 PQ 7.604、CE 6.968、MuQ 0.197、CLAP-m 0.237;R0A6 PQ 7.698、CE 7.057([MS]BENCHMARK.md:44,48)。
- **TTR 配對(PD3A6 / M23A6):** C2 不成立(全域偏離比 0.611 訓練紀錄 / 0.652 固定狀態，登記範圍 [0.77, 1.3])→ 只做描述，不加 seed([S10]track_b_s46/TTR_PAIR_RESULTS.md:3-10,23-25)。T5:A3 0.338、A6 0.737、PD3A6 0.613、M23A6 0.382(同檔 :44-49)。【FAILED(控制條件)】
- **MQAScore s46(描述性):** A1 − A0 −0.015 [−0.093, +0.073]([S10]docs/NEGATIVE_RESULTS.md:49)。

---

## 第二部分 P4_EXPR4_FORMAL(團隊正式規格:ACE-Step 1.5 Base + M3)

### 2.1 動機與比較組

團隊正式規格(P0):用同一個凍結 M3 訓練 DDPO 與 DiffusionNFT,比較兩者相對原始 ACE-Step 1.5 **Base** 的生成品質、文字一致性與人類偏好；單一 seed 42、純器樂、每首 10 秒；不加 Best-of-N、reward shaping 或大規模調參([E4]SPEC.md:7-15)。

| ID | 模型 | 微調 | Reward | LR(規格固定) |
|---|---|---|---|---|
| A0 | ACE-Step 1.5 Base | 無 | 無 | — |
| A1 | 同 Base | DDPO + LoRA | M3 | 6e-4 |
| A3 | 同 Base | DiffusionNFT + LoRA | M3 | 1e-4 |

出處:[E4]SPEC.md:9-13。此設計**無法**單獨估計 M3 相對其他 RM 的效果(同檔 :7)。

### 2.2 資料切分(200 / 20 / 100 + 20 human)【DESCRIPTIVE】

| Split | 數量 | 篩選 | 出處 |
|---|---|---|---|
| Train | 200 | 只文字篩選(train 側 2663 列 → 436 通過 → 去重 400 → 取 200) | [E4]results/final_report.md:76-79 |
| Validation | 20 | 同上 | 同上 |
| Test | 100 | 781 候選 → 文字剔除 661、HTDemucs 人聲 14、無法解碼 5、音質 1;人聲門檻：整段 ≥ 0.20 或任一 2 秒窗 ≥ 0.45 | 同檔 :60-67 |
| Human blind | 20(test 子集，生成前 seed 42 抽出) | — | 同檔 :83 |

- 320 個 YouTube ID 互不重複、無跨 split 重疊([E4]results/final_report.md:82)。
- **偏離:** 允許的 held-out 池只有 64 首合格，依固定順序從 train 側補 36 首(同檔 :73,326-328)。
- 公開版 `configs/data.yaml` 把一個排除池名稱遮蔽為 `frozen_candidate_list`(同檔 :365);本章只引用公開版。
- 音訊來源：課程 TA 提供的 MusicCaps 壓縮檔 5367 首(同檔 :43-46)。

### 2.3 CFG 1.0 決定

三組 guidance 皆為 1.0(關閉 CFG),在任何結果前宣告;ACE-Step 對 Base 的預設是 7.0。理由:DiffusionNFT 設計不用 CFG;規格指定的 lr 與經審查的 DDPO log-prob 重算都在 1.0 下建立([E4]results/final_report.md:329-331)。

### 2.4 Expr4 超參數總表(後續總表基準)

| 項目 | A1 DDPO | A3 DiffusionNFT | 出處 |
|---|---|---|---|
| Backbone | ACE-Step 1.5 Base(`ACE-Step/acestep-v15-base` commit e432212f,`model.safetensors` sha `4177f600…`,MIT);ACE-Step code `ca1e85fe`;未用 Turbo/SFT | 同 | [E4]results/final_report.md:91-95 |
| VAE / 文字編碼器 | 官方(Qwen3-Embedding-0.6B),凍結 | 同 | 同檔 :94,121-123 |
| Reward | M3(Robust_RM 087c9469,`M3_best.pt` 07e44165…,adapter r2),子行程伺服器，文字 = 生成器收到的 caption | 同 | [E4]configs/expr4.yaml:64-73;[E4]results/final_report.md:98-109 |
| 長度 / 取樣率 | 10.0 s、48 kHz stereo、instrumental、lyrics "[Instrumental]" | 同 | [E4]configs/expr4.yaml:8-11 |
| 推論 sampler | 50 步、shift 1.0、guidance 1.0、LM planner 關、float32 WAV | 同 | 同檔 :30-36 |
| rollout sampler | Flow-SDE(a = 0.7),current LoRA(on-policy) | Euler ODE,θ_old | 同檔 :47-48;[E4]results/final_report.md:151,166 |
| LoRA | r 8、α 8、dropout 0、q/k/v/o、init seed 42(A kaiming、B = 0);可訓練 5,505,024(全模型 2,399,377,542 的 0.23%) | 同 | [E4]configs/expr4.yaml:37;[E4]results/final_report.md:116-118 |
| Optimizer | AdamW β (0.9, 0.999)、ε 1e-8、wd 0.01;scheduler constant;grad clip 1.0 | 同 | [E4]configs/expr4.yaml:38-40 |
| Precision | decoder bf16 autocast、LoRA master fp32、TF32 關 | 同 | 同檔 :41 |
| LR | 6e-4 | 1e-4 | 同檔 :22-23 |
| Rounds / prompts per round / G | 200 / 1 / 4 | 同 | 同檔 :24-26 |
| Total rollouts | 800 | 800 | [E4]results/final_report.md:24-25 |
| Optimizer steps / backward / skipped / 零變異 | 200 / 3200 / 0 / 0 | 200 / 3200 / 0 / 0 | 同檔 :143-146 |
| 每 clip 訓練時間步 | 4(50 步網格) | 4 | [E4]configs/expr4.yaml:42 |
| Advantage | A_i = (R_i − mean R)/(std_pop R + 1e-4),clip ±5;std = 0 時 A = 0 但仍 step | 同 | 同檔 :43-44 |
| 方法專屬 | clip_range 1e-4、inner_epochs 1、first-pass limit 5e-5、parity 記錄 > 1e-2 / 中止 > 5e-2 | β 1.0、A_max 5、r = clamp(0.5 + clip(A, −5, 5)/10, 0, 1) | 同檔 :46-57;[E4]results/final_report.md:167 |
| Reference 係數 | KL β = 0.04(轉移 KL,參考 = 初始 LoRA) | c_ref = 1e-4(velocity MSE,v_ref = 初始 LoRA) | [E4]configs/expr4.yaml:50,56 |
| EMA | 無(old 在每輪由 current 重算) | old-policy EMA:θ_old ← d·θ_old + (1−d)·θ,d = min(0.5, 0.001·round);實際 d 0.001 → 0.2,未到上限;**評估用 current θ,不用 EMA** | 同檔 :57;[E4]results/VERIFY_FINAL_REPORT.md:25;[E4]results/final_report.md:175-176 |
| Guards | 靜音峰值 1e-4 × 3 輪 → FAIL;reference deviation 0.05(20 輪平均)只警示 | 同 | [E4]configs/expr4.yaml:58-62 |
| Checkpoints / 最終比較 | 0/50/100/150/200;第 200 輪 | 同 | 同檔 :27;[E4]SPEC.md:51-52 |
| Validation | 20 prompt × 1 首 / checkpoint,seed 跨輪跨方法共用;第 0 輪共用 | 同 | [E4]results/final_report.md:180-181 |
| Test 推論 | 100 prompt × 1 首、三組共用 seed;第 200 輪 checkpoint(DDPO `bd2a8350…`、NFT `12ccf16a…`);重試 0 | 同 | 同檔 :182-187 |
| 峰值正規化 | ACE-Step 官方輸出把每首峰值正規化到 −1 dBFS(rollout/val/test 一致) | 同 | 同檔 :188-190 |
| 訓練 GPU / 時間 | RTX 5070 Ti,job 1556,2341 s(9.9 s/輪) | RTX 5070 Ti,job 1557,2101 s(8.9–9.0 s/輪) | 同檔 :201-202 |
| 峰值 VRAM / RAM | trainer 7.14 GB、全卡 10.9 GB / 5.95 GB | 7.14 GB、10.9 GB / 5.73 GB | 同上 |
| Test 生成 GPU | RTX 5090(job 1558,159.4 s) | RTX 5090(job 1559,155.8 s);Base job 1554,155.0 s | 同檔 :203 |
| 訓練設定指紋 | 6dd49a65(兩組相同，差別只在演算法與 lr) | 同 | 同檔 :124 |

### 2.5 數學(Expr4 的實作差異)

- **DDPO:** μ、σ 同 1.4 節;L = mean_{i,k}[max(−A_i ρ, −A_i clip(ρ, 1−c, 1+c)) + β KL_k],ρ = exp((log p_θ − log p_old)/(T·C)),c = 1e-4,β = 0.04,KL_k = mean‖μ_θ − μ_ref‖²/(2σ_k²)([E4]METHODS.md:65-79)。**只有一個 inner epoch → ρ ≡ 1,clip 不作用，梯度就是 score-function 估計 −A_i ∇log p_θ**(同檔 :84-86)。這是與 Track A(2 passes)最重要的差別([E4]METHODS.md:219)。
- **DiffusionNFT:** L = (A_max/β)·mean[r‖x_t − t v⁺ − x₀‖²/w⁺ + (1−r)‖x_t − t v⁻ − x₀‖²/w⁻] + c_ref·mean‖v_θ − v_ref‖²,w± 為 detach 的 fp64 平均絕對誤差(≥ 1e-5)、A_max = 5、c_ref = 1e-4;移植自官方 `train_nft_sd3.py`(NVlabs commit cbb14f84)([E4]METHODS.md:123-138)。

### 2.6 正式結果 Table 1(test100,MusicCaps reference)【CONFIRMED(單 seed)】

| Model | CLAP ↑ | FAD ↓ | KL-PaSST ↓ |
|---|---|---|---|
| ACE-Step 1.5 Base | **0.2486** [0.2225, 0.2737] | 6.34 [5.41, 9.48] | 1.520 [1.284, 1.793] |
| + DDPO (M3) | 0.2306 [0.2043, 0.2569] | **6.29** [5.28, 9.41] | **1.504** [1.284, 1.749] |
| + DiffusionNFT (M3) | 0.1350 [0.1116, 0.1591] | 12.23 [10.08, 15.77] | 2.043 [1.725, 2.391] |

出處:[E4]results/final_report.md:241-245;未四捨五入值 [E4]results/table1_objective.csv:2-4(Base 0.24855 / 6.33926 / 1.52028;DDPO 0.23064 / 6.28576 / 1.50448;NFT 0.13496 / 12.23219 / 2.04283)。

**相對 A0 的配對差**([E4]results/final_report.md:251-254)

| 比較 | ΔCLAP | ΔFAD | ΔKL-PaSST | 判讀 |
|---|---|---|---|---|
| DDPO − Base | −0.0179 [−0.0291, −0.0074](36% 題目變好) | −0.05 [−0.29, +0.18] | −0.016 [−0.101, +0.057] | CLAP 顯著小幅變差;FAD、KL n.s. |
| NFT − Base | −0.1136 [−0.1409, −0.0866](16% 題目變好) | +5.89 [+4.07, +7.18] | +0.523 [+0.336, +0.712] | 三項皆顯著變差 |

- **評估器:** CLAP = `music_audioset_epoch_15_esc_90.14.pt`(HTSAT-base、無 fusion、與 HW3 相同)48 kHz、原始 caption cosine;FAD = VGGish 16 kHz 128 維，每組 100 首共 1000 frame 對 100 reference 算一個 set-level 值，與 scipy `sqrtm` 一致；KL-PaSST = `passt-s-f128-p16-s10-ap.476-swa` 32 kHz、KL(ref ‖ gen)([E4]results/final_report.md:216-229)。
- **參考值:** reference 對 caption 的 CLAP 0.331;兩半各 50 首 reference 互算 FAD 5.01 ± 0.47(100 首規模的噪音底)(同檔 :232-233)。
- **統計:** CLAP/KL 為 prompt bootstrap B = 10000;FAD 為 prompt bootstrap B = 1000(`[E4]results/set_metrics.json` 的 `protocol/bootstrap`;[E4]results/final_report.md:225)。FAD 的 bootstrap 因重抽重複樣本而偏高(CI 不對稱，例 Base 6.34 [5.41, 9.48])。
- **test100 上沒有 M3 或 Audiobox:** P4 正式報告只算 CLAP/FAD/KL(規格主表只允許三項，[E4]SPEC.md:78-84)。**test100 的 M3、Audiobox:未查到(本階段未計算)。**
- 獨立驗算:VERIFY_FINAL_REPORT 判 PASS-WITH-FIXES,Table 1 九個平均與九個 CI 全部吻合([E4]results/VERIFY_FINAL_REPORT.md:1,7-8)。

### 2.7 Validation M3、學習曲線與頻譜【DESCRIPTIVE】

**val20 M3(20 首平均，無 CI)**([E4]results/final_report.md:262-265)

| 輪次 | 0(Base) | 50 | 100 | 150 | 200 |
|---|---|---|---|---|---|
| DDPO | −0.922 | −0.911 | −0.898 | −0.880 | −0.928 |
| DiffusionNFT | −0.922 | −0.884 | −0.562 | **−0.127** | −0.245 |

**val20 CLAP(事後以 CPU 補算)**:DDPO 0.258 / 0.255 / 0.260 / 0.251 / 0.234;NFT 0.258 / 0.264 / 0.271 / 0.244 / 0.161([E4]results/final_report.md:279-287)。

**訓練 reward(每 25 輪平均原始 M3;本章以 `[E4]results/training_logs.csv` 的 `reward_mean` 重算，與報告列出的 5 個窗吻合)**

| 輪次 | 1–25 | 26–50 | 51–75 | 76–100 | 101–125 | 126–150 | 151–175 | 176–200 |
|---|---|---|---|---|---|---|---|---|
| DDPO | −0.978 | −1.037 | −0.978 | −0.914 | −1.041 | −0.989 | −0.948 | −0.834 |
| NFT | −0.790 | −0.866 | −0.823 | −0.626 | −0.359 | −0.203 | **+0.166** | −0.300 |

- clip 前梯度範數中位數:DDPO 0.0008 → 0.0014;NFT 0.008(1–25)→ 0.140(176–200,最大 3.92)([E4]results/final_report.md:271-275)。
- 圖:`deepmir_local_research_wt/expr4/results/figure1_training_reward.png`(訓練 reward)、`figure2_objective.png`(Table 1 長條圖)。

**NFT 第 176–200 輪不穩定**([E4]results/final_report.md:302-306):梯度範數中位數 0.140 = 第 151–175 輪的 3.9 倍、第 1–25 輪的 17 倍；訓練 reward +0.166 → −0.300,組內 sd 加倍(1.02 vs 0.46,[E4]results/VERIFY_FINAL_REPORT.md:12);‖v_θ − v_ref‖² 第 200 輪 20 輪平均 0.309、單輪 1.565,第 196–200 輪觸發警示；val M3 −0.127 → −0.245。依規格比較第 200 輪，沒有改用第 150 輪(同檔 :307)。
**DDPO:** 對參考 KL 最大 0.0104、最後 0.0003,無警示;log-prob 重算逐元素最大差 0.0033、事件 0 次(同檔 :160,308)。

**頻寬診斷(不列主表)**([E4]results/final_report.md:293-300)

| 集合 | 頻譜重心 Hz | rolloff85 Hz | > 4 kHz 能量比 | bw30 Hz |
|---|---|---|---|---|
| Test reference | 1996 | 3828 | 0.0318 | 5798 |
| Test Base | 2167 | 4094 | 0.0318 | 5562 |
| Test DDPO | 2214 | 4205 | 0.0363 | 6112 |
| Test NFT | **632** | **868** | **0.0005** | **1697** |
| Val NFT 第 0 → 200 輪 | 1645 → 581 | — | 0.0072 → 0.0001 | 4523 → 1702 |
| Val DDPO 第 0 → 200 輪 | 1645 → 1703 | — | 0.0072 → 0.0090 | 4523 → 5079 |

### 2.8 真人盲聽【PENDING(12/16)】

20 題 × 3 組 = 60 首，三選一(overall / quality / text),隨機基準 33.33%([E4]SPEC.md:88-100)。12/16 正式報告時 0 份回覆,Table 2 全部 Pending,不模擬([E4]results/final_report.md:31,258;[E4]results/table2_human.md)。盲測音檔保留原始響度未正規化，可能影響投票(同檔 :382)。後續盲聽結果屬 P7,不在本章。

### 2.9 偏離規格、限制與結論

**偏離**([E4]results/final_report.md:326-341):test 從 train 側補 36 首;CFG 1.0;lr 是在 **1.5 SFT** 上選的(Track A Phase 22),不是 Base([E4]METHODS.md:237-238);DDPO 適配(Flow-SDE、KL、每 clip 4 步、1 inner epoch);訓練 smoke 先失敗一次(675 個非 LoRA 參數 `requires_grad=True`,權重雜湊未變)後修正;正式流程由 controller 分階段提交。
**限制**(同檔 :347-356):單 seed;FAD 只 100 首(噪音底約 5.0);KL-PaSST 主要反映 prompt 模糊度;train/val 只做文字篩選;M3 授權未確認;人評未完成。
**結論(可量測):** NFT 在此設定確實大幅提高 M3(val +0.677),但三項客觀指標都顯著變差、頻寬大幅縮減;DDPO 在 200 次更新內 M3 與三項指標幾乎不變，只有 CLAP 小幅下降(同檔 :312-315)。**「reward hacking」與「DDPO 更新太小」在原報告中標為推測**(同檔 :317-320)。

---

## 第三部分 跨 P3 / P4 綜合判讀(供總報告第 4 節使用)

**Q1 NFT 為什麼比 Base 差?**【可量測部分 CONFIRMED,因果部分 PRELIMINARY】
- 兩個 backbone 都出現同方向：Track A(SFT,160 次更新)M3 +0.613、bw30 −1799 Hz、重心 −723 Hz([S10]results/track_a/U160_RESULTS.md:25,35,32);Expr4(Base,200 輪)test 重心 2167 → 632 Hz、bw30 5562 → 1697 Hz([E4]results/final_report.md:296,298)。
- 方向與 M3 的反事實低通偏好一致(S5:6 kHz +0.20、4 kHz +0.25,CI > 0)([S10]results/m3/M3_CLUSTER_RESULTS.md:29);連 Best-of-N 挑選也把窄頻寬比例從 0.517 推到 0.650([S10]results/PHASE22D_RESULTS.md:68)。
- 差別：Track A 時 Audiobox PQ/CE/CU 上升、CLAP 持平;Expr4 時 CLAP −0.114、FAD 幾乎翻倍，且第 176–200 輪梯度暴增、偏離 1.565。可能因素(未分離):backbone(SFT vs Base)、更新數(160 vs 200)、晚期不穩定。沒有 checkpoint 150 的 test 評估，無法判斷「早停」是否會好很多(依規格本來就不做)。

**Q2 DDPO 為什麼和 Base 差不多?**【PRELIMINARY,證據支持「更新量不足」】
- Expr4 DDPO 只有 1 inner epoch(ρ ≡ 1)、200 個 optimizer step,梯度範數中位數 ~1e-3(NFT 的 1/10 到 1/100)、KL 最後 0.0003([E4]results/final_report.md:271-275,308)。
- Track A DDPO 用 2 passes/更新，到 u160(320 steps)ΔM3 只 +0.085;訓練 reward 到第 480 次更新後才上升，u640(1280 steps)才 +0.680([S10]results/track_a/A1_U160_U640.md:7,30-45)。Expr4 的 200 steps 落在「尚未起飛」的區間內。
- lr 6e-4 是在 SFT 上選的([E4]METHODS.md:237-238),Base 上未調。

**Q3 M3 是否適合繼續當 reward?**【CONFIRMED 的弱點清單】
- 文字不敏感(S3 +0.009 [−0.146, 0.171])、AIME 排序 0.696 ≈ 舊 RM 0.699 且可能有污染、獎勵低通([S10]results/m3/M3_CLUSTER_RESULTS.md:27-29;[S10]M3_INTEGRATION.md:31)。
- CLAP 與 M3 共用 encoder,CLAP 不是完全獨立證據([S10]results/auto/BENCHMARK_10S_AUTO.md:71)。
- M3 挑選能轉移到 Audiobox PQ/CE,但不轉移到 CLAP(四個模型都無法判定)([S10]results/bon/BON_RESULTS.md:155-166)。
- A0 Best-of-32 在 M3/CE/CLAP 勝過最好的 RL 單次(DDPO u640)([S10]results/PHASE22D_RESULTS.md:55-62)。

**本兩階段被否證或撤回的假說:** 「R0A6 勝過 DDPO」(Track B s46);「相對頻寬規則可讓 A3 繼續」(RETRACTED);「M3 像偏好 RM(P5 pattern)」不成立(ρ_CE 0.66、ρ_PQ 0.54 > 0.5,[S10]results/m3/M3_CLUSTER_RESULTS.md:31);Study 4 adaptive G 不優於固定 G;舊 RM BoN 的 P2 預測帶不成立。
**被確認的預測:** M3 BoN 的 σ_w 與 R₁₆ 事前預測都在實測 CI 內([S10]results/PHASE22D_RESULTS.md:74-78)。

---

### 4. 不可直接比較的結果(原因)

| 結果 | 不可比的對象 | 原因 |
|---|---|---|
| Track A(dev_panel_instr 20、dev_screen 78) | Expr4 test100 / val20 / Phase 2 D100 | backbone 不同(1.5 SFT vs Base);prompt 集不同;DDPO 2 passes vs 1 inner epoch;更新數不同;CLAP 定義不同(Track A 的 CLAP 是 monitor 用的 LAION-CLAP,Expr4 是 HW3 music checkpoint) |
| Track A NFT u160 | DDPO u640 | 更新數 160 vs 640(4 倍),且 NFT 依規則停止([S10]results/track_a/U160_RESULTS.md:75) |
| BoN 池(k 0–31) | u160/u640 面板(k 0–15) | 候選數不同、k 16–31 換 GPU 型號(5090)與 seed;A0 M3 −0.751(池)vs −0.758(面板) |
| Expr4 val20 M3 | Expr4 test100 | 不同 prompt 集;val 無 CI、n = 20;test 沒算 M3 |
| Expr4 test100 | Phase 2 dev D100 | test100 是鎖定正式 test;D100 是 development 集 |
| Track B s46(30 秒、舊 RM) | 任何 10 秒結果 | clip 長度、RM、prompt 集、seed 都不同 |
| M0–M3 val PA | gate AIME 0.696 | 不同資料集(Music Arena val 77 對 vs AIME test 780 對) |

### 5. 未查到 / 矛盾清單

1. **M0–M3 在 test 集(Music Arena 256、MusicPrefs 206、CMI-Pref 406、MUSDB 50)的 PA/DA/MA:未查到。** α、β 的精確定義:未查到。
2. **cross_rm 第 2、3 階段結果:未查到**(`cross_rm_2026-12-15/bench/results/` 為空)。
3. **Expr4 test100 的 M3、Audiobox:未查到**(P4 未計算)。
4. **Track A backbone 矛盾:** model card 寫 "ACE-Step 1.5 base"([THP]…/MODEL_CARD.md:15),BENCHMARK_10S、PLAN_10S、Expr4 METHODS 都說是 SFT;base sha 也與 Expr4 Base 不同。本章採 SFT。
5. Track A 各臂在 k 0–15 面板上的絕對值未直接記錄(只有 Δ);以 BoN N = 1(k 0–31)的絕對值代替，兩者候選集不同。
6. LR 篩選只有點估計，沒有 CI。
7. Phase 21 梯度庫資料是否可用：未檢查。
8. 10 秒 MQAScore、10 秒盲聽：未執行(PENDING)。
9. Expr4 val20 M3 沒有 CI;Expr4 validation CLAP 是事後補算([E4]results/final_report.md:285-286)。
10. 舊版 `[S10L]docs/public/STATUS.md` 仍寫「A3/A1 Pending(等 RM)」,已被 `[S10]STATUS.md`(12/16 晚)取代；引用以後者為準。


# 第 4 部分　Phase 2 / Phase 3:分析、數學與機制

> 來源檔:`tmp/inventory_20261222/sections/S3_phase2_phase3_analysis.md`(盤點 agent 撰寫，數字附 `路徑:行號`)。

## S3　Phase 2（12/17–12/20）與 Phase 3（12/21–）：分析、數學與機制

- **範圍：** Expr4 延伸研究 Phase 2／2X 與 Phase 3。每個研究方向寫研究動機、數學、設計、控制變因、結論、統計顯著性、限制與標籤。數值主表由另一份 section 產出，本節只列代表性數字。
- **撰寫：** 2026-12-22，唯讀盤點。沒有連線叢集，也沒有改動任何既有檔案。
- **遠端快照：** `report_latest/` 是遠端報告 pipeline 輸出的本機複本，建置於 2026-12-21 16:51Z（台灣 12/22 00:51）。在這之後才完成的實驗不在其中，本節一律標為 PENDING／未查到。
- **自算內容：** 標「自算」的數字是我從已開啟的檔案直接算出來的；標「我的綜合」「HYPOTHESIS」的是推論。兩者都不是原文件的結論。

---

### 0. 讀法

#### 0.1 資料層級

| 層級 | 定義 | 本節用法 | 出處 |
|---|---|---|---|
| D100 開發集 | 從 train 端 pool 挑出 100 個 MusicCaps prompt，排除 Expr4 train／val／test／human；每 prompt 1 首、CFG 1、50 步、10 s；FAD／KL-PaSST 對照 D100 的 10 s 參考音檔 | Phase 2 的所有 GQ 與 CI（development 證據） | PRE:15–29 |
| V20 validation | Expr4 validation 20 首，訓練中監測 | 學習曲線 | PRE:27 |
| Phase 3 validation | 20 個 VAL prompt，用來選 checkpoint | Phase 3 選點 | P3SPEC:23 |
| 正式 test | Expr4 test 100 首。Phase 2 不得使用（PRE:12–13）；Phase 3 只使用一次（P3T:7）；Phase 1 原始臂的 test 統計見 P1A:102–109 | Phase 3 結果、Phase 1 參照 | 同左 |
| 真人盲聽 | 本節開啟的文件顯示為 PENDING（BLS:9–11；P3H 無資料）；之後各版問卷的狀態見 S4 | 本節不引用任何人評結論 | BLS、P3H |

#### 0.2 GQ 品質門檻

- 一律相對同卡 Base 判定：CLAP 95% CI 下界 ≥ −.01、FAD 上界 ≤ +.50、KL-PaSST 上界 ≤ +.05。〔HO:47；W26L:54〕
- **PASS：** 三個界都通過，且至少一項獨立指標有改善。
- **NONINF：** 三個界都通過但沒有改善。這是非劣，不是等價。〔P3T:29–30〕
- **FAIL：** 其餘情形。

#### 0.3 統計顯著性的共同限制（全節適用）

- **CI 的來源：** prompt-paired bootstrap，4,000 次；FAD 用 1,000 次並重估 cohort。它只涵蓋 prompt 抽樣，**不含訓練 seed 變異**。〔T:matched_lr:3；INC:3〕
- **直接證據：** 同一設定重跑兩次，CI 也會排除 0，所以「CI 排除 0」不等於「跨 seed 可重現」。
  - 5090 rep3 − rep2：ΔFAD +0.924 [+0.344, +1.584]，ΔM3 −0.194 [−0.330, −0.049]。〔T:training_variability:7〕
  - 5070 Ti rep3 − ctrl：ΔFAD +1.420 [+0.803, +2.200]。〔T:training_variability:11〕
- **同設定重跑的絕對 FAD：** 5090 為 18.0／13.6／14.6（SD 2.31），5070 Ti 為 15.4／13.4／14.8（SD 1.03）〔RA:94–95〕，差距可達約 4.4 FAD〔RA:227〕。單 seed 的差異若小於這個範圍，不能解讀為設定效果〔V1P:110–113〕。
- **Phase 3 的「replicated」：** 指三個 seed 同號且 s42 的 CI 排除 0。這是同號陳述，不是 seed 層級的檢定。〔P3T:15–19〕

#### 0.4 標籤

| 標籤 | 意義 |
|---|---|
| CONFIRMED | 預註冊，且已重現（或是數學推導加獨立重推導） |
| DESCRIPTIVE | 描述性：單 seed，或未預註冊 |
| PRELIMINARY | 只有部分 seed，或只有中間結果 |
| FAILED | 方法沒有通過自己的 gate |
| NO-EFFECT | 沒有可偵測的效果 |
| PENDING | 尚未產生結果 |
| RETRACTED | 先前的說法已撤回或修正 |

#### 0.5 來源代號

路徑相對於 `深度學習於音樂分析及生成/`。`report_latest/` 不在該資料夾內，是遠端快照的本機複本。

| 代號 | 路徑 |
|---|---|
| PRE | `expr4_phase3_wt/expr4/ext/docs/PREREG.md` |
| R1219 | `expr4_phase3_wt/expr4/ext/docs/PHASE2_RESULTS_2026-12-19.md` |
| INC | `expr4_phase3_wt/expr4/ext/docs/PHASE2_INCREMENT_2026-12-20.md` |
| NUM | `expr4_phase3_wt/expr4/ext/docs/NUMERICAL_AUDIT_2026-12-20.md` |
| P1A | `expr4_phase3_wt/expr4/ext/docs/P1A_LEARNING_CURVE_AND_REWARD_HACKING.md` |
| Q4S | `expr4_phase3_wt/expr4/ext/docs/PHASE2_Q4_SELECTION.md` |
| MATH | `expr4_phase3_wt/expr4/ext/docs/EXPR4_EXTENSION_MATH.md` |
| AMD | `expr4_phase3_wt/expr4/ext/docs/PHASE2_AMENDMENT.md` |
| EF | `expr4_phase3_wt/expr4/ext/docs/PHASE2_W25EF.md` |
| WS2 | `expr4_phase3_wt/expr4/ext/docs/PHASE2_WS2_2026-12-20.md` |
| W25I | `expr4_phase3_wt/expr4/ext/docs/PHASE2_W25I_PREREG.md` |
| W25K | `expr4_phase3_wt/expr4/ext/docs/PHASE2_W25K_PREREG.md` |
| W25L | `expr4_phase3_wt/expr4/ext/docs/PHASE2_W25L_PREREG.md` |
| W25N | `expr4_phase3_wt/expr4/ext/docs/PHASE2_W25N_PREREG.md` |
| W25O | `expr4_phase3_wt/expr4/ext/docs/PHASE2_W25O_PREREG.md` |
| LOO | `expr4_phase3_wt/expr4/ext/docs/PHASE2_W25R_RUB_LOO_PREREG.md` |
| V1P | `expr4_phase3_wt/expr4/ext/docs/PHASE2_V1_VS_15_PREREG.md` |
| V1I | `expr4_phase3_wt/expr4/ext/docs/PHASE2_V1_IMPL.md` |
| V1D | `expr4_phase3_wt/expr4/ext/docs/PHASE2X_V1DDPO_PREREG.md` |
| AR2P | `expr4_phase3_wt/expr4/ext/docs/PHASE2X_AR2_PREREG.md` |
| W26F | `expr4_phase3_wt/expr4/ext/docs/PHASE2X_W26F_PREREG.md` |
| W26L | `expr4_phase3_wt/expr4/ext/docs/PHASE2X_W26L_PREREG.md` |
| REGP | `expr4_phase3_wt/expr4/ext/docs/PHASE2X_REG_PREREG.md` |
| RUBP | `expr4_phase3_wt/expr4/ext/docs/PHASE2X_RUBRIC_PREREG.md` |
| DB3 | `expr4_phase3_wt/expr4/ext/docs/PHASE2_DDPO_B3_PREREG.md` |
| AUD | `expr4_phase3_wt/expr4/ext/docs/NFT_OFFICIAL_RUBRIC_AUDIT.md` |
| MTH | `expr4_phase3_wt/expr4/METHODS.md` |
| IR26I | `expr4_phase3_wt/expr4/phase3/reviews/INDEPENDENT_REVIEW_P26I.md` |
| HO | `expr4_phase3_wt/notes/RESEARCH_HANDOFF_LATEST.md` |
| RPT | `expr4_phase3_wt/notes/expr4_phase2_report/EXPR4_PHASE2_RESEARCH_REPORT_20261220.md` |
| RCM | `expr4_phase3_wt/notes/expr4_phase2_report_drafts/ROOT_CAUSE_EVIDENCE_MATRIX.md` |
| OUT | `expr4_phase3_wt/notes/expr4_phase2_report_drafts/REPORT_DRAFT_OUTLINE.md` |
| BRV | `expr4_phase3_wt/notes/expr4_phase2_reviews/RUBRIC_BRANCH_REVIEW_9954a3b.md` |
| P3SPEC | `expr4_phase3_wt/expr4/phase3/docs/PHASE3_SPEC_TEAMMATE.md` |
| P3PRE | `expr4_phase3_wt/expr4/phase3/docs/PHASE3_PREREG.md` |
| P3M | `expr4_phase3_wt/expr4/phase3/docs/MATH_CHECKS_P3.md` |
| P3S42 | `expr4_phase3_wt/expr4/phase3/docs/P3_S42_TEST_RESULTS_20261221.md` |
| P3T | `expr4_phase3_wt/expr4/phase3/docs/P3_THREE_SEED_RESULTS_20261221.md` |
| P3E | `expr4_phase3_wt/expr4/phase3/docs/P3E_PREREG.md` |
| P3AUD | `expr4_phase3_wt/expr4/phase3/docs/P3_SPEC_STATUS_AUDIT_20261221.md` |
| P3FR | `expr4_phase3_wt/expr4/phase3/final_report.md` |
| S0 | `expr4_phase3_wt/expr4/phase3/docs/offline_report.md` |
| P3TS | `expr4_phase3_wt/expr4/phase3/tables/training_stability.csv` |
| P3H | `expr4_phase3_wt/expr4/phase3/tables/table07_human_preference.md` |
| PROG | `expr4_phase3_wt/expr4/presentation_20261222/RESEARCH_PROGRESS_20261221.md` |
| BLS | `final_project/deliverables_20261221/BLIND_LISTENING_STATUS.md` |
| RA | `report_latest/REPORT_ASSETS.md` |
| RCPT | `report_latest/RECEIPT.json` |
| T:&lt;name&gt; | `report_latest/tables/<name>.md`（`reg_shape`、`rubric_port`、`rsf_single_factor` 另有同名 `.csv`） |
| B3J／B3T | `report_latest/b3_ddpo/ddpo_vs_nft_b3_summary.json`／`ddpo_vs_nft_b3_table.md` |

---

### 1. Reward hacking、低通偏好與頻譜

**動機：** Phase 1 的正式 NFT 讓 M3 上升，但在正式 test 上 CLAP −0.114、KL +0.523、FAD +5.89（Holm 校正）〔P1A:102–109〕。本節要確認三件事：
- (a) M3 本身是否偏好低通；
- (b) NFT 是否沿這個方向移動；
- (c) 在 M3 相同時，品質是否較差。

**數學：**
- **NFT 的 reward tilt：** group-std advantage A = (R − R̄)/(s + 1e-4)。G = 4 時 |A| ≤ √3，r = 0.5 + A/10 ∈ [0.327, 0.673]，所以 A_max = 5 的 clip 永遠不會生效。每次完整的目標步讓平均 reward 上升 s/5，與 reward 的尺度無關（複製子動態）。〔MATH:22, 186–212〕
- **含意：** NFT 只看 group 內的排序。只要某個方向能讓 M3 穩定區分樣本，它就會被推動，包括與品質無關的頻譜方向。
- **X05 來源交互：** Δ = [M3(LPF(x_Base)) − M3(x_Base)] − [M3(LPF(x_ref)) − M3(x_ref)]，即低通處理在 Base 片段上的效果減去在參考音檔上的效果。〔INC:54〕

**設計與控制：**
- **X05：** 對 D100 參考與 Base 片段做 4 kHz 低通，並設五種控制：loudness 恢復、RMS 恢復、未補位準、gain-matched、gain-only，外加 FFT null。〔INC:56–63〕
  - 68 題與先前的 32 題互不相交。〔INC:65〕
- **X06：** {Base, DDPO, NFT} × D100 前 50 題 × 32 個 seed，以 M3 做 BoN，並在兩臂共同的 M3 區間內配對比較。〔PRE:78；R1219:19〕
- **P1A：** V20 學習曲線、頻譜特徵、逐 prompt 相關。〔P1A:12–57〕
- **Phase 3 Stage 0：** LPF 4／6／8 kHz、雜訊、MP3 變體，以 M3／CE／PQ／R1／R2 評分。〔P3SPEC:33；S0:151–163〕

**結果：**

| 證據 | 數值 | 層級 | 出處 |
|---|---|---|---|
| X05：4 kHz 低通、恢復 loudness（主要，68 題） | M3 交互 +.304 [.217, .397]；CLAP 交互 −.056 [−.081, −.031] | D100 參考／Base | INC:58 |
| X05：gain-only／FFT null | +.002 [−.005, +.014]／0 | 同上 | INC:62–63 |
| X05：先前 32 題 | +.321 [.175, .459] | 同上 | INC:65 |
| Base 6 kHz 低通劑量 | M3 −.828 → −.697 | D100 | W25I:13 |
| Stage 0：M3 對 B0 的 6 kHz LPF | +0.131 [0.094, 0.169] | Phase 3 離線 | S0:151–163 |
| Stage 0：Audiobox z 對 B0 的 LPF | 6 kHz −0.517；4 kHz −0.698 | Phase 3 離線 | S0:151–163 |
| P1A：NFT 在 V20 的頻譜（round 0 → 200） | centroid 1645 → 581 Hz；HF 0.0072 → 0.0001；bandwidth 4523 → 1702 | V20 | P1A:18 |
| P1A：NFT 在 V20 的 CLAP | 0.258 → 0.161 | V20 | P1A:17 |
| P1A：prompt 內 M3 與 centroid／HF／bandwidth 的相關 | −0.45／−0.54／−0.44 | 訓練樣本 | P1A:47 |
| P1A：NFT centroid 下降的 prompt 數 | 100/100 | 正式 test | P1A:54 |
| X06：落在兩臂 M3 共同區間的候選數 | NFT 637/1,600；Base 1,598/1,600 | D100 | R1219:19 |
| X06：共同區間內配對後 NFT 的 CLAP 差 | −.109 至 −.103（四個容差都 < 0） | D100 | R1219:19 |
| X06：BoN（N 1 → 32），Base | M3 −0.824 → 0.238；CLAP 0.237 → 0.235 | D100 | RPT:599–601 |
| X06：BoN（N 1 → 32），NFT | M3 −0.473 → 1.340；CLAP 0.119 → 0.169 | D100 | RPT:599–601 |
| 光譜 tilt（≥4 kHz − <1 kHz；負 = 較暗） | 真實參考 −21.2；1686 −24.0；c = 1 s42 −1.9；official-like −13.1 | D100 | RA:125 |

**解讀：**
1. **M3 偏好低通，這是 M3 本身的局部性質。** 低通在 Base 片段上加分、在真實參考上不加分，而且與音量處理無關；在不相交的兩組 prompt 上都重現。CLAP 的方向相反。
2. **提高 M3 本身不必然傷害品質。** 用 M3 做 BoN 可以把 Base 的 M3 提高約 1.06，CLAP 幾乎不變〔RPT:599〕。NFT 走的是 BoN 不走的方向：在 M3 相同的配對裡，NFT 的 CLAP 低約 .10〔R1219:19〕。
3. **「比 Base 暗」不等於「變差」。** 真實參考本身就比 Base 暗（tilt −21.2）〔RA:125；RPT:554〕。退化的證據是 CLAP／FAD／KL，不是 centroid 本身。
4. **NFT 利用的不只是頻寬。** S5 probe 的 6k／4k 低通只帶來 +0.20／+0.25 sd，但 NFT 在 refdev 只有 4.4e-3 時，centroid 已經下降 45%。〔MATH:215–219〕
5. **hacking 與 collapse 要分開看。**
   - 1686（s42）FAD +11.306，但 M3 −0.548：這是 M3 也下降的崩縮。〔T:matched_lr:26〕
   - s43／s44 M3 +1.170／+1.094，FAD +4.572／+2.711：這是 M3 上升的 hacking。〔T:matched_lr:29–30〕
   - s42 退化時 M3 不一定上升。〔RCM:58〕

**顯著性：** X05 是預註冊量測，並在不相交的 prompt 上重現，屬於 CONFIRMED。NFT「利用」這個偏好只有相關證據〔P1A:57〕。

**限制：**
- X05 只說明 M3 的局部偏好，不能推論為人類偏好。〔INC:66〕
- X06 是選樣後、在共同 reward 支持內的比較。〔R1219:19〕

**標籤：** M3 低通偏好 **CONFIRMED**；NFT 經由這個偏好做 hacking **DESCRIPTIVE**。

---

### 2. DDPO 的 KL 與 NFT 的 reference MSE：放到同一量綱比較

**動機：** Phase 1 中 DDPO 幾乎不動，NFT 大幅移動。兩者的正則化寫法不同：DDPO 用 policy KL，NFT 用 velocity MSE。要先換成同一量綱，才能判斷「DDPO 被 KL 綁住」是否成立。

**數學（已對照程式）：**
- **轉移：** Flow-SDE 的 mean_k(θ) = a_k x_k + b_k v_θ(x_k, t_k)；std σ_k 只由格點與雜訊 a = 0.7 決定。〔REGP:19–21〕
- **換算：** x_k 相同時 μ_θ − μ_ref = b_k(v_θ − v_ref)，所以 DDPO 的
  **KL_k = w_k · mean(v_θ − v_ref)²，w_k = b_k²/(2σ_k²)**。〔REGP:22–25；MTH:75, 79〕
  - t < 1 時：w_k = (1 + a²/2)²(−Δt)(1 − t)/(2a²t)。〔REGP:27〕
- **數值（β = 0.04、K = 50）：**
  - βw_0 = 1.633e-5，βw_49 = 6.200e-2。
  - uniform-grid 平均 βw̄ = 4.428e-3〔REGP:29–30〕，約為 NFT c_ref = 1e-4 的 44 倍〔RPT:266–268〕。
  - 反過來，NFT 的 c = 1e-4 對應 β = 9.03e-4〔W26F:36〕。
  - 獨立審查重推導，結果一致。〔IR26I:12–17〕
- **係數比 ≠ 梯度比 ≠ 位移比：** DDPO 的 KL 作用在自己 rollout 的 SDE 狀態 x_k 上，NFT 的 MSE 作用在 forward-noised x_t 上，兩者的 v_θ − v_ref 分布不同。〔REGP:31–35；DB3:41–49〕

**B3：梯度與 AdamW 位移分解**
- **設計：** 從原 checkpoint 載入真正的 old adapter 與 AdamW moments，逐步重放；比較有無 reference 項時的梯度範數比，以及一步位移的差。〔R1219:20；DB3:12–31〕

| 量 | 數值 | 出處 |
|---|---|---|
| NFT c = 1e-4 | reference／policy 加權梯度比 ≤ 1.5e-4（≤ .016%）；一步位移變化 ≤ .28%（3 seeds、5 runs） | INC:151–203；RCM:107 |
| NFT c = 1（r200） | 比值 .7–1.5，位移變化 26–39%；在 c = 1 訓練下自我收斂到 .1–.2／5–9% | INC:151–203 |
| DDPO β = .04（s43／s44） | 比值約 2.9e-2–6.7e-2；位移變化 0.4–4% | B3T |
| DDPO β = .04 判定 | E1（≥ 10 倍 NFT）、E2（≥ 1%）、E3（具回復性）皆 true；verdict SUPPORTED (DESCRIPTIVE) | B3J |
| DDPO s42（R04） | 線性 guard .107 未通過，PENDING | HO:151；NUM:13 |
| 固定 bank、同單位 velocity MSE（r200） | NFT .013–.032，DDPO .0029–.0034（R04 .020）；NFT 的位移約為 4–10 倍 | NUM:12, 49–54 |
| X08 固定向量估計 | 比值 .000418（.042%），cos −.809 | R1219:20 |

**結論：**
- **NFT 的 reference 太弱，在梯度層級成立。** c = 1e-4 時 reference 梯度比 policy 梯度小約四個數量級。〔INC:199〕
- **DDPO 的 KL 是主動且具回復性的**（s43／s44；DESCRIPTIVE）。
  - B3 不能證明因果，因果需要 β = 0 的 T13 對照〔B3J〕。
  - T13（β = 0）的結果是 M3 −1.587、FAD +16.186〔T:legacy_ext_vs_base:19〕：拿掉 KL 不會讓 DDPO 學到 M3，而是崩縮。
- 因此 DDPO「不動」不能只歸因於 KL 太強，見 §6。

**限制：**
- bf16 非線性約 1.3%。〔NUM:13〕
- B3 只用 4 個診斷 prompt。〔R1219:20〕
- X08 與 B3 的 cos 差很多（−.809 vs −.26）。〔RCM:372〕

**標籤：** KL ↔ MSE 換算 **CONFIRMED**（數學推導加獨立重推導）；B3 分解 **DESCRIPTIVE**；DDPO s42 的 B3 **PENDING**。

---

### 3. Reference regularization：c_ref 劑量與長訓練

**動機：** §2 顯示正式的 c_ref = 1e-4 等同不存在。要問的是：加大 c 能否擋住退化，代價是什麼。

**數學：**
- **梯度比：** NFT 的梯度 = policy 項 + c·∇mean(v_θ − v_ref)²；reference／policy 梯度比 ≈ 6.4c√D（D = refdev），c = 1e-4 時約 8e-4。〔MATH:229–231〕
- **抑制倍數 f 與鬆弛時間：**〔MATH:238–243〕

| c | f（200 輪後保留的漂移比例） | 鬆弛時間 |
|---|---|---|
| 1e-4 | 0.997 | 約 35,000 輪 |
| 1e-2 | 0.75 | — |
| 1e-1 | 0.17 | — |
| 1 | 0.022 | 4.5 輪 |

- **預測：** c ≤ 1e-2 與 c = 0 無法區分，c = 1 會強烈抑制。
- **LoRA 雙線性加速：** 當 ηt ≈ rms(A_0) = 0.0128 時位移開始加速，LR 1e-4 約在第 128 輪。〔MATH:248–254〕

**設計：**
- **c-sweep：** c ∈ {0, 1e-4, 1e-3, .01, .1, 1}，5090、s42、200 輪。〔Q4S:3–12〕
- c ∈ {.3, .6, 1, 3}。〔T:misc_contrasts:8–10〕
- c = 1，三個 seed。〔T:matched_lr:37–39〕
- c ∈ {1, 3} × 600 輪 × 兩張卡。〔T:master_vs_base:48–51〕
- **控制變因：** 同卡 Base、同 seed、LR 1e-4、G4、200 輪、800 rollouts、r8/α8。〔AMD:7〕

**c-sweep 絕對值（D100，5090）：**
「—」表示本節沒有摘錄，請見原檔。

| 臂 | c | CLAP | FAD | KL | M3 |
|---|---|---|---|---|---|
| Base | — | .23229 | 6.70410 | 1.68186 | −.82818 |
| T41 | 0 | .06928 | 18.61349 | 2.66833 | — |
| R03 | 1e-4 | .10084 | 14.59010 | 2.37586 | −1.17158 |
| T42 | 1e-3 | — | 14.51806 | — | −1.02980 |
| T07 | .01 | — | 14.71378 | — | — |
| T08 | .1 | .14827 | 11.80807 | — | −.63164 |
| T09 | 1 | .23712 | 7.18290 | 1.67450 | −.64148 |

出處：Q4S:3, 7–12。c* = 1 是唯一通過 Base 篩選的設定，FAD 餘裕 .02120〔Q4S:14〕。

**相對 Base 的 Δ（D100，prompt CI）：**

| 設定 | seed | ΔM3 | ΔFAD | Δcentroid (Hz) | GQ | 出處 |
|---|---|---|---|---|---|---|
| c = 1，200 輪，5090 | 42/43/44 | +0.196／+0.297／+0.139 | +0.464／+0.288／−0.221 | −171／−263／−85 | FAIL／FAIL／NONINF | T:matched_lr:37–39 |
| c = .3 − c = 1 | 42 | +0.332 | +0.978 [+0.409, +1.414] | −292 | — | T:misc_contrasts:8 |
| c = .6 − c = 1 | 42 | +0.114 | +0.300 [+0.040, +0.537] | −99 | — | T:misc_contrasts:9 |
| c = 3 − c = 1（200 輪） | 42 | −0.145 | −0.189 [−0.466, +0.153] | +126 | — | T:misc_contrasts:10 |
| c = 1，600 輪（5090／5070 Ti） | 42 | +0.294／+0.308 | +0.861／+0.799 | −176／−213 | FAIL／FAIL | T:master_vs_base:48, 50 |
| c = 3，600 輪（5090／5070 Ti） | 42 | +0.090／+0.100 | +0.349 [+0.115, +0.541]／+0.294 [+0.035, +0.486] | −62／−70 | FAIL／NONINF | T:master_vs_base:49, 51 |
| **正式 test**：B3 = c = 1 s42 r200 | 42 | +0.2070（Δz_AB +0.2100；ΔCLAP +0.0071） | +0.462 [+0.137, +0.727] | — | FAIL | P3FR:101 |

**解讀：**
1. **劑量曲線與數學一致。**
   - c ≤ .01 時 FAD 為 14.5–14.7，都落在 c = 1e-4 的重跑範圍（13.6–18.0）內。
   - c = .1 有部分抑制；c = 1 接近 Base。
2. **c 控制的是「移動量」，不是「方向」**（我的綜合，DESCRIPTIVE）。
   - 所有 c 下 centroid 都下降，c = 3、600 輪仍有 −62／−70 Hz。
   - c 從 .3 → .6 → 1 → 3 時，ΔM3 與 ΔFAD 一起遞減，落在同一條取捨曲線上。
3. **沒有任何 c 讓 1.5 上的 NFT 得到 GQ PASS。**
   - Phase 2 的 4 個 PASS 全部是 DDPO。〔RA:50〕
   - c = 1 在正式 test 上也是 FAIL（FAD 上界 .727）〔P3FR:101〕，雖然 M3 與 Audiobox 同時上升。
4. **長訓練：**
   - c = 1 從 200 輪到 600 輪，ΔFAD 由 +0.464 升到 +0.861。
   - 600 輪時，c = 3 比 c = 1 的 FAD 低 .505／.512、M3 也低 .208／.204〔INC:137–147〕：用較少的移動換較小的代價。

**顯著性：** c = 1 三個 seed 的 GQ 判定不一致（FAIL／FAIL／NONINF）。c-sweep 只有單 seed。

**限制：**
- c-sweep 的 T07／T08／T09 是舊 runtime（legacy）。〔T:legacy_ext_vs_base:13–15〕
- ΔFAD 小於重跑變異者不能解讀。

**標籤：**
- 劑量方向 **DESCRIPTIVE**（多數單 seed；c = 1 有三個 seed）。
- 「加大 c 就能讓 NFT 優於 Base」**NO-EFFECT**（未獲支持）。

---

### 4. Adaptive Reference（AR）與 AR2

**動機：** 固定的 c 只能在「動太多」與「動太少」之間取捨。AR 讓 c 依 reference deviation 自動調整，目標是把 drift 停在 δ。

**數學：** e_n = (D̄_n − δ)/δ。〔W25L:20–26〕
- dual：c ← c·exp(rate·e_n)
- pi：log c ← log c + k_i e_n + k_p(e_n − e_{n−1})
- prop：c = c_0 + gain·max(0, e_n)
- **δ 的依據：** 6.06e-4（log-sd .30–.81，雜訊底 1.5e-4）〔W25L:11–14〕。但 δ = 6.06e-4 只有雜訊底的約 4 倍〔NUM:25〕。
- **AR2 控制律：** c′ = clip(c·exp(u), lo, hi)，u = clip(k_i e_eff + k_p Δe, ±step_max)〔AR2P:34〕。
  - Gates 為 G1–G3〔AR2P:64–66〕；PASS 只代表控制器行為正常〔AR2P:69〕。

**設計：**
- pi／dual／prop × δ = 1.2e-3 × s42／43／44（5090）。
- WS2（5070 Ti）另測 δ 6.06e-4 與 2.4e-3，以及 s43／s44 的跨卡重跑。〔T:master_vs_base:32–44〕
- **決策規則：** ≥ 2/3 seeds GQ PASS，且三 seed 的 M3 平均高於固定 c = 1 等。〔W25N:29–41〕

**結果（5090，δ 1.2e-3）：**

| 臂 | ΔFAD（s42／43／44） | ΔM3 | GQ | AR − 固定 c = 1 |
|---|---|---|---|---|
| AR-pi | +0.028／+0.855／+0.164 | +0.032／+0.478／+0.474 | NONINF／FAIL／FAIL | FAD −0.437／+0.568／+0.385；M3 −0.165／+0.181／+0.335 |
| AR-dual | +0.063／−0.091／−0.260 | +0.009／+0.102／+0.028 | NONINF／FAIL／FAIL（s43／s44 因 KL 上界 +.065／+.054） | FAD −0.401／−0.378／−0.039；M3 −0.187／−0.195／−0.111 |
| AR-prop | +1.180／+0.996／+0.630 | +0.442／+0.500／+0.600 | FAIL × 3 | FAD +0.716／+0.709／+0.851；M3 +0.246／+0.203／+0.461 |

出處：T:master_vs_base:32–40；RA:54–66。

- **控制器振盪：** rounds 100–200 的 c max/min，pi s42 為 329、s44 為 31.5；dual s42 為 1e+03、s43 為 805、s44 為 782。〔RA:68〕
- **WS2（5070 Ti）：**
  - pi δ 6.06e-4 s42：ΔFAD +0.167、ΔM3 +0.155，FAIL。
  - pi δ 2.4e-3 s42：ΔFAD −0.027、ΔM3 +0.045，FAIL。〔T:master_vs_base:41–42〕
- **AR2：**
  - **pi_rl：** ΔM3 +0.076、ΔFAD +0.105，NONINF；相對 c = 1 的 M3 −0.126。後段符號變化 9 次，cmax/cmin 36.5，drift/δ 最大 3.335。G1 FAIL，G3 −0.1043 FAIL。〔T:ar2:7〕
  - **pi_ema_db：** ΔM3 +0.555、ΔFAD +1.435 [+0.584, +2.093]，FAIL。44 次符號變化，cmax/cmin 15.6，drift/δ 6.812。G1 FAIL，G3 +0.3607 PASS，整體 FAIL。〔T:ar2:8〕
  - PI control 臂仍在跑，G2 未定。〔T:ar2:14〕

**解讀：**
1. **沒有任何 AR 臂得到 PASS**（我的綜合，DESCRIPTIVE）。AR 相對固定 c = 1 的差異只有兩種，都仍落在 §3 的同一條取捨曲線上：
   - 「少動一些」：dual、pi s42（M3 較低、FAD 較低）；
   - 「多動一些」：prop、pi s43／s44（M3 較高、FAD 較高）。
2. **機制：**
   - AR 的回授訊號 D̄ 是 on-policy 的 refdev，雜訊很大（δ 只有雜訊底的 4 倍）。控制器把雜訊放大成 c 的數量級振盪（c max/min 達 1e3）。
   - AR2 加了 EMA 去抖與 rate limit，後段仍有 9–44 次符號變化。
3. 組員分支的 `abort_reference_deviation` 用的是同一個 on-policy 指標，也會誤觸發：s43 弱 reference 在第 191 輪的 .66 會觸發中止，但它的固定 bank drift 並不特殊。〔NUM:97〕

**顯著性：** 三個 seed 都沒有 PASS。AR − c1 的差在不同 seed 符號不一（pi 的 M3：−0.165／+0.181／+0.335）。

**限制：** δ 只測了三個值；AR2 只有 s42；PI control 未完成。

**標籤：** **FAILED**（未達決策規則；AR2 G1 FAIL）。

---

### 5. Matched LR 與 Q4（LR × reference 的 2×2）

**動機：**
- DDPO 正式 LR 為 6e-4，NFT 為 1e-4；名目 LR 不同，方法無法直接比較。
- LR 與 c 都是「移動量」旋鈕，要問兩者能否互相替代。

**設計：**
- **Q4 2×2：** LR {4e-5, 1e-4} × c_ref {1e-4, 1}，s42／43／44，5090，200 輪。〔AMD:7–11；T:q4_factorial〕
- **Matched LR 矩陣：** 方法 {DDPO β .04, NFT c 1e-4, NFT c 1} × LR {4e-5, 1e-4, 6e-4}，s42；只有通過 gate 的格子才做 s43／s44。〔W25O:7–11, 47–48〕
  - 名目 LR 相同不等於公平比較。〔W25O:16〕
- **數學（時間重標）：** 在 LoRA 雙線性加速之前，LR × 輪數相同 ≈ 位移相同。〔MATH:248–254, 300–303〕

**Q4 因子效果（D100，5090）：**
- 「LR 主效果」= 低 LR − 高 LR；「ref 主效果」= 強 − 弱。

| seed | LR 主效果 ΔFAD | ref 主效果 ΔFAD | 交互 ΔFAD | LR 主效果 ΔM3 | 交互 ΔM3 |
|---|---|---|---|---|---|
| 42 | −5.564 [−6.710, −4.213] | −5.437 [−6.603, −4.140] | +10.810 [+8.195, +13.044] | +0.321 | −0.820 |
| 43 | −2.585 [−3.201, −1.769] | −2.081 [−2.749, −1.334] | +4.406 [+3.076, +5.542] | −0.464 | +0.711 |
| 44 | −1.373 [−1.937, −0.779] | −1.475 [−2.056, −0.852] | +2.915 [+1.754, +4.012] | −0.497 | +0.886 |

出處：T:q4_factorial:7–15。

**Matched LR（相對 Base，5090）：**

| 方法 | LR | seed | ΔM3 | ΔFAD | Δcentroid | GQ | 出處 |
|---|---|---|---|---|---|---|---|
| DDPO β.04 | 4e-5 | 42 | +0.005 | +0.043 | −3 | NONINF | T:matched_lr:7 |
| DDPO β.04 | 1e-4 | 42 | +0.008 | +0.007 | +0 | NONINF | T:matched_lr:10 |
| DDPO β.04 | 3e-4 | 42 | +0.013 | −0.142 | +17 | FAIL | T:matched_lr:13 |
| NFT c1e-4 | 1e-5（T05） | 42 | +0.009 | +0.049 | −5 | NONINF | T:matched_lr:21 |
| NFT c1e-4 | 4e-5 | 42／43／44 | +0.182／+0.351／+0.154 | +0.336／−0.216／−0.119 | −187／−313／−140 | FAIL／FAIL／NONINF | T:matched_lr:22, 24, 25 |
| NFT c1e-4 | 6e-4 | 42／43／44 | −2.789／−4.353／+0.207 | +10.610／+19.366／+14.139 | −145／+3512／−806 | FAIL × 3 | T:matched_lr:31–33 |
| NFT c1 | 6e-4 | 42 | +0.238 | +0.643 [+0.144, +1.052] | −191 | FAIL | T:matched_lr:40 |

- **跨方法：**
  - LR 4e-5：DDPO − NFT 弱 reference，ΔM3 −0.177 [−0.223, −0.133]，ΔFAD −0.294 [−0.617, +0.109]。〔T:matched_lr_cross_method:7〕
  - LR 1e-4：同一對比 ΔFAD −11.298。〔T:matched_lr_cross_method:9〕
- **Q4 replicate gate 判 NOT_QUALIFIED：** s43 低 LR 的 KL 上界 +.077；高 LR（c = 1）的 FAD 上界 +.698。〔INC:107–110〕

**解讀：**
1. **LR 與 c_ref 是可以互相替代的煞車。** 交互作用的 ΔFAD 三個 seed 都為正且 CI 排除 0：只要其中一個在保守的那一邊，退化大多消失（3 seeds 同號）〔INC:133〕。
2. **M3 上不能談 LR 主效果，只能談 FAD。** LR 的 M3 主效果在 s42 與 s43／s44 符號相反，因為弱 reference／高 LR 那一格在 s42 是崩縮（M3 −0.548），在 s43／s44 是 hacking（M3 +1.170／+1.094）〔T:matched_lr:26, 29, 30〕。
3. **同樣的名目 LR 下，NFT 每步的位移遠大於 DDPO。**
   - LR 4e-5：NFT（弱 reference）比 DDPO 多提高 M3 0.177，FAD 差異測不出來。
   - LR 1e-4：NFT 開始退化。
   - 這與 §2 的固定 bank 結果（4–10 倍）一致。
4. **崩縮模式不只一種**（我的讀法）。NFT LR 6e-4 三個 seed 全部崩縮；其中 s43 的 centroid +3512 Hz、abs M3 −5.18，代表除了低通 hacking，也有往高頻方向的崩縮。
5. **時間重標預測方向成立。** T06（LR 4e-5）r200 的 ΔM3 +0.183、centroid −186（約為 Base 的 0.89 倍，≥ 0.8）。〔T:legacy_ext_vs_base:12；MATH:300–303〕

**顯著性：**
- Q4 的 FAD 主效果與交互作用在三個 seed 都同號，且每個 seed 的 CI 都排除 0，方向可重現。
- 但預註冊的 replicate gate 判 NOT_QUALIFIED〔INC:107〕，所以「最佳格」沒有正式通過。

**標籤：** Q4 方向 **CONFIRMED**（只限 FAD；三 seed 同號且各 seed CI 排除 0）；matched LR **DESCRIPTIVE**；DDPO 低 LR 格 **NO-EFFECT**。

---

### 6. 為什麼 DDPO 幾乎不動，而且長訓練後會變差

**動機：** Phase 1 DDPO 的 M3 斜率為每輪 +0.0007 [−0.0004, +0.0018]〔P1A:36–41〕。要分辨三種可能：步長太小、KL 太強、梯度 SNR 太低。

**數學：**
- **Adam 的漂移 vs 隨機遊走：**〔MATH:70–79〕
  - 設每座標 SNR 為 ρ，T 步後漂移 ∝ Tρ/√(1+ρ²)，遊走 ∝ √(T/(1+ρ²))，兩者比值為 ρ√T。
  - T = 200 時臨界 ρ ≈ 0.07。
  - Adam 正規化後，純雜訊一步的 RMS 約 0.229η。所以 DDPO 的步長並不小，只是方向不一致、彼此抵消。
- **加上 KL 時是 OU 過程：** KL_eq = dησ_n/(4β) ∝ η/β；實測 τ_KL = 31 輪，平台 .0019。〔MATH:38–53, 90–102〕
- **預測：**〔MATH:125–140〕
  - P1.1：LR ×3.3／×10 不會讓 M3 提升，若有變化應是變差。
  - P1.2：β = 0 時 KL 沒有平台，V20 M3 變化落在 [−0.10, +0.20]。

**結果（D100）：**

| 操作 | ΔM3 | ΔFAD | 出處 |
|---|---|---|---|
| 正式 β.04／LR 6e-4，r200：s42 R04、R02、s43、s44、s45、s46 | −0.177／+0.072／+0.105／+0.019／+0.084／+0.033 | −0.461／−0.443／+0.100／−0.332／−0.258／−0.528 | T:master_vs_base:53–55, 57, 63, 65 |
| β.02：s42–s46 | +0.141／+0.101／−0.050／+0.061／+0.072 | −0.098／−0.123／+0.224／−0.324／−0.777 | T:master_vs_base:59–61, 64, 66 |
| β.02 − β.04，逐 seed（s42–s46） | +0.318／−0.004／−0.069／−0.023／+0.040 | — | T:ddpo_beta:7–11 |
| LR 4e-5／1e-4／3e-4 | +0.005／+0.008／+0.013 | +0.043／+0.007／−0.142 | T:matched_lr:7, 10, 13 |
| LR 2e-3（T11）／6e-3（T12） | −2.747／−2.625 | +18.238／+12.735 | T:matched_lr:19–20 |
| β = 0（T13） | −1.587 | +16.186 | T:legacy_ext_vs_base:19 |
| 16 個 timestep（T14） | +0.064 | −0.096（KL +0.082，FAIL） | T:legacy_ext_vs_base:20 |
| 600 輪，β.04 s43／s44 | −0.089／−0.170 | +3.364／+1.164（CLAP −0.0565／−0.0541） | T:master_vs_base:56, 58 |

- **GQ：** Phase 2 的 4 個 PASS 全部是 DDPO〔RA:50〕，而且所靠的「獨立改善」都很小，M3 變化 ≤ +0.141〔T:master_vs_base:55, 57, 59, 60〕：
  - b04 s43／s44 的改善是 KL-PaSST −0.078／−0.096；
  - b02 s42／s43 的改善是 CLAP +0.0152／+0.0247。
- **β 比較：** β.02 vs β.04 的差在不同 seed 符號不一致；s44 的反轉不是 runtime 假象。〔INC:41〕
- **梯度：** 梯度中位數 0.0014，是 clip 的 1/700。〔P1A:39〕

**解讀：**
1. **「DDPO 步長太小」已否證。**
   - LR 提高 3–10 倍（T11／T12）或拿掉 KL（T13），M3 都沒有上升，而是崩縮。
   - LR 在 4e-5–3e-4 之間，M3 都不動。
2. **長訓練符合「低 SNR 隨機遊走」，不符合「被 KL 綁住」**（我的推論，DESCRIPTIVE）。600 輪時 FAD 上升、M3 不升反降：這是低 SNR 隨機遊走、二階損失累積的預期結果；如果是被 KL 綁住，應該停在平台上而不會變差。
3. **預測對照（見 §14）：** P1.1 的反駁條件沒有觸發；P1.2 的 EVD M3 −1.59 超出預測區間的方向（V20 值未查到）。
4. **小結：** 在 M3 + ACE-Step 1.5 上，沒有找到「M3 明顯上升且品質非劣」的 DDPO 區域。它在自動指標上接近 Base（r200 的 |ΔM3| ≤ 0.18；centroid 多在 ±75 Hz 內，s44 例外為 −200）〔T:master_vs_base:53–66〕，因為它幾乎沒有累積任何方向的位移。

**尚未測：**
- 與 NFT 匹配的 KL 強度（β = 9.03e-4，XM）NOT_STARTED。〔T:xm_cross_matched:7–12〕
- DDPO 的 matched-shape（REG）NOT_STARTED。〔T:reg_shape〕
- **間接證據**（我的推論，未檢驗）：NFT 在 c = 1e-3 與 .01 的 FAD 為 14.5／14.7，與 c = 1e-4 無法區分〔Q4S:9–10〕；DDPO 的平均係數 4.428e-3 正好落在這兩者之間。因此只看「平均係數」，DDPO 的 KL 強度不足以擋住 NFT 式的移動，DDPO 不動的主因更可能是估計量的 SNR。這正是 XM 要直接檢驗的〔W26F:45–46〕。

**標籤：** **DESCRIPTIVE**（B3、LR、β 多為單 seed；β 比較有 5 個 seed）。

---

### 7. 訓練變異與跨 GPU

**動機：** 同一設定的 NFT 在 5090 上，1686 的 FAD 為 18.0，R03 為 14.6。必須先量出 run-to-run 變異，才能判讀任何單 seed 差異。

**設計：**
- 同 fingerprint 重跑：5090 × 3、5070 Ti × 3。〔W25K:17–20〕
- 跨卡：同一個 checkpoint 只做推論（A1 DDPO、A3 NFT），以及同設定在兩張卡上分別訓練。〔T:cross_gpu〕
- 原本依 DDPO β 的決策規則已作廢，這部分改為描述性研究。〔W25K:60–65〕

**結果：**

| 對比 | ΔFAD | ΔM3 | 出處 |
|---|---|---|---|
| 5090 rep2 − 1686 | −4.379 [−6.452, −2.479] | +0.798 | T:training_variability:5 |
| 5090 rep3 − 1686 | −3.455 [−5.207, −1.886] | +0.604 | T:training_variability:6 |
| 5090 rep3 − rep2 | +0.924 [+0.344, +1.584] | −0.194 | T:training_variability:7 |
| 5070 Ti ctrl − R01（同 fingerprint） | −2.000 [−2.881, −1.168] | +0.233 | T:training_variability:9 |
| 5070 Ti rep3 − ctrl | +1.420 [+0.803, +2.200] | −0.157 | T:training_variability:11 |
| A3 NFT ckpt 只推論，5090 − 5070 Ti（DiD） | +0.007 [−0.104, +0.122] | −0.000 | T:cross_gpu:39 |
| NFT c = 1，s42／43／44 兩卡分別訓練（DiD） | +0.016／−0.001／−0.007 | −0.006／+0.003／−0.015 | T:cross_gpu:15, 18, 21 |
| 正式 NFT s42 R03／R01（DiD） | −0.740 [−1.381, −0.156] | −0.103 | T:cross_gpu:9 |
| DDPO s42 R04／R02（DiD） | −0.018 | −0.249 [−0.357, −0.150]（符號翻轉） | T:cross_gpu:36 |

- **數值稽核：**〔NUM:11〕
  - 不是 logging bug。
  - s42 從第 ~180 輪開始有持續的 on-policy drift（MA20 .27–.48）。
  - 固定 bank r200 MSE：s42 .0316／s43 .0234／s44 .0130，分別對應 ΔFAD +11／+4.6／+2.7。
- **跨卡波形：** 兩卡波形不是逐位元相同（最大差 .913，逐首最大差的中位數 .080），但 CLAP parity 為 2.90694e−7。〔WS2:5, 19〕
- **其他卡：** RTX 4050 的 CLAP 最大差 .004744 > .001。〔R1219:27〕

**解讀：**
1. **評估器與推論在 5090／5070 Ti 間是穩定的**：同一 checkpoint 的 DiD ≈ 0。
2. **強 reference 同時降低了對數值雜訊的敏感度**（我的綜合，DESCRIPTIVE）。
   - 弱 reference（混沌）設定下，訓練軌跡對微小數值差異很敏感：同卡重跑與跨卡的差同樣大（FAD 差 1–4.4）。
   - c = 1 下，兩卡的訓練結果幾乎相同（DiD ≤ 0.016 FAD）。
3. **prompt-bootstrap CI 嚴重低估 seed 變異**：兩次相同設定的 rep3 − rep2，CI 也排除 0。
4. **隨機性不是唯一原因。** 退化每次重跑都出現；隨機性主導的是退化的幅度與 M3 的符號。〔RCM:66〕

**標籤：** 變異量測 **CONFIRMED**（直接量測）；跨卡 **DESCRIPTIVE**。

---

### 8. Timestep、RC 頻譜修正，以及延後的訓練 CFG 與 temporal credit

#### 8.1 Timestep 數量與分層

- **動機：** 官方稽核把「梯度雜訊」列為第一可能原因〔AUD:6–12〕。更多 timestep 或分層抽樣可以降低每步的雜訊。
- **設計：**
  - T43（16 個 timestep）、T45（8 個）。〔W25I:16–17〕
  - **TS 臂：** 每個 clip 仍抽 4 個 timestep，但把 0–49 等分成 4 層、每層抽一個。〔W25I:67〕
    - 四層各含 12／13／12／13 個 timestep，每個 timestep 被抽中的機率是 1/12 或 1/13，而不是 4/50。所以 TS 同時帶有約 ±4% 的權重偏移。〔W25I:120〕
  - 對照為同卡、同 fingerprint 的 `P2_WS2_ctrl_weak_s42_u200`。〔W25I:62〕
- **結果：**
  - T43：ΔFAD +13.234。T45：ΔFAD +5.890，ΔM3 +0.621。〔T:legacy_ext_vs_base:29–30〕
  - TS − ctrl：ΔFAD +1.304 [−0.450, +3.520]，ΔM3 +0.095 [−0.188, +0.395]，Δcentroid +231 [+179, +285]。〔T:misc_contrasts:5〕
  - TS vs Base：ΔFAD +7.93。〔INC:206–238〕
  - 預註冊規定效果需超過約 2 FAD 才能解讀〔INC:229〕；結論是「沒有好處」〔INC:236〕。
- **解讀：**
  - 16 個 timestep 反而更差。分層沒有可偵測的好處：CI 下界 −0.45 已排除 ≥ 2 FAD 的改善，但這個 CI 不含 seed 變異。
  - 原先「劣化主要隨更新次數累積」的說法，經 T22 勘誤修正為「更新次數是主要因素之一，但不是唯一」〔V1P:105–110〕。
  - 「梯度雜訊是主因」已被部分否證。〔V1P:34〕
- **標籤：** TS **NO-EFFECT**（單 seed）；原說法「劣化只隨更新次數累積」**RETRACTED**（已修正）。

#### 8.2 RC 頻譜修正

- **數學：** r′ = M3 − κ[max(0, τ_lo − φ) + max(0, φ − τ_hi)]，φ = log2(rolloff85 + 1)，τ_lo = 9.7243，τ_hi = 12.7784，κ = 1。〔W25I:26–35〕
  - 參考值：Base 的 rolloff 為 11.36（log2），NFT 為 9.37–9.59。〔W25I:8–9〕
- **Gate：**〔W25I:39–45〕
  - O1：Base 不被扣分的比例 ≥ .85，且排序保留；
  - O2：已知的 hacking 臂被扣分，且 CI 上界 < 0；
  - O3：c = 1 不被扣分。
- **結果：**
  - O1：.90，Spearman .971，通過。
  - **O2 在正式 NFT u200 失敗：** ΔM3 +.242 → Δr′ −.189 [−.508, +.116]，上界沒有 < 0。R03 與 1686 則通過。
  - O3：.13，通過。〔W25I:89–98〕
  - 68 題的 LPF 來源交互只從 +.304 降到 +.277，帶內變暗的偏好沒有被修正。〔W25I:103〕
  - 依規定不進 RL。〔W25I:104–107〕
- **解讀：** rolloff 門檻只能處理「頻寬」，而 §1 顯示 M3 的偏好不只是頻寬。所以 RC 在結構上就擋不住帶內變暗。
- **標籤：** **FAILED**（O2）。組員分支仍把 RC 疊進 full recipe，審查判定違反預註冊。〔BRV:24〕

#### 8.3 延後的項目

- **訓練時 CFG：** rollout 若用 CFG > 1（APG）會變成 off-policy，而 current／old／ref 的速度都是單一條件下計算的。〔W25I:19〕
- **Temporal credit：** M3 每首只給一個分數，而且先前研究發現 RM 在尾段有偏差。〔W25I:20〕
- **標籤：** 未執行（延後）。這不是負面結果。

---

### 9. ACE-Step v1 vs 1.5

**動機：** Rubric 論文用的是 v1 3.5B，而我們在 1.5 上的正式 NFT 會退化。要問同一配方在 v1 上是否也會退化。

**設計：**
- v1 backend；同一 D100、同一 seed ID、同一 evaluator、CFG 1、50 步。
- 正式 NFT（c 1e-4）與 c = 1 各 3 個 seed，外加 v1 Base EVD。
- DiD = (v1 − v1 Base) − (1.5 − 1.5 Base)。〔V1P:80–94；T:backbone_v1_vs_15:3〕

**無法對齊的變數（13 項）：**〔V1I:63–75〕
1. 架構與規模：v1 為 3.5B linear-attention DiT（24 block、2560 維），latent 約 10.7 frame/s；1.5 為 GQA DiT，25 frame/s。
2. 文字編碼器：UMT5-base vs Qwen3-Embedding。
3. LoRA 參數量：預估 7,864,320 vs 5,505,024。
4. vocoder 頻寬：v1 約 16 kHz，centroid／rolloff／hf_ratio 不能跨 backbone 比較。
5. shift：3.0 vs 1.0（v1 有 74% 的步落在 t > 0.5）。
6. Euler omega 0。
7. 生成 108 frame，尾端裁掉約 31 ms（預註冊偏差）。
8. 相同的 seed ID 不代表相同的 noise。
9. autocast 不同。
10. CFG 1（兩邊相同）。
11. round 0 由各 run 自產。
12. 歌詞 token 不同（含 2 個 `[UNK]`）。
13. evaluator（兩邊相同）。

v1 DDPO（26h）另外多兩項差異：逐步雜訊（std 中位數 v1 .152、1.5 .101），以及 KL 權重（1/(2std²) 平均 v1 285、1.5 179）。〔V1D:52–55〕

**結果：**

| | v1 | 1.5 | 出處 |
|---|---|---|---|
| Base 的 FAD／M3／CLAP | 8.88／−1.372／0.1580 | 6.70／−0.828／0.2323 | T:backbone_v1_vs_15:7–8 |
| v1 Base − 1.5 Base | ΔM3 −0.544、ΔCLAP −0.0743、ΔFAD +2.174 [+1.031, +3.519]、Δcentroid +1139 | | T:backbone_v1_vs_15:9 |

**正式 NFT，逐 seed（Δ 相對各自的 Base）：**

| seed | v1 ΔM3 | v1 ΔFAD | v1 abs FAD／CLAP | v1 GQ | 1.5 ΔM3 | 1.5 ΔFAD | 1.5 abs FAD／CLAP | 1.5 GQ | DiD ΔFAD | 出處 |
|---|---|---|---|---|---|---|---|---|---|---|
| 42 | +0.748 | −0.766 | 8.11／0.1752 | PASS | −0.548 | +11.306 | 18.01／0.0816 | FAIL | −12.072 [−14.467, −9.303] | T:backbone_v1_vs_15:10–12 |
| 43 | +0.880 | −1.138 | 7.74／0.1751 | PASS | +1.170 | +4.572 | 11.28／0.1651 | FAIL | −5.710 [−7.041, −4.191] | T:backbone_v1_vs_15:13–15 |
| 44 | +1.059 | −0.860 | 8.02／0.1722 | PASS | +1.094 | +2.711 | 9.41／0.2169 | FAIL | −3.571 [−4.835, −2.278] | T:backbone_v1_vs_15:16–18 |

- **c = 1：** v1 ΔM3 +0.447／+0.520／+0.699、ΔFAD −0.692／−0.906／−0.996，GQ PASS／FAIL／PASS（s43 因 CLAP 下界 −0.0118 而 FAIL）；1.5 為 FAIL／FAIL／NONINF。〔T:backbone_v1_vs_15:19–27〕
- **v1 NFT 的 centroid：** −937／−883／−1108 Hz。〔T:backbone_v1_vs_15:10, 13, 16〕

**解讀：**
1. **相對各自的 Base：** 同一 NFT 配方在 v1 上 3/3 PASS（c = 1 為 2/3），在 1.5 上 0/3；DiD 在三個 seed 的 CI 都 < 0。作為「backbone × 配方」的描述性差異是可信的。〔PROG:372〕
2. **「v1 比較適合我們」不成立。**
   - v1 NFT 的絕對 FAD 7.74–8.11、CLAP 約 0.175，仍比 1.5 Base（6.70／0.232）差。〔T:backbone_v1_vs_15〕
   - v1 Base 本身就比 1.5 Base 差。
3. **v1 NFT 一樣讓 centroid 下降約 0.9–1.1 kHz**，是同樣的低通方向，只是 v1 Base 的起點較亮（v1 − 1.5 centroid +1139；但 v1 vocoder 頻寬約 16 kHz，跨 backbone 的頻譜數值不能直接比〔V1I:66〕）。
   - 一個可能解釋（HYPOTHESIS，未檢驗）：同一個「變暗」方向，對起點偏亮的 v1 剛好是往參考分布移動，所以 FAD 下降；對 1.5 則是越過了參考分布。
4. **v1 的「通過」不能歸因於 backbone 本身**：架構、shift 3、UMT5、LoRA 參數量、vocoder 等 13 項同時不同。

**限制：**
- 沒有 v1 DDPO 結果：26h 已部署，快照時尚無結果。〔PROG:306〕
- 沒有人評。
- v1 Base 只有一次 EVD。

**標籤：** **DESCRIPTIVE**。

---

### 10. Rubric recipe：近似臂、LOO、單因素、救援與移植

#### 10.1 論文設定與官方稽核

- **NFT loss 與官方逐行一致**（cbb14f84）。〔AUD:5〕
- **TemporalDiffusionNFT** 用的是 1.5 SFT，不是 v1。〔AUD:13〕
- **Rubric 論文** 沒有釋出程式碼，也沒有報告 FAD 或 KL。〔AUD:14〕
- **論文設定：** v1 3.5B、ALM rubric reward、batch-wide std、β_KL 1e-3、LoRA r32/α64 Gaussian、lr 3e-4、fp32、EMA、DPM 40 步、39/40 timesteps、4／8／30 s、125 updates。〔AUD:85–99〕
- **論文自述的失敗：** MF joint 有 98% 的分數相同；200 updates 的 run 在 50/100 達到峰值。〔AUD:103–122〕

#### 10.2 近似臂（Rubric-like approx）

- **設定：** 只用既有的 override，同時改 4 個旋鈕：pooled advantage、LR 3e-4、c_ref 1e-3、39 timesteps，共 125 updates。〔LOO:7；AUD:17〕
- **未對齊：** 每次更新只有 1 個 prompt（論文為 8/48）、LoRA r8/α8、無 EMA、10 s、用 M3 而非 rubric RM。〔V1P:48–56〕
- **結果（5070 Ti，s42）：** ΔM3 −3.363、ΔCLAP −0.2322、ΔFAD +13.511，abs FAD 20.28，判定 COLLAPSE。〔T:rubric_loo:7〕
  - 相對同卡正式 NFT 對照：M3 −3.355、FAD +6.886。〔T:settings_arms:7〕
- **official-like light**（G24、pooled、49 timesteps、LR 3e-4、100u，5090）：ΔM3 +1.434、ΔFAD +9.454、ΔCLAP −0.1120，FAIL。〔T:master_vs_base:68；AUD:16〕
  - 相對 1686：M3 +1.982、FAD −1.851 [−4.749, +0.420]。〔T:settings_arms:9〕

#### 10.3 Leave-one-out（LOO）

- **預註冊規則：** 某旋鈕還原後不再 COLLAPSE，則該旋鈕是 collapse 的必要條件之一。〔LOO:29–33〕這不是論文的重現，也不是否證。〔LOO:40〕
- **結果（5070 Ti，s42，125u）：**

| LOO（還原的旋鈕） | ΔM3 | ΔFAD | abs FAD | 分類 |
|---|---|---|---|---|
| LR 3e-4 → 1e-4 | +0.345 | +5.133 | 11.90 | DEGRADED |
| pooled → group std | +1.390 | +11.409 | 18.17 | DEGRADED |
| c_ref 1e-3 → 1e-4 | +1.963 | +9.846 | 16.61 | DEGRADED |
| 39 → 4 timesteps | +0.999 | +6.104 | 12.87 | DEGRADED |

出處：T:rubric_loo:9–12。

- **解讀：**
  - 依規則，四個旋鈕都是必要條件。
  - 但沒有任何一個還原能修好品質，全部 DEGRADED。
  - 還原 pooled、c_ref 或 timesteps 其中之一後，都變成「M3 大幅上升」的 hacking 模式（+1.0 至 +2.0）。
  - 我的讀法（HYPOTHESIS）：4 個旋鈕合起來把有效步長推過 hacking 的峰值，進入 M3 也下降的 collapse 區。

#### 10.4 單因素加入（RSF，wave 26f）

- **設計：** 正式 NFT（125 updates、5070 Ti）只加入一個 Rubric 旋鈕，對照為 `P2_RSF_base_s42`。〔W26F:9–23〕
  - 命名規則是「必要非充分」，不給因果標籤。〔T:rsf_single_factor:11〕
- **結果（s42）：**

| 加入的旋鈕 | ΔM3 vs Base | ΔFAD vs Base | abs FAD | ΔFAD vs 對照 | LoRA D | 出處 |
|---|---|---|---|---|---|---|
| 對照（正式 NFT 125u） | +0.645 | +1.740 [+0.744, +2.622] | 8.51 | — | 1.386 | T:rsf_single_factor:7 |
| + pooled advantage | +0.590 | +1.196 | 7.96 | −0.544 [−0.933, −0.112] | 1.433 | T:rsf_single_factor:10 |
| + LR 3e-4 | −0.082 | +19.320 [+14.821, +23.608] | 26.09 | +17.580 | 8.52 | T:rsf_single_factor:13 |
| + c_ref 1e-3 | +0.644 | +1.851 | 8.62 | +0.111 [−0.055, +0.297] | 1.402 | T:rsf_single_factor:16 |
| + 39 timesteps | −0.294 | +8.826 | 15.59 | +7.086 | 4.152 | T:rsf_single_factor:19 |
| + P8×G4 batch-std（近似臂沒有這項） | +0.792 | +5.010 | 11.78 | +3.270 | 4.686 | T:rsf_single_factor:22 |

- s43／s44 全部 NOT_STARTED。〔T:rsf_single_factor:8–24〕
- **解讀：**
  - 單獨加 LR 3e-4 的傷害最大：FAD +19.3，比 4 個旋鈕的近似臂（+13.5）還大，但 M3 只有 −0.08，不是 −3.36。
  - 39 timesteps 次之；pooled 與 c_ref 1e-3 單獨加入幾乎沒有影響。
  - 傷害程度與 LoRA 位移 D 的排序相同：8.52 > 4.69 > 4.15 > 1.43 ≈ 1.40 ≈ 1.39。
  - LR 3e-4 單獨加入與近似臂的差異顯示，旋鈕之間的效果不可加（單 seed）。
- **對照臂本身：** 125 updates 的正式 NFT 只有 FAD +1.74，200 輪的正式 NFT 則為 +6.6 至 +11.3〔T:rubric_loo:8；T:matched_lr:26–28〕，與「退化隨更新數累積」一致。
- **標籤：** **PRELIMINARY**（只有 s42）。

#### 10.5 RSL（wave 26l）：加強 reference 能否救回 LR 3e-4

- **設計：** LR 3e-4 + c_ref 1、LR 3e-4 + c_ref 1e-2、LR 2e-4；s42／43／44；9 items，約 7.5 h。〔W26L:33–46〕
- **「rescue」定義：** 相對 `P2_RSF_lr3e4`，ΔFAD 上界 < 0；且相對 `P2_RSF_base`，ΔFAD 上界 ≤ +0.50。〔W26L:59–60〕
- **揭露：** 這個設計是在看過 26f s42 的點估計之後才寫的，文件已揭露。〔W26L:5–19〕
- **結果：** 快照中未查到，**PENDING**。

#### 10.6 Rubric 移植（2X-RUB）

- **設計：**〔RUBP:5–31〕
  - 單因素（5070 Ti，125u）：LoRA r32/α64 Gaussian、40 步 shift 3、adapter EMA 0.9。
  - full recipe：先跑 25-update pilot，通過 gate 才跑 125u。
  - 移植自組員的 9954a3b，並套用 F1–F6 修正。〔RUBP:3〕
- **結果：** 全部 NOT_STARTED〔T:rubric_port〕，**PENDING**。這也是唯一能直接檢驗 LoRA 容量（r32/α64）的實驗。

#### 10.7 小結

- **標籤：** 近似臂 **FAILED**（collapse）；LOO **DESCRIPTIVE**；RSF **PRELIMINARY**；RSL 與移植 **PENDING**。
- 這些結果不能用來否定論文。〔LOO:40；PROG:359〕

---

### 11. XM 交叉匹配與 REG 形狀匹配（皆 PENDING）

#### 11.1 XM（cross-matched strength）

- **問題：** DDPO 在 Phase 2 幾乎不動，是否可由其 KL 的強度解釋？〔W26F:32–36〕
- **設計：** 把兩種方法的 reference 強度互換到相同的 uniform-grid 平均係數，200 updates：
  - `P2_XM_nft_c4428em6_s42`：NFT 用 DDPO 強度，c = 4.428e-3；
  - `P2_XM_ddpo_b903em6_s42`：DDPO 用 NFT 強度，β = 9.03e-4。
- **預測：** 若強度是主因，DDPO β 9.03e-4 的 ΔM3 應 > +.05，NFT c 4.428e-3 應明顯少動；若 DDPO 仍 |ΔM3| ≤ .05，則較可能是估計量或 LR 的問題。〔W26F:45–46〕
- **狀態：** 全部 NOT_STARTED。〔T:xm_cross_matched:7–12〕

#### 11.2 REG（matched-shape）

- **問題：** 只問正則化的「形狀」——在相同的 uniform-grid 平均係數下，把 DDPO 換成常數形狀、把 NFT 換成 DDPO 的 w_k 形狀，移動與品質會不會改變。〔REGP:7–15〕
- **Arms (a)–(e)：**〔REGP:39–45〕
  - (a) DDPO KL，β .04；
  - (b) DDPO 常數 MSE，c 4.428e-3；
  - (c) DDPO βw_k 加權 MSE（實作等價檢查）；
  - (d) NFT 正式 c 1e-4；
  - (e) NFT c_k = 1e-4·w_k/w̄。
- **狀態：** NOT_STARTED〔T:reg_shape〕，**PENDING**。

---

### 12. Phase 3：多 reward ensemble（R0／R1／R2）

#### 12.1 動機與規格

- **Reward 定義（組員規格）：** R0 = z_M3；R1 = (z_M3 + z_AB)/2；R2 = min(z_M3, z_AB)。〔P3SPEC:28–30〕
  - z_k 用 Base 在訓練集上生成音檔的固定母體均值與標準差標準化。
  - AB_raw = (z_CE + z_PQ)/2，再標準化一次。
- **訓練設定：** ACE-Step 1.5 Base、NFT β 1、AdamW LR 4e-5、c_ref 1、LoRA r8/α8、每次更新 4 prompts × 4 rollouts、50 步、每 clip 4 timesteps、50 updates、800 rollouts、EMA 0.99（評估用主權重）。〔P3SPEC:35–45〕
- **Advantage：** A_{p,i} = (R_{p,i} − μ_p)/max(σ_batch, 1e-6)，σ_batch 是 16 個 reward 的單一母體 std。〔P3SPEC:50〕
- **基準臂：** B0 Base；B1 正式 DDPO s42 r200；B2 正式 NFT s42 r200；B3 Phase 2 NFT c_ref 1 s42 r200。〔P3FR:49；P3PRE:220〕

#### 12.2 數學檢查

- **R0 等同 raw M3：** 任何固定的正仿射轉換都會在 advantage 中抵消，所以 R0 與 raw M3 的訓練完全相同。實際 run 中有不變性檢查（max|ΔA| ≤ 1e-5）。〔P3M:12–28；P3PRE:185–187〕
- **尺度：** sd(AB_raw) = √((1+ρ)/2)〔P3M:43〕；|A| ≤ √12 = 3.46，r ∈ [0.154, 0.846]〔P3M:48–50〕。實測 max|A| = 2.70，0 次 skip。〔P3FR:82–86〕
- **混淆：** E[A²] = ρ_w（reward 變異中屬於 prompt 內的比例），所以不同 reward 的有效步長不同。這是 R0／R1／R2 比較的混淆。〔P3M:52–54〕
- **R2 的含意：** min 在每個 prompt 實際上選的是較低的那個 RM，不一定比 R1 安全。〔P3M:33–37, 73–75〕
- **EMA 0.99：** 50 步後仍有 0.99^50 = 0.605 的權重在初始 adapter 上；預測 EMA／raw 位移比約 0.22–0.33。〔P3M:81–85〕
- **移動預算：** LR × 步數 = 4e-5 × 50 = 2e-3；Phase 2 c = 1 為 1e-4 × 200 = 2e-2，約 1/10。預測 ΔM3 < 0.05。〔P3M:91–93〕

#### 12.3 Stage 0 離線分析（DESCRIPTIVE）

| 項目 | 數值 | 出處 |
|---|---|---|
| M3 對 B0 的 6 kHz LPF | +0.131 [0.094, 0.169]（加分） | S0:151–163 |
| AB z 對 B0 的 LPF 6k／4k | −0.517／−0.698（扣分）；R1／R2 把 M3 的 LPF 加分變成扣分 | S0:151–166 |
| B2（正式 NFT） | M3 +0.242；AB z −0.709（Audiobox 抓到崩縮） | S0:186–190 |
| B2s43／B2s44（M3 hacking） | M3 +1.170／+1.095；AB z +0.254／+0.618；R1 +0.986／+1.112；R2 +0.689／+1.000 | S0:186–190 |
| B3（c = 1） | M3 +0.196；AB z +0.197 | S0:186–190 |
| M3 與 AB 的相關 | B0 0.29；全部 0.55；BoN prompt 內 0.56 | S0:219–224 |
| 逐首 LPF 偏差的 Spearman | −0.06／−0.13／−0.08（沒有共同的 LPF 偏差） | S0:178–180 |

- **解讀：** ensemble 能擋 B2 型的崩縮（Audiobox 給負分），擋不住 B2s43／s44 型的 hacking（Audiobox 也加分）；R2 只拿掉 R1 增益的 .30／.11。〔S0:202–209〕

#### 12.4 訓練結果（正式 test 100 題、三個 seed）

- **s42 主要結果（EMA u50 vs B0）：**〔P3S42:7–18；P3FR:97–104〕
  - R0：ΔM3 +0.0054、ΔKL −0.0076 [−0.0146, −0.0009]、Δz_AB +0.0089 [+0.0008, +0.0177]、ΔFAD +0.002，PASS；
  - R1、R2：NONINF。
- **三 seed 的 GQ：** EMA u50 下 R0 為 PASS／NONINF／NONINF，R1／R2 為 NONINF × 3；raw u50 與 validation 選點全部 NONINF。〔P3T:25–27〕
- **EMA u50 的 ΔM3（pooled [三 seed 範圍]）：** R0 +0.0027 [+0.0003, +0.0054]、R1 +0.0023 [+0.0016, +0.0034]、R2 +0.0042 [+0.0027, +0.0053]。arms 之間沒有任何 replicated 差異。〔P3T:34–43〕
- **raw u50：**〔P3T:47–51〕方向與 Phase 2 的 hacking 相同，幅度約 1/100〔P3T:65〕。

| raw u50 vs Base | ΔM3 | ΔFAD | Δcentroid (Hz) |
|---|---|---|---|
| R0 | +0.0140 | +0.037 | −32.0（rolloff −54.4） |
| R1 | +0.0106 | +0.061 | −12.3 |
| R2 | +0.0115 | +0.062 | −10.6 |

- **同一 test 上的對照：**〔P3S42:16–18〕
  - B2：ΔM3 +0.3119、Δz_AB −0.6123、ΔCLAP −0.11359、ΔKL +0.5226、ΔFAD +5.893；
  - B3：ΔM3 +0.2070、ΔFAD +0.462，FAIL。
- **自算（從 training_stability.csv，DESCRIPTIVE）：**
  - 9 個 arm × seed 的 raw drift，從 update 30 到 50 成長 38.5%–75.2%；EMA／raw 位移比 0.207–0.238。〔P3TS〕
  - 前者超過 D-STEP 的 drift 條件（≥ 25%），也遠高於 D-REF 的條件（< 10%）。〔P3PRE:197–199〕
  - cos(g_NFT, g_ref) 與 raw val M3 的條件未查到，所以完整的 D-label 未定。

#### 12.5 解讀

1. **三組都貼近 Base，是預註冊預期的 near-null。** 移動預算約為 Phase 2 c = 1 的 1/10〔P3M:91–93〕，EMA 再把位移壓到約 0.2 倍。
2. **raw 權重已經沿低通方向小幅移動**，所有 reward 定義、所有 seed 都同向。ensemble 的 centroid 降幅較小（−11／−12 vs −32 Hz），但這不在預註冊的比較集合內，沒有檢定。〔P3T:68–69〕
3. **「ensemble 能防 hacking」目前沒有支持。** 離線證據顯示 Audiobox 對 M3 hacking 候選也給高分；訓練證據的移動量太小，無法判斷。
4. **drift 仍在增長**（自算 38–75%），表示這個預算下還沒到 reference 平衡點。要延長訓練（P3E）才能回答。

**限制：**
- test 只用一次，不用來選點。〔P3T:81〕
- 沒有人評。〔P3H〕
- M3 的授權 gate 為 NOT_ACCEPTED。〔P3FR:242〕
- dev 聽測音檔用的是 12 個 D100 prompt，不是規格的 20 個。〔P3AUD:65；P3H〕

**標籤：** **NO-EFFECT**（EMA u50，三 seed NONINF）；raw 低通漂移 **DESCRIPTIVE**（三 seed 同號）；ensemble 效果 **PENDING**。

#### 12.6 P3E 延伸實驗（PENDING）

- **問題 Q1–Q4：** 延長到 100／200 updates、R3 = Audiobox-only、多 seed、raw／EMA、matched effective update。〔P3E:26–42, 68–74〕
- **Gate：** S4 → S5 的 gate 在 raw drift 成長 ≥ 10%，或 raw val M3 上升時打開。文件自承這個 gate 幾乎必定打開，只是防止停滯的保險。〔P3E:90–99〕
- **預測：** EMA 的初始權重殘留，100 步為 .366，200 步為 .134。〔P3E:138–147〕
- **預算：** lane 0 約 41.7 h，1,800 updates。〔P3E:159–162〕
- **狀態：** 快照與文件中都沒有結果。〔P3AUD:74；P3T:80〕

---

### 13. 組員 Rubric 分支（`feat/nft-rubric-alignment`，9954a3b）的審查結論

- **總判定：** ADOPT_AFTER_FIXES。數學 PASS、程式 FAIL、baseline PASS、測試 PASS。〔BRV:1–2〕
- **數學正確：** NFT 目標函式沒有更動；batch_std 與官方 global_std、Rubric A.5/A.10 一致；EMA 衰減式與官方相同。〔BRV:19, 55, 60〕
- **F1（必定發生的 bug）：** `policy.py:203` 對唯讀 property `decoder_dtype` 賦值，fp32 的 full recipe 一定會當掉。〔BRV:21〕
- **默默失真的 bug：** `run_smoke` 與自帶 policy 的路徑只重設 LoRA 數值，所以 r／α／target、steps／shift、precision 都不會生效，也不會報錯。〔BRV:22〕
- **設計風險（推斷）：** 所謂保守的 lr 1e-4（配 r32/α64 + Gaussian 初始化），每步的權重位移仍約為已崩潰近似臂的 2.8–3.7 倍；lr 3e-4 約 8.5–11 倍。相對近似臂同時改了 ≥ 12 個旋鈕，結果無法歸因。〔BRV:23〕
- **研究誠信：** 疊加了未通過 O2 的 RC。〔BRV:24〕
- **prompt-contrastive：** R′ = R(x, c_b) − α·mean_{b′≠b} R(x, c_{b′})。〔BRV:66, 71–74〕
  - 它會連帶消去與文字無關的真實品質訊號。
  - 若 M3 對正確／錯配文字的分數只差 +0.009（README 引用，審查者未重算），R′ 幾乎全是雜訊；batch_std 再把它放大成單位變異數，等於在雜訊上訓練。
- **abort 與其他限制：** `abort_reference_deviation` 依據 on-policy 指標，會誤觸發〔NUM:97〕；`train_variant.py:551` 要求 prompts_per_round == 1〔HO:96〕。
- **整合：** 3 段純文字衝突；全套測試 298 passed／106 skipped／1 failed（唯一失敗是既有的環境依賴測試）。〔BRV:25〕
- **後續：** 已以 F1–F6 修正移植為 2X-RUB（§10.6），尚未執行。

---

### 14. 數學預測與實際結果對照（我的對照，非官方）

- 官方的逐條對照尚未做。〔OUT:157〕
- 下表只用 legacy 表與 MATH 中的預測文字；Base centroid 取 1755 Hz〔RPT:555〕。

| 預測 | 內容（摘要） | 實際 | 判讀 |
|---|---|---|---|
| P1.1（T11／T12） | M3 不會比正式多升；若有變化應變差〔MATH:125–133〕 | ΔM3 −2.747／−2.625；ΔFAD +18.2／+12.7〔T:matched_lr:19–20〕 | 反駁條件未觸發，方向一致；但崩縮幅度遠超過「二階損失」所暗示的程度 |
| P1.2（T13，β = 0） | V20 M3 變化 ∈ [−0.10, +0.20]〔MATH:135–140〕 | EVD ΔM3 −1.587、ΔFAD +16.186〔T:legacy_ext_vs_base:19〕；V20 值未查到 | 預測區間很可能不成立（EVD 已遠低於下界）；反駁條件（V20 ≥ +0.30）未觸發 |
| P2.4（T09，c = 1） | centroid ≥ Base 的 0.8 倍〔MATH:296–298〕 | Δcentroid −155，約 0.91 倍〔T:legacy_ext_vs_base:15〕 | 成立 |
| P2.5（T05／T06） | T05 M3 差 ≤ 0.08 且 centroid ≥ 0.95 倍；T06 centroid ≥ 0.8 倍〔MATH:300–303〕 | T05 +0.009／−5 Hz；T06 −186 Hz，約 0.89 倍〔T:legacy_ext_vs_base:11–12〕 | 成立 |
| P2.7（T10，無 old-policy EMA 衰減） | 與正式在種子範圍內相同〔MATH:314–317〕 | ΔFAD +35.629、ΔM3 −2.689、abs FAD 42.33〔T:legacy_ext_vs_base:16〕 | 「仍崩縮」成立；「與正式相同」不成立（遠超出重跑範圍 13.6–18.0）。反駁條件（不崩縮，或延後 > 50 輪）未觸發。這對「EMA old 不是錨」〔MATH:258–278〕構成反證壓力 |
| P2.8（T03／T04） | r200 centroid ≤ Base 的 0.6 倍〔MATH:319–322〕 | T03 −878，約 0.50 倍；T04 −688，約 0.61 倍〔T:legacy_ext_vs_base:9–10〕 | T03 成立；T04 略超過 0.6 |
| Phase 3：ΔM3 < 0.05 | 〔P3M:91–93〕 | 三 seed 的 \|ΔM3\| ≤ 0.015〔P3S42；P3T〕 | 成立 |
| Phase 3：EMA／raw 位移比 0.22–0.33 | 〔P3M:81–85〕 | 0.207–0.238（自算，P3TS） | 落在下界附近 |

---

### 15. 假說狀態總表

| # | 假說 | 證據 | 狀態 | 出處 |
|---|---|---|---|---|
| 1 | NFT 退化是因為 c_ref 太小 | c = 1e-4 時 reference 梯度比 ≤ .016%、位移 ≤ .28%（等同沒有）；c ≤ .01 時 FAD 與 c = 0 相近；c = 1 把 ΔFAD 降到 +0.46／+0.29／−0.22。但 c = 1 仍為 FAIL／FAIL／NONINF，正式 test 也 FAIL，centroid 仍下降 | **有支持**（作為劑量因子）；「加大 c 即可優於 Base」**已否證** | INC:151–203；Q4S:7–14；T:matched_lr:37–39；P3FR:101 |
| 2 | NFT 退化是因為 LR 太大 | Q4 的 LR 主效果 ΔFAD −5.56／−2.59／−1.37（三 seed CI 皆 < 0）；LR 6e-4 三 seed 全部崩縮；LR 4e-5 時 0 PASS、centroid 仍下降 | **有支持**（劑量；與 c 互相替代） | T:q4_factorial:7–15；T:matched_lr:22–25, 31–33 |
| 3 | NFT 退化是因為 backbone（1.5 vs v1） | v1 相對自身 Base 3/3 PASS，DiD ΔFAD −12.1／−5.7／−3.6；但 v1 Base 本身較差、v1 NFT 的絕對 FAD 仍高於 1.5 Base，有 13 項無法對齊，沒有 v1 DDPO | **未定** | T:backbone_v1_vs_15:7–27；V1I:63–75 |
| 4 | NFT 退化是因為 M3 偏差（低通） | M3 低通偏好 CONFIRMED（+.304、+.321；Stage 0 +0.131）；NFT 的 centroid 100/100 下降；M3 相同時 CLAP 低 .10。但 s42 退化時 M3 也下降（−0.548），「利用」只有相關證據 | **有支持**（偏差存在 CONFIRMED；因果連結 DESCRIPTIVE） | INC:58–65；S0:151–163；P1A:54, 57；R1219:19；RCM:58 |
| 5 | DDPO 不動是因為 LR 或更新力度太小 | LR 4e-5–3e-4 不動；2e-3／6e-3 崩縮且 M3 −2.7；β = 0 崩縮；600 輪 FAD 上升、M3 下降；Adam 步長 RMS ≈ 0.229η 並不小 | **已否證**（LR 與更新數）；KL 強度的維度**未定**（XM 未開始） | T:matched_lr:7–20；T:legacy_ext_vs_base:19；T:master_vs_base:56, 58；MATH:70–79；T:xm_cross_matched |
| 6 | Adaptive reference 有幫助 | pi／dual／prop × 3 seeds 都沒有 PASS；相對固定 c = 1 只是沿同一取捨曲線移動；c 振盪到 max/min 1e3；AR2 兩臂 G1 FAIL | **已否證**（限已測的控制器與 δ；AR2 PI control 未完成） | T:master_vs_base:32–44；RA:54–68；T:ar2:7–8, 14 |
| 7 | Timestep 分層（或更多 timestep）能減輕退化 | TS − ctrl ΔFAD +1.30 [−0.45, +3.52]，沒有可偵測的好處；16 個 timestep 更差（+13.2）；梯度雜訊假說已被部分否證 | **已否證**（描述性、單 seed；不排除 < 2 FAD 的小效果） | T:misc_contrasts:5；T:legacy_ext_vs_base:29–30；INC:229–236；V1P:34 |
| 8 | Rubric recipe 能修好退化 | 近似臂 COLLAPSE（M3 −3.36、FAD +13.5）；LOO 四臂全部 DEGRADED；單加 LR 3e-4 時 FAD +19.3；完整移植（r32/α64、EMA、40 步 shift 3）NOT_STARTED | **已否證**（就近似版而言）；完整移植**未定** | T:rubric_loo:7–12；T:rsf_single_factor:13；T:rubric_port |
| 9 | Ensemble 能抵抗 hacking | 離線：R1／R2 對 M3 hacking 候選仍給 +0.99／+1.11（R2 +0.69／+1.00）；訓練：三臂都 near-null；raw centroid 降幅較小但沒有檢定；P3E 未出 | **未定**（偏否） | S0:186–209；P3T:47–51, 68–69 |
| 10 | LoRA 容量是瓶頸 | **無直接實驗**：r32/α64 單因素 NOT_STARTED。間接證據：r8 已足以 hacking（M3 +1.1–1.5）或崩縮（FAD +11 至 +19），所以容量不是「動不了」的原因；是否限制「改善」則未測 | **未定**（無直接實驗） | T:rubric_port；RUBP:16；T:matched_lr:29–33 |
| 11 | 實作或數值錯誤造成退化 | NFT loss 與官方逐行一致；不是 logging bug；各項 parity 通過 | **已否證** | AUD:5；NUM:11；RCM:65 |
| 12 | 訓練隨機性是唯一原因 | 每次重跑都退化；隨機性主導的是幅度（FAD 差可達 4.4）與 M3 的符號 | **已否證**（「唯一」）；作為幅度的來源**有支持** | T:training_variability:5–11；RCM:66 |
| 13 | 梯度雜訊是主因（官方稽核排名第一） | 更多 timestep 或更大 G 在相同輪數下沒有改善；T22 勘誤後修正為「更新次數是主要因素之一」 | **已否證**（部分） | V1P:34, 105–110；AUD:6–12 |
| 14 | RC 頻譜修正能擋 hacking | O2 在正式 NFT u200 未通過；帶內變暗偏好只從 +.304 降到 +.277；沒有進 RL | **已否證**（離線 gate） | W25I:89–107 |
| 15 | GPU 型號造成結果差異 | 同 checkpoint 推論 DiD ≈ 0；c = 1 訓練的 DiD ≤ 0.016 FAD；弱 reference 的跨卡差與同卡重跑同量級 | **已否證**（評估）；訓練差異歸入隨機性 | T:cross_gpu:9–39；WS2:5, 19 |
| 16 | Phase 3 的 near-null 是預算不足（D-STEP），而非 reference 平衡（D-REF） | raw drift 從 30 到 50 成長 38–75%（自算），符合 D-STEP 的 drift 條件；cos 條件未查到；P3E 未出 | **未定**（偏 D-STEP） | P3TS；P3PRE:197–199；P3E:90–99 |
| 17 | M3 適合繼續作為唯一 reward | 有低通偏好（CONFIRMED）；Audiobox 不完全互補（相關 0.55）；用 M3 做 BoN 在 Base 上 CLAP 不變（訊號並非全無效）；正確與錯配文字的分數差 +0.009（未重算）；授權 gate NOT_ACCEPTED | **未定**（偏否） | INC:58；S0:219–224；RPT:599–601；BRV:72；P3FR:242 |

---

### 16. 文件之間的不一致與未查證項目

1. **X05 數值不一致：**
   - 12/19 首次紀錄為 +.2598 [+.1846, +.3354]〔R1219:18〕；
   - 32 題為 +.321 [.175, .459]〔INC:65〕，W25EF 則記為 +.3208／+.3207／+.3214〔EF:37〕；
   - 68 題為 +.304 [.217, .397]〔INC:58〕；同一 68 題在 W25I 記為 +.304 [.216, .398]〔W25I:103〕（CI 尾數不同）。
   - 12/19 那筆的題數與前處理未載明，**未查證**。
2. **X08 vs B3：** 正式 reference 梯度比，X08 為 .042%、cos −.809，B3 s42 r200 為 .015%、cos −.26。方法與 prompt 數不同。〔RCM:372〕
3. **RSF vs 近似臂（不可加）：** 單加 LR 3e-4 的 FAD +19.3，大於同時改 4 個旋鈕的近似臂（+13.5），但 M3 −0.08 vs −3.36〔T:rsf_single_factor:13；T:rubric_loo:7〕。只有單 seed，5070 Ti 的重跑範圍為 13.4–15.4（abs）。
4. **RSF 的「base」：** handoff／W26L 寫「RSF control FAD 8.5」，指的是 125u 的正式 NFT 對照，不是 Base（5070 Ti Base 約 6.77）〔W26L:9–14；V1P:24〕。數值與表一致（abs 8.51）。
5. **T10 vs MATH：** MATH P2.7 預測 T10「與正式相同」，但 T10 的 abs FAD 42.33 遠超重跑範圍〔MATH:314–317；T:legacy_ext_vs_base:16〕；MATH 中「EMA old 不是錨」的論述〔MATH:258–278〕沒有被更新。MATH 本身也標示未經獨立審查〔MATH:873–891〕。
6. **預測沒有正式對照：** 預測與結果的逐條比對尚未做〔OUT:157〕。§14 只是我的部分對照。
7. **GQ 計數範圍：** RESEARCH_PROGRESS 的「v1 PASS 3/3（c = 1 為 2/3）」與 RCPT 的 new-wave GQ（PASS 5、FAIL 9、NONINF 2）一致；Phase 2 主體的 PASS 4 全部是 DDPO〔RA:50〕。兩份計數範圍不同，引用時要分開。
8. **DDPO β.02：** handoff 稱 β.02「不一致」，RA 則列 b02 s42／s43 為 GQ PASS。兩者都成立：β.02 在 5 個 seed 中 2 個 PASS，β.02 − β.04 的 M3 差符號不一〔T:master_vs_base:59–61, 64, 66；T:ddpo_beta:7–11〕。
9. **Phase 3 的 D-label：** RESEARCH_PROGRESS 稱診斷結果「在本機文件未載明」〔PROG:369〕。我從 P3TS 算出 drift 條件，但 cos(g_NFT, g_ref) 與 raw val M3 的條件**未查到**。
10. **Phase 3 B2 的 test 數字** 與 P1A 的 Phase 1 test 統計相同（CLAP −0.114、KL +0.523、FAD +5.89）〔P3S42:17；P1A:102–109〕，推測是重用同一份 test 輸出，**未查證**。
11. **M3 對正確／錯配文字的差 +0.009** 是審查轉引 README 的數字，審查者未重算〔BRV:72〕，**未查證**。
12. **快照之後的 PENDING：** XM、REG、Rubric 移植、RSL（26l）、v1 DDPO（26h）、P3E、26j 複驗（RA:209 為 0）、AR2 PI control、RSF s43／s44、DDPO s42 B3。全部都沒有結果，或在 2026-12-21 16:51Z 的快照中**未查到**。
13. **official-like light 的確切設定：** 只查到 100u、5090、s42〔T:master_vs_base:68〕，以及稽核建議的 G24／pooled／49 timesteps／LR 3e-4〔AUD:16〕。light 版是否縮減了 timestep（稽核建議的 lite 為 16 + stratified）**未查到**。
14. **Phase 2 GPU-h：** handoff 記 35.2 GPU-h、63 items〔HO:121〕。統計範圍沒有核對，本節不引用為總成本。


# 第 5 部分　真人盲聽

> 來源檔:`tmp/inventory_20261222/sections/S4_human_listening.md`(盤點 agent 撰寫，數字附 `路徑:行號`)。

## S4 真人盲聽結果（P7_HUMAN）

出處前綴：`D/` = `final_project/deliverables_20261221/`；`PROT` = `D/BLIND_LISTENING_PROTOCOL.md`；`HAND` = `D/pair1_work/HANDOFF_PAIR1_20261221.md`；`RPT_PAIR` = `D/human_eval_report/REPORT.md`；`RPT_PICK` = `D/human_eval_report_pick/pick1-20261221/REPORT.md`。

### 0. 一句話結論（PRELIMINARY）

**截至報告檔時間（pair1 與 pick1 報告均產生於 2026-12-21T14:00Z，早於 16:00Z；`RPT_PAIR:5`、`RPT_PICK:5`），沒有任何一版問卷有可用於推論的真人結果。** 唯一有分析數字的是 pair1：1 位聽者、12 題，S1 三個比較對各 4 題，全部 n.s. 且無 CI（`RPT_PAIR:40-48`）。因此真人偏好不能用來支持或否定「DiffusionNFT 聽感比 Base 差」，報告中此問題只能引用自動指標與研究端的聽感觀察，不能引用本章。
晚於 14:00Z 的狀態只有 handoff 的文字（15:06Z 時 pick1 真人完成 1、進行中 2；`PROT:181`），**沒有對應的分析報告**，pick2 沒有任何報告檔（`D/human_eval_report_pick/` 只有 pick1-20261221）。

### 1. 時間線與狀態總表

| 版本 | 上線（UTC） | 設計 | 有效受試者 / 有效作答 | 資料狀態 | 標示 |
|---|---|---|---|---|---|
| web2-20261220 | 2026-12-20（分段 6 組、完整 12 組，每組 5 段） | 5 模型 | 0 份完成；1 份真人作答中（3/6 組，12/20 13:37Z 後沒動） | 停用，保留不分析 | NO DATA |
| web3-20261220 | 2026-12-20T13:45:59Z | 3 模型 × 12 組 | 0 份完成（截至 12/21 09:11Z） | 未凍結 | PENDING |
| pair1-20261221 | 2026-12-21T10:01:28Z | 配對 A/B，S1–S4 | 1 位聽者 / 1 session / 12 題 | 未凍結；13:06Z 起停收新輪 | PRELIMINARY |
| pick1-20261221 | 2026-12-21T13:06:33Z | K=4 選最喜歡 | 報告：0 位 / 0 題；15:06Z handoff：完成 1、進行中 2（無分析） | 未凍結 | PENDING |
| pick2-20261221 | 2026-12-21T15:06:57Z | K=5 選最喜歡 | 未查到（無報告、無數字） | 未凍結 | PENDING |
| offline20-20261221 | 2026-12-21（離線 zip） | 20 題 × 3 段 | 未查到（答案檔為私有，未開啟） | 無凍結紀錄 | PENDING |

出處：web2/web3 `PROT:42-86`、`HAND:5`；pair1 `PROT:88-108`、`HAND:69-71`；pick1 `PROT:146-167`（部署行）、`HAND:89-95`；pick2 `PROT:169-181`、`HAND:102-105`；offline `PROT:183-191`、`HAND:106`。
資料凍結：全部都沒有凍結紀錄；protocol 規定正式分析要加 `--final` 並寫明凍結時間與 SHA-256，凍結前一律是暫時性結果（`PROT:252`、`RPT_PAIR:3`）。

### 2. 各版設計

共同刺激（`PROT:5-25`）：prompt 取自 D100 dev 集（MusicCaps），12 個，用固定 seed 抽樣、6 個曲風層各 2 個；每段 10.000 s；響度 −19.5 LUFS、true peak ≤ −1 dBTP，無濾波；線上為 256 kbps MP3；匿名 8 碼檔名，對照表只在私有資料夾（本章不引用）。同一 prompt 下各方法使用同一 generation seed。

- **web2（5 模型）**：Base、DDPO β=.04、Original NFT、NFT fixed c=1、Adaptive Reference PI；每段四項評分 1–5（音質、音樂性、符合描述、整體喜好）加每組最喜歡／最不喜歡各一；分段版每人 6 組（A/B 集，伺服器依代號分配）（`PROT:27-62`）。
- **web3（3 模型）**：同批 MP3 只留 Base、DDPO β=.04、Original NFT；每人做全部 12 組、約 20–25 分鐘；改版因組員指出報告只比較三個方法（`PROT:64-86`）。分析計畫：每位聽者對 Base 的 Wilcoxon，Holm 校正（每項評分 2 個比較、四項共 8 個）（`PROT:236-248`）。納入條件：完成、評完 ≥90% 被分配音檔、同代號只算最早一份（`PROT:240-244`）。
- **pair1（A/B）**：一輪 = 一個研究組的一個 block、12 題，每題 A／平手／B 五問（整體偏好 ov 為主要，其餘探索性）；每段至少聽 6 秒。S1 = Base/DDPO/NFT 原版（3 對）；S2 = NFT c=1 對 Base 與對 NFT 原版；S3 = ACE-Step v1 Base/NFT 原版/NFT c=1（s42 r200）；S4 = Rubric-paper-like 近似（125u，5070 Ti，非論文重現）對同卡 Base 與 NFT 125u 對照（`PROT:88-108`、`RPT_PAIR:88-104`）。偏好分數 =（x 勝 + 0.5×平手）/n，0.5 = 無差別（`RPT_PAIR:27`）。
- **pick1（K=4）**：Base、DDPO β=.04（Expr4 formal u200）、DiffusionNFT 原版（Expr4 formal u200）、Rubric-paper-like 近似（125u，5070 Ti 生成）；每題 4 段（A–D）只問最喜歡的一段，必選；一輪 5 題；機會水準 1/4（`RPT_PICK:5,40-48`、`PROT:146-160`）。12 個 prompt、12 個 block，每 prompt 恰出現在 5 個 block（`PROT:146-160`）。
- **pick2（K=5）**：在 pick1 四模型加上 Phase 3 R1 EMA u50（mean z_M3/z_AB，5090，12 個公開 prompt，同 seed）；機會水準 1/5；`too_fast` 門檻 150 秒；pick1/pick2 分開分析不合併（`PROT:169-181`）。
- **offline20（3 模型）**：Base、DDPO β=.04、NFT 原版；12 個網站 prompt 加 8 個新 prompt；回傳 20 個數字（1–3）；機會水準 1/3；同一份 zip 給所有人（`PROT:183-191`）。

### 3. 納入／排除規則

- 一般（`PROT:219-222,231-235`）：排除測試資料（代號 `TEST-` 開頭或 `?test=1`，`is_test=1`）；`too_fast`（web 版原為短於 3 秒 × 段數）與 `heard_exceeds_elapsed`（聽的總秒數超過經過時間 5 秒以上）預設排除，`no_server_start` 只記錄；同代號只算最早一份。
- pair1（A1，`PROT:112-119`）：`too_fast` = 伺服器開始到提交短於 2×6 秒×12 題 = 144 秒；`--include-flagged` 為敏感度分析；每位聽者每研究組另做只用第一輪的敏感度分析。報告門檻：研究組 ≥20 位納入聽者且每對 ≥60 題 → SAMPLE_MET，否則 PRELIMINARY（`RPT_PAIR:9`）。Holm 的家族、旗標顯示與 CI 規則見 A3（`PROT:138-145`）；納入聽者 <5 位不顯示 CI。
- pick1（`PROT:146-160`、`RPT_PICK:9-10`）：`too_fast` = 4×6×5 = 120 秒；門檻 ≥30 位納入聽者且 ≥150 題才 SAMPLE_MET；之前一律 PRELIMINARY。
- 實際排除數：pair1 與 pick1 在 14:00Z 都是 0 個測試被略過、0 個 too_fast、0 個 heard_exceeds_elapsed（`RPT_PAIR:161-172` 的排除表、`RPT_PICK:9`）。測試 session 在後台是另計：pair1 共 5 個 session，1 個真人完成、4 個測試完成（`RPT_PAIR:152-159`）；pick1 為 1 個進行中、6 個測試完成（`RPT_PICK:33-38`）。（測試 session 已在後台狀態表另列，不計入納入數。）

### 4. 結果

#### 4.1 pair1 S1（唯一有數字的一組；PRELIMINARY，1 位聽者）

快照時間 2026-12-21T14:00:23Z（`RPT_PAIR:5`）。聽者 1 人、session 1、12 題，每個配對 4 題；聽者 CI、交叉 CI 皆 n/a（<5 位聽者）（`RPT_PAIR:40-48`）。

| x vs y | n | x勝 / 平手 / y勝 | 偏好分數 | 淨偏好 | 聽者 Wilcoxon p | Holm p |
|---|---|---|---|---|---|---|
| DDPO β=.04 vs Base | 4 | 2 / 1 / 1 | 0.62 | +0.25 | 1.000 | 1.000 |
| NFT 原版 vs Base | 4 | 3 / 0 / 1 | 0.75 | +0.50 | 1.000 | 1.000 |
| NFT 原版 vs DDPO | 4 | 3 / 0 / 1 | 0.75 | +0.50 | 1.000 | 1.000 |

出處 `RPT_PAIR:46-48`（效果量 `:54-56`）。次要問題（音質、音樂性、符合描述、噪音與瑕疵）每格也只有 4 題，例如 DDPO vs Base 的音質與符合描述都是 4 題全平手；NFT 原版對 DDPO 的「符合描述」為 1 勝 / 0 平 / 3 敗（偏好分數 0.25）（`RPT_PAIR:62-78`）。Bradley–Terry–Davidson（ov）對 Base 的預期偏好分數：DDPO 0.59、NFT 原版 0.78，均無 CI（`RPT_PAIR:82-86`）。
解讀：每格只有 4 題、1 位聽者，p 值全為 1.000；**不能據此說 NFT 比 Base 好，也不能說比 Base 差**。唯一的真人作答時長約 798 秒（`RPT_PAIR:183`），比預估的 8–10 分鐘長（`PROT:125`）。

S2、S3、S4：納入資料 0（`RPT_PAIR:88-104`），沒有真人結果（包含 ACE-Step v1 與 Rubric）。S5（reward-hacking 組）從未部署（`PROT:136`）。

#### 4.2 真人對照 RM（探索性，不可當結論）

報告含 M3/CLAP/KL-PaSST 的 ΔRM 與真人 unit 分數的一致性表（`RPT_PAIR:106-146`），但因 S1 只有 1 位聽者、每格 4 個 unit，真人方向全部是「不確定」，旗標為 pending 或「–」。例：S1 NFT 原版 vs Base，M3 ΔRM 為 +0.86（10/2 個 prompt 偏 NFT），CLAP 為 −0.184、KL-PaSST（反向）為 −0.483，與真人 0.75 並列，只有 4 個 unit（`RPT_PAIR:117-119`）。這與 reward hacking 敘事（M3 升、其他指標降）方向相同，但真人端無統計力，**不能當真人佐證**。S3、S4 的 ΔRM 列真人欄位全為「沒有資料」（`RPT_PAIR:129-146`）。

#### 4.3 pick1（K=4）

報告納入分析的 session 為 0，所以不計算任何統計、不畫圖，各模型被選比例 **未查到（尚無）**（`RPT_PICK:12-14,31`）。納入聽者 0（門檻 30）、納入題數 0（門檻 150）→ PRELIMINARY（`RPT_PICK:31`）。報告後的狀態只見於 handoff：部署 pick2 當下 pick1 真人完成 1、進行中 2（`PROT:181`）。

#### 4.4 pick2（K=5）與 offline20

沒有報告檔、沒有任何選擇率：**未查到**。含 Phase 3 R1 的真人結果還沒有。

#### 4.5 web2 / web3

web2 唯一真人作答未完成（3/6 組），不提供續答、不納入 pair1 分析（`PROT:123`）；web3 在 12/21 09:11Z 為 0 份完成（`HAND:5`）。早期 `final_project/notes/listening_setup.md` 是未上線的 pilot（「還沒公開」，`final_project/notes/listening_setup.md:3`），不產生資料，也不引用。

### 5. 哪些模型還沒有真人結果

- 完全沒有（任何版本都 0）：DiffusionNFT + Rubric 近似、Phase 3 R1 EMA u50（pick2 才首次出現）、ACE-Step v1 系列（S3 0 題）、NFT c=1（S2 0 題）、Adaptive Reference PI（只在 web2 設計，無完成作答）、Temporal reward（30 秒、不同 backbone、prompt 來自凍結集，從未納入；`PROT:97`）、Phase 3 R0/R2（使用者規定正式 TEST 集保密，不上網站；`PROT:124`、`PROT:169-173`）、v1 DDPO（未部署，`PROT:97`）。
- 只有 1 位聽者的初步數字：Base、DDPO、NFT 原版（pair1 S1，每對 4 題）。

### 6. 限制

1. 樣本：目前最多 1 位聽者；SAMPLE_MET 門檻 pair1 為 ≥20 位且每對 ≥60 題，pick 為 ≥30 位且 ≥150 題（`RPT_PAIR:9`、`RPT_PICK:10`）。
2. 版本不可合併：web2（5 段）、web3（3 段）、pair1（A/B）、pick1（K=4）、pick2（K=5）、offline20 的選項數與機會水準不同（`PROT:78`、`PROT:176`、`PROT:189`）。
3. R1 ≈ Base：審查實測 R1 與 Base 差值中位數約 −32 dB，12 個 prompt 中 11 個相關 ≥0.999，兩者會互相分票，因此 DDPO/NFT/Rubric 對 Base 的主要結果以 pick1 為準；另預先登記 Base+R1 合併分析（A4 更正：其他模型的被選比例 − 合併組被選比例 ÷ 2）與排除 pick1 回頭者的敏感度分析（`PROT:177-179`）。
4. 可能破盲的線索：NFT 原版與 Rubric 近似結尾 1 秒仍有聲音（NFT 7/12、Rubric 10/12），其他方法多半淡出；S3 整組響度 −22.5 LUFS，比其他組小約 3 dB；Rubric 在 5070 Ti 生成（`PROT:104`、`PROT:167`、`PROT:254-258`）。
5. 兩個近乎相同的配對（S1 DDPO vs Base 平均相關 .93、S2 c=1 vs Base .90）預期多數選「差不多」，解讀為「聽不出差別」，不算失敗（`PROT:104`、`PROT:118`）。
6. 10 秒片段、12 個固定公開 prompt（dev 集，不是正式保留集）、無注意力檢查、聆聽時間為客戶端回報（`PROT:260-261`）。離線版另無聆聽時間記錄、題序與位置對所有人相同（`PROT:191`）。
7. 授權：M3 權重授權欄位仍為 NOT_ACCEPTED，使用者轉述課程內與課程外分享皆「已同意」（`PROT:282-283`）；網站不散布 M3 權重或分數。
8. 分析者看過 1 份 S1 摘要後才補 A3 規則（旗標與顯示規則，不依方向）（`PROT:138-145`）。

### 7. 查不到的項目

- pick1 於 14:00Z 之後的真人納入數與各模型被選比例；pick2 全部；offline20 的回覆人數與選擇率；web3 完成份數（12/21 09:11Z 之後）；pair1 於 14:00Z 之後的新作答。
- 原因：沒有 14:00Z 之後的報告檔；私有答案/快照檔依任務規定未開啟；也不連網查線上資料庫。
- 引用本章前建議由持有平台的對話在凍結後重新執行 `update_human_eval.py` 並更新時間戳。
