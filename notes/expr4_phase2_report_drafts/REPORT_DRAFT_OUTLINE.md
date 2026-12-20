> 草稿(2026-12-20 晚，數字快照 12/20 17:59)。12/21 18:00 凍結前須依最終結果更新；未經獨立審查。

# 完整研究報告：章節大綱與要點（草稿）

**暫定標題：** 以學習型音樂 reward model 微調 ACE-Step 1.5：DiffusionNFT 與 DDPO 的受控比較，以及 NFT 品質退化的根因分析。

- 數字快照 2026-12-20 17:59〔RA〕；凍結（12/21 18:00）後只引用凍結時已驗證的結果。
- 來源代號同 `ROOT_CAUSE_EVIDENCE_MATRIX.md`。
- 每節標示研究型態：confirmatory／exploratory／descriptive。
- 每個結果標示 CONFIRMED／DESCRIPTIVE／PRELIMINARY／HYPOTHESIS／FAILED／PENDING。

---

## 摘要（約 200 字，最後寫）

- **問題：** 用 M3 reward 對 ACE-Step 1.5 Base 做偏好微調；比較 DiffusionNFT 與 DDPO。
- **正式結果（CONFIRMED，單 seed、預先指定第 200 輪）：** NFT 驗證 M3 +0.677，但 CLAP、FAD、KL-PaSST 全部顯著變差；DDPO 幾乎不動〔FR〕。
- **根因分析（D100 開發集，exploratory 為主）：**
  - M3 的低通偏好已複驗；
  - 正式 reference 項等同不存在（真模型梯度分解，3 seeds）；
  - LR 與 reference 強度是互相替代的煞車（3-seed 2×2）；
  - 加強正則化只做到不退化，沒有獨立改善；
  - 訓練隨機性很大（同設定 FAD 13.4–18.0）。
- **未完成：** ACE-Step v1、matched LR、人類盲聽（PENDING）。

## 1. 緒論

- **動機：** 文字生成音樂缺少可擴展的人類偏好訊號，學習型 RM 是替代；但 RM 是 proxy，可能被過度最佳化。
- **研究問題：**
  - RQ1：在相同 backbone、RM 與 rollout 預算下，NFT 與 DDPO 的 reward 提升與品質變化如何？
  - RQ2：NFT 的品質退化來自 RM 偏差、最佳化設定，還是訓練隨機性？
  - RQ3：正則化（固定或自適應 reference）能否在不犧牲品質下保留 reward 提升？
- **貢獻（只寫已有證據者）：**
  - 音樂 flow model 上 DDPO vs NFT 的受控比較；
  - 三種現象（hacking／collapse／隨機性）的操作定義與分離；
  - DDPO KL 與 NFT velocity-MSE 的精確換算；
  - 真模型梯度分解與 3-seed factorial。
- **不寫：** 「提出有效的新方法」（AR 尚 PRELIMINARY／PENDING）；「優於 SOTA」。

## 2. 相關工作（查證後再寫，novelty 謹慎）

- **DDPO**（Black et al., arXiv 2305.13301）；**Flow-GRPO** 的 Flow-SDE（arXiv 2505.05470）〔MET §1〕。
- **DiffusionNFT**（arXiv 2509.16117；官方 `cbb14f84`）。注意：reference 項只在程式中出現，論文正文與 Algorithm 1 沒有〔AUD §1.1〕。
- **Rubric-Based Optimization for TTM**（arXiv 2610.03589）：ACE-Step v1、125 次更新、論文自陳 50–100 次後退化、無程式碼、無 FAD／KL〔AUD §2〕。
- **Reward over-optimization**、PPO adaptive KL。自適應 reference 與 adaptive KL 的關係須查原始文獻後再宣稱差異〔INC §5〕〔25L〕。
- **待補（待確認）：** 音樂 RL 微調的其他文獻、多 backbone 研究；不得憑記憶列文獻。

## 3. 方法

### 3.1 生成模型與 LoRA
- ACE-Step 1.5 Base（HF `ACE-Step/acestep-v15-base` @`e432212f`）；50 步、shift 1、guidance 1、10 s、48 kHz〔FR §3、§4〕。
- LoRA r8/α8，作用在 q/k/v/o；5,505,024 參數（0.23%）；B=0，因此初始策略恰為 Base〔FR §3〕。

### 3.2 Reward M3
- Robust_RM `087c9469`，TuneJury MLP。輸入為 CLAP audio、MERT、CLAP text〔FR §3〕。
- 與評估 CLAP 共用 checkpoint，須在限制一節寫明〔FR §3、§6〕。
- 授權 gate 為 NOT_ACCEPTED，權重不公開〔FR §9〕。

### 3.3 DDPO（A1）
- Flow-SDE（a=.7）、on-policy、PPO 形式但單一 inner epoch（ρ=1，等於 score-function）、β=.04、LR 6e-4〔MET §4〕。
- replay parity 規則：記錄 1e-2、中止 5e-2〔MET §4〕。

### 3.4 DiffusionNFT（A3）
- 官方目標函式逐行移植：v±、r 映射、adaptive weighting、old-policy soft update；c_ref=1e-4、LR 1e-4〔MET §5〕〔AUD〕。

### 3.5 正則化的數學對應（CONFIRMED，代數 + CPU）
- KL^code_k = w_k · 每元素 velocity MSE，w_k = b_k²/(2σ_k²)。
- t<1 時 βw_k = 1.2653e-3 · (1−t)/t；範圍 1.633e-5 至 6.200e-2；網格平均 4.428e-3 = 44.3 × 1e-4〔RM §2、§4、§5〕。
- 不可做的解讀：係數比 ≠ 梯度比 ≠ 更新比；兩者作用的狀態分布不同；w_k 是每步量，依取樣步數而變〔RM §5.3〕。
- METHODS 與程式的釐清：KL 是每元素平均；共用的 0.05 警告門檻對兩法不是同尺度〔RM §6〕。

### 3.6 自適應 reference（新變體，PRELIMINARY）
- dual／pi／proportional 三種控制器，e_n = (D̄_n − δ)/δ；參數在 25l 凍結〔25L〕。

## 4. 實驗設計

### 4.1 正式 Expr4（confirmatory，單 seed）
- 資料：train 200／val 20／test 100，MusicCaps 器樂篩選；鎖定檔〔FR §2〕。
- 兩法各 200 輪 × 1 prompt × G4 = 800 rollouts、200 optimizer steps；事先固定評估第 200 輪〔FR §1、§4〕。

### 4.2 Phase 2 延伸（exploratory，D100 開發集）
- D100：train-side 池、排除所有 Expr4 ID、同一套器樂檢查〔PRE §0〕。
- EVD：CFG 1、50 步、k=0；指標為 M3、CLAP、KL-PaSST、FAD、頻譜特徵〔PRE §0〕。
- 最終保留集未使用。

### 4.3 統計
- prompt 成對 bootstrap（4,000；FAD 1,000，每次重算 cohort）〔RA〕。
- 明寫：不含 seed 變異；同設定重跑 FAD 5090 13.6–18.0、5070 Ti 13.4–15.4〔RA〕。
- **GQ 定義**與 NONINF／PASS 的區別（no degradation vs genuine improvement）；near miss 仍 FAIL〔MvB〕。
- 預註冊與獨立審查流程：每波 PREREG、smoke、數值 guard、ADOPT 紀錄〔25I〕〔25L〕〔25O〕。
- 已記錄的偏離：25n 在 s42 結果前預先部署 s43/s44〔25N〕；25i 時間戳更正〔25I〕。

### 4.4 硬體
- RTX 5090 與 RTX 5070 Ti；跨卡只比同卡差與 DiD〔XG〕〔WS2〕。

## 5. 結果

### 5.1 正式結果（CONFIRMED，單 seed）
- Table 1 與配對差：NFT ΔCLAP −.1136、ΔFAD +5.89、ΔKL +.523；DDPO ΔCLAP −.0179，FAD／KL n.s.〔FR §7〕。
- 驗證 M3 與 CLAP 軌跡；NFT 第 176–200 輪不穩定（梯度範數中位數 0.140、refdev 20 輪平均 .309）〔FR §7〕。 〔12/20 數值稽核註記：此處 drift 是逐輪、單一 prompt 的 on-policy `reference_deviation`;固定 Base bank 上第 200 輪 s42/s43/s44 的 velocity MSE 只差 1.35–2.4 倍，見 `ext/docs/NUMERICAL_AUDIT_2026-12-20.md` A3。〕
- 頻譜：測試集重心 2,167 → 632 Hz〔FR §7〕。
- 人評：PENDING〔FR〕〔BLS〕。

### 5.2 NFT 退化的重現與變異（DESCRIPTIVE；退化存在 CONFIRMED）
- s42 七次同指紋重跑（兩卡）＋ s43、s44：全部 ΔFAD > 0（最小 +2.711）〔MvB〕。
- 重跑 SD：5090 FAD 2.31、5070 Ti 1.03〔RA〕；同卡差超出 prompt CI〔TV〕。
- M3 符號依 run 而變：hacking vs collapse 的分界〔MvB〕。
- **圖：** `h_training_variability.png`、`g_cross_gpu.png`。

### 5.3 Reward audit（RM 性質 CONFIRMED；連結 HYPOTHESIS）
- X05 低通來源交互（32 + 68 題，含 loudness／RMS／gain 控制）〔INC §3〕〔25EF〕。
- X06 Best-of-N 與共同支持分析〔RA〕〔R1219〕。
- P1A 同 prompt 內相關〔P1A §3〕。
- RC 修正 reward 未通過離線 gate O2（FAILED）〔25I〕。

### 5.4 正則化（B3 DESCRIPTIVE；劑量 DESCRIPTIVE；Q4 方向 CONFIRMED）
- B3 真模型梯度分解（3 seeds）〔INC §5〕〔25EF〕。
- 劑量反應：c = 0／1e-3／1e-2／.1／.3／.6／1／3〔LEG〕〔MvB〕。
- 固定 c=1 與 c=3：200 輪 vs 600 輪；跨卡〔MvB〕〔XG〕。
- 結論措辭：「不退化」不等於「改善」。

### 5.5 學習率與 LR × reference（CONFIRMED 方向，3 seeds）
- Q4 各 seed 的主效果與交互〔Q4T〕；長程 gate NOT_QUALIFIED（FAILED gate）〔INC §4〕。
- matched LR（25o）：PENDING。依預先寫定規則補 A／B 講法〔25O〕。

### 5.6 DDPO（DESCRIPTIVE）
- 200 輪：PASS 4/11；β 效果依 seed 反轉〔MvB〕〔DB〕。
- 600 輪退化〔MvB〕；legacy 的高 LR 與 β=0 崩潰〔LEG〕。
- DDPO B3：PENDING〔DB3〕。

### 5.7 設定因子與 Rubric-like 近似（DESCRIPTIVE，單 seed）
- 對齊稽核表〔AUD §4〕；Rubric-like 結果〔MvB〕〔SET〕；official-like light：PENDING。
- legacy 消融：timestep（T43/T45）、G（T15–T24）、估計量（T25–T28）、old decay（T10）〔LEG〕〔V1P〕。
- timestep 分層：無益〔INC §6〕。

### 5.8 自適應 reference（PRELIMINARY → 待 25n）
- s42 篩選：AR-pi／dual NONINF；prop 與兩個 ws2 劑量臂 FAIL；均未達 25l 晉級條件〔MvB〕〔ARc1〕。
- 控制器振盪表〔ARC〕。
- s43/s44：PENDING，依 25n 判定 1／2 填入〔25N〕。

### 5.9 ACE-Step v1 vs 1.5（PENDING）
- 依〔V1P〕的 A／B／C 講法；註明 16 kHz vocoder 等無法對齊項。

### 5.10 人類盲聽（PENDING）
- 只引用盲聽對話正式匯出的統計〔BLS〕；不虛構。

## 6. 機制分析

- 以 `ROOT_CAUSE_EVIDENCE_MATRIX.md` 的 H1–H10 總表為主表。
- 「目前最佳整體解釋」整段標 HYPOTHESIS〔矩陣 §3〕。
- 理論支撐（標明 [近似]／[MC]，不是訓練證據）〔XM〕：
  - NFT 穩態是 reward 傾斜的 old policy，每個完整目標步上升 s/5；
  - 參考項尺度分析；
  - Adam 時間重標；
  - LoRA 雙線性加速；
  - 晚期不穩定的四個成分。
- 可否證預測與實際結果對照：例如 XM P2.1–P2.8 對 T05–T10、T41–T45 的命中與否。待確認：逐條比對尚未做。

## 7. 限制

1. 每個方法比較多為單一或少數訓練 seed；prompt CI 不含 seed 變異。
2. 所有品質指標都是 proxy：
   - FAD 為 100 首、VGGish 16 kHz，噪音底 5.01 ± .47；
   - CLAP 與 M3 共用 encoder；
   - KL-PaSST 受 caption 模糊度影響〔FR §6、§9〕。
3. 人類盲聽 PENDING。
4. M3 只有局部可信度（Base 頻譜支持內）；授權未確認。
5. Rubric-like／official-like 都是近似，不是 exact replication〔V1P〕。
6. 合成 MC 與數學推導不是真模型證據〔XM〕。
7. B3 只用 4 個 prompt、一步局部幾何〔INC §5〕〔DB3 §5〕。
8. 跨卡不逐位元一致；部分臂跨 runtime 版本〔WS2〕〔25EF〕。
9. 正式 LR 是在 1.5 SFT 上選的〔MET §9〕。
10. D100 開發集的結果不等於最終保留集；Expr4 測試集僅用於正式評估與 P1A 的探索性重分析〔PRE〕〔P1A〕。

## 8. 後續研究（課堂報告後）

- **最低成本、最高資訊量**（取自矩陣）：
  1. 獨立品質預測器重評既有音檔；
  2. 既有 checkpoint 的時間重標 EVD；
  3. Rubric-like 單因子回退（LR 1e-4）；
  4. 正式 + pooled 單因子。
- **已排程待回收：** AR s43/s44、matched LR、v1、DDPO B3、official-like light。
- **中成本：**
  - 多 prompt batch-std trainer；
  - EMA；
  - 修訂 RC（新預註冊、新樣本）；
  - matched-regularization 2×2（`P2_REG_*` 已實作、未部署〔RM §8〕；部署前須處理三種 hash 變更〔RM §9〕）。
- **論文方向（只在有證據後）：** 可預測崩潰的早期診斷（P1A 變化點）、有因果控制的失敗機制、跨 seed／backbone 的正則化方法、真實人類偏好。**不得因實驗數量多就宣稱頂刊水準。**

## 附錄

- A：完整 master table（`tables/master_vs_base.md`）與 GQ 判定。
- B：legacy 延伸臂（`tables/legacy_ext_vs_base.md`）。
- C：數學推導（〔RM〕全文、〔XM〕§1–2 摘要）。
- D：預註冊與審查紀錄索引（25e–25p、DDPO B3）。
- E：計算資源與 Slurm 紀錄〔FR §5〕〔INC〕。
- F：來源之間的不一致清單〔矩陣 §5〕。
