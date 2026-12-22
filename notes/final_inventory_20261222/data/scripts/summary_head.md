# FINAL_RESULTS_SUMMARY — 可比較模型總表與關鍵問題的證據式回答

**結論(先讀這段)**

1. **目前沒有「人聽得出比 Base 好」的證據。** 真人盲聽沒有可推論的資料：最多 1 位聽者、每對 4 題,Holm p = 1。所有正面結果都只來自自動指標。
2. **鎖定測試集上 reward 增幅最大的是 NFT c_ref = 1(B3),但它只到 reward 層：GQ FAIL(FAD +0.46 [+0.14, +0.73] 與 KL-PaSST 上界 +0.073 都超界)。** 相對 Base:M3 +0.21、CE +0.28、PQ +0.13、CLAP +0.007、KL +0.02。正式測試上唯一 GQ PASS 的是 R0 EMA u50 s42(KL-PaSST −0.008 [−0.015, −0.001]),量級可忽略。開發集上 3 個 seed 的 ΔM3 都 > 0,但 GQ 只有 1/3 是 NONINF,其餘 FAIL,原因是 FAD 上界超過 +0.5。
3. **目前的主候選是 Phase 3 延長(P3E)的合成 reward(R1 = M3 與 Audiobox 平均、R2 = 取小);證據只到「驗證集 reward 上升」,B(不劣)尚未證明。** 條件:4 prompts × 4 rollouts、LR 4e-5、c_ref 1、EMA .99。
   - 在 VAL20(s42,5070 Ti)上,raw 權重 u100 開始移動:R1 ΔM3 +0.098 [+0.041, +0.166]、ΔPQ +0.087、ΔCLAP +0.008;R2 ΔM3 +0.086、ΔCLAP +0.010。對照組 R0(只用 M3)ΔM3 +0.121,低通也最多。EMA u100 仍近 Base。
   - **點估計上 CLAP / KL / FAD 都沒有變差，但依 GQ 規則還不能證明不劣:** ΔKL 的 CI 上界 +0.16 到 +0.29(門檻 +0.05);R0 的 ΔCLAP 下界 −0.0115(門檻 −0.01);VAL20 的 FAD 只有 19 個 prompt、沒有 CI。
   - 只有單一 seed、只有驗證集。test100 依預註冊評估最終 update(u200)的 EMA(主結果)與 raw(次要);S5 gate 打開時 u100 不上 test。s43/s44 與 test100 的點估計在 12/23 00:41(台灣)全部出來(12/22 08:31 快照;樂觀 12/22 21:27、保守 12/23 09:24)。
4. **原版 DiffusionNFT 在 test100 的 CLAP、FAD、KL-PaSST 上都顯著比 Base 差，型態是 reward hacking 加上低通塌縮。**「聽起來較差」只是研究端的非盲聽觀察，沒有真人資料支持。 原版的參考項(c_ref 1e-4)最多只有 policy 梯度的約 .016 %,等同沒有約束；而 M3 會獎勵低通。test100 上，頻譜重心從 2167 Hz 降到 632 Hz。
5. **DDPO 在自動指標上接近 Base,是因為在 800 個 rollouts 內它移動得少。** ΔM3 點估計多為小正值(+0.02 到 +0.14),只有 s42 的一次重跑(R04)為 −0.177。同單位的漂移約為原版 NFT 的 1/4–1/10;KL 持續往回拉；單一 inner epoch 下 ratio clip 不起作用。「每輪梯度訊號弱」是目前最一致的解釋，但沒有直接量測;KL 強度的貢獻還沒有檢驗(XM 排程中)。
6. **ACE-Step v1 對原版 NFT 配方比 1.5 耐受**(相對自己的 Base,3/3 seed GQ PASS;開發集 D100、A 層，伴隨 centroid 下降約 30–38 % 的低通警示；正式測試待 V1C),但 **v1 微調後的絕對 FAD/CLAP 仍不如未微調的 1.5 Base**。

資料快照:Phase 2 開發集 = 叢集自動報告 `expr4_report_auto/out/20261221T165104Z`(job 2082);Phase 3 test = `research_data_20261221/phase3/tables/`;P3E 驗證 = 2026-12-21 16:5x UTC 的 `ext/P3E_CK_*`;真人 = 2026-12-21T14:00Z 的報告。

## 0. 怎麼讀這份總表

| 資料集 | 用途 | 規模 | 本文代號 |
|---|---|---|---|
| D100 開發集 | 方法比較、選設定；所有 Phase 2 臂 | 100 prompts × 1 clip、CFG 1、50 steps、10 s | 「開發」 |
| VAL(20 prompts) | Phase 3/P3E 的 checkpoint 選擇與 gate | 20 prompts(FAD 19) | 「驗證」 |
| test100 | 鎖定測試集，只在預註冊的最終評估使用 | 100 prompts、RTX 5090、同一評估器 | 「正式測試」 |
| 真人盲聽 | 偏好 | pair1 / pick1 / pick2 / web3 / offline20,都沒有凍結 | 「真人」 |

GQ(品質 gate,對同卡 Base):
- 通過條件:CLAP 95% CI 下界 ≥ −0.01、FAD 上界 ≤ +0.50、KL-PaSST 上界 ≤ +0.05,且至少一項獨立指標顯著改善。
- PASS = 全部通過；NONINF = 不劣但沒有改善；FAIL = 任一不通過。
- CI 是 prompt 配對 bootstrap,**不含訓練 seed 變異**。

**成功標準(三層，12/22 修正;完整定義與逐項改讀在 `COMPLETE_RESEARCH_REPORT.md` §0.5):**
- **reward 上升不是成功。** M3、z_AB(Audiobox CE + PQ)、早期 rm_ab 等被最佳化的分數上升，只能寫「reward 上升」,不能寫成品質或音質提升。
- **A 客觀指標改善 = GQ PASS**(不劣三界全過，且 CLAP / FAD / KL-PaSST 至少一項顯著改善)。CLAP 和 M3 共用編碼器，只靠 CLAP 的標 A(CLAP)。
- **B 品質不劣 = 三界全過(PASS 或 NONINF)。NONINF 不等於改善。**
- **C 真人偏好**:只有事先登記的盲聽分析(Holm 校正 p < .05)能支持「聽起來更好」。目前沒有任何結果到達 C。
- 獨立指標必須不和該臂的 reward 共用模型:FAD 與 KL-PaSST 對所有臂獨立;P3E R1 / R2 / R3 的 reward 含 CE 與 PQ,對它們 PQ 不是獨立證據。
- 下文 Q1 / Q2 沿用組員原題的「聽起來」,但只回答自動指標上的差異。

**不能直接比較的情況與理由：**

| 情況 | 理由 | 處理方式 |
|---|---|---|
| D100 的 Base 絕對值(5090:M3 −0.828、FAD 6.70)≠ test100 的 Base(M3 −0.880、FAD 6.34)≠ VAL20 的 Base(M3 −0.922、FAD 9.31) | prompt 集不同；FAD 是集合統計，與樣本數和 prompt 分佈有關 | 只比同一集內的差值 |
| 5090 與 5070 Ti 的臂 | 同設定在兩張卡上不是 bitwise 相同 | 只讀「對同卡 Base 的差」與 DiD。c=1 的 DiD ≈ 0(例:s42 FAD DiD +0.016 [−0.113, +0.138]) |
| 同一張卡上的單一 seed 差異 | 弱參考(塌縮區)的原版 NFT s42 同設定重跑 3 次,FAD 為 18.0 / 13.6 / 14.6;強參考區(c ≥ .3)沒有同卡重跑資料，只有跨卡重現(c=1 s42 ΔFAD +0.464 vs +0.448) | 塌縮區內差異 < 4.4 FAD 不當作方法效果；強參考區的單 seed 差異只當描述 |
| v1 與 1.5 | 模型大小、shift、文字編碼器、vocoder 都不同 | 各自只對自己的 Base;絕對值並列只做描述 |
| 早期研究線(Temporal DiffusionNFT、study10s,30 s / 10 s、MusicPrefs RM / Audiobox / M3 混用) | reward、clip 長度、prompt 集、評估器與 Expr4 都不同 | 列在 G5,不和 G1–G4 混算 |
| R0–R2 的 EMA 與 raw | 同一次訓練的兩組權重 | PHASE3 預註冊:EMA 是主結果(primary),raw 是「also reported」;P3E 沿用(test 評估最終 update 的 EMA 與 raw) |

## 1. 可比較的模型總表

