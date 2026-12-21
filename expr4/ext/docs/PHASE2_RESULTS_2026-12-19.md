# Expr4 Phase 2　12 月 18–19 日研究成果

本紀錄使用已凍結的 D100 開發集。所有生成音訊維持相同評估口徑，CFG 1、50 步，每個 prompt 一首。以下區間以 prompt 為單位，訓練結果各來自單一 seed。

## DDPO 配對驗證

| 與 R04 配對的組別 | ΔCLAP [95% CI] | ΔFAD [95% CI] | ΔKL-PaSST [95% CI] | ΔM3 [95% CI] |
| --- | --- | --- | --- | --- |
| LR 3e-4，β=.04 | +.01330 [.00115,.02603] | +.31884 [−.13092,.74341] | +.06950 [−.00783,.15411] | +.19051 [.09591,.29477] |
| LR 6e-4，β=.02 | +.03386 [.02197,.04683] | +.36349 [−.07284,.77668] | +.01680 [−.05287,.08709] | +.31779 [.21901,.42720] |

`β=.02` 相對未微調 Base 的點估計為 CLAP +.01518、FAD −.09757、KL-PaSST −.02957、M3 +.14052。相對 R04 的 FAD、KL-PaSST 區間仍涵蓋原品質劣化界限。保留這組作為待驗證的 tuned baseline，使用另兩個事先指定的訓練 seeds 做公平配對。CLAP 和其他逐音檔指標重抽 4,000 次，FAD 每次重算整批統計，共 1,000 次。

T44 在 DDPO round 181 因 replay log-prob gap `0.07109 > 0.05` 中止。這筆保留為防護觸發案例，未產出正式 EVD 分數。

## Reward audit 與梯度結果

- X05 的 4 kHz 低通對生成 Base 與真實參考的 M3 有相反變化。來源交互為 +.2598，描述性 prompt bootstrap 95% CI `[+.1846,+.3354]`。正在以 gain-only、RMS restoration、mono K-weighted loudness restoration 及 FFT null 條件，檢查效應對音量與前處理的敏感度。
- X06 的 50 個 prompt 裡，NFT 有 637/1,600 個候選位於兩臂的 M3 共同區間，Base 是 1,598/1,600。M3 配對容差 .05、.10、.25、.50 對應 362、477、577、670 對，約 22.6–41.9% 的每臂覆蓋。NFT 的配對 CLAP 差在 −.109 至 −.103，四個區間均低於零。這是選樣後在共同 reward 支持內的比較。
- 由 X08 晚期 NFT exact Gram 重算，128 個梯度群組來自 32 個 prompts。正式 `c_ref=1e-4` 時，reference/policy 加權梯度範數比中位值約 `0.000418`（0.042%），cosine 約 `−0.809`。固定向量改權重只能作為局部梯度診斷。B3 另從原 checkpoint 載入真正的 old adapter 和 AdamW moments，逐步重放驗證，僅使用四個診斷 prompts。
- B3 首次在原 checkpoint 的程式版本檢查中止，沒有產生梯度。後續以三份與 R03 訓練簽章逐檔相符的舊程式重試，保留其餘來源驗證與原設計。

## NFT 2×2 與跨機評估

預註冊比較 LR `{4e-5, 1e-4}` 與 reference `{1e-4, 1}`。`c=1` 是既有高 LR 候選中唯一通過 Base 篩選的點，結果只支援把它用於這個 factorial comparison。主要比較沿用 R03/X09、T06、T09 並補低 LR／強 reference。原始 Formal NFT 和同 seed R03 的落差會列入 baseline sensitivity，也會核對訓練指紋及 runtime 批次。

RTX 4050 使用相同 checkpoint、32 段固定 WAV 和 Torch/Torchaudio 2.8 後，CLAP 最大分差仍為 `.004744`，高於預定 `.001`。正式評估維持 5090，未調整驗收門檻。

- [研究預註冊](PHASE2_AMENDMENT.md)
- [2×2 候選決策](PHASE2_Q4_SELECTION.md)
- [離線配對分析](../phase2_paired_results.py)
