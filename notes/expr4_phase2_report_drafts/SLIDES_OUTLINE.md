> 草稿(2026-12-20 晚，數字快照 12/20 17:59)。12/21 18:00 凍結前須依最終結果更新；未經獨立審查。

# 簡報大綱：Expr4（我的 2–3 分鐘）

- 3–4 張主投影片，加 6 張 backup。
- 數字快照 2026-12-20 17:59〔RA〕，凍結（12/21 18:00）前以 `build_report.py` 重跑並替換。
- 來源代號同 `ROOT_CAUSE_EVIDENCE_MATRIX.md`。
- 圖檔路徑：
  - `F/` = 報告 pipeline 輸出的 `figures/`(遠端自動重建輸出或本機報告 pipeline)
  - `P/` = `...\final_project\deliverables_20261221\figures_presentation\`
  - `RG/` = `...\tmp\expr4_reg_math\figures\`
  - `P1/` = `...\expr4_phase2_wt\expr4\ext\results\P1a\`
  - `RES/` = `...\expr4_phase2_wt\expr4\results\`

**每張圖都要有的圖註：** config（模型、LR、c 或 β、輪數、卡）、訓練 seed 數、樣本數（D100 = 100 prompts × 1 clip；Expr4 test = 100）、CI 定義（prompt bootstrap，不含 seed 變異）、實驗狀態標籤、主要限制。

---

## 主投影片

### S1　設定與正式結果：M3 上升，品質下降

**圖：** `RES/figure2_objective.png`（Expr4 測試集長條圖），或改用 `P/mean_spectrum_D100_all_arms.png`。用後者時，圖上紅字須改為「單一訓練 seed」，見矩陣 §5-10。

**表（3 行）：**

| 對 Base（Expr4 測試集，100 首） | ΔCLAP | ΔFAD | ΔKL-PaSST |
|---|---|---|---|
| DiffusionNFT | −.114 [−.141,−.087] | +5.89 [4.07,7.18] | +.523 [.336,.712] |
| DDPO | −.018 [−.029,−.007] | −.05 [−.29,+.18] | −.016 [−.101,+.057] |

另附兩個數字：驗證 M3 −.922 → −.245（NFT）／−.928（DDPO）；測試集頻譜重心 Base 2,167 Hz → NFT 632 Hz〔FR §7〕。

**標籤：** CONFIRMED（預先指定 r200 的比較；單一訓練 seed s42）。

**圖註：** ACE-Step 1.5 Base + LoRA r8/α8、M3 reward、200 輪、NFT LR 1e-4 c=1e-4、DDPO LR 6e-4 β=.04、單 seed、Holm 校正後 NFT 三項 p < 1e-4（FAD 的 p 由常態近似得到）〔P1A §6〕。

**Take-home：** 「reward 上升，但三個獨立指標一起變差，聲音變暗。」

### S2　是 reward hacking、optimization collapse，還是運氣？

**圖（左右兩格）：**
- 左：`F/d_x05_replication.png`（M3 對低通的來源交互，68 題）；
- 右：`F/h_training_variability.png`（同設定 s42 重跑）。

**三個要點：**
1. **RM 偏差：** 4 kHz 低通、恢復 loudness 後，M3 交互 +.304 [.217,.397]，CLAP −.056 [−.081,−.031]〔INC §3〕。CONFIRMED（不相交樣本複驗），但只說明 M3 的局部性質，不推論人類偏好。
2. **Collapse：** s42 七次重跑在第 200 輪 ΔM3 介於 −.548 與 +.249，ΔFAD 全部 ≥ +6.63；s43/s44 則 ΔM3 +1.17／+1.09〔MvB〕。DESCRIPTIVE。
3. **隨機性：** 同指紋重跑 FAD 5090 為 13.6–18.0，5070 Ti 為 13.4–15.4〔RA〕。prompt CI 不代表 seed 變異。

**Take-home：** 「三者都在；但退化本身每次都出現。」

### S3　機制：正式 reference 幾乎不存在；加強能止血、沒有變好

**圖（上下或左右）：**
- `F/e_b3_gradients.png`（B3 梯度比與一步位移）；
- `F/f_q4_interaction.png`（只放 ΔFAD 一列、三個 seed；全圖放 backup）。

**要點：**
- c=1e-4：梯度比 ≤ .016%、一步位移 ≤ .28%（3 seeds、5 runs）〔INC §5〕。DESCRIPTIVE，只用 4 個 prompt。
- LR × reference 的 FAD 交互：+10.8 [8.2,13.0]、+4.4 [3.1,5.5]、+2.9 [1.8,4.0]〔Q4T〕。CONFIRMED 方向。
- 強 reference（c=1）200 輪 8 臂：0 PASS、2 NONINF〔MvB〕；600 輪 ΔFAD +.86／+.80〔MvB〕。

**Take-home：** 「LR 與 reference 是互相替代的煞車；煞車只能做到不退化，不等於變好。」

### S4　DDPO 與下一步

**圖：** 「GQ 判定總覽」小表或點陣圖：每臂一點，PASS／NONINF／FAIL 三色。資料來自 `tables/master_vs_base.md`，**待凍結後產生**。

**要點：**
- DDPO 200 輪 11 個 run 中 4 個 PASS（β=.04：2/7；β=.02：2/4）；600 輪 s43 ΔFAD +3.36、s44 +1.16〔MvB〕。DESCRIPTIVE。
- 不能直接說 β=.04 是 c 的 400 倍；網格平均等效係數為 44 倍〔RM〕。
- AR-pi s42：NONINF、ΔM3 +.032（PRELIMINARY）；s43/s44 PENDING〔MvB〕。
- **PENDING 列表：** ACE-Step v1、matched LR、DDPO B3、official-like light、人類盲聽。

**Take-home：** 「DDPO 較穩但不一致比 Base 好；問題不在 NFT 公式，而在 reward 偏差加上太弱的錨。」

---

## Backup 投影片（6 張）

| # | 標題 | 圖／表 | Take-home | 標籤 |
|---|---|---|---|---|
| B1 | 全部臂的 GQ 判定 | `tables/master_vs_base.md` 濃縮成一頁（待凍結後產生）；FAIL 40、NONINF 7、PASS 4〔RA〕 | 「通過的只有 DDPO 四臂；NFT 最好只到 NONINF。」 | DESCRIPTIVE |
| B2 | DDPO KL ↔ NFT MSE 精確換算 | `RG/regmath_equiv_coefficient.png` | 「β·w_k 跨 3,798 倍；網格平均 4.428e-3 ≈ 44×c，不是 400×。係數比 ≠ 梯度比 ≠ 更新比。」〔RM〕 | CONFIRMED（代數 + CPU）；真模型 bf16 PENDING |
| B3 | Rubric／官方 對齊稽核與 Rubric-like 結果 | 〔AUD §4〕表的 8 行精簡版 + `tables/settings_arms.md`；Rubric-like ΔFAD +13.5、ΔM3 −3.36〔MvB〕 | 「NFT 公式一致，差在設定；我們的近似臂連 reward 都崩，不是 exact replication。」 | DESCRIPTIVE（單 seed） |
| B4 | 學習曲線與變化點 | `F/a_learning_curves.png` + `P1/fig2_val_spectral.png` | 「頻譜重心第 100 輪起下降，早於 M3 峰值（第 150 輪）；drift 約第 156 輪加速。」〔P1A〕 | DESCRIPTIVE（事後變化點分析） |

> 〔12/20 數值稽核註記：此處 drift 是逐輪、單一 prompt 的 on-policy `reference_deviation`;固定 Base bank 上第 200 輪 s42/s43/s44 的 velocity MSE 只差 1.35–2.4 倍，見 `ext/docs/NUMERICAL_AUDIT_2026-12-20.md` A3。〕
| B5 | Reward audit：X05 劑量、X06 Best-of-N | `F/d_x05_probe.png`、`F/d_x06_bon.png` | 「依 M3 選 best-of-32：NFT M3 1.34，CLAP .169 < Base .235。」〔RA〕 | DESCRIPTIVE |
| B6 | 跨卡、重跑變異與自適應 reference | `F/g_cross_gpu.png`、`F/b_ar_controller.png` | 「同 checkpoint 跨卡 DiD ≈ 0；訓練重跑差可達 4.4 FAD；AR 控制器振盪（c 最大／最小 329）。」〔XG〕〔RA〕 | DESCRIPTIVE／PRELIMINARY |

備選：`F/c_spectrum_diff.png`、`P/case_*_spectrogram_waveform.png`（展示案例，非統計樣本）、`P1/fig5_ddpo_barely_moves.png`、`tables/legacy_ext_vs_base.md`（timestep、G、估計量、old decay 消融）。

---

## 凍結前替換規則

| 項目 | 結果 A → 講法 | 結果 B → 講法 |
|---|---|---|
| AR s43/s44（25n） | s43、s44 都 GQ PASS，且三 seed M3 平均 > 固定 c=1 → S4 改為「自適應 reference 在 2/3 seed 改善 NFT」 | 其他情況 → 「自適應 reference 能把品質留在 Base，但沒有額外好處」（否定或描述性） |
| ACE-Step v1 | v1 正式 NFT 也劣化，強 reference 拉回 → 「劣化與版本無關」 | v1 正式 NFT 的 FAD 上界 ≤ +.50 → 「劣化與 1.5 有關」（單 seed，DESCRIPTIVE） |
| matched LR（25o） | NFT 6e-4 比 1686 的 FAD 高 > 4.4 → 「同名目 LR 下 NFT 更不穩」 | DDPO 1e-4／4e-5 的 M3 與 Base 無差 → 「DDPO 的穩定可能來自更新不足」 |
| DDPO B3 | SUPPORTED → B2 加一句「DDPO 的 KL 在一步更新中是主動、回復性的（描述性）」 | NOT SUPPORTED → 「DDPO 的穩定另有原因（低 SNR、位移小）」 |
| official-like light | 崩潰 → 「LR 3e-4 + pooled 在 1 prompt/update 下過激」 | 接近 Base → 先對照 T17（100 次更新，ΔFAD +1.91）排除更新次數差 |
| 盲聽 | 由盲聽對話提供正式統計後才放 | 未取得 → 所有投影片寫 PENDING |
