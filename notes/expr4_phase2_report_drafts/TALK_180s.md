> 草稿(2026-12-20 晚，數字快照 12/20 17:59)。12/21 18:00 凍結前須依最終結果更新；未經獨立審查。

# 180 秒口頭稿（Expr4）

對應 `SLIDES_OUTLINE.md` 的 S1–S4；問答時可跳到 backup B1–B6。【】內為凍結後依結果替換的句子。數字快照 2026-12-20 17:59，來源見文末。

---

**[0:00–0:35｜S1　設定與正式結果]**

我負責 Expr4。我們在 ACE-Step 1.5 Base 加 LoRA 上，用團隊的 M3 reward model 做偏好微調，比較兩個演算法：DiffusionNFT 和 DDPO。正式實驗事先固定看第 200 輪、單一 seed，在 100 首測試曲上評估。NFT 把驗證集 M3 從負 0.92 拉到負 0.25，看起來成功；但 CLAP、FAD、KL-PaSST 三項獨立指標全部顯著變差，FAD 多了 5.9，頻譜重心從兩千多赫茲掉到 632，聲音明顯變暗。DDPO 的 M3 幾乎沒動，只有 CLAP 小幅下降。

**[0:35–1:20｜S2　hacking、collapse 還是運氣]**

這是 reward hacking 嗎？我們分三件事。

第一，M3 本身有可利用的偏差。生成音訊做 4 kHz 低通、補回響度，M3 反而加分，在 68 首新 prompt 上複現，CLAP 方向相反。依 M3 從 32 首中挑最好的一首，NFT 的 M3 能到 1.34，CLAP 卻仍低於 Base。

第二，最佳化會越界。同一設定重跑七次，品質每次都壞，但第 200 輪的 M3 有時比 Base 還低，這比較像崩潰，而不只是騙分。

第三，重跑變異很大，FAD 從 13.6 到 18，所以 prompt 的信賴區間不能當成 seed 的不確定性；單一 seed 差距小於 4.4 FAD 的，我們不解讀。

**[1:20–2:15｜S3　機制：reference 與學習率]**

第二個問題是為什麼會壞。我們載入真實 checkpoint 和 AdamW 狀態做梯度分解：正式的 reference 係數 1e-4，在三個 seed 上只佔梯度的萬分之 1.6 以下，一步更新只改變 0.28%，等於不存在。

順帶一提，DDPO 的 β 0.04 不能直接說是 NFT 的 400 倍。我們推導出 DDPO 的 KL 精確等於隨 timestep 變化的加權 MSE，平均起來約 44 倍，而且係數比不等於梯度比。

把 reference 加到 1，或把學習率從 1e-4 降到 4e-5，品質都會回到 Base 附近。三個 seed 上的 2×2 都顯示兩者是互相替代的煞車。但要強調：回到 Base 不等於變好。強 reference 的八個臂沒有一個通過我們事先定的品質門檻；訓練拉到 600 輪，FAD 又開始變差。

**[2:15–3:00｜S4　DDPO、新方法與待完成]**

DDPO 比較穩，但不一致比 Base 好：200 輪的 11 個 run 只有 4 個通過門檻，訓練到 600 輪也會退化。我們也試了隨 drift 調整的自適應 reference：第一個 seed 能把品質留在 Base，但 M3 幾乎沒有提升。【s43、s44 結果：見下方替換句】

結論是：問題不在 NFT 公式——我們跟官方程式逐行一致——而在 reward 偏差，加上太弱的錨和太大的累積更新。【ACE-Step v1 對照、matched learning rate、DDPO 梯度分解和人類盲聽還在進行，凍結前更新。】謝謝。

---

## 凍結前替換句

**S4 自適應 reference（25n 預先寫定判定）：**
- **判定 1 成立**（s43、s44 都對同卡 Base GQ PASS，且三 seed M3 平均高於固定 c=1）：「在三個 seed 中有兩個通過品質門檻，M3 也高於固定係數。這是目前唯一的正面方法證據，仍需長程驗證。」
- **判定 2 成立**（三 seed 都非劣，M3 平均比 c=1 高 ≥ .10）：「三個 seed 都不退化、M3 較高，但沒有獨立品質提升，不能稱為品質改善。」
- **都不成立：**「自適應 reference 能把品質留在 Base，但沒有額外好處。」
- **未完成：**「多 seed 結果待凍結後更新。」
- 依 s42 已知值換算：判定 1 需要 s43 + s44 對 c=1 的 ΔM3 合計 > +.165；判定 2 需要 ≥ +.465。

**S4 待完成清單（擇實際狀態）：**
- **v1 正式 NFT 也劣化、強 reference 拉回：**「換成 ACE-Step v1 也一樣，劣化不是 1.5 特有。」（單 seed，DESCRIPTIVE）
- **v1 正式 NFT 的 FAD 上界 ≤ +.50：**「v1 上這組設定沒有劣化，可能與 1.5 有關，需多 seed。」
- **matched LR，NFT 6e-4 比 1686 的 FAD 高 > 4.4：**「在 DDPO 的學習率下 NFT 崩得更嚴重。」
- **matched LR，DDPO 1e-4／4e-5 的 M3 與 Base 無差：**「DDPO 的穩定可能部分來自更新不足。」
- **DDPO B3 SUPPORTED：**「DDPO 的 KL 在一步更新中是主動、回復性的（描述性）。」
- **DDPO B3 NOT SUPPORTED：**「DDPO 穩定另有原因。」
- **盲聽：** 未取得正式統計前，只說「待收」。

## 數字來源

| 口頭數字 | 精確值 | 來源 |
|---|---|---|
| M3 −0.92 → −0.25 | 驗證集 −.922 → −.245 | `final_report.md` §7 |
| FAD +5.9、三項顯著變差 | ΔFAD +5.89 [4.07,7.18]；ΔCLAP −.114 [−.141,−.087]；ΔKL +.523 [.336,.712] | `final_report.md` §7 |
| 重心兩千多 → 632 Hz | 測試集 2,167 → 632 Hz | `final_report.md` §7 |
| DDPO CLAP 小幅下降 | −.018 [−.029,−.007] | `final_report.md` §7 |
| 低通加分、68 首複現、CLAP 相反 | M3 +.304 [.217,.397]；CLAP −.056 [−.081,−.031] | `PHASE2_INCREMENT_2026-12-20.md` §3 |
| 32 選 1：NFT M3 1.34，CLAP 低於 Base | N=32：NFT M3 1.340、CLAP .169；Base CLAP .235 | `REPORT_ASSETS.md`（X06） |
| 重跑七次、M3 有時低於 Base | s42 七個 run ΔM3 −.548 到 +.249；ΔFAD ≥ +6.63 | `tables/master_vs_base.md` |
| FAD 13.6 到 18；4.4 | 5090 同指紋 13.6／14.6／18.0；全距約 4.4 | `REPORT_ASSETS.md`；`PHASE2_W25O_PREREG.md` |
| 萬分之 1.6；0.28% | 梯度比 ≤ .016%；一步位移 ≤ .28%（3 seeds，5 runs） | `PHASE2_INCREMENT_2026-12-20.md` §5 |
| 400 倍 vs 約 44 倍 | βw_k 網格平均 4.428e-3 = 44.3 × 1e-4 | `DDPO_NFT_REGULARIZATION_MATH.md` §0、§5.2 |
| 2×2 互相替代 | FAD 交互 +10.8／+4.4／+2.9，CI 不含 0 | `tables/q4_factorial.md` |
| 八個臂沒有一個通過 | c=1 200 輪：0 PASS、2 NONINF | `tables/master_vs_base.md` |
| 600 輪又變差 | c=1 600 輪 ΔFAD +.861／+.799（200 輪 +.464／+.448） | `tables/master_vs_base.md` |
| 11 個 run 4 個通過；DDPO 600 輪退化 | PASS 4/11；600 輪 ΔFAD +3.364／+1.164 | `tables/master_vs_base.md` |
| 自適應 reference 留在 Base | AR-pi s42：NONINF，ΔM3 +.032 [.014,.050] | `tables/master_vs_base.md` |
| 逐行一致 | 與 NVlabs `cbb14f84` 一致 | `NFT_OFFICIAL_RUBRIC_AUDIT.md` 結論 1 |

**用語提醒：**
- 「顯著」只指 prompt 層 CI、單一訓練 seed。
- 「通過門檻」指 GQ（含至少一項獨立改善）；「非劣」不等於「改善」。
- Rubric 相關只說「近似」，不說「重現」。
- 不提任何人類評分。
