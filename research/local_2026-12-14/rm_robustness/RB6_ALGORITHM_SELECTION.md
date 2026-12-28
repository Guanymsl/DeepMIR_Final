# RB6:根據公平 baseline、獨立品質與真實梯度，重新選擇新演算法(2026-12-14;P1 第 9 項)

**結論:**
- **首選:「偏差感知的獎勵聚合 + 時間 credit」(暫名 BA-TNFT)。**
  - 在 credit 計算前，用 minimax 聚合權重處理 RM 不可信的視窗，目前證據都指向最後 6 秒;之後再接 A6 的 temporal credit。
  - 最簡版本是 R0-body:尾段每秒獎勵換成主體平均，尾段 local credit 代數上恰為 0。
- **次選:「RM 飽和停止規則」。** 只用主體獎勵的群組梯度做 sign-flip 檢定，偵測不到時就停止最佳化這個 RM。
- **不再推進:**
  - 從梯度 SNR 自適應估計 λ;
  - pooled std / shrinkage / Huber;
  - 增加 seed 或合成實驗的數量。
- 證據顯示，目前的瓶頸是 **RM 在尾段的偏差**,不是 credit 估計的變異。

## 1. 證據(標示 REAL / SYNTHETIC / THEORY)
| # | 證據 | 來源 | 含意 |
|---|---|---|---|
| 1 | A6@2560 對 A3(2 個訓練 seed):<br>- 平均 RM 無差異;<br>- 最差一秒 +1.26 至 +1.39(CI > 0);<br>- 88–93% 的 clip 取消結尾淡出;<br>- Audiobox PQ −0.38 / −0.42;<br>- CLAP 對近 base 模型 −0.039 [−0.071, −0.007] | REAL;RM_ROBUSTNESS §0.1、fairness_panel/DEV_PANEL_ATLAS | A6 多出的 RM 分數集中在尾段，獨立品質下降 |
| 2 | LR 4e-5、640 個樣本：A6 − A3 的 PQ −0.33 [−0.51, −0.17],尾段靜音已經歸零 | REAL;探索性 LR screen | 這個失敗模式很早就出現，高 LR 下更快 |
| 3 | D1-ext(A3@2560,38 組):<br>- A3 的 RM 梯度平均偵測不到(p = 0.19),A6 的偵測得到(p = 0.003);<br>- R0-body 讓兩者都偵測不到 | REAL;確認性 + 探索性 | 在已訓練的模型上，這個 RM 剩下能推的只有尾段 |
| 4 | 反事實稽核：讓 PQ 降 0.09–1.06 的編輯，使尾段 RM 上升 +0.86 至 +1.43;主體只上升 +0.01 至 +0.05 | REAL;RM_ROBUSTNESS §3 校準 | 尾段的 β/M 約 ≥ 1 |
| 5 | RB3 / RB3-V:<br>- β/M ≥ 1.5 時，尾段權重是 0,對真實相關結構穩健;<br>- 0.7–1 時權重部分保留 | THEORY + REAL 的 V | 聚合層有 minimax 依據 |
| 6 | E4:真實品質不局部、只有 RM 尾段有偏差時,A6 並不比 A3 差(兩者同樣利用偏差) | SYNTHETIC;預先登錄，被否證 | 光是局部性不匹配不足以傷害 A6;問題出在偏差本身 → 要修聚合層 |
| 7 | RB4′-SNR 引理:SNR 調參是反穩健的。交叉擬合 λ̂ 的 snr 0.019,低於固定 λ ≥ 0.5 | THEORY + REAL(探索) | credit 側的自適應目前沒有前景 |
| 8 | pooled std / shrink / Huber 的 snr:0.0059 / 0.0047 / 0.0051,A3 是 0.0051,全都偵測不到。Phase IV 的 MC 同樣沒有增益 | REAL(D1-ext)+ SYNTHETIC | 變異不是瓶頸 |
| 9 | A1(DDPO)2560 − A3 的 R:−0.065 [−0.130, −0.002];A1 − A6 的 CLAP:+0.043 | REAL;描述性 | DDPO 沒有在 RM 上勝出，CLAP 傷害較小 |
| 10 | D1-ext(A6@2560,同 seed、同 prompt,預先登記):局部 / 尾段訊號已用完(L 的 p = 0.34,尾段能量占比 0.174);主體訊號還在(A3 snr 0.079,p < 1e−4,R0-body 下不變) | REAL;確認性(2026-12-14 加入) | 與第 3 項鏡像：每個方法先用完自己的 credit 最看得到的成分。與「有價值的訊號主要在主體」一致但未證明(D1 量的是整個 RM);由 factorial 檢驗 |
| 11 | 2560 benchmark:A6 的跨 prompt 多樣性 −30%(三個 10 秒視窗都顯著),A3 與 placebo 不變;A3 的 PQ 上升,A6 下降 | REAL;2 seed(2026-12-14 加入) | A6 輸出收斂(至少部分是 prompt 內);RB8 v1.1:這不能辨識偏差，但首選方法要同時檢查多樣性(factorial H5) |

## 2. 候選比較
| 候選 | 能改善音樂品質嗎 | 原創性 | 可證明的性質 | 算力 |
|---|---|---|---|---|
| **BA-TNFT(R0-body / minimax 聚合 × A6)** | 預期移除尾段利用(#1–4);主體的 temporal credit 保留 | 偏差感知聚合與時間 credit 的結合。novelty audit 未完成，不宣稱首創 | - 簡化模型下為 minimax 最優(RB3-V);<br>- 尾段 local credit 恰為 0、clip 平均等於主體平均(有單元測試) | factorial R0-body × {A1, A3, A6},1280 樣本：約 480 GPU-min,確認種子另 300 → 超出剩餘預算 |
| **RM 飽和停止規則** | 避免在 RM 只剩偏差方向時繼續最佳化 | 用群組梯度 sign-flip 檢定當停止準則 | 在對稱假設下，sign-flip 檢定的型一錯誤率是精確的 | 離線：現有 D1 只有 init(n = 6)與 A3@2560 兩個點。需要中間 checkpoint 的 D1(每點約 30 診斷 min) |
| 從梯度自適應 λ | 不明 | 中 | 有(RB4′),但證明的是反穩健 | 不建議 |
| pooled std / shrink / Huber | 沒有增益(#8) | 低 | 有(Phase IV) | 不建議 |
| 更多 seed / 更多合成 | 只會縮小 CI,不回答偏差問題 | — | — | 不建議 |

## 3. BA-TNFT 的預先預測(在 factorial 中檢驗;只用 development prompt)
1. **R0-body × A6 對 R0 × A6:**
   - 取消淡出比例明顯下降(主要指標);
   - Audiobox PQ 不低於 A0 − 0.1(§7 的限制);
   - 訓練 RM 的尾段分數下降，主體分數不下降。
2. **R0-body × A6 對 R0-body × A3:** 主體指標(主體 RM、MuQ、CLAP)不劣於 A3。若 A6 的主體 credit 真的有效率優勢，應在主體指標上看到。
3. **飽和:** 依 D1-ext,從 A3@2560 附近開始 R0-body 訓練，RM 梯度偵測不到。所以 BA-TNFT 應從 base 或早期 checkpoint 開始;到飽和時停止。
4. **否證條件:** 若 R0-body × A6 仍取消淡出，或 PQ 一樣下降，表示傷害不只來自尾段獎勵，需要重新檢查 RM 的主體偏差。

## 4. 需要使用者決定的事(額外預算)
- fairness 預算放入 long pair 之後只剩 115 min,BA-TNFT factorial(約 480 min)需要新的核准。
- D1b(獨立評估器的尾段耦合，是估 β/M 唯一的真實模型測試)需要把診斷上限從 150 提高到 195。
- 組員的新 RM 交付後，同一個 factorial 加上 R1 的三格(約 225 min)。

## 5. 最接近的文獻(2026-12-14 搜尋;只讀了摘要或搜尋摘要，沒有逐篇細讀，引用前需核對)
- **保守的 RM ensemble:**
  - Coste et al.(ICLR 2024,arXiv 2310.02743):worst-case 與 uncertainty-weighted 聚合，聚合的是**多個 RM**。
  - Eisenstein et al.(arXiv 2312.09244):ensemble 成員的錯誤模式相似時，無法消除 reward hacking。
  - 我們的聚合軸是**同一個 RM 在不同時間視窗上的分數**,權重來自偏差預算與雜訊共變異(RB3 / RB3-V)。兩者可以結合：組員的新 RM 到了之後,R0 / R1 可視為 ensemble 的成員。
  - Eisenstein 的觀察與 RB3-V 的相關性結論同方向：共同的錯誤無法靠平均消除。
- **分段獎勵 / 稠密 credit(文字 RLHF):**
  - Segment-level reward(arXiv 2501.02790);adaptive segment-level reward(arXiv 2411.00809);SCAR,用 Shapley 值分配 credit(arXiv 2505.20417)。
  - 它們學的是分段獎勵或分配方式，沒有處理「某些分段的獎勵有系統性偏差」的 minimax 問題。
- **擴散模型 RL 的時間 credit:**
  - TempFlow-GRPO(arXiv 2508.04324);ReCAST(arXiv 2609.13425);step-level reward(arXiv 2505.19196)。
  - 注意：這些的「時間」是**去噪步驟**,我們的是**音訊時間(秒)**,兩者是不同的軸。
- **擴散模型的 reward hacking:** GARDO(arXiv 2512.24138),處理方式偏向正則化與探索，不是聚合。
- **文字到音樂的 RL:** DRAGON(arXiv 2504.15217),用多種 instance / distribution 獎勵微調音樂擴散模型;沒有音訊時間上的 credit 或偏差感知聚合。
- **初步判斷:**
  - 沒有找到同時處理「音訊時間視窗 × RM 偏差預算 × temporal credit」的工作。
  - 統計核心(bias-aware 線性估計)並不新(Donoho 1994;Armstrong & Kolesár)。
  - 可主張的是：把它用在 RL 獎勵聚合上，附可反證的真實資料預測(D1-ext、factorial)。
  - novelty audit 需要逐篇讀原文後才能定案。
