# Executive Summary:固定 ACE-Step 下的 Temporal Credit Diffusion RL(2026-12-10 → 12-15)

> 狀態：interim 版(2026-12-15 下午)。今晚的時間信任域配對(PD3A6 / M23A6)、seed 46 公平 DDPO 與 MQAScore 結果出來後，會增量更新同一份文件。所有數字都來自真實 GPU 訓練與評估(REAL),除非明確標為 TOY。

## 1. 我們在研究什麼

**問題。**Text-to-music 擴散模型生成 30 秒音樂。我們用一個凍結的 reward model(RM)替音樂打分，再用強化學習(diffusion RL)微調生成器，讓它更符合 RM 代表的偏好。RM 除了整首一個分數，也能給**逐秒 reward** $r_1,\dots,r_{30}$。

**研究問題。**
- 逐秒 reward 能不能做 **temporal credit assignment**,也就是只獎勵 / 懲罰「好的那幾秒」?
- 這樣能不能比只用整首分數的標準 diffusion RL,更有效率地提升音樂品質?

**為什麼音樂需要 temporal credit。**
- 一首 30 秒的音樂裡，好壞常常集中在某些段落：前奏、轉折、結尾。
- 只用整首平均分數，等於對整段 latent 給同一個訊號，好段落和壞段落互相抵消。
- 文字 RL 有 token-level credit。音樂上已有 MORPH(2026 預印本)做樂段層級 credit(counterfactual 分支，非 NFT),TTS 上有 LoCA 的 frame 層級 credit;我們的差異在逐秒 RM 分數、NFT 損失與雙向置中(見 LITERATURE.md)。

**為什麼用 diffusion RL。**
- ACE-Step 是擴散 / flow-matching 模型，reward 不可微分(RM 在生成後才評分)。
- 所以用 policy-gradient 類方法 DDPO,或用 DiffusionNFT(把 reward 轉成正負樣本的 flow-matching 目標)。
- 兩者都只更新 LoRA。

**為什麼是 ACE-Step。**它是開源、可用 LoRA 微調的 text-to-music 擴散模型。課程專題的生成器與 RM 管線都建立在它上面。

**我們刻意不做的事。**
- ACE-Step 本體與推論流程(sampler、步數、CFG)全程固定。
- 不加 CFG 調整、attention bias、prompt conditioning 或其他推論期改良。
- 研究核心是 **RL 演算法:reward → credit → 更新 → 約束**,不是把 base 模型調得更好。
- 和一般「讓音樂模型變好」的工作不同：我們比較的是同一個 base、同一個 RM、同一個樣本預算下，不同 RL 演算法的效果與副作用。

## 2. 研究架構

![研究架構](fig/architecture.png)

Prompt → ACE-Step(固定 base + LoRA)→ 生成音樂 → 凍結 RM → 逐秒 reward → credit assignment → diffusion RL 更新(DDPO / NFT,含參考偏離約束)→ 回到 LoRA。

另有一條與訓練 reward 分開的評估線:Audiobox(品質)、MuQ-MuLan 與兩種 CLAP(文字對齊)、MQAScore(文字對齊的問答式指標，不是音質指標)、FAD、多樣性、淡出。

各代方法修改的位置:
- reward → credit 之間:R0-body;
- credit:A2 / A6 / A6_perm / A7 / A8;
- 更新規則:A1 DDPO vs A3 NFT;
- 約束 / 步長:PDA6、DMA6、PD3A6、M23A6。

## 3. 方法演進(細節見 METHOD_EVOLUTION.md 與 METHODS.md)

| 代 | 方法 | 為什麼出現 | 結果 |
|---|---|---|---|
| A0 | ACE-Step base(無 RL) | 參考點 | — |
| A1 | DDPO(clip reward) | 標準 diffusion RL baseline | 公平調參後是最強對照(CE +0.40,過 Holm);PQ 優勢不穩 |
| A2 | Temporal DDPO | 把逐秒 credit 放進 DDPO | 見 METHOD_EVOLUTION |
| A3 | DiffusionNFT(clip reward) | 更穩定的 diffusion RL | 主要對照組 |
| A4 / A5 | NFT 的 credit 變體 | 見 METHOD_EVOLUTION | A5 長訓練崩潰(見 timeline) |
| A6 | Double-centred temporal NFT | 時間 credit 主方法 | RM 上升，但 4 個 seed 都傷獨立品質 |
| A6_perm | 打亂時間的 A6 | 檢驗「時間資訊」本身是否有用 | 見 METHOD_EVOLUTION |
| A7 / A8 | 投影 / 其他 credit | 修 A6 的問題 | A7 長訓練崩潰(見 timeline) |
| R0-body | 尾段 6 秒 reward 換成主體平均 | RM 的尾段偏差 | **修好 A6**(交互作用 +0.52) |
| PDA6 | A6 + 全域 dual 約束(控制器 v2) | 把偏離壓到 A3 水準 | 控制器過衝 → Adam 凍結，匹配失敗 |
| DMA6 | A6 + 降 lr | 同上，用最簡單的方法 | 救回 83% 的 PQ 損失;判讀「不確定」 |
| PD3A6 / M23A6 | 時間信任域(p = 1 vs p = 2,控制器 v3) | 偏離集中在尾段，改成逐秒約束 | **執行中**(今晚) |

## 4. 最重要的發現

1. **時間 credit(A6)單獨使用會傷音樂品質，且穩定重現。**
   - 4 個訓練 seed 統合:A6 − A3 的 Audiobox PQ $-0.27$ [$-0.43,-0.10$]、CU $-0.54$、MuQ 文字對齊 $-0.076$。
   - A12 用純 Python、不同 RNG 獨立重算，結果一致。
   - 88% 的曲子取消結尾淡出;分窗評分顯示損傷遍及全曲。
2. **RM 對結尾淡出的懲罰被放大了。**
   - base 模型的自然淡出，被 RM 罰 5.4 個主體標準差。
   - 獨立品質模型 Audiobox 的 PQ 完全不罰(+0.16,CI 含 0),CE 罰 2.3、CU 罰 0.5。
   - 所以 RM 的尾段懲罰是「放大」,不是「全錯」。
   - 換個 reward 聚合方式就看得出來(A12 獨立分析，探索性):用整首平均的 RM 判斷 A6 vs A3,4 個 seed 中只有 1 個和 Audiobox PQ 同方向;只用主體 24 秒則 4/4 同方向。最後 6 秒占了每秒臂間變異的 63%。
3. **A6 的策略偏離集中在尾段。**
   - 在 128 個共同固定狀態上,A6 的速度場偏離是 A3 的 9.7 倍 [8.7, 10.9]。
   - 多出來的偏離有 78% 在最後 5 秒。
   - 時間 credit 把 RM 的尾段偏差變成一個很強、很集中的更新方向。
4. **R0-body(訓練時把尾段 reward 換成主體平均)修好了 A6。**
   - 四格 factorial 的交互作用 $I_{PQ}=+0.52$ [$+0.30,+0.75$];把 seed 間變異加進去仍是 [$+0.21,+0.84$]。
   - 對 A3 幾乎無效(+0.04),對 A6 是 +0.56:修正只作用在時間 credit 上。
   - R0A6 的 RM 增益最大(相對 A0 +0.41),且增益移回主體。
   - 正式驗收還需要 seed 42(等 RTX 5090)。
5. **更新量也是原因之一。**
   - 把 A6 的偏離用降 lr 壓到 A3 水準(DMA6),PQ 損失救回 83%。
   - 剩下的 $-0.08$ 依預先登記判為「不確定」。
6. **全域約束本身會造成新問題。**
   - 控制器 v2 的懲罰係數過衝(15 → 138),灌大 AdamW 二階動差，策略凍結。
   - 精確解顯示要約 1010 次更新才能恢復到步長的一半，遠超訓練長度。
   - 這促成了控制器 v3 與時間信任域。
7. **公平調參的 DDPO 是強 baseline,但它的 PQ 優勢不穩。**
   - seed 42 上 DDPO(lr $3\times10^{-4}$)相對 A0 的 CE $+0.40$ 撐過 Holm。
   - PQ $+0.18$ 撐不過 Holm,加入 seed 變異後 CI 含 0。
8. **A6 的結尾在訊號上像「被截斷」,而不是另一種收尾方式。**
   - 4 個 seed 的 A6 最後 1 秒只比主體低約 2–4.5 dB(依定義為 1.8–4.5 或 2.0–4.5),其他主要臂(含 R0A6)都淡到 −38~−44 dB。例外：seed 42 的 A6 低 lr 變體(lr 4e-5,640 首)也只低 0.9 dB。
   - A6 最後 5 秒的 onset 密度與頻譜平坦度和主體幾乎相同(實驗室 CPU 分析;只有訊號指標，尚未做聆聽驗證)。
9. **兩個 CLAP 指標的分歧完全來自 checkpoint,和前處理無關。**
   - 2×2 分解:checkpoint 主效應 −0.030 [−0.054, −0.007],前處理主效應 0.0000。
   - 分歧集中在含結尾的 [20, 30) 秒窗(兩個 checkpoint 連符號都相反)。所以 CLAP 結論要指明 checkpoint,不可混用。
10. **目前最佳方法：尚無定論。**
   - R0A6(seed 46)和公平 DDPO(seed 42)都優於 A0 的某些指標，但還沒在同一面板比較。
   - seed 46 DDPO 今晚完成後，依預先登記規則判讀。

## 5. 主表(seed 46 家族;24 個 development prompt;同生成種子;全部在 RTX 5070 Ti;REAL)

完整表與其他家族見 BENCHMARK.md。不同 seed 家族的絕對數值不可互相排名。

| 臂 | PQ | CE | CU | MuQ | CLAP(sidecar) | RM | 取消淡出 | 多樣性 | MQAScore |
|---|---|---|---|---|---|---|---|---|---|
| A0 | 7.60 | 6.97 | 7.64 | 0.197 | 0.465 | −0.238 | 0.00 | 0.461 | Pending |
| A3 | 7.61 | 7.12 | 7.71 | 0.204 | 0.456 | +0.084 | 0.00 | 0.440 | Pending |
| A6 | 7.13 | 6.23 | 6.85 | 0.093 | 0.417 | −0.030 | 0.875 | 0.325 | Pending |
| R0A3 | 7.65 | 6.98 | 7.68 | 0.205 | 0.465 | −0.109 | 0.00 | 0.467 | Pending |
| R0A6 | 7.70 | 7.06 | 7.77 | 0.189 | 0.446 | +0.174 | 0.00 | 0.448 | Pending |
| PDA6 | 7.60 | 7.06 | 7.68 | 0.188 | 0.467 | −0.114 | 0.00 | 0.453 | Pending |
| DMA6 | 7.53 | 7.09 | 7.64 | 0.180 | 0.460 | +0.029 | 0.125 | 0.454 | Pending |
| A1 DDPO s46 | Pending(今晚) | | | | | | | | |
| PD3A6 / M23A6 | Pending(今晚) | | | | | | | | |

## 6. 今天下午的中途觀察(時間信任域配對;探索性，非驗收)
只讀訓練 log,未生成，不占 GPU。詳見 `research/local_2026-12-14/rm_robustness/ttr/TTR_INTERIM_LOGS_1430.md`。

| 最近 20 次更新(約第 360–380 次) | PD3A6(p = 1) | M23A6(p = 2,M2) |
|---|---|---|
| 全域偏離 / ε | 1.15 | 1.16 |
| 尾段 5 秒偏離占比(均勻 = 0.167) | 0.711 | 0.651 |
| 控制器係數 c | 約 3.7(仍在上升) | 約 0.7 |
| 過衝 / 凍結 | 無(v2 曾到 138) | 無 |

- M2 降低了時間偏離的集中，但沒有消除。
- PQ / CE / CU / CLAP / MuQ 要等約 15:50 的正式 640 面板。

## 7. 誠實的限制
- 每個設定只有一個訓練 seed(A6 − A3 例外：有 4 個 seed)。
- 每格 24 個 prompt。
- RM 是被最佳化的 reward,不是獨立證據。
- 品質指標全是自動指標，人工盲聽的材料已備好，尚未收資料。
- 細節見 NEGATIVE_RESULTS.md 與 BENCHMARK.md。
