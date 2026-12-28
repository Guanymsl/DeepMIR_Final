# RESEARCH_MILESTONE 2026-12-10 → 2026-12-15(interim v1 · 2026-12-15 14:55)

合併自本資料夾各文件，順序同 PDF。圖片路徑相對本資料夾。


---

<!-- Part I · Executive Summary · EXECUTIVE_SUMMARY.md -->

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


---

<!-- Part I · 方法演進 · METHOD_EVOLUTION.md -->

# 方法演進(2026-12-10 至 2026-12-15)

> 本文把 12/10–12/15 實際探索過的每一代方法列成一張總表,後面每個方法一段短說明。
>
> **欄位說明**
> - 「修改位置」:
>   - reward:改 RM 輸出或它的聚合方式;
>   - credit:把 30 個逐秒分數變成逐 frame 權重 w_f / advantage 的方式;
>   - RL update:演算法、學習率、optimizer;
>   - constraint:參考項、信任域、投影、clip。
> - 「狀態」:
>   - 有效:在目標指標上有 CI 支持的改善;
>   - 失敗:被實驗否證或崩潰;
>   - 待定:結果未出或證據不足;
>   - 放棄:沒有跑,或主動停掉;
>   - 理論:只有推導或合成實驗。
>
> **記號**
> - Δ 都是配對差;[ ] 是 95% CI。
> - PQ / CE / CU / PC 是 Audiobox Aesthetics 的四個分數。
> - RM 是訓練用的 AIME/MERT 1 Hz reward model。
> - 「前 24 秒 / 最後 6 秒」是 RM 的分段。
> - 開發評估是 300 個開發 prompt。最終確認集 `frozen_candidate_list` 仍凍結,沒有被任何方法使用過。
>
> 時間線與更完整的來源見同目錄的 `RESEARCH_TIMELINE.md`。

## 0. 總表

| 代號 | 出現時間 | 為什麼出現 / 要解決的問題 | 修改位置 | 關鍵結果(真實數字,來源) | 狀態 |
|---|---|---|---|---|---|
| A0 | 12/10 | base,不訓練的參考點 | — | 4 seed 中當作 PQ 基準;s46 PQ 7.60(叢集評估彙總表) | 基準 |
| A1(DDPO,整段) | 12/10 | Flow-GRPO 家族的整段 baseline | RL update | lr 1e-5 時 ≈ A0(+0.0001,KL ≤ 1.7e-4),是 bug B5;lr 3e-4 時 validation +0.031(12/12);2560 首 A1 − A3 PQ +0.28 [+0.15, +0.43](12/14);A1 − A0 PQ +0.18 [+0.04, +0.32],Holm 後不顯著(12/15) | 待定(s46 執行中;PQ 方面是強基線候選) |
| A2(Temporal DDPO) | 12/10 | 把逐秒 credit 放進 DDPO | credit + RL update | lr 1e-5 時 ≈ A0;bug B1/B2 修正後(私有 repo commit 84af537),12/14 smoke PASS,KL 0.00095(job 1472) | 待定(只有 smoke) |
| A3(DiffusionNFT,整段) | 12/10 | 主要 baseline:CFG-free NFT,整段 advantage | — | 640 首 A3 − A0 +0.0048;2560 首 validation +0.260;Phase B A3 − base +0.2464 [+0.2101, +0.2826](7 seed) | 基準(強基線) |
| A4(direct additive,未置中) | 12/10 | 取代代數上等價於雙重置中的舊 `direct` | credit | 640 首 +0.0093;尾段 c̄ = −4.2 | 放棄(與 A5 幾乎相同) |
| A5(clip-centred) | 12/10 | 逐秒 clip 內置中 | credit | 640 首 +0.0073;A6 − A5 +0.0313 [+0.019, +0.044];2560 首崩潰(參考偏差 2.25,test −1.03) | 失敗 |
| A6(雙重置中,λ = 1) | 12/10 → 12/11 起為主方法 | 每秒組內和為 0,且每首平均 = 整段 advantage | credit | held-out A6 − A0 +0.0387 [+0.011, +0.067];Phase B 20 seed 全曲 RM A6 − A3 +0.0261 [+0.0030, +0.0491],但全部來自尾段(+0.81),前 24 秒 −0.17;4 seed PQ A6 − A3 −0.27 [−0.43, −0.10] | RM 上有效;品質上失敗(尾段 reward hacking) |
| A6_perm | 12/11 | 時間置換對照,檢驗時間對齊是否必要 | credit(對照) | A6 − perm 17 seed +0.1040 [+0.0828, +0.1252],Holm 0.00003 | 對照(證明對齊會改變 RM) |
| A7(clip-centred + 全域保留投影) | 12/10 原主方法 | 保留每首的全域平均 | credit + constraint | 640 首 +0.0103(13 seed 13/13);2560 首 −1.070,崩潰 | 失敗 |
| B1(A7 時間打亂) | 12/10 | A7 的 placebo | credit(對照) | 640 首 +0.0020;2560 首 +0.182(沒有崩潰) | 對照 |
| TH / C3(雙重置中 + 5 點 adjoint 平滑 + 投影) | 12/10 晚 | 讓 credit 對齊 RM 的 5 秒視窗 | credit | 只有 toy 與推導;blitz v2(job 1392–1395)hold 後取消 | 放棄(從未上 GPU) |
| A8(聯合約束投影) | 12/12 | clipping 破壞雙重置中的零和;命題 12 | credit + constraint | s42 validation 640:R − base +0.058(同預算 A3 +0.008),單 seed、沒有 CI | 待定(沒有後續) |
| Rubric R1 / R2 | 12/12 | 對齊 Rubric 論文的強基線設定 | RL update | 高 LR R2-A3 / R2-A6 都被參考偏差保護中止(0.0553 / 0.139);低 LR R2 通過(參考偏差 0.00219 / 0.00500),A6 − A3 PQ −0.118;R1 A6 被中止 | 失敗(高 LR);低 LR 待定 |
| old-policy 衰減 type-2 | 12/12 | 起飛時間與衰減時程重合(觀察 11) | RL update | Phase A G4 被拒 | 失敗 |
| 固定 λ < 1 / λ 退火(命題 8) | 12/11 | 固定 λ 有偏 | credit | toy:C0 0.91、固定 λ 0.83、退火 0.93(640 次);開發 panel:退火 2560 vs A6 的 R −0.006 | 理論支持,GPU 上不明顯 |
| s50 切換(640 首時切換) | 12/13 | 尾段飽和後降低 λ | credit | switch − fixed A6:尾段 RM −0.543、前 24 秒 PQ −0.125 [−0.286, +0.015];switch 2560 − A3:R −0.035 | 失敗(不延長) |
| λ 下限 0.25 / 固定 0.25 | 12/13 | 退火到 0 也會掉分 | credit | 合成:退火到 0 掉 0.007–0.025,下限 0.25 只掉 0.002–0.006(SYNTHETIC) | 理論(GPU 臂只有 panel 結果) |
| Adaptive λ(每批 plug-in) | 12/12–12/13 | 自動選強度 | credit | λ̂ 的 10–90% 區間橫跨 0.01–1,25–57% 卡在 1;同批選又同批評會出現假增益 | 失敗(理論與 MC) |
| 尾段 reward 權重 0.25(W1′) | 12/13 | 降低可被利用的尾段 reward | reward | 可被利用的尾段分數下降 62%;w* = 0.18–0.28(更正後) | 理論(沒有 GPU 臂) |
| 位置正規化 P0 | 12/13 | 消掉共同的位置偏差 | reward / credit | 只有推導 | 理論 |
| pooled / shrinkage std | 12/13 | 組內 std 讓局部項膨脹(κ),而且有重尾 | credit(正規化) | κ:群組 1.5 → pooled 1.0435;真實 local 超額峰度 43 → 4–7;合成 A3_pool +0.005–0.008 | 理論(建議的 GPU 實驗沒有跑) |
| `local_only` 尾段局部縮放 | 12/13 | 只縮放局部 credit 的尾段,整段 advantage 不動 | credit | 只有 patch 與合成 | 理論 |
| 加權投影(weighted projection) | 12/13 | 讓投影符合非均勻的時間質量 | credit + constraint | 只有 patch | 理論 |
| Body-preserving gate / reliability-aware / advantage clipping 分析 | 12/12 | 保護主體、處理 RM 可靠度 | constraint / credit | 條件 bᵀPt < 0;換 offset 後約 50% / 37% 的變異仍保留;A = 2 / 3 / 5 時飽和 12.05% / 2.91% / 0.43% | 理論 |
| Phase IV C1 BLT / C2 BATC / C3 GDC | 12/14 00:00 | 帶寬限制、偏差感知、幾何修正的雙重置中 | credit | 只有設計與最小實驗計畫 | 理論(沒有上 GPU) |
| U1 / minimax CV / E4 / E8 / E9 / G1 | 12/14 | 估計理論:最佳 credit 估計量 | credit(理論) | E4 合成:band + CV 2.91 vs 效率界 2.85(A3 為 50.2);U1:二次型類中沒有 UMVQUE;W1 / E4 / E8 / E9 / G1 被 Codex 審查限縮或撤回 | 理論(部分撤回) |
| A6 = control variate(P2) | 12/14 | 若局部項期望為 0,A6 只是降低變異 | credit(理論) | D1-ext:局部項期望不為 0;平均梯度 A3 p = 0.19、A6 p = 0.003 | 失敗(被否證) |
| RB2 恆等式 | 12/14 | 拆解 A6 的期望更新 | 理論 | E[A6] = (1 − λ)E[A3] + λ·tr J | 理論 |
| R1 MGDA / R2 robust soft-min | 12/14 | 多目標(RM + 品質)更新 | RL update(離線) | MGDA 無法估計或退化;soft-min 負面 | 失敗 |
| 穩健的 clip 層級估計量(body24 / median / trim / CVaR) | 12/15 | 讓 reward 聚合與 PQ 一致 | reward(聚合) | S1:τ(body24) − τ(mean) = +0.061 [+0.010, +0.112],只靠 F46;CVaR20 0/4 同號 | 待定(效果小) |
| 位置基準 credit(S2) | 12/15 | 減少尾段的 credit 質量 | credit | 尾段 L2 質量 74% → 64%,與淡出的 |ρ| 沒有下降 | 失敗 |
| R0-body(R0A3 / R0A6) | 12/14 | 檢驗 H1:把尾段 reward 換成主體平均 | reward | s46:R0A6 − A6 PQ +0.56;交互作用 I_PQ = +0.523 [+0.301, +0.751];R0A6 − A3 PQ +0.087 [−0.038, +0.227];R0A3 − A3 +0.041 | 有效(單 seed 機制證據;s42 沒有跑) |
| DMA6(降 lr 做 drift matching) | 12/14 | 檢驗 H2:對齊 A6 與 A3 的偏離 | RL update | s46 偏離 1.02ε;PQ − A3 −0.081 [−0.126, −0.036];回收 83% | 部分有效(機制證據) |
| PDA6(dual 參考係數) | 12/14 | 用 dual 控制對齊偏離 | constraint | s46 controller 過衝(c 從 15 衝到 138),停在 0.32ε,沒有對齊;PQ − A3 −0.012 [−0.132, +0.107] | 失敗(控制失敗;PQ 數字不能當對齊證據) |
| M2 v1 | 12/14 晚 | 時間信任域第一版 | constraint | 被獨立審查拒絕(REJECTED) | 放棄 |
| PD3A6(p = 1,全域懲罰) | 12/15 | TTR 配對的對照 | constraint | job 1493 執行中 | 待定 |
| M23A6(p = 2,M2 時間信任域) | 12/15 | 只約束時間 / 尾段偏離,保留時間 credit | constraint | job 1494 執行中 | 待定 |
| NFT lr 篩選 | 12/14 | 檢查 A6 的退化是否只是 lr 的問題 | RL update | A6 lr 4e-5 / 640:PQ − A3 −0.333 [−0.505, −0.168],取消淡出比例 1.00;低 lr 時 ≈ 0(−0.004) | 結論:高 lr 讓 A6 的退化更嚴重 |
| DDPO lr 篩選(1e-4 / 3e-4 / 6e-4) | 12/11–12/15 | 修正 B5 後找出可用的 DDPO | RL update | 1280 首 − A3 PQ:1e-4 +0.124 [+0.015, +0.285];6e-4 +0.326 [+0.177, +0.487],但多樣性 −0.093 [−0.143, −0.043] | 3e-4 為主,6e-4 犧牲多樣性 |

---

## 1. 第一代:12/10 的方法矩陣(A0–A7、B1、TH)

**為什麼出現**:DiffusionNFT 的逐 frame loss 對 w_f 是 affine,所以選 w_f 就等於選每個 frame 的 advantage a_f = 2w_f − 1。問題變成:30 個逐秒分數要怎麼變成 a_f。

**設計**:
- A3 是 CFG-free 的標準 NFT(guidance = 1),old-policy 衰減 type-1 = min(0.001·step, 0.5),lr 1e-5。
- A4–A7 是不同的 credit 家族:
  - A4:未置中;
  - A5:clip 內置中;
  - A6:雙重置中;
  - A7:clip-centred + 全域保留投影。
- B1 是 A7 的時間打亂。
- A1 / A2 是 DDPO 的整段版 / 逐秒版。

**結果**:
- 40 次更新的 pilot 全都沒有增益:Standard −0.00210、global-preserving −0.00526、direct additive −0.00347。
- 12/11 的 640 首 held-out 才分出高下:
  - A6 − A0 +0.0387 [+0.011, +0.067];
  - A7 +0.0103;A4 +0.0093;A5 +0.0073;A3 +0.0048;
  - A1 / A2 ≈ +0.0001。

**A7 的失敗**:640 首時是 13/13 seed 的最佳(+0.0103),2560 首時崩潰(−1.070,CLAP −0.125)。它的參考偏差在第 240–400 次更新間,每 80 次更新成長 17–19 倍。A7 − B1 的不穩定模態則從第一個 80 次更新起,就以每 80 次 ×15–27 的固定倍率成長(命題 9′)。

**A5 的失敗**:局部項平均 c̄(尾段 −4.3)不為 0。2560 首時崩潰(參考偏差 2.25,test −1.03),符合命題 9 的預測。

**A1 / A2**:lr 1e-5 只有官方 3e-4 的 1/30(組員稽核的 B5),模型根本沒在動,不能當 Flow-GRPO 的結論。A2 另外有 B1(局部項沒乘 λ)與 B2(沒有逐秒 PPO clip)兩個 bug,12/12 修正。

**TH**:由 credit 理論推出(RM 偏差的自相關 0.87 / 0.67 / 0.45 / 0.21 / 0,與 5 秒視窗一致)。toy 中局部耦合時與 C2 相當,寬耦合時輸 C0。從未上 GPU。

來源:
- 公開 30a556f `notes/temporal_nft.md`;
- 公開 5fbb48d `notes/temporal_nft_report_2026-12-11.md` §1、§6、§7、§8;
- 私有文件(未公開):credit 理論推導、統一 credit 推導、12/10 教授更新(Codex)。

## 2. 第二代:12/11–12/12 的 A6 主線與對照(A6、A6_perm、A8、Rubric、衰減)

**A6 為什麼成為主方法**:
- 它是 held-out 上唯一明顯勝出的方法;
- c̄ ≈ 0;
- 共用 σ 的逐秒 GRPO 恆等於 C2(λ = 1)。

**命題 12**:A6(clip 前)是 A5 在「每首平均 = 整段 advantage、每秒組內和 = 0」仿射集合上的歐氏投影。A5 → A7 → A6 → A8 是對越來越小的限制集合做的一串投影。

**A6 在 2560 首的真相(12/12)**:
- 全曲 RM 的增益全部在結尾:
  - 7 seed 時,前 24 秒 −0.1658 [−0.1959, −0.1358](0/7),最後 6 秒 +0.8447 [+0.7357, +0.9536](7/7);
  - 20 seed 時,前 24 秒 −0.1703,尾 6 秒 +0.8115。
- 重生的音訊顯示 A6 完全不收尾。
- 獨立品質指標:
  - Audiobox PQ A6 − A3:12/12 是 −0.42 / −0.38(2 seed);12/15 的 4 seed 統合是 −0.27 [−0.43, −0.10];
  - 多樣性 −30%;
  - FD-MERT 13(其他方法 1–3)。

**A6_perm**:
- A6 − perm +0.1040 [+0.0828, +0.1252](17 seed,Holm 0.00003);
- perm − A3 −0.0808 [−0.0984, −0.0631]。
- 結論:時間對齊確實會改變 RM,但對齊的對象是 RM 對結尾靜音 / 淡出的重扣,不是音樂品質。

**A8**:A8 = A6 再加 ±5 的盒子限制的聯合投影。單 seed pilot +0.058(A3 +0.008),之後沒有配對比較,也沒有多 seed 結果。

**Rubric R2**:
- 高 LR 時兩臂都被參考偏差保護中止(R2-A3 0.0553;R2-A6 0.139,訓練 reward 從 +0.40 掉到 −1.17)。
- 低 LR R2 通過,A6 − A3 PQ 從 −1.393 改善到 −0.118。
- R1 A6 被中止。

**type-2 衰減**:Phase A G4 被拒。

來源:
- 公開 a46d1f0 `notes/temporal_nft_report_2026-12-12.md` §1–§3、§5;
- 私有文件(未公開):外部審查回應 v2 計畫、Rubric 校準、研究狀態日誌、12/14 Codex 教授會議報告。

## 3. 第三代:λ 的強度與排程(命題 8、退火、s50 switch、下限 0.25、adaptive λ)

**為什麼出現**:
- 命題 8 指出固定 λ 有偏;
- 12/12 發現 A6 先補滿尾段,之後才開始傷主體(1280 → 2560 首);
- 所以假設「尾段飽和後把 λ 調小」可以兩全。

**實作**:`lambda_schedule` {mode, knots},可安全重啟(私有 repo commit c015f9d;公開 b41bc70、6f61977)。Claude 本機建議的 knots 是 [[260, 1], [340, 0]](採 Codex 的格式)。

**結果**:
- s50 switch(640 首時切換,評到 1280 首):
  - switch − fixed A6:尾段 RM −0.543,前 24 秒 PQ −0.125 [−0.286, +0.015];
  - 同一時點 fixed A6 − A3 的前 24 秒 PQ +0.195 [+0.025, +0.377]。
  - 判定不延長。
- 開發 panel(2560 首):
  - 線性退火到 0.25 − A6:R −0.006;
  - switch − A3:R −0.035。
- 合成:退火到 0 在無偏環境也會掉 0.007–0.025,下限 0.25 只掉 0.002–0.006。
- Adaptive λ:
  - Codex 證明需要獨立的代理方向;
  - Claude 的 MC 顯示每批 λ̂ 極不穩定(10–90% 區間 0.01–1,25–57% 卡在 1)。

**狀態**:單靠強度排程,沒辦法同時保住尾段增益與主體品質。這一代的結論是「問題不在 λ 的大小,而在尾段 reward 本身與更新幅度」,因此轉向第五代。

來源:
- 研究分支 cba6b54 `research/local_2026-12-13/phase3/results/SYNTH_RESULTS.md`、`phase3/results/mc/ADAPTIVE_LAMBDA.md`;
- 公開 a696411 `research/local_2026-12-14/fairness_panel/DEV_PANEL_ATLAS.md`;
- 私有文件(未公開):s50 切換說明、研究狀態日誌。

## 4. 第四代:Claude 本機的 credit / reward 改良(12/13–12/14,大多停在理論)

- **尾段 reward 權重(W1′)**:
  - 把訓練 reward 的尾段權重降到 0.25,可被利用的尾段分數下降 62%;
  - 最佳 w* 更正為 0.18–0.28(原本是 0.30,獨立驗收抓到交叉項錯誤);
  - 沒有成為 GPU 臂,後來由 R0-body(尾段權重 0)取代。
  - 來源:研究分支 47f2690 `research/local_2026-12-13/phase2/LOCAL_PHASE2_RESULTS.md`、`phase2/verification/PHASE2_INDEPENDENT_VERIFICATION.md`。
- **位置正規化 P0**:只有推導。來源:研究分支 47f2690 `research/local_2026-12-13/phase2/math/P0_position_normalization.md`。
- **pooled / shrinkage std**:
  - G = 4 的組內 std 讓局部項的有效 λ 膨脹 κ = ν/(ν − 1):群組 std 為 1.5,pooled(B = 8)為 1.0435;
  - 真實 reward 1,104 組:local 超額峰度 43 → 4–7,λ = 1 的飽和比例減半;
  - 合成:A3_pool 比 A3 高 0.005–0.008。
  - 建議的 GPU 最小實驗(A3 vs A3_pool、A6 λ vs A6_pool 1.4λ)沒有跑。
  - 來源:研究分支 cba6b54 `research/local_2026-12-13/phase3/results/POOLED_STD.md`。
- **`local_only` 與加權投影**:只有 patch 與合成。λ = 0 時 `local_only` 等於 A3。來源:研究分支 cba6b54 `phase3/patches/REWARD_TIME_WEIGHTS_V2.md`、`phase3/patches/WEIGHTED_PROJECTION.md`。
- **「Adam 放大局部偏差」**:被否證(SGD ×2.64 > Adam ×1.66)。來源:研究分支 cba6b54 `phase3/results/REAL_GRADIENTS.md`。
- **Phase IV 的 C1 BLT / C2 BATC / C3 GDC**:
  - C1:帶寬隨 noise level 變化的時間 credit;
  - C2:顯式處理 RM 偏差的 credit;
  - C3:在加權零和限制下重新投影的雙重置中。
  - 都只有設計與最小實驗計畫,沒有上 GPU。新穎性的最大威脅是 MORPH(2026-12-02)。
  - 來源:公開 be00f16 `research/local_2026-12-14/phase4/ORIGINAL_METHOD_CANDIDATES.md`、`phase4/NOVELTY_AUDIT.md`。
- **估計理論(U1、minimax CV、E4 / E8 / E9 / G1)**:
  - E4 合成:band + CV 達到 2.91,接近線性類效率界 2.85(A3 為 50.2)。
  - Codex 的獨立審查把「無 UMVUE 的反例」改成 U1:只在二次型類證明沒有 UMVQUE。
  - W1、E8、E9、G1 被限縮:
    - G1 的晚期 checkpoint 只有 2/6 組 A6 高於對照,成對差中位數 −0.019;
    - 一階 pooling 公式(E6-ρ*)被 MC 否證。
  - 來源:公開 be00f16 `research/local_2026-12-14/phase4/HANDOFF_P4_TO_CODEX.md`、`phase4/math/MATH_PHASE4.md`、`phase4/results/MC_MINIMAX_CV.md`;私有文件(未公開):Codex 對 Phase IV 的獨立審查。
- **Codex 的進階數學(12/12)**:
  - body-preserving 條件 bᵀPt < 0,AdamW 一般不保留這個半空間;
  - reliability:換 offset 後約 50% / 37% 的變異仍保留;
  - advantage clipping 飽和比例 12.05% / 2.91% / 0.43%(A = 2 / 3 / 5)。
  - 狀態:理論。
  - 來源:公開 a46d1f0 `notes/temporal_nft_report_2026-12-12.md` §1.6;私有文件(未公開):Codex 進階數學摘要。

## 5. 第五代:機制拆解與 RM robustness(12/14–12/15)

**為什麼出現**:A6 在 RM 上贏、在品質上輸。三個候選解釋都要分開檢驗:
- H1:尾段 reward 被利用;
- H2:更新幅度約 10 倍;
- H-loc:局部梯度衝突。

**理論面**:
- RB2 恆等式 E[A6] = (1 − λ)E[A3] + λ·tr J;
- RB3-V 至 RB8(相關 minimax、minimax control variate、噪聲相關、演算法選擇、重尾、多樣性)只確認了文件與主題,數值結論沒有逐一核對;
- E5 合成:P1–P3 成立,E5-M 失敗。
- 來源:公開 a696411 `research/local_2026-12-14/rm_robustness/`。

**真實梯度(D1 系列)**:
- D1(n = 6)的尾段抵消、SNR 說法被 D1-ext 撤回。
- D1-ext 否證 P2:局部項期望不為 0,所以 A6 不是 control variate;平均梯度 A3 p = 0.19、A6 p = 0.003。
- D1b:PQ 與 RM 尾段梯度的 cosine 0.992,H-loc 沒有得到支持。
- 來源:公開 a696411 `research/local_2026-12-14/real_gradient_d1/D1_RESULTS.md`、`D1X_RESULTS.md`;D1b 結果公開於 fa2d292 `research/local_2026-12-14/real_gradient_d1/D1B_RESULTS.md`。

**更新幅度**:
- A6 / A3 參考偏差 10.8× [8.9, 12.9](UPDATE_SCALE);
- 固定狀態 9.72× [8.70, 10.89],其中 78% 在最後 5 秒(量測 job 1486);
- 尾 5 秒偏離指標 T5:A6 0.735、A3 0.346。
- 來源:公開 a696411 `rm_robustness/update_scale/UPDATE_SCALE.md`;私有文件(未公開):量測結果、時間剖面結果。

**R0-body(檢驗 H1)**:
- 在 credit 之前,把第 25–30 秒的逐秒 reward 換成主體平均。
- s46 2×2 因子實驗:
  - R0A6 PQ 7.70,A6 PQ 7.13,R0A6 − A6 +0.56;
  - 交互作用 I_PQ = +0.523 [+0.301, +0.751];
  - R0A6 − A3 PQ +0.087 [−0.038, +0.227];
  - R0A3 − A3 +0.041 [−0.058, +0.142];
  - R0A6 相對 A0 的 RM +0.41。
- 學校 CPU 叢集的 S2 也顯示,只有 R0-body 輸入能讓尾段 credit 依構造歸零。
- 狀態:單 seed 的強機制證據;seed 42 的因子實驗沒有跑。
- 來源:公開 a696411 `rm_robustness/FACTORIAL_PREREG.md`;私有文件(未公開):s46 因子實驗完整結果、CPU 叢集離線研究結果。

**DMA6 / PDA6(檢驗 H2,T3 drift matching)**:
- DMA6 降低 lr 讓 A6 的偏離等於 A3 的偏離 ε。lr 依版本與 seed 校準:5e-6 → 6.3e-6(s42)→ 4.9e-6(s46)。
  - s46 偏離 1.02ε,PQ − A3 −0.081 [−0.126, −0.036],回收 83%,判定「不確定」。
- PDA6 用 dual 控制參考係數:
  - s46 controller 過衝(c 從 15 衝到 138),停在 0.32ε;
  - 它的 PQ − A3 −0.012 [−0.132, +0.107] 不能當成「對齊後」的證據。
- 來源:公開 a696411 `rm_robustness/update_scale/T3_PREREG.md`;私有文件(未公開):T3 s46 結果。

**多目標更新**:
- R1 MGDA 無法估計或退化;R2 robust soft-min 負面。
- 來源:公開 a696411 `rm_robustness/mo_offline/R1_RESULTS.md`、`mo_offline/R2_PREREG.md`。

**穩健的 reward 聚合(S1)與位置基準 credit(S2)**:
- S1 唯一的確認性檢定成立:τ(body24, PQ) − τ(mean, PQ) = +0.061 [+0.010, +0.112]。但效果只來自 F46,而且兩者的絕對 τ 都不能和 0 區分。
- S2 的位置基準 credit 只把尾段 L2 質量從 74% 降到 64%,與淡出的相關沒有下降,不被支持。
- 來源:私有文件(未公開):CPU 叢集離線研究結果。

## 6. 第六代:時間信任域(M2 / TTR,12/14 晚–12/15)

**為什麼出現**:
- R0-body 與 DMA6 都顯示,A6 的退化主要和尾段 reward、尾段大幅偏離有關;
- D1b 沒有支持梯度方向衝突。
- 所以想保留 A6 的時間 credit,只約束時間 / 尾段的偏離。

**演進**:
- M2 v1 被獨立 Claude 審查拒絕。
- 改成 TTR 配對,controller v3:PD3A6(p = 1,全域懲罰)vs M23A6(p = 2,時間信任域)。
- 12/15 00:05 由 phase 13 部署(上限 3765 GPU 分鐘)。

**結果**:job 1493 / 1494 執行中,**待完成**。

來源:私有文件(未公開):時間信任域方法、TTR 配對預註冊、controller 變更紀錄(phase 13–15)。

## 7. 基線與學習率篩選(貫穿全程)

- **DDPO(A1)**:
  - lr 1e-5(bug B5)≈ A0;
  - 3e-4:validation +0.031、KL 7.1e-4(12/12);
  - 2560 首 A1 − A3 PQ +0.281 [+0.144, +0.433](s42);
  - A1 − A0 PQ +0.18 [+0.04, +0.32],Holm 後不顯著(12/15);
  - 1280 首:lr 1e-4 − A3 PQ +0.124 [+0.015, +0.285];lr 6e-4 − A3 PQ +0.326 [+0.177, +0.487],但多樣性 −0.093 [−0.143, −0.043]、MuQ 文字相似度 −0.041 [−0.075, −0.003]。
  - DDPO s46 執行中。
  - 判讀:在 PQ 上,DDPO 是比 A3 更強的基線候選。
- **NFT lr**:
  - A6 lr 4e-5 / 640 首:PQ − A3 −0.333 [−0.505, −0.168],取消淡出比例 1.00,多樣性 −0.264;
  - 低 lr 時,A6 與 A3 幾乎沒有差別(PQ −0.004 [−0.017, +0.007])。
  - 判讀:lr 越大,A6 的尾段 hacking 越早、越嚴重。
- 來源:私有文件(未公開):叢集評估彙總表、12/15 晚報 v2(預定公開於 `research/local_2026-12-15/reports/`);公開 a696411 `research/local_2026-12-14/fairness_panel/DEV_PANEL_ATLAS.md`。

注意:彙總表把處理臂一律標成「A6」。例如 DDPO 那幾組的「A6 − A3」,實際是 DDPO − A3。這也是 `RESEARCH_TIMELINE.md` 第 7 節衝突 #1 的可能成因。

## 8. 一句話總結(到 12/15 14:00)

| 方向 | 結論 |
|---|---|
| 逐秒 credit 能不能改變 RM | 能。A6 − perm +0.104,17 seed,Holm 0.00003 |
| 改變的是不是音樂品質 | 不是。增益全部在尾段,而且 PQ 降 0.27(4 seed) |
| 主要原因 | 尾段 reward 偏差(R0-body 回收 +0.56 PQ),加上尾段大幅偏離(DMA6 回收 83%);不是梯度方向衝突(D1b) |
| 下一步 | 時間信任域(M23A6)vs 全域懲罰(PD3A6);DDPO 強基線;盲聽;`frozen_candidate_list` 的最終確認仍凍結 |


---

<!-- Part II · 研究歷史 · RESEARCH_TIMELINE.md -->

# Temporal DiffusionNFT 研究時間線(2026-12-10 至 2026-12-15)

> 範圍:ACE-Step 1.5 SFT + LoRA、AIME/MERT 1 Hz 逐秒 reward model(RM)、MusicCaps prompt 上的 Temporal DiffusionNFT 研究,從主線改成 Temporal DiffusionNFT 的 12/10 到今天 12/15(週二)14:00(台灣時間)。
>
> 寫法規則:
> - 只寫有文件或 commit 可查的事。查不到的標「無法查證」,彙整在第 8 節;結果還沒出來的標「待完成」。
> - 時間預設為台灣時間;標 UTC 的照原文。
> - 數字一律是絕對值,能附 95% 信賴區間(CI)的都附上。
> - 「來源」的寫法:
>   - 公開 repo 寫 commit hash + repo 內相對路徑;
>   - 研究分支 `claude/local-research-20261213`(draft PR #2)上的檔案標「研究分支」;
>   - 其餘寫「私有 repo commit <hash>」或「私有文件(未公開):<簡稱>」。
> - 執行者只用「使用者」「組員」「Codex」「Claude」四個稱呼。
> - 最終確認集一律稱 `frozen_candidate_list`。到今天為止它仍然凍結,沒有被任何評估使用。

## 0. 總覽表

| 日期 | 當時的主要假說 | 實際跑的實驗(GPU / CPU) | 關鍵結果(絕對數字) | 被否證或撤回 | 方向為什麼改變 | 主要執行者 |
|---|---|---|---|---|---|---|
| 12/10(四) | 逐秒 RM 的 temporal credit 能讓 DiffusionNFT 學得比整段 advantage 好;A7(clip-centred + 全域保留投影)是主方法 | sanity job 1310–1330;40 次更新 pilot;消融 38 run(job 1331–1333);8 方法 × 3 seed × 640 首正式比較(job 1334–1350);RM 定位 job 1351–1353;晚上修復評估鏈(job 1364–1387) | pilot ΔRM:Standard −0.00210、global-preserving −0.00526、direct additive −0.00347(都沒有增益);解析 toy 的 target error:Standard 0.046–0.080、正確 temporal 0.0055–0.0084、時間打亂 0.47–0.62 | 舊 `direct` 與雙重置中只差 1.2e-7,不能算獨立證據;stock guidance 7 的 pilot 不能當正式基線 | 40 次更新還在「起飛」之前,看不出差異;DDPO parity 檢查失敗,必須先修評估鏈;資料顯示 A7 的局部項有 78% 是組內共同的時間輪廓 | Codex(白天實作與排程);Claude(晚上修復與 credit 理論) |
| 12/11(五) | 雙重置中(A6)才是正確的 credit;clip-centred 的家族(A4/A5/A7)會在長訓練時不穩定(命題 9) | held-out 3 seed × 640 首;週末 2560 首長訓練(validation 24 prompt);13 seed fill;Audiobox CPU 重跑(job 1396–1400) | A6 − A0 = +0.0387 [+0.011, +0.067](3/3 seed);A6 − A5 = +0.0313 [+0.019, +0.044];2560 首:A3 +0.260、**A7 −1.070(崩潰)**、B1 +0.182 | 「A7 是主方法」被否證(長訓練崩潰);A1/A2 ≈ A0 只代表 DDPO 學習率太小,是 bug B5,不是方法結論 | 主方法改成 A6;決定停掉 fill、hold blitz v2、改跑 Phase A/B(A3 / A6 / A6_perm,2560 首,≥ 7 seed) | Claude(主執行);組員(程式碼稽核 B1–B10 與實驗優先順序) |
| 12/12(六) | A6 在 2560 首時贏過 A3;時間對齊是必要條件 | Phase A/B(job 1401–1403、1424、1429);Rubric R2 強基線;matched gradient pilot;A8 pilot;Audiobox / CLAP / 音訊重生 | 7 seed A6 − A3 = +0.0363 [−0.0073, +0.0798],p = 0.078;前 24 秒 −0.166(0/7);最後 6 秒 +0.845(7/7);A6 − A6_perm = +0.129(4/4);Audiobox PQ A6 − A3 −0.42 / −0.38(2 seed) | 「A6 優於 A3」不能再當方法主張:增益全部在結尾,而且 A6 學會「不收尾」;「A6 的尾段改善就是音樂品質改善」不被支持 | 改用主體 RM、Audiobox、盲聽作為主指標;提出 λ 退火 / 早停的假說;22:45 交接給 Codex | Claude(到 22:45);Codex(稽核,22:45 起接手) |
| 12/13(日) | λ 排程(切換 / 退火)可以保住尾段增益、同時不傷主體;尾段 RM 有偏差 | s50 在 640 首切換、評到 1280(job 1448);低 LR R2;matched six(job 1440/1445);Phase B 繼續收 seed;Claude 只在筆電做本機研究(overnight、Phase II、Phase III) | 12 seed A6 − A3 = +0.0312 [+0.0042, +0.0582],Holm 0.0254;A6 − perm(9 seed)+0.114,Holm 0.0078;switch − fixed A6:尾段 RM −0.543、前 24 秒 PQ −0.125 [−0.286, +0.015];本機:對噪音,尾段 RM 反而加分 +0.66 至 +1.25 | s50 switch 沒有帶來品質改善,不延長;Phase II 的「λ ≈ 0.5 最好」撤回;「Adam 放大局部偏差」被否證 | 問題重心從「credit 能不能讓 RM 上升」轉向「RM 尾段偏差 + A6 的更新幅度」 | Codex(正式執行者);Claude(本機,唯讀交付) |
| 12/14(一) | A6 的品質下降來自:(H1)尾段 reward 被利用;(H2)更新幅度大約 10 倍;(H-loc)局部梯度衝突 | 修好 after10 controller(phase 1–13);標準評估(job 1461/1462/1467);D1 / D1-ext / D1b 真實梯度;s46 因子實驗(R0-body);T3 drift matching(DMA6 / PDA6);量測 job 1486;長訓練配對 s43 / s44 | Phase B 20 seed A6 − A3 = +0.0261 [+0.0030, +0.0491],Holm 0.029;更新幅度 A6/A3 = 10.8× [8.9, 12.9];固定狀態 9.72× [8.70, 10.89],其中 78% 在最後 5 秒;s46 R0A6 − A6 的 PQ +0.56 | D1(n = 6)的尾段抵消與 SNR 主張被 D1-ext 撤回;「A6 是 control variate」被否證(局部項期望不為 0);H-loc 沒有得到支持(D1b) | 主線改成 M2 時間信任域;使用者 23:10 加 600 GPU 分鐘並授權 | Claude(controller、分析、審查流程);Codex(標準評估、A1 接續);使用者(預算與授權) |
| 12/15(二) | 時間信任域(只約束尾段偏離)可以保住 A6 的時間 credit,又不傷品質 | TTR 配對 PD3A6 / M23A6(job 1493 / 1494,執行中);DDPO s46(phase 15);4 seed 統合;學校 CPU 叢集離線研究 S1–S3;實驗室 CPU CLAP 2×2 | 4 seed 統合 A6 − A3 PQ −0.27 [−0.43, −0.10],τ = 0.11;s46 因子交互作用 I_PQ = +0.523 [+0.301, +0.751];DMA6 − A3 PQ −0.081 [−0.126, −0.036],回收 83%;DDPO lr 3e-4 − A0 PQ +0.18 [+0.04, +0.32](Holm 後不顯著) | M2 v1 被審查拒絕;位置基準 credit(S2-H)不被支持;Adam 恢復步數由 739 更正為約 1010 | 禮讓規則造成 GPU 閒置約 10 小時,使用者改成「先搶先贏」(phase 14);TTR 結果待完成 | Claude;使用者(資源決策) |

### 0.1 跨日主數字演進(Phase B,2560 首,300 個開發評估 prompt,以訓練 seed 為單位)

| 時間點 | 比較 | n(seed) | 平均差 | 95% CI | 檢定 | 來源 |
|---|---|---|---|---|---|---|
| 12/12 21:30 | A6 − A3 全曲 RM | 7 | +0.0363 | [−0.0073, +0.0798] | 精確 p = 0.078,Holm 0.156 | 公開 a46d1f0 `notes/temporal_nft_report_2026-12-12.md` §2.2 |
| 12/12 14:32 | A6 − A3 | 6 | +0.03625 | [−0.01788, +0.09039] | — | 私有文件(未公開):Codex 獨立稽核 |
| 12/12 晚(Claude 代 Codex 執行) | A6 − A3 | 9 | +0.028 | — | Holm 0.109 | 私有文件(未公開):研究狀態日誌 |
| 12/13 | A6 − A3 | 10 / 11 / 12 | +0.0276 / +0.0275 / +0.0312 | 12 seed:[+0.0042, +0.0582] | Holm 0.0762 / 0.0508 / 0.0254 | 私有文件(未公開):研究狀態日誌(Codex 條目) |
| 12/14 09:00 | A6 − A3 | 20 | +0.0261 | [+0.0030, +0.0491] | Holm 0.02913 | 私有文件(未公開):12/14 Codex 教授會議報告 |
| 12/12 21:30 | A6 − A6_perm | 4 | +0.1288 | [+0.0688, +0.1889] | 精確 p = 0.125 | 公開 a46d1f0 同上 |
| 12/13 | A6 − perm | 9 | +0.114 | — | Holm 0.0078 | 私有文件(未公開):研究狀態日誌 |
| 12/14 09:00 | A6 − perm | 17 | +0.1040 | [+0.0828, +0.1252] | Holm 0.00003 | 私有文件(未公開):12/14 Codex 教授會議報告 |
| 12/14 09:00 | A6 − A3 分段 | 20 | 前 24 秒 −0.1703;尾 6 秒 +0.8115;中央 10 秒 CLAP −0.0165 | — | 補充分析 | 同上 |

說明:全曲 RM 上的 A6 − A3 到 12 seed 才通過 Holm 校正,但這個差異是「尾段大增、主體下降」相減的結果(恆等式 ΔR = 0.8·ΔR(0–23 秒) + 0.2·ΔR(24–29 秒),逐 seed 精確成立)。所以從 12/12 起,這一行不再被當成方法優勢的證據。

---

## 1. 12/10(四):主線改成 Temporal DiffusionNFT

### 1.1 當時的假說
- 每首歌的 30 個逐秒 RM 分數裡有可用的時間 credit 資訊。把它加進 DiffusionNFT 的逐 frame 權重 w_f,應該比整段 advantage(A3)學得更好。
- 當時的主方法是 **A7**:clip-centred 局部項,再加上保留全域平均的投影。對照組是 **B1**(A7 的時間打亂)。來源:公開 30a556f `notes/temporal_nft.md` 的方法表。

### 1.2 設計的方法
- 方法矩陣 A0–A7 + B1:
  - A0 = base,不訓練;
  - A1 = DDPO(整段);
  - A2 = Temporal DDPO;
  - A3 = 標準 DiffusionNFT;
  - A4 = 未置中的 direct additive;
  - A5 = clip-centred;
  - A6 = 雙重置中;
  - A7 = clip-centred + 全域保留投影。
- 標準 NFT 改成 CFG-free(guidance = 1)。stock guidance 7 那一版的訓練速度不符合 matched sampling policy,只能當工程診斷。
- 晚上(Claude)寫了 credit 理論,並提出 **TH**:雙重置中 + 對 RM 5 秒視窗做 adjoint 5 點平滑 + 投影。
- 晚上也寫了統一 credit 推導。兩個重點:共用 σ 的逐秒 GRPO 等價於 C2(λ = 1);convex mixing 與 additive λ 是同一族。

### 1.3 真正跑的實驗
- **Sanity jobs 1310–1330**:
  - 30 秒 latent 為 [1, 750, 64];
  - 固定 seed 重複取樣,最大差為 0;
  - scalar NFT 與時間常數權重版本的 loss / 梯度 / AdamW 更新一致。
  - 1313–1315 在第一次 backward 失敗:activation checkpointing 重算時保存的 tensor 數不符(101 vs 90)。移除 checkpointing 後重跑(1319–1324)。這次失敗不是有效的訓練負結果。
- **CFG-free synthetic(4 個開發 validation prompt,單 seed)**。reward 是負 RMS target error,正值代表誤差變小:
  - standard +0.005519;
  - clip-centred +0.006591;
  - projected +0.001663;
  - permuted −0.001410。
  - 前兩者在 RTX 5090 節點、後兩者在 RTX 5070 Ti 節點跑,不跨硬體比較方法優劣。
- **40 次更新的 AIME pilot(10 個 caption)**,ΔRM:
  - Standard −0.00210;
  - global-preserving −0.00526;
  - direct additive −0.00347。
- **消融與正式比較**:
  - 消融 38 run(job 1331–1333);
  - 正式比較 8 方法 × 3 seed × 640 首(job 1334–1350)。結果在 12/11 揭曉。
- **RM 定位(job 1351–1353)**:648 個擾動,對比 0.20,hit@3 增益 0.36,通過 gate。
  - 加噪音反而會**提高**分數(AUROC 0.37),這是 RM 偏差的第一個訊號。
- **週末排程 job 1354–1363**:已登錄在叢集。最終處置見第 8 節(無法查證)。
- **晚上修復評估鏈(Claude)**:
  - DDPO parity 檢查停在 −9.95e-5,超過門檻 5e-5。
  - 修法:在訓練 layout 下重算 old log-prob,Holm 家族固定為 12 個比較,重建正式評估鏈(job 1364–1383)。
  - DDPO 記憶體修正(38b0e22):job 1364/1365/1368/1371 換成 1384–1387。
  - 用剩下的週末 GPU 時間加跑配對的 A3 / A7 / B1 fill seed,所有 seed 都要報告(私有 repo commit 7374a31)。
  - blitz v1 → v2:v2 加入 TH,分支 gate 是 A3 − A0 ≥ 0.02(job 1392–1395)。

### 1.4 結果
- **Credit 理論的資料檢查**:
  - 逐秒偏差的自相關 0.87 / 0.67 / 0.45 / 0.21 / 0(lag 1–5 秒),與 RM 的 5 秒視窗一致;
  - 組內變異的 78% 是同一 prompt 4 個樣本共同的時間輪廓,主要是「最後 6 秒大跌」;
  - 這部分的幅度是整段 advantage 的 2.7 倍。
- **解析 Gaussian-flow toy(400 次更新,3 seed)**,target error:
  - Standard 0.0461–0.0798;
  - 正確 temporal 0.0055–0.0084;
  - projected 0.0046–0.0085;
  - 時間打亂 0.4677–0.6223。
  - 這是 toy 結果,不能推論到 ACE-Step 的音質。
- 命題 1–7(toy model)。

### 1.5 被否證或撤回
- 舊 `direct` 在等長、全有效、共同 denominator 時,與雙重置中混合後代數等價,實測權重差只有 1.2e-7。所以另外新增未置中的 `direct_additive`(A4)。
- 以 stock guidance 7 跑的 job 1316–1318 與 r2 結果只是工程診斷,不是正式 Standard NFT 基線。

### 1.6 方向為什麼改變
- 40 次更新還在起飛之前,看不出方法差異,所以需要正式的 640 首比較與更長的訓練。
- DDPO parity 失敗,必須先修好評估鏈才能相信任何比較。
- 資料顯示 A7 的局部項大多是共同的結尾輪廓,而不是逐樣本的時間 credit。於是提出 TH 與 TH_perm 作為較乾淨的檢驗(後來沒有上 GPU,見 12/12)。

### 1.7 執行者
- Codex:白天的實作、sanity、pilot、正式比較與週末排程。依據是私有 repo commit 8468c38(11:45)到 85fe719(13:22),以及 Codex 撰寫的教授更新、實驗登錄與週末計畫文件。這些 commit 沒有 agent trailer,歸屬是推定,見第 8 節。
- Claude:晚上的修復與理論。私有 repo commit ffa2e30、7374a31、2a03851、38b0e22、13d2693、2e7c851、543a3af 都帶 Claude co-author trailer。
- 使用者:要求整理並公開。

### 1.8 來源
- 公開 30a556f `notes/temporal_nft.md`;公開 ac35aad `temporal_nft/`。
- 私有 repo commit 8468c38 … 85fe719、ffa2e30 … 543a3af。
- 私有文件(未公開):12/10 教授更新(Codex)、實驗登錄(Codex)、週末計畫(Codex)、評估鏈修復紀錄、credit 理論推導、統一 credit 推導、已驗證結果與失敗紀錄。

---

## 2. 12/11(五):A6 勝出、A7 長訓練崩潰

### 2.1 當時的假說
- 正確的 credit 應該是雙重置中(A6):每秒的組內總和為 0,每首的平均等於整段 advantage。
- clip-centred 家族的局部項期望不為 0(c̄ < 0),長訓練會不穩定。這是命題 9。

### 2.2 設計的方法
- **命題 8**:固定 λ 有偏,應該把 λ 退火。toy 結果(640 次更新):C0 0.91、固定 λ 0.83、退火 0.93。
- **命題 9**:c̄ < 0 時 NFT 逐秒不穩定(線性化論證)。12/12 修正為 9′,見下一天。
- **命題 10**:AdamW 下沒有步長混淆。
- **觀察 11**:起飛時間與 old-policy 衰減的時間重合。
- **PLAN_TO_MONDAY**:停掉 fill 1380–1382,hold blitz v2(1392–1395),改跑 Phase A/B。Phase A/B 是 A3 / A6 / A6_perm,2560 首,≥ 7 seed。
  - A6_perm 是新加的對照:A6 局部項的時間置換,每秒組內總和仍為 0。

### 2.3 真正跑的實驗
- **Held-out 正式比較**(3 seed × 640 首,8 方法)。
- **週末長訓練**:2560 首,validation 24 prompt;seed 42–44 的 A3 / A7 / B1。
- **Fill**:13 個 seed(範圍 45–62)× 640 首,A3 / A7 / B1。
- **梯度診斷**:局部項讓梯度變成約 2.2 倍。
- **Audiobox**:先在離線環境失敗(私有 repo commit eca6294),改在 CPU 重跑(job 1396–1398),報告 job 1399 / 1400。

### 2.4 結果
- **Held-out(640 首,3 seed)**:
  - A6 − A0 = +0.0387 [+0.011, +0.067],3/3 seed;bottom 10% +0.123;勝率 0.75。
  - A6 − A5 = +0.0313 [+0.019, +0.044]。
  - A7 − A0 +0.0103;A4 +0.0093;A7 − B1 +0.0077;A5 +0.0073;A3 − A0 +0.0048;A1 / A2 ≈ +0.0001。
  - Audiobox:
    - A6 − A0:PQ −0.002、PC +0.049、CE +0.025、CU +0.014;
    - A7 PQ −0.006(3/3 seed 為負)。
- **2560 首(validation)**:
  - A3 +0.260;
  - **A7 −1.070**,崩潰,CLAP −0.125;
  - B1 +0.182。
  - A7 的參考偏差在第 240–400 次更新間,每 80 次更新成長 17–19 倍。
- **Fill(13 seed,640 首)**:A7 +0.0103 > A3 +0.0045 > B1 +0.0020,13/13 seed 方向一致。
- **c̄(局部項平均)**:A4 / A5 尾段 −4.2 / −4.3;A6 ≈ 0。
- **成本**:160 次更新在 RTX 5090 節點 27–28 分鐘,在 RTX 5070 Ti 節點 43–44 分鐘。

### 2.5 被否證或撤回
- **「A7 是主方法」被否證**:640 首時略優,2560 首時崩潰。
- **A1 / A2 ≈ A0 不能當 Flow-GRPO 的結論**:組員的稽核 B5 指出 DDPO 學習率 1e-5 只有官方 3e-4 的 1/30。實測 KL ≤ 1.7e-4、clip 比例 0,模型根本沒在動。
- 組員稽核的 B1–B10 都經 Claude 逐項對照程式,判定屬實。對 A6 / A3 主比較沒有影響。

### 2.6 方向為什麼改變
- A6 是 held-out 上唯一明顯勝出的方法,而且 c̄ ≈ 0,命題 9 預測它長訓練會穩定。
- A7 崩潰說明 640 首還在起飛之前,所以主比較改成 2560 首、≥ 7 seed。
- 640 首時 A6 − A5 = +0.0313,但 A3 − A0 只有 +0.0048,所以需要長訓練才能分辨真正的強基線。
- 採納組員的優先順序建議:
  - 停 fill;
  - 砍掉重複組別;
  - 對照只留時間置換;
  - AWM 降為選配。
- 不採納「主表 640 首 × 3 seed」:640 首在起飛前,3 seed 檢定力不夠。

### 2.7 執行者
- Claude:held-out 分析、命題 8–10、計畫、公開報告。
- 組員:程式碼稽核 B1–B10 與實驗優先順序(兩份文件)。
- 使用者:同意改跑 Phase A/B。

### 2.8 來源
- 公開 5fbb48d `notes/temporal_nft_report_2026-12-11.md`(§0、§1、§6、§7、§8、§9)。
- 私有 repo commit eca6294、89da052(12/11 23:57,帶 Claude trailer)。
- 私有文件(未公開):到週一計畫、12/11 進度報告。

---

## 3. 12/12(六):A6 的增益全在結尾

### 3.1 當時的假說
- A6 在 2560 首時贏過 A3。
- 時間對齊是必要條件(相對 A6_perm)。
- Rubric 論文的設定(R2)是更強的基線。

### 3.2 設計的方法
- **Phase A/B worker**(私有 repo commit 89da052;job 1401–1403)。
  - Phase A 的決策 gate 是 G1–G5;
  - 另外加跑 old-policy 衰減 type-2 消融(G4)。
- **外部程式碼審查**(以公開 5fbb48d 為基準,共 8 點)的逐點回應,寫成 PLAN_V2:
  - **命題 9′**:NFT 逐元素梯度 = 拉回 old policy 的近端項 + credit × old policy 誤差。使用者發現原式的分母有誤,修正後用 sympy 驗證。
  - **命題 12**:A6(clip 前)正好是 A5 在「每首平均 = 整段 advantage、每秒組內和 = 0」這個仿射集合上的歐氏投影。
  - **A8** = 再加上 ±5 盒子限制的聯合投影,從 A5 或 A6 出發結果相同(差 5e-11)。
  - **凍結規則**:最終確認集 `frozen_candidate_list` 從未使用,維持凍結。
- **Rubric R0 / R1 / R2**(R2 對齊論文附錄):

  | 設定 | LR | LoRA | 參考項 | 每次更新的 prompt 數 | 每樣本 timestep | 正規化 |
  |---|---|---|---|---|---|---|
  | R0(現行) | 1e-5 | r8/α8 | 1e-4 | 1 | 4 | 組內 std |
  | R1(平衡) | 1e-4 | r16/α32 | 1e-4 | 1 | 8 | 組內 std |
  | R2(對齊論文) | 3e-4 | r32/α64 | 1e-3 | 8 | 39 | 組內置中、除以 batch 原始 std |

  R0 / R1 取樣 50 / 40 步,R2 取樣 40 步。R2 每次更新的 NFE 約是 R0 的 20 倍(1,280 + 3,744 vs 200 + 48)。這不是嚴格重現。
- **Codex 的進階數學**:
  - Adaptive λ:需要獨立的代理方向,否則在沒有訊號的情境也會出現假增益;
  - Body-preserving 條件:bᵀPt < 0;
  - Reliability:換 offset 重算後,約 50% / 37% 的差值變異仍保留;
  - Advantage clipping 飽和比例:A = 2 / 3 / 5 時為 12.05% / 2.91% / 0.43%。

### 3.3 真正跑的實驗
- Phase A:A6 / A5 延長到 2560 首、DDPO lr 1e-4 / 3e-4 篩選(lane 0 與 1/2)。
- Phase B:每個 seed 跑 A3 / A6 / A6_perm,2560 首,300 個開發評估 prompt。
- Lane 0 在安全邊界暫停(job 1424),重生 320 首 2560 首音訊,重新部署為 job 1429。
- R2-A3 / R2-A6 640。
- Matched gradient pilot。
- A8 pilot 640(單 seed)。
- 叢集 CPU 跑 Audiobox(全曲與分段)與 CLAP。
- 筆電 RTX 4050 跑 RM 邊界探針。

### 3.4 結果
- **Phase A(validation)**:
  - A6 − A3:1280 首 +0.097 / +0.162 / +0.174;2560 首 +0.061 / +0.063 / +0.045(三個 seed)。
  - 開發評估 2560 首平均 +0.042(p = 0.5)。
  - 尾段 24–29 秒:base −1.59、A3 −1.03、A6 +0.03。
  - **A5 在 2560 首崩潰**:參考偏差 2.25,validation −0.98,test −1.03。
  - DDPO lr 3e-4:validation +0.031、KL 7.1e-4,部分通過(G3)。
  - type-2 衰減被拒(G4)。
  - A6 的參考偏差在 2560 首時約是 A3 的 10 倍。
- **Phase B(7 seed,21:30 凍結)**:
  - A6 − A3 全曲 +0.0363 [−0.0073, +0.0798],p = 0.078;
  - 前 24 秒 −0.1658 [−0.1959, −0.1358](0/7);
  - 最後 6 秒 +0.8447 [+0.7357, +0.9536](7/7);
  - A6 − A6_perm +0.1288 [+0.0688, +0.1889](4/4);
  - A3 − base +0.2464 [+0.2101, +0.2826]。
  - 主體落後在 1280 → 2560 首之間才出現。640 首(4 seed)時前 24 秒 +0.018 [+0.004, +0.031]。
- **音訊重生**:A6 2560 首**完全不收尾**,其他模型約在 26.5–28 秒淡出。
- **Audiobox**:
  - A6 − A3 PQ −0.42 / −0.38(2 seed);A6 − base −0.25;
  - 只評前 24 秒時,PQ −0.30、CE 約 −0.58。
- **R2**:
  - R2-A3 在 224 首時訓練 reward +0.56,第 12 輪被參考偏差保護中止(0.0553);
  - R2-A6 第 10 輪中止(最近 5 輪參考偏差平均 0.139),訓練 reward 從 +0.40 掉到 −1.17;
  - Rubric 1280 沒有跑。
- **Matched gradient pilot 失敗**:CPU 上的梯度被指定給 CUDA 參數,第一次更新就出錯,沒有任何梯度數據。
- **A8 pilot(s42,validation 24 首,單 seed,沒有 CI)**:
  - R − base +0.058;同預算 A3 +0.008、A7 +0.009、B1 +0.006。
- **RM 邊界探針**:第 18–23 秒看得到結尾內容,約 20–25% 的 A6 主體差來自這個洩漏;平移 3–5 秒會讓逐秒分數改變約 0.2。
- **Codex 稽核(14:32 快照)**:
  - 6 seed A6 − A3 +0.03625 [−0.01788, +0.09039];主體 −0.167、尾段 +0.851;CLAP −0.01456;
  - A6 − A6_perm +0.146(n = 3);
  - 找到評估快取簽章 bug 與 Rubric gate bug。實際污染:無,22/22 個長程 label 吻合。
- **交接之後**(Claude 代 Codex 完成項目,私有 repo commit 3a7abdf):9 seed A6 − A3 +0.028(Holm 0.109);A6 − A6_perm 6 seed +0.113。

### 3.5 被否證或撤回
- **「A6 優於 A3」不再是方法主張**:在目前的 RM 下,它的意思是「A6 學會不收尾,避開 RM 對結尾的扣分」。
- **「A6 的尾段改善就是品質改善」不被支持**:Audiobox 與 CLAP 都沒有改善,Audiobox 反而退步。
- **命題 9 改為 9′**:原式分母有誤(使用者指出)。修正後的推論是:A7 − B1 的不穩定模態從第一個 80 次更新起就以固定倍率成長(每 80 次 ×15–27)。SGD 純量模型預測的 (1 − d) 減速沒有出現,這部分不成立。
- type-2 old-policy 衰減被拒。

### 3.6 方向為什麼改變
- 增益全部集中在 RM 對結尾靜音 / 淡出的重扣,而且伴隨獨立品質下降。
- 主指標改成主體 RM(0–23 秒)、Audiobox、盲聽;全曲 RM 只當訓練目標的紀錄。
- 提出 A6 早停 / λ 退火的假說,證據等級 F,需要使用者同意。
- Claude 的 token 用完,22:45 交接給 Codex(READY_FOR_HANDOFF)。Codex 在 22:57 依使用者指示取消 blitz v2(1392–1395)。

### 3.7 執行者
- Claude:主執行到 22:45。12:00–22:00 有多個平行 session:rubric、a8、grad-diag、eval-ext、math。
- Codex:唯讀稽核 → 22:45 接手。私有 repo commit 99d32cc(CUDA AdamW replay 修正)、a5b15f5(matched scalar / permutation),以及公開 7cf14bc。
- 使用者:發現命題 9 的分母錯誤;下令取消 blitz v2。

### 3.8 來源
- 公開 a46d1f0 `notes/temporal_nft_report_2026-12-12.md`(§1、§2、§3、§5、§7.4、§11);公開 7cf14bc。
- 私有 repo commit 89da052、84af537(temporal Flow-GRPO 修正)、ffa57ff(A8)、0f36df9(Rubric)、c74ddbd、0282711(交接)、99d32cc、a5b15f5、3a7abdf。
- 私有文件(未公開):外部審查回應 v2 計畫、Rubric 校準、研究狀態日誌、Claude→Codex 交接檔、交接狀態、Codex 獨立稽核與進階數學摘要、12/12 10:00 與 22:00 進度報告。

---

## 4. 12/13(日):λ 排程與 RM 尾段偏差

### 4.1 當時的假說
- 在 A6 尾段飽和之後把 λ 調小(切換或退火),可以保住尾段增益,又不傷主體。
- Codex 的教授更新另提:尾段 RM 有可量化的偏差,不是品質訊號。

### 4.2 設計的方法
- **λ 排程**:`lambda_schedule` {mode, knots},可安全重啟(私有 repo commit c015f9d,02:14;公開 b41bc70)。
- **s50 switch**:在 640 首時把 A6 切到 λ 較小的設定。
- **Bounded λ schedules 與 matched-strength controls**(公開 6f61977)。
- **Synthetic microbatch replay**(公開 1e55a97)。
- **Claude 本機 overnight**:建議退火 knots [[260, 1], [340, 0]]。採用 Codex 的 c015f9d 格式,Claude 自己的 patch 作廢。
- **Claude 本機 Phase II**:
  - 訓練 reward 的尾段權重 0.25(W1′:w* = 0.18–0.28);
  - λ 下限 0.25(學校 CPU 叢集 MC);
  - 位置正規化 P0;
  - Adam drift 推導(R2)。
- **Claude 本機 Phase III**:
  - pooled std(有效 λ 膨脹 κ = ν/(ν − 1));
  - `local_only` 尾段局部縮放;
  - 加權投影;
  - 不建議每批 adaptive λ。

### 4.3 真正跑的實驗
- **GPU(Codex 排程)**:
  - matched six(job 1440 / 1445);
  - 低 LR R2 A3 / A6(各 320 首);
  - R1 A6;
  - s50 switch(job 1448,640 → 1280);
  - Phase B 繼續收 seed(到 12 seed);
  - 9 seed 的 640 → 2560 首比較。
- **Claude 筆電(RTX 4050)與學校 CPU 叢集**:
  - 尾段 RM 反事實(白噪音、粉紅噪音、嗡聲);
  - MuQ 評估;
  - 合成環境;
  - MC。
  - 沒有碰實驗室 GPU、正式 ledger 或 `frozen_candidate_list`。

### 4.4 結果
- **Matched six**:對齊項的訊號 / 變異比 0.0370,其中 69.6% 來自單一組。
- **低 LR R2 通過**:參考偏差 A3 0.00219、A6 0.00500。
  - PQ A6 − A3:高 LR R2 時 −1.393,低 LR R2 時 −0.118。
  - R1 A6 被安全中止。
- **s50 switch(評到 1280 首)**:
  - switch − fixed A6:尾段 RM −0.543;前 24 秒 PQ −0.125 [−0.286, +0.015];
  - fixed A6 − A3:前 24 秒 PQ +0.195 [+0.025, +0.377]。
  - 判定不延長。
- **Phase B 進度**:
  - 10 seed +0.0276(Holm 0.0762);
  - 11 seed +0.0275(Holm 0.0508);
  - **12 seed +0.0312 [+0.0042, +0.0582](Holm 0.0254)**;
  - A6 − perm 9 seed +0.114(Holm 0.0078);
  - 中央 CLAP −0.0155,10/10 seed 為負;
  - 尾段權重的交叉點 0.1721:用較低的尾段權重重新加權時,A6 − A3 在這裡翻號。
- **9 seed、640 → 2560 首**:前段 RM 的變化,A3 +0.180,A6 −0.006。
- **Claude overnight(本機)**:
  - 尾段 RM 近似「有沒有聲音」偵測器:噪音也加分 +0.66 至 +1.25;
  - A6 − A3 主體差先升到 +0.084,最後是 −0.112;
  - 參考偏差成長 ×39–90;
  - dev_x4 觸發 8/8。
- **Claude Phase II**:
  - MuQ A6 − A3(2560 首,合併)−0.0354;
  - 尾段權重 0.25 讓可被利用的尾段分數下降 62%;
  - 獨立驗收抓到兩個數學錯誤(W1′ 交叉項、L1 的人為產物),已修正。
- **Claude Phase III**:
  - pooled std:群組 std 的 κ = 1.5,pooled(B = 8)為 1.0435;真實 reward 1,104 組,local 超額峰度 43 → 4–7,λ = 1 的飽和比例減半。
  - 合成:A3_pool 比 A3 高 0.005–0.008(SYNTHETIC);
  - 退火到 0 在無偏環境也會掉 0.007–0.025;下限 0.25 只掉 0.002–0.006(SYNTHETIC);
  - 每批 plug-in λ̂ 的 10–90% 區間橫跨 0.01–1,25–57% 卡在 1;
  - 「Adam 放大局部偏差」被否證:SGD ×2.64 > Adam ×1.66。

### 4.5 被否證或撤回
- s50 switch 沒有帶來品質改善,不延長。
- Phase II 的「L1:λ ≈ 0.5 最好」撤回(人為產物);W1′ 的最佳尾段權重由 0.30 改為 0.18–0.28。
- 「Adam 放大局部偏差」被否證。
- 每批 adaptive λ 不被支持:選不出 λ,而且偏向代理目標。

### 4.6 方向為什麼改變
- λ 排程的結果顯示,只調強度沒辦法同時保住尾段增益與主體品質。
- 本機證據顯示尾段 RM 會被「有聲音」直接滿足。問題重心從「credit 能不能讓 RM 上升」轉向「RM 尾段偏差 + A6 的更新幅度」,也就是 12/14 的 RM robustness 計畫。
- Codex 設了遠端 cron(23:06),之後交回 Claude 維護。

### 4.7 執行者
- Codex:正式執行者。私有 repo commit c015f9d … 0bba401(23:32)與公開 b41bc70、1e55a97、6f61977、49e201c 都沒有 Claude trailer,歸屬是推定,見第 8 節。
- Claude:只在本機做研究,交付唯讀文件。公開 47f2690(12:58,研究分支,draft PR #2)、cba6b54(23:08)。
- 使用者:指定研究分支。

### 4.8 來源
- 公開 b41bc70、1e55a97、6f61977;公開 49e201c `notes/temporal_nft_research_index.md`。
- 研究分支 47f2690:
  - `research/local_2026-12-13/overnight/OVERNIGHT_RESULTS.md`、`OVERNIGHT_LOCAL_RESEARCH_REPORT.md`;
  - `research/local_2026-12-13/phase2/LOCAL_PHASE2_RESULTS.md`、`phase2/math/MATH_PHASE2.md`、`phase2/math/P0_position_normalization.md`、`phase2/verification/PHASE2_INDEPENDENT_VERIFICATION.md`。
- 研究分支 cba6b54:
  - `research/local_2026-12-13/phase3/HANDOFF_P3_TO_CODEX.md`;
  - `phase3/results/POOLED_STD.md`、`phase3/results/SYNTH_RESULTS.md`、`phase3/results/mc/ADAPTIVE_LAMBDA.md`、`phase3/results/REAL_GRADIENTS.md`;
  - `phase3/patches/WEIGHTED_PROJECTION.md`、`phase3/patches/REWARD_TIME_WEIGHTS_V2.md`。
- 私有 repo commit c015f9d、2faead6(Phase II 整合)、0bba401。
- 私有文件(未公開):研究狀態日誌(Codex 條目)、λ 強度排程說明、s50 切換說明、matched gradient six、Phase B 尾段敏感度、低 token 運作紀錄、Codex 12/13 晚報。

---

## 5. 12/14(一):機制拆解(尾段 reward、更新幅度、局部梯度)

### 5.1 當時的假說
- **H1(尾段 reward 被利用)**:A6 的品質下降來自它利用 RM 對尾段的偏差。把尾段 reward 換成主體平均(R0-body),PQ 應該回來。
- **H2(更新幅度 / drift)**:A6 的參考偏差約是 A3 的 10 倍。把 drift 對齊,品質應該回來。
- **H-loc(局部梯度衝突)**:尾段 credit 的梯度和主體品質的梯度方向衝突。
- **P2**:A6 的局部項期望為 0,因此 A6 只是 A3 的 control variate。

### 5.2 設計的方法
- **RM robustness 理論**:
  - RB2:E[A6] = (1 − λ)E[A3] + λ·tr J;
  - RB3-V:相關 minimax;
  - RB4:minimax control variate;
  - RB5:噪聲相關;
  - RB6:演算法選擇;
  - RB7:重尾;
  - RB8:多樣性;
  - H-loc 檢定。
- **Phase IV**(12/14 00:00 交付):
  - C1 BLT:Band-Limited Temporal credit,帶寬隨 noise level 變化;
  - C2 BATC:Bias-Aware Temporal Credit;
  - C3 GDC:Geometry-Corrected Double Centering;
  - U1:二次型類中不存在 UMVQUE;
  - minimax CV。
- **R0-body 因子實驗**:2×2,{A3, A6} × {原始 reward, R0-body}。R0-body 是在 credit 之前,把第 25–30 秒的逐秒 reward 換成主體平均。
- **T3 drift matching**:
  - DMA6:降低 lr,讓 A6 的偏離等於 A3 的偏離 ε;
  - PDA6:用 dual 控制的參考係數(dual_reference_v2)。
- **TTR(時間信任域,M2)**:
  - PD3A6:p = 1,全域懲罰;
  - M23A6:p = 2,只約束時間偏離。
- **多目標離線分析**:R1 = MGDA;R2 = robust soft-min。
- **E5**:合成的 bias-amplification 檢驗。

### 5.3 真正跑的實驗
- **Controller 修復與擴充**(after10 controller,單一正式提交者,每 10 分鐘 cron):
  - phase 1–2:修好 USER 變數與整台 idle 判斷兩個 bug。job 1468–1470 因缺 USER 變數失敗,重試 1471(A1)與 1472(A2 smoke PASS,KL 0.00095)。
  - phase 3:加獨立審查 gate、預算 1650、DDPO LR 篩選。
  - phase 4–5:D1、D1-ext。
  - phase 6:長訓練配對 s43 / s44(RTX 5090 節點)。
  - phase 7:D1-ext 用 A6 2560 首的 checkpoint。
  - phase 8:因子實驗 + D1b。
  - phase 9:T3 s42。
  - phase 10:s46 複製(使用者 17:50 指示「用好用滿」)。
  - phase 11:量測 job 1486(真正的 A0 panel)。
  - phase 12:排位。
  - phase 13:12/15 00:05 部署 TTR 配對,上限 3765。
- **Codex 標準評估**:job 1461 / 1462 / 1467(FADtk);A1 接續;post-10 佇列;遠端關機交接(1450)。
- **長訓練配對**:s43 PASS;s44 為 job 1489。
- **D1b**:兩個 job 都 PASS。

### 5.4 結果
- **Phase B 20 seed(Codex,資料截止 12/14 07:30 / 09:00)**:
  - A6 − A3 +0.0261 [+0.0030, +0.0491](Holm 0.02913);
  - A6 − perm 17 seed +0.1040 [+0.0828, +0.1252](Holm 0.00003);
  - perm − A3 −0.0808 [−0.0984, −0.0631]。
- **標準化基準(2560 首)**:A6 多樣性 −30%;FD-MERT 13(其他 1–3);PQ −0.25。
- **RM_ROBUSTNESS**:A6 的「取消淡出」比例 88–93%。
- **UPDATE_SCALE**:A6 / A3 參考偏差 10.8× [8.9, 12.9]。
- **D1-ext**:
  - P2 不成立:局部項 L 的期望不為 0,所以 A6 不是 control variate;
  - 平均梯度的顯著性:A3 p = 0.19,A6 p = 0.003。
- **D1b**:PQ 與 RM 尾段的梯度 cosine 0.992,H-loc 沒有得到支持。
- **R1 MGDA**:無法估計或退化。**R2 soft-min**:負面。
- **E5 合成**:P1–P3 成立,E5-M 失敗。
- **開發 panel 總表(DEV_PANEL_ATLAS)**:
  - A1(DDPO lr 3e-4)− A3 PQ +0.28 [+0.15, +0.43];
  - A6 lr 4e-5 / 640 PQ −0.33;
  - 退火 2560 vs A6:R −0.006;
  - switch 2560 − A3:R −0.035。
- **量測 job 1486(固定狀態)**:
  - A6 / A3 = 9.72× [8.70, 10.89],其中 78% 在最後 5 秒;
  - A6 − A0 PQ:s42 −0.220 [−0.398, −0.035];s46 −0.470 [−0.769, −0.130];
  - A3 − A0 PQ:s42 −0.098 [−0.271, +0.080];s46 +0.007 [−0.134, +0.157]。
- **時間剖面**:尾 5 秒偏離指標 T5,A6 0.735、A3 0.346。
- **因子實驗 s46 job 1482**:R0A6 − A6 PQ +0.56。完整結果見 12/15。
- **長訓練配對 A6 − A3 PQ**:s43 −0.298 [−0.562, −0.062];s44 −0.176 [−0.473, +0.134]。

### 5.5 被否證或撤回
- D1(n = 6)的「尾段抵消」與「SNR 太高」的說法被 D1-ext 撤回。
- P2「A6 是 control variate」被否證。
- H-loc 沒有得到支持。
- MGDA 無法估計;soft-min 負面。
- Phase IV 的 W1、E4「沒有 UMVUE 的反例」、E8、E9、G1 都被 Codex 的獨立審查限縮或撤回。E4 改成只在二次型類證明沒有 UMVQUE(U1)。
- 合成的一階 pooling 最佳公式(E6-ρ*)被 MC 否證。
- M2 v1 被審查拒絕(REJECTED)。
- PDA6 s46 的 controller 過衝:c 從 15 衝到 138,凍結在 0.32ε,沒有對齊到目標偏離。

### 5.6 方向為什麼改變
- R0-body 讓 A6 的 PQ 回來(+0.56),而 D1b 沒有支持局部梯度衝突。所以問題主要在 reward 的尾段,以及 A6 在尾段的大幅偏離,不在 credit 的梯度方向本身。
- 主線改成 M2 時間信任域:只約束尾段 / 時間偏離,保留 A6 的時間 credit。
- 使用者 23:10 加了 600 GPU 分鐘,授權 M2 主線、自主加 seed 與停分支規則,並同意由獨立 Claude 審查放行。

### 5.7 執行者
- Claude:controller 修復與擴充、所有分析、預註冊與獨立審查流程。
- Codex:標準評估、A1 接續、post-10 佇列、遠端關機交接。
- 使用者:多次加預算(1650 → … → 3165 → 3765)、17:50 下令「用好用滿」、23:10 授權 M2。

### 5.8 來源
- 公開 be00f16:
  - `research/local_2026-12-14/evaluation/EVALUATION_PROTOCOL.md`、`evaluation/METRIC_RELIABILITY.md`、`evaluation/review/BASELINE_FAIRNESS_REVIEW.md`;
  - `research/local_2026-12-14/phase4/HANDOFF_P4_TO_CODEX.md`、`phase4/ORIGINAL_METHOD_CANDIDATES.md`、`phase4/NOVELTY_AUDIT.md`、`phase4/math/MATH_PHASE4.md`、`phase4/results/MC_MINIMAX_CV.md`;
  - `research/local_2026-12-14/rm_robustness/RM_ROBUSTNESS.md`;
  - `research/local_2026-12-14/CONTROLLER_MAINTENANCE_2026-12-14.md`。
- 公開 a696411:
  - `research/local_2026-12-14/AGENT_HANDOFF_2026-12-14.md`;
  - `evaluation/BENCHMARK_2560_RESULTS.md`;
  - `fairness_panel/DEV_PANEL_ATLAS.md`;
  - `real_gradient_d1/D1_RESULTS.md`、`real_gradient_d1/D1X_RESULTS.md`;
  - `rm_robustness/update_scale/UPDATE_SCALE.md`、`rm_robustness/update_scale/T3_PREREG.md`、`rm_robustness/FACTORIAL_PREREG.md`、`rm_robustness/E5_BA_PREREG.md`、`rm_robustness/RB3V_CORRELATED_MINIMAX.md` 至 `RB8_DIVERSITY.md`;
  - `rm_robustness/mo_offline/R1_RESULTS.md`。
- 公開 fa2d292(12/15 14:10 推送):`research/local_2026-12-14/real_gradient_d1/D1B_RESULTS.md` 與 `code/d1b_*.py`、`results/d1b_*.json`。
- 公開於 fa2d292 與本次里程碑 commit(`research/local_2026-12-14/rm_robustness/`):量測結果 `MEASUREMENT_RESULTS.md`、時間剖面 `TEMPORAL_PROFILE_RESULTS.md`、時間信任域 `TEMPORAL_TRUST_REGION.md`、TTR 方法與配對預註冊 `ttr/`;controller 變更紀錄只公開摘要 `research/local_2026-12-14/CONTROLLER_MAINTENANCE_2026-12-14.md`。
- 私有文件(未公開):12/14 12:00 報告、Codex 標準評估與基線說明、Codex 對 Phase IV 的獨立審查、controller 程式與完整變更紀錄、12/14 Codex 教授會議報告。

---

## 6. 12/15(二):時間信任域配對與統合

### 6.1 當時的假說
- 時間信任域(M23A6)只約束時間偏離,可以保住 A6 的時間 credit,又不傷 PQ。對照是全域懲罰的 PD3A6。
- DDPO(A1)在 PQ 上可能是強基線。

### 6.2 設計的方法
- TTR 配對:PD3A6(p = 1)vs M23A6(p = 2),controller v3。
- DDPO s46 預註冊。
- 4 seed 隨機效果統合(DerSimonian–Laird)。
- 學校 CPU 叢集預註冊 S1–S3:
  - S1:穩健的 clip 層級估計量;
  - S2:位置基準 credit;
  - S3:Adam toy。
- 實驗室 CPU:CLAP 2×2(兩種 CLAP × 兩條前處理)、結尾分析。
- 盲聽素材包。

### 6.3 真正跑的實驗
- **TTR**:job 1493(PD3A6)、1494(M23A6),12:47 起執行中。**結果待完成**。
- **DDPO s46**(phase 15,05:33Z 部署)。**結果待完成**。
- 本機與 CPU:
  - 細時間剖面(Audiobox);
  - 分窗 PQ;
  - 統合分析;
  - S1–S3;
  - CLAP 2×2。

### 6.4 結果
- **s46 因子實驗(完整)**:
  - 交互作用 I_PQ = +0.523 [+0.301, +0.751];
  - R0A6:PQ 7.70,RM 相對 A0 +0.41;
  - R0A3 − A3 PQ +0.041 [−0.058, +0.142];
  - R0A6 − A3 PQ +0.087 [−0.038, +0.227]。
- **T3 s46**:
  - DMA6 偏離 1.02ε,PQ − A3 −0.081 [−0.126, −0.036],判定「不確定」,回收 83% 的 PQ 差;
  - PDA6 沒有對齊到目標偏離(0.32ε),PQ − A3 −0.012 [−0.132, +0.107]。
- **Seed-42 基準**:
  - DDPO lr 3e-4 − A0 PQ +0.18 [+0.04, +0.32],Holm 後不顯著;
  - DDPO lr 6e-4(1280 首)− A3:PQ +0.326 [+0.177, +0.487],多樣性 −0.093 [−0.143, −0.043](p = 0.0013);
  - A6 − A0 PQ −0.22。
- **4 seed 統合**:A6 − A3 PQ −0.27 [−0.43, −0.10],τ = 0.11。各 seed:s42 −0.12、s43 −0.30、s44 −0.18、s46 −0.48。
- **細時間剖面**:RM 對淡出扣 −5.36 個主體 SD,Audiobox PQ 對淡出 +0.16。
- **分窗 PQ(s46)**:A6 在三個窗都較低,−0.42 / −0.37 / −0.63。
- **Adam 恢復步數**:更正為約 1010 次更新(13:00 版是 739)。
- **CPU 叢集 S1–S3**:
  - **S1(唯一的確認性檢定)**:成立。非 A6 類 arm 上,τ(body24, PQ) − τ(mean, PQ) = +0.061 [+0.010, +0.112]。
    - 但只靠 F46(+0.125);F42 是 −0.004。
    - 兩者的絕對 τ 都不能和 0 區分。
    - 探索性結果:mean 估計量在 3/4 個 seed 與 PQ 的方向相反;body24 / median / trim10 / posstd 4/4 同號;CVaR20 是 0/4。
  - **S2**:A6 雙重置中 credit 有 74% 的 L2 質量落在第 25–30 秒(均勻分布是 20%)。位置基準 credit 只降到 64%,與淡出的 |ρ| 沒有降低(+0.44 → +0.47),所以 S2-H 不支持。只有 R0-body 輸入能讓尾段 credit 依構造歸零。
  - **S3(toy)**:F(640) = 11.45 [11.44, 11.47];√F = 2 在第 1417 次更新;同總能量下,懲罰係數漸升只改變 +2.6%。
- **CLAP 2×2(實驗室 CPU)**:
  - 兩種 CLAP 在 clip 層級的 Pearson 相關約 0.72;
  - s46 A3 − A0 中央窗:叢集 music CLAP −0.038 [−0.061, −0.018],sidecar CLAP −0.009 [−0.025, +0.008];
  - 重現誤差:music 最大 |Δ| 約 3e-7。
- **盲聽素材包**:已備好,還沒有真人資料。
- **資源**:禮讓規則讓 GPU 閒置約 10 小時(18:26Z–04:47Z)。12:37 使用者決定「先搶先贏」(phase 14)。

### 6.5 被否證或撤回
- 位置基準 credit(S2-H)不被支持。
- 「DMA6 可以完全消除 PQ 差」不成立:回收 83%,CI 不含 0。
- PDA6 的 dual 控制在 s46 沒有收斂到目標。
- 13:00 版報告的兩個錯誤已修正:Adam 恢復步數 739(改為約 1010);第二種 CLAP 的名稱(見第 7 節)。

### 6.6 方向為什麼改變
- 4 seed 統合確認 A6 − A3 的 PQ 為負,而 R0-body 與 drift 對齊都能回收大部分。所以主線維持「時間信任域 + 處理尾段 reward」。
- GPU 閒置的教訓讓排程政策改為先搶先贏。
- TTR 結果出來之前,不對 M23A6 下結論。

### 6.7 執行者
- Claude:分析、報告、預註冊、controller phase 14–15。
- 使用者:資源政策決策(12:37)。

### 6.8 來源
- 公開 fa2d292(12/15 14:10 推送),位於 `research/local_2026-12-15/reports/`:
  - `EVENING_REPORT_2026-12-15_v2_1500.tex`(與同名 PDF);
  - `MEETING_BRIEF_2026-12-15.md`;
  - `RESOURCE_ALLOCATION_2026-12-15.md`。
- 同一 commit fa2d292 也公開了(位於 `research/local_2026-12-14/rm_robustness/`):s46 因子實驗完整結果 `FACTORIAL_RESULTS_S46_FULL.md`、量測 `MEASUREMENT_RESULTS.md`、T3 s46 結果 `update_scale/T3_S46_RESULTS.md`、細時間剖面 `benchmark/FINE_PROFILE_RESULTS.md`、DDPO s46 預註冊 `ddpo_s46/DDPO_S46_PREREG.md`、TTR 配對預註冊 `ttr/TTR_PAIR_PREREG.md`、CPU 叢集離線研究 `a12_research/RESULTS.md`、實驗室 CPU 分析 `lab_cpu_1215/RESULTS.md`。仍私有：controller 程式、launcher、試聽包、clip 清單。
  (原列「私有文件」一行由整合者於 14:15 依實際推送內容更新。)

---

## 7. 來源衝突與更正(新舊並列)

| # | 項目 | 較舊的說法(來源) | 較新的說法(來源) | 判斷 |
|---|---|---|---|---|
| 1 | s50 線性退火到 0.25(2560 首)的比較基準 | 「對 A3:RM −0.0062、CLAP +0.0054」(私有文件:12/14 早上 Codex 教授會議報告) | 同一組數字標為「− A6 2560」;逐臂表也支持 −A6(若是 −A3,應為 RM −0.010、CLAP 0.000)(公開 a696411 `fairness_panel/DEV_PANEL_ATLAS.md`) | 採較新的版本。疑似 panel 槽位名稱標錯:彙總表的處理臂一律叫「A6」,例如 A1 那一組也標成 A6 − A3 |
| 2 | DMA6 的 lr | T3 v1 5e-6 → rev 2 的 seed 42 為 6.3e-6(公開 a696411 `AGENT_HANDOFF_2026-12-14.md`) | s46 為 4.9e-6(12/15 晚報 v2) | 不是真的衝突:lr 依版本與 seed 校準,兩個值都對 |
| 3 | 第二種 CLAP 的名稱與數值 | 13:00 版把它叫 larger_clap_general | 15:00 版改成叢集上的 laion_clap music checkpoint;sidecar 是 clap-htsat-unfused | 採較新的名稱。另外兩種 CLAP 本來就不同:s46 A3 − A0 中央窗,music −0.038(顯著),sidecar −0.009(不顯著),兩個都報 |
| 4 | Adam 恢復步數 | 739(12/15 13:00 版) | 約 1010(12/15 15:00 版) | 採較新的版本 |
| 5 | Phase IV 的 W1 / E4 / E8 / E9 / G1 | Claude 自查判定成立(12/14 00:00) | Codex 獨立審查限縮或撤回;E4 改成 U1(二次型類沒有 UMVQUE),全體無偏估計量的 UMVUE 仍是開放問題 | 採較新的版本 |
| 6 | 真實梯度 D1(n = 6) | 尾段抵消、SNR 太高 | D1-ext 撤回;P2 不成立 | 採較新的版本 |
| 7 | Phase II 的 L1 / W1′ | λ ≈ 0.5 最好;w* = 0.30 | L1 撤回(人為產物);w* = 0.18–0.28 | 採較新的版本(獨立驗收後) |
| 8 | Phase IV 的 p4lr run 數 | docstring 寫 90 | 實際跑 60 | 以 60 為準 |
| 9 | A6 − A3 的 PQ | 12/12:−0.42 / −0.38(2 seed,重生 2560 首音訊,公開 a46d1f0 §5.1) | 12/15:各 seed s42 −0.12、s43 −0.30、s44 −0.18、s46 −0.48,統合 −0.27 | 方向一致,大小不同。12/12 那兩個數字對應哪兩個 seed、評估子集是否相同,在已讀的來源裡查不到(第 8 節)。以 12/15 的統合為準 |
| 10 | A6 / A3 的參考偏差倍數 | 9–27×(12/12,最後 40 次更新的 training log);約 10×(Phase A) | 10.8× [8.9, 12.9](UPDATE_SCALE);9.72× [8.70, 10.89](固定狀態量測) | 定義不同(訓練中最大值 / 平均值 / 固定狀態),不算衝突;引用時要寫出是哪一種定義 |
| 11 | 命題 9 | 原始線性化式 | 命題 9′(使用者指出分母錯誤,sympy 驗證) | 採較新的版本 |
| 12 | A6 更新方向的一致性 | 12/12:「A6 讓更新方向更一致」,支持(自身軌跡) | 12/14:整體 SNR 沒有增加;s45 A6 梯度重疊高於時間置換的組數,初始 5/6,2560 首後 2/6(Codex);Phase IV G1 晚期 checkpoint 也是 2/6 | 較新的結果限縮了舊說法:一致性的優勢到 2560 首時大致消失 |

---

## 8. 無法查證與待完成

### 8.1 無法查證(共 9 項)
1. **無法查證**:週末原排程 job 1354–1363 的最終處置(取消、被 1364–1383 取代、還是跑完)。已讀的修復紀錄只寫了 DDPO job 的替換。
2. **無法查證**:週末報告 job 1383 的實際產出內容。
3. **無法查證**:12/11–12/12 的 DDPO lr 1e-4(160 次更新)篩選的 validation 數字。已讀的來源只有 lr 3e-4 的 +0.031。
4. **無法查證**:12/13 Codex 訓練效率分析的具體數字(該文件未讀)。
5. **無法查證**:12/13 Codex 低 token 批次(15:27 / 18:13)的完整項目清單。
6. **無法查證**:12/12 報告中 Audiobox A6 − A3 PQ −0.42 / −0.38 對應的 seed 編號與評估子集。
7. **無法查證**:Phase IV 合成 50 runs(Phase III 完成後由脫離 session 的 waiter 自動執行)的最終數字。
8. **無法查證**:RB3-V、RB4、RB5、RB6、RB7、RB8 各自的數值結論(只確認了文件存在與主題,沒有逐一核對)。
9. **無法查證**:沒有 co-author trailer 的 commit 的 agent 歸屬,目前是依文件推定。包括私有 repo commit 8468c38 … 85fe719,判為 Codex;以及 12/12 22:45 之後的私有 / 公開 commit,判為 Codex。

### 8.2 待完成(不計入上述數字)
- TTR 配對 PD3A6 / M23A6(job 1493 / 1494)。
- DDPO s46(phase 15)。
- 盲聽,需要真人聽者。
- seed 42 的因子實驗(沒有跑)。
- 用 `frozen_candidate_list` 做最終確認(仍凍結)。
- 12/15 文件的獨立審查與公開同步。
- TH(C3)從未上 GPU:blitz v2 先 hold,12/12 22:57 取消。


---

<!-- Part III · 方法與數學 · METHODS.md -->

# METHODS:方法與數學(累積里程碑,2026-12-15)

> 這份文件整理本專案到 2026-12-15 為止用過、提出過或否決過的全部方法與數學。每一項都寫出:原始問題、公式、實作位置、與前一代的差異、假設、真實實驗結果(含絕對數字、CI 與來源)、失敗原因或限制,以及是否值得繼續。
>
> 寫法原則:**公式以程式為準**(讀過 `temporal_nft/tnft/credit.py`、`objective.py`、`ddpo.py`、`temporal_nft/scripts/train.py`、`scripts/ddpo_train.py`、`scripts/credit_assignment.py` 與時間信任域包裝程式);來源沒有的東西寫「資料不足」或「本專案未探索」,不補猜。

## 讀法

### 證據標籤

每個主張後面都有一個標籤:

| 標籤 | 意義 |
|---|---|
| 【已證明(數學)】 | 有完整證明,或是程式中的精確恆等式(通常另有數值核對)。成立範圍限於所寫的假設。 |
| 【理論假說】 | 推論、模型預測或解釋,沒有直接實驗支持;或只有相關、沒有因果。 |
| 【TOY 模擬】 | 合成環境、Monte Carlo 或玩具模型;不是 ACE-Step。 |
| 【REAL GPU 實驗】 | 真實 ACE-Step 1.5 LoRA 的訓練、生成或量測。對這些真實產物所做的 CPU 離線分析(重播真實 reward、對真實音檔做反事實編輯、統計檢定)也歸在這一類,並註明「離線」。 |

### 路徑慣例

- 程式路徑都相對於公開 repo 根目錄。`temporal_nft/` 是 Temporal DiffusionNFT 的公開副本;`scripts/`、`rm/` 是早期 DDPO 與 RM 程式;研究文件在 `research/local_2026-12-13/`(Phase II/III、overnight)、`research/local_2026-12-14/`(Phase IV、RM robustness、時間信任域、real gradient D1)與 `research/local_2026-12-15/`(12/15 報告)。下文把 `research/local_2026-12-14/rm_robustness/` 簡寫為 `rm_robustness/`。
- 標「私有 repo」的程式不在公開 repo(例如含叢集路徑的 launcher、時間信任域訓練包裝 `<private>/ttr_train.py`、組員的逐秒 RM 訓練程式 `<private>/reward_model/`)。
- 12/14 晚間的分析文件(`rm_robustness/TEMPORAL_TRUST_REGION.md`、`rm_robustness/TEMPORAL_PROFILE_RESULTS.md`)已隨本次里程碑一起公開在 `research/local_2026-12-14/rm_robustness/`。
- 最終確認集一律稱 **frozen_candidate_list**。本文所有實驗都沒有讀取或使用它。

### 共同記號

| 記號 | 意義 |
|---|---|
| $i=1,\dots,G$ | 同一個 prompt 的 $G$ 個樣本(正式設定 $G=4$) |
| $t=1,\dots,T$ | 秒(credit bin);30 秒音樂 $T=30$。**數學式用 1 起算,程式是 0 起算** |
| $f$、$F$、$C$ | latent frame、frame 數($F=750$,每秒 25 frame)、channel 數($C=64$) |
| $t(f)$、$n_t$、$a_t$ | frame 所屬的秒、第 $t$ 秒的 frame 數、$a_t=n_t/F$(正式設定每秒 25 frame,$a_t=1/30$) |
| $m_{it}$、$q_{it}$ | 有效遮罩、正規化時間質量 $q_{it}=m_{it}M_{it}/\sum_s m_{is}M_{is}$($M$ 為 frame 質量) |
| $r_{it}$ | 逐秒 reward(RM 輸出) |
| $R_i=\sum_t q_{it}r_{it}$ | 整首(clip-level)reward |
| $\sigma=\mathrm{std}_i(R_i)$ | **母體**標準差(`unbiased=False`);$\tilde\sigma=\sigma+10^{-4}$ |
| $a_i=(R_i-\bar R)/\tilde\sigma$ | 全域(整首)advantage |
| $\ell_{it}$、$\lambda$ | 局部(時間)credit、局部強度(程式的 `strength`) |
| $\tilde a_{it}=a_i+\lambda\ell_{it}$ | 合成 credit |
| $L$ | `adv_clip`,正式值 5 |
| $v_\theta$、$v_{\rm old}$、$v_{\rm ref}$ | 目前、old(rollout)、reference 策略的速度場 |
| $D$、$D_t$ | 全域與逐秒 reference deviation(§15、§16) |
| $c$ | reference 項係數(正式 $c=10^{-4}$);§17–§19 的 $c$ 由控制器調整 |
| $u$ | 更新次數(update);每次更新 4 個 rollout,所以 2560 / 1280 / 640 樣本 = 640 / 320 / 160 次更新 |

### 臂(arm)名稱

| 臂 | 定義 | 程式 |
|---|---|---|
| A0 | reference(LoRA $B=0$,不訓練) | — |
| A1 | DDPO(TNFT 版) | `method=ddpo` |
| A2 | 時間 credit 版 DDPO | `method=local_ddpo` |
| A3 | 標準 DiffusionNFT(整首 advantage) | `method=standard` |
| A4 | 未置中的逐秒加法 | `direct_additive` |
| A5 | 只做列(整首)置中 | `clip_centered` |
| A6 | double centring | `double_centered` |
| A7 | A5 的局部項 + 保留整首平均的 box 投影 | `global_preserving`(預設 mapping = `projection`) |
| A8 | A6 + 聯合投影(box、列平均、逐秒零和) | `double_centered` + `mapping=joint` |
| B1 | A7 + 時間置換 placebo | `global_preserving` + `temporal_permutation` |
| A6_perm | A6 + 時間置換 placebo | `double_centered` + `temporal_permutation` |
| R0A3 / R0A6 | 先做 R0-body reward 改寫(§14),再用 A3 / A6 | launcher 包裝 |
| DMA6 | A6,降學習率做位移匹配(§15) | launcher 包裝 |
| PDA6 | A6,reference 係數由 dual 控制器 v2 調整(§19) | 私有 repo |
| PD3A6 / M23A6 | A6 + 控制器 v3,$p=1$ / $p=2$ 時間信任域(§17) | 私有 repo |

### 名稱衝突(本文的處理)

來源中有不少同名異義,本文一律加前綴:
- **R0**:正式訓練家族(標準步長的 NFT 設定,相對於大步長的 rubric 實驗 R1 / R2)≠ **R0-body**(§14 的 reward 改寫)。
- **R1 / R2**:rubric 大步長實驗 ≠ Phase II 命題 R1(位移不變)≠ Phase III 命題 R1(隨機 std)。本文寫成「rubric R1/R2」、「P2-R1」、「P3-R1」。
- **A1–A4**:臂名 ≠ Phase II Adam 位移命題(寫成「Adam-A1」等)≠ Phase III A1/A2。
- **M2**:時間信任域的冪平均 $M_2$ ≠ 審查文件的 MAJOR finding 編號。
- **W1**:Phase II 最佳尾段權重(P2-W1)≠ Phase IV 影響核(P4-W1)。
- **C1/C2**:Phase III clipping 命題(P3-C1/C2)≠ Phase IV 方法候選 ≠ TTR 前置條件 C1–C3 ≠ 量測對比 C2–C6。
- **E0–E9**:Phase IV 命題(P4-E*)≠ Phase III 合成環境 ≠ overnight 實驗編號。

### 共同訓練設定(Temporal DiffusionNFT 正式設定)

來源:`temporal_nft/configs/standard_nft.json`、`temporal_nft/scripts/train.py`。
- 生成器 ACE-Step 1.5 SFT,30 秒,instrumental,conditional CFG-free(guidance 1.0),Euler ODE 50 步,shift 1.0。
- LoRA $r=8$、$\alpha=8$、dropout 0,只加在 q/k/v/o;LoRA 參數用 fp32 master。共 5,505,024 個可訓練參數。
- 每次更新:1 個 prompt × $G=4$ 個 rollout(old 策略生成);每個樣本隨機抽 4 個 sampler timestep 做訓練;AdamW(lr $10^{-5}$、weight decay 0.01,PyTorch 預設 $\beta_1=0.9$、$\beta_2=0.999$);梯度裁剪 max norm 1.0;$\beta_{\rm NFT}=1$;$L=5$;$c=10^{-4}$;old 策略衰減 type 1。
- 評估:24 個 development prompt,每臂每 prompt 一首;配對 prompt bootstrap $B=10000$;家族內 Holm 校正;跨 seed 用 DerSimonian–Laird。硬體依面板而異:seed 46 家族全部在 RTX 5070 Ti;seed 42 的 A0 / A3 / A6 量測面板在 RTX 5070 Ti,seed 42 的 DDPO 公平調參面板與 seed 43 / 44 面板在 RTX 5090(所以 seed 42 的「DDPO − A0」是跨卡比較，見 BENCHMARK.md §1、§8)。**只在同卡、同家族的面板內做配對比較。**

---

## §1 Diffusion / flow matching 基礎(ACE-Step 的用法)

### 1.1 問題
需要一個能對「整首或逐秒的 reward」做策略最佳化的生成器表示。ACE-Step 1.5 是 latent DiT,用 rectified flow 訓練;我們只訓練 LoRA。

### 1.2 公式

**Rectified flow 插值與速度目標。** 對乾淨 latent $x_0\in\mathbb R^{F\times C}$(本專案 $[1,750,64]$)與高斯雜訊 $\epsilon$:
$$x_t=(1-t)\,x_0+t\,\epsilon,\qquad t\in[0,1],\qquad v^\star(x_t,t)=\epsilon-x_0 .$$
模型預測 $v_\theta(x_t,t,\text{cond})$,flow matching 損失為 $\mathbb E\lVert v_\theta-(\epsilon-x_0)\rVert^2$。由插值式可得乾淨樣本的一步估計
$$\hat x_0=x_t-t\,v_\theta(x_t,t). \qquad \text{【已證明(數學)】(代數恆等式)}$$

**時間網格與 shift。** `scripts/ddpo_train.py` 的 `time_grid`:$t_j=1-j/N$($j=0,\dots,N$),shift $s\neq1$ 時 $t\leftarrow s\,t/(1+(s-1)t)$。正式 NFT 設定 shift = 1。

**Euler ODE 取樣(NFT 用)。** $x_{t_{j+1}}=x_{t_j}+(t_{j+1}-t_j)\,v_\theta(x_{t_j},t_j)$,50 步,guidance 1.0(conditional、CFG-free)。這是 ACE-Step 內建 sampler,沒有隨機性,所以 NFT 不需要 transition 機率。

**Flow-SDE 取樣(DDPO 用)。** `scripts/ddpo_train.py` 第 9–10 行與 `sde_mean_std`:
$$\mu=x\Big(1+\frac{s^2}{2t}\Delta t\Big)+v\Big(1+\frac{s^2(1-t)}{2t}\Big)\Delta t,\qquad \mathrm{std}=s\sqrt{-\Delta t},\qquad s=a\sqrt{\frac{t}{1-t}}$$
其中 $\Delta t<0$,$t=1$ 時分母的 $1-t$ 換成 $1-t_1$,$a$ 為 `noise_level`(正式 0.7)。每一步是高斯 transition $\mathcal N(\mu,\mathrm{std}^2I)$,所以可以算 log-probability。【已證明(數學)】(程式轉寫;推導是 Flow-GRPO 類 SDE 的標準形式,本專案沒有重新證明其邊際一致性)

### 1.3 實作
- NFT:`temporal_nft/tnft/generator.py`(`NFTGenerator`,包裝 ACE-Step;`velocity()` 算 $v$,`sample(old=...)` 用 old 或 current 參數取樣,`update_old()` 更新 old 參數)。訓練時每個樣本取 4 個 timestep 子集(`randperm(steps)[:4]`),以 $x_t=(1-t)x_0+t\epsilon$ 重新加噪,並各做一次 old、reference、current 三個 forward。
- DDPO(早期):`scripts/ddpo_train.py`(APG guidance 7.0、無 momentum,Flow-SDE 20 步全部用來訓練,10 秒音檔)。

### 1.4 假設與限制
- NFT 的訓練狀態 $x_t$ 是由 rollout 終點 $x_0$ 重新加噪得到,不是取樣軌跡上的狀態。
- DDPO 用 SDE 取樣,評估與正式 NFT 用 ODE 取樣;兩者的生成分布不同。
- 本節沒有實驗結果;它是後面所有方法的共同底層。

---

## §2 DDPO(含時間 credit 版)

### 2.1 原始問題
直接用 RL 讓 ACE-Step 生成高 reward 的音樂。DDPO 把每一個去噪步當成 MDP 的一步,用 PPO 型的比值裁剪更新。

### 2.2 公式

**Log-probability。** 每步高斯 transition 的 log-density,對所有元素取**平均**(`scripts/ddpo_train.py`;TNFT 版 `temporal_nft/tnft/ddpo.py` 用 joint log-prob 差除以 $F\cdot C$,等價於逐元素平均):
$$\Delta_j=\frac{1}{FC}\big[\log p_\theta(x_{j+1}\mid x_j)-\log p_{\rm old}(x_{j+1}\mid x_j)\big],\qquad \rho_j=\exp(\mathrm{clamp}(\Delta_j,\pm20)).$$

**Advantage。** 早期版本:對每個 reward key 在組內 z-score,用**無偏**標準差(ddof = 1)加 $10^{-4}$,再裁到 $\pm5$。TNFT 版:與 NFT 共用 `credit_weights`(母體標準差)。

**PPO 損失。**
$$\ell^{\rm clip}(\rho,A)=\max\big(-A\rho,\ -A\,\mathrm{clip}(\rho,1-\varepsilon,1+\varepsilon)\big),\qquad \varepsilon=10^{-4}.$$

**KL 項(對 reference)。** 兩個高斯 transition 同變異時
$$\mathrm{KL}_j=\frac{\overline{(\mu_\theta-\mu_{\rm ref})^2}}{2\sigma_j^2},\qquad \mathcal L=\ell^{\rm clip}+\beta_{\rm KL}\,\mathrm{KL}.$$
【已證明(數學)】(同變異高斯 KL 的標準公式;程式逐字轉寫)

**時間 credit 版(TNFT `ddpo.py`)。**
- `ddpo`:$\mathcal L=\ell^{\rm clip}(\rho,a_i)$。
- `local_ddpo`(A2):$\mathcal L=\ell^{\rm clip}(\rho,a_i)+\lambda\sum_k q_k\,\ell^{\rm clip}(\rho_k,\ell_{ik})$,其中 $\rho_k$ 是只用第 $k$ 秒 frame 算的比值(各秒有自己的 ratio 與 active mask),$\ell_{ik}$ 是 double-centred 局部 credit。
- `segment_ddpo`:$\mathcal L=\sum_k q_k\,\ell^{\rm clip}\big(\rho_k,\mathrm{clamp}(a_i+\lambda\ell_{ik})\big)$。
- 安全檢查:old 與 current 的 log-prob 對拍誤差上限 $10^{-2}$;第一個 pass 若 $\lvert\Delta\rvert>\varepsilon/2$ 直接報錯。

**早期 LC-DDPO(`scripts/credit_assignment.py`)。** 10 秒音檔切成 $K=4$ 個 2.5 秒段;RM 在 $W=K-m+1=3$ 個 5 秒窗(hop 2.5 秒,$m=2$)上評分。對窗 reward $r_{gw}$:
$$d_{gw}=(r_{gw}-\overline{r_{g\cdot}})-\frac1G\sum_{g'}(r_{g'w}-\overline{r_{g'\cdot}}),\qquad a_{gk}=\sum_w \mathrm{cover}_{kw}\,d_{gw},$$
再減去該首的 frame 加權平均、除以 $\mathrm{std}_g R$、裁到 $\pm L$,裁剪後**重新做兩次置中**。程式 docstring 指出 cover $=I$ 且 $R=\overline r$ 時 $A_g+a_{gk}=(r_{gk}-\overline{r_{\cdot k}})/\mathrm{std}_gR$。【已證明(數學)】(程式 docstring 的恆等式)

### 2.3 實作
- 早期:`scripts/ddpo_train.py`(8 prompt × $G=8$、10 秒、lr $3\times10^{-4}$、LoRA $r=16$、$\alpha=32$、AdamW wd $10^{-4}$、grad clip 1.0、每 epoch 2 個 optimizer step、PPO $\varepsilon=10^{-4}$、KL $\beta$ 預設 0)、`scripts/ddpo_temporal_train.py` + `scripts/credit_assignment.py`(LC-DDPO 與 placebo)。
- TNFT 版:`temporal_nft/tnft/ddpo.py`(預設 2 個 pass、$\varepsilon=10^{-4}$、$\beta_{\rm KL}=0.04$);DDPO 不記錄 reference deviation,改用 transition-KL guard(20 次平均 > 0.05 中止)。

### 2.4 與前一代的差異
早期版本是本專案第一個 RL 管線(MusicPrefs 偏好 RM、10 秒);TNFT 版改用逐秒 RM、30 秒、與 NFT 共用 credit 與評估。

### 2.5 假設
SDE transition 是高斯、old 與 current 的 log-prob 可對拍;PPO 裁剪範圍很小($10^{-4}$),所以實際上接近 on-policy policy gradient。

### 2.6 真實實驗結果

**早期 DDPO(MusicPrefs RM,10 秒;來源 `notes/overnight_report.md`、`notes/night3_report.md`)【REAL GPU 實驗】**
- 測試集 2212 個配對,rm_ab 分數相對 base:
  - B(加 KL $\beta=0.04$)**+0.0524 [+0.0448, +0.0596]**,勝率 0.6189;rm_dragon +0.0773;Audiobox PQ +0.0492。
  - A(不加 KL)**−0.1071 [−0.1237, −0.0907]**:把靜音填滿、變大聲(PC +0.84),是 reward hacking。
  - Best-of-N 對照:N = 1 / 4 / 16 的 rm_ab 為 0.527 / 0.803 / 1.001。
- KL 掃描:$\beta=0.01$ **+0.1219 [+0.1128, +0.1311]**;$\beta=0.10$ +0.0551;$\beta=0.30$ +0.0153。
- 長訓練:180 epoch **+0.1910 [+0.1802, +0.2019]**,勝率 0.865,尚未飽和。run 之間 SD 約 0.012,小於 0.025 的差異不解讀。
- LC-DDPO(`notes/lc_report.md`):LC − DDPO **+0.063**,Holm $p=0.038$;120 epoch 時 LC +0.202 對 DDPO +0.127($p\approx0.11$,不顯著)。

**TNFT 版 DDPO(逐秒 RM,30 秒)【REAL GPU 實驗】**
- lr $10^{-5}$ 時 A1 / A2 相對 A0 只有 +0.0001(幾乎沒動);lr 篩選 $10^{-5}$ / $10^{-4}$ / $3\times10^{-4}$:+0.002 / +0.021 / +0.031。
- 公平調參後的 A1(lr $3\times10^{-4}$,2560 樣本,seed 42)對 A0:PQ **+0.18 [+0.04, +0.32]**(Holm $p=0.38$),CE **+0.40**(Holm $p=0.004$),RM +0.195(Holm $p=0.012$)。A1 − A3:PQ +0.28 [+0.15, +0.43],RM −0.065 [−0.130, −0.002]。考慮 seed 變異($\tau^2=0.0125$)後 DDPO − A0 的 PQ 區間為 [−0.08, +0.44]。(來源:`research/local_2026-12-15/reports/` 15:00 報告、fairness panel)
- DDPO 的時間偏離剖面是平的:$G=5.3\times10^{-3}$、$T_5=0.168$,但 PQ 7.66 是 seed 42 家族最高(§16)。
- seed 46 的 DDPO(`rm_robustness/ddpo_s46/DDPO_S46_PREREG.md`):已預先登記,**沒有結果 → 資料不足**。

### 2.7 失敗原因與限制
- 不加 KL 時會 reward hacking(填靜音、變大聲)。
- 早期結果用的是 MusicPrefs RM,與 TNFT 的逐秒 RM 不同,不能直接比較。
- TNFT 版 DDPO 的 lr 只在 seed 42 篩選;CE 的 Holm 顯著只在 seed 42。

### 2.8 是否值得繼續
值得當**強基線**:在獨立評估器上它是 seed 42 家族品質最好的方法之一。seed 46 的對照(R0A6 對 A1)已登記但未跑。

---

## §3 DiffusionNFT(Negative-aware FineTuning)

### 3.1 原始問題
DDPO 需要 SDE 取樣與 transition 機率;DiffusionNFT 直接在 flow matching 目標上做「正 / 負」隱式策略,可以用 ODE sampler,而且每個 frame 可以有自己的權重,天然適合時間 credit。

### 3.2 公式(`temporal_nft/tnft/objective.py`,移植自官方 `train_nft_sd3.py` 第 929–970 行,上游 commit cbb14f84)

對樣本 $i$、訓練 timestep $t_i$、加噪狀態 $x_{t}$、乾淨 latent $x_0$:
$$v^+=\beta_{\rm NFT}\,v_\theta+(1-\beta_{\rm NFT})\,v_{\rm old},\qquad v^-=(1+\beta_{\rm NFT})\,v_{\rm old}-\beta_{\rm NFT}\,v_\theta,$$
$$\hat x^\pm=x_t-t\,v^\pm,\qquad d^\pm_i=\mathrm{sg}\Big(\max\big(\overline{\lvert\hat x^\pm_i-x_{0,i}\rvert},10^{-5}\big)\Big)\ (\text{fp64}),$$
$$\ell^\pm_{ifc}=\frac{(\hat x^\pm_{ifc}-x_{0,ifc})^2}{d^\pm_i},\qquad \mathrm{avg}_i(X)=\frac{\sum_{f,c}m_{if}X_{ifc}}{C\sum_f m_{if}},$$
$$\mathcal P_i=\frac{L}{\beta_{\rm NFT}}\ \mathrm{avg}_i\big(w_{if}\,\ell^+_{if\cdot}+(1-w_{if})\,\ell^-_{if\cdot}\big),\qquad D_i=\mathrm{avg}_i\big((v_\theta-\mathrm{sg}(v_{\rm ref}))^2\big),$$
$$\mathcal L=\frac1B\sum_i\big(\mathcal P_i+c\,D_i\big).$$
$\mathrm{sg}$ 表示 detach。frame 權重 $w_{if}=w_{i,t(f)}$ 由 §6 的 credit 給出;A3 時 $w_{if}=w^g_i=\mathrm{clip}\big(\tfrac12+\mathrm{clip}(a_i,\pm L)/(2L),0,1\big)$。

**一階梯度(P3-N1)。** 若 $d^+=d^-=d_i$(共同分母):
$$\frac{\partial\mathcal P_i}{\partial v_{if}}=-\frac{2t_i}{d_i\,FC}\,\mathrm{clip}(\tilde a_{i,t(f)},-L,L)\,e_{if},\qquad e_{if}=\hat x^{\rm old}_{0,if}-x_{0,if}.$$
所以一階上 NFT = 「以 credit 加權的 flow matching」,$\beta_{\rm NFT}$ 消失。autograd 與公式最大差 $2.8\times10^{-17}$(涵蓋飽和、frame mask、$\beta=0.3$)。【已證明(數學)】(`research/local_2026-12-13/phase3/math/MATH_PHASE3.md` §1)

**逐 frame 最佳解(P4-N2)。** 假設 $v_\theta$ 函數空間自由、$v_{\rm old}(x_t)=\mathbb E[u\mid x_t]$($u=\epsilon-x_0$)、共同固定分母、$w_m$ 視為 $x_0$ 的固定函數:
$$v^\star_m(x_t)=v_{{\rm old},m}(x_t)-\frac{2}{\beta_{\rm NFT}\,t}\,\mathrm{Cov}\big(w_m(x_0),x_{0,m}\mid x_t\big).$$
數值精確到 $4.4\times10^{-16}$。勘誤:必須是固定共同分母;反例 $d=(1,4)$ 時 0.5 對 0.8。【已證明(數學)】(假設下;`research/local_2026-12-14/phase4/math/MATH_PHASE4.md` §5)

**Old 策略。** 每次 optimizer step 後 $\theta_{\rm old}\leftarrow \eta\,\theta_{\rm old}+(1-\eta)\,\theta$。type 1:$\eta=\min(0.5,\,0.001\,u)$;type 2:$\eta=\min(0.999,\max(0,(u-75)\cdot0.0075))$。

### 3.3 實作
- 損失 `temporal_nft/tnft/objective.py::nft_loss`;訓練迴圈 `temporal_nft/scripts/train.py`:rollout 用 old 策略;每樣本 4 個 timestep;損失除以 $G\cdot(\text{timestep 數})$ 後 backward(microbatch 1);一次 clip、一次 AdamW、一次 old 更新。
- 多 prompt 版(rubric R2,$B=8$ prompt / 更新):reward 每個 prompt 置中,再除以一個 batch 層級的 std(`batch_credit`);只支援 clip mapping。

### 3.4 與前一代(DDPO)的差異
不需要 SDE 與 transition 機率;用 ODE sampler;每個 frame 可以有自己的權重 $w_{if}$;reference 項是速度場均方差 $D$,不是 KL。

### 3.5 假設
$d^\pm$ 被 detach;一階分析需要 $d^+\approx d^-$;$w\in[0,1]$(超出範圍由 mapping 處理)。

### 3.6 真實實驗結果【REAL GPU 實驗】
- 正式 640 樣本(held-out dev test 300 首、3 seed,t 分布 df = 2;RM validation 分數):A3 − A0 **+0.0048 [+0.002, +0.008]**。
- 長訓練 2560 樣本:A3 +0.260(三個 seed +0.262 / +0.217 / +0.302)。
- 對 A0 的獨立評估(15:00 報告,seed 46):A3 在 PQ 上沒有顯著傷害;A6 − A3 的跨 seed 統合見 §6。
- DDPO 的 KL 保護在 NFT 中對應 $c=10^{-4}$ 的 reference 項;但 $c\cdot D$ 約 $10^{-7}$ 量級,相對 policy loss「幾乎沒有作用」(`rm_robustness/update_scale/T3_PREREG.md`)。

### 3.7 限制
- 正式 $c$ 太小,不構成實質約束(§15)。
- 正式步長下(lr $10^{-5}$)A3 的 RM 增益小。

### 3.8 是否值得繼續
值得:這是所有時間 credit 方法的底座,也是 A3 對照組。

---

## §4 Reward model

本專案用過三個 RM。TNFT 的所有實驗只用第三個(逐秒 RM,凍結,權重 sha256 前後綴 `cd81ecea…ecb2a2`)。

### 4.1 rm_ab(Audiobox embedding + Bradley–Terry;早期 DDPO 用)
- **問題:**用 MusicPrefs 的人類偏好訓練一個可微的整首 reward。
- **資料:**MusicPrefs,5040 首、2515 個配對、7 個系統;標籤 a 勝 = 1、b 勝 = 0、平手 = 0.5。
- **公式:**Audiobox embedding(4 × 768 = 3072 維)→ MLP(hidden 256、GELU、dropout 0.2)→ 純量 $s$;Bradley–Terry 損失 $-[y\log\sigma(s_a-s_b)+(1-y)\log\sigma(s_b-s_a)]$,訓練時加每系統偏移,使用時移除。lr $10^{-3}$、wd $10^{-2}$,5-fold prompt 分組 CV。
- **實作:**`rm/train_rm.py`、`rm/audiobox_features.py`。
- **結果:**DDPO 用的 head(emb_soon_s0)只用 reward 的 CV 準確率 **0.6988**(加系統偏移 0.7108);只用系統身分的 BT 基線 0.6231。【REAL GPU 實驗】(離線特徵)
- **限制:**文件中準確率有三個寫法(0.6988 / 0.703 / 0.71),見文末矛盾清單。

### 4.2 rm_dragon(CLAP 特徵 + RBF kernel BT)
- `rm/clap_features.py`、`rm/dragon_features.py`、`rm/train_rm_dragon.py`。用 `larger_clap_general` 特徵,CV 準確率 0.7238。
- `larger_clap_music` 的權重壞掉(文字塔是隨機初始化),用它得到的 v1 結果(0.5546–0.5911)全部作廢。【REAL GPU 實驗】(離線特徵)

### 4.3 逐秒 RM(TNFT 全部實驗使用)
- **問題:**需要每一秒的 reward $r_t$,才能做時間 credit。
- **資料:**AIME Music Quality,7800 個比較、1300 首、13 個系統,沒有平手、沒有同系統配對;切分 6228 / 780 / 780。
- **架構:**MERT-v1-330M 最後一層(1024 維,24 kHz,10 秒 chunk);第 $t$ 秒的特徵為 $[t-2,\,t+3)$ 秒視窗內 MERT frame(75 frame/s)的平均;head 為 Linear(1024,128) → GELU → Dropout(0.3) → Linear(128,1),輸出 $r_t$。
- **整首分數與損失:**
$$R=\frac{\sum_t r_t\,m_t}{\max(1,\sum_t m_t)},\qquad \mathcal L_{\rm BT}=-\log\sigma(R_{\rm win}-R_{\rm lose}).$$
**只在整首層級**做 BT 監督;逐秒 $r_t$ 從來沒有被直接監督。
- **訓練:**AdamW lr $3\times10^{-5}$、wd $10^{-2}$、batch 32;依 validation BCE 選第 3800 步。
- **準確率:**validation 0.658(只用系統身分的基線 0.687);test 0.699(系統基線 0.685)。【REAL GPU 實驗】
- **實作:**組員的私有 repo(`<private>/reward_model/`);TNFT 端的介面 `temporal_nft/tnft/reward.py::AIMEAdapter`(載入時檢查 sha256)。合成 reward `SyntheticRMSAdapter`(交替 RMS 目標 0.12 / 0.025)只用於測試。
- **逐秒對齊:**`train.py::aggregate` 把 RM 輸出聚合到 `credit_resolution_seconds`(正式 1 秒);`frame_map` 以 frame 中心 $(f+0.5)\cdot30/F$ 秒對應到 bin。

### 4.4 已知限制(逐秒 RM)
1. **逐秒定位沒有驗證。** 監督只在整首層級,$r_t$ 只是「能讓平均值排序正確」的分解。【理論假說】
2. **validation 準確率低於系統身分基線**(0.658 < 0.687):RM 可能大量編碼「哪個系統生成的」。【REAL GPU 實驗】
3. **尾段 / 淡出偏差。** 20 秒音檔上,原始文件記錄逐秒總和的 79% 來自最後 5 秒;最低的兩秒有 96–98% 落在最後 3 秒。反事實編輯(§13)顯示,在結尾加雜訊會讓 RM 尾段分數 +1.2 到 +1.3,而 PQ 下降。【REAL GPU 實驗】(離線)
4. **RM 的尾段懲罰是「放大」不是「完全錯」**(新證據,seed 46,`rm_robustness/benchmark/FINE_PROFILE_RESULTS.md`):A0 的自然淡出被 RM 罰 **−5.36 [−6.15, −4.62]** 個主體 SD;Audiobox PQ 不罰(**+0.16 [−0.14, +0.46]**,CI 含 0);CU **−0.53 [−0.83, −0.23]**;CE **−2.31 [−2.73, −1.91]**。淡出窗內容較少,CE 下降是合理的,RM 的懲罰約為 CE 的 2.3 倍。【REAL GPU 實驗】(筆電 GPU 評估,未訓練)
5. MERT 10 秒 chunk 邊界可能造成假影(文件提到,未量化)。【理論假說】
6. RM 的 MuQ / Audiobox 交叉檢查:低通 4 kHz 讓 PQ −0.80,但 RM 只 −0.23(RM 對頻寬損失不敏感)。【REAL GPU 實驗】(離線)

### 4.5 是否值得繼續
RM 本身凍結不改(研究設計固定)。若有新 RM,建議先跑 `rm_robustness/code/` 的重尾檢查與反事實面板。

---

## §5 Clip-level reward 與 temporal reward

### 5.1 問題
整首 reward $R_i$ 只告訴模型「這首比同組好多少」,不告訴「哪幾秒好」。逐秒 RM 給出 $r_{it}$,希望把 credit 分到時間上。

### 5.2 公式與性質
- 整首 advantage:$a_i=(R_i-\bar R)/\tilde\sigma$,$\lvert a_i\rvert\le\sqrt{G-1}$(自正規化,與 $\sigma$ 無關)。【已證明(數學)】(P3-R1(i))
- 逐秒常數位移不變(P2-R1):對任何只依 $t$ 的位移 $b_t$,把 $r_{it}$ 換成 $r_{it}+b_t$,standard、double_centered(global 或 position 正規化)、joint(A8)、batch_credit 的 credit 完全不變。關鍵式 $(r_{it}+b_t)-(\bar r_t+b_t)-(R_i+\bar b)+(\bar R+\bar b)=r_{it}-\bar r_t-R_i+\bar R$。368 個真實群組最大差 $\le2.9\times10^{-15}$。不涵蓋逐秒縮放與 running std。【已證明(數學)】+【REAL GPU 實驗】(離線重播)
- 對齊度(P2-L1):A6 的合成 credit 對自己那一秒的相關,iid 同變異時
$$\rho(\lambda)=\frac{\sqrt T\,[(1-\lambda)/T+\lambda]}{\sqrt{1+\lambda^2(T-1)}},\quad T=30:\ \rho(0)=0.183,\ \rho(0.25)=0.898,\ \rho(1)=1 .$$
【已證明(數學)】。第一版「真實資料 $\lambda\approx0.5$ 最好」被撤回(iid 模擬也出現同樣形狀,是統計量假象)。
- 最佳尾段權重(P2-W1′):模型 $r_t=q+e_t$($t\le24$)、$r_t=q+\beta z+e_t$($t>24$),$R_w=(\sum_{\rm body}r+w\sum_{\rm tail}r)/(24+6w)$,相關雜訊時
$$w^\star=\frac{S_b-4C}{4(S_t+36B)-C}.$$
第一版漏交叉項(得 0.30),修正後 0.18–0.28。【已證明(數學)】(模型下)+【REAL GPU 實驗】(以 120 首音檔估參數)

### 5.3 真實結果
- 訓練 reward 尾段權重 0.25(Phase II):exploitation 指標 0.739 → 0.671,與 PQ / CE 的 Spearman 0.504 / 0.642(最高)。【REAL GPU 實驗】(離線評估)
- 尾段轉換(n = 216):在第 27 秒後填連續聲音使整首 RM +0.145,尾 6 秒 +0.584;在第 24 秒結束並淡出 −0.412。安靜結尾的 RM 明顯較低(−1.61 對 −0.42)。【REAL GPU 實驗】(離線)

### 5.4 限制與是否繼續
逐秒 reward 的尾段偏差是後面所有問題的根源(§13、§14)。reward 端的修正(尾段權重、R0-body)值得繼續;純 credit 端的修正見 §6–§10。

---

## §6 時間 credit 公式的各代

### 6.1 共同骨架(`temporal_nft/tnft/credit.py::credit_weights`)
$$\tilde a_{it}=a_i+\lambda\,\ell_{it},\qquad \text{candidate}_{it}=\tfrac12+\frac{\tilde a_{it}}{2L},\qquad w_{it}=\text{mapping}(\text{candidate}).$$
預設 mapping 為 `clip`:$w=\mathrm{clip}(\text{candidate},0,1)$。$\bar r_t=\sum_i m_{it}r_{it}/\sum_i m_{it}$。

| 代 | 名稱 | 局部項 $\ell_{it}$(程式) | mapping |
|---|---|---|---|
| A3 | standard | $0$ | clip |
| A4 | direct_additive | $(r_{it}-\bar R)/\tilde\sigma$ | clip |
| (舊) | direct | $(r_{it}-\bar r_t)/\tilde\sigma-a_i$ | clip |
| — | group_centered | $(r_{it}-\bar r_t)/\tilde\sigma$ | clip |
| A5 | clip_centered | $(r_{it}-R_i)/\tilde\sigma$ | clip |
| A6 | double_centered | $\ell^0=(r_{it}-R_i)/\tilde\sigma$;$\ell^1=\ell^0-\frac{\sum_i m_{it}\ell^0_{it}}{\sum_i m_{it}}$;$\ell=\ell^1-\sum_t q_{it}\ell^1_{it}$ | clip |
| A7 | global_preserving | 同 A5 | projection(§10) |
| A8 | double_centered | 同 A6 | joint(§10) |

其他選項:
- `normalization="position"`:$\ell\leftarrow\ell\,\tilde\sigma/(s_t+10^{-4})$($s_t$ 為第 $t$ 秒的組內 std),再列置中。
- smoothing(multiscale 1,2,5,10,15,30 秒;moving average $\lvert d\rvert\le2$;gaussian $\sigma=1$)後再列置中。
- placebo:`temporal_permutation`(整組共用一個時間置換)、`sample_shuffle`(樣本錯位 + RMS 匹配)、`random_zero_mean`、`reverse`、`shift`(循環平移 5 bin)、`average`。
- `sigmoid`:$w=\sigma(2\tilde a/L)$;`bounded_affine`:$\delta_{it}=\lambda\ell_{it}/(2L)$,$w=\mathrm{clip}(w^g_i+s_i\delta_{it},0,1)$,$s_i=\min\big(1,\min_t \text{limit}_{it}\big)$,limit 為 $(1-w^g_i)/\delta$($\delta>0$)或 $w^g_i/(-\delta)$($\delta<0$)。
- λ 排程:`lambda_at_update` 用 knots(step 或 linear,非遞增);例如 `[[260,1.0],[340,0.25]]`(第 300 次更新 $\lambda=0.625$)。

### 6.2 各代的問題與差異
- **A4**:最直接的「逐秒加上去」。沒有置中,共同的時間輪廓(例如所有樣本都淡出)會被當成 credit,尾段平均 credit −4.2,飽和 14%。
- **A5**:扣掉自己整首的水準,保住「每首平均 = $a_i$」(裁剪前),但沒扣掉「所有樣本共有的位置效應」;尾段平均 −4.3,飽和 12%。
- **A6**:再扣掉每秒的組內平均(double centring),位置效應被移除;尾段平均 0.0,飽和 3%。舊 direct 臂在完整遮罩下與 A6($\lambda=1$)代數相同(程式註解)。
- **A7**:A5 + 保留整首權重平均的 box 投影,想修正裁剪破壞的平均。
- **A8**:A6 + 聯合投影,讓 box、列平均、逐秒零和同時成立。

### 6.3 真實實驗結果【REAL GPU 實驗】
- 正式 640 樣本(held-out RM validation、3 seed、df = 2):A6 − A0 **+0.0387 [+0.011, +0.067]**(勝率 0.75);A6 − A5 +0.0313 [+0.019, +0.044];A7 − A0 +0.0103;A4 − A0 +0.0093;A5 − A0 +0.0073;A3 − A0 +0.0048 [+0.002, +0.008]。
- 2560 樣本:A3 +0.260;A6 +0.323 / +0.279 / +0.348;**A7 −1.070(崩潰)**;A5 seed 42 崩潰(val −0.982、reference deviation 2.25);B1 +0.182。
- Phase B(2560):A6 − A3,12 seed **+0.03117 [+0.00417, +0.05817]**(Holm 0.025);A6 − A6_perm,9 seed +0.11399(Holm 0.0078)。
- **但獨立評估器反向**:A6 − A3 四個 seed(42/43/44/46)DerSimonian–Laird 統合:PQ **−0.27 [−0.43, −0.10]**($\tau=0.11$、$I^2=44\%$)、CE −0.44 [−0.70, −0.18]、CU −0.54 [−0.75, −0.32]、MuQ −0.076 [−0.10, −0.05];取消淡出比例 +0.88 [0.81, 0.94]。seed 46 A6 − A0:PQ −0.47 [−0.77, −0.14](Holm 0.28)、CU −0.80(Holm 0.018)、MuQ −0.10(Holm 0.016)。
- 結論:A6 的 RM 增益主要來自學會「不淡出」,是對 RM 尾段偏差的 reward hacking(§13)。

### 6.4 是否值得繼續
A6 的 credit 本身(移除位置效應)在數學上是對的;問題在它忠實地放大了 RM 的尾段偏差與更新尺度(§14、§15)。單獨的 A6 不建議;R0-body × A6 與時間信任域是後續方向。

---

## §7 Double centring 的性質

設完整遮罩、均勻 $q$,$H_G=I-\frac1G\mathbf 1\mathbf 1^\top$、$H_T$ 同理。
1. **正交投影**:$\mathrm{DC}(X)=H_GXH_T=X-\bar X_{\cdot t}-\bar X_{i\cdot}+\bar X$,對稱、冪等,零空間 $\{\alpha\mathbf 1^\top+\mathbf 1\beta^\top\}$,值域 $\{M:M\mathbf 1=0,\ \mathbf 1^\top M=0\}$。與 `credit_weights` 一致到 $10^{-10}$。【已證明(數學)】
2. **A6 恆等式**:共用整首 std、且局部 reward 的時間平均等於整首 reward 時,$a_i+\ell_{it}=(r_{it}-\bar r_t)/\tilde\sigma$,所以 $\tilde a_{it}=(1-\lambda)a_i+\lambda(r_{it}-\bar r_t)/\tilde\sigma$(凸組合)。MC 誤差 $1.1\times10^{-10}$;**不等長遮罩不成立**(最大 4.4、中位 0.85)。【已證明(數學)】
3. **逐秒位移不變**(§5)。【已證明(數學)】
4. **只作用在時間專屬子空間**(P3-K3):$h_{it}=\bar h_i+\delta_{it}$ 時 $\sum_tq_t\ell_{it}h_{it}=\sum_tq_t\ell_{it}\delta_{it}$;需 centring 的 $q$ 等於 loss 的 frame 質量且無飽和。【已證明(數學)】
5. **全域潛變數下無效**(P3-K4):$r_t=\sum_k\phi_k(t)z_k+\varepsilon_t$ 時 $\mu_\lambda=\mu_0$ 對所有 $\lambda$。【已證明(數學)】
6. **Credit 正交 ≠ 梯度正交**:只有 $PH=HP$ 時成立;反例中零和 credit 的梯度譜半徑 1.386。【已證明(數學)】(反例)
7. **ANOVA 解讀**:A6 是二因子 ANOVA 的交互作用項;A6(裁剪前)= A5 的逐秒置中投影(12/11 報告命題 12)。【已證明(數學)】
8. **三性質不相容**:時間平均 = $a_i$、總和 = $c_t(r_{it}-\bar r_t)$、$c_t\propto1/s_t$ 不能同時成立;反例 $G=3,T=2$。【已證明(數學)】
9. **q 加權版本**:$\min\sum q_{it}(\ell-\ell^0)^2$ s.t. 列、行加權零和,KKT $\ell_{it}=\ell^0_{it}-\mu_i-\nu_t$(signless Laplacian);等長時與 DC 相同($6.7\times10^{-16}$),不等長時舊 DC 殘差 $1.2\times10^{-2}$。patch 未套用。【已證明(數學)】
10. **投影鏈不成立**:「A5 → A7 → A6 → A8 是一串投影」是錯的;只有裁剪前的仿射部分能串起來(100 個飽和例最大差 10.0 / 7.1 / 6.4)。【已證明(數學)】(反例)

---

## §8 λ 與 credit 尺度

### 8.1 數學
- **局部項不自正規化**(P2-L2c):$G\hat\sigma^2/\sigma^2\sim\chi^2_{G-1}$,$\mathbb E[1/\hat\sigma^2]$ 放大 $(G-1)/(G-3)$;$G=4$ 為 3 倍。【已證明(數學)】
- **有效 λ 膨脹**(P3-R1(iv),已修正):
$$\kappa_G=\frac{\mathbb E[\sigma/s]}{\mathbb E[s/\sigma]\cdot G/(G-1)}=\frac{G-1}{G-2}\quad(G=4:\ 1.5).$$
初稿 $G/(G-2)=2$ 錯,MC 抓到(斜率 1.5006 ± 0.0008)。$\ell/s=\sqrt{G/(G-1)}\,t_{G-1}$,$G=4$ 時峰度無限。【已證明(數學)】+【TOY 模擬】
- **pooled std**:$\kappa=\nu/(\nu-1)$,$B=8$ 時 1.0435;公平比較需 $\lambda\times1.44$(真實 $\hat\kappa$ 1.36–1.41)。【已證明(數學)】+【REAL GPU 實驗】(離線)
- **Adam 平衡誤差**(P2-L2):$V_{\rm Adam}(\lambda)/V(1)\approx1/\rho(\lambda)$(形狀符合,量級偏小:預測 5.48、模擬 4.40)。【理論假說】+【TOY 模擬】
- **單步最佳 λ**(P3-K2):$\lambda^\star=(bc-ad)/(ae-bd)$,**只在 $ae-bd>0$ 時是上升方向**(高嚴重度錯誤已修正;200,000 組中 100,277 組方向相反)。【已證明(數學)】

### 8.2 實驗
- 合成(Phase III):λ 下限 0.25 / 0.5 幾乎不掉,退火到 0 掉 0.007–0.025;每批自適應 λ 25–57% 卡在 1,不可用。【TOY 模擬】
- 真實梯度(D1-ext,A3@2560,n = 38):snr 隨 λ 單調上升 0.005 / 0.012 / 0.022 / 0.036(λ = 0 / .25 / .5 / 1),交叉擬合 λ̂ 反而較差(0.019);A6@2560 checkpoint 上 λ = 1 讓 MSE 增加約 11%。【REAL GPU 實驗】
- seed 50 在第 160 次更新切到 λ = 0:switch − A6 −0.112(尾段 −0.543),未延伸。【REAL GPU 實驗】
- 固定 λ = 0.25、線性 1 → 0.25 的真實結果:**資料不足**(撰寫中,今晚補完)。

### 8.3 是否繼續
λ 只調強度,不改 credit 指向尾段偏差的方向;不作主線。

---

## §9 Clipping 與 double centring 的限制

- **Stein 型裁剪增益**(P3-C1/C2):$(X,Y)$ 聯合高斯、$\mathbb EX=0$ 時 $\mathbb E[\mathrm{clip}(X,\pm L)Y]=P(\lvert X\rvert<L)\,\mathrm{Cov}(X,Y)$,$\kappa_t=2\Phi(L/\sigma_t)-1$,所以裁剪降低高變異秒(尾段)的有效 λ。隨機 $s$ 時不成立(C1-d 失敗)。【已證明(數學)】+【TOY 模擬】
- **裁剪後約束破壞**:A6 裁剪後「每首平均 / 逐秒零和」最大偏差 1.94 / 10.0。【REAL GPU 實驗】(離線重播)
- **box 可行性**:可行 ⟺ $\max_i\lvert a_i\rvert\le L$;$\lvert a_i\rvert\le\sqrt{G-1}\,\sigma/(\sigma+10^{-4})<5$ 對 $G\le26$ 成立。【已證明(數學)】
- **飽和**:真實重播 λ = 1 時 A6 2.3%;A5 / A7 崩潰時裁剪比例 0.88–1.0。【REAL GPU 實驗】
- **裁剪是高 λ 穩定的關鍵**:無裁剪時 λ = 1 的 SGD 誤差是 $L=5$ 時的 4–6 倍。【TOY 模擬】
- **重尾**(RB7):全域 advantage 有界 $\sqrt{G-1}$,局部 credit 無界;孤立尖峰極限 $(T-1)\sqrt{G-1}\approx50.2$。真實檢查沒有孤立尖峰證據(峰度 $p=0.165/0.155$)。【已證明(數學)】+【REAL GPU 實驗】
- **根本限制**:double centring 只移除「所有樣本共有」的位置效應;**樣本專屬**的尾段偏差(某首不淡出被 RM 獎勵)完全保留,並被 λ 放大(§11 E8)。【已證明(數學)】

---

## §10 A7、A8 與投影方法

### 10.1 A7(row-only bounded projection)
$$w_i=\arg\min_{0\le w\le1}\sum_tq_{it}(w_t-\text{cand}_{it})^2\ \ \text{s.t.}\ \sum_tq_{it}w_t=w^g_i\ \Rightarrow\ w_{it}=\mathrm{clip}(\text{cand}_{it}-\tau_i,0,1),$$
$\tau_i$ 用 fp64 二分法 64 次求得(`bounded_projection`)。【已證明(數學)】(KKT)
- 結果:640 樣本 A7 > A3 13/13 seed($p\approx0.0002$);**2560 樣本崩潰**:−1.070,CLAP −0.125。seed 42 的 reference deviation 每 80 次更新區塊平均 $1.7\times10^{-4}$、$2.1\times10^{-4}$、$8.0\times10^{-4}$、0.014、0.27、0.80、1.40、2.42;梯度範數 0.014 → 13.1。【REAL GPU 實驗】
- 失敗解釋:只保整首平均、不保逐秒零和,共享的結尾輪廓進入全域,飽和 11–15%;「保留平均不代表保留梯度」。【理論假說】

### 10.2 A8(joint projection)
$$\min_c\tfrac12\sum m_{ik}(c_{ik}-x_{ik})^2\ \text{s.t.}\ \lvert c_{ik}\rvert\le L,\ \sum_kq_{ik}c_{ik}=a_i,\ \sum_{i}c_{ik}=0,$$
KKT $c_{ik}=\mathrm{clip}(x_{ik}-\mu_i-\nu_k,\pm L)$,對偶區塊座標上升(精確單調求根,tol $10^{-10}$,最多 2000 次);不可行時退回 A7。batch 版界 $\sqrt{B(G-1)}=4.899$($B=8,G=4$)。【已證明(數學)】
- 結果:pilot 640(seed 42)+0.058 對 A3 +0.008(單 seed);重播中 A8 的 credit 與 A6 幾乎相同(尾段 0.48 對 0.46)。【REAL GPU 實驗】
- 判定:不處理尾段偏差,沒有當主臂。

### 10.3 其他投影
- 加權投影(Phase III patch,未套用);GDC / 梯度投影 C3:晚期 checkpoint 只有 2/6 組改善,暫停。【REAL GPU 實驗】
- 12/12 報告曾以 old 策略 EMA 回饋的純量模型解釋 A7 崩潰,此解釋後來被部分撤回,本文不採用。

### 10.4 是否繼續
A5 / A7 停用;A8 不值得;投影類方法不解決 reward 偏差。

---

## §11 梯度幾何、變異、偏差、SNR

### 11.1 數學
- **梯度核分解**(P3-K1;$G$ 首 iid、固定 $\sigma$、無裁剪、$q_t=1/T$、$\Gamma_{ut}=\mathrm{Cov}(r_u,h_t)$):
$$\mu_\lambda=\frac{G-1}{G\sigma}\sum_t\Big[(1-\lambda)\sum_uq_u\Gamma_{ut}+\lambda\Gamma_{tt}\Big]=(1-\lambda)\mu_0+\lambda D .$$
純局部時 $\mu_\lambda=(1+\lambda(T-1))\mu_0$。【已證明(數學)】+【TOY 模擬】(MC PASS)
- **RB2**:$\mathbb E[\text{A6}]=(1-\lambda)\mathbb E[\text{A3}]+\lambda\,\mathrm{tr}J$;局部增量 $\Delta(J)=\mathrm{tr}J-\frac1T\mathbf 1^\top J\mathbf 1$;單步放大倍數 $m=(1-\lambda)+\lambda\ell$,$\ell=T\,\mathrm{tr}W/\mathbf 1^\top W\mathbf 1$。【已證明(數學)】(線性化、未飽和);用來解釋尾段集中是【理論假說】
- **偏差放大 E8**:$\rho(\lambda)=\frac{1+\lambda(\mathcal L_b-1)}{1+\lambda(\mathcal L_s-1)}\cdot\frac{\lVert\beta_0\rVert}{\lVert\mu_0\rVert}$;偏差比訊號更局部($\lvert\mathcal L_b\rvert>\lvert\mathcal L_s\rvert$)時 λ 放大偏差 / 訊號比。MC:帶寬 2 時 0.136 → 0.401(理論 2.95 倍)。【已證明(數學)】(對齊情形)+【TOY 模擬】
- **minimax λ**(P3-M1,Topkis):偏差界 ε 越大,穩健 λ 越小(需 $\tilde B'(0)>0$)。【已證明(數學)】

### 11.2 真實梯度【REAL GPU 實驗】(零參數更新的固定 checkpoint 診斷)
- 分解恆等式 $g_i(w)=g_{{\rm null},i}+\sum_b(w_{ib}-\tfrac12)d_{ib}$(精確)。
- REAL_GRADIENTS(init,6 組):A6 局部分量參數空間尾段占比 0.57;A6 − perm 6/6 組($p=0.016$);輸出到參數的放大 perm 也有,不是 A6 特有。
- D1-ext(A3@2560,n = 38):A3 平均梯度不可偵測($p=0.19$),局部項 $L$ 可偵測($p<10^{-4}$)→「A6 是 control variate」被否證;R0-body 後 A3_body snr −0.006($p=0.78$),可偵測訊號全部來自最後 6 秒 reward。
- D1b(A3_2560):PQ 尾段耦合 +0.0035(z 2.21),與 RM 尾段列 cosine 0.992 → 依預先登記,**否證**「尾段梯度主要在追 RM 誤差」(單 seed、一階)。
- UPDATE_SCALE(17 配對 seed):梯度範數 A6/A3 **2.08× [1.98, 2.17]**;reference deviation 比 10.8× [8.9, 12.9]。
- D1(n = 6)的 snr 高估一個數量級,已作廢;只引用 D1-ext。

### 11.3 是否繼續
D1b 型「對獨立品質的耦合」值得繼續;RM-snr 不是好目標(會把 RM 偏差算成訊號)。

---

## §12 Control variates、統計估計、UMVUE

(撰寫中,今晚補完細節;以下為已確認的核心結果)
- **RLOO 恆等式**(P4-E1):$\frac1G\sum_i(r_{ik}-\bar r_{-i,k})s_{im}\equiv C_{km}$,$C_{km}$ 對 $\Gamma_{km}$ 不偏。【已證明(數學)】(已知結果)
- **UMVUE**:在完整模型族下 $\hat C_{\rm all}$ 是 UMVUE(經典結果套用);**不能寫「RLOO 是 UMVUE」**($\mathbb E[s]=0$ 已知時族不完整,且除以 std 後不再是 U-statistic)。「一般不存在 UMVUE」已降為猜想。【已證明(數學)】(假設下)
- **U1 / U1′**:帶狀模型 $\Theta_B$ 中,二次無偏 temporal credit 估計量 $\delta_c=\delta^B_0+\sum_{\lvert k-m\rvert>B}c_{km}\overline{r_ks_m}$ 的最佳係數 $c^\star(\Sigma)$ 依賴未知 $\Sigma$,所以 $B\le T-2$ 時**不存在 UMVQUE**(例:分數相關 $\rho$ 時 $c^\star=(-\rho/2,-\rho/2)$)。是古典 CV / BLUE / MIVQUE 的特例,新穎性已下修。獨立審查:MINOR ISSUES。【已證明(數學)】
- **帶狀 + cross-fit CV**(E4,合成 T = 12、G = 8):相對變異 2.91,接近線性類下界 2.85;A6(λ = 1)為 88.9。「真實資料增益未知」。【TOY 模擬】
- **minimax CV**:最壞變異 0.628 對 band 0.745;n = 16 時估計 CV 有害(2.1×)。【TOY 模擬】
- **E9 bias-aware 收縮**:$f(v)=((1-v)S+v\varepsilon)^2+v^2\sigma^2/n$;勘誤:最壞偏差應為 $(1-v)\lvert S\rvert+v\varepsilon$。只當診斷。【已證明(數學)】
- **E6 最佳 pooling 公式**被 MC 否證;只保留「真實 $\tau\approx0.06$ 時 $\rho\approx1$ 幾乎最佳」。【TOY 模擬】
- **RB3 / RB3-V minimax 聚合**:閉式 $\omega^\circ=nAV^{-1}d/(1+nq)$(符號見 `rm_robustness/RB3V_CORRELATED_MINIMAX.md`);真實估計 body SD 0.418、tail 0.728、相關 0.109;尾段相對偏差 ≥ 1.5 時尾段權重為 0,R0-body 距最佳 ≤ 0.010%。【已證明(數學)】+【REAL GPU 實驗】(離線校準)
- **Huber 局部 credit**(H1):精確引理已測試;合成結果**資料不足**。
- 是否繼續:理論上支持 R0-body;CV 類方法需要離線估 $c^\star$,不推進為訓練方法。

---

## §13 Reward 反事實實驗

- **反事實編輯**(80 首 A0 × 13 種編輯;RM 整首 / 主體 24 s / 尾段 6 s / PQ):hum60_snr20 +0.261 / +0.007 / **+1.278** / +0.010;pink_snr20 +0.254 / +0.025 / +1.170 / **−1.003**;white_snr20 +0.271 / … / +1.157 / −1.057;repeat10 +0.296 / … / +1.427 / −0.092;lowpass4k −0.234 / … / −0.094 / −0.804;cut20_sil10 −1.094 / … / −2.720 / −0.379。→ RM 獎勵「尾段有聲音」,即使品質下降。【REAL GPU 實驗】(離線;`rm_robustness/results/RM_AMPLIFICATION_TABLES.md`)
- **訊號層**:A6 − A3 最後 1 秒相對音量 +38.5 / +39.0 dB;取消淡出比例 92.5 / 87.5%(A3 ≤ 2.5%)。【REAL GPU 實驗】
- **淡出細部剖面**(seed 46,5 秒窗、2.5 秒 hop;drop = (25–30 s 窗 − 主體平均)/ 主體跨曲 SD):

| 臂 | RM | PQ | CU | CE |
|---|---|---|---|---|
| A0 | −5.36 [−6.15, −4.62] | +0.16 [−0.14, +0.46] | −0.53 [−0.83, −0.23] | −2.31 [−2.73, −1.91] |
| A3 | −4.69 | +0.53 | +0.12 | −2.02 |
| A6 | −0.03 [−0.24, +0.18] | +0.18 | −0.01 | −0.26 |
| R0A6 | −5.53 | +0.49 | −0.19 | −2.65 |
| DMA6 | −3.89 | +0.48 | +0.30 | −1.55 |

RM 的尾段懲罰是**放大的**,不是完全錯的;R0-body 也拿掉了一部分與 CE 一致的訊號。【REAL GPU 實驗】
- **合成過度最佳化**(E3–E5):合成世界裡 A6 的真實品質都高於 A3,沒有重現「proxy 升、真品質降」。【TOY 模擬】
- 是否繼續:值得;新 RM 交付時先跑同一面板。

---

## §14 R0-body:定義與因果假說

### 14.1 定義(`rm_robustness/code/r0_body.py`)
$$\tilde r_{it}=\begin{cases}r_{it}, & t\le24\\[2pt] \bar r_{i,{\rm body}}=\frac1{24}\sum_{s\le24}r_{is}, & t>24\end{cases}\qquad(1\text{ 起算})$$
程式是 0 起算:`out[:, 24:] = rewards[:, :24].mean(-1, keepdim=True)`,即 bin 0–23 保留、bin 24–29 換成 0–23 的平均。在 reward 進入 credit 之前改寫,不改訓練檔。

### 14.2 性質(均勻 $q$、完整遮罩)
- 整首 reward = 主體平均:$R_i=\frac{24}{30}\bar r_{i,\rm body}+\frac{6}{30}\bar r_{i,\rm body}=\bar r_{i,\rm body}$。【已證明(數學)】
- A6 尾段局部 credit **恰為 0**:尾段 $\ell^0_{it}=0$,行平均為 0,且 $\sum_tq_t\,\overline{\ell^0_{\cdot t}}=\frac1G\sum_i(R_i-R_i)/\tilde\sigma=0$,列置中不改變尾段。尾段 frame 只保留全域權重 $w^g_i$。【已證明(數學)】
- 24 秒的切點是**看過 RM 偏差之後**選的(已揭露)。

### 14.3 因果假說
- H-loc:A6 的品質損失來自它把 credit 集中到 RM 有偏差的尾段。【理論假說】
- H-over / H-dir:損失來自更新過大 / 方向有害(§15 T3)。【理論假說】

### 14.4 2×2 factorial(seed 46;A3 / A6 × 原始 / R0-body)【REAL GPU 實驗】
- R0A6 − A6:PQ **+0.564 [+0.291, +0.827]**,CE +0.830,CU +0.924,PC −0.603,主體 RM +0.478,多樣性 +0.122($p=0.004$)。
- R0A6 − A3:PQ +0.087 [−0.038, +0.227];A6 − A3:PQ −0.477 [−0.711, −0.240];R0A3 − A3:+0.040。
- 交互作用 $I(\mathrm{PQ})$ **+0.523 [+0.301, +0.751]**(跨 job;同 job 內 +0.523 [+0.293, +0.746]);考慮 seed 變異($\tau^2=0.0125$)後 +0.52 [+0.21, +0.84]。
- R0A6 − A0:PQ +0.09 [−0.04, +0.24],RM +0.41;最後一窗 PQ +0.19 [+0.03, +0.38]。
- **混淆 F8**:R0A6 的 final-20 reference deviation 只有 A6 的 0.128 倍($1.06\times10^{-3}$ 對 $8.28\times10^{-3}$),效果與「位移變小」分不開。
- 正式驗收需要 seed 42(未做)。

### 14.5 是否繼續
值得(目前最有希望的方向),但須補 seed 42 並與位移匹配的對照比較。

---

## §15 全域 reference deviation

### 15.1 定義(`objective.py`)
$$D=\frac1B\sum_b\frac{\sum_{f,c}m_{bf}(v_\theta-v_{\rm ref})^2_{bfc}}{C\sum_fm_{bf}},\qquad \mathcal L=\mathcal L_{\rm policy}+c\,D,\ c=10^{-4}.$$
不是 KL、不是參數距離,是速度場均方差;on-policy 量測下限約 $1.7\times10^{-4}$。兩種量:on-policy(訓練紀錄)與 $D_{\rm fixed}$(128 個固定狀態 = 8 prompt × 2 個 A0 rollout × 8 個 timestep),log 的 Spearman 0.969。【REAL GPU 實驗】

### 15.2 數字【REAL GPU 實驗】
- final-20(2560):A3 $8.7\times10^{-4}$、A6_perm $4.8\times10^{-4}$、A6 $9.6\times10^{-3}$($5.8\times10^{-3}$–$1.7\times10^{-2}$)。
- 固定狀態 A6/A3 幾何平均 **9.72 [8.70, 10.89]**(19 配對 seed;on-policy 10.70 [8.97, 12.83])。這是**偏離比,不是梯度比**(梯度比 2.08×)。
- A7 崩潰時第 320 次更新附近 0.055(單點)/ 區塊平均 0.014;控制器穩定性門檻 0.05。
- 程式註解「健康 run 低於 0.005」**不成立**:通過 guard 的標準 A6 為 $5.8\times10^{-3}$–$1.7\times10^{-2}$。
- 與品質(n = 10,相關):PQ ~ log G 為 −0.49($p=0.15$),拿掉 A6 後 +0.54;DDPO 的 G = $5.3\times10^{-3}$ 但 PQ 最高 → 高全域偏離本身不對應低品質。【理論假說】(相關)

### 15.3 T3 位移匹配(seed 46)【REAL GPU 實驗】
- DMA6(lr $4.9\times10^{-6}=10^{-5}\times311/630$):final-20 $7.83\times10^{-4}$ = 1.02ε(匹配成功);PQ − A3 **−0.081 [−0.126, −0.036]**;PQ − A6 +0.396 [+0.139, +0.652](救回 83%);取消淡出 88% → 12%。H-over(ΔPQ ≥ −0.05 且下界 > −0.15)與 H-dir(ΔPQ < −0.10 且上界 < 0)**都不成立 → 不確定**。
- PDA6:0.32ε,匹配失敗(§19、§20)。
- 揭露:`t3_analysis.py` 寫於資料部分可見之後。seed 42 的 T3:**資料不足**。

### 15.4 是否繼續
全域約束管得住大小、管不住形狀(§16 命題 4);值得作為控制變數,不作為最終方法。

---

## §16 時間偏離分布

### 16.1 定義
$D_t$ = 第 $t$ 秒在固定狀態上的 $(v_\theta-v_{\rm ref})^2$ 平均;$p_t=D_t/\sum_sD_s$;$T_5=\sum_{t>25}p_t$(均勻 1/6);$S_{pr}=1/\sum p_t^2$;Rényi $S_q=e^{H_q}$;冪平均 $M_q=(\frac1T\sum D_t^q)^{1/q}$;$\mathrm{CVaR}_k$ = 前 $k$ 大的平均。偏度:**資料不足**(來源未計算)。

### 16.2 數學
- 命題 1:$G\le M_q\le M_{q'}\le\max_tD_t\le TG$,$\mathrm{CVaR}_k\le\frac TkG$。全域約束下單秒偏離最多可達 30ε。【已證明(數學)】
- 命題 2:$M_q=G(T/S_q)^{1-1/q}$,所以 $M_2=G\sqrt{T/S_{pr}}$(68 個 checkpoint ≤ $3\times10^{-16}$)。【已證明(數學)】
- 命題 3:$\partial\,\mathrm{KL}(p\Vert u)/\partial D_t=(\log p_t+H)/S$,不單調 → 純集中度正則不能當 trust region。【已證明(數學)】
- 命題 4:二次模型下全域懲罰的最小點 $\delta^\star(c)=H^{-1}g/(2c)$,$p_t$ 與 $c$ 無關。限制:實測形狀強烈依賴位移大小(lr $2.5\times10^{-6}$ 的 A6 $T_5=0.34$,與 A3 相同)。【已證明(數學)】(只到平衡點)

### 16.3 真實結果【REAL GPU 實驗】
| 家族 | n | $T_5$ | $S_{pr}$(秒) | G |
|---|---|---|---|---|
| A3 | 19 | 0.346 [0.324, 0.368] | 21.5 | $7.1\times10^{-4}$ |
| A6 | 20 | **0.735 [0.725, 0.744]** | 7.65 | $6.7\times10^{-3}$ |
| A6_perm | 17 | 0.311 [0.293, 0.332] | 24.6 | $4.1\times10^{-4}$ |
| DDPO A1(單點) | 1 | 0.168 | 29.7 | $5.3\times10^{-3}$ |
| R0A6 s46(單點) | 1 | 0.130 | 29.3 | $1.3\times10^{-3}$ |

- A6 − A3 配對 $\Delta T_5$ +0.390 [+0.371, +0.411];兩個 seed 分布不重疊。
- A6 − A3 的**超額**偏離有 78.2% [77.3, 79.1] 在最後 5 秒(這與 A6 自身的 $T_5=0.735$ 是不同的量)。
- 集中隨訓練累積:第 320 次更新時 A6 $T_5$ 已 0.54–0.58。
- PQ ~ $T_5$ Spearman −0.77($p=0.013$,n = 10);低品質三點都是已訓練的 A6,與取消淡出共線。【理論假說】(相關)

### 16.4 是否繼續
值得:集中度量測穩健;下一步是直接約束形狀(§17)。

---

## §17 M2 時間信任域(推導與實作)

### 17.1 問題
全域約束 $G\le\varepsilon$ 不改時間形狀(命題 4),A6 的偏離仍集中在尾段。

### 17.2 推導
**可分離模型(命題 C)。** 第 $t$ 秒位移 $\delta_t$,$D_t=\delta_t^\top H_t\delta_t$,一階增益 $g_t^\top\delta_t$。最佳方向 $\delta_t\propto H_t^{-1}g_t$ 給出增益 $\sqrt{q_tD_t}$,$q_t=g_t^\top H_t^{-1}g_t$。解
$$\max\sum_t\sqrt{q_tD_t}\ \ \text{s.t.}\ \ M_p(D)=\Big(\sum_ta_tD_t^p\Big)^{1/p}\le\varepsilon .$$
Lagrange 條件 $\tfrac12\sqrt{q_t}D_t^{-1/2}=\nu\,p\,a_tD_t^{p-1}$,得 $D_t\propto(q_t/a_t^2)^{1/(2p-1)}$;均勻 $a_t$ 時 $D_t\propto q_t^{1/(2p-1)}$。$p=1$(全域):$D_t\propto q_t$;$p=2$:$D_t\propto q_t^{1/3}$;$p\to\infty$:均勻。【已證明(數學)】(模型下)

**同全域偏離下的效率。** 兩個解都正規化到相同的全域 $G$(控制器追的是未加權 $G$):
$$\frac{J_{M_2}}{J_G}=\frac{\sum_tq_t^{2/3}}{\sqrt{\sum_tq_t^{1/3}\sum_tq_t}}\le1\quad(\text{Cauchy–Schwarz}).$$
M2 犧牲一階增益,把偏離從尾段重新分配到主體。【已證明(數學)】

**完全耦合反例(命題 D)。** $H_t=h_tH$(所有秒共用一個參數方向)時,形狀固定為 $p_t\propto h_t$,M2 與全域懲罰相同。【已證明(數學)】

**梯度等價(命題 B)。** $M_p$ 是 1 次齊次,Euler:$\sum_tD_t\partial M_p/\partial D_t=M_p$;
$$\frac{\partial M_p}{\partial D_t}=a_t\rho_t,\qquad \rho_t=\Big(\frac{D_t}{M_p(D)}\Big)^{p-1}.$$
所以在 $D=\bar D$ 處,$c\,M_p(D)$ 的梯度等於 $c\sum_ta_t\rho_t(\bar D)D_t$ 的梯度(常數項由 Euler 消去)。$\bar D$ 是 detach 的滑動平均,偏差 $O(1/n)$,滯後 ≤ 視窗長度。$p=2$ 時 $0\le\rho_t\le1/\sqrt{a_t}\approx5.5$,$\sum_ta_t\rho_t=G/M_2\le1$:**重新分配,不是加強**。恆等式 $M_2=G\sqrt{\sum_t\pi_t^2/a_t}$,$\pi_t=a_tD_t/G$。【已證明(數學)】

### 17.3 實作的損失(私有 repo,`<private>/ttr_train.py`)
$$\mathcal L=\mathcal L_{\rm NFT}+c_{\min}D+(c-c_{\min})\sum_ta_t\rho_tD_t,\qquad \rho_t=\big(\bar D_t/M_p(\bar D)\big)^{p-1},\qquad M_p=\Big(\sum_ta_t\bar D_t^p\Big)^{1/p}.$$
- $a_t=1/30$ **精確**(由執行紀錄核對:每秒 400 個元素、共 12000 個)。
- $\bar D_t$:最近若干次更新的逐秒剖面平均(detach);剖面全為 0 時 $\rho\equiv1$。
- 只有 $c>c_{\min}$ 時加入塑形項;`nft_loss` 以 $c_{\min}$ 呼叫。
- **PD3A6:$p=1$**($\rho\equiv1$,等於全域懲罰 + v3 控制器);**M23A6:$p=2$**。兩格用同一個控制器、追同一個未加權全域偏離 → 依設計匹配。
- 命題 A:$c=c_{\min}$ 時與正式訓練器逐位元相同;$\rho\equiv1$ 時等於 PDA6(相對誤差 ≤ $10^{-6}$)。【已證明(數學)】+ 程式測試

### 17.4 預測與預先登記
- 代理預測(以未約束剖面當 $p=1$ 穩態,$q_t\propto D_t$):seed 46 第 320 次更新代理 $T_5$ 0.575 → 0.272,$J/J_G=0.94$,主體增益 ×1.31(較可信);A6 20 seed 代理 0.735 → 0.324,主體增益 ×1.60。【理論假說】
- 前置條件:C1 final-20 偏離 ∈ [0.5ε, 2ε];C2 兩格全域偏離比 ∈ [1/1.3, 1.3];C3 A3 / A6 再生成 24/24 逐位元一致。
- H1 判讀:$\Delta T_5\le-0.08$ 且 CI < 0 為「降低」;$\lvert\Delta T_5\rvert<0.04$ 且 CI ⊂ (−0.1, 0.1) 為「無效」。H3 品質:ΔPQ ≥ +0.10 且 CLAP/MuQ ≥ −0.01、CE/CU ≥ −0.10 為「較好」;ΔPQ ≤ −0.10 或 CLAP/MuQ ≤ −0.02 為「較差」。決策規則 5 轉向 CVaR5。獨立 Claude 審查:ADOPT(6 個 MINOR)。

### 17.5 結果
PD3A6 / M23A6 正在跑:**資料不足**(撰寫中,今晚補完)。

---

## §18 CVaR 與其他候選約束

| 類型 | 約束 | 乘子數 | 每秒係數 $c_t$ |
|---|---|---|---|
| (G) 全域 | $G\le\varepsilon$ | 1 | $\lambda/T$ |
| (P) 分區 | 區塊平均 ≤ $\varepsilon_k$ | K | $\lambda_{k(t)}/\lvert B_{k(t)}\rvert$ |
| (T) 逐秒 | $D_t\le\varepsilon_t$ | 30 | $\lambda_t$ |
| (R) 集中度正則 | $+\mu\,\Omega(p)$ | 0–1 | $\mu\,\partial\Omega/\partial D_t$ |
| (Q) 冪平均 / CVaR | $M_q\le\varepsilon$ 或 $\mathrm{CVaR}_k\le\varepsilon$ | 1 | $\frac\lambda T(D_t/M_q)^{q-1}$;CVaR 為 $\lambda/k$ × 1[t 在前 k 大] |

- CVaR5 的穩態為封頂形式 $D_t=\min(q_t/(4\lambda^2),\tau)$,不可微(前 k 集合會切換)(命題 F)。【已證明(數學)】(模型下)
- 估計雜訊:逐秒 SE 約為全域的 $\sqrt T\approx5.5$ 倍;max 的 plug-in 偏高(上界 $\sigma\sqrt{2\log T}=2.61\sigma$)。(T) 需 30 個耦合控制器,不建議;(R) 不單調,不建議。【理論假說】
- 各泛函與 PQ 的 Spearman(n = 10):G −0.49、$M_2$ −0.50、CVaR5 −0.60、max −0.66;拿掉 A6 後符號改變;ρ(max) − ρ(G) 區間 [−0.62, 0.00] → 差異在雜訊內。【REAL GPU 實驗】(相關)
- CVaR 的 GPU 實驗:**本專案未探索**(只有設計)。

---

## §19 自適應正則控制器(v1 / v2 / v3)

**v1 / v2(`dual_reference`,用於 PDA6)。**
$$\hat D_u=\text{最近 10 次更新的平均},\qquad c\leftarrow\mathrm{clip}\Big(c\cdot\exp\big(k\,\mathrm{clip}(\hat D_u/\varepsilon-1,-\delta,\delta)\big),c_{\min},c_{\max}\Big),$$
$k=1$、$\delta=0.2$、$c_{\min}=c_{\rm init}=10^{-4}$、$c_{\max}=10^4$;ε 為 A3 對照的 final-20(seed 42 $1.5\times10^{-3}$,seed 46 $7.7\times10^{-4}$)。v2 加 anti-windup:視窗平均與最新值落在 ε 兩側時 $c$ 不動。【已證明(數學)】(程式轉寫;重播 400 組隨機序列完全一致)

**PDA6(v2,seed 46)軌跡**【REAL GPU 實驗】:第 287 次更新啟動;第 390–408 次 $c$ 從 15 升到 138;$c\approx50$–90 時 $D$ 才下降;之後每次 ×0.82($=e^{-0.2}$),第 483 次回到 $c_{\min}$;之後 150 次 $D$ 停在約 $2\times10^{-4}$(同期 A6 從 $2.9\times10^{-3}$ 長到 $1.5\times10^{-2}$)。final-20 $2.45\times10^{-4}$ = 0.32ε → 匹配失敗。PDA6 − A3:PQ −0.012 [−0.131, +0.107],RM −0.198 [−0.241, −0.157];主體 RM 增益只有 A3 的約 40%。失效模式:過衝後凍結(§20)。

**v3(用於 PD3A6 / M23A6)。** 啟動前 $c=c_{\min}$;$\hat D$ 首次超過 ε 時 $c\leftarrow\max(c,c_{\rm act})$,之後永遠啟動;啟動後 $e=\mathrm{clip}(\hat D/\varepsilon-1,\pm\delta)$,若最新 $D_u$ 與 $\hat D$ 在 ε 兩側則 $e=0$;$c\leftarrow\mathrm{clip}(c\,e^{ke},c_{\min},c_{\max})$。$c_{\min}=10^{-4}$、$c_{\rm act}=3$、$\delta=0.05$、$c_{\max}=100$、視窗 10、$k=1$。
- 以約 15 次更新的量測滯後估計,過衝上限 $e^{0.75}\approx2.1$(v2 約 $e^3\approx20$)。
- 由 $c_{\rm act}$ 衰減回 $c_{\min}$ 至少 $\ln(3/10^{-4})/0.05\approx206$ 次;由 $c_{\max}$ 約 276 次。【已證明(數學)】
- v3 的重播:未完成;真實結果**資料不足**(撰寫中,今晚補完)。

---

## §20 AdamW 二階矩膨脹與恢復

### 20.1 模型與推導
$v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2$,$\hat v_t=v_t/(1-\beta_2^t)$,$\beta_2=0.999$。平穩基線 $\mathbb E g^2=\sigma^2$ 時 $v^{\rm base}_t=\sigma^2(1-\beta_2^t)$。把尖峰期(更新 $s\in$ 380–420)的超額集中在 $s_1$:
$$v^{\rm spike}_t\approx v^{\rm base}_t+A\sigma^2\beta_2^{t-s_1},\qquad A=(1-\beta_2)E,\qquad E=\sum_{s\in\rm spike}\Big(\frac{g_s^2}{\sigma^2}-1\Big).$$
膨脹因子與有效步長:
$$F(t)=\frac{\hat v^{\rm spike}_t}{\hat v^{\rm base}_t}=1+\frac{A\,\beta_2^{\,t-s_1}}{1-\beta_2^{\,t}},\qquad \text{步長倍數}\approx1/\sqrt{F(t)} .$$
恢復到 $\sqrt F=\rho$ 的時間是方程
$$A\,\beta_2^{\,t-s_1}=(\rho^2-1)\,(1-\beta_2^{\,t})$$
的**精確根**(沒有閉式;忽略 $1-\beta_2^t$ 的閉式 $s_1+739$ 是錯的)。【已證明(數學)】(模型下:平穩基線、尖峰集中於一點)

### 20.2 代入 PDA6(seed 46)
- 基線 $b^2=3.95\times10^{-4}$(更新 201–287),$E=6283$,$A=6.28$。
- $F(640)\approx$ **11.2–11.7**($s_1=380/400/420$),步長倍數 0.29–0.30。
- $\sqrt F=2$ 在第 **1401 / 1416 / 1432** 次更新,約為尖峰後 **1010** 次(不是 739);$\sqrt F=1.5$ 在 2121 / 2139 / 2157。
- Monte Carlo:$F(640)=11.45$,$\sqrt F=2$ 在 1417、1.5 在 2139。【TOY 模擬】
- 模型預測 PDA6 / A3 步長 0.34,實測 0.33。【理論假說】(模型對實測)

### 20.3 真實量測【REAL GPU 實驗】
- 梯度範數(裁剪前,但 max 1.0 的裁剪從未觸發):PDA6 第 380–420 次平均 0.156(峰值 0.78),平常 0.015–0.02。
- 第 640 步:rms$(\hat m/(\sqrt{\hat v}+\epsilon))$ PDA6 0.091、A3 0.276、A6 0.578;$\sqrt{\text{mean }\hat v}$ PDA6 / A3 = 5.0。注意:「5.01 對 5.0」是**恆等式**(紀錄與 checkpoint 一致),不是機制驗證;比值依賴基準(PDA6 / A6 1.56、PDA6 / DMA6 3.50)。
- 第 640 步的 $\sum\hat v$ 有 91.5% 來自更新 380–420。

### 20.4 文獻
Bai et al., ICML 2026(PMLR 306),"Adaptive Preconditioners Trigger Loss Spikes in Adam":方向相反(他們是 $v$ 衰減使步長變大而引發 loss spike;我們是梯度尖峰使 $v$ 膨脹而步長縮小、策略凍結)。**只讀過摘要。**

### 20.5 限制與是否繼續
- 單 seed、單一事件;尖峰集中於一點是近似。
- 這解釋了 PDA6 為何約束解除後仍凍結,也是 v3 把 $\delta$ 降到 0.05、$c_{\max}$ 降到 100 的原因。值得在 v3 結果出來後檢查假說 H-A(膨脹重現:$\sqrt{\text{mean }\hat v}$ / A6 代理 > 2 且 rms < 0.15)與 H-B(長期低於 ε 或凍結重現)。

---

## 附錄:來源之間的矛盾

1. rm_ab 準確率 0.6988 / 0.703 / 0.71(差在是否含系統偏移與四捨五入)。
2. advantage 標準差:早期 DDPO 用無偏(ddof = 1),TNFT 用母體(ddof = 0)。
3. A7 在第 320 次更新的偏離:0.014(80 次更新區塊平均)對 0.055(單點)。
4. 訓練程式註解「健康 run < 0.005」與通過 guard 的 A6($5.8\times10^{-3}$–$1.7\times10^{-2}$)衝突。
5. R0-body「$t\le24$」只在 1 起算成立;程式 0 起算為 bin 0–23。
6. 「78%」(A6 − A3 超額)與「74%」(A6 自身 $T_5$)是不同的量。
7. 「9.7 倍」是偏離比,梯度範數比是 2.08 倍。
8. PDA6 的 $c$ 峰值 138(T3 中間報告)對 141(TTR 方法文件);啟動時點預測 290、實際 287。
9. 尾段視窗 5 秒($T_5$)與 6 秒(RM tail、R0-body)不一致。
10. FINE_PROFILE 文字寫「比任何 Audiobox 軸大 2–30 倍」,但 A0 的 PC drop −4.09 只小 1.3 倍;「每窗 PQ 低 0.3–0.4」實際為 0.13–0.46。
11. R0-body 被一份文件歸為 credit 端修正,另一份(RB5 v1.1)歸為 reward 端。
12. 「一般不存在 UMVUE」已降為猜想,但部分舊文字仍照舊寫;E9 最壞偏差正文與勘誤不同。
13. Adam 恢復時間:舊閉式 739 次已被精確根(約 1010 次)取代。
14. D1(n = 6)已作廢,與 D1-ext(n = 38)方向相反的 P4 / P8 只以 D1-ext 為準。


---

<!-- Part IV · 實驗結果 · BENCHMARK.md -->

# BENCHMARK:里程碑主表(2026-12-15)

固定 ACE-Step 上的 diffusion RL(DiffusionNFT / DDPO 與時間 credit)。本檔彙整到 2026-12-15 下午為止的全部自動指標 benchmark。

- **資料截止:** 叢集評估結果檔最後寫入 2026-12-14(UTC);controller ledger 讀取於 2026-12-15 06:07 UTC。PD3A6 / M23A6(TTR pair)與 seed-46 DDPO 的結果檔在讀取時不存在，全部標為 Pending。
- **全部是 REAL GPU 生成與評估。** 沒有玩具模型數字。每個數字的來源列在 §9 與 `evidence/SOURCES.md`;機器可讀版本在 `evidence/`。
- **Pending** = 正在跑、已排程或在等 GPU;**N/A** = 沒有量測或不適用。
- 本檔的主表數字由 `evidence/per_clip_anonymised.csv` 重算(配對 bootstrap、sign-flip、Holm);與 12/15 晚間報告和 meeting 簡報逐項核對過，差異見 §8。

## 0. 讀法(先看)
1. **每個 seed 家族 / 評估面板一張主表，不跨家族比較或排名絕對數字。** 不同家族的生成種子不同(F46 與 F42 的 24 個 prompt 相同，但生成種子不同),而且卡型不同(F46 = RTX 5070 Ti;F42 混合，見 §2)。
2. 每個家族內，所有臂共用同一組 24 個 development prompt 與同一組生成種子(叢集檢查：每個 prompt 只有一個生成種子，配對比例 1.0)。
3. **RM 是被最佳化的 reward 本身**(AIME 逐秒 RM),不能當獨立品質證據。Audiobox、MuQ、CLAP 是獨立的自動指標，但都沒有人工聽測驗證。
4. 每個訓練設定只有一個訓練 seed(F43 / F44 是額外的 A3 / A6 seed)。CI 只含 prompt 抽樣，不含訓練隨機性。
5. 粗體 = 95% CI 不含 0(未校正);† = 在 §3 定義的 Holm 族內校正後 p < 0.05。

## 1. 指標定義
| 指標 | 定義 | 計算位置 |
|---|---|---|
| Audiobox PQ / CE / CU / PC | Audiobox Aesthetics 四軸(production quality / content enjoyment / content usefulness / production complexity),0–10;16 kHz mono,10 s 窗。PC 越高代表越複雜，不代表越好 | 叢集 CPU 評估 |
| MuQ 文字 | MuQ-MuLan-large:caption 與整段音訊 embedding 的 cosine | 叢集 CPU |
| **CLAP-s**(sidecar) | `laion/clap-htsat-unfused`(transformers,固定 revision),生成當下的 float 波形重取樣到 48 kHz mono,[10 s, 20 s) 一個窗，原始 caption | 生成 job 內(GPU) |
| **CLAP-m**(`CLAP_center10s_music`) | `laion_clap` HTSAT-base 音樂版 `music_audioset_epoch_15_esc_90.14.pt`(fadtk 的 clap-laion-music),讀存檔 16-bit WAV,[10 s, 20 s) 一個窗 | 叢集 CPU |
| MQAScore | 沿用 HW3 程式(tag 抽取 + 音樂問答)。評估 job 尚未執行 | **Pending** |
| MuQ-Eval | 本機與叢集都找不到任何結果 | **N/A** |
| RM 全段 / 主體 / 尾段 | 訓練用 AIME RM 的逐秒 reward r_1..r_30:全段 = 30 秒平均，主體 = 0–24 s 平均，尾段 = 24–30 s(最後 6 秒)平均。全段 = 0.8·主體 + 0.2·尾段 | 面板 sidecar 的 `r` |
| 取消淡出比例 | last1_rel_db > −10 dB 的比例;last1_rel_db = 最後 1 秒 RMS 位準 − 主體 [5, 25) s 位準 | 叢集 CPU(signal) |
| 尾段靜音秒數 | 最後一段連續 50 ms frame RMS < 1e−3 的秒數(eval_extension_signal)。**另有兩種定義**:sidecar 的整數秒版本(MEASUREMENT_RESULTS 用),見 §8 | 叢集 CPU(signal) |
| FD vs MusicCaps-322 | fadtk embedding(VGGish 128-d、MERT-v1-95M L12 768-d、CLAP-music 512-d)對 322 首 MusicCaps 的 Fréchet distance。**不是標準 FAD**(reference 長度與 prompt 不同,n = 24 首，FD 在此 n 偏高),只作家族內描述 | 叢集 CPU |
| 多樣性 | 同一臂 24 首(一首 / prompt)兩兩 cosine 距離的平均(MuQ 或 CLAP-music embedding);無法分出 prompt 內多樣性 | 叢集 CPU |
| G(全域 reference 偏離) | 128 個共同固定狀態上 ‖v_θ − v_ref‖² 的平均(D_fixed) | 零更新量測 job |
| T5(偏離時間集中度) | 逐秒偏離 D_t 的最後 5 秒占比 Σ_{t≥25} D_t / Σ_t D_t;均勻為 1/6 = 0.167 | 由 D_fixed_by_second 計算 |
| 訓練成本 | updates / generated samples / 訓練 wall-clock(run 的 summary.json)/ controller ledger 分鐘(每個 job 的預約計費值，可能涵蓋兩臂與評估面板，不是實測) | 叢集 |

## 2. 主表(每個家族一組表)

### 2.1 家族 F46:seed 46 development panel
- 24 個 development prompt,一首 / prompt,所有臂同一組生成種子;全部在 RTX 5070 Ti 生成。A3 / A6 在各 job 的再生成逐首一致(叢集特徵最大差 ≤ 1e−6,RM 完全相同)。

**(a) 品質與文字對齊(平均,n = 24)**

| 臂 | 說明 | PQ | CE | CU | PC | MuQ 文字 | CLAP-s | CLAP-m | MQAScore | MuQ-Eval |
|---|---|---|---|---|---|---|---|---|---|---|
| A0 | ACE-Step base(LoRA B = 0,未訓練) | 7.604 | 6.968 | 7.641 | 5.368 | 0.197 | 0.465 | 0.237 | Pending | N/A |
| A3 | DiffusionNFT,原 credit,lr 1e−5,2560 samples | 7.612 | 7.117 | 7.714 | 5.479 | 0.204 | 0.456 | 0.199 | Pending | N/A |
| A6 | NFT + 時間 credit(double-centred),lr 1e−5,2560 | 7.134 | 6.227 | 6.847 | 5.852 | 0.093 | 0.417 | 0.175 | Pending | N/A |
| R0A3 | A3 + R0-body(訓練時尾段 6 s reward 換成主體平均) | 7.652 | 6.980 | 7.684 | 5.272 | 0.205 | 0.465 | 0.222 | Pending | N/A |
| R0A6 | A6 + R0-body | 7.698 | 7.057 | 7.770 | 5.249 | 0.189 | 0.446 | 0.197 | Pending | N/A |
| PDA6 | A6 + 全域 dual 約束(controller v2;偏離匹配失敗 0.32ε) | 7.600 | 7.059 | 7.681 | 5.466 | 0.188 | 0.467 | 0.221 | Pending | N/A |
| DMA6 | A6 + 降 lr 4.9e−6(偏離匹配 1.02ε) | 7.531 | 7.086 | 7.636 | 5.592 | 0.180 | 0.460 | 0.208 | Pending | N/A |
| PD3A6 | A6 + 全域懲罰(controller v3,TTR pair)(ttr3_pd_lane2_s46 執行中(ledger ATTEMPT)) | Pending | Pending | Pending | Pending | Pending | Pending | Pending | Pending | N/A |
| M23A6 | A6 + M2 時間形狀懲罰(controller v3,TTR pair)(ttr3_m2_lane1_s46 執行中(ledger ATTEMPT)) | Pending | Pending | Pending | Pending | Pending | Pending | Pending | Pending | N/A |
| A1 DDPO(s46) | DDPO lr 3e−4,640 updates,同設定換 seed(launcher 審查中,尚未進 ledger) | Pending | Pending | Pending | Pending | Pending | Pending | Pending | Pending | N/A |

**(b) RM 與結尾行為(平均,n = 24)**

| 臂 | RM 全段 | RM 主體 0–24 s | RM 尾段 24–30 s | 取消淡出比例 | 尾段靜音秒數 | last1_rel_db |
|---|---|---|---|---|---|---|
| A0 | −0.238 | +0.065 | −1.447 | 0.00 | 1.80 | −42.4 |
| A3 | +0.084 | +0.273 | −0.670 | 0.00 | 0.99 | −40.9 |
| A6 | −0.030 | −0.025 | −0.050 | 0.88 | 0.00 | −2.7 |
| R0A3 | −0.109 | +0.203 | −1.356 | 0.00 | 1.70 | −42.7 |
| R0A6 | +0.174 | +0.453 | −0.940 | 0.00 | 1.73 | −44.1 |
| PDA6 | −0.114 | +0.111 | −1.013 | 0.00 | 1.21 | −41.8 |
| DMA6 | +0.029 | +0.192 | −0.624 | 0.12 | 0.89 | −38.6 |
| PD3A6 | Pending | Pending | Pending | Pending | Pending | Pending |
| M23A6 | Pending | Pending | Pending | Pending | Pending | Pending |
| A1 DDPO(s46) | Pending | Pending | Pending | Pending | Pending | Pending |

**(c) 分布與多樣性(FD 不是標準 FAD;n = 24 首 / 臂)**

| 臂 | FD-VGGish vs MC | FD-MERT vs MC | FD-CLAP vs MC | 多樣性 MuQ [95% CI] | 多樣性 CLAP [95% CI] |
|---|---|---|---|---|---|
| A0 | 6.10 | 24.77 | 0.54 | 0.461 [0.401, 0.522] | 0.485 [0.434, 0.537] |
| A3 | 6.52 | 25.61 | 0.56 | 0.440 [0.387, 0.496] | 0.445 [0.396, 0.496] |
| A6 | 7.18 | 22.27 | 0.72 | 0.325 [0.238, 0.399] | 0.385 [0.322, 0.445] |
| R0A3 | 6.60 | 25.52 | 0.56 | 0.467 [0.410, 0.523] | 0.456 [0.410, 0.502] |
| R0A6 | 7.63 | 28.03 | 0.62 | 0.448 [0.382, 0.514] | 0.390 [0.347, 0.432] |
| PDA6 | 5.93 | 24.35 | 0.56 | 0.453 [0.398, 0.511] | 0.468 [0.423, 0.515] |
| DMA6 | 6.17 | 24.36 | 0.55 | 0.454 [0.396, 0.514] | 0.458 [0.409, 0.509] |
| PD3A6 | Pending | Pending | Pending | Pending | Pending |
| M23A6 | Pending | Pending | Pending | Pending | Pending |
| A1 DDPO(s46) | Pending | Pending | Pending | Pending | Pending |

**(d) 參考偏離與訓練成本**

| 臂 | G(固定狀態) | T5 | D_logged final-20 | 訓練 GPU | updates | samples | 訓練 wall-clock(分) | ledger 分鐘(job) |
|---|---|---|---|---|---|---|---|---|
| A0 | 0(定義) | N/A(未定義) | N/A(未訓練) | — | 0 | 0 | 0 | 110(`meas_a0_fixdev_lane1`) |
| A3 | 8.03e−4 | 0.338 | 7.71e−4 | RTX 5070 Ti | 640 | 2560 | 174.5 | N/A(封存 run,早於 ledger) |
| A6 | 6.52e−3 | 0.737 | 8.28e−3 | RTX 5070 Ti | 640 | 2560 | 176.6 | N/A(封存 run,早於 ledger) |
| R0A3 | N/A(未量測) | N/A(未量測) | N/A(未記錄) | RTX 5070 Ti | 640 | 2560 | 174.6 | 215(`fact_r0_a3_lane1_s46`) |
| R0A6 | 1.32e−3 | 0.130 | 1.06e−3 | RTX 5070 Ti | 640 | 2560 | 174.3 | 210(`fact_r0_a6_*_s46`) |
| PDA6 | N/A(未量測) | N/A(未量測) | 2.45e−4 | RTX 5070 Ti | 640 | 2560 | 174.6 | 225(`dm_pd_lane1_s46`) |
| DMA6 | N/A(未量測) | N/A(未量測) | 7.83e−4 | RTX 5070 Ti | 640 | 2560 | 173.0 | 225(`dm_lr_lane1_s46`) |
| PD3A6 | Pending | Pending | Pending | Pending | Pending | Pending | Pending | 260(`ttr3_pd_lane2_s46`,ATTEMPT) |
| M23A6 | Pending | Pending | Pending | Pending | Pending | Pending | Pending | 260(`ttr3_m2_lane1_s46`,ATTEMPT) |
| A1 DDPO(s46) | Pending | Pending | Pending | Pending | Pending | Pending | Pending | Pending(規劃 230,見晚間報告預算表) |

- D_logged final-20 = 訓練紀錄最後 20 次更新的 reference 偏差平均;「N/A(未記錄)」= `fixdev_analysis.json` 與 T3_S46_RESULTS 都沒有這個 checkpoint 的值。G / T5「N/A(未量測)」= 不在零更新固定狀態量測內。
- ledger 分鐘是每個 job 的預約 / 計費值：R0A3 / R0A6 / PDA6 / DMA6 的 job 各含一臂訓練與一個評估面板(含 A3 / A6 再生成);`meas_a0_fixdev_lane1`(110)同時涵蓋 F46 與 F42 的 A0 面板和固定狀態量測，實際用時約 16 分鐘(MEASUREMENT_RESULTS)。規劃分鐘(270 / 260 / 230)取自 12/15 晚間報告的預算表。
- 訓練 wall-clock 取自 checkpoint 所屬 run 的 summary.json(elapsed_seconds;各 run 的訓練紀錄都從第 1 次更新開始)。封存的 A3 / A6 run 早於 controller ledger。

### 2.2 家族 F42:seed 42 development panel
- 24 個 development prompt(與 F46 同一組 prompt、不同生成種子)。A0 / A3 / A6 在量測 job 的 RTX 5070 Ti 再生成;其他臂在 RTX 5090 生成。
- 同一 checkpoint 跨卡型(A3:5090 − 5070 Ti):逐首 PQ 差 SD 0.11(最大 0.47),平均差 −0.006 [−0.057, +0.034];RM 逐首 SD 0.023。所以 5090 臂相對 A0 的對比含跨卡雜訊(見 §3、§8)。

**(a) 品質與文字對齊(平均,n = 24)**

| 臂 | 說明 | PQ | CE | CU | PC | MuQ 文字 | CLAP-s | CLAP-m | MQAScore | MuQ-Eval |
|---|---|---|---|---|---|---|---|---|---|---|
| A0 | ACE-Step base(LoRA B = 0,未訓練) | 7.481 | 6.828 | 7.391 | 5.350 | 0.212 | 0.490 | 0.266 | Pending | N/A |
| A3 | DiffusionNFT,原 credit,lr 1e−5,2560 samples | 7.383 | 7.086 | 7.464 | 5.532 | 0.229 | 0.500 | 0.264 | Pending | N/A |
| A6 | NFT + 時間 credit(double-centred),lr 1e−5,2560 | 7.261 | 6.725 | 7.068 | 5.989 | 0.146 | 0.453 | 0.213 | Pending | N/A |
| A3(5090 再生成) | 與 A3 同一 checkpoint,在 RTX 5090 重新生成(5090 臂的同卡參照) | 7.377 | 7.082 | 7.448 | 5.529 | 0.220 | 0.497 | 0.258 | Pending | N/A |
| A1 DDPO lr3e−4 @2560 | A1 DDPO,fair-tuned lr 3e−4,2560 | 7.658 | 7.225 | 7.649 | 5.608 | 0.227 | 0.496 | 0.246 | Pending | N/A |
| A1 DDPO lr1e−4 @1280 | A1 DDPO,LR screen lr 1e−4,1280 | 7.517 | 6.914 | 7.481 | 5.291 | 0.210 | 0.483 | 0.271 | Pending | N/A |
| A1 DDPO lr6e−4 @1280 | A1 DDPO,LR screen lr 6e−4,1280 | 7.718 | 7.178 | 7.634 | 5.513 | 0.177 | 0.470 | 0.229 | Pending | N/A |
| A3 @1280 | A3 run 第 320 次更新的 milestone(1280 samples) | 7.392 | 6.862 | 7.371 | 5.454 | 0.218 | 0.493 | 0.263 | Pending | N/A |
| A3 lr4e−5 @640 | A3,LR screen lr 4e−5,640 | 7.449 | 7.007 | 7.516 | 5.534 | 0.227 | 0.489 | 0.267 | Pending | N/A |
| A6 lr4e−5 @640 | A6,LR screen lr 4e−5,640 | 7.116 | 6.441 | 6.856 | 6.022 | 0.128 | 0.460 | 0.205 | Pending | N/A |
| A3 lr2.5e−6 @640 | A3,LR screen lr 2.5e−6,640 | 7.496 | 6.838 | 7.407 | 5.353 | 0.216 | 0.493 | 0.271 | Pending | N/A |
| A6 lr2.5e−6 @640 | A6,LR screen lr 2.5e−6,640 | 7.492 | 6.836 | 7.400 | 5.351 | 0.214 | 0.493 | 0.274 | Pending | N/A |
| R0A6(s42) | factorial seed 42(正式驗收需要)(等 RTX 5090) | Pending | Pending | Pending | Pending | Pending | Pending | Pending | Pending | N/A |
| R0A3(s42) | factorial seed 42(等 RTX 5090) | Pending | Pending | Pending | Pending | Pending | Pending | Pending | Pending | N/A |
| DMA6(s42) | T3 seed 42(等 RTX 5090,讓位) | Pending | Pending | Pending | Pending | Pending | Pending | Pending | Pending | N/A |
| PDA6(s42) | T3 seed 42(等 RTX 5090,讓位) | Pending | Pending | Pending | Pending | Pending | Pending | Pending | Pending | N/A |

**(b) RM 與結尾行為(平均,n = 24)**

| 臂 | RM 全段 | RM 主體 0–24 s | RM 尾段 24–30 s | 取消淡出比例 | 尾段靜音秒數 | last1_rel_db |
|---|---|---|---|---|---|---|
| A0 | −0.225 | +0.040 | −1.283 | 0.00 | 1.83 | −41.7 |
| A3 | +0.038 | +0.215 | −0.670 | 0.00 | 0.93 | −41.4 |
| A6 | +0.099 | +0.102 | +0.091 | 0.92 | 0.00 | −3.4 |
| A3(5090 再生成) | +0.035 | +0.213 | −0.676 | 0.00 | 1.00 | −41.4 |
| A1 DDPO lr3e−4 @2560 | −0.030 | +0.151 | −0.753 | 0.00 | 1.31 | −40.3 |
| A1 DDPO lr1e−4 @1280 | −0.180 | +0.086 | −1.247 | 0.00 | 1.58 | −41.5 |
| A1 DDPO lr6e−4 @1280 | −0.018 | +0.226 | −0.992 | 0.00 | 0.89 | −39.1 |
| A3 @1280 | −0.127 | +0.099 | −1.029 | 0.00 | 1.32 | −41.9 |
| A3 lr4e−5 @640 | −0.055 | +0.148 | −0.866 | 0.00 | 1.46 | −42.3 |
| A6 lr4e−5 @640 | −0.029 | −0.020 | −0.068 | 1.00 | 0.00 | −0.9 |
| A3 lr2.5e−6 @640 | −0.226 | +0.037 | −1.279 | 0.00 | 1.84 | −41.7 |
| A6 lr2.5e−6 @640 | −0.225 | +0.040 | −1.284 | 0.00 | 1.75 | −41.7 |
| R0A6(s42) | Pending | Pending | Pending | Pending | Pending | Pending |
| R0A3(s42) | Pending | Pending | Pending | Pending | Pending | Pending |
| DMA6(s42) | Pending | Pending | Pending | Pending | Pending | Pending |
| PDA6(s42) | Pending | Pending | Pending | Pending | Pending | Pending |

**(c) 分布與多樣性(FD 不是標準 FAD;n = 24 首 / 臂)**

| 臂 | FD-VGGish vs MC | FD-MERT vs MC | FD-CLAP vs MC | 多樣性 MuQ [95% CI] | 多樣性 CLAP [95% CI] |
|---|---|---|---|---|---|
| A0 | 4.96 | 24.60 | 0.52 | 0.470 [0.415, 0.520] | 0.563 [0.507, 0.611] |
| A3 | 5.24 | 24.10 | 0.51 | 0.508 [0.448, 0.563] | 0.505 [0.442, 0.568] |
| A6 | 6.26 | 23.50 | 0.63 | 0.325 [0.252, 0.396] | 0.409 [0.365, 0.451] |
| A3(5090 再生成) | 5.22 | 24.14 | 0.51 | 0.514 [0.454, 0.570] | 0.505 [0.443, 0.566] |
| A1 DDPO lr3e−4 @2560 | 5.28 | 23.68 | 0.52 | 0.494 [0.433, 0.548] | 0.499 [0.450, 0.548] |
| A1 DDPO lr1e−4 @1280 | 5.21 | 24.72 | 0.54 | 0.476 [0.415, 0.538] | 0.553 [0.499, 0.600] |
| A1 DDPO lr6e−4 @1280 | 6.19 | 25.69 | 0.56 | 0.395 [0.349, 0.441] | 0.450 [0.399, 0.497] |
| A3 @1280 | 4.69 | 24.04 | 0.52 | 0.488 [0.432, 0.537] | 0.562 [0.504, 0.614] |
| A3 lr4e−5 @640 | 4.82 | 23.86 | 0.50 | 0.518 [0.464, 0.564] | 0.539 [0.481, 0.593] |
| A6 lr4e−5 @640 | 6.37 | 23.67 | 0.69 | 0.254 [0.210, 0.300] | 0.380 [0.331, 0.428] |
| A3 lr2.5e−6 @640 | 4.97 | 24.66 | 0.52 | 0.471 [0.415, 0.522] | 0.562 [0.507, 0.611] |
| A6 lr2.5e−6 @640 | 4.94 | 24.64 | 0.52 | 0.470 [0.415, 0.520] | 0.565 [0.510, 0.613] |
| R0A6(s42) | Pending | Pending | Pending | Pending | Pending |
| R0A3(s42) | Pending | Pending | Pending | Pending | Pending |
| DMA6(s42) | Pending | Pending | Pending | Pending | Pending |
| PDA6(s42) | Pending | Pending | Pending | Pending | Pending |

**(d) 參考偏離與訓練成本**

| 臂 | G(固定狀態) | T5 | D_logged final-20 | 訓練 GPU | updates | samples | 訓練 wall-clock(分) | ledger 分鐘(job) |
|---|---|---|---|---|---|---|---|---|
| A0 | 0(定義) | N/A(未定義) | N/A(未訓練) | — | 0 | 0 | 0 | 110(`meas_a0_fixdev_lane1`) |
| A3 | 9.41e−4 | 0.315 | 1.54e−3 | RTX 5090 | 640 | 2560 | 109.1 | N/A(封存 run,早於 ledger) |
| A6 | 6.66e−3 | 0.695 | 8.57e−3 | RTX 5090 | 640 | 2560 | 109.6 | N/A(封存 run,早於 ledger) |
| A3(5090 再生成) | 9.41e−4 | 0.315 | 1.54e−3 | RTX 5090 | 640 | 2560 | 109.1 | N/A(封存 run,早於 ledger) |
| A1 DDPO lr3e−4 @2560 | 5.28e−3 | 0.168 | N/A(未記錄) | RTX 5090 | 640 | 2560 | 126.9 | 160(`fair_a1_continue_s42_retry1`) |
| A1 DDPO lr1e−4 @1280 | 6.71e−4 | 0.296 | N/A(未記錄) | RTX 5090 | 320 | 1280 | 65.8 | 100(`fair_ddpo_screen_lr1e4_s42`) |
| A1 DDPO lr6e−4 @1280 | 8.28e−3 | 0.166 | N/A(未記錄) | RTX 5090 | 320 | 1280 | 63.8 | 100(`fair_ddpo_screen_lr6e4_s42`) |
| A3 @1280 | 2.18e−4 | 0.388 | 2.82e−4 | RTX 5090 | 320 | 1280 | N/A(A3 run 的 milestone) | N/A(milestone) |
| A3 lr4e−5 @640 | 5.42e−4 | 0.285 | 6.88e−4 | RTX 5090 | 160 | 640 | 27.5 | 120(`fair_lr_nft_high_s42_retry1`) |
| A6 lr4e−5 @640 | 8.70e−3 | 0.706 | 1.27e−2 | RTX 5090 | 160 | 640 | 27.5 | 120(`fair_lr_nft_high_s42_retry1`) |
| A3 lr2.5e−6 @640 | 1.41e−4 | 0.333 | 1.76e−4 | RTX 5090 | 160 | 640 | 27.5 | 120(`fair_lr_nft_low_s42`) |
| A6 lr2.5e−6 @640 | 1.42e−4 | 0.337 | 1.79e−4 | RTX 5090 | 160 | 640 | 27.2 | 120(`fair_lr_nft_low_s42`) |
| R0A6(s42) | Pending | Pending | Pending | Pending | Pending | Pending | Pending | Pending(規劃 270,等 5090) |
| R0A3(s42) | Pending | Pending | Pending | Pending | Pending | Pending | Pending | Pending(規劃 270,等 5090) |
| DMA6(s42) | Pending | Pending | Pending | Pending | Pending | Pending | Pending | Pending(規劃 260,等 5090) |
| PDA6(s42) | Pending | Pending | Pending | Pending | Pending | Pending | Pending | Pending(規劃 260,等 5090) |

- D_logged final-20 = 訓練紀錄最後 20 次更新的 reference 偏差平均;「N/A(未記錄)」= `fixdev_analysis.json` 與 T3_S46_RESULTS 都沒有這個 checkpoint 的值。G / T5「N/A(未量測)」= 不在零更新固定狀態量測內。
- A1 DDPO lr3e−4 @2560:ledger job 名為 continue(續訓),run 的 summary.json 記錄第 1–640 次更新共 126.9 分;另有 160 次更新的 parent run(31.5 分)。同名 job 的第一次嘗試(160 分，基礎設施失敗，ledger 狀態 REVIEW)另計。LR screen 的兩臂共用一個 job(120 分;lr 4e−5 另有一次失敗嘗試 120 分)。

### 2.3 家族 F43:seed 43 long pair
- 24 個 development prompt,RTX 5090,同 lr 1e−5、各 2560 samples 的 A3 / A6 長訓練配對;家族內沒有 A0。

**(a) 品質與文字對齊(平均,n = 24)**

| 臂 | 說明 | PQ | CE | CU | PC | MuQ 文字 | CLAP-s | CLAP-m | MQAScore | MuQ-Eval |
|---|---|---|---|---|---|---|---|---|---|---|
| A3 | DiffusionNFT,原 credit,lr 1e−5,2560 samples | 7.716 | 7.212 | 7.791 | 5.349 | 0.189 | 0.488 | 0.220 | Pending | N/A |
| A6 | NFT + 時間 credit(double-centred),lr 1e−5,2560 | 7.418 | 6.787 | 7.203 | 5.913 | 0.136 | 0.457 | 0.200 | Pending | N/A |

**(b) RM 與結尾行為(平均,n = 24)**

| 臂 | RM 全段 | RM 主體 0–24 s | RM 尾段 24–30 s | 取消淡出比例 | 尾段靜音秒數 | last1_rel_db |
|---|---|---|---|---|---|---|
| A3 | −0.098 | +0.146 | −1.073 | 0.04 | 1.32 | −40.7 |
| A6 | −0.020 | −0.001 | −0.098 | 0.92 | 0.00 | −2.0 |

**(c) 分布與多樣性(FD 不是標準 FAD;n = 24 首 / 臂)**

| 臂 | FD-VGGish vs MC | FD-MERT vs MC | FD-CLAP vs MC | 多樣性 MuQ [95% CI] | 多樣性 CLAP [95% CI] |
|---|---|---|---|---|---|
| A3 | 6.65 | 24.11 | 0.59 | 0.445 [0.374, 0.512] | 0.463 [0.412, 0.512] |
| A6 | 6.87 | 21.51 | 0.69 | 0.336 [0.258, 0.419] | 0.428 [0.375, 0.479] |

**(d) 參考偏離與訓練成本**

| 臂 | G(固定狀態) | T5 | D_logged final-20 | 訓練 GPU | updates | samples | 訓練 wall-clock(分) | ledger 分鐘(job) |
|---|---|---|---|---|---|---|---|---|
| A3 | N/A(未量測) | N/A(未量測) | N/A(未記錄) | RTX 5090 | 640 | 2560 | 109.7 | 275(`fair_long_pair_5090_s43`) |
| A6 | N/A(未量測) | N/A(未量測) | N/A(未記錄) | RTX 5090 | 640 | 2560 | 110.0 | 275(`fair_long_pair_5090_s43`) |

- D_logged final-20 = 訓練紀錄最後 20 次更新的 reference 偏差平均;「N/A(未記錄)」= `fixdev_analysis.json` 與 T3_S46_RESULTS 都沒有這個 checkpoint 的值。G / T5「N/A(未量測)」= 不在零更新固定狀態量測內。

### 2.4 家族 F44:seed 44 long pair
- 24 個 development prompt,RTX 5090,同 lr 1e−5、各 2560 samples 的 A3 / A6 長訓練配對;家族內沒有 A0。

**(a) 品質與文字對齊(平均,n = 24)**

| 臂 | 說明 | PQ | CE | CU | PC | MuQ 文字 | CLAP-s | CLAP-m | MQAScore | MuQ-Eval |
|---|---|---|---|---|---|---|---|---|---|---|
| A3 | DiffusionNFT,原 credit,lr 1e−5,2560 samples | 7.538 | 7.081 | 7.623 | 5.425 | 0.156 | 0.472 | 0.206 | Pending | N/A |
| A6 | NFT + 時間 credit(double-centred),lr 1e−5,2560 | 7.362 | 6.923 | 7.280 | 5.969 | 0.105 | 0.430 | 0.190 | Pending | N/A |

**(b) RM 與結尾行為(平均,n = 24)**

| 臂 | RM 全段 | RM 主體 0–24 s | RM 尾段 24–30 s | 取消淡出比例 | 尾段靜音秒數 | last1_rel_db |
|---|---|---|---|---|---|---|
| A3 | +0.037 | +0.270 | −0.894 | 0.04 | 0.79 | −41.5 |
| A6 | +0.080 | +0.107 | −0.026 | 0.83 | 0.05 | −4.5 |

**(c) 分布與多樣性(FD 不是標準 FAD;n = 24 首 / 臂)**

| 臂 | FD-VGGish vs MC | FD-MERT vs MC | FD-CLAP vs MC | 多樣性 MuQ [95% CI] | 多樣性 CLAP [95% CI] |
|---|---|---|---|---|---|
| A3 | 6.19 | 24.95 | 0.56 | 0.461 [0.402, 0.516] | 0.466 [0.403, 0.525] |
| A6 | 7.36 | 22.42 | 0.67 | 0.349 [0.266, 0.424] | 0.418 [0.369, 0.461] |

**(d) 參考偏離與訓練成本**

| 臂 | G(固定狀態) | T5 | D_logged final-20 | 訓練 GPU | updates | samples | 訓練 wall-clock(分) | ledger 分鐘(job) |
|---|---|---|---|---|---|---|---|---|
| A3 | N/A(未量測) | N/A(未量測) | N/A(未記錄) | RTX 5090 | 640 | 2560 | 110.1 | 275(`fair_long_pair_5090_s44`) |
| A6 | N/A(未量測) | N/A(未量測) | N/A(未記錄) | RTX 5090 | 640 | 2560 | 123.9 | 275(`fair_long_pair_5090_s44`) |

- D_logged final-20 = 訓練紀錄最後 20 次更新的 reference 偏差平均;「N/A(未記錄)」= `fixdev_analysis.json` 與 T3_S46_RESULTS 都沒有這個 checkpoint 的值。G / T5「N/A(未量測)」= 不在零更新固定狀態量測內。

### 2.5 固定狀態偏離面板(128 個共同狀態;每個 seed 一個 2560-sample checkpoint)
這是另一個「面板」:不生成音訊，只在 reference policy 的 128 個固定狀態上量 velocity 偏離。A6_perm 只出現在這裡與 §5 的舊評估。

| 臂 | seeds | G 平均 | T5 平均 [95% CI](seed bootstrap) |
|---|---|---|---|
| A3 | 19 | 7.14e−4 | 0.346 [0.324, 0.368] |
| A6 | 20 | 6.71e−3 | 0.735 [0.725, 0.744] |
| A6_perm | 17 | 4.09e−4 | 0.311 [0.293, 0.332] |

- A6 / A3 的 G 比值(同 seed 配對,19 個 seed):幾何平均 9.72 [8.70, 10.89];A6 − A3 多出來的偏離有 0.782 [0.773, 0.791] 落在最後 5 秒(MEASUREMENT_RESULTS C2 / C6)。
- 注意兩個「尾段占比」不同：T5 是單一臂自己的占比(A6 0.735);0.782 是 A6 − A3 **差值**的占比。
- A6 − A3 的 T5 差 +0.390 [+0.371, +0.411](19 個配對 seed);A6_perm − A6 為 −0.429 [−0.444, −0.412](TEMPORAL_PROFILE_RESULTS §2)。

## 3. 配對對比(相對 A0 與相對 A3)
- **方法:** 同家族內依 prompt 配對(同生成種子);95% CI = prompt bootstrap(B = 10000,百分位);p = sign-flip randomisation(20000 次,雙尾)。
- **Holm 族**(每個家族 × 參照各一族，指標 = PQ、CE、CU、MuQ、CLAP-s、RM 全段):
  - 相對 A0:F46 6 臂 × 6 = 36 個檢定;F42 5 臂(A3、A6、三個 DDPO)× 6 = 30 個。與 12/15 晚間報告 §3 的族定義相同。
  - 相對 A3:F46 5 臂 × 6 = 30;F42 4 臂 × 6 = 24;F43、F44 各 6。**相對 A3 的 Holm 是本檔新增的事後分析，非預先登記。**
  - LR screen 臂、milestone 臂與次要指標(PC、CLAP-m、RM 主體 / 尾段、取消淡出)不在 Holm 族內，只報未校正 CI。
- **預先登記:** 只有 FACTORIAL_PREREG 與 T3_PREREG 寫明的對比(見 `evidence/contrasts.csv` 的 preregistered 欄)。seed 46 的 factorial 結果依登記只作描述;正式驗收要 seed 42(Pending)。
- F42 的 5090 臂相對 A0(5070 Ti)是跨卡型比較;相對 A3 時改用同卡的 A3(5090 再生成)。

### 3.1 F46 相對 A0
| 對比 | n | PQ | CE | CU | MuQ 文字 | CLAP-s | RM 全段 |
|---|---|---|---|---|---|---|---|
| A3 | 24 | +0.007 [−0.13, +0.16] | +0.148 [−0.01, +0.31] | +0.072 [−0.09, +0.26] | +0.006 [−0.03, +0.04] | −0.009 [−0.02, +0.01] | **+0.322 [+0.25, +0.40]** † |
| A6 | 24 | **−0.470 [−0.76, −0.14]** | **−0.741 [−1.23, −0.25]** | **−0.795 [−1.13, −0.42]** † | **−0.104 [−0.16, −0.05]** † | **−0.048 [−0.09, −0.01]** | **+0.208 [+0.02, +0.39]** |
| R0A3 | 24 | +0.048 [−0.02, +0.12] | +0.011 [−0.07, +0.10] | +0.043 [−0.03, +0.12] | +0.008 [−0.01, +0.02] | −0.000 [−0.01, +0.01] | **+0.128 [+0.09, +0.17]** † |
| R0A6 | 24 | +0.094 [−0.04, +0.24] | +0.089 [−0.08, +0.27] | +0.129 [−0.01, +0.29] | −0.008 [−0.03, +0.02] | **−0.019 [−0.03, −0.00]** | **+0.412 [+0.34, +0.48]** † |
| PDA6 | 24 | −0.004 [−0.08, +0.08] | **+0.090 [+0.02, +0.17]** | +0.039 [−0.04, +0.14] | −0.009 [−0.02, +0.00] | +0.002 [−0.01, +0.01] | **+0.124 [+0.06, +0.19]** † |
| DMA6 | 24 | −0.073 [−0.20, +0.05] | **+0.118 [+0.00, +0.24]** | −0.006 [−0.13, +0.13] | −0.017 [−0.04, +0.01] | −0.005 [−0.02, +0.01] | **+0.266 [+0.19, +0.35]** † |

次要指標(不在 Holm 族):

| 對比 | n | PC | CLAP-m | RM 主體 | RM 尾段 | 取消淡出 |
|---|---|---|---|---|---|---|
| A3 | 24 | **+0.111 [+0.01, +0.23]** | **−0.038 [−0.06, −0.02]** | **+0.208 [+0.14, +0.28]** | **+0.777 [+0.57, +0.99]** | +0.000 [+0.00, +0.00] |
| A6 | 24 | **+0.484 [+0.29, +0.69]** | **−0.062 [−0.10, −0.02]** | −0.090 [−0.28, +0.09] | **+1.397 [+1.12, +1.69]** | **+0.875 [+0.71, +1.00]** |
| R0A3 | 24 | **−0.096 [−0.14, −0.05]** | **−0.015 [−0.03, −0.01]** | **+0.138 [+0.10, +0.18]** | **+0.091 [+0.05, +0.13]** | +0.000 [+0.00, +0.00] |
| R0A6 | 24 | **−0.119 [−0.22, −0.01]** | **−0.041 [−0.06, −0.02]** | **+0.388 [+0.34, +0.44]** | **+0.507 [+0.33, +0.69]** | +0.000 [+0.00, +0.00] |
| PDA6 | 24 | **+0.098 [+0.04, +0.16]** | **−0.016 [−0.03, −0.00]** | +0.046 [−0.00, +0.10] | **+0.434 [+0.26, +0.62]** | +0.000 [+0.00, +0.00] |
| DMA6 | 24 | **+0.225 [+0.12, +0.36]** | **−0.029 [−0.05, −0.01]** | **+0.127 [+0.06, +0.20]** | **+0.823 [+0.63, +1.03]** | +0.125 [+0.00, +0.25] |

### 3.2 F46 相對 A3,以及 factorial / T3 對比
| 對比 | n | PQ | CE | CU | MuQ 文字 | CLAP-s | RM 全段 |
|---|---|---|---|---|---|---|---|
| A6 − A3 | 24 | **−0.477 [−0.71, −0.24]** † | **−0.890 [−1.34, −0.45]** † | **−0.867 [−1.16, −0.58]** † | **−0.110 [−0.16, −0.06]** † | **−0.039 [−0.08, −0.01]** | −0.114 [−0.28, +0.04] |
| R0A3 − A3 | 24 | +0.041 [−0.06, +0.14] | **−0.137 [−0.28, −0.00]** | −0.029 [−0.16, +0.09] | +0.001 [−0.03, +0.04] | +0.008 [−0.01, +0.03] | **−0.194 [−0.27, −0.12]** † |
| R0A6 − A3 | 24 | +0.087 [−0.04, +0.22] | −0.060 [−0.24, +0.12] | +0.057 [−0.06, +0.19] | −0.015 [−0.06, +0.02] | −0.010 [−0.03, +0.01] | **+0.090 [+0.01, +0.15]** |
| PDA6 − A3 | 24 | −0.012 [−0.13, +0.11] | −0.058 [−0.19, +0.08] | −0.033 [−0.17, +0.10] | −0.015 [−0.05, +0.01] | +0.010 [−0.00, +0.02] | **−0.198 [−0.24, −0.16]** † |
| DMA6 − A3 | 24 | **−0.081 [−0.13, −0.04]** † | −0.031 [−0.08, +0.02] | **−0.078 [−0.14, −0.02]** | **−0.023 [−0.04, −0.00]** | +0.003 [−0.01, +0.01] | **−0.056 [−0.10, −0.01]** |
| R0A6 − A6(登記 F2,不在 Holm 族) | 24 | **+0.564 [+0.29, +0.82]** | **+0.830 [+0.37, +1.30]** | **+0.924 [+0.59, +1.26]** | **+0.096 [+0.03, +0.16]** | +0.029 [−0.00, +0.06] | **+0.204 [+0.05, +0.37]** |
| R0A6 − R0A3(登記 F5) | 24 | +0.046 [−0.04, +0.13] | +0.077 [−0.07, +0.21] | +0.086 [−0.02, +0.19] | −0.016 [−0.03, +0.00] | **−0.018 [−0.03, −0.00]** | **+0.283 [+0.22, +0.35]** |
| DMA6 − A6 | 24 | **+0.397 [+0.14, +0.64]** | **+0.859 [+0.43, +1.32]** | **+0.789 [+0.49, +1.09]** | **+0.087 [+0.04, +0.14]** | **+0.042 [+0.01, +0.08]** | +0.059 [−0.10, +0.22] |
| PDA6 − A6 | 24 | **+0.465 [+0.15, +0.76]** | **+0.832 [+0.36, +1.31]** | **+0.834 [+0.47, +1.18]** | **+0.095 [+0.04, +0.14]** | **+0.049 [+0.02, +0.09]** | −0.084 [−0.25, +0.10] |
| 交互作用 I = [R0A6 − R0A3] − [A6 − A3] | 24 | **+0.523 [+0.30, +0.75]** | **+0.967 [+0.52, +1.42]** | **+0.953 [+0.63, +1.26]** | **+0.094 [+0.04, +0.15]** | +0.021 [−0.01, +0.05] | **+0.398 [+0.25, +0.55]** |

次要指標:

| 對比 | n | PC | CLAP-m | RM 主體 | RM 尾段 | 取消淡出 |
|---|---|---|---|---|---|---|
| A6 − A3 | 24 | **+0.372 [+0.22, +0.54]** | −0.024 [−0.06, +0.02] | **−0.298 [−0.48, −0.13]** | **+0.620 [+0.44, +0.81]** | **+0.875 [+0.75, +1.00]** |
| R0A3 − A3 | 24 | **−0.207 [−0.33, −0.10]** | **+0.023 [+0.00, +0.04]** | **−0.070 [−0.14, −0.01]** | **−0.686 [−0.91, −0.48]** | +0.000 [+0.00, +0.00] |
| R0A6 − A3 | 24 | **−0.231 [−0.34, −0.14]** | −0.002 [−0.02, +0.01] | **+0.180 [+0.12, +0.24]** | **−0.270 [−0.47, −0.10]** | +0.000 [+0.00, +0.00] |
| PDA6 − A3 | 24 | −0.013 [−0.13, +0.09] | **+0.022 [+0.00, +0.04]** | **−0.162 [−0.21, −0.11]** | **−0.343 [−0.44, −0.26]** | +0.000 [+0.00, +0.00] |
| DMA6 − A3 | 24 | **+0.113 [+0.02, +0.19]** | +0.009 [−0.00, +0.02] | **−0.081 [−0.12, −0.03]** | +0.046 [−0.04, +0.14] | +0.125 [+0.00, +0.25] |
| R0A6 − A6 | 24 | **−0.603 [−0.79, −0.43]** | +0.022 [−0.02, +0.06] | **+0.478 [+0.31, +0.65]** | **−0.890 [−1.09, −0.69]** | **−0.875 [−1.00, −0.75]** |
| R0A6 − R0A3 | 24 | −0.023 [−0.10, +0.06] | **−0.025 [−0.05, −0.01]** | **+0.250 [+0.21, +0.30]** | **+0.416 [+0.24, +0.60]** | +0.000 [+0.00, +0.00] |
| 交互作用 I | 24 | **−0.396 [−0.57, −0.24]** | −0.001 [−0.05, +0.04] | **+0.548 [+0.38, +0.73]** | **−0.204 [−0.38, −0.02]** | **−0.875 [−1.00, −0.75]** |

### 3.3 F42 相對 A0
| 對比 | n | PQ | CE | CU | MuQ 文字 | CLAP-s | RM 全段 |
|---|---|---|---|---|---|---|---|
| A3 | 24 | −0.098 [−0.27, +0.08] | **+0.258 [+0.07, +0.49]** | +0.073 [−0.12, +0.28] | +0.017 [−0.02, +0.06] | +0.010 [−0.01, +0.03] | **+0.263 [+0.17, +0.37]** † |
| A6 | 24 | **−0.220 [−0.40, −0.03]** | −0.103 [−0.45, +0.26] | **−0.323 [−0.56, −0.05]** | **−0.067 [−0.11, −0.02]** | **−0.037 [−0.07, −0.00]** | **+0.324 [+0.11, +0.54]** |
| A1 DDPO lr3e−4 @2560 | 24 | **+0.176 [+0.04, +0.32]** | **+0.397 [+0.19, +0.67]** † | **+0.258 [+0.08, +0.46]** | +0.014 [−0.03, +0.06] | +0.007 [−0.02, +0.03] | **+0.195 [+0.10, +0.31]** † |
| A1 DDPO lr6e−4 @1280 | 24 | **+0.237 [+0.05, +0.41]** | **+0.350 [+0.13, +0.59]** | **+0.242 [+0.03, +0.48]** | **−0.035 [−0.07, −0.00]** | −0.020 [−0.04, +0.01] | **+0.207 [+0.12, +0.29]** † |
| A1 DDPO lr1e−4 @1280 | 24 | **+0.035 [+0.00, +0.07]** | **+0.087 [+0.02, +0.16]** | **+0.089 [+0.03, +0.15]** | −0.003 [−0.02, +0.02] | −0.006 [−0.02, +0.00] | **+0.045 [+0.02, +0.08]** |
| A3 @1280(screen,不在 Holm 族) | 24 | −0.089 [−0.23, +0.01] | +0.034 [−0.08, +0.13] | −0.020 [−0.13, +0.07] | +0.005 [−0.02, +0.03] | +0.004 [−0.01, +0.02] | **+0.098 [+0.04, +0.17]** |
| A3 lr4e−5 @640(screen,不在 Holm 族) | 24 | −0.033 [−0.13, +0.08] | **+0.179 [+0.00, +0.38]** | +0.125 [−0.01, +0.28] | +0.015 [−0.02, +0.05] | −0.001 [−0.03, +0.02] | **+0.170 [+0.10, +0.25]** |
| A6 lr4e−5 @640(screen,不在 Holm 族) | 24 | **−0.365 [−0.57, −0.16]** | **−0.386 [−0.78, −0.00]** | **−0.535 [−0.83, −0.20]** | **−0.084 [−0.14, −0.03]** | −0.030 [−0.06, +0.00] | +0.196 [−0.03, +0.43] |
| A3 lr2.5e−6 @640(screen,不在 Holm 族) | 24 | **+0.015 [+0.00, +0.03]** | +0.010 [−0.00, +0.03] | **+0.015 [+0.00, +0.03]** | +0.003 [−0.00, +0.01] | **+0.003 [+0.00, +0.01]** | −0.001 [−0.01, +0.00] |
| A6 lr2.5e−6 @640(screen,不在 Holm 族) | 24 | +0.011 [−0.00, +0.03] | +0.009 [−0.01, +0.03] | +0.009 [−0.01, +0.03] | +0.001 [−0.00, +0.00] | **+0.003 [+0.00, +0.01]** | −0.000 [−0.01, +0.00] |

次要指標:

| 對比 | n | PC | CLAP-m | RM 主體 | RM 尾段 | 取消淡出 |
|---|---|---|---|---|---|---|
| A3 | 24 | **+0.182 [+0.06, +0.31]** | −0.001 [−0.02, +0.02] | **+0.176 [+0.10, +0.25]** | **+0.613 [+0.37, +0.89]** | +0.000 [+0.00, +0.00] |
| A6 | 24 | **+0.639 [+0.43, +0.86]** | **−0.053 [−0.10, −0.01]** | +0.062 [−0.14, +0.24] | **+1.374 [+1.00, +1.81]** | **+0.917 [+0.79, +1.00]** |
| A1 DDPO lr3e−4 @2560 | 24 | **+0.258 [+0.10, +0.43]** | −0.020 [−0.05, +0.01] | **+0.111 [+0.02, +0.21]** | **+0.530 [+0.32, +0.77]** | +0.000 [+0.00, +0.00] |
| A1 DDPO lr6e−4 @1280 | 24 | **+0.162 [+0.04, +0.28]** | **−0.036 [−0.07, −0.01]** | **+0.186 [+0.09, +0.28]** | **+0.291 [+0.17, +0.42]** | +0.000 [+0.00, +0.00] |
| A1 DDPO lr1e−4 @1280 | 24 | −0.059 [−0.15, +0.02] | +0.005 [−0.01, +0.02] | **+0.047 [+0.02, +0.08]** | +0.036 [−0.00, +0.07] | +0.000 [+0.00, +0.00] |

### 3.4 F42 相對 A3(5090 臂對同卡 A3)
| 對比 | n | PQ | CE | CU | MuQ 文字 | CLAP-s | RM 全段 |
|---|---|---|---|---|---|---|---|
| A6 − A3(5070 Ti) | 24 | −0.122 [−0.31, +0.10] | **−0.361 [−0.64, −0.09]** | **−0.396 [−0.60, −0.16]** | **−0.083 [−0.13, −0.04]** † | **−0.046 [−0.08, −0.02]** † | +0.061 [−0.13, +0.23] |
| A1 DDPO lr3e−4 @2560 − A3(5090) | 24 | **+0.281 [+0.15, +0.43]** † | +0.142 [−0.04, +0.31] | **+0.202 [+0.04, +0.39]** | +0.007 [−0.03, +0.04] | −0.001 [−0.03, +0.02] | **−0.065 [−0.13, −0.00]** |
| A1 DDPO lr6e−4 @1280 − A3(5090) | 24 | **+0.341 [+0.14, +0.58]** | +0.095 [−0.09, +0.29] | **+0.186 [+0.02, +0.37]** | **−0.043 [−0.08, −0.01]** | **−0.027 [−0.05, −0.01]** | −0.052 [−0.16, +0.05] |
| A1 DDPO lr1e−4 @1280 − A3(5090) | 24 | +0.140 [−0.05, +0.34] | −0.168 [−0.41, +0.02] | +0.033 [−0.18, +0.23] | −0.010 [−0.07, +0.04] | −0.014 [−0.04, +0.01] | **−0.215 [−0.33, −0.12]** † |
| A6 − A3,lr4e−5 @640(screen) | 24 | **−0.333 [−0.51, −0.16]** | **−0.566 [−0.89, −0.25]** | **−0.660 [−0.89, −0.42]** | **−0.099 [−0.15, −0.05]** | −0.030 [−0.07, +0.01] | +0.026 [−0.18, +0.23] |
| A6 − A3,lr2.5e−6 @640(screen) | 24 | −0.004 [−0.02, +0.01] | −0.002 [−0.01, +0.01] | −0.006 [−0.02, +0.00] | −0.002 [−0.01, +0.00] | −0.000 [−0.00, +0.00] | +0.001 [−0.00, +0.00] |
| 卡型檢查：A3(5090)− A3(5070 Ti) | 24 | −0.006 [−0.06, +0.03] | −0.004 [−0.04, +0.03] | −0.016 [−0.09, +0.04] | **−0.009 [−0.02, −0.00]** | −0.002 [−0.01, +0.00] | −0.003 [−0.01, +0.01] |

### 3.5 F43 / F44:A6 − A3

**F43**

| 對比 | n | PQ | CE | CU | MuQ 文字 | CLAP-s | RM 全段 | RM 尾段 | 取消淡出 |
|---|---|---|---|---|---|---|---|---|---|
| A6 − A3 | 24 | **−0.298 [−0.56, −0.06]** | **−0.425 [−0.81, −0.10]** | **−0.588 [−0.84, −0.36]** † | **−0.053 [−0.10, −0.01]** | −0.031 [−0.08, +0.01] | +0.078 [−0.11, +0.25] | **+0.976 [+0.66, +1.30]** | **+0.875 [+0.75, +1.00]** |

**F44**

| 對比 | n | PQ | CE | CU | MuQ 文字 | CLAP-s | RM 全段 | RM 尾段 | 取消淡出 |
|---|---|---|---|---|---|---|---|---|---|
| A6 − A3 | 24 | −0.176 [−0.47, +0.14] | −0.159 [−0.57, +0.21] | **−0.343 [−0.63, −0.08]** | −0.051 [−0.10, +0.00] | −0.042 [−0.09, +0.00] | +0.043 [−0.10, +0.17] | **+0.869 [+0.57, +1.17]** | **+0.792 [+0.62, +0.96]** |

### 3.6 多樣性對比(同 job 內;prompt bootstrap CI + label-swap permutation p,來自叢集評估)

| 家族 | 對比 | MuQ 多樣性差 [95% CI],p | CLAP 多樣性差 [95% CI],p |
|---|---|---|---|
| F46 | A3 − A0 | −0.022 [−0.060, +0.018],p = 0.37 | **−0.039 [−0.072, −0.001],p = 0.042** |
| F46 | A6 − A3 | **−0.114 [−0.214, −0.030],p = 0.0044** | **−0.061 [−0.123, −0.006],p = 0.0003** |
| F46 | A6 − A0 | **−0.136 [−0.240, −0.045],p = 0.0055** | **−0.100 [−0.175, −0.024],p = 0.001** |
| F46 | R0A3 − A3 | +0.027 [−0.003, +0.055],p = 0.113 | +0.010 [−0.025, +0.040],p = 0.571 |
| F46 | R0A6 − A3 | +0.008 [−0.028, +0.046],p = 0.713 | **−0.055 [−0.093, −0.018],p = 0.0138** |
| F46 | PDA6 − A3 | +0.013 [−0.023, +0.047],p = 0.558 | +0.023 [−0.012, +0.053],p = 0.196 |
| F46 | DMA6 − A3 | +0.014 [−0.001, +0.031],p = 0.135 | +0.013 [−0.021, +0.038],p = 0.509 |
| F42 | A3 − A0 | +0.038 [−0.011, +0.085],p = 0.139 | **−0.057 [−0.085, −0.030],p = 0.0003** |
| F42 | A6 − A3 | **−0.183 [−0.260, −0.111],p = 0.0001** | **−0.097 [−0.145, −0.050],p = 0.0001** |
| F42 | A6 − A0 | **−0.145 [−0.207, −0.080],p = 0.0004** | **−0.154 [−0.190, −0.117],p = 0.0001** |
| F42 | A1 DDPO lr3e−4 @2560 − A3(5090 再生成) | −0.020 [−0.070, +0.023],p = 0.442 | −0.006 [−0.046, +0.034],p = 0.8 |
| F42 | A1 DDPO lr1e−4 @1280 − A3 @1280 | −0.012 [−0.054, +0.028],p = 0.625 | −0.008 [−0.027, +0.010],p = 0.351 |
| F42 | A1 DDPO lr6e−4 @1280 − A3 @1280 | **−0.093 [−0.143, −0.043],p = 0.0013** | **−0.111 [−0.142, −0.080],p = 0.0001** |
| F42 | A6 lr4e−5 @640 − A3 lr4e−5 @640 | **−0.264 [−0.324, −0.202],p = 0.0001** | **−0.159 [−0.205, −0.108],p = 0.0001** |
| F42 | A6 lr2.5e−6 @640 − A3 lr2.5e−6 @640 | −0.001 [−0.007, +0.005],p = 0.646 | +0.003 [−0.000, +0.006],p = 0.0752 |
| F43 | A6 − A3 | **−0.108 [−0.187, −0.037],p = 0.0016** | −0.035 [−0.080, +0.006],p = 0.103 |
| F44 | A6 − A3 | **−0.112 [−0.207, −0.014],p = 0.0161** | −0.048 [−0.109, +0.013],p = 0.0401 |

- R0A6 − A6 的 MuQ 多樣性差 +0.122(p = 0.004)與交互作用 +0.095 [+0.011, +0.193] 來自 FACTORIAL_RESULTS_S46_FULL(筆電面板分析;登記 F3 / H5b),叢集彙整檔沒有這兩項。

### 3.7 FD 漂移(同 job、同生成種子;不是 FAD)

| 家族 | 對比 | FD-VGGish | FD-MERT | FD-CLAP |
|---|---|---|---|---|
| F46 | A0 vs A3 | 0.71 | 5.52 | 0.10 |
| F46 | A6 vs A3 | 1.56 | 12.81 | 0.37 |
| F46 | A6 vs A0 | 2.11 | 16.55 | 0.43 |
| F46 | R0A3 vs A3 | 0.49 | 4.38 | 0.08 |
| F46 | R0A6 vs A3 | 0.38 | 4.19 | 0.07 |
| F46 | PDA6 vs A3 | 0.54 | 3.83 | 0.08 |
| F46 | DMA6 vs A3 | 0.16 | 1.83 | 0.04 |
| F42 | A0 vs A3 | 0.72 | 5.38 | 0.13 |
| F42 | A6 vs A3 | 1.53 | 11.47 | 0.28 |
| F42 | A6 vs A0 | 1.97 | 15.90 | 0.35 |
| F42 | A1 DDPO lr3e−4 @2560 vs A3(5090 再生成) | 0.59 | 4.51 | 0.10 |
| F42 | A1 DDPO lr1e−4 @1280 vs A3 @1280 | 0.35 | 2.85 | 0.05 |
| F42 | A1 DDPO lr6e−4 @1280 vs A3 @1280 | 1.15 | 5.67 | 0.12 |
| F42 | A6 lr4e−5 @640 vs A3 lr4e−5 @640 | 2.32 | 15.32 | 0.42 |
| F42 | A6 lr2.5e−6 @640 vs A3 lr2.5e−6 @640 | 0.01 | 0.04 | 0.00 |
| F43 | A6 vs A3 | 1.61 | 14.05 | 0.33 |
| F44 | A6 vs A3 | 1.37 | 12.32 | 0.29 |

- n = 24 首 / 臂時 FD 有明顯正偏差;只在同一家族、同一 n 內比較。叢集彙整檔的 bootstrap CI 也偏高(列在 `evidence/benchmark_main.csv` 之外的原始彙整檔),本表只列點估計。

## 4. 主表的讀法(描述性;單一訓練 seed;自動指標)
1. **A6(時間 credit)在 F46 傷品質指標:** 相對 A0,PQ −0.470 [−0.764, −0.137](Holm p = 0.281),CU −0.795 [−1.129, −0.424](Holm p = 0.019),MuQ −0.104 [−0.155, −0.052](Holm p = 0.021);取消淡出 0.88。PQ 撐不過相對 A0 的 Holm,但相對 A3 的 PQ −0.477 [−0.705, −0.238](Holm p = 0.030)。
2. **A6 的問題在其他三個家族重現:** A6 − A3 的 PQ 在 F42 / F43 / F44 為 −0.122 / −0.298 / −0.176;跨 4 個家族的 DerSimonian–Laird random-effects 統合為 −0.269 [−0.434, −0.105],τ = 0.112(`rm_robustness_2026-12-14/benchmark/a12_meta_out.json`,本檔沒有重算)。
3. **R0-body 修正 A6:** R0A6 − A6 的 PQ +0.564 [+0.286, +0.818];交互作用 I(PQ)= +0.523 [+0.296, +0.749]。R0A6 相對 A0:PQ +0.094 [−0.037, +0.236](Holm p = 1.000)(CI 含 0),RM +0.412 [+0.343, +0.483](Holm p = 0.002),取消淡出 0。
4. **公平調參 DDPO(F42)是最強的 baseline:** 相對 A0,CE +0.397 [+0.186, +0.668](Holm p = 0.006),PQ +0.176 [+0.040, +0.322](Holm p = 0.367);相對同卡 A3,PQ +0.281 [+0.147, +0.434](Holm p = 0.009)。
5. **R0A6 與 DDPO 不能由本檔比較:** 兩者在不同家族。seed 46 的 DDPO(同面板)仍是 Pending。
6. **T3(降 lr 匹配偏離):** DMA6 − A3 的 PQ −0.081 [−0.127, −0.036](Holm p = 0.047);依預先登記門檻判為「不確定」(T3_S46_RESULTS)。Holm p 接近 0.05,而且相對 A3 的 Holm 族是事後定義，不改變登記判讀。
7. **兩個 CLAP 在 F46 的 A3 上分歧:** CLAP-s −0.009 [−0.025, +0.008](Holm p = 1.000),CLAP-m −0.038 [−0.061, −0.018]。兩個都列出，不挑。
8. **RM 增益集中在尾段:** F46 的 A3 / A6 相對 A0 的 RM 尾段增益是 +0.78 / +1.40,主體只有 +0.21 / −0.09;R0A6 把增益移回主體(主體 +0.39、尾段 +0.51)。

## 5. 較早的評估(12/10–12/14;各自的評估協定，不能和 §2 的數字混排)

### 5.1 Held-out test,160 次更新(640 samples;12/10–12/11)
- **協定:** 30 秒;每個訓練 seed 300 個 held-out test caption;訓練 seed 42 / 43 / 44;同 caption、同生成種子配對，先在 seed 內平均再對 3 個 seed 平均;95% t 區間(自由度 2)。指標是訓練用 RM(不是獨立品質)。
- **注意:** 這裡的 A1 / A2(DDPO / 局部 DDPO)用的是寫死的學習率 1e−5(官方 Flow-GRPO 為 3e−4),KL ≤ 1.7e−4、clip 比例 0,實際上沒有離開 base;只能代表「步長不足」,不是 §2 的公平調參 DDPO(12/11 報告 §6.2、§7 B5)。
- 來源:`deepmir_local_research_wt/notes/temporal_nft_report_2026-12-11.md` §6.2、§6.6、§6.10。

| 比較 | RM 差 | 95% t 區間 | bottom 10% | 結尾靜音(秒) | 勝率 |
|---|---|---|---|---|---|
| A6 − A0 | +0.0387 | [+0.011, +0.067] | +0.123 | −0.077 | 0.75 |
| A6 − A5 | +0.0313 | [+0.019, +0.044] | +0.096 | −0.061 | 0.75 |
| A7 − A0 | +0.0103 | [−0.002, +0.022] | +0.022 | −0.001 | 0.67 |
| A4 − A0 | +0.0093 | [−0.005, +0.023] | +0.028 | −0.018 | 0.63 |
| A7 − B1 | +0.0077 | [0.000, +0.015] | +0.019 | −0.023 | 0.64 |
| A5 − A0 | +0.0073 | [−0.008, +0.023] | +0.027 | −0.016 | 0.59 |
| A7 − A3 | +0.0055 | [−0.004, +0.015] | +0.010 | +0.001 | 0.61 |
| A3 − A0 | +0.0048 | [+0.002, +0.008] | +0.012 | −0.002 | 0.63 |
| A1 − A0 | +0.0001 | [−0.003, +0.003] | −0.002 | +0.006 | 0.49 |
| A2 − A0 | +0.0001 | [−0.001, +0.001] | 0.000 | +0.002 | 0.51 |

同一批 held-out 音訊的 Audiobox(3 個 seed 平均;括號 = 3/3 seed 同號):

| 比較 | PQ | PC | CE | CU |
|---|---|---|---|---|
| A6 − A0 | −0.002 | +0.049(3/3) | +0.025(3/3) | +0.014(3/3) |
| A6 − A5 | +0.014(3/3) | +0.030(3/3) | +0.031(3/3) | +0.021(3/3) |
| A7 − A0 | −0.006(3/3 負) | +0.014 | 0.000 | +0.001 |
| A7 − B1 | −0.005(3/3 負) | +0.012 | +0.001 | +0.002 |
| A3 − A0 | −0.001 | +0.004 | +0.001 | +0.002 |
| A1 − A0 | −0.001 | +0.001 | −0.001 | −0.001 |

- 臂定義(12/11 報告 §3、§4.4):A3 = 整段 advantage(C0);A4 = 局部 credit 不置中;A5 = clip-centred 局部 credit;A6 = double-centred(C2,λ = 1);A7 = clip-centred + 投影;B1 = A7 的時間置換 placebo。A0 是該報告的參照臂。訓練:640 samples(G = 4、160 次更新),seed 42–44。
- 成本(12/11 實測):160 次更新在 RTX 5090 約 27–28 分、RTX 5070 Ti 約 43–44 分;DDPO 160 次更新約 32 / 47 分。
- 640-sample 補 seed(test 300 caption,13 個新 seed 45–62):RM 相對 base A3 +0.0045、A7 +0.0103、B1 +0.0020;A7 > A3 13/13、B1 < A3 13/13(§6.7)。

### 5.2 長訓練(validation 24 prompt,seed 42 / 43 / 44;12/11)

| samples | A3(RM − A0) | A7 | B1 |
|---|---|---|---|
| 640 | +0.002 | +0.013 | +0.001 |
| 1280 | +0.071 | +0.048 | +0.046 |
| 2560 | +0.260 | −1.070 | +0.182 |
| 2560 bottom 10% | +0.51 | −1.56 | +0.35 |
| 2560 CLAP(12/11 報告所用 CLAP) | −0.008 | −0.125 | −0.001 |

- A7 在長訓練崩潰(seed 42 第 561–640 次更新平均的 reference 偏差 2.42,第 80 次更新時 1.7e−4);12/12 報告記錄 A5、A7 在 2560 samples 全部崩潰。A3 / A6 / A6_perm 沒有崩潰(門檻 0.05)。來源:12/11 報告 §6.8–6.9、12/12 報告 §2.4。

### 5.3 Phase B:2560-sample development 評估(RM only;12/12)
- **協定:** frozen_candidate_list 的 development 部分(300 個 prompt;已用於方法選擇;確認用的部分凍結未讀);每個 seed、每個模型的 test 分數依 (prompt, 生成種子) 配對;以訓練 seed 為單位;t 區間自由度 n − 1;精確 sign-flip p。前 24 秒 / 最後 6 秒的切法是看過資料後才定的(探索性)。
- 來源:`deepmir_local_research_wt/notes/temporal_nft_report_2026-12-12.md` §2.1–2.3。

| 比較 | n(seed) | 平均 | 95% t 區間 | 為正 | sign-flip p |
|---|---|---|---|---|---|
| A6 − A3 全曲 | 7 | +0.0363 | [−0.0073, +0.0798] | 5/7 | 0.078 |
| A6 − A3 前 24 秒 | 7 | −0.1658 | [−0.1959, −0.1358] | 0/7 | 0.016 |
| A6 − A3 最後 6 秒 | 7 | +0.8447 | [+0.7357, +0.9536] | 7/7 | 0.016 |
| A6 − A6_perm 全曲 | 4 | +0.1288 | [+0.0688, +0.1889] | 4/4 | 0.125 |
| A6_perm − A3 全曲 | 4 | −0.0968 | [−0.1900, −0.0036] | 0/4 | 0.125 |
| A3 − base 全曲 | 7 | +0.2464 | [+0.2101, +0.2826] | 7/7 | 0.016 |
| A6 − base 前 24 秒 | 7 | +0.0127 | [−0.0163, +0.0417] | 4/7 | 0.391 |

- 兩個預先指定的主要比較(A6 − A3、A6 − A6_perm)Holm 校正後 p = 0.156,都不顯著。
- 學習曲線(A6 − A3 全曲 / 前 24 秒):640 samples(development,4 seed)+0.043 / +0.018;1280(validation,3 seed)+0.144 / +0.060;2560(validation,3 seed)+0.056 / −0.144;2560(development,7 seed)+0.036 / −0.166。主體落後在 1280 → 2560 之間出現。

### 5.4 2560-sample 重新生成的獨立指標(40 個 development prompt,seed 42 / 45;12/12–12/14)
- **協定:** 封存的 2560-sample checkpoint 重新生成，每個 seed 40 個 development prompt、一首 / prompt;與 base 同生成種子配對;prompt bootstrap(B = 10000)。FD 以 base 為 reference(漂移，不是 FAD;本機實作,MERT 第 12 層 frame pooling)。
- 來源:`local_eval_2026-12-14/BENCHMARK_2560_RESULTS.md` §1–2、12/12 報告 §5.1–5.2。

| 指標(− base) | A3 s42 | A3 s45 | A6 s42 | A6 s45 | B1 s42 | A6_perm s45 |
|---|---|---|---|---|---|---|
| RM 全曲 | +0.29 [+0.21, +0.39] | +0.20 [+0.15, +0.27] | +0.26 [+0.12, +0.39] | +0.23 [+0.08, +0.37] | +0.22 [+0.16, +0.29] | +0.11 [+0.07, +0.15] |
| RM 前 24 秒 | +0.21 [+0.13, +0.30] | +0.12 [+0.07, +0.18] | +0.03 [−0.10, +0.16] | −0.06 [−0.23, +0.09] | +0.16 [+0.11, +0.23] | +0.08 [+0.04, +0.12] |
| RM 最後 6 秒 | +0.62 [+0.45, +0.80] | +0.53 [+0.36, +0.71] | +1.18 [+0.96, +1.41] | +1.41 [+1.17, +1.67] | +0.44 [+0.31, +0.57] | +0.23 [+0.13, +0.36] |
| Audiobox PQ | +0.17 [+0.08, +0.27] | +0.13 [+0.01, +0.28] | −0.25 [−0.40, −0.09] | −0.25 [−0.49, +0.01] | +0.12 [+0.06, +0.19] | +0.06 [−0.03, +0.18] |
| Audiobox CE | +0.24 [+0.12, +0.37] | +0.21 [+0.09, +0.36] | −0.31 [−0.59, −0.04] | −0.31 [−0.65, +0.02] | +0.18 [+0.10, +0.27] | +0.11 [+0.02, +0.21] |
| Audiobox CU | +0.17 [+0.06, +0.28] | +0.19 [+0.06, +0.38] | −0.54 [−0.76, −0.32] | −0.37 [−0.67, −0.04] | +0.14 [+0.07, +0.22] | +0.11 [+0.01, +0.25] |
| Audiobox PC | +0.25 [+0.11, +0.40] | +0.13 [+0.05, +0.23] | +0.58 [+0.42, +0.75] | +0.53 [+0.37, +0.70] | +0.23 [+0.13, +0.34] | +0.04 [−0.00, +0.10] |
| MuQ 文字 | +0.002 [−0.024, +0.028] | −0.003 [−0.021, +0.014] | −0.049 [−0.086, −0.012] | −0.029 [−0.071, +0.012] | +0.008 [−0.010, +0.025] | −0.007 [−0.021, +0.007] |
| 尾段靜音秒數 | −0.50 [−0.85, −0.18] | −0.47 [−0.94, −0.02] | −1.62 [−2.13, −1.15] | −2.30 [−2.94, −1.69] | −0.12 [−0.49, +0.32] | −0.29 [−0.56, −0.05] |

- MuQ 多樣性(40 prompt):A0 0.467 / 0.480、A3 0.479 / 0.474、A6 0.319 / 0.346、placebo(B1 / A6_perm)0.487 / 0.468;A6 − A3 = −0.160 [−0.210, −0.117](s42)、−0.128 [−0.174, −0.084](s45),置換 p 都是下限 0.0005。
- FD-MERT L12 漂移(本機實作，相對 base,s42 / s45):A3 2.64 / 1.75、A6 12.63 / 12.99、placebo 1.67 / 0.94;同 base 不同生成種子的參考值 4.49。
- 叢集 Audiobox(12/12,± = 配對差標準誤):A6 − A3 的 PQ −0.42 ± 0.07(s42)、−0.38 ± 0.09(s45);只評前 24 秒時仍為 −0.30 / −0.30。640-sample 正式模型(3 seed × 300 prompt)A6 − A3 的 PQ −0.002、CE +0.023、CU +0.012、PC +0.045(沒有退步)。
- 12/12 的 CLAP 是 `laion/larger_clap_general`(第三種 CLAP,與 §1 的兩種都不同):A6 − A3 中段 10 s 為 −0.008 ± 0.009(s42)、−0.024 ± 0.014(s45)。

### 5.5 Development 面板總表(12/14;24 prompt;seed 42 / 50,RTX 5090;無 A0)
- **協定:** 以 DDPO 只做 4 次更新的 checkpoint(A1 smoke16)當「接近 base」參照(不等於 A0);24 個 development prompt;prompt bootstrap 10000。來源:`fairness_panel_2026-12-14/DEV_PANEL_ATLAS.md` §1–2、§5。
- 只在這裡出現的臂:λ 退火(線性，下限 0.25)與 switch(seed 50)。λ 退火 2560 − A6 2560(s50):RM −0.006 [−0.063, +0.051],尾段靜音同為 0;switch 2560 − A3 2560(s50):RM −0.035 [−0.051, −0.021];A6 − A3(s50):RM −0.003 [−0.150, +0.127],CLAP-s −0.005 [−0.037, +0.026]。
- 同面板 seed 42:A1 DDPO lr3e−4 @2560 − A1 smoke16 的 PQ +0.18 [+0.04, +0.32]、CE +0.38、CU +0.24(注意參照不是 A0;§3.3 的相對真正 A0 數字才是主結果)。

### 5.6 沒有生成評估的臂
- **A8**(A6 的聯合零和投影):只有一個 pilot(R0 設定,640 samples / 160 次更新,seed 42)。validation 24 首的 RM − base = +0.058,同預算 A3 +0.008、A7 +0.009、B1 +0.006;bottom 10% +0.145(A3 +0.005)。單一 seed、沒有信賴區間，也沒有同 seed 的 640 A6 可配對;另有離線 replay(3 seed × 160 次更新 = 480 組)。§2 的所有家族都沒有 A8 → N/A。來源:12/12 報告 §1.6、附錄 B。
- **A2**(局部 DDPO):只有 §5.1 的 held-out 數字(學習率 1e−5,沒有離開 base)。§2 的所有家族都沒有 A2 → N/A。

## 6. Pending 與 N/A 清單
| 項目 | 狀態 | 影響的表 |
|---|---|---|
| PD3A6、M23A6(TTR pair,seed 46) | 執行中(ledger 各 260 分鐘,ATTEMPT);讀取時沒有結果檔 | §2.1 全部 |
| A1 DDPO seed 46(同面板 DDPO) | launcher 審查中，規劃 230 分鐘 | §2.1;R0A6 vs DDPO |
| factorial seed 42(R0A6、R0A3) | 等 RTX 5090(另一位使用者的長 job);正式驗收需要 | §2.2 |
| T3 seed 42(DMA6、PDA6) | 等 RTX 5090,讓位給 DDPO 與 factorial | §2.2 |
| MQAScore | 評估 job 打包 / 審查中 | 所有主表的 MQAScore 欄 |
| MuQ-Eval | 找不到任何結果 | N/A |
| 固定狀態 G / T5:R0A3、PDA6、DMA6、F43 / F44 的 long pair | 未量測(需要另一個零更新量測 job) | N/A |
| 人工盲聽 | 素材已備好，沒有資料 | — |
| KL-PaSST | 缺合法 reference,暫停(晚間報告 §8) | — |

## 7. 限制
- 每個設定一個訓練 seed、24 個 prompt、一首 / prompt;PQ 的 CI 半寬約 0.1–0.3。跨 seed 的變異只在 A6 − A3 有 4 個家族的量測(τ_PQ ≈ 0.11)。
- 相對 A0 的 Holm 族與 12/15 晚間報告相同;相對 A3 的 Holm 族是本檔新增，非預先登記。
- F42 的 5090 臂相對 A0 是跨卡比較(§2.2 的卡型雜訊)。
- FD 對 MusicCaps-322 不是標準 FAD(n = 24,reference 長度不同),只作家族內描述。
- RM 是被最佳化的 reward;Audiobox、MuQ、CLAP 都是學習而來的模型，沒有人工驗證。

## 8. 來源之間的一致性檢查與不一致處
**一致(重算後與既有報告相同):**
- 四個家族的各臂平均、相對 A0 的配對差、兩個 CLAP 欄位，與 MEETING_BRIEF_2026-12-15 §1、§2、§5 及晚間報告(v2 15:00)表 A / B / C 一致到報告的位數。
- 相對 A0 的 Holm 結論(哪些對比撐過)與晚間報告 §3 完全相同;p_holm 數值因 sign-flip 亂數流不同而有 ±0.01 量級的差(例：F46 A6 的 CU 0.019 vs 報告 0.018、MuQ 0.021 vs 0.016;F42 DDPO 的 CE 0.006 vs 0.004)。
- R0A6 − A6、交互作用、RB8 的 RM 主體 / 尾段數字與 FACTORIAL_RESULTS_S46_FULL 一致(CI 端點因亂數差 ≤ 0.01);DMA6 / PDA6 的對比與 T3_S46_RESULTS 一致。
- RM 由 sidecar 的逐秒 r 重算，與彙整檔的 R 最大差 1.4e−7。

**不一致或容易誤讀:**
1. **卡型效應比先前文件說的大(新量化)。** MEASUREMENT_RESULTS / TEMPORAL_PROFILE_RESULTS 寫「Audiobox 的跨卡差異沒有直接量」。同一個 A3 s42 checkpoint、同生成種子，在 5090 與 5070 Ti 上的逐首 PQ 差 SD 0.11(最大 0.47)、CU SD 0.17;平均差 PQ −0.006 [−0.057, +0.034],但 MuQ 文字有小而顯著的偏移 −0.009 [−0.016, −0.003]。因此 F42 的 A3 數字依卡型不同:TEMPORAL_PROFILE_RESULTS / DEV_PANEL_ATLAS 用 5090 版(PQ 7.377、RM 0.035),meeting 簡報用 5070 Ti 版(7.38 / 0.038)。
1b. **F42 的卡型標示。** 晚間報告表 B 標題與 §7 寫「seed 42 家族(RTX 5090)」;但 A0 / A3 / A6 的面板是在量測 job(RTX 5070 Ti,MEASUREMENT_RESULTS)生成的，只有 DDPO、LR screen 與 A3 milestone 臂在 5090。數字本身(A3 PQ 7.38、RM 0.038)是 5070 Ti 版。
2. **尾段靜音有三種定義。** 叢集 signal 版(50 ms frame,本檔使用;F46 A0 1.80 s、A3 0.985 s,與 FACTORIAL_RESULTS 的 0.99 相同);sidecar 整數秒版(MEASUREMENT_RESULTS:A0 1.458 s、A3 0.708 s);12/11 報告的「結尾靜音」。三者不可互換。
3. **「74%」與「78%」不是同一個量。** T5(A6 自己的偏離有 73.5% 在最後 5 秒)vs A6 − A3 差值的 78.2% 在最後 5 秒。
4. **第三種 CLAP。** 12/12 報告 §5.2 的 CLAP 是 `laion/larger_clap_general`。§5 的舊 CLAP 數字不能和 §2 的 CLAP-s / CLAP-m 混用。晚間報告表 B / C 的「CLAP」欄是 CLAP-s,meeting 簡報 §5 的「CLAP-m」是音樂版;兩者都對，但數字不同(例:F46 A3 − A0 為 −0.009 vs −0.038)。
5. **job 間再生成的差。** FACTORIAL_RESULTS_S46_FULL 與晚間報告寫 factorial 第二個 job 的 A3 / A6 Audiobox 最大差 1.1e−3、RM 最大差 2.2e−4;本檔讀叢集特徵與 sidecar,量測 job 對兩個 factorial job 的 Audiobox 最大差 ≤ 1e−6(對其中一個 job 完全相同)、RM 完全相同。差異可能來自不同的特徵擷取來源;不影響任何結論。
6. **DDPO 的 PQ「+0.18 [+0.04, +0.32]」出現在兩份文件但參照不同。** DEV_PANEL_ATLAS §5 是相對 A1 smoke16(CE +0.38、CU +0.24);晚間報告表 C 是相對真正 A0(CE +0.40、CU +0.26,本檔重現)。
7. **小的文字錯誤。** FINE_PROFILE_RESULTS 寫「seed 46 七臂」但表中只有 5 臂;meeting 簡報 §1 的 A6 − A0 PQ CI 寫 [−0.77, −0.13],§5 與晚間報告寫 [−0.77, −0.14](重算 [−0.764, −0.137],是四捨五入差)。
8. **ledger 分鐘不是實測。** 量測 job 預約 110 分、實際約 16 分(MEASUREMENT_RESULTS)。本檔另列 run summary.json 的實測訓練時間。
9. **叢集彙整檔的 FD bootstrap CI 偏高。** 有時不含點估計(例:F46 A0 的 FD-VGGish 6.10,CI [6.10, 7.58]),所以本檔只列點估計。
10. MEASUREMENT C2 用 19 個配對 seed,預先登記寫 20(該文件已揭露)。

## 9. 來源
- §2–§3 的各臂平均與配對差:`evidence/per_clip_anonymised.csv`(由叢集的 `claude_eval/results/perclip/<set>.perclip.json` 與面板 sidecar 的逐秒 `r` 匿名化匯出),本機重算。
- 多樣性、FD:叢集 `claude_eval/results/<set>.json` 的 `diversity` 與 `fd`。
- G / T5:`rm_robustness_2026-12-14/results/fixdev_analysis.json`(D_fixed、D_fixed_by_second)與 `temporal_profile.json`;D_logged:同檔與 `update_scale/T3_S46_RESULTS.md`。
- 訓練成本：叢集各 run 的 `summary.json` / `manifest.json` / `train_log.jsonl`(只讀數值欄位)與 controller ledger `after10/state.json`(只讀)。
- 預先登記:`rm_robustness_2026-12-14/FACTORIAL_PREREG.md` §3–§5、`update_scale/T3_PREREG.md` §3。
- 對照的既有報告:`reports_2026-12-14/MEETING_BRIEF_2026-12-15.md`、`EVENING_REPORT_2026-12-15_v2_1500.tex`、`rm_robustness_2026-12-14/FACTORIAL_RESULTS_S46_FULL.md`、`MEASUREMENT_RESULTS.md`、`TEMPORAL_PROFILE_RESULTS.md`、`benchmark/` 內的 JSON。
- §5:各小節標明的報告檔。完整對照表見 `evidence/SOURCES.md`。



---

<!-- Part IV · 負面結果 · NEGATIVE_RESULTS.md -->

# 負面結果與被否定的假說(2026-12-10 → 12-15)

> 原則：保留所有失敗。凡是「沒有成立」「被否定」「結論不確定」的結果，都列在這裡，附上數字與來源。早期(12/10–12/13)的條目由 RESEARCH_TIMELINE.md 核對後補入;無法查證的會標示。所有數字皆為 REAL,除非標 TOY。

## A. 已被否定或強烈反駁的假說

| # | 假說 | 結果 | 證據 |
|---|---|---|---|
| N1 | 逐秒 reward 的 temporal credit(A6)能比 clip-level NFT(A3)更好地提升音樂品質 | **否定(在目前 RM 下)**。A6 − A3 的 PQ 在 4 個 seed 統合為 $-0.27$ [$-0.43,-0.10$],CU $-0.54$,MuQ $-0.076$;88% 的曲子取消淡出 | `research/local_2026-12-14/rm_robustness/benchmark/stats_extra.json`、`a12_meta_out.json` |
| N2 | A6 的品質損失只在結尾(不淡出) | **否定**。三個 10 秒窗的 PQ 都顯著低於 A0($-0.42$、$-0.37$、$-0.63$);MuQ 文字對齊三窗都掉約一半 | `benchmark/windowed_audiobox.json`、`stats_extra.json` |
| N3 | 全域 dual 約束(PDA6,控制器 v2)能把 A6 的偏離匹配到 A3 水準 | **否定**。$c$ 從 15 衝到 138 後回落，策略凍結;final-20 偏離只有 $0.32\varepsilon$,匹配失敗 | `update_scale/T3_S46_RESULTS.md` |
| N4 | RM 的尾段懲罰反映真實品質 | **部分否定**。A0 淡出被 RM 罰 5.4 body-SD;Audiobox PQ 不罰(+0.16,CI 含 0),CE 罰 2.3 | `benchmark/FINE_PROFILE_RESULTS.md` |
| N5 | 公平調參的 DDPO 在 PQ 上穩定優於 base | **不成立(證據不足)**。seed 42 PQ $+0.18$ [$+0.04,+0.32$] 撐不過 Holm($p=0.38$),加入 seed 變異後 CI 為 [$-0.08,+0.44$] | `stats_extra.json`;15:00 報告 §3 |
| N6 | 用「每秒位置基準線」(per-position baseline)取代雙重置中，可以消除尾段 credit 偏差 | **否定**(計算前已寫下預測)。尾段 credit 質量 0.74→0.64,但與淡出的相關 \|ρ\| = 0.47 沒有下降，主體保留只有 0.56;雙重置中對任何每秒常數基準線本來就不變(數值差 1e-14)。只有 R0-body 能讓尾段 credit 歸零 | `rm_robustness/a12_research/RESULTS.md` §S2(群組用同家族不同臂代用，非同一策略的 4 個樣本) |
| N7 | 以 CVaR(最差 20% 秒)聚合 reward 比平均更能反映品質 | **否定(探索性)**。4 個 seed 的 A6 − A3 方向與 PQ 同號 0/4(平均 1/4,body24 4/4);hack gap +1.64,最差 | `a12_research/RESULTS.md` §S1 |

## B. 結論「不確定」的預先登記檢驗

| # | 檢驗 | 結果 |
|---|---|---|
| U1 | T3:A6 的問題是更新過度(H-over)還是方向有害(H-dir) | DMA6 匹配成功(1.02ε),PQ − A3 = $-0.081$ [$-0.126,-0.036$],兩條判讀規則都不滿足 → **不確定**。只有一格匹配、單一 seed |
| U2 | R0-body factorial 的正式驗收 | seed 46 的規則 2–4 都成立，但驗收要求 seed 42 也成立;seed 42 等 RTX 5090 → **尚未通過** |

## C. 工程與流程上的失敗(照實記錄)

| # | 事件 | 影響 | 處理 |
|---|---|---|---|
| F1 | 資源禮讓規則把「只在等 dependency」的他人 job 當成排隊，12/14 18:26Z–12/15 04:47Z 沒有送出任何 job | 兩張 RTX 5070 Ti 閒置約 10 小時 | phase 14 修正(獨立審查 ADOPT) |
| F2 | 交接時我說遠端會整晚跑，這個預期是錯的 | 預期與實際不符 | 已在報告揭露 |
| F3 | T3 預先登記承諾的分析程式沒有在資料前寫好 | 補寫時已看過摘要 | 已揭露並記雜湊(T3_PREREG §13) |
| F4 | 12/15 13:00 報告的 Adam 恢復步數(739)用了不適用的近似;第二個 CLAP 的模型名稱寫錯 | 數字錯誤 | 15:00 版更正(精確解約 1010 次;正確 checkpoint 名稱) |
| F5 | 4 個 controller job 失敗(REVIEW 狀態) | 預算依規定不退還 | 保留紀錄 |

## D. 早期(12/10–12/13)的負面結果
由 RESEARCH_TIMELINE.md 逐條核對後列出(見該文件的「被否定的假說」欄)。


---

<!-- Part V · 文獻與貢獻 · LITERATURE.md -->

# Part V:文獻與貢獻定位(Literature & Contribution Positioning)

> **狀態:** 2026-12-15,公開版。
>
> **查證方式:** 第 8 節每一筆引用的標題、作者與年份,都在 2026-12-15 重新核對過。來源依序是 arXiv API、Crossref、DataCite,以及 PMLR、JMLR、NeurIPS 等官方頁面。
> - venue 只在 arXiv 註記、官方頁面或 Semantic Scholar 紀錄有明確證據時才寫。三者都沒有的,只寫 arXiv 編號。
> - 內容層級的敘述都標了閱讀深度(見 §0.2)。
>
> **用語:** 「在我們搜尋範圍內未見」只代表在 §9 列出的檢索中沒有找到,**不代表沒有人做過**。本文不主張任何「首次」。

---

## 0. 結論先行

### 0.1 七點摘要

1. **基線不新。** 在 ACE-Step 上用 LoRA 跑 DiffusionNFT,已有前作:
   - Wang et al.(2026,Rubric-Based Optimization)在 ACE-Step v1 上做過;
   - ACE-Step 1.5 技術報告自己的 RL 階段也用了 DiffusionNFT。
2. **逐位置(時間/空間)credit 不新。**
   - 影片:LongCat-Video-Avatar 1.5。影像空間:SpatialFlow-GRPO、SCANNER。TTS:LoCA。LLM agent:When Fine-Grained Credit Helps and Hurts。這些都已有逐位置 advantage。
   - **音樂上,MORPH(Meng 2026,Zenodo 預印本)已在 flow matching 上做了「flow time × 樂段」的雙軸 credit。**
   - A6 的式子在代數上屬於「整段 advantage + 逐位置組內 advantage」的凸組合族(§3.4)。
3. **細粒度 credit 會利用有偏 reward,這在 LLM agent 上已有經驗前例**(Zhao et al. 2026:固定 λ 會被 process reward 利用,λ 衰減可以緩解)。我們能主張的是音樂擴散上的具體機制鏈與量測,不是這個現象本身。
4. **時間信任域的零件全部是借來的:**
   - Lagrangian dual、PID 控制、p-norm(冪平均)約束聚合、CVaR;
   - 逐 token 加權 KL;
   - max 與平均 KL 的 trust region。

   可能新的只有兩點:聚合方式是峰值敏感的,對象是「輸出時間位置上的 reference 偏離」。MORPH 已有「樂段 KL + dual 預算」,但用的是均勻聚合。
5. **全域 dual 控制器 × AdamW 凍結:每個元件都是已知的。**
   - Lagrangian 的過衝與振盪:Stooke et al. 2020、Sohrabi et al. 2024。
   - Adam 的 β₂ 指數記憶:Kingma & Ba 2015。
   - v 與當下 g² 脫鉤:Bai et al. 2026。

   在我們搜尋範圍內,未見有人把「dual 過衝 → primal 二階動差灌大 → 策略凍結」這條鏈連起來報告。
6. **評估面有兩個風險:**
   - 小樣本下的 FAD 不可靠。
   - 我們的 RM 用凍結的 MERT 特徵,所以 FD-MERT 不是獨立證據。
7. **最大的三個定位風險**(詳見 §7.3):
   - MORPH;
   - Rubric-T2M 與 RLinf 的逐 frame NFT 實作;
   - When-FG,加上凸組合 credit 族與逐位置 KL 文獻。

> **對本報告其他章節的更正建議。** 若其他章節寫到「音樂生成目前沒有對應的 temporal credit 做法(在我們的搜尋範圍內)」,應改為:**音樂上已有 MORPH 的樂段層級 credit(counterfactual 分支,非 NFT),以及 LoCA 在 TTS 上的 frame 層級 credit;我們的差異在逐秒 RM 分數、NFT 損失與雙向置中。**

### 0.2 閱讀深度標記

| 標記 | 意義 |
|---|---|
| (摘) | 2026-12-15 讀了摘要或官方頁面 |
| (部) | 內容取自先前的部分全文閱讀紀錄(arXiv HTML 或 PDF 轉文字),本次只重新核對書目。式號、章節號可能有誤,正式投稿前要回原文核對 |
| (書) | 只核對書目,作為標準工具引用 |

---

## 1. Diffusion / flow-matching 強化學習

### 1.1 Reverse-process policy gradient

**DDPO**(Black et al. 2024)(部)
- 把去噪過程寫成多步 MDP,用 REINFORCE 或 PPO 式 clipping 更新,reward 是整張影像的純量。
- 原文不加 KL,靠 clipping 與挑選 checkpoint 控制漂移。

**DPOK**(Fan et al. 2023)(部)
- 在同類梯度上加逐去噪步的 KL 正則,並用「輸出 KL ≤ 各步 KL 總和」的上界作為依據。
- Zhang et al.(2024)把這類方法擴展到大規模、多 reward 的設定。

**Flow-GRPO**(Liu et al. 2025)(部)
- 把 flow matching 的 ODE 改成等邊際的 SDE,再套 GRPO。
- 逐步 KL 有閉式解,正比於 ‖v_θ − v_ref‖²。
- 作者報告 KL 能抑制 reward hacking。

**其他 GRPO 系變體:**
- DanceGRPO(Xue et al. 2025)(部):預設不加 KL。
- MixGRPO(Li et al. 2025)、BranchGRPO(Li et al. 2025)(書):改善 SDE/ODE 混合取樣與分支效率。
- TempFlow-GRPO(He et al. 2026)(部):依噪聲大小給每個去噪步加權,並用軌跡分支定位 credit。
- GRPO-Guard(Wang et al. 2025)(摘):用 ratio 正規化處理 flow matching 中的隱性過度最佳化。

### 1.2 直接反傳與隨機最優控制

- **直接反傳可微 reward:** ReFL / ImageReward(Xu et al. 2023)、DRaFT(Clark et al. 2024)、AlignProp(Prabhudesai et al. 2023)(部)。依先前閱讀,DRaFT 報告了 reward hacking 造成的多樣性崩塌,AWM 的相關工作段落也指出這類一階方法較易 reward hack。我們的 RM 雖可微,但本專案不採用這條路線。
- **把 KL 正則微調寫成熵正則控制:** Uehara et al.(2024)(摘);Adjoint Matching(Domingo-Enrich et al. 2025)(部)。後者指出 KL 正則微調需要 memoryless noise schedule。

### 1.3 離線與偏好式

- Diffusion-DPO(Wallace et al. 2024)、D3PO(Yang et al. 2024)、Diffusion-KTO(Li et al. 2024)把 DPO(Rafailov et al. 2023)搬到擴散模型(書)。
- 這三者都是離線或半線上的成對偏好,不使用逐位置 reward。

### 1.4 Forward-process 系(DiffusionNFT 一族)

**DiffusionNFT**(Zheng et al. 2026)(部)
- 不需要 likelihood:用乾淨樣本做 forward noising,以隱式的正、負策略 v⁺ / v⁻ 混合構成損失,可直接用原本的 ODE 取樣器。
- 論文本身**沒有** KL 或 reference 項,只用 EMA 的 old policy。
- 依先前對官方程式碼的閱讀紀錄,實作中另有選用的 velocity-MSE reference 項。本次未重新核對程式碼。
- 本專案的 A3 就是這個方法。

**同族與相關的分析:**
- AWM(Xue et al. 2026)(部):以 advantage 加權的 flow-matching 損失。
- Unified Path-Space(Xu et al. 2026)(部):把 Flow-GRPO、AWM、NFT 統一成「value-gradient 估計 + 時間權重」,並主張彼此的效率差主要來自變異數。
- DiffusionART(Wan et al. 2026)(部):把 NFT 的力分解成 guidance、consistency、restoration 三項,並以「先聚合再傾斜」從構造上去掉 consistency 項。
- AGA(Cao et al. 2026)(部):分析 anchor coupling,並報告 NFT 類方法的 reward 過度最佳化。
- CRD(Zhu et al. 2026)(部):以置中的 reward 殘差抵消 prompt 層級常數,並使用依 reward 自適應的 velocity-MSE reference 項。
- ORW-CFM-W2(Fan et al. 2025)(部):以「W₂² ≤ 速度場 MSE 積分」的上界作為 velocity-MSE 正則的理由。
- ADRPO(Fan et al. 2025)(摘):依每個樣本的 advantage 調整散度強度。

### 1.5 擴散 RL 中的 trust region 與 KL:沿什麼維度拆、怎麼聚合

| 方法 | reference / trust-region 項 | 沿什麼拆 | 聚合與係數 | 深度 |
|---|---|---|---|---|
| DDPO | PPO clipping,沒有 KL | — | — | 部 |
| DPOK | 逐去噪步 KL | 去噪步 | 等權加總,固定 β | 部 |
| Flow-GRPO | 逐步 KL ∝ ‖v_θ − v_ref‖² | 去噪步 | 均勻平均,固定 β | 部 |
| DanceGRPO | 預設不用 KL | — | — | 部 |
| DiffusionNFT | 論文:EMA old policy(隱式 trust region) | — | — | 部 |
| Rubric-T2M 的 NFT | velocity MSE 對 reference | — | 全域平均,係數 1e-3 | 部 |
| ORW-CFM-W2 | velocity MSE(W₂ 上界) | 均勻 t | 全域平均,固定 | 部 |
| ADRPO | W₂ 或 KL | 樣本 | 依 advantage 自適應 | 摘 |
| CRD | λ(t) 加權的 velocity MSE | 去噪步 | 依 reward 自適應 | 部 |
| TDPO-R(Zhang et al. 2024) | 逐步 temporal critic + neuron reset | 去噪步 | — | 摘 |
| VideoAlign / Flow-DPO(Liu et al. 2025) | 隨 timestep 變的 β_t | 去噪步 | 作者回報非均勻 β_t 導致 hacking,最後改回常數 | 部 |
| GRPO-Guard | ratio 正規化 | 去噪步 | — | 摘 |
| NormGuard(Pan et al. 2026) | 只在 velocity norm 超過 reference 時才罰(hinge) | — | — | 摘 |
| DFR(Passaro et al. 2026) | 分布層級正則;批評速度場 ℓ₂ 只間接約束取樣分布 | — | — | 摘 |
| GARDO(He et al. 2025) | 不確定性閘控的正則 + 定期更新 reference | 樣本 | 閘控 | 摘 |
| DiffusionART | trust-region mask | 狀態 | 閾值 | 部 |
| Focus-N-Fix(Xing et al. 2025) | 遮罩外的輸出要與預訓練模型一致 | **輸出空間位置**(二值遮罩) | 固定 β | 部 |
| MORPH(Meng 2026) | 逐樂段、依維度正規化的 Gaussian KL + dual 預算 | **輸出音樂時間**(樂段) | **均勻**聚合,線性 dual 更新 | 部 |

**小結:**
- 擴散 RL 的 KL / reference 正則幾乎都沿去噪時間 τ 或沿樣本拆分。
- 沿**輸出位置**拆的,我們只找到兩個:Focus-N-Fix(空間、二值遮罩)與 MORPH(樂段、均勻預算)。
- 本專案的「參考偏離」D_t 是速度場 MSE,**不能直接稱為 KL**。Flow-GRPO、ORW-CFM-W2、DFR 都討論過速度場 MSE 與分布散度之間的距離。

---

## 2. 音樂與音訊生成的 RL 與偏好對齊

### 2.1 訓練期對齊

**MusicRL**(Cideron et al. 2024)(部)
- 在 MusicLM 上做 KL 正則的 REINFORCE,使用約 30 萬筆使用者成對偏好訓練的 RM。
- 作者回報 over-optimization:單獨最佳化品質 RM 會降低偏好 RM 的分數。
- reward 是分段評分後的聚合,**不是**時間局部 credit。

**DPO 類:**
- MR-FlowDPO(Ziv et al. 2025)(摘 + 部):用多個自動 reward 建構偏好對,做 flow-matching DPO。依先前閱讀,作者觀察到某些 reward 與靜音、噪音相關,因此設了閾值。
- DRAGON(Bai et al. 2025)(摘):分布式 reward,以 Diffusion-KTO / DPO 最佳化。
- DiffRhythm+(Chen et al. 2025)(書):整首歌曲生成的 DPO。
- Zhang et al.(2025)(部):歌詞與人聲幻覺的偏好最佳化;作者自承序列層級 reward 稀疏。

**Rubric-Based Optimization**(Wang et al. 2026)(摘 + 部)
- 用 audio-language model 依 rubric 評分。在 MusicGen-small 與 ACE-Step v1 上做 DPO,並在 ACE-Step v1 上直接以分數做 DiffusionNFT。
- 摘要明說:只用單一自動評估器建構偏好時,被最佳化的評估器上升,其他獨立評估器下降。
- 依先前閱讀,其 NFT 設定是 G = 4、batch 層級 std、velocity-MSE reference 係數 1e-3,與本專案非常接近。

**ACE-Step 1.5**(Gong et al. 2026)(摘 + 部)
- 摘要稱其對齊「只依賴模型內部機制的 intrinsic RL」。
- 依先前閱讀,DiT 端用 DiffusionNFT,reward 是注意力對齊分數。細節很少,未說明是否有時間 credit。

**TuneJury 與相關工作:**
- TuneJury(Kim et al. 2026)(摘 + 部):公開的成對 RM。依先前閱讀,特徵是凍結的 CLAP 加 MERT;後訓練時觀察到 reward 與 fidelity 的取捨(Goodhart)。
- Kim et al.(2026b)把它用於 ICME 2026 TTM 挑戰的後訓練(書)。
- GAPT(Wu et al. 2026)(書):符號音樂互動中的 reward hacking 與對抗式後訓練。

**MusicGen 的 RLHF:** 在我們搜尋範圍內未找到專門論文。最接近的是 Rubric-T2M 在 MusicGen-small 上做的 DPO。

### 2.2 推論期最佳化(不更新權重)

- DITTO(Novack et al. 2024)與 DITTO-2(Novack et al. 2024b)(摘):對初始噪聲 latent 做梯度最佳化,可用任何可微損失。
- Reward-guided iterative refinement(Uehara et al. 2025)與 LiDAR(Kim et al. 2026)(摘):以 reward 引導取樣。
- 這些方法與本專案「固定推論流程、只研究 RL 更新」的設計正交,但可作為「同一 RM 在推論期能被利用到什麼程度」的對照。

### 2.3 Text-to-audio

- Tango 2(Majumder et al. 2024):Diffusion-DPO。BATON(Liao et al. 2024):人類回饋加權似然。兩者都只核對書目(書)。
- Resonate(Li et al. 2026):以 large audio-language model 的線上回饋做 Flow-GRPO。Gu et al.(2026):在 DiT 式 T2A 上做 GRPO。兩者都讀了摘要(摘)。
- 以上都沒有時間局部 credit。

### 2.4 音樂 reward model 與偏好資料

**偏好資料與基準:**
- MusicPrefs 與 MAD 指標(Huang et al. 2025);
- Music Arena(Kim et al. 2025);
- AIME 基準(Grötschla et al. 2025;我們 RM 的訓練標籤來源);
- SongEval(Yao et al. 2025)、MusicEval(Liu et al. 2025)。

**RM:**
- MusicRL 的使用者偏好 RM;
- TuneJury;
- MuseCritic(Zhuang et al. 2026)(摘):以自然語言美學評論學出多面向 RM;
- DRAGON 的美學預測器。

**共同限制:**
- 這些 RM 幾乎都以整段標籤訓練。
- 推論時的時間處理多半是取平均。
- **在我們搜尋範圍內,沒有一篇驗證過 RM 的逐秒輸出能定位局部品質。**

### 2.5 與本專案的關係

| 本專案元素 | 最接近的前作 | 狀態 |
|---|---|---|
| ACE-Step + LoRA + DiffusionNFT(A3) | Rubric-T2M(ACE-Step v1);ACE-Step 1.5 的 RL 階段 | **已有** |
| 音樂 RL 的 over-optimization / Goodhart | MusicRL、TuneJury、MR-FlowDPO、Rubric-T2M | **已有(一般層級)** |
| 用與訓練 reward 不同的評估器驗收 | Rubric-T2M | **已有** |
| RM 逐秒分數當訓練 credit | 音樂:MORPH 用樂段 counterfactual credit。TTS:LoCA 用 ASR 對齊的 frame credit | 在我們搜尋範圍內未見「RM 逐秒分數 + NFT」的組合 |
| 音樂 RM 對自然淡出的系統性懲罰 | 旁證:LoCA 把尾端靜音列為失敗;MR-FlowDPO 的靜音相關閾值;Rubric 有 terminal-silence 項 | 在我們搜尋範圍內未見直接報告 |

---

## 3. Dense / temporal reward 與 credit assignment

### 3.1 LLM 與一般 RL

**經典 credit assignment:**
- baseline 與 control variate:Williams 1992、Weaver & Tao 2001、Greensmith et al. 2004;Tucker et al.(2018)提醒這類 baseline 的變異數收益常被高估。
- GAE(Schulman et al. 2016)、RUDDER(Arjona-Medina et al. 2019)、HCA(Harutyunyan et al. 2019)、CCA(Mesnard et al. 2021);綜述見 Pignatelli et al.(2023)(書)。

**Token、段落與步驟層級的 reward:**
- Fine-Grained RLHF(Wu et al. 2023):多個 RM 給出逐段 dense reward。
- RTO(Zhong et al. 2025):token-wise reward 的樣本複雜度優勢。
- ABC(Chan et al. 2024):用 RM attention 重分配,並保持最優策略。
- Segment-level reward(Yin et al. 2025)(部)。
- TDPO(Zeng et al. 2024)(書)。

**Process reward model:**
- 結果式與過程式監督的比較:Uesato et al. 2022。
- PRM 與逐步驗證:Lightman et al. 2024、Math-Shepherd(Wang et al. 2024)。
- 隱式 PRM:PRIME(Cui et al. 2025)(書)。
- PURE(Cheng et al. 2025)(部):sum-form credit 的誤差隨 horizon 放大,改用 min-form。

**Group-relative 正規化:**
- GRPO(Shao et al. 2024)、RLOO(Ahmadian et al. 2024)(書)。
- Dr. GRPO(Liu et al. 2025)(部):std 正規化會改變 estimand。

**與 A6 最接近的 LLM 工作:**
- **When Fine-Grained Credit Helps and Hurts**(Zhao et al. 2026)(摘 + 部):
  - 式子為 outcome advantage + λ·(逐 turn 組內正規化的 process reward)。
  - 固定 λ 時,process reward 上升、outcome 下降;把 λ 衰減到 0 可以緩解。
- DATC(Hu et al. 2026)(摘):保持整段 advantage 的正負號與平均,依 RM 梯度方向分配 token 權重。
- S2T-RLHF(Chen et al. 2026)(書):質量守恆的分層分配。
- PROGRS(Rezaei et al. 2026)(書):outcome 引導的 process reward。

### 3.2 擴散模型:兩種「時間」必須分開

| 軸 | 代表工作 | 與本專案 |
|---|---|---|
| **去噪時間 τ**(哪一步去噪貢獻了 reward) | Dense reward view(Yang et al. 2024)、TDPO-R、CoCA(Liao et al. 2025)、Stepwise-Flow-GRPO(Savani et al. 2026)、DenseGRPO(Deng et al. 2026)、ReCAST(Chen et al. 2026,建在 DiffusionNFT 上)、OTCA(Li et al. 2026)、TempFlow-GRPO、BranchGRPO | 不同軸。本專案的「秒」是**生成內容自身的時間**,不是 τ |
| **內容空間位置**(影像區域) | SpatialFlow-GRPO(Yang et al. 2026)、SCANNER(Hu et al. 2026)、ImageDoctor(Guo et al. 2025)、ViPO(Ni et al. 2025)、CAST(Yu & Lu 2026)、ReSC-Flow-GRPO(Yang et al. 2026b)、Focus-N-Fix | 同構、不同軸。SpatialFlow-GRPO 與 SCANNER 的「整體 + 逐區域」凸組合與 A6 同族(§3.4) |
| **內容時間**(影片幀、語音幀、音樂段) | 見 §3.3 | 本專案所在的軸 |

**兩個要特別比較的「雙軸」工作:**
- SCANNER(部):全域與區域的混合權重隨去噪噪聲變化,也就是 τ × 空間。
- MORPH(部):flow step × 樂段。

本專案沒有做隨 τ 變化的 credit,但若日後做,必須正面比較這兩篇。

### 3.3 影片與音訊上的內容時間 credit

**影片:**
- LongCat-Video-Avatar 1.5(Meituan LongCat Team 2026)(摘 + 部):影片 diffusion GRPO 的逐時間分段 group-centered advantage。
- DenseDPO(Wu et al. 2025)(部):1 秒片段層級的偏好。
- HALO(Wang et al. 2025):patch 層級 reward。
- TVRL(Wang et al. 2026):逐幀、逐 token 的 credit 與粒度的 bias–variance 論證。

**NFT 上的逐位置權重:**
- OmniNFT(Zhang et al. 2026)(部):逐 token 的 loss 乘數,**不是**逐位置的 r。
- **RLinf**(Yu et al. 2025;程式庫 RLinf/RLinf)(部):依先前讀取的開源程式碼,其 DiffusionNFT 影片管線已有兩點:
  - 逐 frame-chunk 的 group advantage;
  - 映射 (A + c)/(2c) 到逐位置的 NFT optimality probability。

  這與本專案的映射相同,但沒有雙向置中與 λ。這部分只見於程式碼,沒有論文化。
- π-StepNFT(Wang et al. 2026):NFT + 逐環境步的 advantage(序列決策,不是單一樣本內的時間)。

**語音:**
- LoCA(Liu et al. 2026)(摘 + 部):用 ASR 對齊定位內容錯誤,把句級 advantage 重分配到 acoustic frame,形式為 a_it = A_i + δ_it,Σ_t δ_it = 0。
- FPO(Yao et al. 2025)(書):只在出問題的語音片段計算偏好損失。

**音樂:**
- **MORPH**(Meng 2026,Zenodo,單一作者、未經同儕審查、未列程式碼)(摘 + 部):
  - credit 沿 flow time 與樂段兩軸分配;
  - 以 counterfactual 分支重抽單一樂段;
  - leave-one-out baseline,尺度只用先前批次計算;
  - 有 reference KL 預算;
  - 2×2 factorial 顯示兩軸有正交互作用。

### 3.4 A6 在這個文獻族中的位置:哪些是借來的

記第 g 首、第 k 秒的 reward 為 r_{gk}。定義:
- m_k:第 k 秒的組內平均;
- m:總平均;
- R_g:第 g 首的整段平均;
- σ:整段分數的組內 std。

則:
- a_g = (R_g − m)/σ;
- 雙向置中項 ℓ_{gk} = (r_{gk} − R_g − m_k + m)/σ;
- **a_g + λℓ_{gk} = (1 − λ)a_g + λ(r_{gk} − m_k)/σ。**

這個恆等式有四個意涵:
1. **ℓ_{gk} 就是 G×T 雙因子配置(無重複)的交互作用殘差**,也就是 Tukey(1949)「non-additivity」所用的殘差。同一個運算在多變量分析中稱為 double centring(Gower 1966)。這不是新數學。
2. **把「同一秒的組內平均」當作逐秒 baseline,是 control variate / baseline 的標準用法**(Lavenberg & Welch 1981;Glynn & Szechtman 2002;Weaver & Tao 2001;Greensmith et al. 2004;RLOO)。
3. **A6 = 整段 advantage 與逐位置組內 advantage 的凸組合。** 同族的有:LongCat(λ = 1、分母為 σ^max)、RLinf 的 frame 模式(λ = 1、逐幀 std)、SpatialFlow-GRPO、SCANNER、When-FG、LoCA(單向置中)。
4. **A6 與這些工作的數學差異只剩兩點:**
   - 局部 reward 與整段 reward 來自同一個 RM;
   - 分母共用整段 σ。

   兩者合起來,才使任意 λ 下都同時成立「時間平均 = a_g」與「每秒組內和 = 0」。這是**性質層級**的差異,不是新的估計量族。

**本專案其他元件的出處:**
- 保持整段平均的投影(A7)用的是 capped simplex 投影(Wang & Lu 2015)。
- 「保持最優策略的重分配」可援引 ABC 一類的論證。

---

## 4. Reward hacking 與 over-optimization

### 4.1 一般理論與 LLM 證據

**過度最佳化的規律與定義:**
- Gao et al.(2023):代理 RM 的過度最佳化遵循隨 KL 距離變化的 scaling law。依先前閱讀,作者也發現 KL 懲罰的效果類似 early stopping(部)。
- reward hacking 的形式定義:Skalse et al.(2022)(書)。

**緩解方法:**
- RM ensemble 能緩解(Coste et al. 2024),但不能消除(Eisenstein et al. 2024);weight averaging 見 WARM(Ramé et al. 2024)(書)。

**以偏離大小為基礎的約束有其極限:**
- Kwa et al.(2024)(摘):reward 誤差為重尾時,KL 正則無法防止 Goodhart。
- Laidlaw et al.(2025)(部):正則應量在 occupancy measure 上,動作分布的小改變可以造成狀態分布的大改變。

**偏離集中在少數位置(LLM):**
- Qi et al.(2025):對齊後的 KL 集中在前幾個 token,並提出逐位置 β_t。
- URIAL(Lin et al. 2023)。
- Sparse but Critical(Meng et al. 2026):把少數高偏離 token 換回 base,RL 的收益就消失(部)。

### 4.2 擴散模型

- TDPO-R(Zhang et al. 2024):從 inductive / primacy bias 角度處理過度最佳化。
- Jena et al.(2025):reward 與多樣性的取捨。
- BRAID(Uehara et al. 2024):保守微調。
- DAS(Kim et al. 2025):推論期對齊而不過度最佳化。
- GARDO、GRPO-Guard、Pref-GRPO(Wang et al. 2025)、NormGuard、DFR。
- AGA 與 CRD 的第三方結果顯示,NFT 類方法在單一 reward 上會過度最佳化(部)。

### 4.3 音樂

**已有的一般層級證據:**
- MusicRL:品質 RM 與偏好 RM 互相拉扯;
- TuneJury:reward 上升伴隨 fidelity 漂移;
- MR-FlowDPO:多 reward 中某些軸被過度最佳化;
- Rubric-T2M:單一評估器最佳化會劣化其他評估器;
- GAPT。

**在我們搜尋範圍內未見:**
- 「音樂 RM 系統性懲罰自然淡出,而逐秒 credit 把這個偏差放大成集中的更新方向」的報告。

### 4.4 與本專案的對應

| 本專案觀察(REAL) | 已有的同類現象 | 我們多出的部分 |
|---|---|---|
| A6 讓 RM 上升,獨立品質下降(PQ −0.27,4 seeds) | Gao(proxy 與 gold 分離)、Rubric-T2M(跨評估器退化)、When-FG(固定 λ 被 process reward 利用) | 機制鏈的量測:RM 尾段偏差 → 逐秒 credit → 偏離集中在尾段 → 獨立品質下降 |
| 偏離是 A3 的 9.7 倍,78% 在最後 5 秒 | LLM 的 KL 集中(Qi、URIAL、Sparse but Critical) | 音訊擴散上逐秒的量測,以及「credit 設計 → 偏離形狀」的連結 |
| RM 罰自然淡出 5.4 個主體 SD;Audiobox PQ 不罰 | 旁證:LoCA 的尾端靜音失敗定義、MR-FlowDPO 的靜音閾值 | 對特定 RM 的反事實探針 |

---

## 5. Trust region 與自適應正則;Adam 二階動差動態

### 5.1 Trust region 與 natural gradient

**理論骨架:**
- Natural policy gradient(Kakade 2001)與 CPI(Kakade & Langford 2002)。
- TRPO(Schulman et al. 2015)(部):
  - 理論下界用的是 max-KL,實作改用平均 KL;
  - 二次近似下,搜尋方向與預算 δ 無關,δ 只決定步長。

  本專案「全域懲罰只縮放、不改形狀」的命題,是這條幾何的直接應用,不是新定理。

**懲罰係數的自適應:**
- PPO(Schulman et al. 2017):adaptive KL penalty。作者報告它比 clipping 差。
- Ziegler et al.(2019):對數空間的比例控制器,讓 KL 追蹤目標值。本專案控制器的對數空間更新與此一階相同。

**實作與替代形式:**
- Engstrom et al.(2020):實作細節大幅影響 trust region 是否真被維持。
- Otto et al.(2021):逐 state 的可微 trust region。
- MDPO(Tomar et al. 2020)(書)。

### 5.2 約束 RL:Lagrangian、PID、CVaR、約束聚合

**Lagrangian 與 dual 更新:**
- CMDP 的 Lagrangian 理論:Altman 1999。
- CPO(Achiam et al. 2017)。
- RCPO(Tessler et al. 2019):dual 變數的投影梯度上升,單一純量約束。

**PID 與 PI 控制器:**
- PID Lagrangian(Stooke et al. 2020)(部):傳統 dual 更新等於積分控制,因此會**振盪與過衝**;加入比例、微分項可以阻尼。更新是加法式,不在對數空間。
- νPI(Sohrabi et al. 2024)(摘):延伸 Stooke 的 PI 觀點,討論把常見的最小化技巧用在 dual 上可能加劇振盪。
- APD(Chen et al. 2024)(摘):primal 學習率與 Lagrange 乘子互相耦合,提出兩者聯合自適應。這與本專案 DMA6(以學習率匹配取代 dual)概念相近。

**CVaR 與平均到 max 的內插:**
- CVaR 的凸表示:Rockafellar & Uryasev 2000;RL 中的 CVaR 約束:Chow et al. 2018。
- TERM(Li et al. 2021)在平均與 max 之間連續內插。
- 注意:本專案的 CVaR_k 是對**確定的 30 個秒**取「前 k 大的平均」,**不是**對軌跡隨機性取尾部風險。兩者同名,物件不同。

**約束聚合:**
- 把大量局部約束以 p-norm(冪平均)或 KS 函數聚合成一條,是結構最佳化中應力約束的經典做法(Le et al. 2010)。
- 本專案時間信任域的逐秒有效權重 ρ_t = (D̄_t/M_p)^{p−1},正是冪平均 M_p 對 D_t 的梯度。p = 1 退化為全域平均,p → ∞ 趨近 max。

### 5.3 逐位置的 trust region / KL

| 工作 | 內容 | 與本專案的差異 |
|---|---|---|
| Qi et al. 2025 | 逐位置固定排程的 β_t | LLM、SFT;權重是固定排程,不依當下偏離大小 |
| TwDPO(Huang et al. 2026) | 由 attention 決定的逐 token KL 權重,作者稱之為局部自適應 trust region | 權重來自 attention,不是偏離大小;DPO |
| SparsePO(Christopoulou et al. 2025)、KL-Cov(Cui et al. 2025) | 學出的逐 token 遮罩;只對 covariance 前 k 的 token 加 KL | 「只罰 top-k」與 CVaR_k 同型,挑選準則不同 |
| Trust Region Masking(Li et al. 2025) | 以 max token KL 建立理論與遮罩;依先前閱讀,只用 max 或只用平均都失敗,並用才穩定 | 對象是 rollout 策略 vs 訓練策略,不是 reference |
| TROLL(Becker et al. 2026)、GSPO(Zheng et al. 2025) | token 層級 trust region;序列層級 ratio | LLM |
| **MORPH** | 逐樂段 KL + dual 預算,**均勻**聚合 | 最接近。差異:峰值敏感聚合 vs 均勻;逐秒 vs 樂段;forward-process velocity MSE vs SDE Gaussian KL |

### 5.4 Adam 二階動差

**標準背景:**
- Adam 的 v 是 g² 的指數移動平均,記憶長度約為 1/(1 − β₂)(Kingma & Ba 2015)。
- AdamW 把 weight decay 從梯度中解耦(Loshchilov & Hutter 2019)。
- AMSGrad 分析了 v 的記憶對收斂的影響(Reddi et al. 2018)。

**v 與當下梯度脫鉤:**
- **Bai et al.(2026,ICML)**(摘):loss spike 的根源在 Adam 的二階動差估計器。當 v_t 無法追蹤當下的 g_t²,v 會自主衰減,使 preconditioned Hessian 的最大特徵值長時間超過 2/η。
- 其他關於 Adam 不穩定的工作:Molybog et al. 2023、Wortsman et al. 2024、Takase et al. 2025(書)。

**本專案的觀察與這些文獻的關係:**
- **方向相反、機制同源。**
  - Bai et al. 的情形:g² ≪ v,v 衰減,有效步長變大,出現 spike。
  - 本專案(PDA6)的情形:dual 係數過衝(15 → 138),懲罰梯度短暫暴增,v 被灌大,有效步長變小,策略凍結。
  - 兩者都是「v 不追蹤當下 g²」。
- **恢復時間的閉式式子**(F(t) = 1 + Aβ₂^{t−s}/(1 − β₂^t))是 Adam 偏差校正 EMA 的初等代數,不是新理論。
- **在我們搜尋範圍內,未見有人報告「Lagrangian 過衝 → primal 二階動差灌大 → 凍結」。**
  - Stooke 與 νPI 談的是 dual 本身的振盪;
  - νPI 討論 Adam 用在 **dual** 上的問題;
  - 本專案的問題在 **primal**(LoRA)的 Adam 狀態。

### 5.5 可能削弱時間信任域的反面證據

1. **大小比形狀重要?** Gao et al.:KL 懲罰類似 early stopping,品質主要由偏離量決定。所以時間信任域必須在**相同全域偏離 G** 下與全域約束比較。不過,Flow-GRPO 在擴散模型上主張 KL 不等於 early stopping,兩邊證據衝突。
2. **以偏離大小為基礎的約束無法防止 hacking。** Kwa et al.:重尾 reward 誤差下,任何這類約束都無法保證。
3. **非均勻預算可能有害。** VideoAlign:非均勻 β_t 導致 hacking。
4. **形狀可能不重要。** TRPO:max 與平均 KL 效果相似(只在小任務上測過)。
5. **被壓掉的集中偏離可能正是有用的改變。** Sparse but Critical 的結果暗示這一點。本專案 A6 的尾段偏離包含「取消淡出」;這次 Audiobox PQ 不罰淡出,支持它主要是 hack,但仍需人耳驗證。

---

## 6. 音樂評估指標與已知偏差

| 指標 | 來源 | 量什麼 | 已知偏差與批評 | 對本專案的意涵 |
|---|---|---|---|---|
| **FAD**(VGGish) | Kilgour et al. 2019;VGGish:Hershey et al. 2017 | 嵌入分布的 Fréchet 距離 | 假設高斯;有限樣本偏差(Chong & Forsyth 2020 的 FID 分析;Gui et al. 2024 提出 FAD∞);依先前閱讀,VGGish 對音樂品質的相關性弱(Gui et al. 2024);Tailleur et al.(2024)發現環境音上 VGGish FAD 與感知的相關 < 0.1(摘) | 每格 24 個 prompt,FAD 幾乎不可用,只能作輔助並明列 n |
| **FAD∞ 與樣本數** | Gui et al. 2024;Aristorenas 2026(摘);Chen et al. 2026(書) | 外推到無限樣本 | 從固定語料重抽樣不會提供新的獨立錄音,frame 層級的 FAD∞ 仍有有限語料偏差(Aristorenas 用 ESC-50 驗證,**不是音樂**) | 不同 n 的 FAD 不可比 |
| **FD-MERT** | MERT:Li et al. 2024;fadtk 實作 | 以 MERT 特徵算 FD | 沒有標準層數;依先前閱讀,Gui et al. 2024 認為較低層較佳 | **我們的 RM 用凍結 MERT 特徵,FD-MERT 與 RM 共用表徵,不是獨立證據** |
| **FD-CLAP** | LAION-CLAP:Wu et al. 2023 | 以 CLAP 特徵算 FD | checkpoint 不同,數值就不同;AIME 研究認為音樂版 CLAP 的 FAD 與人類偏好較一致(部) | 必須明列 checkpoint |
| **KID / CMMD** | Bińkowski et al. 2018;Jayasumana et al. 2024 | 不偏的 MMD;不假設高斯 | KID 在音訊上沒有標準實作(依先前查詢) | 可作 FAD 的穩健替代 |
| **CLAP score** | LAION-CLAP;MS-CLAP:Elizalde et al. 2022 | 文字與音訊嵌入的 cosine | 依先前閱讀,MAD 研究中與人類偏好的 Kendall τ 只有約 0.10;各實作的 checkpoint 與長音訊處理不同 | 只比相對差,不跨研究比絕對值 |
| **MuQ-MuLan** | MuQ:Zhu et al. 2025;MuLan:Huang et al. 2022 | 文字與音樂的對齊 | 在我們搜尋範圍內未見與人類偏好的一致性研究;權重為非商業授權;訓練資料不公開 | 是我們最主要的文字對齊指標,但沒有外部效度證據 |
| **Audiobox Aesthetics**(PQ / CE / CU / PC) | Tjandra et al. 2025 | 四軸無參照美學分數 | 10 秒滑窗、依長度加權平均;依先前閱讀,DiffRhythm+ 提到它可能高估;MR-FlowDPO 拿它當 reward,一旦被最佳化就不再獨立 | 我們只用作評估、不當 reward。本專案實測:它的 PQ 不罰自然淡出,CE 會罰。**必須逐軸報告** |
| **KL-PaSST** | PaSST:Koutini et al. 2022;用法見 Copet et al. 2023、Evans et al. 2025、Liu et al. 2024 | 生成音訊與參考音訊的 AudioSet 標籤分布 KL | 依先前閱讀,各實作的方向、softmax / sigmoid、池化方式不同;需要逐 prompt 配對的真實音訊;MusicCaps 部分來自 AudioSet 訓練集,有污染風險(推論) | 我們沒有逐 prompt 的參考音訊,不採用 |
| **MQAScore** | Lee et al. 2026(摘;ICASSP 2027 投稿中的預印本) | 用 large audio-language model 對 5 個維度的原子概念回答是 / 否的機率,衡量**文字對齊** | 名稱容易誤會,它**不是**音質指標;它繼承 audio-language model 的偏差;尚未經同儕審查 | 只能當文字對齊的細粒度補充 |
| **PAM** | Deshmukh et al. 2024(摘) | 以 prompt 讓 audio-language model 評音質 | 同樣依賴 audio-language model | 可作參考 |
| **人評** | 自動指標與人類偏好的落差見 Zhang et al. 2025(摘);依先前閱讀,Rubric-T2M 只有 7 位聽者、52 次判斷 | — | 自動指標(含 MAD 等參照式指標)與人類偏好之間有明顯落差(Zhang et al. 2025) | 本專案的盲聽素材已備妥,**尚未收資料** |

**評估面的三個結論:**
1. 單一評估器被最佳化後會失去獨立性(Rubric-T2M、MR-FlowDPO)。本專案的 RM 與 FD-MERT 共用 MERT,所以 FD-MERT 只能當輔助證據。
2. 各自動指標與人類偏好的一致性在不同研究中不一致(AIME 與 MAD 的結論不完全相同),所以必須用多指標加上人評。
3. 每格 24 個 prompt 時,FAD / FD 類指標不可靠。逐樣本平均的指標(PQ、CLAP、MuQ)可以用 bootstrap CI,但 CI 才是依據。

---

## 7. 貢獻定位

### 7.1 借來的工具(不是我們的原創)

| 工具 | 標準出處 | 本專案怎麼用 |
|---|---|---|
| 雙向置中(double centring)/ 雙因子 ANOVA 交互作用殘差 | Tukey 1949;Gower 1966 | A6 的局部項 ℓ_{gk} |
| 逐位置 baseline / control variate | Lavenberg & Welch 1981;Glynn & Szechtman 2002;Weaver & Tao 2001;Greensmith et al. 2004 | 同一秒的組內平均 |
| 整段 + 局部 advantage 的凸組合 | When-FG、SpatialFlow-GRPO、SCANNER、LongCat、LoCA | A6 = (1−λ)a + λ·逐秒 advantage |
| 保持平均的箱形投影 | capped simplex 投影(Wang & Lu 2015) | A7 |
| Lagrangian dual、投影 dual 上升 | Altman 1999;Tessler et al. 2019;Achiam et al. 2017 | PDA6 的全域約束 |
| PID / PI 控制的乘子更新 | 古典控制;在約束 RL 中的用法見 Stooke et al. 2020、Sohrabi et al. 2024 | 控制器 v2 / v3 |
| 對數空間的自適應 KL 係數 | Ziegler et al. 2019;PPO | 控制器的對數空間更新 |
| 冪平均 / p-norm 約束聚合 | Le et al. 2010;TERM(Li et al. 2021) | 時間信任域 M_p 與 ρ_t |
| CVaR | Rockafellar & Uryasev 2000;Chow et al. 2018 | CVaR_k(前 k 秒平均;物件不同,見 §5.2) |
| 「預算只改步長、不改方向」 | TRPO 的 natural-gradient 幾何;Kakade 2001 | 時間信任域的動機命題 |
| Adam 二階動差的 EMA 記憶 | Kingma & Ba 2015;Reddi et al. 2018;Bai et al. 2026 | 凍結機制的閉式分析 |
| 速度場 MSE 當 reference 偏離 | Flow-GRPO;ORW-CFM-W2;CRD | D_t 的定義 |
| 平均填補(mean imputation) | 標準資料處理 | R0-body:尾段 6 秒 reward 換成主體平均 |

### 7.2 定位表

**欄位定義:**
- **欄 1:已確認的發現。** 只寫真實訓練與評估的資料,數字取自本里程碑報告的其他章節。
- **欄 2:可能原創的方向。** 一律寫成「在我們搜尋範圍內未見」。
- **欄 3:尚未證明的新演算法或理論。**
- **欄 4:要寫成論文還缺什麼。**

| 主題 | 欄 1:已確認的發現(REAL) | 欄 2:可能原創的方向 | 欄 3:尚未證明 | 欄 4:論文還缺什麼 |
|---|---|---|---|---|
| **時間 credit 與獨立品質** | A6 − A3:PQ −0.27 [−0.43, −0.10](4 個訓練 seed 統合)、CU −0.54、MuQ −0.076;88% 的曲子取消淡出;RM 分數上升 | 在音樂擴散 RL 上量出「RM 局部偏差 → 逐秒 credit → 集中更新 → 獨立品質下降」的完整機制鏈。在我們搜尋範圍內未見於音樂。LLM agent 已有經驗前例(When-FG),所以**只能主張音樂/擴散上的實證與量測方法** | 偏差放大條件的理論(細粒度 credit 何時放大 RM 局部偏差):目前只有合成 Monte Carlo 驗證 | 每臂 ≥ 3–5 個 seed;人評;baseline 要含:RLinf 的 frame / video 模式、LoCA 式單向置中、SpatialFlow / When-FG 式逐位置 std、When-FG 的 λ 衰減;換一個 RM 重做(如 TuneJury 類) |
| **偏離集中在尾段** | 在 128 個共同固定狀態上,A6 的速度場偏離是 A3 的 9.7 倍 [8.7, 10.9];多出的偏離 78% 在最後 5 秒 | 在音訊擴散上逐秒量測 reference 偏離,並連結到 credit 設計。在我們搜尋範圍內未見。LLM 已有「KL 集中」的觀察(Qi、URIAL、Sparse but Critical),集中現象本身不是新的 | — | 速度場偏離 ≠ 輸出音訊的逐秒改變(Laidlaw 的警告;latent 與 decoder 會跨秒混合),需要在解碼後的音訊上量測;多個 checkpoint、多個 seed |
| **RM 的淡出 / 尾段偏差** | base 的自然淡出被 RM 罰 5.4 個主體 SD;Audiobox PQ 不罰(+0.16,CI 含 0),CE 罰 2.3、CU 罰 0.5。所以 RM 的懲罰是「放大」,不是「全錯」 | 音樂 RM 對自然淡出的系統性懲罰,在我們搜尋範圍內未見直接報告(只有 LoCA、MR-FlowDPO、Rubric 的旁證) | 這個偏差是否普遍存在於其他音樂 RM(TuneJury、以 Audiobox 當 reward 等) | 跨 RM 探針;淡出的人耳判斷;RM 以整段標籤訓練,逐秒輸出的定位能力尚未驗證 |
| **R0-body 修正** | 2×2 factorial 交互作用 I_PQ = +0.52 [+0.30, +0.75](加入 seed 間變異後為 [+0.21, +0.84]);對 A3 +0.04,對 A6 +0.56;R0A6 的 RM 增益移回主體。**只有一個訓練 seed**,另一個 seed 待補 | 在 credit 之前修正 reward 的已知偏差區段,並用 factorial 證明修正只作用在時間 credit 上。這個「診斷 + 修正」的組合在我們搜尋範圍內未見。填補本身是標準手法 | 自動化版本:依外部評估器估計逐秒偏差上界後做收縮;Huber 式截斷後再雙向置中(目前只有合成實驗排程) | 補 seed;尾段窗長(6 秒)的敏感度;其他做法(只遮罩、零權重、只降局部項)的消融;確認它沒有壓掉合理的結尾;人評 |
| **全域 dual × AdamW** | 控制器 v2 的係數過衝(15 → 138),AdamW 二階動差被灌大,策略凍結;閉式解顯示恢復時間遠長於訓練長度。DMA6(降 lr 匹配偏離)救回 83% 的 PQ 損失,剩下的 −0.08 依預先登記判為「不確定」 | 在擴散 RL 的 reference 偏離約束中,記錄「dual 過衝 → primal 二階動差灌大 → 凍結」的機制鏈。元件都已知(§5.4),連結在我們搜尋範圍內未見 | 解耦懲罰(懲罰梯度不進 Adam 的 v);控制器 v3 | 控制器重播模型;比較 PID(Stooke)、νPI、對數空間 P(Ziegler)、投影 dual(RCPO)在 Adam 下的行為;多 seed;完整報告 v̂ 診斷 |
| **時間信任域(PD3A6 p = 1 vs M23A6 p = 2)** | 尚無結果(執行中) | 把 reference 偏離沿輸出音訊時間拆開,以峰值敏感泛函(M_p、CVaR_k)搭配單一乘子作為 trust region。在我們搜尋範圍內,擴散 / flow RL 中未見。最接近的是 MORPH 的均勻樂段 KL 預算、Qi / TwDPO 的逐 token 加權 KL、TRM 的 max token KL | PD3A6 / M23A6 本身 | 在**相同全域偏離 G** 下比較(回應 Gao 的「KL 類似 early stopping」);p ∈ {1, 2, ∞} 與 CVaR;仿 TRM 的「平均 + 峰值」混合;與 MORPH 式均勻樂段預算對照 |
| **公平調參的 DDPO** | seed 42 上 DDPO(lr 3×10⁻⁴)相對 A0 的 CE +0.40 撐過 Holm;PQ +0.18 撐不過 | 無(方法是標準的) | — | 與 R0A6 放在同一面板比較;多 seed |
| **評估協定** | 多個獨立評估器(Audiobox 逐軸、MuQ-MuLan、兩種 CLAP、FAD、多樣性、淡出率) | 無 | — | FAD 需要更大的 n 並明列 n;明說 FD-MERT 與 RM 共用 MERT;MuQ-MuLan 缺人類一致性證據;人評 |

### 7.3 最大的三個定位風險

**1. MORPH(Meng 2026,Zenodo,DOI 10.5281/zenodo.24751671)**
- **重疊:**
  - 音樂 flow matching 上的 RL;
  - credit 沿音樂時間(樂段)與 flow time 兩軸分配;
  - leave-one-out baseline,尺度只用先前批次計算;
  - 逐樂段 reference KL 加 dual 預算。
- **它同時碰到本專案兩條主線:** 時間 credit 與時間結構的 trust region。
- **差異:**
  - credit 來自 counterfactual 分支,不是 RM 逐秒分數;
  - 用 PPO 式目標,不是 NFT;
  - 沒有雙向置中;
  - KL 是均勻聚合,不是峰值敏感聚合;
  - 單位是樂段,不是秒。
- **可信度:** 單一作者、未經同儕審查、沒有程式碼。但時間早於本專案的公開紀錄,**任何投稿都必須正面比較**。

**2. Rubric-T2M(Wang et al. 2026)、ACE-Step 1.5 與 RLinf 程式庫**
- **重疊:**
  - 同一系列的 base 加 LoRA 加 DiffusionNFT,G = 4、30 秒、batch std;
  - 「單一評估器最佳化會劣化其他評估器」已被報告;
  - RLinf 的開源程式已有逐 frame-chunk advantage 到 NFT 逐位置權重的相同映射。
- **後果:** 基線與逐 frame NFT 權重本身都不能主張新穎;貢獻只能落在 credit 的結構、RM 偏差的診斷與修正、約束的動態。

**3. 細粒度 credit 文獻族**
- **When-FG:** 已在經驗上做過「固定 λ 被有偏 reward 利用、λ 衰減可緩解」。
- **SpatialFlow-GRPO、SCANNER、LongCat、LoCA:** 已有與 A6 同族的凸組合 credit。
- **逐位置 KL 文獻:** Qi et al. 2025、TwDPO、TRM 已有逐位置 / 峰值 KL 的想法。

審稿人可能把 A6 看成「已知族的一個參數化」,把時間信任域看成「逐 token KL 換成逐秒」。回應方式必須是:精確性質(§3.4)、音樂特有的偏差證據(§4.4),以及在相同 G 下的對照實驗。

### 7.4 措辭規則

- 不寫「首次」「第一個」「novel」。改寫成「在我們搜尋範圍內未見」,並附上搜尋範圍(§9)。
- 雙向置中、Lagrangian dual、PID 控制器、p-norm 聚合、CVaR、Adam 動差分析一律標出處(§7.1),不寫成我們的方法貢獻。
- 「參考偏離」不稱為 KL。
- 只有一個 seed 的結果(R0-body、PDA6、DMA6、DDPO)要寫明 seed 數。

---

## 8. 參考文獻

**格式:** 作者. 標題. venue 年份. 識別碼。

**標記:**
- 「✓」:2026-12-15 已核對標題、作者、年份。
- 括號內是 venue 的證據來源:
  - [arXiv 註]:arXiv 的 comment 或 journal_ref;
  - [PMLR] / [JMLR] / [NeurIPS 頁]:官方頁面;
  - [S2]:Semantic Scholar 紀錄。

  沒有標 venue 的,只引 arXiv 版本。
- 閱讀深度見 §0.2。

### 8.1 Diffusion / flow RL

- Black, K., et al. Training Diffusion Models with Reinforcement Learning. ICLR 2024. arXiv:2305.13301. ✓ [S2]
- Fan, Y., et al. DPOK: Reinforcement Learning for Fine-tuning Text-to-Image Diffusion Models. NeurIPS 2023. arXiv:2305.16381. ✓ [arXiv 註]
- Zhang, Y., et al. Large-scale Reinforcement Learning for Diffusion Models. arXiv:2401.12244, 2024. ✓
- Xu, J., et al. ImageReward: Learning and Evaluating Human Preferences for Text-to-Image Generation. NeurIPS 2023. arXiv:2304.05977. ✓ [S2]
- Clark, K., et al. Directly Fine-Tuning Diffusion Models on Differentiable Rewards (DRaFT). ICLR 2024. arXiv:2309.17400. ✓ [arXiv 註]
- Prabhudesai, M., et al. Aligning Text-to-Image Diffusion Models with Reward Backpropagation (AlignProp). arXiv:2310.03739, 2023. ✓
- Wallace, B., et al. Diffusion Model Alignment Using Direct Preference Optimization. CVPR 2024. arXiv:2311.12908. ✓ [S2]
- Yang, K., et al. Using Human Feedback to Fine-tune Diffusion Models without Any Reward Model (D3PO). CVPR 2024. arXiv:2311.13231. ✓ [arXiv 註]
- Li, S., et al. Aligning Diffusion Models by Optimizing Human Utility (Diffusion-KTO). NeurIPS 2024. arXiv:2404.04465. ✓ [S2]
- Rafailov, R., et al. Direct Preference Optimization: Your Language Model is Secretly a Reward Model. NeurIPS 2023. arXiv:2305.18290. ✓ [S2]
- Zheng, K., et al. DiffusionNFT: Online Diffusion Reinforcement with Forward Process. ICLR 2026(Oral). arXiv:2509.16117;程式碼 github.com/NVlabs/DiffusionNFT。✓ [arXiv 註]
- Liu, J., et al. Flow-GRPO: Training Flow Matching Models via Online RL. NeurIPS 2025. arXiv:2505.05470. ✓ [S2]
- Xue, Z., et al. DanceGRPO: Unleashing GRPO on Visual Generation. arXiv:2505.07818, 2025. ✓
- Li, J., et al. MixGRPO: Unlocking Flow-based GRPO Efficiency with Mixed ODE-SDE. arXiv:2507.21802, 2025. ✓
- He, X., et al. TempFlow-GRPO: When Timing Matters for GRPO in Flow Models. ICLR 2026. arXiv:2508.04324. ✓ [S2]
- Li, Y., et al. BranchGRPO: Stable and Efficient GRPO with Structured Branching in Diffusion Models. arXiv:2509.06040, 2025. ✓
- Wang, J., et al. GRPO-Guard: Mitigating Implicit Over-Optimization in Flow Matching via Regulated Clipping. arXiv:2510.22319, 2025. ✓
- Xue, S., et al. Advantage Weighted Matching: Aligning RL with Pretraining in Diffusion Models. ICML 2026. arXiv:2509.25050. ✓ [arXiv 註]
- Domingo-Enrich, C., et al. Adjoint Matching: Fine-tuning Flow and Diffusion Generative Models with Memoryless Stochastic Optimal Control. arXiv:2409.08861, 2024. ✓
- Uehara, M., et al. Fine-Tuning of Continuous-Time Diffusion Models as Entropy-Regularized Control. arXiv:2402.15194, 2024. ✓
- Wan, Z., et al. DiffusionART: Efficient, Stable and Scalable Reinforcement of Diffusion Models. arXiv:2610.12572, 2026. ✓
- Xu, Y., et al. Designing Reinforcement Learning for Diffusion Models: A Unified Path-Space View. NeurIPS 2026. arXiv:2608.14430. ✓ [arXiv 註]
- Cao, P., et al. When Anchors Shift the Target: Advantage-Gated Adaptation for Diffusion Reinforcement Learning. arXiv:2611.23038, 2026. ✓
- Zhu, Y., et al. Diffusion Reinforcement Learning via Centered Reward Distillation. arXiv:2603.14128, 2026. ✓
- Fan, J., et al. Online Reward-Weighted Fine-Tuning of Flow Matching with Wasserstein Regularization. ICLR 2025. arXiv:2502.06061. ✓ [S2]
- Fan, J., et al. Adaptive Divergence Regularized Policy Optimization for Fine-tuning Generative Models. arXiv:2510.18053, 2025. ✓
- Zhang, Z., et al. Confronting Reward Overoptimization for Diffusion Models: A Perspective of Inductive and Primacy Biases (TDPO-R). ICML 2024. arXiv:2402.08552. ✓ [arXiv 註]
- Liu, J., et al. Improving Video Generation with Human Feedback (VideoAlign / Flow-DPO). arXiv:2501.13918, 2025. ✓
- Passaro, R., et al. Distribution-Based Regularization for Reward Fine-Tuning Diffusion and Flow Models. arXiv:2610.24897, 2026. ✓
- Pan, T., et al. NormGuard: Reward-Preserving Norm Constraints in Flow-Matching Reinforcement Learning. arXiv:2606.27771, 2026. ✓
- He, H., et al. GARDO: Reinforcing Diffusion Models without Reward Hacking. arXiv:2512.24138, 2025. ✓
- Xing, X., et al. Focus-N-Fix: Region-Aware Fine-Tuning for Text-to-Image Generation. CVPR 2025. arXiv:2501.06481. ✓ [S2]
- Lipman, Y., et al. Flow Matching for Generative Modeling. ICLR 2023. arXiv:2210.02747. ✓ [S2]
- Hu, E. J., et al. LoRA: Low-Rank Adaptation of Large Language Models. ICLR 2022. arXiv:2106.09685. ✓ [S2]

### 8.2 音樂與音訊的 RL 與對齊

- Cideron, G., et al. MusicRL: Aligning Music Generation to Human Preferences. ICML 2024(PMLR 235). arXiv:2402.04229. ✓ [S2]
- Copet, J., et al. Simple and Controllable Music Generation (MusicGen). NeurIPS 2023. arXiv:2306.05284. ✓ [arXiv 註]
- Novack, Z., et al. DITTO: Diffusion Inference-Time T-Optimization for Music Generation. ICML 2024. arXiv:2401.12179. ✓ [arXiv 註]
- Novack, Z., et al. DITTO-2: Distilled Diffusion Inference-Time T-Optimization for Music Generation. arXiv:2405.20289, 2024. ✓
- Uehara, M., et al. Reward-Guided Iterative Refinement in Diffusion Models at Test-Time with Applications to Protein and DNA Design. arXiv:2502.14944, 2025. ✓
- Kim, Y., et al. Lookahead Sample Reward Guidance for Test-Time Scaling of Diffusion Models (LiDAR). ICML 2026. arXiv:2602.03211. ✓ [arXiv 註]
- Majumder, N., et al. Tango 2: Aligning Diffusion-based Text-to-Audio Generations through Direct Preference Optimization. ACM MM 2024. arXiv:2404.09956. ✓ [arXiv 註]
- Liao, H., et al. BATON: Aligning Text-to-Audio Model with Human Preference Feedback. arXiv:2402.00744, 2024. ✓
- Bai, Y., et al. DRAGON: Distributional Rewards Optimize Diffusion Generative Models. TMLR 2025. arXiv:2504.15217. ✓ [arXiv 註]
- Ziv, A., et al. MR-FlowDPO: Multi-Reward Direct Preference Optimization for Flow-Matching Text-to-Music Generation. arXiv:2512.10264, 2025. ✓
- Chen, H., et al. DiffRhythm+: Controllable and Flexible Full-Length Song Generation with Preference Optimization. ASRU 2025. arXiv:2507.12890. ✓ [S2]
- Zhang, H., et al. Towards Hallucination-Free Music: A Reinforcement Learning Preference Optimization Framework for Reliable Song Generation. arXiv:2508.05011, 2025. ✓
- Wang, P., et al. Rubric-Based Optimization for Text-to-Music Generation. arXiv:2610.03589, 2026. ✓
- Gong, J., et al. ACE-Step: A Step Towards Music Generation Foundation Model. arXiv:2506.00045, 2025. ✓
- Gong, J., et al. ACE-Step 1.5: Pushing the Boundaries of Open-Source Music Generation. arXiv:2602.00744, 2026. ✓
- Kim, Y., et al. TuneJury: An Open Metric for Improving Music Generation Preference Alignment. arXiv:2606.17006, 2026. ✓
- Kim, Y., et al. Improving Text-to-Music Generation with Human Preference Rewards. arXiv:2606.21670, 2026(ICME 2026 Grand Challenge 報告). ✓ [arXiv 註]
- Zhuang, J., et al. MuseCritic: Learning Multi-Aspect Song Rewards through Natural-Language Aesthetic Critiques. arXiv:2608.11755, 2026. ✓
- Liu, J., et al. LoCA: Local Credit Assignment for Reinforcement Learning of Autoregressive Flow-Matching TTS. arXiv:2610.28035, 2026. ✓
- Meng, R. MORPH: Bi-Temporal Online Reinforcement Learning for Structure-Aware Music Flow Matching. Zenodo preprint, 2026-12-02. DOI:10.5281/zenodo.24751671. ✓(DataCite)
- Wu, Y., et al. Generative Adversarial Post-Training Mitigates Reward Hacking in Live Human-AI Music Interaction (GAPT). ICLR 2026. arXiv:2511.17879. ✓ [S2]
- Li, X., et al. Resonate: Reinforcing Text-to-Audio Generation via Online Feedback from Large Audio Language Models. arXiv:2603.11661, 2026. ✓
- Gu, Y., et al. Investigating Group Relative Policy Optimization for Diffusion Transformer based Text-to-Audio Generation. arXiv:2603.01565, 2026. ✓
- Herremans, D., & Roy, A. Aligning Generative Music AI with Human Preferences: Methods and Challenges. AAAI 2026(Senior Member Track). arXiv:2511.15038. ✓ [arXiv 註]
- Kim, Y., et al. Music Arena: Live Evaluation for Text-to-Music. NeurIPS 2025 Creative AI Track. arXiv:2507.20900. ✓ [arXiv 註]
- Huang, Y., et al. Aligning Text-to-Music Evaluation with Human Preferences (MAD;MusicPrefs). ISMIR 2025. arXiv:2503.16669. ✓ [S2]
- Grötschla, F., et al. Benchmarking Music Generation Models and Metrics via Human Preference Studies (AIME). ICASSP 2025. arXiv:2506.19085. ✓ [arXiv 註]
- Yao, J., et al. SongEval: A Benchmark Dataset for Song Aesthetics Evaluation. arXiv:2505.10793, 2025. ✓
- Liu, C., et al. MusicEval: A Generative Music Dataset with Expert Ratings for Automatic Text-to-Music Evaluation. ICASSP 2025. arXiv:2501.10811. ✓ [arXiv 註]

### 8.3 Dense / temporal credit

- Williams, R. J. Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning. Machine Learning 8:229–256, 1992. DOI:10.1007/BF00992696. ✓(Crossref)
- Weaver, L., & Tao, N. The Optimal Reward Baseline for Gradient-Based Reinforcement Learning. UAI 2001. arXiv:1301.2315. ✓ [arXiv 註]
- Greensmith, E., Bartlett, P. L., & Baxter, J. Variance Reduction Techniques for Gradient Estimates in Reinforcement Learning. JMLR 5:1471–1530, 2004. ✓ [JMLR]
- Tucker, G., et al. The Mirage of Action-Dependent Baselines in Reinforcement Learning. ICML 2018. arXiv:1802.10031. ✓ [arXiv 註]
- Schulman, J., et al. High-Dimensional Continuous Control Using Generalized Advantage Estimation. ICLR 2016. arXiv:1506.02438. ✓ [S2]
- Arjona-Medina, J. A., et al. RUDDER: Return Decomposition for Delayed Rewards. NeurIPS 2019. arXiv:1806.07857. ✓ [S2]
- Harutyunyan, A., et al. Hindsight Credit Assignment. NeurIPS 2019. arXiv:1912.02503. ✓ [arXiv 註]
- Mesnard, T., et al. Counterfactual Credit Assignment in Model-Free Reinforcement Learning. ICML 2021. arXiv:2011.09464. ✓ [S2]
- Pignatelli, E., et al. A Survey of Temporal Credit Assignment in Deep Reinforcement Learning. arXiv:2312.01072, 2023. ✓
- Wu, Z., et al. Fine-Grained Human Feedback Gives Better Rewards for Language Model Training. NeurIPS 2023. arXiv:2306.01693. ✓ [arXiv 註]
- Uesato, J., et al. Solving Math Word Problems with Process- and Outcome-Based Feedback. arXiv:2211.14275, 2022. ✓
- Lightman, H., et al. Let's Verify Step by Step. ICLR 2024. arXiv:2305.20050. ✓ [S2]
- Wang, P., et al. Math-Shepherd: Verify and Reinforce LLMs Step-by-step without Human Annotations. ACL 2024. arXiv:2312.08935. ✓ [S2]
- Cui, G., et al. Process Reinforcement through Implicit Rewards (PRIME). arXiv:2502.01456, 2025. ✓
- Cheng, J., et al. Stop Summation: Min-Form Credit Assignment Is All Process Reward Model Needs for Reasoning (PURE). NeurIPS 2025. arXiv:2504.15275. ✓ [arXiv 註]
- Zhong, H., et al. DPO Meets PPO: Reinforced Token Optimization for RLHF (RTO). ICML 2025. arXiv:2404.18922. ✓ [arXiv 註]
- Chan, A. J., et al. Dense Reward for Free in Reinforcement Learning from Human Feedback (ABC). ICML 2024. arXiv:2402.00782. ✓ [S2]
- Yin, Y., et al. Segmenting Text and Learning Their Rewards for Improved RLHF in Language Model. TMLR 2025. arXiv:2501.02790. ✓ [S2]
- Zeng, Y., et al. Token-level Direct Preference Optimization. ICML 2024. arXiv:2404.11999. ✓ [S2]
- Shao, Z., et al. DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models (GRPO). arXiv:2402.03300, 2024. ✓
- Ahmadian, A., et al. Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in LLMs (RLOO). arXiv:2402.14740, 2024. ✓
- Liu, Z., et al. Understanding R1-Zero-Like Training: A Critical Perspective (Dr. GRPO). arXiv:2503.20783, 2025. ✓
- Zhao, L., Cao, Z., & Hu, X. When Fine-Grained Credit Assignment Helps and Hurts: Multimodal Agentic Reinforcement Learning through Video Editing. arXiv:2610.35497, 2026. ✓
- Chen, W., et al. S2T-RLHF: Hierarchical Credit Assignment for Stable Preference-Based RLHF. arXiv:2607.18258, 2026. ✓
- Hu, Y., et al. Direction-Aware Token Credit Assignment with Reward-Model Gradients (DATC). arXiv:2610.32772, 2026. ✓
- Rezaei, M., Lehmann, J., & Vahdati, S. Process Rewards for Outcome-Guided Reasoning Steps in LLM Reinforcement Learning (PROGRS). IJCNN 2026. arXiv:2604.02341. ✓ [arXiv 註]
- Yang, S., Chen, T., & Zhou, M. A Dense Reward View on Aligning Text-to-Image Diffusion with Preference. ICML 2024. arXiv:2402.08265. ✓ [arXiv 註]
- Liao, X., et al. CoCA: Step-level Reward for Free in RL-based T2I Diffusion Model Fine-tuning. arXiv:2505.19196, 2025. ✓
- Savani, Y., et al. Stepwise Credit Assignment for GRPO on Flow-Matching Models. CVPR 2026. arXiv:2603.28718. ✓ [arXiv 註]
- Deng, H., et al. DenseGRPO: From Sparse to Dense Reward for Flow Matching Model Alignment. ICLR 2026. arXiv:2601.20218. ✓ [arXiv 註]
- Chen, Y., et al. ReCAST: Reward Credit Assignment across Timesteps for Online Diffusion Reinforcement. arXiv:2609.13425, 2026. ✓
- Li, R., et al. Learning to Credit the Right Steps: Objective-aware Process Optimization for Visual Generation (OTCA). ACM MM 2026. arXiv:2604.19234. ✓ [S2]
- Yang, Y., et al. SpatialFlow-GRPO: Where Spatial Credit Drives Image Editing. arXiv:2606.26872, 2026. ✓
- Hu, S., et al. Blame Errant Words, Not the Canvas: Defect-Aware Spatial Credit Assignment for Visual Text Generation (SCANNER). arXiv:2610.20794, 2026. ✓
- Guo, Y., et al. ImageDoctor: Diagnosing Text-to-Image Generation via Grounded Image Reasoning. arXiv:2510.01010, 2025. ✓
- Ni, Z., et al. Seeing What Matters: Visual Preference Policy Optimization for Visual Generation (ViPO). CVPR 2026. arXiv:2511.18719. ✓ [S2]
- Yu, S., & Lu, C. CAST: Causal Advantage-Structured Training with Spatially Grounded Compositional Rewards for Diffusion Models. arXiv:2609.39441, 2026. ✓
- Yang, Y., et al. ReSC-Flow-GRPO: Reward-Guided Spatial Credit Assignment for Flow-Based Policy Optimization. arXiv:2609.32340, 2026. ✓
- Meituan LongCat Team, et al. LongCat-Video-Avatar 1.5 Technical Report. arXiv:2605.26486, 2026. ✓
- Wu, Z., et al. DenseDPO: Fine-Grained Temporal Preference Optimization for Video Diffusion Models. NeurIPS 2025(Spotlight). arXiv:2506.03517. ✓ [arXiv 註]
- Wang, S., et al. Harness Local Rewards for Global Benefits: Effective Text-to-Video Generation Alignment with Patch-level Reward Models (HALO). arXiv:2502.06812, 2025. ✓
- Wang, Y., et al. Token-Level Video Reinforcement Learning (TVRL). arXiv:2610.01973, 2026. ✓
- Zhang, G., et al. OmniNFT: Modality-wise Omni Diffusion Reinforcement for Joint Audio-Video Generation. arXiv:2605.12480, 2026. ✓
- Yu, C., et al. RLinf: Flexible and Efficient Large-scale Reinforcement Learning via Macro-to-Micro Flow Transformation. arXiv:2509.15965, 2025;程式庫 github.com/RLinf/RLinf。✓(程式庫以 GitHub API 確認存在)
- Wang, S., et al. π-StepNFT: Wider Space Needs Finer Steps in Online RL for Flow-based VLAs. arXiv:2603.02083, 2026. ✓
- Yao, J., et al. Fine-grained Preference Optimization Improves Zero-shot Text-to-Speech (FPO). IEEE TASLP. arXiv:2502.02950. ✓ [arXiv 註]

### 8.4 Reward hacking 與 over-optimization

- Gao, L., Schulman, J., & Hilton, J. Scaling Laws for Reward Model Overoptimization. ICML 2023. arXiv:2210.10760. ✓ [S2]
- Skalse, J., et al. Defining and Characterizing Reward Hacking. NeurIPS 2022. arXiv:2209.13085. ✓ [S2]
- Coste, T., et al. Reward Model Ensembles Help Mitigate Overoptimization. ICLR 2024. arXiv:2310.02743. ✓ [arXiv 註]
- Eisenstein, J., et al. Helping or Herding? Reward Model Ensembles Mitigate but do not Eliminate Reward Hacking. COLM 2024. arXiv:2312.09244. ✓ [arXiv 註]
- Ramé, A., et al. WARM: On the Benefits of Weight Averaged Reward Models. ICML 2024. arXiv:2401.12187. ✓ [S2]
- Kwa, T., Thomas, D., & Garriga-Alonso, A. Catastrophic Goodhart: Regularizing RLHF with KL Divergence Does Not Mitigate Heavy-Tailed Reward Misspecification. NeurIPS 2024. arXiv:2407.14503. ✓ [arXiv 註]
- Laidlaw, C., Singhal, S., & Dragan, A. Correlated Proxies: A New Definition and Improved Mitigation for Reward Hacking. ICLR 2025. arXiv:2403.03185. ✓ [arXiv 註]
- Jena, R., et al. Elucidating Optimal Reward-Diversity Tradeoffs in Text-to-Image Diffusion Models. WACV 2025. arXiv:2409.06493. ✓ [S2]
- Uehara, M., et al. Bridging Model-Based Optimization and Generative Modeling via Conservative Fine-Tuning of Diffusion Models (BRAID). arXiv:2405.19673, 2024. ✓
- Kim, S., Kim, M., & Park, D. Test-time Alignment of Diffusion Models without Reward Over-optimization (DAS). ICLR 2025. arXiv:2501.05803. ✓ [arXiv 註]
- Wang, Y., et al. Pref-GRPO: Pairwise Preference Reward-based GRPO for Stable Text-to-Image Reinforcement Learning. arXiv:2508.20751, 2025. ✓
- Qi, X., et al. Safety Alignment Should Be Made More Than Just a Few Tokens Deep. ICLR 2025. arXiv:2406.05946. ✓ [S2]
- Lin, B. Y., et al. The Unlocking Spell on Base LLMs: Rethinking Alignment via In-Context Learning (URIAL). arXiv:2312.01552, 2023. ✓
- Meng, H., et al. Sparse but Critical: A Token-Level Analysis of Distributional Shifts in RLVR Fine-Tuning of LLMs. ICLR 2026. arXiv:2603.22446. ✓ [arXiv 註]

### 8.5 Trust region、約束 RL 與最佳化器

- Kakade, S. M. A Natural Policy Gradient. NeurIPS 14, 2001. ✓ [NeurIPS 頁]
- Kakade, S., & Langford, J. Approximately Optimal Approximate Reinforcement Learning. ICML 2002, pp. 267–274. ✓(書目頁)
- Schulman, J., et al. Trust Region Policy Optimization. ICML 2015. arXiv:1502.05477. ✓ [arXiv 註]
- Schulman, J., et al. Proximal Policy Optimization Algorithms. arXiv:1707.06347, 2017. ✓
- Ziegler, D. M., et al. Fine-Tuning Language Models from Human Preferences. arXiv:1909.08593, 2019. ✓
- Engstrom, L., et al. Implementation Matters in Deep Policy Gradients: A Case Study on PPO and TRPO. ICLR 2020. arXiv:2005.12729. ✓ [arXiv 註]
- Otto, F., et al. Differentiable Trust Region Layers for Deep Reinforcement Learning. ICLR 2021. arXiv:2101.09207. ✓ [arXiv 註]
- Tomar, M., et al. Mirror Descent Policy Optimization. arXiv:2005.09814, 2020. ✓
- Altman, E. Constrained Markov Decision Processes. Chapman & Hall/CRC, 1999. DOI:10.1201/9781315140223(Crossref 顯示的是再版日期)。✓(Crossref)
- Achiam, J., et al. Constrained Policy Optimization. ICML 2017. arXiv:1705.10528. ✓ [arXiv 註]
- Tessler, C., Mankowitz, D. J., & Mannor, S. Reward Constrained Policy Optimization. ICLR 2019. arXiv:1805.11074. ✓ [arXiv 註]
- Stooke, A., Achiam, J., & Abbeel, P. Responsive Safety in Reinforcement Learning by PID Lagrangian Methods. ICML 2020. arXiv:2007.03964. ✓ [arXiv 註]
- Sohrabi, M., et al. On PI Controllers for Updating Lagrange Multipliers in Constrained Optimization (νPI). ICML 2024. arXiv:2406.04558. ✓ [arXiv 註]
- Chen, W., et al. Adaptive Primal-Dual Method for Safe Reinforcement Learning. arXiv:2402.00355, 2024. ✓
- Chow, Y., Ghavamzadeh, M., Janson, L., & Pavone, M. Risk-Constrained Reinforcement Learning with Percentile Risk Criteria. JMLR 18:1–51, 2018. ✓ [JMLR]
- Rockafellar, R. T., & Uryasev, S. Optimization of Conditional Value-at-Risk. Journal of Risk 2:21–41, 2000. DOI:10.21314/JOR.2000.038. ✓(Crossref)
- Li, T., et al. Tilted Empirical Risk Minimization (TERM). ICLR 2021. arXiv:2007.01162. ✓ [arXiv 註]
- Le, C., Norato, J., Bruns, T., Ha, C., & Tortorelli, D. Stress-Based Topology Optimization for Continua. Structural and Multidisciplinary Optimization 41:605–620, 2010. DOI:10.1007/s00158-009-0440-y. ✓(Crossref)
- Li, Y., et al. Trust Region Masking for Long-Horizon LLM Reinforcement Learning. arXiv:2512.23075, 2025. ✓
- Becker, P., et al. TROLL: Trust Regions improve Reinforcement Learning for Large Language Models. ICLR 2026. arXiv:2510.03817. ✓ [arXiv 註]
- Zheng, C., et al. Group Sequence Policy Optimization (GSPO). arXiv:2507.18071, 2025. ✓
- Huang, C., et al. Token-weighted Direct Preference Optimization with Attention (TwDPO). EMNLP 2026. arXiv:2605.21883. ✓ [S2]
- Christopoulou, F., et al. SparsePO: Controlling Preference Alignment of LLMs via Sparse Token Masks. EMNLP 2025. arXiv:2410.05102. ✓ [arXiv 註]
- Cui, G., et al. The Entropy Mechanism of Reinforcement Learning for Reasoning Language Models(含 KL-Cov). arXiv:2505.22617, 2025. ✓
- Kingma, D. P., & Ba, J. Adam: A Method for Stochastic Optimization. ICLR 2015. arXiv:1412.6980. ✓ [arXiv 註]
- Loshchilov, I., & Hutter, F. Decoupled Weight Decay Regularization (AdamW). ICLR 2019. arXiv:1711.05101. ✓ [arXiv 註]
- Reddi, S. J., Kale, S., & Kumar, S. On the Convergence of Adam and Beyond. ICLR 2018. arXiv:1904.09237. ✓ [arXiv 註]
- Bai, Z., et al. Adaptive Preconditioners Trigger Loss Spikes in Adam. ICML 2026(PMLR 306). arXiv:2506.04805. ✓ [PMLR]
- Molybog, I., et al. A Theory on Adam Instability in Large-Scale Machine Learning. arXiv:2304.09871, 2023. ✓
- Wortsman, M., et al. Small-scale Proxies for Large-scale Transformer Training Instabilities. ICLR 2024. arXiv:2309.14322. ✓ [S2]
- Takase, S., et al. Spike No More: Stabilizing the Pre-training of Large Language Models. COLM 2025. arXiv:2312.16903. ✓ [arXiv 註]
- Tukey, J. W. One Degree of Freedom for Non-Additivity. Biometrics 5, 1949(起始頁 232). DOI:10.2307/3001938. ✓(Crossref)
- Gower, J. C. Some Distance Properties of Latent Root and Vector Methods Used in Multivariate Analysis. Biometrika 53:325–338, 1966. DOI:10.1093/biomet/53.3-4.325. ✓(Crossref)
- Lavenberg, S. S., & Welch, P. D. A Perspective on the Use of Control Variables to Increase the Efficiency of Monte Carlo Simulations. Management Science 27(3):322–335, 1981. DOI:10.1287/mnsc.27.3.322. ✓(Crossref)
- Glynn, P. W., & Szechtman, R. Some New Perspectives on the Method of Control Variates. In Monte Carlo and Quasi-Monte Carlo Methods 2000, pp. 27–49, Springer, 2002. DOI:10.1007/978-3-642-56046-0_3. ✓(Crossref)
- Wang, W., & Lu, C. Projection onto the Capped Simplex. arXiv:1503.01002, 2015. ✓

### 8.6 評估指標

- Kilgour, K., et al. Fréchet Audio Distance: A Metric for Evaluating Music Enhancement Algorithms. arXiv:1812.08466, 2018. ✓
- Gui, A., et al. Adapting Frechet Audio Distance for Generative Music Evaluation. ICASSP 2024. arXiv:2311.01616. ✓ [S2];工具 github.com/microsoft/fadtk。
- Chong, M. J., & Forsyth, D. Effectively Unbiased FID and Inception Score and Where to Find Them. CVPR 2020. arXiv:1911.07023. ✓ [arXiv 註]
- Bińkowski, M., et al. Demystifying MMD GANs (KID). ICLR 2018. arXiv:1801.01401. ✓ [arXiv 註]
- Jayasumana, S., et al. Rethinking FID: Towards a Better Evaluation Metric for Image Generation (CMMD). CVPR 2024. arXiv:2401.09603. ✓ [S2]
- Tailleur, M., et al. Correlation of Fréchet Audio Distance With Human Perception of Environmental Audio Is Embedding Dependant. arXiv:2403.17508, 2024. ✓
- Aristorenas, A. J. Finite-Corpus Bias in Extrapolated Fréchet Audio Distance. arXiv:2612.00226, 2026. ✓
- Chen, Z., et al. Sample-Optimal Estimation of the Fréchet Inception Distance. arXiv:2610.07114, 2026. ✓
- Hershey, S., et al. CNN Architectures for Large-Scale Audio Classification (VGGish). ICASSP 2017. arXiv:1609.09430. ✓ [arXiv 註]
- Wu, Y., et al. Large-scale Contrastive Language-Audio Pretraining with Feature Fusion and Keyword-to-Caption Augmentation (LAION-CLAP). ICASSP 2023. arXiv:2211.06687. ✓ [S2]
- Elizalde, B., et al. CLAP: Learning Audio Concepts From Natural Language Supervision (MS-CLAP). arXiv:2206.04769, 2022. ✓
- Huang, Q., et al. MuLan: A Joint Embedding of Music Audio and Natural Language. ISMIR 2022. arXiv:2208.12415. ✓ [arXiv 註]
- Zhu, H., et al. MuQ: Self-Supervised Music Representation Learning with Mel Residual Vector Quantization(含 MuQ-MuLan). IEEE/ACM TASLP 33, 2025. arXiv:2501.01108. ✓ [S2]
- Li, Y., et al. MERT: Acoustic Music Understanding Model with Large-Scale Self-supervised Training. ICLR 2024. arXiv:2306.00107. ✓ [arXiv 註]
- Tjandra, A., et al. Meta Audiobox Aesthetics: Unified Automatic Quality Assessment for Speech, Music, and Sound. arXiv:2502.05139, 2025;github.com/facebookresearch/audiobox-aesthetics。✓
- Koutini, K., et al. Efficient Training of Audio Transformers with Patchout (PaSST). Interspeech 2022. arXiv:2110.05069. ✓ [S2]
- Evans, Z., et al. Stable Audio Open. ICASSP 2025. arXiv:2407.14358. ✓ [S2]
- Liu, H., et al. AudioLDM 2: Learning Holistic Audio Generation with Self-supervised Pretraining. IEEE/ACM TASLP. arXiv:2308.05734. ✓ [arXiv 註]
- Lee, W.-J., et al. MQAScore: Fine-Grained Text-Music Alignment Evaluation via Large Audio Language Model. arXiv:2610.31083, 2026(投稿 ICASSP 2027 中). ✓ [arXiv 註]
- Deshmukh, S., et al. PAM: Prompting Audio-Language Models for Audio Quality Assessment. Interspeech 2024. arXiv:2402.00282. ✓ [S2]
- Zhang, H., et al. From Aesthetics to Human Preferences: Comparative Perspectives of Evaluating Text-to-Music Systems. MLSP 2025. arXiv:2504.21815. ✓ [S2]

---

## 9. 查證紀錄與限制

### 9.1 核對方式(2026-12-15)

**書目:**
- arXiv 的編號、標題、作者、首版日期與 comment,用 arXiv API 批次查詢,共 174 筆,全部存在。
- DOI 用 Crossref 查,Zenodo 預印本用 DataCite 查。
- ICML 2026 的 Bai et al. 以 PMLR 頁面確認;JMLR 與 NeurIPS 2001 以官方頁面確認;Kakade & Langford 2002 以書目頁確認。
- venue 優先採 arXiv comment / journal_ref,其次採 Semantic Scholar 的出版紀錄。兩者都沒有的,只引 arXiv 版本。

**檢索:**
- 2026-12-15 新增的查詢:Adam loss spike 與 preconditioner;MQAScore;lookahead reward guidance;MusicGen 的 RLHF 與 DPO;Lagrange 乘子過衝與 Adam 二階動差的交互作用。
- 其餘內容層級的檢索在 2026-12-13 至 12-14 完成,只用論文標題與技術名詞作查詢。

### 9.2 本次未找到的項目

以下都只代表在檢索範圍內沒有找到,不是確定不存在:
- 專門對 MusicGen 做 RLHF 的論文;
- MuQ-MuLan 與人類偏好的一致性研究;
- 音樂 RM 對自然淡出的系統性懲罰的報告;
- 擴散 / flow RL 中,對輸出時間位置的 reference 偏離做峰值敏感聚合的 trust region;
- 「Lagrangian 過衝 → primal Adam 二階動差灌大 → 凍結」的分析。

一份先前紀錄中引用的 RAM / RVM 方法,在獨立檢索中找不到論文頁,所以本文不引用。

### 9.3 限制

1. **書目核對 ≠ 內容核對。** 標 (部) 的敘述來自先前的部分全文閱讀,本次沒有逐式重讀;標 (摘) 的只讀到摘要。正式投稿前,最接近的七篇(MORPH、Rubric-T2M、When-FG、LoCA、SpatialFlow-GRPO、SCANNER、TwDPO)必須讀全文並核對式號。
2. **很多文獻尚未經同儕審查。** 大量 2026 年的工作是預印本。MORPH 是單一作者的 Zenodo 預印本,沒有程式碼,本文無法查證其實驗細節。
3. **Semantic Scholar 的 venue 紀錄可能有誤。** 標 [S2] 的 venue 沒有逐一以會議論文集確認。
4. **檢索範圍有限。** 沒有系統性檢索中文文獻、2026 年 12 月中以後的預印本、各會議 workshop,以及未論文化的開源實作。RLinf 是偶然在程式碼層級找到的,類似的實作可能還有。
5. **本專案的數字以其他章節為準。** 本文引用的數字(PQ −0.27、9.7 倍、78%、5.4 SD、+0.52、15 → 138、83%)取自本里程碑報告的其他章節。單一 seed 的結果已在 §7.2 註明。


---

<!-- Part VI · Reproducibility · REPRODUCIBILITY.md -->

# Reproducibility 與技術附錄

> 這份文件說明公開 repo 裡有什麼、對應哪些方法，以及重現需要什麼。所有路徑都相對於 repo 根目錄(`Guanymsl/DeepMIR_Final`,branch `claude/local-research-20261213`)。標「私有」的東西不在公開 repo:可能含叢集路徑、音檔、權重或 prompt 清單。

## 1. Repository 結構

| 路徑 | 內容 |
|---|---|
| `temporal_nft/` | Temporal DiffusionNFT 程式。`tnft/credit.py` 是時間 credit,`tnft/objective.py` 是 NFT 損失,`tnft/ddpo.py` 是 DDPO,`tnft/reward.py` 與 `reward_noise.py` 是 RM 介面與 reward 擾動,`tnft/generator.py` 是 ACE-Step 介面,`tnft/runtime.py`;另有 `configs/`(pilot、standard_nft、rubric_r1/r2)、`scripts/`、`tests/`,以及說明來源的 `PROVENANCE.md` |
| `scripts/` | 早期 DDPO / temporal DDPO 訓練(`ddpo_train.py`、`ddpo_temporal_train.py`)、credit assignment、評估生成(`gen_eval.py`)、KL 統計 |
| `rm/` | RM 特徵與 Audiobox / CLAP / MERT 特徵擷取 |
| `notes/` | 方法說明(`temporal_nft.md`、`paper_methods.md`、`time_series_reward.md`)、12/11 與 12/12 研究報告(md + pdf)、早期 local credit 報告 |
| `research/local_2026-12-13/` | Claude 12/12–12/13 夜間研究與 Phase II / III:合成實驗、驗證、交接給 Codex |
| `research/local_2026-12-14/` | 12/14–12/15 的大部分工作，包括評估協定、Phase IV、RM robustness(factorial、T3、時間信任域、DDPO s46 預先登記、benchmark 分析)、real gradient D1、fairness panel,以及 controller 維護摘要 |
| `research/local_2026-12-15/` | 12/15 報告(meeting brief、15:00 報告 PDF 與 tex、圖)、資源分配 |
| `research/milestone/` | 本累積報告(README、EXECUTIVE_SUMMARY、RESEARCH_TIMELINE、METHODS、BENCHMARK、NEGATIVE_RESULTS、REPRODUCIBILITY、RESEARCH_MILESTONE、PDF、evidence/) |

每個 `research/local_*` 資料夾都有 `FILE_INDEX.md`(每個檔案的 sha256)和 `LOCAL_ONLY.json`(刻意不公開的檔名清單)。

## 2. 方法 → 實作檔案

| 方法 | 主要實作 | 設定 / 預先登記 |
|---|---|---|
| A1 DDPO | `temporal_nft/tnft/ddpo.py`;早期版本 `scripts/ddpo_train.py` | 公平調參:`research/local_2026-12-14/fairness_panel/`;seed 46:`research/local_2026-12-14/rm_robustness/ddpo_s46/DDPO_S46_PREREG.md` |
| A2 Temporal DDPO | `scripts/ddpo_temporal_train.py` | 見 METHODS.md |
| A3 NFT / A6 temporal NFT | `temporal_nft/tnft/objective.py`、`tnft/credit.py` | `temporal_nft/configs/*.json` |
| R0-body | 在 credit 之前改寫 reward(launcher 包裝，不改訓練檔) | `rm_robustness/FACTORIAL_PREREG.md`;分析程式 `rm_robustness/factorial_analysis/` |
| DMA6 / PDA6(T3) | 降 lr / dual reference 約束(launcher 包裝) | `rm_robustness/update_scale/T3_PREREG.md`、`t3_analysis.py` |
| PD3A6 / M23A6 | 時間信任域包裝(只改懲罰，不改訓練檔)。launcher 程式含叢集路徑，私有 | `rm_robustness/ttr/TTR_PAIR_PREREG.md`、`TTR_M2_METHOD.md`、`ADAM_CONSTRAINT_DYNAMICS.md` |

## 3. 固定的協定
- **生成器:**ACE-Step 1.5 SFT。sampler、步數、CFG 全程固定;只訓練 LoRA。
- **RM:**凍結的逐秒 RM,權重 sha256 `cd81ecea…ecb2a2`(見 `temporal_nft/README.md`)。訓練與評估都不改 RM。
- **評估 prompt:**24 個 development prompt。每臂每 prompt 一首 30 秒音樂;同一家族內用相同生成種子，以 (prompt, generation seed) 配對。
- **保留集:**final 保留集(frozen_candidate_list)從未讀取或使用。
- **硬體(依面板而異，細節見 BENCHMARK.md §1 與 §8):**
  - seed 46 家族全部在 RTX 5070 Ti。
  - seed 42 的 A0 / A3 / A6 量測面板在 RTX 5070 Ti 生成;seed 42 的 DDPO 公平調參面板與 seed 43 / 44 的長訓練面板在 RTX 5090。
  - 同一個 checkpoint 換卡重新生成，逐首 PQ 的標準差約 0.11(最大 0.47),MuQ 有 −0.009 的小偏移。所以只在同卡、同家族的面板內做配對比較。
  - 評估在叢集 CPU 與筆電 RTX 4050。

## 4. 評估器版本

| 指標 | 模型 / 設定 |
|---|---|
| Audiobox Aesthetics PQ / CE / CU / PC | 固定版本的 audiobox-aesthetics,整首(逐窗平均);分窗分析另用 10 秒與 5 秒窗 |
| MuQ-MuLan 文字相似度 | `OpenMuQ/MuQ-MuLan-large`,整首 embedding 對 caption |
| CLAP(sidecar) | `laion/clap-htsat-unfused` revision 8fa0f1c,[10 s, 20 s),float 波形，caption 截 77 token |
| CLAP_center10s_music(叢集) | `laion_clap` HTSAT-base `music_audioset_epoch_15_esc_90.14.pt`,fadtk 前處理(int16 再量化),[10 s, 20 s) |
| FAD / FD | VGGish、MERT(第 12 層，每 10 frame 取 1)、CLAP(fadtk);reference 是 MusicCaps 統計 |
| 多樣性 | 跨 prompt MuQ embedding 的平均兩兩 cosine 距離 |
| 取消淡出 | 最後 1 秒相對主體 $>-10$ dB 的比例 |
| MQAScore | HW3 協定(Qwen3-4B 抽標籤 + Music Flamingo 問答);GPU 評估 job 打包中(Pending) |

## 5. 統計方法
- **主要:**配對 prompt bootstrap,$B=10000$,95% percentile 區間;每個對比用自己的 RNG,種子由 sha256(對比名稱)決定。
- **多樣性:**bootstrap(排除同一 prompt 的配對)加 label-swap 置換檢定。
- **多重比較:**每個家族把「方法 − A0」的檢定一起做 Holm 校正(sign-flip 置換 20000 次)。
- **跨 seed:**DerSimonian–Laird random effects;另在 A12 用純 Python 獨立重算(`rm_robustness/benchmark/meta_pure.py`)。
- **預先登記:**所有預先登記文件都在 `rm_robustness/*PREREG*.md`、`update_scale/T3_PREREG.md`、`ttr/TTR_PAIR_PREREG.md`、`ddpo_s46/DDPO_S46_PREREG.md`。事後的補充分析一律在文件中標註，並附程式雜湊。

## 6. 重現步驟(摘要)
1. **CPU 測試:**`temporal_nft/` 有 27 項 CPU 測試;其中 2 項要先設好 `GCCA_ROOT`。
2. **重算統計:**用 `research/milestone/evidence/` 的匿名 CSV / JSON 可以重算所有統計，不需要 GPU。`benchmark/*.py` 與 `factorial_analysis/*.py` 是對應的分析程式。
3. **重新訓練:**需要私有的 GCCA 生成 / RM 程式與權重、ACE-Step 權重，以及 Slurm 叢集。controller 只有摘要公開(`research/local_2026-12-14/CONTROLLER_MAINTENANCE_2026-12-14.md`),因為程式含主機資訊。

## 7. 狀態清單(2026-12-15 下午)

| 狀態 | 項目 |
|---|---|
| 完成 | 量測(固定狀態偏離)、factorial seed 46(四格)、T3 seed 46、跨 seed 統合、Holm、分窗 / 細窗 Audiobox、試聽包、資源盤點 |
| 執行中 | TTR 配對 PD3A6 / M23A6(約 15:45 結束);A12 的 robust reward estimator、credit 與 Adam 模擬;實驗室 CPU 的 CLAP 2×2 與結尾時頻分析 |
| 已部署、等待 GPU | DDPO seed 46(TTR 結束後自動開始，約 19:30 完成) |
| 準備中 | MQAScore GPU 評估(需獨立審查) |
| 等待 RTX 5090 | factorial seed 42(正式驗收需要);T3 seed 42 依研究優先序讓位 |
| 失敗 / 保留紀錄 | 4 個 controller job(REVIEW);PDA6 匹配失敗;12/14 晚 GPU 閒置約 10 小時 |

## 8. 已知限制與工程問題
- 每個設定只有一個訓練 seed(A6 − A3 例外：有 4 個 seed)。
- 每格 24 個 prompt。
- 不同 seed 家族用不同卡型。
- RM 是被最佳化的 reward,不是獨立證據;人工盲聽尚未收資料。
- KL-PaSST 因缺少合法 reference 而暫停。
- 兩個 factorial job 間的再生成不是逐位元相同(Audiobox 最大差 $1.1\times10^{-3}$)。
