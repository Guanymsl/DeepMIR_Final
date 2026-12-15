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
