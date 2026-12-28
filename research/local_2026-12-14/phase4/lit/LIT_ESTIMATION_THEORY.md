# LIT_ESTIMATION_THEORY:統計估計理論在 policy gradient / credit assignment 的既有結果

審查日期:2026-12-14。範圍:10 個具體問題(U-statistic UMVU、RLOO、Rao-Blackwell、optimal baseline、moment restriction 效率界、CRLB、bias-aware minimax、shrinkage、GRPO std 正規化、Le Cam)。
**閱讀深度標記**:【全文】= 下載 PDF 並讀到相關章節與式號;【部分】= 只讀到該段/摘要頁;【摘要】= 只讀摘要或搜尋摘要,結論把握度低;【記憶】= 經典文獻,本次未取得全文,引用處的定理號未核對。
規則提醒:下列「未找到」一律是「在本次列出的搜尋中未找到等價工作」,不是「沒有人做過」。

---

## 0. 檔頭摘要

### 最接近我們(估計理論面)的 5 篇
1. **Han & Hu, "Baselines and Score Centering in Policy Gradient Estimation", arXiv 2610.22263 (2026-10-15)**【全文 §2–3】。把 policy gradient 寫成 Cov(R, s) 的估計問題;Prop 5/8/9/10/11:RLOO = 樣本共變異數 ^μ1、Dr. GRPO = ((G−1)/G)·^μ1,已知均值估計量 vs 樣本均值估計量的精確變異數(式 19、20)、最佳 baseline 式(21)。與我們「ĝ 是共變異數估計、(G−1)/G 縮放」的框架幾乎同形,但只有單一 scalar reward,沒有逐秒 reward 向量與時間局部性。
2. **Zhou et al., "Demystifying Group Relative Policy Optimization: Its Policy Gradient is a U-Statistic", arXiv 2603.01162 (v3 2026-03-22)**【部分:Lemma 1、Thm 2、Cor 4/5 全讀】。明確證明 GRPO 梯度是二階 U-statistic(Lemma 1,核 h = ½[∇logπ(i) − ∇logπ(j)](Z(i) − Z(j))),用 Hoeffding 分解給 MSE(Thm 2)、oracle property(Cor 4)、在「baseline 僅依 x」類中漸近最優(Cor 5)。**這是 U-statistic 主張的直接先行文獻**。沒有 UMVU / completeness 論證,沒有 T 維 reward。
3. **Greensmith, Bartlett & Baxter, JMLR 5:1471–1530 (2004)**【全文 Thm 11–16】。最佳常數 baseline 與超額變異數的加權平方距離(Thm 11、Cor 12);observation-dependent 最佳 baseline(Thm 13)與 Thm 16。
4. **Bay & Yearick, "GRPO, Dr. GRPO, and DAPO Are Three Operations on One Number", arXiv 2607.00152 (2026-06-30)**【部分:Prop 1、Thm 1、§5 difficulty bias】。Prop 1:group-mean centering = (G−1)/G × RLOO(逐式驗證);除以 σ 等於把 prompt 權重改成 1/σ,GRPO 隱含 arcsine 目標(引 Thrampoulidis et al.)。可靠度:兩位作者背景/審稿狀態不明的 preprint,引用時以 Dr. GRPO 與 Thrampoulidis 為主。
5. **Liu et al., "Understanding R1-Zero-Like Training", arXiv 2503.20783 (v2 2025-10-06)**【部分:§3.1、App. A】。std 正規化造成 question-level difficulty bias,Dr. GRPO 直接移除。

### 我們哪些主張已被做過
- 「RLOO baseline 的梯度估計量 = 樣本共變異數 Cov(R,s) 的不偏估計;group-mean baseline = (G−1)/G 倍」:**已證明**(Han & Hu Prop 10;Zhou Lemma 1 與 fn 2;Bay & Yearick Prop 1;Kool et al. 2019/Ahmadian et al. 2024 給出估計量本身)。
- 「GRPO/RLOO 梯度是二階 U-statistic,可用 Hoeffding 分解求 MSE」:**已證明**(Zhou et al. 2026)。
- 「最佳 baseline 的封閉解與 mean-reward baseline 的超額變異」:**已證明**(Greensmith 2004 Thm 11/Cor 12;Weaver & Tao 2001;Han & Hu 式 21 在 sample-covariance 設定重推)。
- 「已知 E[s]=0 時『已知均值估計量』嚴格優於樣本共變異數(O(1/n) 差距)」:**已證明**(Han & Hu Prop 9)。
- 「std 正規化改變 estimand / 重新加權 prompt」:**已證明/已知**(Liu 2025 §3.1;Thrampoulidis 2025;Bay & Yearick Thm 1)。
- 「Rao-Blackwell / reward-to-go / action-dependent baseline 作為變異數降低」:**已證明**(第 3 節)。
- 「James-Stein 式 baseline / 梯度收縮」:**有人做**,但用法與我們不同(第 8 節)。

### 本次搜尋中未找到等價工作(不等於沒人做過)
- 把「時間局部性」寫成 **moment restriction** E[(r_k − E r_k)·s_m] = 0 (|k−m|>w),並用「對零動差估計量做最佳迴歸(control variate)」得到半參數最有效的 temporal credit 估計量。
- 逐秒 reward 向量 × 逐 frame score 的矩陣型估計量 ĝ = Σ W_km (r_ik − b_k) s_im 的 UMVU / 無 UMVUE 判定(限制族不 complete 的具體證明)。
- 雙向 ANOVA 交互作用(double centering)當作 estimator 的 U-statistic 結構(二階、兩個樣本指標 × 兩個時間指標)。
- 有界偏差 |β|≤ε 下 temporal credit 強度 λ 的 minimax-MSE 封閉解(下面 §7 給的是**我們自己的推導**,形式簡單,文獻中應有同構結果,但沒有找到「用在 RL credit」的版本)。
- (G−1)/(G−2) 的 std 膨脹因子與 Student-t(3 dof):本次只做了一次 std 正規化搜尋,結果沒有出現;**沒有做專門搜尋**,不下結論。
- 在 reward model 偏差局部化時,Le Cam two-point 的不可識別下界(§10 找到的最近者是 Murphy's Laws 2509.05381,但設定不同,且只讀到摘要)。

### 給指揮者的一個重要提醒(影響 K1-c 的措辭)
K1-c 說「沒有 reward statistic 能選 λ」。但在估計量裡我們同時觀測到 **score**,off-diagonal 交叉動差 E[(r_k − b_k)s_m] (|k−m|>w) 是**可估計**的(正是第 5 節的零動差),所以 D 與 μ0 的差在有 score 資料時**部分可識別**(可做 overidentification / J 檢定)。K1-c 必須寫成「僅用 reward 邊際/聯合分布(不含 score)不可識別」,否則會被審稿人以 GMM 過度識別檢定反駁。

---

## 1. 逐項判定總表

| # | 問題 | 判定 | 主要來源 | 引用/新穎性要點 |
|---|---|---|---|---|
| 1 | U-statistic = 唯一對稱不偏 = UMVUE(需 order statistic complete) | 已證明(經典);「用在 RL」= 已知但僅部分應用 | Halmos 1946;Hoeffding 1948;Fraser 1954;L&C §2.4【記憶】;Zhou 2026 只用到 Hoeffding 分解,沒有宣稱 UMVU | 我們的族有 E[s]=0 之類限制 → 不 complete → **U-statistic 不是 UMVUE**,這個「反結果」文獻中有側證(Han & Hu Prop 9)但沒有被明說 |
| 2 | RLOO = Cov(R,score) 的 U-statistic?(G−1)/G? | U-statistic 已證明(Zhou 2026);樣本共變異數等價與 (G−1)/G 已證明(Han & Hu、Bay & Yearick);**UMVU 性未找到** | 同左 | (G−1)/G 不可宣稱為新 |
| 3 | Rao-Blackwellization | 已證明/已知 | Liu 2019;Kool 2020;Tucker 2018;Wu 2018;Grathwohl 2018;Gu 2017 | 「reward-to-go = 條件期望」是教學式說法,正式 RB 論證見 Greensmith Thm 7/13;temporal 版為未找到 |
| 4 | 最佳 baseline / control variate | 已證明 | Greensmith 2004 Thm 11/12/13/16;Weaver & Tao 2001;Liu 2018;Glynn & Szechtman 2002 | 向量型(T 個 reward × M 個 score)的最佳係數矩陣:未找到 |
| 5 | moment restriction 半參數效率界;限制族不 complete → 無 UMVUE | 已證明(經濟計量),**未見於 RL**;無 UMVUE 的判準是教科書 | Hansen 1982;Chamberlain 1987;Newey 1990;Brown & Newey 1998;L&C Thm 1.7 (p.85) | 應用到 temporal locality = 可能新 |
| 6 | policy gradient 的 CRLB / 效率界 | 已證明(off-policy / 離線資料設定) | Kallus & Uehara 2020(ICML, arXiv 2002.04014;DR-PG arXiv 1910.09066) | on-policy、逐秒 reward 的效率界:未找到 |
| 7 | bias-aware minimax | 已證明(一般理論);RL credit 應用未找到 | Donoho 1994;Donoho-Liu-MacGibbon 1990;Armstrong & Kolesár 2018 | 封閉解見 §7 |
| 8 | Shrinkage | 有人做,但用法不同 | Arashi & Amintoosi 2602.01777【摘要】;Yu et al. 2511.22177【摘要】 | 對「λ 作為收縮係數」的解讀:未找到 |
| 9 | std 正規化改變 estimand | 已證明/已知 | Liu 2025;Thrampoulidis 2025;Bay & Yearick 2026 | 式子見 §9 |
| 10 | Le Cam / 不可識別 minimax | Le Cam 是經典;RL 中有 offline RL 用例;reward misspecification 用例僅找到 2509.05381【摘要】 | Le Cam 1973/1986【記憶】;Rashidinejad 2021 (arXiv 2103.12021)【部分】 | 我們的 K1-c 屬於標準 two-point 構造,可引用但勿宣稱新 |

---

## 2. 逐項詳述

### 2.1 U-statistic 與 UMVU(問題 1)
**經典結果**【記憶,定理號未核對】:
- Halmos (1946), "The theory of unbiased estimation", Ann. Math. Statist. 17(1):34–43:一個泛函 θ(F) 在 i.i.d. 樣本下可被不偏估計(estimable,degree m)當且僅當它可寫成 E h(X1..Xm);此時存在唯一的對稱不偏估計量(把 h 對稱化)。
- Hoeffding (1948), "A class of statistics with asymptotically normal distribution", Ann. Math. Statist. 19(3):293–325:定義 U-statistic、給出變異數公式(以 ζ_c 表示)、Hoeffding 分解與漸近常態。Zhou et al. 2026 的 Lemma 1/Thm 2 直接引它(式 (2) 的 Hoeffding decomposition)。
- UMVU 部分:Rao–Blackwell + Lehmann–Scheffé:若家族 𝓕 使「order statistic 是 complete sufficient」,則 U-statistic(對稱、是 order statistic 的函數)是 UMVUE。完全性來自 Fraser (1954, Canad. J. Math.) 與 Bell–Blackwell–Breiman (1960) 對「所有絕對連續分布 / 所有有限矩分布」的結果;L&C §2.4 討論非參數族(搜尋摘要證實該書 §2.4 是 order-statistic 材料,見 2307.06739 的引用)。
- **成立所需的族條件**:𝓕 必須「大到」使 order statistic 完備,例如「所有有密度的分布」或「所有滿足 θ 有限的分布」(Ferguson 筆記:family contains all distributions for which θ(P) finite → order statistics complete sufficient;搜尋摘要,【摘要】)。**任何已知的矩限制、已知邊際、已知均值(如 E[s]=0)、參數化假設都會破壞 completeness**。

**對我們的含義(我們的推導,非文獻)**:
- 在 policy-gradient 設定,s 是 score,E[s]=0 是已知限制;因此「(R,s) 的聯合分布族」不是全體分布族。該限制給出一族零均值不偏估計量 U_c = (1/n)Σ c·s_i(c 為常數向量)。用 L&C Thm 1.7(p.85,【全文確認引用位置來自 arXiv 2307.06739 的引文】:估計量為 UMVUE 的充要條件是與所有不偏零估計量不相關)檢驗:Cov(ĝ, U_c) ≠ 0 一般成立 ⇒ 樣本共變異數/RLOO **不是 UMVUE**。這與 Han & Hu Prop 9(式 19 vs 20:已知均值 + 最佳 baseline 估計量的變異數比樣本共變異數少 μ12²/(nμ02),O(1/n);只用 b=μ_X 時少 (μ11² + μ20μ02)/(n(n−1)),O(n⁻²))一致。
- 進一步,對 estimand E[R·s](π 已知、R 為未知函數):每個常數 baseline b 給一個不偏估計量 ĝ_b,最佳 b*(R) 依未知量而定(Greensmith Thm 11),所以**不存在一致最小變異(UMVU)估計量**,只有「局部最佳」。這是 Bahadur (1957)(L&C 的引用中出現)那類「不 complete 時 UMVUE 常不存在」的標準情況。把它明講在 RL 中:未找到。
- 時間局部性假設(far-pair 交叉動差為 0)再增加一組零均值統計量 Z_{km}=(r_ik−b_k)s_im, |k−m|>w。**在該限制族內也無 UMVUE**,只有「在選定迴歸係數下的 MVU」或漸近半參數有效估計量(§2.5)。

**如何引用**:`Halmos (1946); Hoeffding (1948); Lehmann & Casella (1998), §2.1 Thm 1.7 (p.85) and §2.4`。不要寫「RLOO 是 UMVUE」——這是**錯的**(在 E[s]=0 已知時);可寫「RLOO 是在不使用 E[s]=0 的非參數族內的 U-statistic,該族內它是唯一對稱不偏估計量」。

### 2.2 RLOO / group-mean(問題 2)
- **Kool, van Hoof & Welling, "Buy 4 REINFORCE Samples, Get a Baseline for Free!"**,DeepRLStructPred workshop @ ICLR 2019【摘要/引文;OpenReview 頁面被擋,未讀全文】。估計量:(1/k)Σ_i [R_i − (1/(k−1))Σ_{j≠i}R_j]∇logπ(y_i)。Ahmadian et al. 的引用頁確認了出處與無偏性敘述(「an unbiased estimate of the expected return for the prompt」)。
- **Ahmadian et al., "Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in LLMs", arXiv 2402.14740 (v1 2024-02-22, v2 2024-02-26)**,ACL 2024 main(ACL Anthology 2024.acl-long.662;搜尋結果出現該條目,但我只讀 arXiv HTML 的 §2.3)【部分】。RLOO 式見 §2.3(未編號);**未提 U-statistic、未證 UMVU、未提 (k/(k−1)) 縮放**(只說 1/k 併入 learning rate,Appendix B)。
- **U-statistic 識別**:Zhou et al. 2026 Lemma 1【全文讀】:g_GRPO(x;θ) 可寫成二階 U-statistic(式 (6),前置係數為 (G−1)^{-1} 的組合數正規化,精確係數請對照原文),核 h((Y_i,Z_i),(Y_j,Z_j)) = ½[∇logπ(Y_i|x) − ∇logπ(Y_j|x)](Z_i − Z_j),對 1≤i<j≤G 平均;E[kernel] = ∇J;§3 式 (4) 採 leave-one-out 組均值;**fn 2:與使用完整組均值 baseline 只差學習率因子 G/(G−1)**。Cor 5:在「baseline 僅為 x 的函數」類別內漸近 MSE 最小(需 Assumption 2:‖∇logπ‖² 與 Z 條件不相關)。**沒有** UMVU/completeness 論證。
- **共變異數識別 + (G−1)/G**:Han & Hu【全文讀】式 (9):(1/G)(R_i − b_i) = (1/(G−1))·(R_i − R̄)/… ;Prop 10:(1/G)Σ(X_i−b_i)Y_i = ^μ1(RLOO),(1/G)Σ(X_i−R̄)Y_i = ((G−1)/G)^μ1;Prop 5:^μ1=^μ2=^μ3(只需中心化 X 或 Y 其一,兩者都中心化無額外效果)。Bay & Yearick Prop 1(R_i − R̄ = ((G−1)/G)(R_i − b_i))。因此「group-mean (G−1)/G 縮放」**已知**,不可宣稱新。
- 另一個已知比較:Han & Hu §3.1 的變異數式 (20):Var(^μ1) = (μ22 − μ11²)/n + (μ11² + μ20μ02)/(n(n−1))(sum of coordinates)。

**判定**:RLOO = 二階 U-statistic / 樣本共變異數:**已證明**;RLOO 是 UMVUE:**未找到**(且在 E[s]=0 已知時為假);T×M 矩陣型 U-statistic:**未找到**。
**引用**:`(Kool et al. 2019; Ahmadian et al. 2024; Zhou et al. 2026 Lemma 1; Han & Hu 2026 Prop 10)`。

### 2.3 Rao–Blackwellization(問題 3)
- **Liu, Regier, Tripuraneni, Jordan & McAuliffe, "Rao-Blackwellized Stochastic Gradients for Discrete Distributions", ICML 2019 (PMLR 97:4023–4031), arXiv 1810.04777**【摘要】。對任何離散梯度估計量(含 REINFORCE)對部分支撐求條件期望,不改偏差、不增變異(Rao–Blackwell)。
- **Kool, van Hoof & Welling, "Estimating Gradients for Discrete Random Variables by Sampling without Replacement", ICLR 2020, arXiv 2002.06043**【摘要】。unordered set estimator 是三個估計量的 Rao–Blackwellization,內建 control variate/baseline;與 2019 "Buy 4" 的關係(是否包含 LOO 為特例)我**沒有核對**。
- **Tucker et al., "The Mirage of Action-Dependent Baselines in Reinforcement Learning", ICML 2018 (PMLR 80:5015–5024), arXiv 1802.10031 (v3 為 ICML 版)**【摘要】:實證與理論指出 state-action-dependent baseline 在常見 benchmark 並未優於 state-dependent baseline,先前的增益來自實作細節。**Wu et al., "Variance Reduction for Policy Gradient with Action-Dependent Factorized Baselines", ICLR 2018, arXiv 1803.07246**【摘要】:利用因子化策略,對每個動作維度的 baseline 可依其他維度的動作而定仍不偏。**Grathwohl et al., "Backpropagation through the Void" (RELAX), ICLR 2018, arXiv 1711.00123**【摘要】;**Gu et al., Q-Prop, ICLR 2017**【記憶,未查到頁面】。**Liu et al., "Action-dependent Control Variates for Policy Optimization via Stein's Identity", ICLR 2018, arXiv 1710.11198**【摘要】。
- **causality / reward-to-go**:Greensmith 2004 的 Thm 7(POMDP 變異數界)與 Thm 13/16(observation-dependent baseline)是正式處理;Peters & Schaal、Baxter & Bartlett (GPOMDP 2001) 為出處【記憶】。「reward-to-go 就是條件期望(Rao–Blackwell)」在教學資料常見,但我找到的是 Siboni 2026(arXiv 2604.04686,「causality step」的教學式整理)【摘要】,**搜尋結果沒有使用 Rao-Blackwell 一詞**,不能代為證明。
- 與我們的關係:我們的 temporal 權重 W_km 把「第 k 秒 reward 只與前後局部 frame 的 score 相關」當作假設 → 若是**嚴格因果零**(例如自回歸生成中,未來 reward 與過去動作無關),則是 Rao–Blackwell/causality 的免費午餐,**無偏差**;若只是**近似局部**(我們的 flow-matching 非自回歸,全域共享參數),則是有偏差的 moment restriction。這個區分(causality = 可證零;locality = 假設零)是我們應明講的,**未找到**文獻把 non-autoregressive 的 temporal locality 這樣分類。

### 2.4 Optimal baseline / control variates(問題 4)
- **Greensmith, Bartlett & Baxter (2004)**,JMLR 5:1471–1530【全文讀 PDF;對應 NIPS 2001】。
  - **Thm 11**(Markov chain 版):最佳常數 baseline b* = E[(π'_j/π_j)² J(j)] / E[(π'_j/π_j)²];超額變異 σ²_S(b) − σ²_S(b*) = E[(π'_j/π_j)²]·(b − b*)²(符號由 PDF 抽取,上下標有遺失,**引用時請對照原文**;最小變異的完整式也請對照原文)。
  - **Cor 12**:b = E J(i)(平均 reward)的次優性 = E[(π'/π)²]·(E J − b*)²;當 (π'/π)² 與 J 近似獨立時平均 reward 近似最佳。Han & Hu 在 sample-covariance 設定中重述:最佳 b = E[(X−μ_Y... )‖Y‖²]/E‖Y‖²(式 21),並指出 LLM 中 s² 與長度相關所以 mean baseline 次優。
  - **Thm 13**(POMDP,依觀測 y 的最佳 baseline b*_Y(y) = E[(π'(y)/π(y))² J | y]/E[(π'/π)² | y]),**Thm 16**(超額變異 = 加權距離)。
- **Weaver & Tao, "The Optimal Reward Baseline for Gradient-Based Reinforcement Learning", UAI 2001 (pp. 538–545), arXiv 1301.2315**【摘要】:第一個最佳常數 baseline 結果(Greensmith 後來一般化)。
- **Control variate 理論**:經典於模擬(Hammersley & Handscomb 1964;Lavenberg & Welch 1981;Nelson 1990 "Control variate remedies", Oper. Res. 38(6):974–992【摘要】);Glynn & Szechtman (2002), "Some New Perspectives on the Method of Control Variates", MCQMC 2000, pp. 27–49【摘要】:係數估計下的極限理論;結論之一為若 λ̂_n → λ* 則估計係數無漸近效率損失(Szechtman 2003 WSC 敘述)。Portier & Segers (2019), J. Appl. Probab. 56(4):1168–1186【摘要】:OLS 估計係數、control variate 數目成長的 CLT。
- **Stein CV**:Liu et al. 2018(arXiv 1710.11198,上)。
- 係數估計的有限樣本損失:Nelson 1990 / Lavenberg–Welch 1981 有 (n−2)/(n−q−2) 型因子,**我只從記憶**,未核實。我們的 M 很大(frames)× T=30 時要小心(q 大 ≈ n),這是重要實務警告:G=4 時能估的零動差迴歸係數個數遠小於 q → 必須**固定係數(不估)或強正則**,否則違反漸近效率論證。

**判定**:已證明。**我們可能新的部分**:向量 reward × 向量 score 的**最佳係數矩陣**與「T 個 baseline b_k 的最佳解」在 temporal 結構下的具體形式(未找到)。

### 2.5 Moment restrictions 與半參數效率(問題 5)
標準出處:
- **Hansen (1982)**, "Large Sample Properties of Generalized Method of Moments Estimators", Econometrica 50(4):1029–1054【摘要;Thm 3.2 的編號未核對】:在給定動差函數類中最佳權重矩陣 = 動差協方差矩陣之逆。
- **Chamberlain (1987)**, "Asymptotic efficiency in estimation with conditional moment restrictions", J. Econometrics 34(3):305–334【摘要經二手引用】:證明在條件動差限制下的漸近效率界 I = Γ0'Ω0⁻¹Γ0,且 Hansen 的最佳 GMM 達到它(Hristache & Patilea 等二手敘述)。
- **Newey (1990)**, "Semiparametric efficiency bounds", J. Appl. Econometrics 5(2):99–135【摘要】:效率界的計算方法(切空間投影)。
- **Brown & Newey (1998)**, "Efficient Semiparametric Estimation of Expectations", Econometrica 66(2):453–464【只確認書目與主題】:這是**最貼近我們命題**的經典:在已知 E[g(z)]=0 的限制下有效估計 E[a(z)];我預期其有效估計量是「樣本均值減去在 g 上的迴歸」,但**未讀到全文,不得當作已證實**。
- 一般框架:Bickel, Klaassen, Ritov & Wellner (1993);van der Vaart (1998) Ch. 25;Tsiatis (2006)【記憶】:有效影響函數 = 影響函數 − 其對「零動差(nuisance)切空間」的投影。

**「已知零交叉動差下,最有效估計量 = 原估計量減最佳迴歸(control variate)」的標準出處**:嚴格說是 (i) 蒙地卡羅 control variate 理論(§2.4,有限樣本/漸近都有);(ii) 半參數效率中的「對 nuisance 切空間投影」與 GMM 的 auxiliary-moment 效率結果。**我沒有找到一篇把兩者並列、且附定理號的單一來源**;搜尋「control variates equivalent semiparametric efficiency」只得到 Li (arXiv 2406.06941) 對 control variate 與有效估計量的比較(【摘要】),未能確認等價定理。建議引用組合:`Hammersley & Handscomb (1964)/Glynn & Szechtman (2002) + Hansen (1982) + Chamberlain (1987) + Brown & Newey (1998)`,並**在我們文中自己證明**線性代數版本(它只是 Gaussian/二階矩下的最小二乘投影,可在附錄幾行證完)。

**限制族不 complete ⇒ 一般無 UMVUE**:
- Lehmann & Casella (1998), Ch. 2, **Theorem 1.7 (p.85)**:UMVUE 的充要條件是與所有(有限變異)不偏零估計量不相關(此編號與頁碼由 arXiv 2307.06739 的引用確認;Casella & Berger 的對應編號為 Thm 7.3.20)。
- Bahadur (1957), Sankhyā 18:211–224:不完備下 UMVUE 的存在性與結構【僅從引文確認書目】。
- 可用於我們的敘述:「(R,s) 在 temporal locality 限制下的族,存在非平凡的不偏零估計量 Z_{km},故樣本共變異數型估計量不是 UMVUE;存在(依賴未知協方差的)局部最佳估計量,因此只能談**漸近**或**固定係數的 minimax**最佳性」。

**判定**:經濟計量中**已證明**;在 policy-gradient/credit assignment 中**未找到**。**可能新**:把 temporal locality 寫成 E[(r_k − E r_k)s_m]=0 並顯示 A6(double centering) 是其中一個固定係數選擇——需要自己證明,別宣稱「已知」。

### 2.6 CRLB / 梯度估計的下界(問題 6)
- **Kallus & Uehara, "Statistically Efficient Off-Policy Policy Gradients", ICML 2020 (PMLR 119:5089–5100), arXiv 2002.04014**【摘要】:推導 off-policy policy gradient 估計的漸近 MSE 下界(MDP 與 non-Markov),量級 O(H⁴/n),並給出達到下界的 meta-algorithm;**配套** "From Importance Sampling to Doubly Robust Policy Gradient"(arXiv 1910.09066)稱 DR-PG 在 tree-structured MDP 達到 Cramér–Rao 下界【摘要】。
- Optimal estimation of off-policy PG via double fitted iteration (arXiv 2202.00076)【摘要】:matching information-theoretic CRLB。
- LQR 設定的 two-point 極小化下界(搜尋摘要提到,未讀)。
- **判定**:CRLB/半參數效率界在 **off-policy / 離線資料** 中**已證明**;**on-policy、結果獎勵為 T 維向量、temporal 結構**的效率界:**未找到**。引用 Kallus & Uehara 作為「效率界思路」的先例,避免宣稱「首個 policy gradient 下界」。

### 2.7 有界偏差下的 minimax / bias-aware(問題 7)
文獻:
- **Donoho (1994)**, "Statistical estimation and optimal recovery", Ann. Statist. 22(1):238–270【摘要】:線性泛函的難度由 modulus of continuity 決定;**hardest one-dimensional subproblem**;線性(affine)估計量的 minimax 風險等於最難一維子問題的風險;線性估計量風險與所有估計量 minimax 風險的比 ≤ 1.25 量級。
- **Donoho, Liu & MacGibbon (1990)**, "Minimax risk over hyperrectangles, and implications", Ann. Statist. 18(3):1416–1437【摘要;編號/頁碼我記得是此處但搜尋只確認書目為 Annals of Statistics】:線性/非線性 minimax 風險比 ≤ 1.25。bounded normal mean 的極小化線性規則 δ(y) = τ²/(τ²+σ²)·y(搜尋來源,【摘要】)。
- **Armstrong & Kolesár (2018)**, "Optimal Inference in a Class of Regression Models", Econometrica 86(2):655–683 (arXiv 1511.06028)【摘要】:convex 函數類下,最優 CI 以線性估計量 ± 其「最壞偏差」加寬;minimax 線性估計量由偏差-變異權衡決定。**Armstrong & Kolesár (2020)**, "Simple and Honest Confidence Intervals in Nonparametric Regression", Quant. Econ. 11:1–39 (arXiv 1606.01200)【記憶】。
- Pinsker (1980) 型 minimax 線性估計(橢球)【記憶】。

**封閉解(我們自己的推導,代數可驗證;不是文獻逐字結果)**:
(a) 純有界均值:X = μ + e,e~N(0,σ²),|μ|≤τ。線性估計量 vX 的最壞 MSE = (1−v)²τ² + v²σ²,最小化於 v* = τ²/(τ²+σ²),最壞風險 = τ²σ²/(τ²+σ²)(與 DLM 1990 摘要所給收縮規則一致)。
(b) **對我們有用的形式(兩個估計量的凸組合)**:Y1 為不偏(Var s1²),Y2 = μ + β + 雜訊(Var s2²,Cov(Y1,Y2)=c),|β|≤ε。估計量 Ŷ_λ = Y1 + λ(Y2 − Y1)。最壞 MSE(β 取 ±ε,偏差²項 λ²ε²)為
 MSE(λ) = s1² + 2λ(c − s1²) + λ²(s1² + s2² − 2c) + λ²ε²,
 故 **λ* = (s1² − c) / (Var(Y2−Y1) + ε²)**,最壞 MSE = s1² − (s1² − c)²/(Var(Y2−Y1) + ε²)。向量情形(‖β‖₂≤ε、平方 L2 損失)把 s1²、c、Var 換成 trace,結果同形。立即得到 M1:λ* 對 ε 單調遞減(分母含 ε²)。與 K2 一致:當 ε=0 時回到無偏式 λ* = (s1²−c)/Var(Y2−Y1)(即 Y1、Y2 的最佳線性合成);bias 受限時分母加 ε² 是收縮。
(c) 若再假設 |μ|≤τ(兩個有界量並存),用 vX 的最壞 MSE:設 k=τ−ε,v* = kτ/(k²+σ²)(τ>ε),τ≤ε 時 v*=0。
(d) 注意「X = μ+β+e 只有一個觀測」本身不可識別 μ 與 β 的分開,只在有第二個估計量(如 (b))或 μ 有先驗界(如 (c))時才有非平凡解。

**判定**:一般理論**已證明**;「RL credit 的 λ 在 reward model 偏差 ε 下的 minimax 係數」:**未找到**(Armstrong–Kolesár 的框架可直接套,但我沒有看到 RL 應用)。**可能新**:把 Y2 = D̂(局部估計)、Y1 = μ̂0 並把 ε = ‖D−μ0‖ 的上界(來自 RM 偏差或 locality 違反)具體化。注意 (b) 的結構很簡單,**不要把它說成深刻定理**;價值在於 ε 的來源與估計。

### 2.8 Shrinkage(問題 8)
- James–Stein (1961) / Stein (1956):p≥3 時不偏估計在平方損失下 inadmissible【記憶】。
- **Arashi & Amintoosi, "Stein-Rule Shrinkage for Stochastic Gradient Estimation in High Dimensions", arXiv 2602.01777 (2026-02-02)**【摘要】:把 mini-batch 梯度向前一步 momentum 構成的受限估計量收縮,收縮強度由線上雜訊變異估計;高斯雜訊、p≥3 下宣稱一致優於標準 SGD 且 minimax。注意:搜尋顯示頁首出現 JMLR 2022 字樣,出處不清,**狀態當作 preprint**。
- **Yu et al., "Designing Instance-Level Sampling Schedules via REINFORCE with James-Stein Shrinkage", arXiv 2511.22177 (CVPR 2026)**【摘要】:用 James-Stein 估計量做 reward baseline(per-context 與 cross-context 的收縮);**保持不偏**(baseline 不依賴該樣本,依摘要)。這是 JS 用於 RL baseline 的先例。
- 判定:梯度/baseline 的 JS 收縮**已有人做**;「λ 作為在 (μ̂0, D̂) 之間的收縮係數,並以 bias-aware minimax 選擇」:**未找到**。引用:`Stein (1956); James & Stein (1961); Arashi & Amintoosi (2026); Yu et al. (2026)`;勿以 JS 超越性自居——我們的收縮是**偏差換變異**(λ>0 引入偏差),與 JS 的「對平方損失 dominating」不同層次。

### 2.9 GRPO 的 std 正規化(問題 9)
- **Liu et al., "Understanding R1-Zero-Like Training: A Critical Perspective", arXiv 2503.20783 (v1 2025-03-26, v2 2025-10-06)**【部分:原文 PDF 抽取】。
  - GRPO 目標 §3.1 式 (3):J_GRPO = E[(1/G)Σ_i (1/|o_i|)Σ_t min(r_{i,t}Â_{i,t}, clip(r_{i,t},1−ε,1+ε)Â_{i,t})],Â_{i,t} = (R(q,o_i) − mean(R))/std(R)(式 (3) 之後未編號)。
  - 原文論述(§3.1 第二個 bullet,"Question-level difficulty bias"):除以 std 造成「questions with lower standard deviations (e.g., too easy or too hard) are given higher weights during policy updates」,「question-level normalization results in varying weights in the objective for different questions」(逐字短引)。
  - 結論(Appendix A 最後,式 (6) 之後):both std and |o| should not appear in the RL objective;Dr. GRPO 目標為去掉 1/|o_i| 與 std,Ã_i = R − mean(R)(Appendix A 式 (6) 為 policy gradient 形式,Dr. GRPO 目標本身未另編號)。
- **Thrampoulidis, Mahdavi & Deng, "Advantage Shaping as Surrogate Reward Maximization: Unifying Pass@K Policy Gradients", arXiv 2510.23049 (v1 2025-10-27, v2 2025-11-14), TMLR 2026-03**【摘要】:K=1 時 GRPO(忽略 clipping)等同對代理 reward F(ρ)=2 arcsin√ρ 做 RLOO,即 std 正規化隱含 arcsine 變換。
- **Bay & Yearick, arXiv 2607.00152**【部分】:Thm 1:二元 reward、k 個正確(0<k<G),每 prompt 的 GRPO 更新 g = ‖…‖ = √(k(G−k))/G 型(式中表示在抽取文字中有遺失,請對照原文),即更新長度 = 組 std;Prop 2 / Cor 1:E[g] 在 G→∞ 趨向 √(p(1−p))(arcsine 梯度),Dr. GRPO 趨向 p(1−p)(原始成功率梯度),有限 G 衰減 1−1/(8Gp(1−p))。此為次級/低可信來源,僅作交叉佐證。
- 另:Yang et al., "Your Group-Relative Advantage Is Biased", arXiv 2601.08521 (v3 2026-10-30)【摘要】:對二元 reward,mean-centered 優勢在困難 prompt 上低估、容易 prompt 上高估(條件偏差),與 std 正規化是不同的主題。
- 對應我們:std 正規化 = 把每個 prompt 的 estimand 乘以 1/σ_group(重新加權 prompts,改變目標函數),**這點已被 Dr. GRPO 說清楚**;我們的 pooled std 與 (G−1)/(G−2) 膨脹因子:本次**未找到**等價文獻(僅做一次 std 正規化搜尋,不下結論)。

### 2.10 Le Cam two-point / 不可識別下界(問題 10)
- Le Cam two-point(Le Cam 1973 "Convergence of estimates under dimensionality restrictions"、Yu 1997 "Assouad, Fano, and Le Cam"【記憶】):兩個無法區分(TV/KL 小)但目標值差距大的環境 ⇒ 任何估計量 minimax 風險 ≥ 差距²×(1−TV)/…。
- **Rashidinejad et al., "Bridging Offline RL and Imitation Learning: A Tale of Pessimism", arXiv 2103.12021 (NeurIPS 2021)**【部分:搜尋摘要描述其下界以 Le Cam 方法構造兩個資料無法區分的 bandit】:RL 中標準用例。
- **"Murphy's Laws of AI Alignment: Why the Gap Always Wins", arXiv 2509.05381 (v3)**【摘要,搜尋摘要稱使用 Le Cam two-point + KL 分解,在 reward bias 局部於困難子集時給 exp(−nακ(ε)) 下界】:**與我們(RM 偏差局部化)設定最近**,但我只看到摘要且該論文的審稿狀態不明,**引用前必須讀全文**。
- Catastrophic Goodhart (arXiv 2407.14503)【摘要】:KL 正則化在重尾誤差下不能防 reward hacking(非 Le Cam 論證)。
- 判定:K1-c(兩環境同樣的 reward 聯合分布但 D=μ0 vs D=0)是**標準的不可識別/two-point 構造**,數學上可由「兩個觀測分布相同」直接得到(TV=0 的退化情形,不需要 Le Cam 不等式的量化部分)。**可引用為經典論證,不宜宣稱方法新**;結合上面的提醒,**需限定「只用 reward、不用 score」**。

---

## 3. 逐篇表格

| 論文 | 年份/版本 | 狀態 | 閱讀深度 | 與我們的關係 | 程式碼 |
|---|---|---|---|---|---|
| Han & Hu, Baselines and Score Centering in PG Estimation, arXiv 2610.22263 | v1 2026-10-15 | preprint | 全文 §2–3 | 相近但有重要差異:同為共變異數估計框架;無 T 維 reward / 無時間局部性 | 未找到 |
| Zhou et al., Demystifying GRPO: Its PG is a U-Statistic, arXiv 2603.01162 | v1 2026-03-01, v3 2026-03-22 | preprint | 部分(Lemma1/Thm2/Cor4–5) | 已有理論、尚未應用到本設定(U-statistic 結構、Hoeffding 分解) | 搜尋未見(PDF 內 github 搜尋無結果) |
| Greensmith et al., JMLR 5:1471–1530 | 2004 | 已發表 | 全文 Thm 11–16 | 已有理論、尚未應用到本設定 | 無 |
| Weaver & Tao, UAI 2001, arXiv 1301.2315 | 2001 | 已發表 | 摘要 | 已有理論 | 無 |
| Kool et al., Buy 4 REINFORCE Samples | 2019 | workshop | 引文 | 完全相同(RLOO 估計量) | 未查 |
| Ahmadian et al., arXiv 2402.14740 | 2024-02 | ACL 2024 | §2.3 | RLOO 於 RLHF | 未查 |
| Liu et al. (Dr. GRPO), arXiv 2503.20783 | v2 2025-10-06 | preprint(正式 venue 未核) | §3.1/App A | std 正規化的重新加權論述 | 未查 |
| Thrampoulidis et al., arXiv 2510.23049 | v2 2025-11 | TMLR 2026-03 | 摘要 | arcsine surrogate | 未查 |
| Bay & Yearick, arXiv 2607.00152 | v1 2026-06-30 | preprint | 部分 | 佐證 | 未查 |
| Yang et al., arXiv 2601.08521 | v3 2026-10-30 | preprint | 摘要 | 無關(條件偏差) | 未查 |
| Liu et al. 2019, arXiv 1810.04777 | 2019 | ICML | 摘要 | RB 一般理論 | 未查 |
| Kool et al. 2020, arXiv 2002.06043 | 2020 | ICLR | 摘要 | RB + 內建 baseline | github 有(搜尋顯示 wouterkool/estimating-gradients-without-replacement) |
| Tucker et al., arXiv 1802.10031 | 2018 | ICML | 摘要 | action-dependent baseline 反例 | 未查 |
| Wu et al., arXiv 1803.07246 | 2018 | ICLR | 摘要 | 因子化 baseline | 未查 |
| Grathwohl et al., arXiv 1711.00123 | 2018 | ICLR | 摘要 | 學習式 control variate | 未查 |
| Liu et al., arXiv 1710.11198 | 2018 | ICLR | 摘要 | Stein CV | 未查 |
| Kallus & Uehara, arXiv 2002.04014 / 1910.09066 | 2020 | ICML | 摘要 | 效率界 | 未查 |
| Arashi & Amintoosi, arXiv 2602.01777 | 2026-02 | preprint(狀態不明) | 摘要 | shrinkage | 未查 |
| Yu et al., arXiv 2511.22177 | 2025-11 / v2 2026-04 | CVPR 2026(頁面標示) | 摘要 | JS baseline | 未查 |
| Donoho 1994; DLM 1990; Armstrong & Kolesár 2018 | 見上 | 已發表 | 摘要/二手 | 已有理論、尚未應用到本設定 | AK 有 R 套件 RDHonest(記憶,未驗) |
| Hansen 1982; Chamberlain 1987; Newey 1990; Brown & Newey 1998 | 見上 | 已發表 | 二手 | 已有理論、尚未應用到本設定 | 無 |
| Halmos 1946; Hoeffding 1948 | 見上 | 已發表 | 二手 | 已有理論 | 無 |
| Murphy's Laws of AI Alignment, arXiv 2509.05381 | v3 | 不明 | 摘要 | 相近但差異大(設定:偏好學習/query 轉錄) | 未查 |

## 4. 建議的引用與主張邊界
1. 寫「RLOO/GRPO 梯度是二階 U-statistic、等於樣本共變異數(G−1)/G 倍」時,引 Zhou 2026 + Han & Hu 2026 + Kool 2019,**不自稱新**。
2. 寫 UMVU 時必須聲明「在 E[s]=0 已知的族內,樣本共變異數不是 UMVUE;不存在 UMVUE(L&C Thm 1.7 + Greensmith Thm 11)」,並自己提供證明。這是**對 Zhou 2026 Cor 5(僅在 baseline-of-x 類內漸近最優)的補充而非矛盾**。
3. 「把 temporal locality 寫成 moment restriction、以最佳迴歸/固定係數 control variate 得半參數有效估計量」:本次搜尋未找到,可作為可能的貢獻,但 §2.5 的標準出處應全數引用,證明自己寫;並先讀 Brown & Newey (1998) 全文確認是否已涵蓋。
4. 有界偏差 λ* = (s1²−c)/(Var(Y2−Y1)+ε²) 太簡單,不要作為主定理;重點放在 ε 的界從何而來(RM 偏差、locality 違反)。
5. K1-c 加上「僅用 reward」限定(見檔頭提醒)。
6. 係數估計損失:G=4 時零動差迴歸係數不可自由估計,否則漸近效率論證不適用(§2.4)。

## 5. 搜尋查詢與日期(皆 2026-12-14 前後;只用論文標題/作者/技術名詞)
- fetch arXiv abs/html:2503.20783、2402.14740(abs+html)、2603.01162(abs)、2610.22263(abs+pdf)、2601.08521、2511.22177;pdf 下載後本機 pdftotext:2610.22263、Greensmith JMLR 2004(Heidelberg 鏡像)、2603.01162、2607.00152、2503.20783、2307.06739(僅查 L&C 引用)
- OpenReview 論壇 r1lgTGL5DE(Kool 2019):被擋(驗證頁),未讀。
- WebSearch:leave-one-out baseline REINFORCE U-statistic unbiased estimator covariance RLOO;Greensmith Bartlett Baxter ... optimal baseline;Liu ... Rao-Blackwellized stochastic gradients discrete distributions;Tucker Mirage of Action-Dependent Baselines;Wu Variance Reduction ... Factorized Baselines;Kool ... Sampling without Replacement unordered set estimator;Liu ... Stein's identity;U-statistic UMVUE completeness order statistic Halmos Hoeffding;Lehmann Casella Theorem 1.7 UMVU;Chamberlain 1987;Newey 1990;Glynn Szechtman control variates;Portier Segers;Brown Newey GMM known moments;Hansen 1982 Theorem 3.2;GRPO U-statistic;CRLB policy gradient;Armstrong Kolesár;Donoho 1994;Marek Ryabinin score centering(查無);Dr. GRPO std normalization reweighting;Kallus Uehara;Weaver Tao;Grathwohl RELAX / Q-Prop(Q-Prop 未查到);Le Cam reward misspecification;bounded normal mean minimax Donoho Liu MacGibbon;James-Stein gradient;reward-to-go Rao-Blackwellization;Brown Newey 1998;control variates semiparametric efficiency;Thrampoulidis advantage shaping。
- **未覆蓋**:Q-Prop 全文、Mirage 的定理、Brown & Newey 1998 全文、Hoeffding/Halmos 全文、Casella–Strawderman 1981 bounded normal mean、pooled-std / Student-t 專查、Marek & Ryabinin 2026(Han & Hu 引用的 score-centering 原文,查無)、無做 Semantic Scholar/Google Scholar 引用鏈追蹤。
