# LIT_MATH_FOUNDATIONS:信用分配與穩健最佳化的數學基礎

審查日期:2026-12-14。範圍:K1、K1-c、K2、M1、R1/P1、real-gradient finding、Phase IV 問題 1–6。
總結論先講:**沒有任何一篇論文與我們的理論結果「完全相同」;但 K1、K2、M1 的證明骨架,以及「穩健改善條件」(第 5 點),都是教科書級已知結構,不應主張為數學新穎。R1/P1 的 κ 在標準 inverse-moment 公式下對不上,需要理論組核對定義(見 §3)。**

## 閱讀深度聲明(重要)
- **取得全文文字並讀了相關定理/附錄**:Dr. GRPO(COLM 2025 版 PDF,§3.1、App. A)、Hindsight Credit Assignment(Thm 1–7、Prop 1)、RUDDER(Thm 1–3、App. Prop A1–A5)、PCGrad(Def 1–5、Thm 1–2)、Skalse et al.(Def 1–2、Thm 1–3、Cor 1–3)。
- **只讀到部分全文**:Counterfactual Credit Assignment(ar5iv 前 100k/150k 字元,讀到 Thm 1、Thm 2);Why GRPO Needs Normalization(arXiv HTML 前 100k/174k 字元,讀到 Thm 3.1–3.5;未讀其附錄)。
- **只讀到摘要或抓取工具的摘述**:EBPO、Your Group-Relative Advantage Is Biased、Group-Standard-Deviation Identity、Advantage Scale Calibration Imbalance、It Takes Two、Shrinkage Baselines、REINFORCE++、其餘所有 MTL/可靠度/影響函數論文。這些的「數學關係」判定把握度較低,已在表中標明。
- **憑記憶引用、本次未重新查證的經典來源**(標為 [記憶]):Williams 1992、Sutton et al. 2000、Peters & Schaal 2008、Baxter & Bartlett 2001、Weaver & Tao 2001、Ng–Harada–Russell 1999、Wolpert & Tumer、Student 1908、Thompson 1935、James–Stein 1961、Kakade 2001、Amari 1998、Kool et al. 2019(只確認過 workshop 頁面存在)。書目細節需在投稿前補查。
- 網路搜尋結果中出現的 arXiv 編號為 2601–2609 者(2026 年論文),我只抓過摘要頁;日期以 arXiv 頁面顯示為準。

---

## 一、最接近我們的 5 篇(依對「理論主張新穎性」的威脅排序)

1. **Mesnard et al., Counterfactual Credit Assignment in Model-Free RL**(arXiv 2011.09464):CCA-PG(Thm 2, Eq. 4)正是「用與動作條件獨立的 hindsight 資訊做 baseline 仍無偏」的一般定理。我們 A6 的「第二維(跨 sample)平均」只要保證 baseline 與自身動作獨立(leave-one-out),就是它的實例。
2. **Harutyunyan et al., Hindsight Credit Assignment**(arXiv 1912.02503):Thm 1/3 把 Q 與 policy gradient 寫成以 hindsight 比 h_k(a|x,X_k)/π(a|x) 加權的逐步獎勵,是「局部 vs 跨時間 credit 分解」(K1)的一般框架。
3. **Liu et al., Understanding R1-Zero-Like Training (Dr. GRPO)**(arXiv 2503.20783,COLM 2025):已指出 group std 造成 question-level difficulty bias,並寫出 G/(G−1) 與 RLOO 的縮放關係(App. A)。但**未**推 κ=(G−1)/(G−2)、未談 t 分布。
4. **Ge et al., Why GRPO Needs Normalization: A Local-Curvature Perspective**(arXiv 2601.23135):把 std 除法詮釋為 per-prompt 自適應步長(Eq. 4–5, Thm 3.1–3.5),是「有效學習率」論點的現成理論;其假設用精確變異數,**不處理有限 G 的 E[1/σ̂]**。
5. **Yu et al., PCGrad**(arXiv 2001.06782)+ **Jacot et al., NTK**(arXiv 1806.07572):梯度夾角/衝突的定義與單步下降比較定理(PCGrad Thm 2)是 K2 與 Phase IV Q1 的標準工具箱。

## 二、我們的哪些主張已被做過(或本質上是已知)

| 主張 | 判定 | 最近既有結果 |
|---|---|---|
| K1(期望梯度 = (1−λ)μ₀+λD) | **已知定理的簡單推論** | 期望的線性性 + score-function 恆等式 E[∇log p]=0 + causality 截斷(Williams 1992 [記憶];Sutton et al. 2000 [記憶];Baxter & Bartlett 2001 [記憶])。結構上與 factorized baseline(Wu et al. 2018, ICLR)同型 |
| 「σ-normalised advantage 範數固定」(附帶事實) | **已知(教科書)** | internally studentized residual 的分布與界(Thompson 1935 [記憶]);我用 MC 驗證 G=4 時 Σa²=G−1 恆成立、|a|≤(G−1)/√G=1.5 |
| 用「同一秒的組內平均」當 per-second baseline | **已知** | RLOO / leave-one-out baseline(Kool et al. 2019 [僅確認頁面存在];Ahmadian et al. 2024, arXiv 2402.14740);含自身的平均有 (G−1)/G 縮放(Dr. GRPO App. A 的 G/(G−1) 同源) |
| reward 在時間上重新分配而總和保持 | **已知** | RUDDER return-equivalence(Thm 1、Prop A3–A4);Ng et al. 1999 potential shaping [記憶] |
| 梯度夾角/內積/衝突 → 干擾 | **已知** | PCGrad Def 1–5、Thm 2;Bengio et al. 2020(interference = 梯度內積);Fort et al. 2019(stiffness) |
| 有界偏差下的下降/改善條件 | **已知**(第 5 點) | inexact oracle:Devolder–Glineur–Nesterov 2014;Carter 1991 [記憶];Kakade & Langford 2002;TRPO |

## 三、本次搜尋中未找到等價工作的主張
(只表示「在 §六 所列查詢中未找到」,不代表無人做過)

- K1-c 的**具體形式**(兩環境同聯合 reward 分布但 D=μ₀ 與 D=0)。原理上屬於「導數不由分布值決定」,但沒找到有人針對 per-second 局部 credit 這樣陳述。
- R1/P1 的 **κ=(G−1)/(G−2)** 與「local credit 為 Student-t(3)」:無人推導(見 §3 第 3 點的重要警告)。
- 把 two-way ANOVA 交互作用項當作 temporal credit,並證明對 clip 優勢保持 + 逐秒無偏(A6)。找到的最近者是 RLOO/CCA 型 baseline,與 ANOVA 交互項的對應關係**未見文獻**。
- 「reward 空間的投影與 KᵀK 何時交換」作為一個命名性質:未找到;但它是純線性代數(見 Q1)。
- 「更細的 credit 會加速對有偏 RM 的利用」(Q2)的定理:未找到;只有實證(Gao)與一般性不可能結果(Skalse)。
- 噪聲時間 τ 與音樂時間 k 的雙時間 credit(Q5):不在本代理範圍,未在本領域找到。

---

## 三(續)、五個指定問題的回答

### 1. K1 與 reward-to-go / causality / per-decision 結構的關係

**既有結構**:對 score-function 估計式 ĝ = Σ_k Σ_j r_k s_j(s_j 為第 j 段對 log-likelihood 的貢獻),causality 截斷利用 E[r_k s_j]=0 對 j>k 成立(未來動作不影響過去 reward)而丟掉這些項,得到 reward-to-go(Williams 1992 [記憶];Sutton et al. 2000 policy gradient theorem [記憶];Peters & Schaal 2008 [記憶];Baxter–Bartlett GPOMDP [記憶])。HCA 的 Thm 3(Eq. 7–8)把同一結構寫成 Σ_k ∇log π(A_k|X_k)·A_z(X_k,A_k),並以 hindsight 比做通用的逐步加權。
**K1 的差別**:我們的「時間」是**音樂時間**,模型是非自迴歸的 flow matching,沒有 causal 順序,因此 E[r_k s_j] 對 j≠k 一般**不為零**。D(只留對角)不是無偏截斷,而是一個**有偏、低方差的 locality 近似**;K1 只是 (1−λ)μ₀+λD 的線性內插,期望的線性性即得。
**判定**:已知定理的簡單推論(線性性 + score function 恆等式)。「λ 只在 reward–gradient 耦合局部時才是純步長縮放,否則也旋轉方向」:屬於**新的設定、標準技術**(μ₀ 與 D 平行與否的線性代數陳述)。未見文獻針對「無因果順序的 locality 截斷」寫出此式。
**可借用的最近定理**:Wu et al. 2018(factorized baseline,條件獨立結構下對 action 維度分組的無偏性);Tucker et al. 2018(arXiv 1802.10031)警告這類 baseline 的**變異數增益常被高估**,可用於提醒我們不要把 A6 的優勢歸因於變異數下降而未驗證。

### 2. K1-c(reward 統計量不能識別最佳 λ)與已知不可識別性

- RUDDER **Thm 1**:任何 return-equivalent 的 reward 重新分配保持最佳策略。這說明「reward 的時間分配」在**最佳策略層級**是不可識別/不重要的,但我們的問題是**有限步一階更新**的 λ,不是最佳策略,所以 Thm 1 不直接涵蓋(也不矛盾)。
- Skalse et al. **Thm 1 / Cor 1**:在含開集的策略集上,兩個 reward 若 unhackable 且非平凡就等價。這是對「proxy 與 true reward 的關係」的不可識別性結果,屬 reward 層級,不是 credit 層級。
- Pignatelli et al. 2023 survey(arXiv 2312.01072)明說「credit 的數學本質定義不良」,但它是綜述,未給出定理。
- **原理層級**:K1-c 等價於「策略梯度取決於 p_θ 對 θ 的導數,而導數不由 θ 處的分布值決定」。這是 Pearl 階梯上的「介入 vs 觀察」差別(Mesnard 的 CCA 動機即此),是已知原則。
**判定**:原則已知;K1-c 的具體反例形式在本次搜尋中未找到等價陳述,但其證明很可能是一個簡單構造。**建議論文用「簡單反例/命題」而不是「定理」措辭**。

### 3. Dr. GRPO 等是否已證 group std 造成偏差/有效學習率;κ 與 t 分布

已確認(Dr. GRPO §3.1 與 App. A,我讀了原文):
- 它指出「question-level difficulty bias」:低 std 的題(獎勵幾乎全 0 或全 1)權重被放大;並說批次層級的 advantage normalization 是常見做法,而 question-level normalization 造成逐題權重不同。
- App. A:Ã=R−mean(R) 與 RLOO advantage 差 **G/(G−1)** 倍,「可併入 learning rate」。這是**有限 G 的縮放因子**,但**不是**我們的 κ=(G−1)/(G−2),也沒有 Student-t。
- 它**沒有**分析 G 如何影響 std 項或有效學習率,App. C 消融也未改變 G。

其餘:
- Ge et al. 2601.23135(Eq. 4–5,Thm 3.1–3.5):std 除法 = per-prompt 自適應步長 ∇J_i/√V[π_θ(i)];用**精確**變異數 π*(1−π*),明確**不處理** E[1/σ̂]、Bessel、t 分布(§4 只提及 G=8 的實務估計未形式化;我只讀了前 100k 字元)。
- Yang et al. 2601.08521:group-relative advantage 在非退化組內**條件有偏**(摘要層級);提出 HA-DW;與 REINFORCE++(2501.03262,批次層級 normalization 的偏差論點,摘要層級)同方向。
- Bay & Yearick 2607.00152:二元獎勵下 σ=√(k(G−k))/G 決定更新量(摘要層級);**僅適用二元獎勵**。
- Ding 2609.19164:std 分母可無界放大小差距(僅定性,摘要層級)。
- EBPO 2602.05165:對 **group mean** 做 empirical-Bayes 收縮(Eq. 2–3;MSE=(1−S)σ²/G,Thm 3.3),Zeng et al. 2511.03710 的 shrinkage baseline「motivated by Stein's paradox」:這是我們 pooled/收縮思路的**最近先例**(收縮的對象是 baseline 均值,而非 std,但思路同源)。
- 我兩次針對「t-statistic / Bessel / Student-t advantage」的搜尋**都未找到**把 GRPO advantage 視為 t 統計量的論文。

**重要警告(我用 MC 驗證,G=4,高斯,N=2×10⁶)**:
- 經典結果:G 個樣本、ddof=1 的 std s,ν=G−1。E[σ²/s²]=ν/(ν−2)(G=4 時 3;MC 2.97);E[σ/s]=√(ν/2)Γ((ν−1)/2)/Γ(ν/2)(G=4 時 1.383;MC 1.383)。ddof=0 時 E[σ/s₀]=1.597、E[σ²/s₀²]=3.96。
- **κ=(G−1)/(G−2)=1.5(G=4)不等於上述任何一個標準 inverse-moment。** 池化版 ν/(ν−1)≈1+1/ν,而標準二階為 ν/(ν−2)≈1+2/ν,一階 ≈1+3/(4ν)。除非 κ 另有定義(例如特定比值或條件期望),否則 κ 可能是錯的。**請理論組在稿件中寫出 κ 的精確定義並以 MC 驗證**。(巧合:G=4 時 (G−1)/√G 也等於 1.5,正是 internal studentized |a| 的上界,別混淆。)
- 「local credit 是 Student-t(ν=3)」只在**分子與 std 獨立**時成立:ℓ/s 的 ℓ 是 sample 內殘差,s 是 R_g 的組 std,在高斯 iid 下兩者獨立,t(3) 成立(MC:E[t²]=2.98,四階矩發散,極重尾)。但**a_g=(R_g−R̄)/s 本身不是 t**:它是 internally studentized,Σa²=G−1 恆成立、|a|≤(G−1)/√G(Thompson 1935 [記憶])。所以「clip 項有界、local 項重尾」的**不對稱**是真實且有意思的,但它是 Student(1908)[記憶] 與 Thompson 的經典事實,不是新定理。
**判定**:有限 G 的 std 偏差/難度偏差/有效學習率 → 已知(Dr. GRPO、Ge et al.)。κ 與 t(3) 的具體推導 → 本次搜尋未找到,但屬「新設定、標準技術」,且 κ 需先核對。

### 4. 「reward 空間正交 ≠ 參數梯度空間正交」是否已有一般定理

- 一般結構是**鏈鎖律**:Δg = K Δw,K=∂(per-second log-lik)/∂θ 的 Jacobian 轉置。兩個 credit 向量在 reward 空間正交(Δw₁ᵀΔw₂=0)對應參數梯度內積 Δw₁ᵀ(KᵀK)Δw₂,**除非 KᵀK ∝ I 或兩者落在其同一不變子空間,否則不為零**。這是純線性代數(Gram 矩陣 / Gauss–Newton)。
- **NTK**(Jacot et al. 2018):函數空間的核 Θ=JJᵀ 控制訓練動力學;「輸出空間正交不代表梯度正交」是 NTK 觀點的直接內涵。
- 多任務文獻:PCGrad(Def 1:梯度夾角 φ_ij;Def 2:magnitude similarity;Thm 2:單步下降比較需 cos φ 與曲率條件);Gradient Vaccine(arXiv 2010.05874,梯度相似度);Bengio et al. 2020(interference=梯度內積);Fort et al. 2019(stiffness = 一個樣本的梯度步對另一樣本 loss 的影響);Liu et al. 2020 的 interference 度量。Morello et al.(NeurIPS 2024 M3L workshop,只見摘要)把任務親和度度量連到 NTK。
- 我**未找到**一個叫做「reward-space orthogonality 不蘊含 parameter-space orthogonality」並給出 projection commute 條件的**命名定理**;但它是 NTK/Gram 的直接推論(commute 條件:PKᵀK=KᵀKP,即投影的值域在 KᵀK 下不變)。
**判定**:已知定理的簡單推論。**實證**部分(0.50→0.57 vs 0.17→0.28、放大 +0.19 對 placebo 相同)是描述性測量,本次未見同類 LoRA 梯度空間的報告;但那是實驗發現,不是定理。

### 5. 有界 RM 偏差下的穩健改善條件是否已有現成定理

**有,而且是教科書結構**:
- **Inexact gradient oracle 的下降引理**:若 L-smooth 目標 J 與梯度估計 g 滿足 ‖g−∇J‖≤δ,則步長 η 下 J(θ+ηg) ≥ J(θ)+η⟨∇J,g⟩−(L/2)η²‖g‖²,而 ⟨∇J,g⟩ ≥ ‖g‖²−δ‖g‖;故只要 ‖g‖>δ(或相對誤差 δ<‖g‖)就有改善。見 Devolder–Glineur–Nesterov 2014(Math. Programming 146:37–75,已確認書目)、Carter 1991 [記憶]、Polyak/Bertsekas 的 inexact gradient 條件 [記憶]。這與 PCGrad Thm 2 的證明骨架相同(用 L-smooth 做一階展開並比較)。
- **RL 版本**:Kakade & Langford 2002(CPI,ICML,已確認書目);Schulman et al. TRPO(arXiv 1502.05477 [記憶,未在本次抓取]);Pirotta et al. 2013 Thm 3.3(policy gradient 的改善保證,由搜尋摘要轉述);Papini et al. 2019(arXiv 1905.03231,monotonic improvement 的 step/batch size schedule,高機率);Achiam et al. 2017 CPO(arXiv 1705.10528,在「有界模型誤差/成本」下的單調改善界);On-Policy Model Errors in RL(arXiv 2110.07985,真實改善 ≥ 模型改善 − 兩個模型誤差項,摘要層級)。
- **有界偏差、悲觀化**:SPIBB(Laroche et al. 2019,arXiv 1712.06924,在不確定處回退基準策略,有安全保證);reward uncertainty/ensemble:Coste et al. 2024(ICLR,arXiv 2310.02743)、Eisenstein et al. 2024(COLM,arXiv 2312.09244:ensembles 不消除,因錯誤模式共有)。
- **機率尾端風險**:Kwa et al. 2024(arXiv 2407.14503, NeurIPS 2024):KL 正則化在**重尾** reward 誤差下無法防止 Goodhart;輕尾下才能。這直接限制「有界偏差」假設的適用範圍:**有界偏差定理不涵蓋重尾偏差**。
- **Robust MDP/DRO**:Wang & Zou 2022(ICML,arXiv 2205.07344):robust policy gradient,但針對**轉移核不確定集**,不是 reward 偏差;對 reward 偏差只需把 robust 集換成 reward 球,minimax 結構相同。
**判定**:對 M1(minimax-robust λ 隨偏差界非遞增)與 P1 型保證:**「已知定理的簡單推論 / 新設定、證明技術標準」**。具體的 λ-單調性(comparative statics)我沒找到現成陳述,但 Topkis 型單調比較靜態或對 δ 求導即可證,屬標準。

---

## 四、逐結果判定表

| 結果 | 類別 | 最近既有定理與出處 | 備註 |
|---|---|---|---|
| **K1** | 已知定理的簡單推論 | 線性性 + causality 截斷:Williams 1992 [記憶]、Sutton 2000 [記憶];HCA Thm 3 (Eq. 7–8) | 非因果音樂時間下的「locality 近似」為新設定;無偏條件不同 |
| **K1(旋轉方向部分)** | 新設定、標準技術 | μ₀ 與 D 的夾角:PCGrad Def 1 的內積/夾角 | 純線性代數 |
| **K1-c** | 新設定、證明技術標準(原則已知) | RUDDER Thm 1;Skalse Thm 1/Cor 1;Pignatelli 2023 | 建議稱「命題/反例」 |
| **K2** | 新設定、證明技術標準 | 二次模型下單參數最佳混合係數 = 單步精確線搜尋;MGDA 兩任務閉式解(Sener–Koltun 2018 §3.2,arXiv 1810.04650,我未重讀式號);Greensmith 2004 的最佳 control-variate 係數 c*=Cov/Var(JMLR 5:1471–1530,書目已確認) | a,b,c,d,e 在 brief 中未定義,本判定把握度中低 |
| **K2「ae−bd>0 才是上升解」** | 已知(二次函數二階條件) | 一維二次最佳化 | |
| **K2「proxy 上估 λ* 偏大」** | 新設定 | 與 Gao et al. 2022(arXiv 2210.10760)的過度最佳化實證同方向 | 無對應定理 |
| **M1** | 新設定、標準技術 | 對有界擾動集的 minimax(robust optimization / DRO);單調比較靜態(Topkis [記憶]) | 本次搜尋未找到同式 |
| **R1/P1(κ)** | 在本次搜尋中未找到;κ 數值待核對 | Student 1908 [記憶];ν/(ν−2) 與 Γ 比值為經典 inverse-moment | **警告:見 §3.3,標準值不是 1.5** |
| **R1/P1(pooled std 降 κ)** | 已有理論 | pooled variance estimator(兩樣本 t 檢定 [記憶]);REINFORCE++ 批次 normalization(2501.03262);Dr. GRPO §3.1 的「batch-level 是常見做法」 | 偏差來源與 REINFORCE++ 的 bias 論點不同(它是 baseline 與 std 相依;我們是有限 ν 的重尾) |
| **Real-gradient finding** | 描述性實證 | 無理論對應 | 不應列為定理 |
| **Q1** reward 空間 vs 參數空間平衡 | 已知定理的簡單推論 | NTK(Jacot 2018)、PCGrad Def 1–2 | commute 條件為線性代數 |
| **Q2** 更細 credit 加速利用 | 本次搜尋未找到 | Gao 2022(實證);Skalse Thm 1(一般不可能) | 可嘗試形式化,但需自行建立模型 |
| **Q3** 隨機 normalization × 局部 credit × 共享參數 | 本次搜尋未找到 | Ge et al. 2601.23135(正交假設下的收斂,Assumption 3)為最近;正交假設正好是我們要打破的 | |
| **Q4** 不可識別 | 同 K1-c | | |
| **Q5** 雙時間 | 不在本領域搜尋範圍內 | | 請由其他代理負責 |
| **Q6** 穩健 credit 估計與保證 | 已知(第 5 點) | Devolder 2014;CPI;SPIBB;Prasad 2018(median-of-means 型 robust gradient,arXiv 1802.06485,摘要層級) | 「估計式本身」(例如 box 投影 + 尾端縮放)的組合為新,但保證骨架是標準 |

---

## 五、逐篇表格(9 項核對的精簡版)

狀態與書目為本次在 arXiv 頁面確認者;「全文」欄表示我實際讀到的深度。

| 論文 | arXiv / 版本、日期 | 狀態 | 全文 | 關鍵式 | 與我們的關係 | 程式碼 |
|---|---|---|---|---|---|---|
| Liu et al., Understanding R1-Zero-Like Training | 2503.20783,v1 2025-03-26,v2 2025-10-06 | COLM 2025(PDF 頁首) | 讀 §3.1、App. A | GRPO 目標含 1/|o_i| 與 /std(R)(§3.1);Dr. GRPO 去除兩者(§3.2、App. A);Ã vs RLOO 差 G/(G−1) | 相近但有重要差異:指出 std 偏差,無有限 G 分布分析 | github.com/sail-sg/understand-r1-zero(PDF 連結,未驗證內容) |
| Hu et al., REINFORCE++ | 2501.03262,v1 2025-01-04,v9 2025-11-10 | preprint | 摘要 | 批次層級 advantage normalization | 已有理論(偏差論點)、尚未應用到時間 credit | 未查 |
| Ge et al., Why GRPO Needs Normalization | 2601.23135,v1 2026-01-30,v2 2026-10-01 | 搜尋結果顯示 NeurIPS 2025 頁面(未核實) | 前 100k/174k 字元 | Eq. 4–5;Lemma 3.1;Thm 3.1–3.5 | 相近:有效步長論點,精確 σ、正交表示假設 | 未找到 |
| Yang et al., Your Group-Relative Advantage Is Biased | 2601.08521,v1 2026-01-13,v3 2026-10-30 | preprint | 摘要 | 非退化組內條件偏差 | 已有理論,尚未應用 | 未查 |
| Han et al., EBPO | 2602.05165,v1 2026-02-05 | preprint(Meta AI) | 抓取摘述 | Eq. 2–4;Thm 3.2–3.3 | 收縮先例 | 未查 |
| Zeng et al., Shrinkage Baselines for RLVR | 2511.03710,v1 2025-11-05,v2 2026-02-18 | preprint | 摘要 | 收縮 baseline | 收縮先例 | 未查 |
| Bay & Yearick, Group-SD Identity | 2607.00152,v1 2026-06-30 | preprint | 摘要 | σ=√(k(G−k))/G(二元獎勵) | 不涵蓋連續 RM | 有 companion repo(搜尋結果稱),未驗證 |
| Ding, Advantage Scale Calibration Imbalance | 2609.19164,v1 2026-08-27 | preprint | 摘要 | 定性 | 弱相關 | 未查 |
| Wu et al., It Takes Two | 2510.00977,v1 2025-10-01,v3 2026-05-14 | preprint | 摘要 | 對比目標、control variate | 弱相關 | 未查 |
| Arjona-Medina et al., RUDDER | 1806.07857,v1 2018-06-20,v3 2019-09-10 | arXiv(頁面未列 venue) | 讀 Thm 1–3 與 App. | Thm 1 return-equivalent 保最佳策略;Thm 2 (Eq. 1) 最優重分配條件;Thm 3 | 已有理論、未應用到本設定 | 未查 |
| Mesnard et al., Counterfactual Credit Assignment | 2011.09464,v1 2020-11-18,v2 2021-12-14 | preprint | 部分 | Thm 1 FC-PG Eq. 3;Thm 2 CCA-PG Eq. 4(條件:Φ_t ⟂ A_t | X_t;變異數不增) | 已有理論、尚未應用 | 未查 |
| Harutyunyan et al., Hindsight Credit Assignment | 1912.02503,v1 2019-12-05 | NeurIPS 2019(arXiv 註記) | 讀 Thm 1–7、Prop 1 | Q(x,a)=r+E[Σγ^k h_k(a|x,X_k)/π(a|x) R_k](Thm 1);A=E[(1−π/h_z)Z](Eq. 6);Thm 3 Eq. 7–8 | 已有理論 | 未查 |
| Foerster et al., COMA | 1705.08926,v1 2017-05-24 | 頁面未列 venue(AAAI 2018 [記憶]) | 僅頁面 | counterfactual baseline | 已有理論 | 未查 |
| Schulman et al., GAE | 1506.02438,v1 2015-06-08,v6 2018-10-20 | ICLR 2016(DBLP 連結) | 僅頁面 | λ-return 型偏差-變異折衷 | 概念相近(λ 為偏差-變異旋鈕;注意與我們的 λ 同名不同義) | 未查 |
| Greensmith et al., Variance Reduction Techniques | JMLR 5:1471–1530 (2004);NeurIPS 2001 版 | 已發表 | 僅摘要 | 最佳 baseline;control variate 視角 | 已有理論 | — |
| Wu et al., Action-Dependent Factorized Baselines | 1803.07246,2018-03-20 | ICLR 2018 oral | 摘要 | 因子化 baseline 無偏 | 結構同型 | 未查 |
| Tucker et al., Mirage of Action-Dependent Baselines | 1802.10031,v1 2018-02-27,v3 2018-11-19 | ICML 2018 final(頁面註) | 摘要 | 變異數分解 | 警示 | 未查 |
| Ahmadian et al., Back to Basics (RLOO) | 2402.14740,v1 2024-02-22 | preprint | 摘要 | leave-one-out baseline | 已有理論 | 未查 |
| Yu et al., PCGrad | 2001.06782,v1 2020-01-19,v4 2020-12-22 | NeurIPS 2020 | 讀 Def 1–5、Thm 1–2 | Thm 2:單步下降比較,條件 (a)–(c) | 已有理論 | 未查 |
| Liu et al., CAGrad | 2110.14048,v1 2021-10-26,v2 2024-02-21 | NeurIPS 2021 | 摘要 | 衝突避免 | 已有理論 | 未查 |
| Sener & Koltun, MTL as MOO (MGDA) | 1810.04650,v1 2018-10-10 | NeurIPS 2018 | 摘要 | MGDA 與兩任務閉式解 | 已有理論 | 未查 |
| Navon et al., Nash-MTL | 2202.01017,v1 2022-02-02,v2 2022-07-08 | ICML 2022 | 摘要 | bargaining | 已有理論 | 未查 |
| Wang et al., Gradient Vaccine | 2010.05874,2020-10-12 | 頁面未列 venue(ICLR 2021 [記憶]) | 摘要 | 梯度相似度 | 已有理論 | 未查 |
| Achiam et al., CPO | 1705.10528,2017-05-30 | ICML 2017 | 摘要 | 單調改善界 | 已有理論 | 未查 |
| Papini et al., Smoothing Policies and Safe PG | 1905.03231,v1 2019-05-08,v2 2022-06-17 | 頁面未列(Machine Learning 2022,Springer 連結) | 摘要 | meta-parameter schedules | 已有理論 | 未查 |
| Laroche et al., SPIBB | 1712.06924,v1 2017-12-19,v5 2019-06-07 | ICML 2019 oral | 摘要 | 回退基準 | 已有理論 | 未查 |
| Wang & Zou, Robust PG | 2205.07344,2022-05-15 | ICML 2022 | 摘要 | robust PG(轉移不確定) | 已有理論、對象不同 | 未查 |
| Prasad et al., Robust Estimation via Robust Gradient Est. | 1802.06485,v1 2018-02-19 | preprint | 摘要 | 穩健梯度估計(Huber ε-污染、重尾) | 已有理論 | 未查 |
| Gao et al., Scaling Laws for RM Overoptimization | 2210.10760,2022-10-19 | preprint | 摘要 | 過度最佳化函數形 [記憶] | 實證支持 | 未查 |
| Skalse et al., Defining and Characterizing Reward Hacking | 2209.13085,v1 2022-09-27,v2 2025-03-05 | preprint(NeurIPS 2022 [記憶]) | 讀 Def 1–2、Thm 1–3、Cor 1–3 | Thm 1/Cor 1:開集策略上 unhackable 即等價 | 已有理論 | 未查 |
| Pan et al., Effects of Reward Misspecification | 2201.03544,v1 2022-01-10,v2 2022-02-14 | ICLR 2022 | 摘要 | 實證 | 背景 | 未查 |
| Manheim & Garrabrant, Goodhart variants | 1803.04585,v1 2018-03-13,v4 2019-02-24 | preprint | 摘要 | 四類 Goodhart | 分類背景 | — |
| Coste et al., RM Ensembles | 2310.02743,v1 2023-10-04,v2 2024-03-10 | ICLR 2024 | 摘要 | ensemble 悲觀化 | 已有理論/實證 | 未查 |
| Eisenstein et al., Helping or Herding? | 2312.09244,v1 2023-12-14,v3 2024-08-16 | COLM 2024 | 摘要 | ensemble 不消除 hacking | 背景 | 未查 |
| Kwa et al., Catastrophic Goodhart | 2407.14503,v1 2024-07-19,v2 2024-11-08 | NeurIPS 2024 | 摘要 | 重尾 vs 輕尾誤差 | 限制「有界偏差」假設 | 未查 |
| Koh & Liang, Influence Functions | 1703.04730,v1 2017-03-14,v3 2020-12-29 | ICML 2017 | 摘要 | 影響函數 | 背景 | 未查 |
| Pruthi et al., TracIn | 2002.08484,2020-02-19 | NeurIPS 2020 | 摘要 | 沿訓練軌跡累積梯度內積 | 背景 | 未查 |
| Jacot et al., NTK | 1806.07572,v1 2018-06-20,v4 2020-02-10 | NeurIPS 2018 | 摘要 | Θ=JJᵀ | 支持 Q1 | — |
| Fort et al., Stiffness | 1901.09491,v1 2019-01-28,v3 2020-03-13 | 頁面稱「Submitted for review」 | 摘要 | 梯度步對另一樣本 loss 的影響 | 支持 Q1 | 未查 |
| Bengio et al., Interference & Generalization in TD | 2003.06350,2020-03-13 | submitted ICML 2020 | 摘要 | interference = 梯度內積 | 支持 Q1 | 未查 |
| Liu et al., Practical Measure of Interference for RL | 2007.03807,2020-07-07 | preprint | 摘要 | 干擾度量 | 支持 Q1 | 未查 |
| Kunstner et al., Limitations of Empirical Fisher | 1905.12558,2019-05-29(v3 2020-06-08) | preprint | 摘要 | 經驗 Fisher ≠ Fisher | Adam/自然梯度背景 | 未查 |
| Balles & Hennig, Dissecting Adam | 1705.07774,v1 2017-05-22,v4 2020-12-13 | ICML 2018 | 摘要 | Adam = 符號 × 變異數調整 | 背景 | 未查 |
| Pignatelli et al., Survey of Temporal Credit Assignment | 2312.01072,v1 2023-12-02,v2 2024-07-04 | preprint | 摘要 | 統一形式化 | 背景 | — |
| Devolder, Glineur, Nesterov | Math. Programming 146:37–75 (2014),DOI 10.1007/s10107-013-0677-5 | 已發表 | 僅摘要 | inexact first-order oracle | 第 5 點的現成工具 | — |
| Kakade & Langford, CPI | ICML 2002,pp. 267–274 | 已發表 | 僅書目頁 | 保守策略迭代 | 第 5 點 | — |

### Shapley/token-level credit(LLM)
OSPO(arXiv 2601.08403,segment-level Owen–Shapley + potential-based shaping)、SCAR(arXiv 2505.20417,Shapley credit for RLHF,adaptive 分段)、SSVPO(ICLR 2026,step-level)、ShapE-GRPO。僅讀到搜尋摘要。與我們的關係:它們分配**序列級 advantage**到子單位,方向與 A6 相近;**其分配是和保持(efficiency 公理)**,等價於我們「ℓ 對時間和為 0」的同類約束。Shapley 的對稱性/效率性公理與 ANOVA 交互項的對應關係,本次**未見文獻**(但可能存在,本次未查 functional-ANOVA–Shapley 文獻)。

---

## 六、搜尋查詢與日期(2026-12-14)

WebFetch(arXiv abs/html/pdf):2503.20783、2602.05165、2601.23135、2601.08521、2607.00152、2609.19164、2510.00977、2511.03710、1806.07857、2011.09464(ar5iv)、1912.02503、1705.08926、1506.02438、2501.03262、2001.06782、2110.14048、2202.01017、1810.04650、1705.10528、2210.10760、2209.13085、2201.03544、1703.04730、2002.08484、2310.02743、1803.04585、2205.07344、1712.06924、1802.06485、1905.12558、2007.03807、2312.01072、1803.07246、2010.05874、2407.14503、2312.09244、1806.07572、1901.09491、1802.10031、1705.07774、2003.06350、2402.14740、1905.03231;另抓 Devolder 與 Kakade–Langford 書目頁(經 WebSearch)。

WebSearch:
1. GRPO standard deviation normalization small group size bias analysis advantage estimator Student-t
2. GRPO binary rewards group standard deviation sqrt(k(G-k))/G update size per-prompt weighting Dr. GRPO DAPO analysis
3. t-statistic advantage normalization GRPO sample standard deviation heavy tails small group Bessel correction
4. Greensmith Bartlett Baxter variance reduction techniques for gradient estimates in reinforcement learning JMLR 2004 optimal baseline
5. Kool "Buy 4 REINFORCE Samples, Get a Baseline for Free" leave-one-out baseline
6. multi-task learning gradient interference neural tangent kernel Gram matrix per-task gradients inner product kernel alignment theory
7. token-level Shapley value credit assignment LLM reinforcement learning policy optimization
8. policy gradient improvement guarantee under bounded reward model error robust surrogate reward misspecification epsilon conservative improvement theorem
9. Devolder Glineur Nesterov first-order methods of smooth convex optimization with inexact oracle Mathematical Programming 2014
10. Kakade Langford Approximately Optimal Approximate RL / Kakade A Natural Policy Gradient(後者未得結果)

本機驗算:Python MC(G=4,高斯,N=2×10⁶)驗證 E[σ/s]、E[σ²/s²]、Σa²=G−1、|a|≤(G−1)/√G、外部 studentized E[t²]≈3 且四階矩發散。腳本在 session scratchpad,不屬於專案檔。

### 本次**未查**的項目(明確缺口)
- DRO 專著(Duchi & Namkoong;Ben-Tal)、robust MDP(Iyengar 2005;Nilim & El Ghaoui 2005)、natural gradient 原文(Amari 1998;Kakade 2001)、TRPO 原文、Wolpert & Tumer 的 difference rewards 原文、Weaver & Tao、Ng 1999、Student/Thompson/James–Stein 原文:皆憑記憶,未取得本次網路來源。
- functional ANOVA / Hoeffding–Sobol 分解與 Shapley 的對應文獻:未查。
- Lugosi–Mendelson 的 median-of-means 理論:未查,只查了 Prasad 2018。
- 無任何論文的公開程式碼被實際打開檢查(含 Dr. GRPO 的 loss 實作);本次主題為理論,未做原始碼層級驗證。
