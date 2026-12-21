# MATH_PHASE4:Temporal credit 是梯度估計問題(Claude,2026-12-14)


> **勘誤(2026-12-14,依 Codex 獨立審查 `TemporalDiffusionNFT/docs/PHASE4_INDEPENDENT_REVIEW_2026-12-13.md`,我逐項同意)。**
> 本區塊**優先於**下文與 §7 狀態表中的對應項目。
>
> - **E4(b)「一般無 UMVUE」降為【猜想】。**
>   - 非完備本身推不出「沒有 UMVUE」。
>   - 已證明的只有:不同分布的最小變異 CV 係數 Var(U)⁺Cov(U, ĝ_B) 互不相同,因此**不存在跨分布共用的固定線性係數**。這屬於線性類,而且只有 MC 反例。
>   - 要排除整個模型族的 UMVUE,還需證明任意不偏估計量的最優性條件彼此不相容。
> - **E4(d) cross-fit CV 的不偏性**只在下列條件成立:給定係數後,評估 fold 的帶外矩仍為 0。跨 prompt 或跨訓練階段都不保證這一點。
>   - 另外,band 並非在 MSE 上一致最佳:尺度無關 MSE 中,band2 為 0.904,高於 local 的 0.845。
> - **E8 的單調性判準**有適用條件:分子分母都要取絕對值、訊號非零、兩個倍率在比較區間內都為正。
>   - 反例:ℒ_s = 0.5、ℒ_b = −1 時,λ = 0、0.5、1 的標準化比值為 1、0、2,並不單調。
> - **E9 的閉式解**需要三個前提:誤差零均值、分布對稱、偏差上界有根據。最壞偏差為 (1−v)|S| + vε。
>   - 評估器之間的差值只能當**敏感度參數**,不能當最壞偏差上界。
>   - C2 因此只保留為診斷用途。
> - **G1 / GDC。**
>   - q_ik = ⟨h_ik, u_i⟩ 可以為負,且 Σ_k q_ik = ‖u_i‖²。反例:h = (2, −1) 給出 q = (2, −1)。
>   - 「加權平均」的說法只在 q ≥ 0 時成立。
>   - 正確的約束投影是 ℓ − Mᵀ(MMᵀ)⁺Mℓ,把 q 放在等式約束 M 中,而不是放進度量。Phase III 的 `weighted_projection.py` 不適用。
>   - 逐樣本正交與「從整批全域梯度張成空間投影」是不同的目標。
>   - 預條件會改變正交性:diag(2, 1) 下,(1, 1) 與 (1, −1) 的內積為 1。真實 AdamW 必須用同一個 optimizer state 重算位移。
>   - 晚期 checkpoint(2,560 首後)的重算結果:A6 高於對照只有 2/6 組,成對差中位數 −0.019。**C3 暫緩。**
> - **N2** 的成立條件:固定後驗、**跨樣本固定的共同分母**、自由函數類、無 reference penalty。
>   - 若共享分母隨樣本變化,條件期望會被 1/d 重新加權。反例:等機率的 u = (1, −1)、w = (1, 0.5),無分母時最適值為 0.5,d = (1, 4) 時為 0.8。
>   - 正式 NFT 使用 detached adaptive 分母與 reference penalty,所以 N2 只適用於簡化目標。
> - **W1** 只證明「中心值除以列和」單調不減,**推不出有效帶寬縮小**。
>   - 反例:六點對稱正頻譜,中心占比 0.462 → 0.641,絕對核 RMS 寬度卻 0.929 → 1.123。
>   - 低噪音極限還要求先驗頻譜在 RM 頻譜支撐上為正。
>   - 推論「B(t) 隨噪音下降而變窄」改列【猜想,需實測】。
>   - Codex 用真實 latent 頻譜的估計:t = 0.95 / 0.75 / 0.50 / 0.25 / 0.05 時,90% 質量半徑為 13 / 13 / 13 / 10 / 2 秒(循環平穩模型,非真 RM 影響核)。
> - **C1 的 (2B(t)+1) 分母**會讓梯度尺度隨 t 變化。合成實驗改用跨 bucket 共用的固定分母 `fixD`(`synth/synth_flow.py`),tband 臂改名為 `tbandD5`。
> - **新穎性。** MORPH 的 DataCite 登記已由 Codex 獨立核到:音樂生成、flow time × 段落信用、反事實分支、前序批次尺度。**「首次做音樂雙時間信用」的說法撤下。**

## 標記與範圍

**狀態標記:**
- 【證明】:完整證明,條件已寫出。
- 【假設下】:在明列的模型假設下證明。
- 【一階】:一階近似。
- 【數值】:只有數值支持。
- 【猜想】:尚未證明。
- 【反證】:已被否定。

**重用,不重推。** Phase III 已有以下結果,本文件直接引用其編號:
- K1、K1-c、K2/K2-c、M1、K3/K4(`MATH_PHASE3.md`);
- R1、P1(pooled std);
- N1(NFT 一階梯度是 credit 加權的 flow matching)。

**定義澄清。** 文獻審查代理對 κ 的定義有疑問,這裡寫清楚。
- 本專案的 group std 用 **ddof = 0**(population std)。所以 Σ_i a_i² = G,|a_i| ≤ √(G−1)。
- κ 定義為 local 與整段兩個乘數的比:κ = m_loc / m_glob。
  - m_glob = E[ŝ/σ]·G/(G−1);
  - m_loc = E[σ/ŝ];
  - ŝ² = σ²χ²_ν/n,其中 ν = G − 1、n = G。
- 它**不是** E[σ/ŝ] 本身。G = 4 時 κ = 1.5958 / 1.0638 = 1.5。
- 若改用 ddof = 1,E[σ/ŝ] = 1.383。這與文獻代理的 MC 一致,沒有矛盾。

**符號。** 有兩種不同的矩陣,本文件嚴格區分:
- **K**:credit 到參數梯度的映射,R^{N×T} → R^P。
- **Γ(t)**:reward 到 latent 的後驗影響核,依 diffusion noise level t 而變,也就是使用者說的 K_τ。

---

## §1 估計問題的正式定義

### 資料

每個 rollout i(同一 prompt 取 G 個,一批 B 個 prompt)產生:
- proxy reward 向量 r̃_i ∈ R^T,由 RM 逐秒給分;
- 逐位置的梯度因子 s_{i,m} ∈ R^P,m = 1..T。

s 的具體意義依估計器而定:
- score-function 型估計器:s_{i,m} 是第 m 個位置的 score 分量。
- NFT:在固定 θ 下,loss 對 w 是精確線性的,s_{i,m} := ∂L/∂w_{i,m}。所以梯度 g(c) = g_0 + Σ_{i,m} c_{i,m} s_{i,m}/(2L) 在未截斷區**精確**仿射,不是一階近似。

### Estimand

- Γ_{km} := E[(r_k − E r_k) s_m] ∈ R^P。
- 真品質 q 對應的動差記為 Γ^Q,proxy r̃ 對應的記為 Γ^R。
- 目標是 μ_Q := (1/T) Σ_{k,m} Γ^Q_{km},也就是全曲平均品質的梯度(score 形式)。
- 學習率會吸收尺度,所以**方向**才是重點。凡是只差正尺度的估計量,稱為「方向不偏」。

### 估計量族

ĝ_W = Σ_{k,m} W_{km} C_{km}。
- C_{km} = (1/(G−1)) Σ_i (r̃_ik − r̄_k) s_{i,m} 是組內 U-statistic(見 Lemma E1)。
- 特例:
  - A3:W = J/T(J 為全 1 矩陣);
  - local:W = I;
  - A6(λ):W = (1−λ)J/T + λI(K1 的形式);
  - band(B):W_{km} = 1[|k−m| ≤ B]/T。

### 模型族

| 族 | 限制 |
|---|---|
| 𝒫_full | 只要求二階動差有限 |
| 𝒫_B | Γ_{km} = 0 for \|k−m\| > B(影響帶寬 B) |
| 𝒫_0 | 影響完全對角(B = 0) |
| 𝒫_bias(ε) | r̃_k = q_k + b_k,偏差的梯度動差 Β_{km} = Γ^R − Γ^Q 有界 |

### 命題 E0(可識別性)【證明】

(a) μ_R = (1/T)Σ Γ^R_{km} 是 (r̃, s) 聯合分布的動差,因此由該聯合分布識別。

(b) μ_R(以及最佳 W)**不能**只由 r̃ 的分布識別。這就是 K1-c 的構造。
- 文獻代理指出,這在原則上屬於「導數不由分布值決定」的一般事實。我們稱它為反例 / 命題,不稱定理。

(c) μ_Q 在 𝒫_bias 中不能由 (r̃, s) 的聯合分布識別。見定理 E7。

**含義。** 訓練時其實**有** s(梯度),所以「reward 統計量不能選 λ」並不等於「不可能選 λ」。需要的是 reward 與梯度的交叉動差。

---

## §2 不偏性、UMVUE、BLUE

### Lemma E1(組內 U-statistic)【證明】

- C_{km} 對 Γ_{km} 不偏。
- RLOO baseline 的估計量 (1/G)Σ_i (r̃_ik − r̄_{−i,k}) s_{i,m} 恆等於 C_{km}。
- 組平均 baseline 的版本等於 ((G−1)/G)·C_{km}。

證明:r̃_ik − r̄_{−i,k} = (G/(G−1))(r̃_ik − r̄_k),再用 Σ_i(r̃_ik − r̄_k) = 0。

**已知結果,不是新的。** 這個等式已有文獻證明:
- Han & Hu, arXiv 2610.22263 Prop 10:RLOO 等於樣本共變異數,Dr. GRPO 為其 (G−1)/G 倍;
- Zhou et al., arXiv 2603.01162 Lemma 1:GRPO 梯度是二階 U-statistic。

我們只是把它推廣到逐位置的配對 C_km,這部分屬於直接推廣。

### 命題 E2(非參數族中的 UMVU)【假設下;經典結果的套用】

在 𝒫_full 中,對 (r̃, s) 沒有任何其他限制時,Ĉ_all = (1/T)Σ C_{km} 是 μ_R 的 UMVUE。
- 理由:它是對稱 U-statistic,而非參數族的 order statistic 是 complete sufficient(Halmos 1946;Hoeffding 1948)。
- **限制一:** 真實 score 有已知的零平均 E[s_m] = 0(NFT 在 v_o 為後驗平均時近似成立)。這是一個動差限制,族因此不再「完整」,E2 不適用。
  - Han & Hu 2610.22263 Prop 9 證明:已知均值時,加上最佳 baseline 的估計量嚴格優於樣本共變異數,差距為 O(1/n)。
  - 所以**不能寫「RLOO 是 UMVUE」**;E2 只在忽略這個已知限制時成立。
- **限制二:** 除以 std 後不再是 U-statistic,見 E6。

### 定理 E4(帶寬局部模型:不 complete、一般不存在 UMVUE、局部最佳線性不偏)

**(a)【證明】** 在 𝒫_B 上,ĝ_W 是 μ 的線性不偏估計量,若且唯若帶內 W_{km} = 1/T,帶外 W 任意。

證明:E ĝ_W = Σ_{帶內} W_{km}Γ_{km}。這要對所有帶內 Γ(任意向量)都等於 Σ_{帶內} Γ_{km}/T,所以帶內權重必須都是 1/T。帶外的 Γ 為 0,權重不影響期望。

**(b)【證明】** 帶外的 C_{km} 都是「0 的不偏估計量」,所以 𝒫_B 不是 complete 族。
- 依 Lehmann–Scheffé / Rao 的判準(Lehmann & Casella, *TPE*, Ch. 2),不偏估計量 δ 是 UMVU,若且唯若它對每個 P ∈ 𝒫_B 都與所有 0 的不偏估計量不相關。
- 共享參數(s_m 含共同因子)會讓帶內與帶外的 C 相關,而且相關係數依 P 而變。所以一般**不存在 UMVUE**。在線性類中也不存在一致最佳的 BLUE。
- 反例(MC E2b):共享因子強度 0 與 2 的兩個 P,最佳 control-variate 係數不同。在 P₂ 上用 P₁ 的最佳係數,變異是 4.48;P₂ 自己的最佳是 0.896。

**(c)【證明;線性類】** 在 P₀ 處的局部最佳線性不偏估計量:
- ĝ_B − β(P₀)ᵀU_out,β = Var(U_out)⁻¹ Cov(U_out, ĝ_B)。這就是 GLS / control variate 的解。
- 它的變異 V_B − Cov Var⁻¹ Cov 是「以配對 U-statistic 線性組合的估計量」的效率下界。
- β 用 cross-fitting(另一半資料)估計時,估計量保持不偏,並漸近達到下界。
- 一般非線性估計量的半參數效率界屬於 moment-restriction 理論(Chamberlain 1987;Newey 1990;GMM 的過度識別)。我們只是把它應用到時間局部性,**不是新理論**。
  - 文獻代理在這次搜尋中沒有找到「把 temporal locality 寫成 moment restriction 並做最佳迴歸」的先例,但最接近的 Brown & Newey (1998) 沒讀到全文。
- **G = 4 的實務限制:** 組內樣本太少,零動差的迴歸係數不能在組內自由估計。β 要跨 prompt / 跨 update 估計(cross-fit),或固定係數、加強正則;否則漸近效率的論證不適用。
- **帶寬可以檢定:** 帶外配對的 U-statistic 若顯著不為 0(GMM J 檢定),就否定該帶寬。這讓「局部性假設」本身變得可反證。

**(d)【證明】** 推論:在 𝒫_B(B ≥ 1)中,對 λ ∈ (0, 1],A6(λ) 方向有偏;λ = 0 不偏但沒有效率。band 估計量在這個模型中支配整個 λ 族。

**MC(`results/mc_estimation.json`,SYNTHETIC 線性高斯模型)。** 設定:T = 12、G = 8、真帶寬 2、含共享因子。

| 估計量 | 相對偏差 | 相對變異 | 尺度無關 MSE |
|---|---|---|---|
| A3 | 0.04(MC 噪聲) | 50.2 | 0.980 |
| A6 λ = 0.25 | 0.77 | 53.4 | 0.945 |
| local / A6 λ = 1 | 3.07(含尺度 T) | 88.9 | 0.845 |
| band 1 | 0.24 | 4.12 | 0.878 |
| band 2(正確帶寬) | 0.02 | 9.48 | 0.904 |
| band 4 | 0.03 | 22.3 | 0.957 |
| band 2 + cross-fit CV | 0.004 | **2.91** | **0.745** |
| 效率下界(線性類) | — | **2.85** | — |

各欄定義:
- 相對偏差 = ‖E ĝ − μ‖/‖μ‖;
- 相對變異 = tr Var / ‖μ‖²;
- 尺度無關 MSE = min_c E‖cĝ − μ‖²/‖μ‖²,學習率會吸收尺度。

讀法:
- 偏差與變異的取捨真實存在:帶寬太窄有偏,太寬變異大。
- CV 達到下界。
- 這個模型的逐位置雜訊是獨立的,所以增益偏大。**真實資料的增益未知。**

### 命題 E5(Rao–Blackwell 在這裡能做什麼)【證明 + 誠實的限制】

**一般形式。** 若 s_m 是 𝒢-可測,且 E[r̃_k s_m] = E[E[r̃_k|𝒢] s_m],則把 r̃_k 換成 E[r̃_k|𝒢] 保持不偏,並降低**該配對項**的變異。
- 注意:對總和的變異沒有保證,因為各配對的條件化 σ-field 不同時,共變異會改變。只有用同一個 𝒢 時,RB 才對整個估計量成立。

**可用的實例:**
1. **RM 本身有隨機性時**,例如 crop jitter、dropout ensemble:對 RM 隨機性取平均就是 RB,成本是多次 RM 前向。
2. **NFT 的逐 frame 最佳更新**是 Cov(c_m(x₀), u_m | x_t)(命題 N2)。
   - 對同一個 x_t 做多個 x₀ 後驗重抽樣(從 x_t 分支續抽),就是對 x₀ 的 RB。
   - 這同時估計了 Γ(t)。代價是分支 rollout,適合當診斷,不適合每步做。
3. **因果技巧的類比:** 丟掉期望為 0 的帶外配對,屬於 control variate(係數 1),不是 RB。

**限制。** RM 是確定性的、而且給定 x₀ 時,reward 沒有可以再條件化掉的雜訊。剩下的變異來自 policy 自身的取樣,只能靠分支重抽或 critic(baseline)處理。critic 是 control variate,不是 RB。

### 命題 E6(std 正規化會改變 estimand)【一階;與 Dr. GRPO 的論點一致】

- 除以組內 std ŝ_p 時,E ĝ ≈ Σ_p m(G)·μ_p/σ_p。這等於按 1/σ_p 重新加權 prompt,estimand 改變(Dr. GRPO, arXiv 2503.20783 已指出)。
- 用 pooled std 時是 Σ_p μ_p/σ_pool,即原目標乘上全域尺度。
- local 部分另有隨機分母的膨脹 κ(P1)。

**最佳 pooling 強度**(ŝ²_ρ = (1−ρ)ŝ²_g + ρŝ²_pool):
- **若 estimand 是未重新加權的梯度:** ρ = 1 最佳。此時沒有偏差且變異最小,與 τ 無關。
- **若 estimand 是 per-prompt 標準化的目標:** 以每個 prompt 權重的 log 誤差計,MSE(ρ) ≈ ρ²τ² + (1−ρ)²/(2(G−1)) + ρ²/(2B(G−1))。
  - 解得 ρ* = [1/(2(G−1))] / [τ² + 1/(2(G−1)) + 1/(2B(G−1))]。
  - 這是 limma 式 moderated variance 的形式(Smyth 2004)。
- **MC 檢驗(`results/mc_pooling.json`,20 萬批):這個一階公式在數值上被否證。**
  - τ = 0 時,MC 最佳 ρ = 1,公式給 0.889。原因是 pooled 估計包含當組,兩者相關;log 尺度上的變異也不可相加。
  - τ = 0.5 時,MC 最佳 ρ = 0.21,公式給 0.38–0.48。
  - 只有定性方向正確:ρ* 隨 τ 遞減。
- **可用的結論(數值):** 在真實 τ ≈ 0.06 下,MC 最佳 ρ 為 0.96–0.98。ρ = 1 的 MSE 是 0.0254,最佳 0.0253;只用組內 std(ρ = 0)則是 0.268。
  - 所以即使目標是 per-prompt 標準化的 estimand,完全 pooling 也幾乎最佳。
  - G = 4、B = 8、τ = 0.2 時,MC 最佳 ρ 為 0.79。

**公平比較:** 換分母等於同時改變有效 λ(κ)與有效學習率。Phase III 的對齊協定(λ × 1.44,並檢查 clip 後 RMS)仍然必要。

---

## §3 有偏的 RM:不可能性、偏差放大、minimax 收縮

### 定理 E7(Le Cam 兩點下界)【證明】

構造兩個環境,policy 族相同:
- P₁:真品質 q,RM r̃ = q;
- P₂:真品質 q′ = q − b,RM r̃ = q′ + b = q。

兩者的可觀測量 (r̃, s) 聯合分布完全相同。所以對任何估計量 ĝ(任何 credit、任何樣本數 n):
- max_i E_{P_i}‖ĝ − μ_Q(P_i)‖² ≥ ‖Δ‖²/4;
- Δ = μ_Q(P₁) − μ_Q(P₂) = (1/T)∇_θ E[Σ_k b_k]。

證明:E‖ĝ − μ₁‖² + E‖ĝ − μ₂‖² ≥ ‖μ₁ − μ₂‖²/2(平行四邊形不等式),而兩個期望是在同一分布下取的。

**含義。**
- 不知道 RM 偏差時,**沒有任何** credit assignment 能在最壞情況下避開偏差,增加樣本也沒用。
- 解除方法必須引入 (r̃, s) 以外的資訊:偏差上界、獨立評估器,或 RM 反事實探針。

### 命題 E8(局部 credit 的偏差放大)【證明(對齊情形);MC】

把期望拆成訊號與偏差:
- E ĝ_λ = [(1−λ)μ₀ + λD] + [(1−λ)β₀ + λD_b];
- μ₀、D 由 Γ^Q 給出,β₀、D_b 由 Β 給出(K1 的記號)。

**對齊情形:** 假設 D = ℒ_s μ₀ 且 D_b = ℒ_b β₀(ℒ 是 Phase III 的局部性比)。則偏差/訊號比為:

ρ(λ) = [(1 + λ(ℒ_b − 1)) / (1 + λ(ℒ_s − 1))] · ‖β₀‖/‖μ₀‖。

- dρ/dλ 與 ℒ_b − ℒ_s 同號。
- **局部 credit 增加偏差佔比,若且唯若 RM 偏差在時間上比真品質訊號更局部。**
- λ = 1 時的放大倍數是 ℒ_b/ℒ_s。

**一般情形:** ρ(λ) = ‖(1−λ)β₀ + λD_b‖ / ‖(1−λ)μ₀ + λD‖,沒有單調性保證。

**MC E3:**
- 設定:尾段局部偏差(ℒ_b = 12),訊號帶寬 2 或 5。
- 結果:ρ 隨 λ 單調上升。
  - 訊號帶寬 2:0.136 → 0.401,放大 2.95 倍;理論 ℒ_b/ℒ_s = 12/4.07 = 2.95。
  - 訊號帶寬 5:0.099 → 0.401,放大 4.05 倍;理論 4.05。
- 對照:訊號本身完全局部時(ℒ_s = ℒ_b),ρ 不隨 λ 改變。

**與真實結果的對應(只是一致,不是證明):** A6 在 2560 次更新時:
- RM 增益集中在最後 6 秒(+0.82),前 24 秒退步;
- 獨立評估器不支持品質提升(`PRIOR_INDEX.md` §3/§4)。

這與「ℒ_b > ℒ_s」的預測一致。可反證的預測是:
- RM 與獨立評估器之間的差距,隨 λ 與訓練長度增大;
- 在偏差不局部的 RM 上,這個差距不隨 λ 增大。

### 命題 E9(有界偏差下的 minimax 線性收縮)【證明;經典的 bias-aware minimax 形式】

**單一位置。** 觀測 X = S + β + e,|β| ≤ ε,Var e = σ²/n,估計量為 vX,v ∈ [0, 1]。最壞 MSE:

f(v) = ((1−v)S + vε)² + v²σ²/n。

- 若 ε ≥ S:v* = 0,直接停用該位置的 local credit。
- 否則:v* = min{1, S(S−ε) / ((S−ε)² + σ²/n)}。
- 證明:f′(v) = 2[S(ε−S) + v((ε−S)² + σ²/n)],解 f′ = 0;ε ≥ S 時,f′ 在 [0, 1] 上 ≥ 0。
- MC E4:閉式解與 10⁵ 點格點搜尋完全一致。

**逐位置版本:** local credit 乘上 v_k,由 (S_k, ε_k, σ_k) 決定。
- 尾段 ε 大 → v 小。這為 `local_only` 尾段縮放提供理論依據;M1 是它的 λ 版本。

**成立條件與限制:**
- 需要 ε_k。來源可以是 RM 反事實探針(Phase II),或獨立評估器的逐秒差異。
- 需要 S_k。S 未知時,改對 S ∈ [0, M] 做 minimax(Pinsker 型),或用 cross-fit 估計。
- 文獻代理指出,這屬於標準的 bias-aware minimax 估計(Donoho 1994;Armstrong & Kolesár)。我們的貢獻**只在**套用到時間 credit,以及 ε_k 的來源。

---

## §4 參數幾何:reward 空間平衡 ≠ 梯度空間平衡(矩陣 K)

### 命題 G1(梯度空間洩漏)【證明;在固定 θ 的未截斷區是精確的】

設定:
- 樣本 i 的逐秒梯度因子為 h_{ik};
- 整段梯度方向 u_i = Σ_k h_{ik};
- credit c_{ik} = a_i + λℓ_{ik},Σ_k ℓ_{ik} = 0。

令 loc_i = Σ_k ℓ_{ik} h_{ik}。則 loc_i = δa_i u_i + ρ_i,其中 ρ_i ⊥ u_i,且

  δa_i = Σ_k q_{ik} ℓ_{ik} / Σ_k q_{ik},  q_{ik} := ⟨h_{ik}, u_i⟩。

證明:⟨loc_i, u_i⟩ = Σ_k ℓ_{ik}⟨h_{ik}, u_i⟩;‖u_i‖² = ⟨Σ_k h_{ik}, u_i⟩ = Σ_k q_{ik}。

**結論。**
- 在 u_i 方向上,有效的整段 advantage 是 a_i + λδa_i。
- δa_i 對所有零和 ℓ 都為 0,若且唯若 q_{i·} ∝ 1,也就是每一秒與整段梯度的耦合都相同。理由:δa_i = Σ_k (q_{ik} − q̄_i)ℓ_{ik} / Σq。

**推論:**
1. **完全共享**(h_{ik} ≡ h_i):loc_i = 0,local credit 完全沒有作用。這是 K3 的極端情形。
2. **逐秒梯度互相正交:** q_{ik} = ‖h_{ik}‖²,洩漏是以梯度能量加權的 ℓ 平均。
3. **批次層級:** g_loc 在 span{u_j} 上的投影係數是 (UᵀU)⁻¹Uᵀg_loc。跨樣本的耦合 ⟨h_{ik}, u_j⟩ 也會造成洩漏。
4. **不可由 reward 識別:** δa 由 q(梯度幾何)決定,與 reward 分布無關。

**意義。** reward 空間的雙重置中只保證 Σ_k ℓ = 0。在參數空間,局部項仍會偷偷改變整段 advantage,改變量是 q 加權的局部殘差平均。偏差集中的位置(尾段)會因此滲進整段的推力。

**真實梯度(`results/real_leakage.json`;init checkpoint,6 組 × 4,Codex 封存的梯度,唯讀):**

| 量 | A6 | 排列對照 | 隨機 4 維子空間 |
|---|---|---|---|
| 每樣本 cos²(loc_i, glob_i) 平均 | 0.166 | 0.078 | ~7×10⁻⁷ |
| 中位 \|δa_i\|/\|a_i\| | 0.21 | 0.08 | — |
| 批次 g_loc 在 span{glob_j} 的能量比(中位) | 0.32 | 0.07 | — |

- 批次層級:6 組中有 5 組 A6 > 對照;每樣本層級只有 10/24。所以樣本層級的差異不穩定。
- δa 與尾段平均 local credit 的相關:A6 −0.31,對照 −0.43。
- 只有一個 checkpoint、一個 seed。這是描述性結果,**不是因果證據**。

### 候選估計量 GDC(geometry-corrected double centering)

在保留 reward 空間列和為 0 的前提下,改用 q 加權的行約束。求

  min Σ(ℓ′ − ℓ)²  s.t.  Σ_k q_{ik}ℓ′_{ik} = 0 ∀i,  Σ_i ℓ′_{ik} = 0 ∀k。

- 這與 Phase III 的 `weighted_projection` 是同一個代數問題,只是權重從 frame 質量換成 q。
- **計算 q:** q_{i·} = J_{l_i}(θ)·u_i,即樣本 i 逐秒 loss 沿 u_i 的方向導數。
  - 一次前向模式 JVP,或兩次有限差分前向,就能得到全部 T 個值。
  - 再加上 u_i 本身:每個樣本一次 backward。實務上可以從梯度累積的差分取得。
- **便宜版本:** 用批次整段梯度 ū 代替 u_i,這只移除對批次整段方向的洩漏。
- **誠實的限制:**
  - 移除洩漏是為了可解釋性與穩健性(λ 只在曲內重新分配);**沒有證明它改善真品質**。
  - Σ_k q_{ik} ≈ 0 時病態,要把 q 往均勻收縮。
  - 截斷之後不再精確。

---

## §5 雙重時間:音樂時間 k 與 noise level t(矩陣 Γ(t))

### 命題 N2(逐 frame 權重下的 NFT 最佳解)【假設下的證明;精確數值驗證】

**假設:**
- (A1) v_θ 在每個 x_t 上可自由取值(函數空間)。
- (A2) old policy 是 π_old 下的後驗平均速度:v_o(x_t) = E[u|x_t],其中 u = ε − x₀。
- (A3) 忽略 detached 的 adaptive 分母 d^±,或假設 d⁺ = d⁻。
- (A4) w_m 視為 x₀ 的固定函數,忽略它對組內其他樣本的依賴。

在這些假設下,每個 frame 的最佳解為

  v*_m(x_t) = v_{o,m}(x_t) + (2/β)Cov(w_m(x₀), u_m | x_t) = v_{o,m}(x_t) − (2/(βt))Cov(w_m(x₀), x₀_m | x_t)。

- 證明:loss 對 v_m 是二次式;一階條件,再用 v_o = E[u|x_t]。
- w_m ≡ w 時,回到 DiffusionNFT 的整段結果 α(x_t)(v⁺ − v_old) 形式。
- 精確檢查(`code/check_n2_w1.py`,離散 x₀ 族直接最小化):誤差 4.4×10⁻¹⁶。

**推論 N2-K1。** 取 w_m = 0.5 + c_m/(2L),c_m = (1−λ)(R − b)/σ + λ(r_m − b_m)/σ:

  v*_m − v_{o,m} ∝ −[(1−λ)(1/T)Σ_k Γ_{km}(x_t) + λΓ_{mm}(x_t)],

其中 Γ_{km}(x_t) := Cov(r_k(x₀), x₀_m | x_t)。這是 K1 在 NFT 母體最佳解層級的版本:
- 整段 credit 對應 Γ 的列和(正確的 tilt);
- local 只取對角項;
- 兩者方向一致,若且唯若 Γ(x_t) 的對角與列和成比例。

### 命題 W1(後驗影響核隨 noise 變窄)【證明:平穩高斯、低通先驗、Φ̂ ≥ 0】

**模型:**
- x₀ 是環上的平穩高斯,頻譜 S(ω) ≤ S(0);
- RM 線性:r_k = (φ * x₀)_k,φ 對稱且 Φ(ω) ≥ 0(例如三角窗或高斯窗);
- x_t = (1−t)x₀ + tε,ρ_t = ((1−t)/t)²。

則 Γ(t) 是循環矩陣,頻譜為 Φ(ω)S(ω)/(1 + ρ_t S(ω))。中心佔比

  c(t) = Γ_{mm} / Σ_k Γ_{km} = (1/T)Σ_ω [Φ(ω)/Φ(0)]·R_ρ(ω),
  R_ρ(ω) = S(ω)(1 + ρS(0)) / (S(0)(1 + ρS(ω)))。

- ∂R_ρ/∂ρ = S(ω)(S(0) − S(ω)) / (S(0)(1 + ρS(ω))²) ≥ 0。所以 c(t) 隨 t 下降(noise 變小)而單調不減。
- t → 0 時:c → φ(0)/Σφ。局部性的下限就是 RM 窗本身(5 秒盒窗是 0.2),不是 δ 函數。
- t → 1 時:c 由先驗相關長度決定。
- 數值(5 frame 盒窗,OU 先驗 ξ = 10):t = 0.95 時 c = 0.047、RMS 寬度 11.2;t = 0.05 時 c = 0.200、寬度 1.42。單調性對 ξ = 2、5、10 都成立。
- 盒窗的 Φ 有負旁瓣,不在證明的條件內;只在數值上成立(三組都通過)。

**推論(雙重時間 credit)【假設下】。** 把 E4 的帶寬模型套到每個 noise level:正確帶寬 B(t) 隨 noise 下降而縮小。
- 低 noise 時 B 約為 RM 半窗(2–3 秒),local credit 接近不偏;
- 高 noise 時 B 約為先驗相關長度,這時 local credit 有偏,應該偏向整段。
- 演算法形式:c(i, k, t) = Σ_m W_t(k − m)(r̃_im − b_m),W_t 是 band 或 Γ(t) 的正規化核。
- 這比「a + λ(t)ℓ」更一般。λ(t) 版本是它的二參數近似:低 noise 時 λ 大,高 noise 時 λ 小。

**與 K 的區別。** Γ(t) 是**輸出 / latent 空間**的後驗統計,與參數無關;K 是參數幾何。兩者都會讓 reward 空間的局部性失真,但機制不同,修法也不同:
- 前者改 credit 的時間核;
- 後者改 centering 的權重。

### 可估計性

**Γ(t) 的估計:**
- **低成本:** 從生成 latent 的時間自相關估 S(ω),Φ 取 RM 的窗,直接套 W1 的閉式。成本為 0,但依賴高斯近似。
- **較準:** 在少數 prompt 上,從 x_t 分支做 K 次後驗重抽,直接估 Cov(r_k, x₀_m | x_t)。這是一次性的診斷。

**可反證的預測:**
- 在分支診斷中,c(t) 不隨 noise 下降而上升;
- 或者 λ(t) 遞增排程(低 noise 大)不優於反向排程。

---

## §6 共享參數、時間 covariance、隨機 std、clipping、AdamW 的影響(彙整)

| 因素 | 對估計量的影響 | 狀態 |
|---|---|---|
| 共享參數 | 讓配對 C 互相相關:BLUE 的權重依 P 而變,所以沒有 UMVUE(E4b);造成 G1 洩漏 | 證明 + 真實梯度 |
| reward 的時間 covariance | 改變配對變異,也就改變 GLS 權重;RM 5 秒窗讓相鄰秒的雜訊相關 | 證明(結構) |
| 隨機 std | estimand 改變(E6)、local 的有效 λ 膨脹 κ、t₃ 重尾(R1/P1) | 證明 + MC |
| clipping | c → w 分段仿射;飽和比例 > 0 時,線性不偏性失效;C1/C2 給出 clip 增益係數 | 條件下成立 |
| AdamW | 更新是梯度的非線性函數。估計量變異降低 → 二階動差變小 → 實際步長變大。比較 credit 時必須對齊更新 RMS。「Adam 放大局部偏差」已被反證(A2) | 數值 / 反證 |

---

## §7 結果狀態總表

| 編號 | 內容 | 狀態 | 與文獻的關係(暫定,待 NOVELTY_AUDIT 定稿) |
|---|---|---|---|
| E0 | 可識別性三分 | 證明 | (b) 是一般事實的實例 |
| E1 | RLOO ≡ 組內 U-statistic | 證明 | 已知代數 |
| E2 | 非參數族的 UMVU | 經典結果套用 | Halmos / Hoeffding |
| E4 | 帶寬模型:不 complete、無 UMVUE、局部 BLUE + CV、效率下界 | 證明(線性類)+ MC | moment-restriction 效率理論的應用;時間局部性的表述可能是新的 |
| E5 | RB 的可用範圍 | 證明 + 限制 | 標準 |
| E6 | std 改 estimand;最佳 pooling | 一階 | Dr. GRPO;limma |
| E7 | Le Cam 不可能性 | 證明 | 標準技術、新設定 |
| E8 | 偏差放大 ⇔ ℒ_b > ℒ_s | 證明(對齊)+ MC | 未找到等價(待審) |
| E9 | 逐位置 minimax 收縮 | 證明 | bias-aware minimax 的套用 |
| G1 | 梯度空間洩漏 | 證明 + 真實梯度 | 與 MTL 梯度干擾相關(待審) |
| N2 | 逐 frame NFT 最佳解 | 假設下證明 + 精確檢查 | DiffusionNFT 定理的推廣(待審) |
| W1 | 後驗影響核隨 noise 變窄 | 證明(Φ̂ ≥ 0)+ 數值 | Wiener 濾波的標準計算;套用到雙重時間 credit 可能是新的 |
| E6-ρ* | 最佳 pooling 強度公式 | **一階公式被 MC 否證**;數值結論:真實 τ 下 ρ ≈ 1 幾乎最佳 | limma 型 |

---

## U1(12-14 新增)無一致最佳的二次無偏時間 credit 估計量

**用途**:取代被 Codex 審查撤回的「無 UMVUE」(E4b)。這裡只證明二次型類,全體無偏估計量中的 UMVUE 是否存在,維持開放。

**模型**:
- $Z_i=(r_1,r_2,s_1,s_2)_i\overset{iid}{\sim}\mathcal N(0,\Sigma)$,$T=2$,參數梯度取一維分量。
- 局部性限制($B=0$):$\Sigma_{r_1s_2}=\Sigma_{r_2s_1}=0$。
- 參數空間 $\Theta$ 為滿足此限制的所有正定 $\Sigma$。
- Estimand:$\mu(\Sigma)=\tfrac12(\Sigma_{r_1s_1}+\Sigma_{r_2s_2})$,即 G-1 的 $\tfrac1T\sum_k\Gamma_{kk}$。
- 簡化假設:平均已知為 0,省略 group centering。

**引理 U1a(無偏二次類)。**
- 考慮二次型估計量 $\sum_{i,j}Z_i^\top A_{ij}Z_j$。
- 交叉項($i\ne j$)均值為 0,且與對角項不相關,只會增加變異,因此可限制在 $\delta_A=\frac1n\sum_iZ_i^\top AZ_i$。
- $E\,\delta_A=\mathrm{tr}(A\Sigma)$ 在 $\Theta$ 上恆等於 $\mu$,充要條件是 $A=A_0+c_1E_{r_1s_2}+c_2E_{r_2s_1}$,其中:
  - $A_0=\tfrac12(E_{r_1s_1}+E_{r_2s_2})$;
  - $E_{ab}=\tfrac12(e_ae_b^\top+e_be_a^\top)$。
  - 理由:$\Theta$ 中只有兩個被限制為 0 的座標,其係數可以任取;其餘座標的係數由恆等式唯一決定。
- 因此無偏二次類是一條二維仿射族 $\delta_c=\delta_0+c_1\overline{r_1s_2}+c_2\overline{r_2s_1}$。
  - **band credit 是 $c=0$**;
  - **整段(A3 型)credit 是 $c=(\tfrac12,\tfrac12)$**,即 $\tfrac12\sum_{k,m}r_ks_m$。

**命題 U1。**
- 由 Isserlis 定理,$n\,\mathrm{Var}(\delta_c)$ 是 $c$ 的嚴格凸二次式,Hessian 為 $H_{jk}=2\,\mathrm{tr}(U_j\Sigma U_k\Sigma)\succ0$。
- 唯一最小點為 $c^*(\Sigma)=-H^{-1}g$,其中 $g_j=2\,\mathrm{tr}(A_0\Sigma U_j\Sigma)$,分量為:
  - $\mathrm{Cov}(\delta_0,r_1s_2)=\tfrac12(\Sigma_{r_1r_1}\Sigma_{s_1s_2}+\Sigma_{r_1r_2}\Sigma_{s_2s_2})$;
  - $\mathrm{Cov}(\delta_0,r_2s_1)=\tfrac12(\Sigma_{r_1r_2}\Sigma_{s_1s_1}+\Sigma_{r_2r_2}\Sigma_{s_1s_2})$。
- 取兩點比較:
  - $\Sigma_A=I$:$c^*=0$;
  - $\Sigma_B$ 為單位變異且 $\Sigma_{s_1s_2}=\rho\ne0$:$c^*=(-\rho/2,-\rho/2)\ne0$。
- 兩點的最小點都唯一且不同,所以**不存在在 $\Theta$ 上一致最小變異的二次無偏估計量**(no UMVQUE)。∎

**附帶結論(數值精確,見 `code/mc_umvque.py`、`results/mc_umvque.json`)。** 每觀測變異如下。

| 情形 | band(c=0) | A3 型(c=½) | 最佳 $c^*$ | $c^*$ |
|---|---|---|---|---|
| 各位置獨立 | 0.50 | 1.00 | 0.50 | 0 |
| 分數相關 +0.8 | 0.50 | 1.80 | 0.18 | −0.4 |
| 分數相關 −0.8 | 0.50 | **0.20** | 0.18 | +0.4 |
| 分數 +0.8、reward +0.5、μ=0.3 | 0.745 | 2.79 | 0.178 | −0.436 |

- Monte Carlo($n=4\times10^5$)與閉式相差均 < 1%,三種估計量的平均都等於 μ。

**意義(與 gradient-aware credit 的連結)。**
1. 「局部 credit 比整段 credit 好」**不是**定理:相對效率取決於**各位置分數分量的相關** $\Sigma_{s_1s_2}$。在共享參數的模型裡,這正是 G1 中 $h_{ik}$ 的內積結構。
2. 最佳估計量用帶外乘積當 control variate,係數 $c^*$ 依賴梯度相關。若在 LoRA 梯度上交叉擬合 $\hat c$,就得到一個**有原則的 gradient-aware credit**:它不是 C3 那種投影修正,而是最小變異的無偏組合。
3. 可反證的預測:
   - 在真實 LoRA 梯度上,相鄰秒分數分量的相關若顯著為正,A3 型 credit 的變異應大於 band credit;
   - 若相關接近 0,兩者的差距應只來自帶外項的純噪音。
   - s45 的真實梯度資料(Phase III `REAL_GRADIENTS`)可以直接估計 $\Sigma_{s_ks_m}$。

**新穎性**:
- control variate 與最佳 baseline 的框架是古典結果(Greensmith, Bartlett & Baxter 2004);
- 「causality / reward-to-go 刪掉的零均值項,可以當最佳 control variate,而且 band 與整段兩者都不一致最佳」:2026-12-14 的一次搜尋**未找到明文**,但很可能是已知結果的直接推論,投稿前必須深查。

**限制**:
- 高斯、平均已知、$T=2$。一般 $T$ 與帶寬 $B$ 用同一論證(帶外座標數 = 自由係數數)即可推廣,但未寫出完整證明。
- group centering 與隨機分母(N2)會改變變異式,未納入。

## U1′(12-14 中午補)一般 $T$、帶寬 $B$ 的推廣,以及和古典理論的等價關係

**狀態**:12-14 經獨立數學審查(`review/U1PRIME_MATH_CHECK_2026-12-14.md`,結論 MINOR ISSUES),下列已依審查更正。核心推導正確。文獻多數仍依記憶引用,投稿前要逐條核對原文。

### 1. 一般 $T$、帶寬 $B$
- **模型**:$Z=(r_1..r_T,s_1..s_T)\sim\mathcal N(0,\Sigma)$。
- **局部性**:$\Theta_B=\{\Sigma\succ0:\Sigma_{r_ks_m}=0,\ |k-m|>B\}$。
- **Estimand**:$g(\Sigma)=\tfrac1T\sum_{|k-m|\le B}\Sigma_{r_ks_m}$。在 $\Theta_B$ 上它等於完整梯度 $\tfrac1T\sum_{k,m}\Sigma_{r_ks_m}$;$B=0$ 時就是 U1 的 $\mu$。
- **無偏二次類**:引理 U1a 的論證照用。各座標的係數:
  - $rr$、$ss$ 座標與帶內交叉座標都是自由參數,所以係數被唯一決定(帶內交叉為 $1/T$,其餘為 0);
  - 帶外座標被限制為 0,所以係數可以任取。
  - 係數以 U1 的 $E_{ab}=\tfrac12(e_ae_b^\top+e_be_a^\top)$ 慣例表示;換成矩陣元素時,帶內交叉為 $1/(2T)$。
  - 因此
    $$\delta_c=\delta^B_0+\sum_{|k-m|>B}c_{km}\,\overline{r_ks_m},\qquad \delta_0^B=\tfrac1T\sum_{|k-m|\le B}\overline{r_ks_m}.$$
  - band-$B$ credit 是 $c=0$;整段(A3 型)credit 是 $c\equiv1/T$。
- **無 UMVQUE**(需要 $B\le T-2$,也就是至少有一個帶外座標):
  - 在 $\Sigma=I$:由 Isserlis 定理,$\mathrm{Cov}(r_as_b,r_ks_m)=\Sigma_{r_ar_k}\Sigma_{s_bs_m}+\Sigma_{r_as_m}\Sigma_{s_br_k}$。$(a,b)$ 在帶內、$(k,m)$ 在帶外時此式為 0,所以 $c^*=0$。
  - 改取 $\Sigma=I$,但 $\Sigma_{s_1s_{B+2}}=\rho$($|\rho|<1$,仍正定且屬於 $\Theta_B$):單一乘積 $\mathrm{Cov}(\overline{r_1s_1},\overline{r_1s_{B+2}})=\rho/n$。$c^*$ 需要的是 $\mathrm{Cov}(\delta_0^B,\overline{r_1s_{B+2}})=\rho/(nT)\ne0$(沒有其他項抵消)。又 $\mathrm{Var}(q)\succ0$,所以 $c^*\ne0$。
  - 兩點的最小點都唯一且不同,所以不存在一致最小變異者。
  - $B\ge T-1$ 時沒有限制,無偏二次類只剩 $\delta_0$,它在這個類中就是最佳(平凡情形)。∎
- **小更正**:U1 文中的 $H$ 是 $\mathrm{Var}(q)$($q=(r_1s_2,r_2s_1)$),變異式的 Hessian 是 $2H$。$c^*=-H^{-1}g$ 不變。

### 2. 和古典理論的等價關係(結論:估計量理論本身不新)

| 框架 | 對應 | 判斷 |
|---|---|---|
| 最佳 control variate(Lavenberg–Welch 1981;Nelson 1990;Glynn–Szechtman 2002) | $\overline{r_ks_m}$(帶外)是已知均值為 0 的 control;$c^*=-\mathrm{Var}(q)^{-1}\mathrm{Cov}(q,\delta_0)$ 正是古典最佳 CV 係數;$\hat c$ 用樣本估計時有 $O(1/n)$ 偏差,交叉擬合可以消除 | **等價**(U1 是它的特例) |
| BLUE / GLS | 把 $W_i=(\delta_{0,i},q_i)$ 看成均值 $(g,0,\dots,0)=Xg$ 的線性模型。$W̄$ 的線性無偏估計量恰好是 $\delta_c$;Aitken BLUE $a^*\propto V^{-1}X$ 正規化後就是 $c^*$。feasible GLS = 估計式 CV | **等價** |
| MINQUE / MIVQUE(Rao 1971;LaMotte 1973) | 在先驗 $\Sigma_0$ 下最小變異的無偏二次估計量,就是 $\delta_{c^*(\Sigma_0)}$。正是因為沒有 UMVQUE,才需要「在 $\Sigma_0$ 局部最佳」;迭代 MINQUE 的不動點**恰好等於**常態下的 REML(此處平均已知,即 ML),不是近似 | **等價**(局部最佳版本) |
| Seely 1971 / Zmyślony 1980(quadratic subspace) | 協方差空間 $\mathcal V=\{\Sigma:\text{帶外}=0\}$ 不是 Jordan algebra:取 $A=E_{r_1s_1}+E_{s_1s_{B+2}}\in\mathcal V$,則 $(A^2)_{r_1s_{B+2}}\ne0$,所以 $A^2\notin\mathcal V$(一般的「兩個元素非零」不夠,其他項可能抵消)。依定理(據 Zmyślony & Kozioł 2019 Thm 2–3 的轉述,原文未核對),**存在**某個可估函數沒有 BQUE。另外:$S=\sum Z_iZ_i^\top$ 的帶外元素均值為 0,所以 $S$ 對任何真子空間都不完備(不需要 Jordan 論證);Jordan 失敗給的是更強的結論:$\Theta_B$ 上 $\Sigma^{-1}$ 張成全部對稱矩陣(審查者數值確認),$S$ 是 minimal sufficient,因此**不存在**完備充分統計量 | U1 是**針對我們這個 estimand 的具體反例**;一般性的「某些函數沒有 BQUE」由該定理給出 |
| Rao–Blackwell / Lehmann–Scheffé | 每個 $\delta_c$ 已是 $S$ 的函數,Rao–Blackwell 化不會改變任何東西;$c^\top\bar q$ 是非平凡的零無偏估計量,正好證明 $S$ 不完備,所以 Lehmann–Scheffé 不適用 | 沒有新增內容 |
| Policy gradient 的 baseline / causality(Greensmith+ 2004;Tucker+ 2018;Cheng, Yan & Boots 2019 trajectory-wise CV) | **更正**:審查者讀了 Cheng+ 2019 第 3–7 頁。TrajCV 從 reward-to-go 出發,用時間 $t$ 的 score 乘上置中的未來 Q 估計,係數固定為 1;**沒有**把被刪掉的「過去 reward × 未來 score」項放回來當 CV。所以只是精神相近(都是 CV),不是同一個估計量 | **部分重疊**(同屬 CV 框架)。估計量理論仍是古典 CV,不因此變新 |

**背景文獻(審查建議補)**:$\Theta_B$ 這種「協方差矩陣有零」的模型就是 covariance graph model(Kauermann 1996;Chaudhuri, Drton & Richardson 2007)。

**尚未證明**:「A6(各 λ)是這條 CV 直線上的點」。本節沒有定義 A6,目前只對 λ 混合 band 與 A3 的情形成立(定義見 `results/MC_MINIMAX_CV.md`);A6 的雙重置中是否落在這條線上,要另外推導。

**新穎性的重新判斷(下修)**:
- U1 的估計量理論是古典 CV/BLUE/MIVQUE 的特例,不能當主要貢獻。
- 可能的貢獻只剩兩項:
  1. 把 temporal credit 的選擇(band、A3、A6 的 λ)統一成 CV 直線上的點,並用真實 block Gram(D1)估計 $c^*$,給出可檢驗的預測;
  2. 若 D1 顯示相鄰 block 的 score 相關明顯,就能解釋「A6/局部 credit 在何時贏 A3」。
- 這兩項都要等 D1 的真實數據。

## H1(12-14 新增)有界影響的局部 credit:精確引理與待證命題

**定義**(實作:`synth/synth_flow.py: huber_weights`;測試:`synth/test_huber.py`):
- 對 A6 分解 $a_i+\lambda\ell_{ik}$ 的局部項做截斷:$h=\mathrm{clip}(\ell,-c,c)$,$c=k\cdot1.4826\cdot\mathrm{MAD}(\ell)$;
- 再做雙重置中 $\tilde h_{ik}=h_{ik}-\bar h_{i\cdot}-\bar h_{\cdot k}+\bar h_{\cdot\cdot}$。

**引理 H1(精確)。**
1. $\sum_k\tilde h_{ik}=0$ 且 $\sum_i\tilde h_{ik}=0$。因此在不飽和時,每個樣本的時間平均權重等於 A3 權重,整段推力不變(已測試)。
2. $|\tilde h_{ik}|\le4c$。
3. 若偏差 $b$ 只落在位置集合 $S$,它對局部 credit 的貢獻**有界於 $4c$,與偏差強度 $\beta$ 無關**;未截斷的 A6 則隨 $\beta$ 線性增長。
   - 前提:$c$ 由資料的 MAD 決定。被污染的格子比例必須 < 1/2(MAD 的崩潰點),$c$ 才不會隨 $\beta$ 增長。
   - 每個 group cell 有 $G\times T$ 格;尾段 5 秒偏差約佔 17%,在此範圍內。
4. $k=\infty$ 時退化為 A6;$\lambda=0$ 時退化為 A3(皆已測試,誤差 < 1e-12)。

**待證命題 H2(與 E8 修正版的連結)。**
- 設定:在污染模型「$|S|=\varepsilon T$,且 S 上各項 $|b|>c$」下。
- 主張:截斷後偏差佔比對 λ 的放大倍數上界與 $c\,\varepsilon$ 同階。
- 代價:無污染、高斯時的效率損失約為 Huber 的漸近相對效率(k = 1.345 時約 0.95)。
- **尚未證明**:雙重置中會把截斷量重新分配到其他位置,需要處理。
- 合成驗證已排程:E0 / E2 / E3 × k ∈ {1.5, 3} × λ ∈ {1, 0.25},共 18 runs。
- **新穎性**:RoVR-GSPO(2609.36944)已有 robust group advantage,所以只有「截斷後雙重置中」與「和 E8 的界相連」可能是新的。
