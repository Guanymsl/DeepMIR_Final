# ORIGINAL_METHOD_CANDIDATES(Phase IV,2026-12-14)

> **12-14 獨立審查後的狀態(Codex):**
> - **C1:** 保留,僅做診斷。W1 推不出帶寬縮小;已改用固定分母做合成對照。
> - **C2:** 保留為 RM 偏差假說。評估器之間的分歧不能當作偏差上界。
> - **C3:** 暫緩。晚期 checkpoint 的洩漏不比對照穩定地高。
>
> 數學勘誤見 `math/MATH_PHASE4.md` 開頭。

**收斂結論。** 只保留 3 個候選。共同的定位是:**把時間 credit 當成梯度估計問題,給出不偏、效率與穩健性的條件。**

A6 公式本身、退火、noise 相依的混合權重、lagged std 都已有前例(`NOVELTY_AUDIT.md`),不當作新方法。

| | C1 BLT | C2 BATC | C3 GDC |
|---|---|---|---|
| 文獻新穎性 | 中(理論新、方法相近 SCANNER / MORPH) | 中高(E8 未找到等價) | 中(DATC 相近) |
| 數學深度 | 高(E4 + W1) | 中(E7 / E8 / E9 都短) | 中(G1 短) |
| 一般性 | 高 | 高 | 高 |
| 可反證性 | 高(J 檢定、反向排程) | 高(差距隨 λ 擴大) | 中 |
| 實作成本 | 低 | 低(需要獨立評估器的逐秒分數) | 中(JVP)/ 低(批次正交化,2 次額外 backward) |
| 訓練額外成本 | ≈ 0 | ≈ 0 + 評估器前向 | +30–100% |
| 真實驗證難度 | 中 | 中 | 中 |
| 投稿價值 | 最高(理論 + 方法 + 可檢定) | 高(解釋 A6 長程失敗) | 輔助 |

---

## C1 BLT:Band-Limited Temporal credit,帶寬依 noise level 而定

**研究問題。** 在可檢定的時間局部性假設下,什麼 credit 對整段品質梯度不偏且變異最小?局部性應該如何隨 diffusion noise 改變?

**最接近的工作:**
- SCANNER(2610.20794 式 9:ω_k 依 transition noise 混合 global / local);
- MORPH(Zenodo 2026-12-02:flow step × 樂段,音樂距離核 κ(b,q));
- SpatialFlow-GRPO(2606.26872 式 6);
- Helps & Hurts(2610.35497);
- 理論:Chamberlain 1987、Newey 1990。

**數學定義。**
- c_{i,m}(t) = Σ_{|k−m|≤B(t)} (r̃_{ik} − r̄_k) / ((2B(t)+1)·ŝ_pool)。
- 分母固定為 2B+1:邊界位置的項數較少,但不放大,讓帶內每個配對權重相同。
- B(t) 由 W1 給出:用 latent 時間自相關的頻譜 S(ω) 與 RM 窗 Φ,算出 Γ(t) 的有效寬度。
- 選用:cross-fit control variate ĝ − β̂ᵀU_out,β 跨 update 估計。

**核心假說。**
- A6 的 λ 族是帶寬模型的有偏近似。
- 依後驗影響寬度設定 B(t),可以比固定 λ 或經驗排程有更好的偏差 / 變異取捨。

**已證明的性質:**
- E4(a)–(d):線性不偏 ⇔ 帶內權重相等;不 complete;無 UMVUE;局部 BLUE = band + CV;λ 族不是 BLUE。
- W1:平穩高斯、低通先驗、Φ̂ ≥ 0 時,Γ(t) 的局部性隨 noise 下降而單調上升。
- MC:正確帶寬的尺度無關 MSE 為 0.904(A3 0.980),加 CV 後 0.745,達到線性類的效率界。

**已知反例 / 失效情形:**
1. 全域潛變數(K4,例如整首的風格或調性):影響不局部,任何 B < T−1 都有偏,BLT 退化成 A3。
2. 音樂重複結構(副歌再現):影響核在長延遲處有質量,band 會漏掉。
3. 盒窗的 Φ 有負旁瓣,不在 W1 證明條件內(數值上仍單調)。
4. G = 4 時 CV 係數不能在組內估計。

**演算法:**
```
for each update:
  sample B prompts × G clips from old policy; per-second rewards r̃ [B,G,T]
  rc = r̃ − mean_G(r̃)                        # per-position RLOO-equivalent centring
  ŝ  = pooled std of clip means R (or lagged)
  for each clip i and each NFT timestep draw t:
      Bt = bandwidth_table(t)                 # precomputed once from S(ω), Φ (W1)
      c[i,m] = sum_{|k-m|<=Bt} rc[i,k] / ((2Bt+1) ŝ)
      w[i,m] = clip(0.5 + c/(2 adv_clip), 0, 1)
  NFT loss with per-frame w (same detached denominators)
```

**計算複雜度。**
- 每次 update 為 O(BGT·B),可忽略。
- 帶寬表只算一次:一次 FFT 與少量生成 latent。
- CV 需要逐位置梯度的投影,建議只當離線診斷。

**必要 baseline:**
- A3;
- A6 固定 λ,對齊 credit RMS;
- A6 退火(1 → 0.25);
- SCANNER 式的 noise 混合 ω(t)(經驗排程);
- 固定帶寬 B。

**消融:**
- B(t) 與反向 B(t)(反證用);
- 常數分母與截斷分母(邊界加權);
- pooled 與 group std(κ);
- B 的倍率(× 0.5、× 2)。

**真實模型驗收條件(開發集,不碰 301–600):**
- 獨立評估器(Audiobox PQ / MuQ / CLAP)在全曲與前 24 秒都 ≥ A6,且改善不集中在尾段;
- RM 與獨立評估器的差距 ≤ A6;
- 3 seeds 的方向一致。

**最小 Codex 實驗:**
1. 零訓練:從現有生成 latent 估 S(ω),算出 B(t) 表。
2. 零訓練(選做):在已封存的逐位置梯度上做帶外配對的 J 檢定。
3. 訓練:A6(λ = 0.25 固定)、BLT、BLT 反向,各 3 seeds × 640 updates。

---

## C2 BATC:Bias-Aware Temporal Credit

**研究問題。** 細粒度 credit 在什麼條件下加速利用 RM 偏差?已知偏差上界時,最壞情況最佳的逐位置 credit 是什麼?

**最接近的工作:**
- Helps & Hurts(λ → 0 緩解 PRM hacking,經驗結果);
- Gao et al. 2022(overoptimization 的 scaling);
- reward ensemble 類方法(待補查);
- bias-aware minimax(Donoho 1994;Armstrong & Kolesár)。

**數學定義:**
- E8:ρ(λ) = [(1 + λ(ℒ_b − 1))/(1 + λ(ℒ_s − 1))]·‖β₀‖/‖μ₀‖。
- E9:v_k = 0 若 ε_k ≥ S_k,否則 v_k = min{1, S_k(S_k − ε_k)/((S_k − ε_k)² + σ_k²/n)}。
- credit:c_{ik} = a_i + λ v_k ℓ_{ik},再做行置中;這就是 `local_only` 的一般化。

**ε_k 的來源**(E7 說明必須引入外部資訊):
- 獨立評估器的逐秒分數與 RM 逐秒分數在 local credit 上的差異,扣除評估器自身的雜訊;
- 或 Phase II 的 RM 反事實探針。

**核心假說。** AIME RM 的尾段偏差比真品質訊號更局部(ℒ_b > ℒ_s),所以 A6 會加速利用它。逐位置收縮可以保留主體的增益,同時阻斷尾段的利用。

**已證明的性質:**
- E7(不可能性);
- E8(對齊情形的充要條件);
- E9(閉式解)。
- MC:放大倍數 2.95 / 4.05,與 ℒ_b/ℒ_s 一致。

**已知反例:**
1. 非對齊情形:ρ(λ) 不一定單調。
2. 偏差是全域的(ℒ_b = ℒ_s):收縮沒有好處。
3. 獨立評估器與 RM 有共同偏差:ε 被低估,E7 說保證失效。
4. S_k 未知時要用 cross-fit 估計,小樣本下不穩。

**演算法:**
```
offline (once, or every K updates):
  on a held-out dev set (not 301–600): per-second RM scores r̃ and independent evaluator scores e
  ℓ^R, ℓ^E = double-centred local credits;  ε̂_k = sqrt(max(E(ℓ^R−ℓ^E)_k^2 − σ̂²_{E,k}, 0));  Ŝ_k = sqrt(max(Cov(ℓ^R,ℓ^E)_k, 0))
  v_k = minimax_shrink(Ŝ_k, ε̂_k, σ̂²_k/n)
training: c = a + λ · row_centre(v ⊙ ℓ)
```

**計算複雜度。** 每次訓練 update 為 O(BGT)。另需獨立評估器的逐秒前向(離線,一次)。

**必要 baseline:**
- A3、A6、A6 退火;
- `local_only` 尾段 0.25(手設);
- reward_time_weights(Phase II)。

**消融:**
- v 由真 ε(合成)與估計 ε 給出;
- 只截斷不收縮(v ∈ {0, 1});
- ε 加倍或減半。

**真實模型驗收條件:**
- 獨立評估器的尾段分數不低於 A6,而 RM 的尾段增幅變小;
- RM 與評估器的差距成長率 < A6;
- 前 24 秒的增益不低於 A6 的 90%。

**最小 Codex 實驗:**
1. 零訓練:用現有 rollouts 估 ε̂_k、Ŝ_k、v_k,並估 ℒ_b 與 ℒ_s,直接檢驗 E8 的前提。
2. 零訓練:在既有 A3 / A6 / 退火的長訓練紀錄上,檢查 RM 與評估器的差距是否隨 λ 擴大。這是 E8 的預測,現有資料可能就足夠。
3. 訓練:A6 與 BATC,各 3 seeds × 1600 updates,以獨立評估器驗收。

---

## C3 GDC:Geometry-Corrected Double Centering

**研究問題。** reward 空間零和的局部 credit,經由共享參數洩漏到整段梯度。移除洩漏會不會改變利用偏差的速度或效率?

**最接近的工作:**
- DATC(2610.32772 App. A.2);
- PCGrad / OGD 的梯度投影;
- 多任務梯度干擾。

**數學定義:**
- G1:δa_i = Σ_k q_{ik}ℓ_{ik}/Σ_k q_{ik}。
- GDC:求 min ‖ℓ′ − ℓ‖² s.t. Σ_k q_{ik}ℓ′_{ik} = 0、Σ_i ℓ′_{ik} = 0。
- 批次版本:g = g_A3 + (g_loc − proj_{g_glob} g_loc)。

**核心假說。** 洩漏把局部殘差(含尾段偏差)轉成整段推力。移除後,λ 只做曲內重新分配,偏差的傳遞路徑變少。

**已證明的性質:** G1 在固定 θ、未截斷區精確成立。批次版本的 surrogate 梯度經單元測試驗證(相對誤差 1.7×10⁻⁷)。

**證據。**
- 真實 init checkpoint:A6 每樣本 cos² 0.166,對照 0.078;批次層級 0.32 對 0.07。
- 批次層級 5/6 組 A6 > 對照,樣本層級只有 10/24。

**已知反例:**
1. 完全共享時 local 為 0,沒有東西可修。
2. 洩漏不一定有害:如果 q 反映真實的整段相關性,移除它反而有偏。
3. 截斷之後不再精確。

**演算法:**
```
per micro-step: L6 = NFT(w_A6), L3 = NFT(w_A3), L0 = NFT(0.5)
  g_glob = ∇(L3 − L0); g_loc = ∇(L6 − L3); α = <g_loc, g_glob>/||g_glob||²
  backward(L6 − α (L3 − L0))
```
(精確的逐樣本版本:q_{i·} 由一次 JVP 沿 u_i 得到,再用 weighted projection 解約束。)

**計算複雜度。**
- 批次版本:額外 2 次 backward。
- 逐樣本版本:每個樣本與每個 timestep 額外 1 次 backward + 1 次 JVP。

**必要 baseline:** A6;以及只記錄洩漏、不修正的 A6_diag。

**消融:** 批次與逐樣本版本;只在高 / 低 noise 修正。

**真實模型驗收條件:**
- 洩漏在後期 checkpoint 仍顯著,這是前提;
- A6_orth 的 RM 與評估器差距 < A6,且評估器分數不降。

**最小 Codex 實驗:**
1. 零訓練:用 `code/real_leakage.py` 在後期 checkpoint(例如 A6-2560)的封存梯度上量測洩漏。若可忽略,直接放棄 C3。
2. 訓練(只在第 1 步成立時做):A6 與 A6_orth,各 3 seeds。

---

## 已排除或降級的想法

| 想法 | 原因 |
|---|---|
| A6 公式、λ 退火、noise 相依 ω | 已有前例 |
| 每批 adaptive λ | Phase III MC:10–90% 區間橫跨 0.01–1,而且偏向 proxy |
| 「RLOO 是 UMVUE」 | E[s] = 0 已知時不成立(Han & Hu Prop. 9) |
| 修正 NFT consistency 分量 | DiffusionART 已做 |
| Rao–Blackwell 時間 credit | 確定性 RM 給定 x₀ 時,沒有可條件化掉的雜訊;只剩分支重抽(昂貴)或 critic(屬於 CV,不是 RB) |
