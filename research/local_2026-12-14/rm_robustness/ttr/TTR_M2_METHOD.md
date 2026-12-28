# Temporal Trust-Region DiffusionNFT:M2 時間約束的數學定義與推導(2026-12-14 23:20,寫於任何 M2 GPU 資料之前)

**一句話:** 把超出正式係數的那一部分 reference 懲罰，按每一秒的偏離量 M2 加權。全域偏離仍由與 PDA6 相同的 dual 控制器對準同一個目標，所以 M2A6 與 PDA6 只差在懲罰的時間形狀。

**標示:**
- 本文的數字只有兩種來源:
  - 可分離二次模型的解析結果，標為「模型」;
  - 已量測的固定狀態偏離剖面(REAL,MEASUREMENT_RESULTS.md),標為「實測代入」。
- 沒有任何 M2 的實驗結果。

## 0. 記號
- 一首 30 秒音訊的 latent 有 F 個 frame。用訓練程式 credit 的 frame-center 對齊(`tnft.credit.temporal_indices`)把 frame 分到 T = 30 個一秒 bin,記 frame f 屬於第 t(f) 秒。
- **frame 質量:** $a_t = n_t / F$,其中 $n_t$ 是第 t 秒的 frame 數。$\sum_t a_t = 1$;F 不能被 30 整除時，各秒的 $a_t$ 不全相等。
- 一次 loss 呼叫(一個樣本 x 一個 timestep)的逐 frame 偏離:$e_f=\frac1C\sum_c (v_\theta-v_{\rm ref})_{f,c}^2$。
- **第 t 秒偏離:** $D_t=\frac{1}{n_t}\sum_{f:t(f)=t} e_f$;母體值是 rollout 狀態分布上的期望 $\bar D_t(\theta)=\mathbb E[D_t]$。
- **全域偏離(訓練紀錄的 reference_deviation):** $G=\frac1F\sum_f e_f=\sum_t a_t D_t$(全部 frame 有效時，恰好成立)。
- **冪平均:** $M_p(D)=\big(\sum_t a_t D_t^p\big)^{1/p}$,所以 $M_1=G$。
- **時間分布:** $\pi_t=a_tD_t/G$;尾段占比 $T_5=\sum_{t=26}^{30}\pi_t$(1 起算的最後 5 秒;程式 0 起算為 t = 25..29);有效支撐 $S_{pr}=1/\sum_t\pi_t^2$。
- 由定義直接代換(代數恆等式):$M_2 = G\sqrt{\sum_t \pi_t^2/a_t}$。$a_t \equiv 1/T$ 時，這就是 $M_2=G\sqrt{T/S_{pr}}$(與 TEMPORAL_TRUST_REGION Prop 2 相同)。

## 1. 方法定義
正式訓練器每次呼叫的損失是 $L=L_{\rm pol}+c\,G$。PDA6(T3)讓 c 依 dual_reference_v2 在 $[c_{\min},c_{\max}]$ 內調整，目標是 $\hat G\approx\varepsilon$。

**M2A6(temporal_m2_v1)的損失:**
$$L = L_{\rm pol} + c_{\min}\,G + (c-c_{\min})\sum_t a_t\,\rho_t\,D_t,\qquad \rho_t=\frac{\hat D_t}{M_2(\hat D)},$$
- $\hat D$ 是最近 W = 10 次完成更新的逐秒平均剖面(detached);第一次更新前 $\rho\equiv 1$。
- c 仍用 dual_reference_v2,對**未加權的全域** $G$ 與同一個 ε 調整(seed 46 的 ε = 7.7e-4,seed 42 的 ε = 1.5e-3)。

**命題 A(等價性):**
1. $c=c_{\min}$ 時，損失與梯度和正式訓練器逐位元相同。所以控制器啟動前,M2A6 = PDA6 = A6。
   - 單元測試「c = c_min: loss and gradient bitwise equal」。
2. $\rho\equiv1$ 時,M2A6 = PDA6:$c_{\min}G+(c-c_{\min})G=cG$。
   - 單元測試「rho = 1 … equals PDA6」,相對誤差 ≤ 1e-6。
3. 所以 PDA6 是 M2A6 在「均勻形狀」下的特例。兩者的差只在 $(c-c_{\min})$ 那部分懲罰的時間形狀。

**命題 B(線性化 = 母體 M2 的梯度):**
- $M_2$ 是 1 次齊次凸函數。由 Euler 等式:$\sum_t a_t\rho_tD_t\big|_{D=\hat D}=M_2(\hat D)$。
- 而且 $\partial M_2/\partial D_t=a_tD_t/M_2=a_t\rho_t$。
- 所以若 $\hat D=\bar D(\theta)$,加權項的梯度
  $$\nabla_\theta\sum_t a_t\rho_tD_t=\sum_t a_t\rho_t\nabla_\theta D_t$$
  的期望，正好是 $\nabla_\theta M_2(\bar D(\theta))$。
- 單元測試「linearised term has the gradient of (c − c_min)·M2(D)」在單一呼叫上驗證這個等式。
- 不在每次呼叫上直接算 $M_2(D_{\rm call})$ 的理由(有限樣本偏差):
  - $\mathbb E[\nabla M_2(D_{\rm call})]\neq\nabla M_2(\mathbb E D_{\rm call})$。
  - 單次呼叫的權重 $D_{{\rm call},t}/M_2(D_{\rm call})$ 會把該次的雜訊高峰當成要懲罰的秒，偏差約為 $O(\mathrm{CV}^2)$。
  - 而 $\hat D$ 平均了 160 次呼叫,ρ 的比值估計偏差是 $O(1/n)$(delta method)。
  - 代價是延遲：權重落後最多 10 次更新。

**性質:**
- $0\le\rho_t\le 1/\sqrt{a_t}$(約 5.5);
- $\sum_ta_t\rho_t=G/M_2\le1$。
- 意思是:**相同 c 下，偏離高於 M2 的秒受到比 PDA6 更重的懲罰，偏離低的秒受到較輕的懲罰。** M2 是重新分配懲罰，不是單純加大懲罰。

## 2. 為什麼全域約束改不了形狀(回顧 TEMPORAL_TRUST_REGION Prop 4)
- 二次模型:$J(\delta)\approx g^\top\delta$,$D_t(\delta)=\delta^\top H_t\delta$。
- 懲罰 $c\sum_t w_tD_t$ 的最佳步 $\delta^*=(\sum_tw_tH_t)^{-1}g/(2c)$。
- 全域約束 $w_t=a_t$ 時,c 只縮放 $\delta^*$,所以 $\pi_t$ 與 c 無關:**PDA6 的偏離形狀等於無約束 A6 的形狀**。
- M2 的權重 $w_t=a_t\rho_t$ 依形狀而變，才有機會改變形狀。

## 3. 命題 C(可分離模型的穩態形狀;模型)
- **假設:** 每一秒有自己的參數塊，即 $H_t$ 互相正交，且在第 t 秒的塊上 $H_t=h_t I$。令 $q_t=\|g_t\|^2/h_t$,即第 t 秒「想偏離的強度」。
- **結論:** 極小化 $-g^\top\delta+c\,M_p(D)$ 的穩態滿足
  $$D_t\ \propto\ q_t^{1/(2p-1)} \quad(\text{取 } a_t \text{ 均勻}).$$
- **推導:**
  - 一階條件 $g_t=c\,a_t(D_t/M_p)^{p-1}\,2h_t\delta_t$。
  - 代入 $D_t=h_t\|\delta_t\|^2$,得 $D_t^{2p-1}\propto \|g_t\|^2/h_t=q_t$。
  - 線性化版本的固定點 $\rho_t\propto D_t$ 給出相同的式子。
- **特例:**
  - p = 1(PDA6):$D\propto q$,形狀等於無約束形狀;
  - p = 2(M2):$D\propto q^{1/3}$;
  - p → ∞(max 約束):$D_t$ 全部相等。
- **相同 G 下的一階 RM 增益比(效率):**
  $$\frac{J_{M_2}}{J_{G}}=\frac{\sum_t q_t^{2/3}}{\sqrt{\sum_tq_t^{1/3}\,\sum_tq_t}}\ \le 1$$
  - 由 Cauchy–Schwarz,等號若且唯若 q 均勻。
  - 也就是說，在相同全域偏離下,M2 一定犧牲一些一階 RM 增益，而且損失全部來自高 q 的秒(尾段)。
  - 在 RM 尾段有偏差時(RM_ROBUSTNESS、D1b),這是想要的取捨，但要由實驗檢驗。

**實測代入(代理假設，審查 m1):** 以 A6 的固定狀態剖面當 q 的代理，需假設 PDA6 的形狀 ≈ A6 終點的形狀。這只在相同 G 下才合理:TEMPORAL_TRUST_REGION.md 指出 A6 的形狀隨 G 改變。所以 20-seed 平均那列(G 遠大於 ε)只當上界示意;**與 ε 同量級 G 的 s46@320 那列(主體增益 ×1.31)才是較可信的預測**。

| q 代理 | 方法 | T5 | S_pr | 主體 D / G | 尾段 D / G | J / J_G | 主體增益比 |
|---|---|---|---|---|---|---|---|
| A6 20 seed 平均(2560) | PDA6(p = 1) | 0.735 | 7.6 | 0.32 | 4.41 | 1 | 1 |
|  | **M2(p = 2)** | **0.324** | **24.9** | **0.81** | **1.95** | **0.90** | **1.60** |
|  | p = 4 | 0.225 | 29.2 | 0.93 | 1.35 | 0.85 | 1.71 |
| A6 s46 @320 | PDA6 | 0.575 | 11.0 | 0.51 | 3.45 | 1 | 1 |
|  | **M2** | **0.272** | **27.2** | **0.87** | **1.63** | **0.94** | **1.31** |
| A3 19 seed 平均 | p = 1 | 0.350 | 21.1 | 0.78 | 2.10 | 1 | 1 |

- 主體增益比 = $\sqrt{D^{M2}_{\rm body}/D^{G}_{\rm body}}$:可分離模型下，主體每秒的一階增益與 $\sqrt{q_tD_t}$ 成正比。
- **讀法(模型):** 在相同 G 下,M2 把尾段偏離約減半、主體偏離約加倍，總一階增益只少約 6–10%,但主體 RM 增益增加約 30%(G 相符的 s46@320 代理)到 60%(20-seed 平均代理，只當上界)。

## 4. 命題 D(跨時間耦合的反例：形狀可能完全改不了;模型)
- LoRA 參數由所有秒共用。設 $H_t=h_tH$,也就是每秒的度量只差一個倍數(完全耦合)。
- 則對任何權重 w,$\sum_tw_tH_t=(\sum_tw_th_t)H$,最佳方向 $\delta^*\propto H^{-1}g$ 與 w 無關。
- 結果 $D_t\propto h_t$ 固定,**M2 與 PDA6 給出完全相同的形狀**,只差一個縮放;而控制器把 G 對到 ε 之後，連縮放也一樣。
- 所以 M2 的效果介於兩個極端之間:
  - 完全耦合(Prop D):沒有效果;
  - 可分離(Prop C):s46 的 T5 從約 0.58 降到約 0.27。
- **pilot 實際上是在量測「真實 ACE-Step LoRA 的跨時間耦合有多強」。** 偏離度量 $H_t$ 的跨時間耦合目前沒有直接量測。D1b 的「對角項約占列總和 14%」量的是評估器分數與梯度之間的耦合，不是 $H_t$(審查 m3),所以只能當「耦合可能不弱」的旁證。效果可能比可分離模型小。

## 5. 命題 E(Adam 與 dual 控制器;不保證)
- AdamW 對每個參數做二階動差正規化，所以「懲罰係數 = Lagrange 乘數」的解讀只是近似。
- 懲罰項的梯度改變 m 與 v 的相對比例,c 的暫時高峰會留在 v 裡(T3_PREREG §7 已記錄)。
- **實測(REAL,PDA6 seed 46;TTR_PAIR_PREREG §1):** v2 控制器過衝到 c = 141。之後 √v̂ 是 A3 的 5 倍，第 640 步的有效步長只有 A3 的約 1/3,c 回到 c_min 後策略近乎凍結。dual_reference_v3(限速、啟動值、上限)就是為這個風險設計的;它不消除 Adam 正規化本身的影響。
- 我們**不宣稱**:嚴格滿足約束、收斂、或 KKT 最優。只報告實際的 G、M2、T5 與 c 軌跡。
- 這和外部審查第 5 點一致：自適應係數控制屬於既有的約束最佳化思想(Ziegler 2019;RCPO;PID Lagrangian)。

## 6. 命題 F(CVaR5 作為替代;只在 M2 有缺陷時研究)
- $\mathrm{CVaR}_k(D)$ = 最大 k 秒的 a 加權平均(k = 5)。
- 次梯度權重在前 k 秒上均勻，其餘為 0。
- 可分離模型的穩態是「封頂」:$D_t=\min(q_t/(4\lambda^2),\tau)$。其中 $\lambda=c\,a$(a 均勻;由 §3 在 p = 1 的一階條件得 $D_t=q_t/(4c^2a^2)$),τ 是由 CVaR 預算決定的封頂水準。M2 則是連續的立方根壓縮。
- CVaR 會比 M2 好的情況：品質傷害只來自極少數極端秒。
- 缺點:
  - 不可微，權重在秒之間跳動;
  - 需要平滑化，例如 Rockafellar–Uryasev 輔助變數或 log-sum-exp。
- 先不實作;觸發條件寫在 TTR_PAIR_PREREG §5 規則 5(取代 TTR_M2_PREREG)。

## 7. 可檢驗假說(對應 TTR_PAIR_PREREG;TTR_M2_PREREG 已被取代)
- **H1(機制):** 在固定狀態量測上,M2A6 的 T5 低於 PDA6。
  - 模型預測區間:[可分離預測，PDA6 值]。
  - 若 T5 差 < 0.05,判為「耦合使 M2 無效」(Prop D 成立)。
- **H2(RM 分配):** 在相同 G 下,M2A6 相對 PDA6 的主體 RM 增益較高、尾段 RM 增益較低(Prop C)。
- **H3(品質):** M2A6 的獨立品質(PQ、CE、CU、CLAP、MuQ)不低於 PDA6,且取消淡出比例較低。
  - 這是主要問題;Prop C 只預測 RM 分配，不預測品質。
- **反面情況(會推翻 M2 的價值):**
  - H1 成立但品質沒有改善 → 「集中度不是品質下降的原因」(與 TEMPORAL_PROFILE_RESULTS 的相關性解讀相反);
  - H1 不成立 → 真實模型耦合太強，時間形狀約束需要改在別的空間(例如 credit 端)做。

## 8. 與既有方法的關係(原創性;文獻審查 2026-12-14 23:4x 完成，細節與出處見 LIT_TTR.md)
- **結論:** 沒有找到完全相同的前作，但每個零件都有前作。
  - 沒有人在 diffusion / flow 模型的 RL 微調中，把對 reference 的偏離拆到輸出時間軸，再用偏重峰值的聚合(power mean、CVaR)當 trust region。
  - DiffusionNFT 本身沒有 reference 項。
- **最接近的前作 MORPH(Zenodo,2026-12-02):**
  - 音樂 flow matching 的 RL,把 KL 按樂段拆開，用 dual 變數維持 trust-region 預算。
  - 它刻意讓各段承受相同壓力(算術平均),沒有峰值敏感的聚合。
  - 差異：我們在相同全域偏離下改變偏離的時間分布(M2 以 ρ_t ∝ D̄_t 加權)。對照組 PDA6 正對應「全域 / 算術平均約束」這一側。
  - 它的 flow time × musical time 雙軸 credit 也碰到我們的 temporal credit 主線，正式引用前要核對原 PDF(抽出的式子有符號毀損)。
- **逐位置加權 KL(LLM):** Qi et al. 2025;TwDPO 2026 的 "locally-adaptive trust region"。權重來自固定位置排程或 attention,不依當下偏離大小。
- **TRPO 的 max KL 對 mean KL**(式 11、12;§8.1 兩者相近)與 Trust Region Masking(max 加 mean 並用):拆的是 MDP 步，量的是新舊策略差，不是輸出時間軸上對 reference 的偏離。
- **必須歸功的零件:**
  - 速度場 MSE 當 reference 偏離(ORW-CFM-W2、Flow-GRPO 的閉式 KL、CRD);
  - 對數空間比例控制器(Ziegler et al. 2019 §2.2,與 PDA6 控制器一階相同);
  - dual ascent / Lagrangian constrained RL(RCPO、PID Lagrangian);
  - 以 p-norm / KS 把許多局部約束聚合成一條(結構最佳化，如 Le et al. 2010)。
- **§2(全域懲罰只縮放、不改形狀):** 是 TRPO 附錄 C「方向由度量決定，預算只管步長」的直接應用，必須引用。
  - 延伸：G、M_p、CVaR 都是 2-齊次泛函，所以形狀由選哪個泛函決定，與預算無關。這是本研究的推論，沒有論文明寫，列為我們的小延伸。
- **可宣稱為新的:**
  - (i)輸出時間位置上、偏重峰值的 reference trust region;
  - (ii)音訊 diffusion 上逐秒偏離集中的量測，以及 credit 設計如何決定偏離形狀;
  - (iii)兩個邊界(Prop 4 縮放不變、Prop D 完全耦合)與真實模型落點的固定狀態量測。
  - 「KL 集中在少數位置」本身不新:LLM 已有記錄(Qi 2025、URIAL、Sparse but Critical)。
- **最強的削弱證據(寫入假說的風險):**
  - Sparse but Critical(ICLR 2026):把 5–10% 高偏離 token 換回 base,RL 收益就消失。集中的偏離可能正是有用的改變,M2 可能一併壓掉。這正是 PREREG §5「形狀改變但品質沒改善」那一列要檢驗的情況。
  - Kwa 2024:reward 誤差重尾時,KL → 0 仍可被 hack。偏離小不等於品質好，所以本研究不以偏離下降當成功標準。
  - Gao et al. 2022 §3.6:KL 懲罰近似 early stopping,所以一定要在相同全域偏離下比較(PREREG C2)。
  - Flow-DPO §4.2:沿 timestep 非均勻的 β_t 會導致 reward hacking,所以要監看 RM 上升但品質下降的情況。
- **支持形狀重要的證據:**
  - Laidlaw et al. (ICLR 2025):量在哪裡、用哪種散度，比大小更重要;
  - 但逐秒速度場偏離不等於逐秒輸出改變，這是本研究的量測限制。
- **文獻審查的限制:** 約 30 篇讀到全文段落，其餘只查到摘要;部分定理與式號未能查證(見 LIT_TTR.md);沒查中文文獻。
