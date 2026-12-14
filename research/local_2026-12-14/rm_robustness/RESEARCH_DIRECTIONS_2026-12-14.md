# 研究方向：約束式 RL、多目標、穩健獎勵最佳化如何改進 NFT objective(提案;2026-12-14 16:32;16:57 依第四輪審查修正 DRO 對偶式、§4b 與 ε)

**狀態:**
- 這是提案，不是結果。數學只是草稿;文獻只列出要核對的條目，尚未逐篇核對頁碼與細節。
- 任何 GPU 實作之前，都要先做文獻與數學審查(獨立 agent),並經 controller 審查。
- **範圍(依使用者 16:15 / 16:20 的指示):**
  - 生成模型與推論協議固定(ACE-Step base、原推論設定);不做 CFG、prompt 或推論期改良。
  - 只改 RL 訓練目標。

## 0. 出發點(REAL 證據)
1. **RM 分數 ≠ 品質。**
   - s42 面板上，A1(DDPO)的 RM 比 A3 低 0.065,但 PQ 高 0.28 [+0.15, +0.43]。
   - A6 的 RM 增益集中在最後 6 秒(+1.37),PQ 卻 −0.22。
2. **同 lr 不等於同更新量。** A6 的位移是 A3 的 10.8 倍(`update_scale/UPDATE_SCALE.md`)。在 NFT 各點上，位移越大，PQ 越低。
3. **RM 尾段偏差。** 反事實編輯顯示 RM 對結尾有系統性偏好(RM_ROBUSTNESS)。R0-body factorial 正在檢驗移除它的效果。

由此得到兩個要修正的失效模式：
- **(F-a)** 最佳化把力氣花在 RM 的偏差維度上(尾段);
- **(F-b)** 更新量沒有受控，位移失控。

下面三類方法各對應其中一種或兩種。

## 1. 指標分工(第 5 點;先定規則再做方法)
| 用途 | 指標 |
|---|---|
| 訓練訊號 | 凍結的 AIME RM(原始;或經偏差修正 / 穩健聚合的版本);模型內部的位移量(約束用) |
| 方法選擇(dev 面板，可用但會因此失去「獨立」身分) | Audiobox PQ(FACTORIAL_PREREG 的驗收用) |
| 獨立評估(不參與訓練或選擇) | Audiobox CE / CU / PC、MuQ-MuLan 文字相似度、MQAScore(5 類)、FD-VGG、KL-PaSST(K1 / K2 分開)、跨 prompt 與 prompt 內多樣性、CLAP;最終加人工聽測 |
| 最終確認 | frozen_candidate_list 的保留段(由授權流程執行;本 agent 不讀取) |

規則:
- 若之後把文字對齊(例如 CLAP)或品質指標放進訓練當約束，**該指標就移出獨立評估**,文字對齊改由 MuQ-MuLan 與 MQAScore 負責。
- 因為 PQ 已用於方法選擇，最終的品質主張至少要有另一個未參與選擇的品質指標(MQAScore 或人工)支持。

## 2. 約束式 RL(對應 F-b,也間接對應 F-a)
**問題形式:**

$$\max_\theta\ J_R(\theta)\quad \text{s.t.}\quad D(\theta)\le \varepsilon$$

- D = 參考偏離量。可微版本：在 rollout 狀態上的 $\mathbb E\|v_\theta(x_t,t)-v_{\text{ref}}(x_t,t)\|^2$,與控制器守門量同性質(實作前需核對守門量的確切定義)。
- ε 的建議取法:A3@1e-5 的 final-20 偏離量(平均 8.7e-4,中位數 7.9e-4;取中位數)。實際的 T3 用的是同 seed(42)A3 對照的值 1.5e-3,因為比較是在 seed 42 的配對面板上做(見 T3_PREREG)。這讓 A6 與 A3 在「同位移」下比較，也就是 UPDATE_SCALE T3(b)。

**Primal-dual(RCPO 型):**

$$\mathcal L(\theta,\mu)=\mathcal L_{\text{NFT}}(\theta)+\mu\,(\hat D_t-\varepsilon),\qquad \mu_{t+1}=[\mu_t+\eta_\mu(\hat D_t-\varepsilon)]_+$$

- $\hat D_t$ 用 20 次更新的移動平均，與守門量的視窗一致。
- 成本：每次更新多一次 reference 前向傳遞(估計 +20–40% 時間，需實測)。

**為什麼可能比固定 KL 係數好:**
- A6 的位移在後期(後 160 次更新)才暴增，梯度範數 0.013 → 0.042。
- 固定係數不是早期太緊，就是後期太鬆;dual 變數會自動追蹤。

**要核對的文獻:**
- Achiam et al. 2017 (CPO);
- Tessler et al. 2019 (RCPO);
- Moskovitz et al. 2024(用約束 RLHF 處理 RM 過度最佳化，與本題最接近);
- Dai et al. 2024 (Safe RLHF);
- Fan et al. 2023 (DPOK,擴散模型 RL 的 KL 正則)。

**風險:**
- 約束只控制「走多遠」,不控制「往哪走」。如果 A6 的方向本身有害(H-dir),位移匹配後品質仍會差。這正是 T3 要回答的。

## 3. 多目標最佳化(時間區塊為多個目標;對應 F-a)
**設定:** 把每個 5 秒區塊的 RM 分數當成一個目標 $J_b=\mathbb E[r_b]$,b = 1..6。
- 現行的平均聚合，等於等權重的線性 scalarization。
- 如果某個區塊(尾段)的 RM 有**依樣本而定**的偏差(與音訊特徵相關),它會扭曲組內排序與更新方向。對所有樣本都一樣的偏移在組內置中後會抵銷，沒有影響。

**(a) MGDA / 最小範數共同方向:**
- 求 $\min_{w\in\Delta}\|\sum_b w_b g_b\|^2 = w^\top G w$,G 是區塊梯度的 Gram 矩陣。
- 所得方向沿負方向走時，一階近似下每個區塊目標都不變差;w* 對應的範數為 0 時即 Pareto stationary。
- **可以用既有 REAL 資料離線檢驗:**
  - D1 / D1-ext 已經在 A3@2560 與 A6@2560 的真實 ACE-Step 梯度上算出區塊 Gram;
  - 可以直接解出 w*,看 MGDA 是否自動降低尾段權重，並看共同方向與 A3 / A6 方向的 cosine。
  - **只需 CPU,不需新 GPU。**(建議作為下一個真實梯度分析，R1)
  - **結果(R1,`mo_offline/R1_RESULTS.md`):** A3@2560 不可估;A6@2560 對 global-credit 區塊目標退化(梯度共線，MGDA ≈ 平均方向)。只測了兩個後期 checkpoint,訓練初期未測;暫時降級。

**(b) Chebyshev / minimax:**
- $\max_\theta \min_b (J_b-J_b^{\text{ref}})/\sigma_b$。改善最差的區塊，單一偏差區塊無法主導。
- 實作上用 soft-min 平滑(見 §4)。

**要核對的文獻:**
- Désidéri 2012 (MGDA);
- Sener & Koltun 2018(多任務學習作為多目標最佳化);
- 多目標 RL 的 scalarization 文獻(待選)。

## 4. 穩健獎勵最佳化(對應 F-a)
**(a) 時間權重的分布穩健(DRO)聚合:**(16:45 更新:R2 的真實 rollout 檢查顯示這在本 RM 上適得其反，見 mo_offline/R1_RESULTS.md 的 R2 段;保留為負面結果)
- 不確定集 $\mathcal W=\{w\in\Delta: \mathrm{KL}(w\|q)\le\rho\}$,q = 現行時間權重。
- 穩健目標 $\min_{w\in\mathcal W}\sum_t w_t r_t$。
- 依 KL-DRO 的對偶:$\min_{w\in\mathcal W}\sum_t w_t r_t=\max_{\tau>0}\big[-\tau\log\sum_t q_t e^{-r_t/\tau}-\tau\rho\big]$。固定 τ 時(對應某個 ρ)的被最大化項為:

$$R_{\text{rob}}=-\tau\log\sum_t q_t\, e^{-r_t/\tau}$$

- τ → ∞ 時回到現行平均;τ → 0 時是最小值。
- 它會降低「靠少數高分秒數」取得的獎勵。如果尾段的高分來自 RM 偏差，正好被壓低。
- 與 R0-body 的關係:R0-body 是對已知偏差位置的硬性修正;R_rob 是不需要知道位置的軟性版本。
- **可離線檢驗(REAL rollout,只需 CPU):**
  - 訓練紀錄每一列都有原始每秒獎勵 r([4][30]);
  - 可以算出每個 τ 下的組內 advantage 與尾段的有效權重，看它與 R0-body 有多接近;
  - 再用 D1 的區塊 Gram 投影到梯度空間(R2)。

**(b) 偏差估計的悲觀修正:**
- $\tilde r_t=r_t-\hat b_t(x)-c\cdot\widehat{se}_t(x)$,偏差必須**依樣本而定**(例如依該樣本是否有自然淡出、結尾能量等特徵預測)。
  - 第四輪審查指出：若每秒偏差對所有樣本相同，組內置中後會完全抵銷，修正無效。
  - $\hat b$ 可由反事實編輯的逐秒偏差圖(RM_ROBUSTNESS)擬合成音訊特徵的函數。
- c 控制保守程度。這是對 R0-body 的連續推廣。

**(c) RM 集成 / 保守聚合(組員新 RM 完成後):**
- 例如 $\min(\text{RM}_1,\text{RM}_2)$ 或「平均 − k × 標準差」。
- **但這樣第二個 RM 就不能再當跨 RM 泛化的評估。** 所以要先做跨 RM 評估(第 7 點),再決定是否集成。

**要核對的文獻:**
- Namkoong & Duchi(f-divergence DRO);
- Gao et al. 2023(RM 過度最佳化的 scaling);
- Coste et al. 2024(RM 集成減輕過度最佳化);
- Eisenstein et al. 2023(RM 集成的限制)。

## 5. 優先順序與成本
| 代號 | 內容 | 資源 | 何時 |
|---|---|---|---|
| R1 | MGDA / minimax 權重在真實區塊 Gram 上的離線分析(A3@2560、A6@2560,D1-ext 既有資料) | CPU,約 1–2 小時 | 現在可做 |
| R2 | 穩健 soft-min 聚合在真實 rollout 獎勵上的離線 credit 分析 + Gram 投影 | CPU,約 1–2 小時 | 現在可做 |
| T1 | 位移匹配的回溯比較(A6@1280 vs A3@2560) | CPU;需確認音訊 | 確認音訊後 |
| T3(a)(b) | 位移匹配 A6:低 lr 與 primal-dual 約束 | GPU 260 GPU-min(1 seed) | **已核准(12/14 17:00)**;第一輪審查退回，修訂 2 經第二輪審查採用，已部署(controller phase 9,12/15 上午執行);設計見 `update_scale/T3_PREREG.md` |
| R3 | 穩健聚合或 MGDA 的真實訓練(依 R1 / R2 結果選一) | GPU 約 130–260 / seed | R1 / R2 通過後;需核准 |
| R4 | 跨 RM 評估 → 視情況集成 | GPU 評估 | 組員新 RM 完成後 |

**原則:**
- 每個方法先用既有的真實梯度或真實 rollout 做離線預測，預測寫下後才上 GPU。
- 不再增加玩具模型實驗，除非是為了驗證一個數學性質。
