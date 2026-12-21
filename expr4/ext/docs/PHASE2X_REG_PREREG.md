# Phase 2X-REG 預註冊：DDPO vs NFT 的 matched regularization（2026-12-21 撰寫）

**凍結條件：** 本文件、`ext/reg_match.py`、`ext/reg_ckpt_diag.py` 與 7 個 `P2X_REG_*` YAML 必須在任何 P2X_REG GPU
結果產生前通過獨立審查才可部署。所有門檻寫死在本文件與程式常數，YAML 不能改，事後不得放寬或提高任何容差。
訓練只用正式 train 順序；評估只用 D100 開發集；最終保留集不使用。

## 1. 問題

Phase 2 正式結果中，DDPO 幾乎不動、NFT 會移動（並出現 reward hacking）。兩者同時差在兩件事：

1. policy-gradient estimator（DDPO 的 PPO ratio surrogate vs NFT 的 forward-noised 正負樣本 loss）；
2. reference 正則化的**形狀**：DDPO 的 KL 對每個 grid index 有不同權重，NFT 是常數權重的 velocity MSE。

本研究只問第 2 點：**在相同的 uniform-grid 平均係數下，把正則化的形狀互換，會不會改變 DDPO／NFT 的移動與品質？**
不問 estimator 本身的優劣。

## 2. 數學（已對照程式）

Flow-SDE 轉移（gcca `GuidedPolicy.transition`，`flow_sde`，noise level a = 0.7，50 步，shift 1）：

- mean_k(θ) = a_k x_k + b_k v_θ(x_k, t_k)，std = σ_k；a_k、b_k、σ_k 只由 grid 與 a 決定。
- 正式 DDPO KL（`algorithms/ddpo.py:93-94`）：`kl = (mean - ref_mean).square().mean() / (2 * std**2)`，`loss += beta * kl`。
  因為 x_k 相同，mean_θ − mean_ref = b_k (v_θ − v_ref)，所以

  KL_k = w_k · mean_elem (v_θ − v_ref)²，**w_k = b_k² / (2σ_k²)**。

- t < 1：s² = a² t/(1 − t)，b_k = (1 + a²/2)Δt，σ_k² = s²(−Δt)，w_k = (1 + a²/2)² (−Δt)(1 − t)/(2a² t)；
  t = 1：s 用 t_1，b_0 = Δt，w_0 = (−Δt)(1 − t_1)/(2a²)。
- 數值（K = 50，β = 0.04）：β w_0 = 1.633e-5，β w_49 = 6.200e-2，
  **uniform-grid 平均 β w̄ = 4.42796388e-3**（w̄ = 0.110699），閉式 (β w_0 + β·1.245²·0.02/0.98·(50 H_49 − 49))/50。
- 正式 NFT（`temporal_nft/tnft/objective.py:35-36`）：`deviation = average((current - reference).square())`，
  `loss = (policy + reference_coefficient * deviation).mean()`；在 forward-noised x_t = (1 − t) x_0 + t ε 上、對所有 t
  同一個常數 c_ref = 1e-4。
- 每一輪每個 clip 從 50 個 index 均勻抽 4 個（formal timestep sampling），所以每個 (clip, t) 係數的期望 = uniform-grid
  平均。**「matched」一律指 uniform-grid 平均係數相同**，不是梯度大小相同。

## 3. Arms（全部 seed 42、200 輪、G = 4、每 clip 4 個 timestep、正式 LR、D100 EVD，RTX 5090 lane 0）

| ID | 方法 | reference term | 標籤 |
|---|---|---|---|
| `P2X_REG_ddpo_kl_s42` (a) | DDPO | 正式 β KL_k，β = 0.04（`overrides: {}`） | reproduction（同 bundle 同 code 對照） |
| `P2X_REG_ddpo_mse_s42` (b) | DDPO | c · mean (v − v_ref)²，**c = 4.428e-3 常數**（SDE state x_k） | ablation：常數形狀，平均同 (a)；不是 KL |
| `P2X_REG_ddpo_wmse_s42` (c) | DDPO | β w_k · mean (v − v_ref)²，β = 0.04 | reproduction：實作等價檢查，期望重現 (a) |
| `P2X_REG_nft_mse_s42` (d) | NFT | 正式 c_ref = 1e-4 常數（`overrides: {}`） | reproduction（同 bundle 同 code 對照） |
| `P2X_REG_nft_wmse_s42` (e) | NFT | c_k = 1e-4 · w_k / w̄（forward-noised x_t） | ablation：DDPO 形狀，平均同 (d)；不是 policy KL |

- (b) 的 4.428e-3 與 grid 平均 4.42796388e-3 相對差 8.2e-6（測試要求 ≤ 1e-5）。
- (e) 的 `grid_mean: 1.0e-4` 等於 kl_beta_eff = 1e-4 / w̄ = 9.0335e-4。
- **不在本 bundle：** NFT c = 4.428e-3、DDPO β = 9.03e-4 的純常數交叉 matched 臂由主線另行以既有 override 部署；
  其結果可並列閱讀，但不進本文件任何 gate。

## 4. 部署前的 parity 測試（CPU，fake ACE-Step policy，latent [1, 250, 64]，fp32；容差不得提高）

1. 單一 pair：j ∈ {0, 1, 24, 25, 48, 49}，擾動 LoRA 下 |w_j·MSE − KL| ≤ 1e-3·KL。
2. `ddpo_update_reg`（`ddpo_weighted_mse`, kl_beta 0.04）vs 正式 `ddpo_update`，同起點、同 trajectory、同 timestep
   （含 j = 0 與 j = 49）、不 clip（max_grad_norm 1e9）、SGD lr 0；advantage 全 0 與非 0 各一次：
   logged `ddpo_kl`／`reference_deviation` 逐位元相同；|loss 差| ≤ 1e-4·|loss| + 1e-9；
   |reg_term − β·ddpo_kl| ≤ 1e-3·β·ddpo_kl；grad_norm 相對差 ≤ 1e-3；每個 LoRA tensor ‖g_c − g_a‖ ≤ 1e-3‖g_a‖ + 1e-12。
3. `reference_term` 不存在時 `ddpo_update_reg`／`nft_update_reg` 與正式 update 逐位元相同；NFT 全部 c_k = 1e-4 時也
   逐位元相同。
4. NFT profile：policy 梯度精確為 0 的設定下（old = current、advantage 0），梯度 = Σ c_j ∇deviation / (G n)，
   相對 ≤ 1e-5。（此項的比較對象已依 §10 修正；容差不變。）
5. 3 輪 fake-policy 訓練：(c) 與 (a) 每輪 `ddpo_kl` 相對差 ≤ 1e-3，第 3 輪 LoRA 每個 tensor
   ‖θ_c − θ_a‖ ≤ 1e-3 ‖θ_a − θ_0‖。
6. 回歸：所有既有 YAML 的 resolved train 設定、train fingerprint、expected counts 與 base commit b1ba8eb 逐位元相同
   （`tests/data/xreg_baseline_resolution.json`）。

## 5. 依賴與 GPU 預算

| ID | 類型 | 估計 (min) | controller minutes | 依賴 |
|---|---|---|---|---|
| `P2X_REG_smoke` | train_variant variants（SMOKE） | 25 | 75 | after XS_smoke_train, X00_devset；after_ended P3X_TEST_R0/R1/R2_s44（lane-0 barrier） |
| (a)(b)(c) | train_variant DDPO | 各 42 | 各 126 | after XS_smoke_train, X00_devset, P2X_REG_smoke |
| (d)(e) | train_variant NFT | 各 40 | 各 120 | 同上 |
| `P2X_REG_ckpt_diag` | reg_ckpt_diag（ANALYSIS ONLY） | 30 | 90 | after P2X_REG_smoke；after_ended 五個 arm |

單 seed 合計約 4.4 GPU-h（估計 261 min）。依 §7 觸發的複驗最多 2 組 × 2 arms × 2 seeds ≈ 5.5 GPU-h。
估計來源：5090 上 P2_DDPO_kl02 2381 s、P2_VAR_nft_formal_s42_5090_rep2 2300 s（含 EVD）。

Smoke 內容：5 個 3 輪 variant（ddpo_mse、ddpo_wmse、ddpo_formal、nft_wmse、nft_formal），每個做 checkpoint restore
測試；檢查 `reg_columns_consistent`、ddpo_wmse 每輪 `reg_equiv_kl_parity`（真 bf16 DiT 上 reg_term = β·KL，相對
1e-3，另有 1e-12 絕對下限：第 1 輪 adapter 等於 reference，KL 與 MSE 皆精確為 0）、VRAM 上限 15 GB；最後在 5 個 sub-run 的第 3 輪 checkpoint 上跑 reg_ckpt_diag（1 prompt），所有 diag gate 須過。

## 6. Checkpoint 診斷 `P2X_REG_ckpt_diag`（ANALYSIS ONLY，不訓練）

- Targets：五個 arm；round 50/100/150/200（20 個 checkpoint）。checkpoint code record 須與 runtime trainer record
  同檔案集合，且除 orchestration（train.py、ext/train_variant.py、ext/estimators.py、ext/sampling.py）外逐檔相同。
- 共同 bank（OFF-POLICY）：正式 train 順序前 4 個 prompt，每個 4 條 Base（reference adapter）Flow-SDE 軌跡，B3 seeds
  `seed_for("expr4_b3_fixed", sample_id, k)`、M3 分數、正式 group advantage；NFT forward noise 用 B3 noise key。
  每個 prompt 覆蓋完整 grid 一次（index j 給 clip j mod 4），每 checkpoint 200 個 pair，係數平均精確等於 grid 平均。
- 每 pair：DDPO target 算 PPO surrogate（old := current）、SDE-state MSE 與 KL 的梯度，及 forward-noised MSE 值；
  NFT target 算 nft_loss（c = 0，checkpoint 的 old adapter）與 forward-noised MSE 的梯度，及 SDE-state MSE／KL 值。
- 形狀（各方法自己的 matched 平均）：DDPO 常數 4.428e-3 vs 0.04·w_j；NFT 常數 1e-4 vs 1e-4·w_j/w̄。
- 紀錄：matched gradient ratio ‖g_reg‖/‖g_pol‖（每 prompt、pooled）、cosine（policy vs 各形狀、常數 vs profile）、
  5 個 t-band 的分解、每 prompt 的真 AdamW step（restored moments、clip、step）在 g_pol、g_pol + 常數、g_pol + profile
  三種梯度下的位移與 ‖d_s − d_0‖/‖d_0‖、AdamW 解析分解；drift（LoRA 到 reference 的距離、MSE_sde、KL、MSE_fwd）。
- Gate：每個 AdamW 解析誤差 ≤ 1e-3；每 checkpoint |Σ KL − Σ w MSE_sde| / |Σ w MSE_sde| ≤ 1e-3；DDPO target 的
  pooled 梯度 parity ‖Σ g_KL − Σ w g_MSE‖ / ‖Σ w g_MSE‖ ≤ 1e-3；counts == expected。缺 target 時其餘照跑，item FAIL
  並保留部分輸出。診斷結果不進 §7 的複驗 gate。

## 7. 機械 gate（只依 s42 結果；數值來源全部是既有、已審查的程式）

**定義（沿用 `PHASE2_W25R_PREREG.md` §1，未改）：** FAD = D100 `set_metrics.json` 的 `fad`；M̄3 = D100 100 首 per-clip
M3 平均；GQ = 對同卡 Base `X01_cfg_1v7` 的 prompt 配對 bootstrap 95% CI 判定（`quality(metrics, strict=True)` 與
`independent_gain()`，default_rng(42)、4000 次、FAD 前 1000 次重算）。D(X) = arm X 的 training_log
`reference_deviation` 在第 181–200 輪的平均（DDPO 三臂都記錄精確 KL；NFT 兩臂都記錄 forward-noised velocity MSE，
同一量）。所有不等式為嚴格、取絕對差。

**G0 smoke：** `P2X_REG_smoke` 非 PASS → 五個 arm 都不執行（controller `after`）。

**G1 實作等價（(c) vs (a)）：** (c) 的每輪 `reg_equiv_kl_parity` 必須成立（否則 (c) 由 verify_run 判 FAIL）。若
(c) 經 controller retry 後非 PASS（含 EVD），或 |FAD(c) − FAD(a)| > 4.4、或 |M̄3(c) − M̄3(a)| > 0.80、或
GQ(c) ≠ GQ(a)，則判 **HOLD**：DDPO 配對（(b) vs (a)）不解讀、
不複驗，直到找出原因。門檻 4.4／0.80 即既有 25o/25r 的同設定重跑變異門檻。

**G2 複驗條件**（配對 P_DDPO = ((b), (a))、P_NFT = ((e), (d))，以 X 表 ablation、N 表對照）：
前提 X 與 N 皆 PASS（含 EVD），且 P_DDPO 另需 G1 非 HOLD。以下任一成立即對 X 與 N 各加 s43、s44（共 4 個 run，
YAML 只改 seed，id 為 `P2X_REG_<arm>_s43/_s44`，之後另行撰寫與審查）：

- T1：|FAD(X) − FAD(N)| > 4.4；
- T2：|M̄3(X) − M̄3(N)| > 0.80；
- T3：GQ(X vs X01_cfg_1v7) ≠ GQ(N vs X01_cfg_1v7)；
- T4：D(X)/D(N) ∉ [1/2, 2]（同 seed 重跑的觀察範圍：NFT 0.27–0.48，最大/最小 1.80；DDPO 1.75e-3–2.07e-3）。

都不成立 → 不複驗，報告「在預設門檻下 s42 無可測差異」（不是等價）。(c) 永不複驗。

**停止：** arm 經 controller retry 後仍 FAIL → 其配對不複驗並記錄；collapse／非有限值 guard 由既有 trainer 處理。
不新增其他 arm、seed 或 LR。

## 8. 報告內容

每個 arm：D100 M̄3、FAD、CLAP、KL-PaSST、GQ 判定、reward 與 drift 曲線（KL 或 MSE、ddpo_kl、reg_term、reg_coef_mean）；
G1、G2 每個 trigger 的數值與判定；diag 的 ratio／cosine／band／AdamW 表與 parity 誤差；所有 FAIL 與 HOLD。

## 9. 不主張的事

- 單 seed 結果不做顯著性主張；未觸發 G2 不代表等價。
- 「matched」是 uniform-grid 平均係數相同，不是有效梯度或位移相同；diag 的 ratio 才是梯度尺度的描述。
- (b) 不是 KL 正則化的 DDPO；(e) 不是 policy KL（NFT 沒有 transition density，只借用 DDPO 的係數形狀）。
- diag 的 bank 是 Base 軌跡，對訓練後 checkpoint 是 off-policy，不能當成其 on-policy 梯度。
- 本研究不比較 estimator；若 (b)／(e) 與對照有差，只能歸因於正則化形狀（在本設定、本 seed）。
- 不使用最終保留集；不更動任何既有 YAML 或正式結果。

## 10. 審查前修正紀錄（2026-12-21，任何 GPU 結果之前）

- §4.4 原寫法的測試在 lab CPU 失敗：更新梯度與單獨的 Σ c_j ∇deviation / (G n) 相對差 3.0e-5 > 1e-5。原因在測試設計，
  不在程式：old = current 且 advantage 0 時，nft_loss 的兩個 policy 分支在 `current` 上精確抵銷，但 autograd 先把
  deviation 分支加到其中一個 policy 分支、再加另一個，fp32 加總損失約 ulp(policy 分支)，相對於很小的 c_j ∇deviation
  就是 1e-5 等級。修正後的 §4.4：(a) c_j 全為 0 時梯度精確為 0；(b) 更新中每次 tnft nft_loss 呼叫收到的
  reference_coefficient 正是該 grid index 的 c_j；(c) 更新梯度等於逐 pair 手算 Σ nft_loss(c_j) / (G n) 的梯度，相對
  ≤ 1e-5（容差未改）。nft_loss 對 reference_coefficient 為線性（objective.py:35-36），所以 (b)+(c) 足以確認形狀。
- 獨立審查意見已採納：YAML 的 `parity_tolerance` 必須等於程式常數 1e-3（否則拒絕）；G1 補上 (c) 非 PASS 即 HOLD；
  `reg_equiv_kl_parity` 的 1e-12 絕對下限寫入 §5；diag 的 old log-prob 改為與 ddpo_update 相同的 grad mode。
