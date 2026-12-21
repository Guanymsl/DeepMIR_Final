# Wave 25s 預註冊：數值一致性稽核(A:reference_deviation 差異；B:B3 gradient linearity 失敗)

撰寫：2026-12-20,任何 25s 結果產生前。資料只用訓練 prompt 與既有 checkpoint／log;D100 開發集與最終保留集都不用。不新增訓練，不改任何既有 item、門檻或 gate。

**時間序(誠實紀錄)**:實作規格 `W25S_SPEC.md`(含本文件所有門檻與分類規則)寫於 13:17:09Z。之後(13:18Z 起)才查看既有 B3 bank 的 `mse_sde` 數值與 log 摘要表(本文件 §1.3)。規格的門檻與分類規則沒有因此改動。

## 1. 已確認的事實(CPU、既有 log／JSON／程式)

### 1.1 reference_deviation 的公式與量測時點

| 版本 | 位置 | 量 | 化簡方式 | 輸入 | 量測時點／dtype |
|---|---|---|---|---|---|
| NFT trainer | `tnft/objective.py` `nft_loss`(各 checkout sha 相同 ca4c737f4e) | (v_θ − v_ref)² | 每個樣本對 frames × channels 取平均，再對該輪 G=4 個 clip × 該輪 timestep 取平均 | 該輪自己的 on-policy clean latent x0(一個 prompt);x_t = (1−t)x0 + tε,ε 有固定種子 | `opt.step()` 前(adapter 已更新 r−1 次);velocity 的輸入轉成 bf16、DiT 在 bf16 autocast 下計算、輸出轉回 `.float()`,相減在 fp32 |
| DDPO trainer | `algorithms/ddpo.py` | KL = (μ_θ − μ_ref)² / (2σ_j²),**同名欄位但不是同一個量** | 對 frames × channels 取平均，再對 clip × timestep 取平均 | 該輪 rollout 的 SDE 狀態 x_j | 同上 |
| DDPO 換算 | B3 文件 | KL_j = κ_j · MSE_j(v),κ_j = α_j²/(2σ_j²),例如 t=.92 時 κ = .00275 | — | — | — |
| Adaptive reference 控制器 | `ext/train_variant.py` | D̄ = 最近 `window` 輪 NFT 欄位的平均 | — | 同 NFT trainer | 同 NFT trainer |
| W25L drift 目標 δ | `PHASE2_W25L_PREREG.md` | NFT 欄位的 20 輪移動平均；δ_main = c=1 三個 seed 第 100–200 輪 MA20 中位數 6.06e-4 | — | 同 NFT trainer | 同 NFT trainer |
| 報告管線 | `stage_newwaves.py` | `drift_last` = 最後一輪的 NFT 或 DDPO 欄位(同一欄混了兩種量) | 單一輪 | — | — |
| B3 checkpoint 診斷 | `nft_checkpoint_step.py`／`ddpo_checkpoint_step.py` | `mse_sde`、`msefwd`(公式同 NFT 的逐元素平均)、`kl` | 固定 bank × 固定 grid [4,17,31,43] | 固定的 Base 軌跡 bank(不是 on-policy) | checkpoint 還原後；bf16 |

### 1.2 五個 NFT 弱 reference run(c=1e-4、LR 1e-4、200 輪、全部 RTX 5090)
- `P2_Q4_modern_base_s42`(1686)、`P2_VAR_nft_formal_s42_5090_rep2`、`_rep3`、`P2_Q4_high_weak_s43_u200`、`_s44_u200`。
- formal fingerprint 都是 6dd49a6579ea。resolved config 除了 `init_seed` 完全相同。DiT／VAE／text encoder 的 frozen hash 相同；`lora_init_sha256` 因 seed 不同而不同。
- checkpoint 在第 0／50／100／150／200 輪(`state.pt` + `META.json`)。
- s42 的三個 run(加上 `R03_nft_rep5090`)是同一個 seed,軌跡幾乎相同。它們等同於 **一個 seed**,不是三個獨立重複。

### 1.3 規格寫定後才看的摘要(不影響門檻)
- log(逐輪、單一 prompt、on-policy)的摘要見 `NUMERICAL_AUDIT_2026-12-20.md` 表 A2。重點：
  - s43 在第 191 輪達到 .66,結束時 MA20 為 .097;最後一輪的 .0057 是單輪低點。
  - 第 101–200 輪的中位數：s42 各 run .0057–.0070,s43 .0106,s44 .0036。
- 既有 B3 bank(固定 Base 軌跡)在第 200 輪的 `mse_sde`:s42(R03).0316、s43 .0234、s44 .0130。LoRA 參數距離 8.36／8.01／5.68。

### 1.4 B3 gradient linearity(`P2_B3_DDPO_s42_R04` 正式 FAIL,.1069 > .05)
- 所有 B3 item 在 c=0 時誤差恰為 0。c>0 時約 .011–.018,而且與 c 無關。沒有 gradient clipping(s=1.00),也沒有 PPO clipping。
- 只有一格失敗:R04 第 200 輪、`e4_train_066`、c=4。該格 |g_pol| 是其他格的 15 倍，逐 clip KL 梯度抵消比 2.5(其他格 1.0–1.4)。
- CPU toy(殘差 MLP、fp32 LoRA、bf16 autocast)重現了基線特徵：fp32 誤差約 6e-7;bf16 在 c=0 恰為 0,c>0 時約 5e-3 且不隨 c 改變。**toy 沒有重現失敗格的 10 倍放大。**

## 2. 問題
- A:s42 與 s43/s44 的 reference_deviation 差兩個數量級，原因是 logging bug、指標定義或量測分布，還是真實的訓練行為差異？
- B:R04 那一格的 .107,是診斷程式的數值問題(bf16 autocast 下，一次 backward 對 L_pol + c·L_kl 不等於分開 backward 再相加)，還是 decomposition 或 replay 的邏輯錯誤？

## 3. Items(全部是新 ID)

| id | 型別 | lane／卡 | priority | 估計／上限(分鐘) | after |
|---|---|---|---|---|---|
| `P2_NUMA_refdev_unified` | refdev_unified | 1／5070 Ti | 85 | 30／75 | — |
| `P2_NUMB_b3lin_replay` | b3_linearity_replay | 1／5070 Ti | 86 | 20／60 | — |
| `P2_NUMB_b3lin_gate` | collect,mode `b3_numerical` | 1 | 87 | 3／10 | `P2_NUMB_b3lin_replay` |
| `P2_B3FP32_DDPO_s42_R04` | ddpo_checkpoint_step + `compute_precision: fp32` | 0／5090 | 140 | 15／45 | `P2_NUMB_b3lin_gate` |

lane 1 的 85–87 排在 4 個 Rubric LOO 臂(81–84)之後、`P2_DDPO_b02_s46`(109)之前，不阻塞 25q、25r、matched LR、v1。lane 0 的 140 排在所有已排隊 item 之後；若 25r gate 放行複驗，它可能在 12/21 18:00 凍結後才跑，屆時報告標 PENDING。

## 4. A:統一 drift 指標(`P2_NUMA_refdev_unified`)
- **對象**:§1.2 的 5 個 run × 第 0／50／100／150／200 輪，共 25 個 adapter 狀態。每個都要核對 META fingerprint、LoRA sha256、frozen hash,不符即 FAIL。
- **固定 bank**:
  - prompt:依固定規則從排序後的訓練 prompt id 取 K=8 個；
  - clean latent:每個 prompt 用 reference adapter、固定種子、NFT trainer 的 rollout 路徑生成一個；
  - timestep:J = 8 個 index,均勻分布在正式 NFT 會抽樣的範圍；
  - noise:每個 (prompt, j) 用固定種子的 ε。
  - 所有 run 與 checkpoint 共用同一個 bank,並記錄 sha256。
- **指標(正式 bf16 數值)**:
  - D_mean = bank × J 上逐元素 (v_θ − v_ref)² 的平均，即 log 公式套在共同輸入上；
  - D_sum = D_mean × frames × channels;
  - D_L2 = ‖v_θ − v_ref‖₂ 的平均；
  - D_rel = Σ‖Δv‖² / Σ‖v_ref‖²;
  - 逐 timestep 的 D_mean;
  - LoRA 參數距離 ‖θ − θ_ref‖₂ 與 Σ‖BA‖_F。
- **on-policy 對照**:第 150、200 輪用 checkpoint 自己生成 8 個 clip(相同 prompt、種子、路徑)，再算 D_mean_own。
- **fp32 對照**:第 100、200 輪在 bank 上用 fp32 計算(診斷內部把 decoder 轉 fp32、停用 autocast),並記錄 bf16 底噪 floor = mean (v_ref_bf16 − v_ref_fp32)²。fp32 若 OOM,記錄 unavailable,不算失敗。
- **自檢(違反即 FAIL)**:第 0 輪的 D_mean(bf16)必須恰為 0。
- **機械分類**(bf16、第 200 輪):
  - R_bank = median(三個 s42 run 的 D_mean) / max(s43, s44 的 D_mean);
  - R_own 同理，用 D_mean_own。

  | 分類 | 條件 |
  |---|---|
  | O1 TRAINING_FUNCTION_DRIFT | R_bank ≥ 10 |
  | O2 ON_POLICY_DISTRIBUTION | R_bank < 3 且 R_own ≥ 10 |
  | O3 METRIC_INCONSISTENCY | R_bank < 3 且 R_own < 3 |
  | PARTIAL | 其他 |

  - **logging 一致性(逐 run)**:第 196–200 輪 log 平均與 D_mean_own(第 200 輪)的比值在 [1/5, 5] 內 → CONSISTENT。
- **判讀**:
  - O3 加上 INCONSISTENT → 疑似 logging bug,另開調查；
  - O1 → 參數造成的函數 drift 真的不同；
  - O2 → 差異集中在 policy 自己的樣本上。這是真實的訓練行為，但不是共同輸入上的參數 drift;單輪的 on-policy 值不能拿來跨 seed 比較。

## 5. B:gradient linearity
### 5.1 機制重放(`P2_NUMB_b3lin_replay`,與正式 FAIL 同一張 5070 Ti、bf16 正式數值)
- **重放對象**:R04 第 200 輪(失敗格)與第 100 輪(對照)，以及 s42 正式 DDPO 第 200 輪(對照)。prompt 為 `e4_train_066`、`e4_train_187`,on_policy cohort 照正式 B3 重新生成，並記錄 checkpoint／cohort sha256 是否與正式 JSON 相同。
- **每格計算**:
  1. 照正式做法分開分解，得到 g_pol、g_kl;
  2. 合併分解：每個 (clip, j) 對 (L_pol + c·L_kl) 做一次 autograd.grad,再照真實更新的方式平均，得到 g_comb(c);
  3. 真實重放 `ddpo_replay(c)`,得到 post(c),c ∈ {0, .004, .02, .04, .4, 4}。
- **記錄**:
  - e_sep(正式誤差)與 e_comb = ‖s·g_comb − post‖/‖post‖;
  - 換成另兩種分母後的誤差：‖g_pol‖ + c‖g_kl‖,以及逐項 norm 總和；
  - 逐 (clip, j) 的分開與合併差異；
  - 逐 LoRA 模組的誤差分布；
  - 逐 timestep 的 KL upstream 統計(|μ−μ_ref|/σ² 的最大值與平均)；
  - policy 與 KL 的抵消比 Σ‖g_ij‖/‖Σg_ij‖。
- **完整性(違反即 FAIL)**:counts 必須符合預期；每格 c=0 的 e_sep ≤ 1e-6。

### 5.2 機械 gate(`P2_NUMB_b3lin_gate`;門檻是程式常數)
三項都成立才判為 NUMERICAL_CONFIRMED:
- **C1 重現**:失敗格重放後的 e_sep(c=4)落在正式值 .106928 的 ±20% 內(gate 讀正式 JSON,並核對它等於文件記載的常數)。
- **C2 機制**:每個重放格在每個 c 的 e_comb 都 ≤ 1e-3。
- **C3 無邏輯差異**:每個重放格 c=0 的 e_sep 都 ≤ 1e-6。

PASS → 放行 §5.3。NOT_CONFIRMED → FAIL(`scientific_gate_not_qualified`),下游永不啟動，根因維持未定(HOLD)。

### 5.3 修正版診斷(`P2_B3FP32_DDPO_s42_R04`,新 ID)
- **做法**:同一個 R04 target、checkpoint、cohort、係數階梯與所有檢查，只把 DiT 呼叫改成 fp32(decoder 轉 fp32、停用 autocast;LoRA 本來就是 fp32)。
- **不變的部分**:**tolerance 維持 .05**;其他 PASS 條件全部不變。
- **報告方式**:報告中獨立成一列「R04 fp32 修正版診斷」。它**不取代、也不改標**正式 R04 的 FAIL,也不併入 B3 主要的 bf16 分析(25q 預註冊的主要分析照原樣，R04 依 A2/C1 排除)。
- **不做的事**:不提高 tolerance,也不用 bf16 重跑 R04 來「通過」。

## 6. 不做的事
- 不改 `train.py`、`ext/train_variant.py`、`algorithms/*`、`temporal_nft/*`(trainer digest 與所有已部署 item 不變)。
- 不刪除任何原始紀錄；正式 R04 FAIL 與 log 原值都保留。
- 不事後修改任何 gate 或門檻。
- 不重新訓練模型。

## 7. GPU 時數
- lane 1 約 0.9 GPU-h(上限 2.4 h);lane 0 約 0.25 GPU-h(上限 0.75 h)。

## 8. 判讀限制
- s42 實質上只有一個 seed(同 seed 重跑的軌跡近似決定性)。
- bank 只有 8 個 prompt、1 個 clip,屬描述性結果。
- fp32 結果描述的是 fp32 數學分解；實際訓練是 bf16,兩者差距(約 1%)另行報告。
- 第 200 輪的 log 值是用更新 199 次後的 adapter 算的，checkpoint 第 200 輪是更新 200 次後的狀態。
