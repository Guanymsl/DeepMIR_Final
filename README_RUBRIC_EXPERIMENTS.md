# `feat/nft-rubric-alignment` 分支：改動明細、本地驗證與受控實驗報告

本文件記錄分支 `feat/nft-rubric-alignment`（基於 `codex/expr4-phase2` `af68e29`）針對 Rubric DiffusionNFT 六項缺失作法與防 Reward Hacking 機制的完整實作、檔案索引、本地測試細節與實驗結論。

---

## 1. 本分支包含的程式碼與檔案清單

> **向後相容保證**：本分支**完全未修改** `temporal_nft/tnft/*.py`（所有 Phase 22 審查雜湊保持不變），亦未破壞既有 formal 訓練指紋（`FORMAL_FP_FULL = 6dd49a65...`）、`T33`／`DDPO dual` 指紋，以及既有的 80+ 份 `expr4/ext/experiments/*.yaml` 設定。

### 核心程式碼改動
| 檔案 | 主要改動內容 |
|---|---|
| [`expr4/algorithms/policy.py`](expr4/algorithms/policy.py) | 新增 `gaussian_lora_init(policy, seed, r)`（$A \sim \mathcal{N}(0, (1/r)^2), B=0$，保留 zero-effect check）；在 `Expr4Policy` 支援 `precision.decoder == "fp32"`（不經 bf16 autocast）；過濾傳給 `GuidedPolicy` 的 `lora.init` 鍵避免不相容。 |
| [`expr4/ext/estimators.py`](expr4/ext/estimators.py) | 新增 `batch_std(rewards_2d, mode="raw" \| "prompt_centered", eps, clip)`，實作 Rubric 論文的跨 prompt batch-wide std 正規化（組內置中、全批標準差縮放）。 |
| [`expr4/ext/train_variant.py`](expr4/ext/train_variant.py) | 在 `apply_overrides`、`expected_counts`、`ExtTrainer`、`run_evd`、`reset_policy` 補齊全部 6 項 Rubric overrides 與防 hacking hook（詳見 §2）。 |

### 實驗設定檔（可直接上實驗室 GPU 執行）
| 設定檔 | 設計重點 | 適用場景 |
|---|---|---|
| [`expr4/ext/experiments/P2_RUB_full_s42.yaml`](expr4/ext/experiments/P2_RUB_full_s42.yaml) | 嚴格對齊 Rubric 6 項（`8×4 batch_std`、`39/40 shift=3.0`、`EMA 0.9`、`c_ref=1e-3`、`125r`、`r32/α64 gaussian`、`lr=3e-4`、`fp32`、`abort_refdev 0.05/5`） | 對照論文原始超參（需 48GB+ / RTX 5090） |
| [`expr4/ext/experiments/P2_RUB_full_lr1e4_s42.yaml`](expr4/ext/experiments/P2_RUB_full_lr1e4_s42.yaml) | 同上 6 項修正，但採 ACE-Step 1.5 保守學習率 `lr=1e-4` + `bf16_autocast` + `abort_refdev 0.05/5` | **優先建議上機版**（避免 1.5 在 `lr=3e-4` 下偏移過快） |
| [`expr4/ext/experiments/P2_RUB_full_lr1e4_rc_s42.yaml`](expr4/ext/experiments/P2_RUB_full_lr1e4_rc_s42.yaml) | 在 `P2_RUB_full_lr1e4_s42` 基礎上疊加 w25i 頻譜帶修正 `reward_correction`（`log2_rolloff85 ∈ [9.7243, 12.7784], κ=1.0`） | **裸 M3 防低通塌陷組合版** |

### 測試與本地實驗腳本
| 腳本 | 用途 |
|---|---|
| [`expr4/tests/test_rubric_nft_alignment.py`](expr4/tests/test_rubric_nft_alignment.py) | 單元測試（向後相容、6 項公式與錯誤檢查）、RTX 3050 CUDA 端到端測試（含 EMA 驗證、bit-exact resume、abort guard）與 5 組基礎 A/B 對照。 |
| [`expr4/tests/local_rubric_study.py`](expr4/tests/local_rubric_study.py) | 3 種 RM 情境 × 3 seeds（`42, 43, 44`，共 39 組真實 `ExtTrainer` + `nft_loss` 訓練）完整消融與防 hacking 對照實驗。 |

---

## 2. 六項缺失作法與擴充 Hook 的實作細節

所有新功能皆為 **opt-in override**（未指定或設回 formal 預設值時完全不影響原設定與 fingerprint）：

1. **多 Prompt Batch + Batch-Wide Std**
   - Overrides：`prompts_per_round: 8`、`group_size: 4`、`advantage: batch_std`、`batch_std_mode: raw | prompt_centered`
   - 機制：每輪依序 rollout $P \times G$ 個樣本，累積全部 $P \times G \times t$ 個 microbatch 梯度後執行**單次** `clip_grad_norm_`、`optimizer.step()` 與 `update_old(r)`；於 log 新增 `prompts_per_round` 與 `batch_reward_std`。
2. **高 Timestep 覆蓋率 + Shift 網格**
   - Overrides：`acestep.steps: 40`、`acestep.shift: 3.0`、`train_timesteps_per_sample: 39`
   - 機制：`apply_overrides` 先解析 `acestep.steps` 再檢查 `train_timesteps_per_sample <= steps`；當 `steps`／`shift`／`precision` 不同於 formal（`50 / 1.0 / bf16`）時，`shared_round0()` 自動於本地產生對應 round-0 驗證（不誤用 50 步快取），`default_evd()` 亦自動帶入正確 `steps`。
3. **Adapter Weight EMA**
   - Override：`ema: {decay: 0.9, use_for_eval: true}`
   - 機制：採用官方 NVlabs warm-up 衰減 $d_s = \min(\frac{1+s}{10+s}, d_{\max})$；每次 `optimizer.step()` 後更新 CPU fp32 `ema_state`，寫入 checkpoint `ext_state["ema"]` 與 `ext_state["ema_step"]`（支援 bit-exact resume）；`validate()` 與 `run_evd()` 在 `use_for_eval=true` 時自動切換載入 EMA 權重並記錄 `ema_used: true` 與 `eval_lora_sha256`。
4. **參考正則化與偏移安全閥**
   - Overrides：`nft.reference_coefficient: 0.001`、`nft.beta: 1.0`、`abort_reference_deviation: {threshold: 0.05, window: 5}`
   - 機制：當最近 `window` 輪平均 `reference_deviation > threshold` 時丟出 `NonRetryableError` 立即安全中止。
5. **固定較短停止預算**
   - Override：`rounds: 125`、`prompt_order: repeat`（當 $R \times P > N_{\text{train}}$ 時必要），自動配置 checkpoints `[0, 50, 100, 125]`。
6. **LoRA / Precision / Weight Decay**
   - Overrides：`lora.r: 32`、`lora.alpha: 64`、`lora.init: gaussian`、`lora.target_modules`、`precision: fp32`、`weight_decay: 0.0001`。
7. **跨 Prompt 對比獎勵（防不看 Prompt 與低通 Shortcut）**
   - Override：`prompt_contrastive: {alpha: 1.0, max_negatives: null}`（限 `diffusion_nft` 且 `prompts_per_round >= 2`）
   - 機制：利用同一輪 batch 內的其他 $P-1$ 個 prompt，計算
     $$R'_{\text{contrast}}(x_{b,k}, c_b) = R(x_{b,k}, c_b) - \alpha \cdot \frac{1}{P-1}\sum_{b' \ne b} R(x_{b,k}, c_{b'})$$
     **零額外 rollout 成本**，於 log 額外記錄 `pc_match_mean`、`pc_mismatch_mean`、`pc_margin_mean` 供即時監控 RM 是否真的在看 prompt。

---

## 3. 本地測試環境與驗證範圍

- **硬體／環境**：Windows 11、`NVIDIA GeForce RTX 3050 6GB Laptop GPU`、`C:\Users\gifte\.venvs\deepmir_hw3`（`Python 3.13`, `PyTorch 2.11.0+cu128`, CUDA 可用）。
- **已在本機 100% 實跑驗證**：
  - 全部 80+ 份既有 YAML 與 formal／T33／w25i 回歸檢查。
  - `ExtTrainer`、`nft_update`、`tnft.objective.nft_loss` 在真實訓練迴圈中的梯度累積、`batch_std`、EMA 驗證與 bit-exact resume、Gaussian LoRA zero-effect check、abort guard（含 RTX 3050 CUDA 端到端測試）。
  - 合成 Rectified-Flow 條件式 LoRA 解碼器（LoRA 同時接收潛空間 `x` 與 prompt 條件 `cond`，並分低頻結構通道／高頻細節通道）上的 3 情境 × 3 seeds 受控訓練實驗。
- **尚未在本機驗證（需實驗室 RTX 5090 / 5070 Ti）**：
  - 真實 `ACE-Step 1.5 Base`（2B DiT，需 14–16+ GB VRAM）+ 真實 `Robust_RM (M3)` 的 10 秒音樂成品與 CLAP / FAD / KL-PaSST 指標。

---

## 4. 本地驗證與受控實驗結果

### 4.1 單元測試、回歸檢查與 CUDA 端到端測試（全數 PASS）
執行：
```powershell
C:\Users\gifte\.venvs\deepmir_hw3\Scripts\python.exe -u expr4\tests\test_rubric_nft_alignment.py
```
- `PASS`: 向後相容性檢查（`FORMAL_FP_FULL`、`T33_FP`、`DDPO_DUAL_FP`、全部既有 80+ YAML、`temporal_nft/tnft/*` sha256 全數一致）。
- `PASS`: 六項作法數學驗證（`batch_std`、`shift=3.0` 網格 75% 在 $t>0.5$、NVlabs EMA warm-up、Gaussian LoRA init `std ≈ 0.03125` 且 `B = 0`）。
- `PASS`: **RTX 3050 CUDA 端到端測試**（驗證 round 2 驗證採用 EMA 權重、中斷後 bit-exact resume 完整還原 `ema_state` 與 `ema_step`、`abort_reference_deviation` 正確觸發）。

### 4.2 多情境 × 3 Seeds 完整對照實驗（`local_rubric_study.py`，共 39 組真實訓練）
執行：
```powershell
C:\Users\gifte\.venvs\deepmir_hw3\Scripts\python.exe -u expr4\tests\local_rubric_study.py
```
每組指標皆扣除各自相同 `steps / shift` 的 round-0 基準（排除 ODE 離散誤差干擾），回報 3 seeds（`42, 43, 44`）平均值 ± 標準差：

#### Regime 1：乾淨 RM（無低通偏誤）— 驗證 6 項修正本身改善幅度
| Arm | ΔTrueQ（真實品質 ↑） | ΔAlign（Prompt 對齊 ↑） | ΔHF（高頻） | ΔProxy | RefDev | `|g|std`（梯度震盪 ↓） |
|---|---:|---:|---:|---:|---:|---:|
| `Baseline_Expr4` (1×4, 10% ts, shift=1, 無 EMA) | `+0.035 ± 0.018` | `+0.072 ± 0.024` | `-0.034 ± 0.010` | `+0.076` | `0.168` | `0.1005` |
| `Rubric_6Fixes` (shift=1 消融) | `+0.284 ± 0.028` | `+0.276 ± 0.020` | `+0.021 ± 0.046` | `+0.306` | `0.312` | `0.0095` |
| `Rubric_6Fixes` (無 EMA 消融) | `+0.341 ± 0.025` | `+0.325 ± 0.028` | `+0.025 ± 0.036` | `+0.301` | `0.329` | `0.0125` |
| **`Rubric_6Fixes` (完整 6 項)** | **`+0.320 ± 0.025`** | **`+0.299 ± 0.023`** | **`+0.030 ± 0.037`** | `+0.272` | `0.329` | **`0.0125`** |

- **改善重點**：在乾淨 RM 下，6-Fix Rubric 使真實品質提升 **9.1×**、Prompt 對齊提升 **4.2×**、梯度震盪降低 **8×**；且 `shift=3.0` 相較 `shift=1.0` 額外帶來 `+0.036` 品質增益。

#### Regime 2：有文字訊號＋強低通偏誤 RM（類似 `M3 + CLAP`，`align=0.6, lpf=1.2`）
| Arm | ΔTrueQ（↑） | ΔAlign（↑） | ΔHF（負=低通塌陷） | ΔProxy | RefDev | `|g|std` |
|---|---:|---:|---:|---:|---:|---:|
| `Baseline_Expr4` (1×4) | `-4.861 ± 2.237` | `-0.509 ± 0.486` | `-1.607 ± 0.502` | `+1.651` | `3.095` | `0.1511` |
| `Rubric_6Fixes` (完整 6 項，無防 hacking) | `-19.652 ± 10.950` | `-1.138 ± 0.778` | `-3.636 ± 1.338` | `+3.667` | `9.782` | `0.0249` |
| `Prompt_Text_Trick` (僅在訓練 prompt 加亮) | `-11.479 ± 6.284` | `-0.378 ± 0.305` | `-2.746 ± 0.961` | `+3.056` | `12.624` | `0.0275` |
| **`Rubric_6Fixes + PromptContrast`** | `-0.296 ± 0.737` | `-0.347 ± 0.733` | **`+0.078 ± 0.055`** | `-0.323` | `1.014` | `0.0237` |
| **`Rubric_6Fixes + SpectralGuard`** | **`+0.358 ± 0.050`** | **`+0.200 ± 0.037`** | **`+0.262 ± 0.035`** | `+0.282` | **`0.206`** | **`0.0116`** |

- **改善重點**：
  - 證實**純改 prompt 文字（`Prompt_Text_Trick`）無法阻止低通塌陷**（`ΔHF = -2.746`）。
  - 證實若 RM 有低通漏洞，**單上無保護的 6-Fix Rubric 反而會更用力 hack RM**（`ΔProxy = +3.667`，但 `ΔHF = -3.636`）。
  - **`PromptContrast`** 成功將低通塌陷完全消除（`ΔHF: -3.636 → +0.078`、`RefDev` 降 **9.6×**）。
  - **`SpectralGuard`** 封死低通下限後，真實品質反轉為全場最高 **`+0.358`**、Prompt 對齊 **`+0.200`**。

#### Regime 3：近零文字敏感度＋強低通偏誤 RM（模擬裸 M3，`align=0.02, lpf=1.2`）
| Arm | ΔTrueQ（↑） | ΔAlign（↑） | ΔHF（負=低通塌陷） | ΔProxy | RefDev | `|g|std` |
|---|---:|---:|---:|---:|---:|---:|
| `Baseline_Expr4` (1×4) | `-68.811 ± 64.707` | `-42.823 ± 57.183` | `-4.289 ± 1.739` | `+4.322` | `119.32` | `0.6277` |
| `Rubric_6Fixes` (完整 6 項) | `-175.567 ± 80.464` | `-53.050 ± 33.996` | `-10.350 ± 2.011` | `+11.329` | `119.00` | `0.1368` |
| **`Rubric_6Fixes + PromptContrast`** | **`-0.004 ± 0.039`** | **`+0.016 ± 0.048`** | **`-0.019 ± 0.048`** | `-0.000` | **`0.082`** | **`0.0027`** |
| **`Rubric_6Fixes + SpectralGuard`** | **`+0.106 ± 0.025`** | `-0.058 ± 0.009` | **`+0.303 ± 0.061`** | `+0.150` | **`0.193`** | `0.0103` |

- **改善重點**：面對幾乎不看文字的裸 M3，`PromptContrast` 把低通崩潰徹底擋下（`RefDev: 119 → 0.082`），但因裸 M3 缺乏文字訊號，模型停在 Base 附近（誠實反映其理論上限）；要真正拉升文字對齊（CLAP），必須讓 RM 具備文字訊號（例如 `M3 + CLAP` 或重訓文字敏感 RM）。

---

## 5. 實驗室 GPU 上機建議執行順序

將本分支 push 至遠端後，建議依以下順序在 RTX 5090 / 5070 Ti 實測：

```bash
# 1. 保守學習率 + 6 項 Rubric + 安全閥（優先確認 ACE-Step 1.5 穩定度）
python3 expr4/ext/run_ext.py --exp P2_RUB_full_lr1e4_s42

# 2. 保守學習率 + 6 項 Rubric + 頻譜帶修正 RC（對抗裸 M3 低通偏誤）
python3 expr4/ext/run_ext.py --exp P2_RUB_full_lr1e4_rc_s42

# 3. 嚴格對齊 Rubric 論文超參版（lr=3e-4, fp32；帶 5 輪 refdev > 0.05 安全閥）
python3 expr4/ext/run_ext.py --exp P2_RUB_full_s42
```
