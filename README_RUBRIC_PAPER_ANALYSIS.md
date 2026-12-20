# DiffusionNFT 原版、Rubric 論文與本專案（Expr4）完整解析與差異對照

本文件整理三個版本的 DiffusionNFT 實作與方法論差異，說明為何本專案 `expr4` 正式 A3 並不是「loss 公式寫錯」，而是由 **Reward Model 誘因** 與 **六項訓練工程作法差異** 共同導致品質退化。

參考來源：
- **官方原版 DiffusionNFT**：Zheng et al., *DiffusionNFT: Online Diffusion Reinforcement with Forward Process* (`arXiv:2509.16117`)，官方程式碼 `NVlabs/DiffusionNFT` (`scripts/train_nft_sd3.py`, commit `cbb14f84`，已原封不動收錄於 `temporal_nft/third_party/DiffusionNFT/train_nft_sd3.py`)。
- **Rubric 論文**：*Rubric-Based Optimization for Text-to-Music Generation* (`arXiv:2610.03589v2`，附錄 §A.5、§A.7、§A.10；該論文未公開官方 repo)。
- **本專案 Expr4 正式 A3**：`expr4/configs/expr4.yaml`、`expr4/algorithms/diffusion_nft.py`、`temporal_nft/tnft/objective.py`（詳細稽核紀錄亦見 `expr4/ext/docs/NFT_OFFICIAL_RUBRIC_AUDIT.md`）。

---

## 1. 核心結論先行：公式完全等價，差異在「RM 設計」與「六項訓練作法」

1. **DiffusionNFT 目標函式逐行一致**：
   本專案 `temporal_nft/tnft/objective.py` 與 `expr4/algorithms/diffusion_nft.py` 的核心公式：
   - 隱式正／負策略速度：
     $$v^+ = \beta v_\theta + (1 - \beta) v_{\text{old}}, \qquad v^- = (1 + \beta) v_{\text{old}} - \beta v_\theta$$
   - Advantage 轉最適機率權重：
     $$r_i = \operatorname{clip}\!\left(0.5 + \frac{\operatorname{clip}(A_i, -A_{\max}, A_{\max})}{2 A_{\max}},\, 0,\, 1\right)$$
   - 自適應 detached fp64 分母（`clamp_min(1e-5)`）與參考正則化項：
     $$\mathcal{L} = \frac{A_{\max}}{\beta}\left[r_i \frac{\|x_t - t v^+ - x_0\|^2}{w^+} + (1 - r_i)\frac{\|x_t - t v^- - x_0\|^2}{w^-}\right] + c_{\text{ref}}\|v_\theta - v_{\text{ref}}\|^2$$
   以上在公式、reduction（逐元素平均）、old policy 衰減排程（`min(0.5, 0.001 * step)`）上皆與 `NVlabs/DiffusionNFT@cbb14f84` **逐行等價**。
2. **真正的差距有兩條主軸**：
   - **主軸一（Reward 端）**：Rubric 論文使用 Audio Language Model（ALM）針對每題 prompt 動態拆解出多條具體細項（rubrics，例如樂器、情緒、節奏、結構）逐項評分，天然強迫模型看懂 prompt；而本專案 `expr4` 使用單一純量 `Robust_RM (M3)`，專案 X05 在 68 題不重疊測試集已證實 M3 對 **4 kHz 低通濾波有 `+.304` 正偏誤**（但 CLAP 下降 `-.056`），且對正確 vs 錯配文字的敏感度僅 **`+0.009`**。
   - **主軸二（演算法與訓練設定端）**：本專案正式 A3 與官方／Rubric 論文之間，有 **六項關鍵訓練實務缺失**，會大幅放大梯度雜訊、參數隨機遊走與高頻退化。

---

## 2. 三版本逐項對照表（官方原版 vs Rubric 論文 vs 本專案 Expr4）

| 項目 | 官方原版 DiffusionNFT (`cbb14f84`) | Rubric 論文 (`2610.03589v2` §A.5/A.10) | 本專案 Expr4 正式 A3（修正前） | 本分支 `feat/nft-rubric-alignment`（修正後） |
|---|---|---|---|---|
| **生成骨幹** | SD3.5-M (2.5B, 影像) | ACE-Step v1 (3.5B, 音樂) | ACE-Step 1.5 Base (音樂) | ACE-Step 1.5 Base（相容所有設定） |
| **Reward Model** | GenEval / PickScore 等影像 RM | **ALM Rubric**（依 prompt 動態條列評分，範圍 $[0,1]$） | **M3 (`Robust_RM`)**（單一純量；低通偏誤 `+.304`、文字敏感 `+0.009`） | M3（另新增可選 `prompt_contrastive` 與既有 `reward_correction`） |
| **核心 Loss & $v^\pm$** | `A_max/β · [r L+ + (1−r) L−] + c·‖v−v_ref‖²` | 同式（$\beta=1, A_{\max}=5$） | **完全一致** | **完全一致**（`tnft/objective.py` 未改） |
| **每輪 Prompt 數 × Group $G$** | `48 prompts × 24 = 1,152` clips/step | **`8 prompts × 4 = 32` clips/step** | **`1 prompt × 4 = 4` clips/step** | **可設 `prompts_per_round: 8` × `group_size: 4`** |
| **Advantage 正規化** | 各 prompt 組內置中 ÷ **全 epoch 1,152 樣本 global std** | 各 prompt 組內置中 ÷ **batch-wide std $\sigma_r$（32 樣本）** | 單一 prompt 組內 4 樣本母體 std（$|A|\le\sqrt{3}$） | **支援 `advantage: batch_std`（`raw` / `prompt_centered`）** |
| **訓練 Timestep 覆蓋率** | 99%（10 步取 9） | **99%（40 步取 39）** | **8%（50 步只取 4）** | **可設 `acestep.steps: 40` + `train_timesteps_per_sample: 39`** |
| **每次 Step 累積項數** | `1,152 × 9 = 10,368` 項 | **`32 × 39 = 1,248` 項** | **`4 × 4 = 16` 項**（少 78 倍！） | **`32 × 39 = 1,248` 項** |
| **Timestep 分布 (`shift`)** | SD3 `shift = 3.0`（70–75% 在 $t>0.5$） | ACE-Step v1 預設 `shift = 3.0`（~75% 在 $t>0.5$） | `shift = 1.0` 均勻網格（僅 50% 在 $t>0.5$） | **可設 `acestep.shift: 3.0`** |
| **Adapter Weight EMA** | 有：`min((1+s)/(10+s), 0.9)`，**評估與存檔皆用 EMA** | **有**（§A.10 明載使用 adapter EMA） | **無**（直接評估最後一步 raw 權重） | **完整實作 `ema: {decay: 0.9, use_for_eval: true}`** |
| **參考正則化 $c_{\text{ref}}$ ($\beta_{\text{KL}}$)** | `1e-4` | **`1e-3`**（官方 10 倍） | `1e-4`（B3 證實僅佔政策梯度 ~0.015%） | **支援 `nft.reference_coefficient: 1e-3` + `abort_reference_deviation`** |
| **訓練步數預算 (`rounds`)** | 1k–1.6k steps | **固定 125 updates**（§A.7 指出 >50–100 步後開始退化） | **200 輪**（同等樣本下更新步數是 Rubric 的 8 倍） | **預設 `rounds: 125`**（checkpoints `0/50/100/125`） |
| **LoRA 規模與初始化** | `r=32, α=64`（$\alpha/r=2$），**Gaussian $\mathcal{N}(0, 1/r^2)$** | **`r=32, α=64`，Gaussian 初始化** | `r=8, α=8`（$\alpha/r=1$），PEFT 預設 `kaiming_uniform` | **支援 `lora.r: 32`, `lora.alpha: 64`, `lora.init: gaussian`** |
| **LR / Precision / WD** | `lr=3e-4`, fp16+GradScaler, `wd=1e-4` | **`lr=3e-4`, `fp32`** | `lr=1e-4`, `bf16_autocast`, `wd=0.01` | **全部支援覆寫（並提供 1.5 安全版 `lr=1e-4`）** |
| **音訊長度 / Sampler** | 影像 512² / DPM2 10 步 | 30 s（屬性任務 15 s）/ DPM-solver 40 步 | 10 s / stock Euler ODE 50 步 | 維持 10 s / Euler（`steps` 與 `shift` 可調） |

---

## 3. 六項缺失作法背後的機制解析

### (1) 多 Prompt Batch（8×4）＋ Batch-Wide Std 正規化
- **原本的問題**：`expr4` 每輪只看 1 個 prompt、4 首 clip，並用該 4 首自己的標準差做正規化。這造成兩個致命後果：
  1. **每步只有 `4 × 4 = 16` 個 `(clip, t)` 項**（Rubric 是 `1,248` 項），梯度訊雜比（SNR）極低；搭配 AdamW 會把雜訊梯度也正規化到固定步長，導致參數做隨機遊走、直接拉壞 FAD 與 KL-PaSST。
  2. **強行放大無意義的微弱差距**：即使某個 prompt 的 4 首音樂品質幾乎一樣，組內 std 很小，除以組內 std 後仍會硬把最高與最低拉到 $\pm\sqrt{3}$，把 RM 的細微頻譜偏誤或隨機雜訊以「滿額強度」推進更新。
- **Rubric 的解法**：每次更新同時抽 `8` 個 prompt（共 32 首），每個 prompt 內部先減去各自平均（保留同題比較），再統一除以**整批 32 首的標準差 $\sigma_r$**（包含跨 prompt 變異）。組內差距小的題目會得到接近 $0$ 的 $|A|$（$r \approx 0.5$，自然拉回 $v_{\text{old}}$ 保持穩定），只有真正差距明確的題目才推動策略更新。

### (2) 高 Timestep 覆蓋率（99%）＋ `shift = 3.0` 重壓大 $t$
- **原本的問題**：每首只隨機抽 `4/50`（8%）個 timestep，抽樣變異大；且 `shift = 1.0` 的均勻網格有一半權重落在小 $t$（$t < 0.5$）。在 Rectified Flow 中，**大 $t$ 主導音樂結構與語意（對應 prompt）**，而**小 $t$ 主導高頻紋理與細節**。過多更新壓在小 $t$ 上，加上 M3 偏好低通，極易破壞高頻頻譜（造成 centroid 從 ~1,755 Hz 暴跌至 ~600 Hz）。
- **Rubric 的解法**：訓練覆蓋 99% 取樣步（39/40），並使用 `shift = 3.0` 時間網格（$t_s = \frac{3t}{1 + 2t}$），讓 **~75% 的訓練步集中在 $t > 0.5$**，降低梯度變異並把容量優先分配給整體音樂結構。

### (3) Adapter Weight EMA（評估與存檔使用移動平均權重）
- **原本的問題**：`expr4` 雖然維護了 `old_state` 用於 rollout，但驗證與最終測試直接抓最後一步的 raw LoRA 權重，單步雜訊與最後幾輪的震盪會直接反映在評估分數上。
- **官方／Rubric 的解法**：維護獨立的 Adapter EMA（warm-up 衰減 $d_s = \min(\frac{1+s}{10+s}, 0.9)$），把近十步權重平滑平均後用於驗證、checkpoint 存檔與最終 EVD 評估。

### (4) 參考正則化 $c_{\text{ref}} = 10^{-3}$ 與偏移安全閥
- **原本的問題**：B3 跨 seed 梯度分解證實，formal `c_ref = 1e-4` 的參考梯度僅佔政策梯度的 **~0.015%**，幾乎沒有任何拉回作用。
- **Rubric 與本分支的解法**：提升至 `1e-3`（並支援自由調整或沿用既有 `adaptive_reference` 控制器），同時加上 `abort_reference_deviation` 安全閥（沿用 `temporal_nft` R2 建議：連 5 輪平均 `reference_deviation > 0.05` 即中止），避免在 ACE-Step 1.5 上發生無預警崩潰。

### (5) 較短且事先固定的停止預算（125 updates）
- Rubric 論文附錄 §A.7 明確展示：在多數任務上，品質曲線於 **50–100 updates** 見頂，超過 100–125 updates 後開始出現 reward hacking 與品質下降。`expr4` 跑 200 輪（且每輪只看 1 個 prompt，更新步數密度高 8 倍），遠超過安全窗口。

### (6) LoRA 規模（`r=32, α=64`）、Gaussian 初始化、`fp32` 與 `weight_decay`
- Rubric 與官方原版皆採 `r=32, α=64`（有效縮放 $\alpha/r = 2$，為 `expr4` 的 2 倍）與 Gaussian 初始化 $A \sim \mathcal{N}(0, (1/r)^2)$（`r=32` 時 std = `0.03125`，約為 `kaiming_uniform` 的 2–3 倍）及 `fp32` 精度。
- **關鍵警示（見 `temporal_nft` R2 歷史紀錄與本分支實測）**：在 ACE-Step 1.5 上，將 `r=32/α=64` 疊加 `lr=3e-4` 會讓參考偏移速度加快 **~10 倍**，因此本分支同時提供「嚴格論文版（`lr=3e-4`）」與「ACE-Step 1.5 安全版（`lr=1e-4`）」兩份 YAML。

---

## 4. 為什麼「單靠改寫 Prompt 文字」救不了 M3 的問題？

實務上常會直覺想：「如果在訓練 prompt 強制加上 *bright highs, crisp treble, follow prompt strictly*，能不能阻止低通塌陷或強迫 RM 看 prompt？」

從數學與本專案實測來看，**不行**：
1. **M3 內部幾乎不看文字**：X05 顯示 M3 對正確 vs 錯配文字的分數差僅 `+0.009`，多寫文字不會改變 M3 的打分依據。
2. **群組相對優勢會抵消 Prompt 偏移**：同一個 prompt 的 $G=4$ 首全部共享相同的「加亮 prompt」，所以平均輸出變亮；但只要組內偶然有 1 首比較暗，M3 還是給它最高分，RL 梯度**依然穩定地往「抵消你的 prompt、把高頻壓暗」的方向更新 LoRA**。
3. **真正有效的解法在 Reward 端**：
   - **針對低通偏誤**：在 Reward 端加入頻譜約束（如 `reward_correction` / SpectralGuard）。
   - **針對不看 prompt＋低通偏誤**：搭配具文字敏感度的 RM（例如 `M3 + CLAP`，X05 已證實 4 kHz 低通會讓 M3 `+.304` 但讓 **CLAP `-.056`**），再套用本分支實作的 **`prompt_contrastive`**（$R(x, c_b) - \alpha \cdot \frac{1}{P-1}\sum_{b'\ne b} R(x, c_{b'})$），可直接用同一批 multi-prompt batch 的其他 prompt 在零額外 rollout 成本下，從數學上抵消任何不依賴文字的頻譜偏誤 $b(x)$。
