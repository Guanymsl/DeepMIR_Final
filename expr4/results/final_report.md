# Expr4 最終報告：以 M3 獎勵微調 ACE-Step 1.5 Base（DDPO vs DiffusionNFT）

**結論先行**：三組都依規格在第 200 輪 checkpoint 完成。
- **A3 DiffusionNFT**：驗證集 M3 由 −0.922 升到 −0.245（+0.677），但三項客觀指標全部顯著變差：
  - CLAP −0.114 [−0.141, −0.087]
  - FAD +5.89 [4.07, 7.18]
  - KL-PaSST +0.523 [0.336, 0.712]
  - 頻譜同時崩縮：測試集頻譜重心 2167 → 632 Hz，4 kHz 以上能量比 0.032 → 0.0005。
- **A1 DDPO**：200 次更新後 M3 幾乎沒變（−0.922 → −0.928）。FAD 與 KL-PaSST 無顯著差異；CLAP 小幅但顯著下降，−0.018 [−0.029, −0.007]。
- 人評仍在等待真實回覆，Table 2 為 Pending。

本報告數字全部來自實際執行紀錄（`runs/*/STATUS.json`、`training_log.csv`、`val_m3.csv`、`eval/set_metrics.json`、`outputs/generation_manifest.csv`）。屬於推測的內容會明確標示為「推測」。

---

## 1. 完成狀態

| 項目 | 規格 | 實際 | 狀態 |
|---|---:|---:|---|
| Train prompts | 200 | 200 | 完成（鎖定） |
| Validation prompts | 20 | 20 | 完成（鎖定） |
| Test references | 100 | 100 | 完成（10.0 s，hash 已驗） |
| 人評題目（test 子集） | 20 | 20 | 完成（生成前抽出） |
| DDPO rollout 輪次 / 生成樣本 / optimizer 更新 | 200 / 800 / 200 | 200 / 800 / 200 | 完成 |
| DiffusionNFT rollout 輪次 / 生成樣本 / optimizer 更新 | 200 / 800 / 200 | 200 / 800 / 200 | 完成 |
| Checkpoint（0/50/100/150/200） | 兩組各 5 個 | 兩組各 5 個 | 完成 |
| 驗證（20 首 × 5 個 checkpoint） | 兩組 | 兩組 | 完成 |
| 正式測試音樂 | 300 | 300（0 次重試） | 完成 |
| CLAP / FAD / KL-PaSST | 3 組 | 3 組 | 完成 |
| 盲測包 | 60 首 | 60 首（20 題 × 3） | 完成 |
| 真人盲測 | — | 0 份回覆 | **等待真實人評**（Table 2、Figure 3 為 Pending） |

- **仍在執行**：無。
- **受阻**：無工程阻礙。
- **團隊待決事項**：M3 授權欄位尚未確認（gate NOT_ACCEPTED，見 §9）。

---

## 2. 資料（實際數量與篩選）

### 來源
- **Metadata**：Google MusicCaps，依 YouTube ID 分組。
- **音訊**：課程 TA 提供的 MusicCaps 壓縮檔，共 5367 首，sha256 `06784ceb…`。
  - 檔內每首已是 MusicCaps 的 10 秒片段，因此沒有再切段。
  - 原始取樣率：72 首 44.1 kHz、28 首 48 kHz。
  - 輸出為 44.1 kHz stereo PCM_16，長度恰為 10.0 s。

### 文字篩選（`expr4_filter_v1`）
- 對象是 caption 加 aspect_list，處理逐句、逐項的否定語。
- 必須有明確器樂證據，且無人聲、無非音樂內容。
- 有矛盾或不確定的一律排除。

### 排除池
以下各池整池不使用，只計數、不讀取內容：
- 先前研究的凍結 holdout：600 列。
- 先前用來選擇本實驗學習率的 prompt 池：240 列，避免洩漏。
- 先前人工聆聽的池：12 + 108 列。

### Test（100 首）
- 依固定順序（seed 42）考慮了 781 個候選。
- 剔除情況：
  - 文字篩選：661；
  - HTDemucs 人聲 stem 檢查：14；
  - 無法解碼：5；
  - 音質檢查：1。
- 被剔除的候選依原順序遞補，沒有人工挑選。
- **人聲檢查門檻**：人聲 stem 能量比，整段 ≥ 0.20 或任一 2 秒窗 ≥ 0.45 即剔除。HTDemucs 權重 sha256 `d9fa1413…`。最後被接受的 100 首中，整段最大值 0.121、平均 0.008，窗最大值 0.343。
- **組成**：
  - 未使用過的 held-out 池（reference_gradient）：62；
  - 先導測試池：1；
  - 先導驗證池：1；
  - train 側擴充：36。
- **偏離說明**：允許的 held-out 池只有 64 首合格。規格要求依 YouTube ID 分組、各組不重疊，且不得放寬器樂標準，因此改從 train 側補足 36 首。標準完全相同，見 §8。

### Train / Validation
- train 側共 2663 列，其中 436 列通過文字篩選。
- 去掉 36 個 YouTube ID 已用於 test 的列後剩 400 列。
- 依固定順序取 val 20、train 200。
- 這兩組只做文字篩選，沒有音訊人聲檢查，屬已知侷限。

### 其他
- 320 個 YouTube ID 互不重複，三組之間無重疊。
- 人評 20 題是 test 的子集，以 seed 42 在生成前抽出。
- 鎖定檔 `LOCK.json` 的 sha256 為 `9564152b…`，之後每個階段開始前都會驗證。

---

## 3. 模型與權重

### 生成器
- 模型：ACE-Step 1.5 **Base**，Hugging Face `ACE-Step/acestep-v15-base`，commit `e432212f`，MIT 授權。
- 權重：`model.safetensors` sha256 `4177f600501a6d4b…`，載入時驗證。
- 程式：ACE-Step 1.5 commit `ca1e85fe`。
- VAE 與文字編碼器（Qwen3-Embedding-0.6B）來自官方 ACE-Step 1.5 套件。
- **未使用** Turbo 或 SFT。

### 獎勵 M3
- 來源：`Guanymsl/Robust_RM` commit `087c9469`，`M3_best.pt` sha256 `07e44165…`。
- 架構：TuneJury MLP。
- 輸入特徵：
  - CLAP audio 512 維（`music_audioset_epoch_15_esc_90.14.pt`）；
  - MERT-v1-330M 最後一層時間平均 1024 維；
  - CLAP text 512 維。
- 輸入處理：
  - 解碼後的 10 秒 48 kHz stereo 音訊；
  - 依官方方式轉 mono 取平均；CLAP 路徑為 16 k → 48 k，MERT 路徑為 24 k；
  - 取前 30 秒，不做響度正規化；
  - 文字使用原始 caption。
- 執行方式：全程 eval、inference_mode，不參與最佳化，以 subprocess 伺服器呼叫官方推論程式。

### M3 健全性（smoke test 實測）
- 純噪音 −6.09，簡單和弦 −1.77，Base 生成音樂約 −0.5，順序合理。
- 同輸入重算結果相同。

### LoRA
- rank 8、α 8、dropout 0，作用在 DiT attention 的 q/k/v/o。
- 可訓練參數 5,505,024，佔全模型 2,399,377,542 的 0.23%。
- 初始化 seed 42：A 為 kaiming-uniform，B = 0。
  - smoke test 確認 B 全為 0。
  - 開關 adapter 的 velocity 差與波形差都是 0。
- 其餘權重凍結：
  - DiT、VAE、文字編碼器的雜湊在訓練前後相同；
  - 非 LoRA 參數的 `requires_grad` 數為 0（修正經過見 §8）。
- 兩組從同一份 Base、同一份 LoRA 初始化出發，訓練設定指紋相同（`6dd49a65…`），差別只在演算法與學習率。

---

## 4. 演算法適配與超參數

### 兩組共用

- **生成設定**：
  - 50 步，shift 1.0，guidance 1.0（關閉 CFG）；
  - 歌詞 `[Instrumental]`，instrumental = True；
  - 10.0 s、48 kHz stereo；
  - 關閉 LM planner，caption 原樣送入 DiT。
- **最佳化器**：AdamW（β 0.9/0.999，ε 1e-8，weight decay 0.01），固定學習率，gradient clip 1.0。
  - 學習率：A1 6e-4，A3 1e-4（規格指定）。
- **訓練排程**：
  - 每輪 1 個 prompt、G = 4，總計 200 輪；train prompt 依同一份洗牌順序，每個只用一次；
  - rollout seed 與訓練時間步兩組共用同一張表；
  - 每個 clip 訓練 50 步中的 4 步，每輪只做一次 `optimizer.step()`。
- **實際計數**：
  - 兩組各為 200 次 optimizer step、3200 次 backward；
  - skipped 0；
  - 零變異群組 0 輪。
- **組內 advantage**：`A_i = (R_i − mean R) / (std_pop R + 1e-4)`。
- **原始 reward 與實際進入 loss 的值**：都逐輪記錄在 `training_logs.csv`。

### A1 DDPO
- **Rollout**：使用 Flow-GRPO 的 Flow-SDE（噪音係數 a = 0.7），在**當前** LoRA 下取樣，屬 on-policy。轉移為高斯 `x' = μ + σε`，log-prob 為 `log N(x'; μ, σ²I)`，μ、σ 的公式見 `METHODS.md` §4。
- **Loss**：`mean[max(−A·ρ, −A·clip(ρ, 1±1e-4)) + 0.04·KL]`。
  - 只有一個 inner epoch，因此 ρ = 1，梯度等於 DDPO 的 score-function 估計 `−A·∇log p_θ`。
  - KL 項以初始 LoRA 為參考，係數 β = 0.04。
- **與 DDPO 原論文的差異**：
  - ACE-Step 是 flow 模型，所以用 Flow-SDE 取代 DDIM η = 1；
  - 加入 KL 項；
  - 每個 clip 只訓練 4 個時間步。
- **Log-prob 重算檢查**（事先宣告的規則：差 > 1e-2 記錄，> 5e-2 中止）：
  - 實測逐元素最大差 0.0033，記錄事件 0 次；
  - 時間網格與 σ 完全一致；
  - 診斷量「平均差 / σ」最大 0.61。這個量只做監測，不進入 loss，因為比率使用重算後的 log p_old。

### A3 DiffusionNFT
沿用官方 NVlabs 實作（commit `cbb14f84`，`train_nft_sd3.py`）的目標函數：
- **Rollout**：在舊策略 θ_old 下用標準 Euler ODE 取樣，快取乾淨 latent x₀。
- **Reward 轉換**：`r = clamp(0.5 + clip(A, −5, 5)/10, 0, 1)`。
- **前向加噪**：`x_t = (1−t)x₀ + tε`。
- **隱式正負策略**：
  - `v⁺ = β v_θ + (1−β) v_old`
  - `v⁻ = (1+β) v_old − β v_θ`
  - β = 1。
- **Loss**：`(A_max/β)·mean[r‖x_t − t v⁺ − x₀‖²/w⁺ + (1−r)‖x_t − t v⁻ − x₀‖²/w⁻] + 1e-4·‖v_θ − v_ref‖²`。
  - w 為官方的自適應權重；A_max = 5。
- **舊策略更新**：`θ_old ← d·θ_old + (1−d)·θ`，其中 `d = min(0.5, 0.001·round)`。
- **評估**：使用當前 θ，而非 θ_old。
- **時間慣例**：ACE-Step 與 SD3 相同（t = 1 為噪音，目標 `v = ε − x₀`），因此不需要變數轉換。

### 驗證與測試生成
- **驗證**：第 0/50/100/150/200 輪各生成 20 個 val prompt × 1 首，seed 在各輪、各方法間相同。
  - 第 0 輪是 Base 本身，只生成一次，兩組共用。
- **測試生成**：100 個 test prompt × 3 組，每題一個 seed、三組共用。
  - sampler、步數、guidance、輸入與推論流程完全相同，使用標準 Euler ODE。
  - A1、A3 一律載入第 200 輪 checkpoint，checkpoint sha256 必須與訓練紀錄一致：
    - DDPO `bd2a8350…`
    - NFT `12ccf16a…`
  - 沒有挑歌、reranking 或修復，技術失敗重試 0 次。
- **峰值正規化**：ACE-Step 官方輸出流程會把每首的峰值正規化到 −1 dBFS。
  - 這一步同樣套用在 rollout、驗證與測試的所有音訊上，各組一致。
  - 我們沒有再加任何處理。

---

## 5. 計算資源（實測）

| 階段 | GPU | Slurm Job | 時間 | 峰值 VRAM | 峰值 RAM |
|---|---|---|---|---|---|
| Reference 特徵快取 | RTX 5090 | 1551 | 19.5 s | 0.8 GB（CLAP） | ≥ 0.6 GB（每 15 秒取樣，只取到開頭） |
| 生成 smoke | RTX 5090 | 1552 | 84 s | 7.8 GB | 8.7 GB |
| 訓練 smoke（失敗 → 修正 → 重跑） | RTX 5070 Ti | 1553 / 1555 | 212 s / 173 s | 7.8 GB | 6.3 GB |
| **DDPO 正式訓練**（含驗證） | RTX 5070 Ti | 1556 | 2341 s（39.0 min），9.9 s/輪 | trainer 7.14 GB；全卡 10.9 GB（含 M3 伺服器） | 5.95 GB |
| **DiffusionNFT 正式訓練**（含驗證） | RTX 5070 Ti | 1557 | 2101 s（35.0 min），8.9–9.0 s/輪 | trainer 7.14 GB；全卡 10.9 GB | 5.73 GB |
| 測試生成：Base / DDPO / NFT | RTX 5090 | 1554 / 1558 / 1559 | 155.0 / 159.4 / 155.8 s（各 100 首） | 7.83 GB | 2.6 GB |
| 評估（CLAP + VGGish + PaSST） | RTX 5090 | 1560 | 58 s | < 1 GB | — |
| 盲測包 / 圖表 | RTX 5090 節點（CPU 工作） | 1561 / 1562 | 4 s / 3 s | — | — |

- 兩組訓練在**同一型號** GPU（RTX 5070 Ti）上依序執行。
- 全部 300 首測試音樂在**同一型號** GPU（RTX 5090）上生成。
- 同 seed 重生成一首的最大差值為 0.0，三組皆同。
- 不同 GPU 型號的牆鐘時間不可當作演算法性質比較。

---

## 6. 評估器設定

- **CLAP ↑**
  - checkpoint：`music_audioset_epoch_15_esc_90.14.pt`（sha256 `fae3e9c0…`，HTSAT-base，無 fusion，與 HW3 相同）；
  - 48 kHz；
  - 分數：音訊與**原始 caption** 的 L2 正規化 embedding 取 cosine，不乘 100；
  - 先逐首計算，再取 100 首平均。
- **FAD ↓**
  - 模型：VGGish（`vggish-10086976.pth`），16 kHz，128 維；
  - 每組把 100 首共 1000 個 frame 合併，與同一組 100 首 reference 計算一個 set-level Fréchet distance；
  - 結果與 scipy `sqrtm` 一致；共變異矩陣滿秩、數值有限；
  - 95% CI 以對 prompt 做 1000 次 bootstrap 估計。
- **KL-PaSST ↓**
  - checkpoint：`passt-s-f128-p16-s10-ap.476-swa`，32 kHz，527 類；
  - 方向：KL(softmax(reference) ‖ softmax(generated))，與 av-benchmark 的 `kl_softmax` 相同；
  - 每題與自己的 reference 比較，再取 100 題平均。
- **共用前處理**：轉 mono、去直流、torchaudio sinc 重取樣、固定 10 s。原始 WAV 不修改。
- **參考值**：
  - 真實 reference 對 caption 的 CLAP 為 0.331；
  - 兩半各 50 首 reference 互算的 FAD 為 5.01 ± 0.47，可視為 100 首規模下的噪音底。

---

## 7. 結果

### Table 1 — Objective Evaluation on MusicCaps（100 首；括號為 95% CI）

| Model | CLAP ↑ | FAD ↓ | KL-PaSST ↓ |
|---|---:|---:|---:|
| ACE-Step 1.5 Base | **0.2486** [0.2225, 0.2737] | 6.34 [5.41, 9.48] | 1.520 [1.284, 1.793] |
| + DDPO (M3) | 0.2306 [0.2043, 0.2569] | **6.29** [5.28, 9.41] | **1.504** [1.284, 1.749] |
| + DiffusionNFT (M3) | 0.1350 [0.1116, 0.1591] | 12.23 [10.08, 15.77] | 2.043 [1.725, 2.391] |

粗體為未四捨五入數值的最佳者。DDPO 在 FAD 與 KL-PaSST 的「最佳」與 Base 之間差異不顯著，見下表。

### 相對 A0 的配對差（同題配對；FAD 為對 prompt bootstrap）

| 比較 | ΔCLAP | ΔFAD | ΔKL-PaSST |
|---|---:|---:|---:|
| DDPO − Base | −0.0179 [−0.0291, −0.0074]（36% 題目變好） | −0.05 [−0.29, +0.18] | −0.016 [−0.101, +0.057] |
| NFT − Base | −0.1136 [−0.1409, −0.0866]（16% 題目變好） | +5.89 [+4.07, +7.18] | +0.523 [+0.336, +0.712] |

### Table 2 — Human Blind Evaluation

全部為 **Pending**。尚未收到任何真實回覆，不做模擬。Figure 3 要等收到真實回覆後才會產生，目前沒有這張圖。

### 驗證集 M3（20 首，平均）

| 輪次 | 0（Base） | 50 | 100 | 150 | 200 |
|---|---:|---:|---:|---:|---:|
| DDPO | −0.922 | −0.911 | −0.898 | −0.880 | −0.928 |
| DiffusionNFT | −0.922 | −0.884 | −0.562 | −0.127 | −0.245 |

### 訓練 reward（每 25 輪平均的原始 M3；|g| 為 clip 前的梯度範數）

| 輪次 | DDPO R | DDPO \|g\| 中位數 | NFT R | NFT \|g\| 中位數（最大） |
|---|---:|---:|---:|---:|
| 1–25 | −0.978 | 0.0008 | −0.790 | 0.008（0.034） |
| 76–100 | −0.914 | 0.0015 | −0.626 | 0.015（0.136） |
| 126–150 | −0.989 | 0.0021 | −0.203 | 0.020（0.076） |
| 151–175 | −0.948 | 0.0016 | **+0.166** | 0.035（0.289） |
| 176–200 | −0.834 | 0.0014 | −0.300（組內 sd 1.02） | **0.140（3.92）** |

### 驗證集 CLAP（20 首，平均；規格 §4 的監測項目）

| 輪次 | 0（Base） | 50 | 100 | 150 | 200 |
|---|---:|---:|---:|---:|---:|
| DDPO | 0.258 | 0.255 | 0.260 | 0.251 | 0.234 |
| DiffusionNFT | 0.258 | 0.264 | 0.271 | 0.244 | 0.161 |

- 計算方式與 Table 1 的 CLAP 完全相同（同一 checkpoint、前處理與評分）。
- 這組數字在正式流程結束後，以 CPU 補算，逐首結果在 `results/val_clap.csv`，腳本為 `expr4/tools_val_clap.py`。
- 流程本身漏了這項監測，是事後發現並補上的。
- NFT 的驗證 CLAP 在第 150 輪前大致持平，第 150 → 200 輪由 0.244 掉到 0.161，與上述晚期不穩定同一段。

完整曲線見 Figure 1（`figure1_training_reward.png/pdf`），客觀指標長條圖見 Figure 2（`figure2_objective.png/pdf`）。

### 頻寬與其他異常（診斷，不列入主表）

| 集合 | 頻譜重心 Hz | rolloff85 Hz | > 4 kHz 能量比 | 30 dB 頻寬 Hz |
|---|---:|---:|---:|---:|
| Test reference | 1996 | 3828 | 0.0318 | 5798 |
| Test Base | 2167 | 4094 | 0.0318 | 5562 |
| Test DDPO | 2214 | 4205 | 0.0363 | 6112 |
| Test NFT | **632** | **868** | **0.0005** | **1697** |
| Val NFT 第 0 / 50 / 100 / 150 / 200 輪 | 1645 / 1617 / 1370 / 900 / 581 | — | 0.0072 → 0.0001 | 4523 → 1702 |
| Val DDPO 第 0 → 200 輪 | 1645 → 1703 | — | 0.0072 → 0.0090 | 4523 → 5079 |

- **NFT 晚期不穩定**：
  - 第 176–200 輪，梯度範數中位數 0.140：是第 151–175 輪的 3.9 倍、第 76–100 輪的 9.5 倍、第 1–25 輪的 17 倍（實際更新受 clip 1.0 限制）；
  - 訓練 reward 由 +0.166 回落到 −0.300，組內變異加倍；
  - 對參考模型的偏離 ‖v_θ − v_ref‖²：警示門檻 0.05 是針對 20 輪平均，第 200 輪的 20 輪平均為 0.309，第 196–200 輪都觸發警示；單輪值在第 200 輪最高，為 1.565；
  - 驗證 M3 由第 150 輪的 −0.127 回落到第 200 輪的 −0.245。
- **依規格比較第 200 輪**：沒有改用較好的第 150 輪，也沒有提前停止。舊研究那條未校準的絕對頻寬停止條件沒有沿用，頻譜只作診斷。
- **DDPO**：對參考模型的 KL 最大 0.0104、最後 0.0003，沒有觸發任何警示。

### 可測量結果與推測的區分

**可測量**
- DiffusionNFT 在這個設定下確實大幅提高 M3：驗證集 +0.677，訓練 reward 也上升。
- 同時 CLAP、FAD、KL-PaSST 三項都顯著變差，輸出頻寬大幅縮減，到 600 Hz 左右的頻譜重心。
- DDPO 在 200 次更新內，M3 與三項指標都幾乎沒有改變，只有 CLAP 小幅下降。

**推測**（未在本實驗直接驗證）
- **NFT**：我們先前的研究觀察到 M3 偏好低通音訊。NFT 很可能利用了這個偏好，屬於 reward over-optimization / reward hacking：M3 上升而與文字和真實音樂的距離變大。
- **DDPO**：在 lr 6e-4、KL β 0.04、單一 inner epoch 下，每輪的實際更新非常小（梯度範數約 1e-3），200 次更新不足以明顯移動策略。這兩組 lr 是在 SFT 模型與 guidance 1.0 下選出的，不一定適合 Base。
- 以上都只是單一 seed 的結果。

---

## 8. 偏離規格之處及原因

1. **Test 來源擴充**：允許的 held-out 池只有 64 首通過同一套器樂與人聲標準，因此依固定順序從 train 側補 36 首。
   - 這符合規格要求的「依 YouTube ID 分組、組間無重疊、不放寬標準」。
   - 這 36 首的 prompt 在先前無關研究中當過訓練 prompt。Expr4 兩組都從 Base 重新開始，所以不影響本實驗。
2. **Guidance 1.0（關閉 CFG）**：三組相同，在任何結果出來前就已宣告。ACE-Step 對 Base 的預設是 7.0。採用 1.0 的理由：
   - DiffusionNFT 的設計本身不使用 CFG；
   - 規格指定的學習率與經審查的 DDPO log-prob 重算，都是在 1.0 下建立的。
3. **學習率選擇的條件**：規格固定的 lr 6e-4 / 1e-4 是在 ACE-Step 1.5 SFT 上選的，不是 Base；照規格未調整。
4. **DDPO 的適配**：Flow-SDE、KL 項、每 clip 只訓練 4 個時間步（理由見 §4）。Log-prob 檢查採事先宣告的「記錄 1e-2、中止 5e-2」，正式訓練中沒有任何事件。
5. **訓練 smoke 先失敗一次**（Job 1553）：
   - 原因：凍結權重檢查抓到 675 個非 LoRA 參數仍為 `requires_grad=True`，位於 VAE 與文字編碼器。實際權重雜湊沒有改變，optimizer 也只持有 LoRA。
   - 修正：在 `algorithms/policy.py` 明確凍結全部非 LoRA 參數，重跑（Job 1555）通過。
   - 驗證：重跑的逐輪梯度範數與失敗版完全相同（DDPO 第 1 輪皆為 0.00252），證明修正不影響梯度。失敗證據完整保留。
6. **程式版本**：Base 的 100 首測試音樂由修正前的程式版本 v1 生成，DDPO / NFT 由 v2 生成。兩者唯一差別是上述凍結區塊，而生成全程在 `inference_mode` 下，不讀取 `requires_grad`。獨立審查已確認輸出不受影響。
7. **執行方式**：正式流程由既有的單一排程器逐階段提交 Slurm 工作（`python3 run.py --stage …`），沒有用 `python3 run.py` 一條指令串完；呼叫的函式相同。
   - Resume 已在 GPU smoke 實測：狀態還原，prompt 與 seed 一致，重算 reward 相同。
   - `--stage human_eval` 已實測：只重出人評表，不觸發訓練。

---

## 9. 侷限

- **單一 seed（42）**：無法估計訓練隨機性造成的變異，兩組差異的穩健性未知。
- **FAD 只有 100 首**：
  - 每組 1000 個 frame 對 128 維，同一首內的 frame 彼此相關，有效樣本約 100，估計偏高；
  - 絕對值不能和大型集合的 FAD 比較，只有同一組 reference 上三組的相對順序有意義；
  - CI 很寬，reference 自身的噪音底約 5.0。
- **KL-PaSST**：reference 只是 caption 的一種實現，絕對值主要反映 prompt 的模糊程度。
- **CLAP**：數值範圍窄，小於 CI 的差異不能視為改善。
- **器樂檢查**：train / val 只做文字篩選；test 的 HTDemucs 檢查可能把主奏樂器誤判為人聲，也可能漏掉微弱人聲，且沒有人工聆聽的 ground truth。
- **M3 授權**：Robust_RM 程式與權重的授權欄位尚未確認（gate NOT_ACCEPTED），M3 權重不公開。
- **人評**：未完成，主觀品質結論不可得。

---

## 10. 主要輸出路徑

### 公開，GitHub 研究分支 `expr4/`
- 程式：`run.py`、模組、`configs/`、`METHODS.md`、`README.md`。
- 結果：`results/` 下的表格（CSV / MD）、圖（PNG 300 DPI + PDF）、`per_sample_metrics.csv`、`training_logs.csv`、`spectral_diagnostics.csv`、`experiment_config.yaml`、`dataset_statistics.json`、`set_metrics.json` 及本報告。
- 公開版的 config 與統計把一個排除池的名稱改為佔位名 `frozen_candidate_list`。

### 團隊共享區（不公開）
內容：
- 兩組 checkpoint（每組 0/50/100/150/200 輪）；
- 100 份 reference；
- 300 份生成 WAV 與 `generation_manifest.csv`；
- 盲測包；
- 鎖定的 test / human_test 清單。

共 528 個檔案、2.42 GB，附 `MANIFEST.csv`、`SHA256SUMS` 與 README，可用 `sha256sum -c SHA256SUMS` 驗證。

### 盲測
- **啟動**：在 `blind_test/public/` 內執行 `python -m http.server 8000`，以瀏覽器開啟 `http://localhost:8000`。
- **作答**：受試者聽完 20 題、每題 3 個問題，按匯出 JSON 或 CSV。
- **收件**：把回覆檔放進 `blind_test/responses/`，執行 `python3 run.py --stage human_eval`。
- **保密**：`blind_test/private/answer_mapping.csv` 不可給受試者。
- **注意**：盲測音檔保留原始響度、未做正規化，可能影響投票。

---

## 11. 重現與恢復指令

需要的環境變數：
- `EXPR4_ROOT`（資料與輸出根目錄）、`GCCA_ROOT`、`ROBUST_RM_REPO`、`TEAM_RM_SERVER_PYTHON`、`ACESTEP_CHECKPOINTS_DIR`（含 `acestep-v15-base/`）；
- 各階段直譯器：`EXPR4_PY_TRAIN`、`EXPR4_PY_EVAL`、`EXPR4_PY_CLAP`、`EXPR4_PY_AV`、`EXPR4_METRICS_VENDOR`。

詳見 `README.md` 與 `METHODS.md`。

```bash
python3 run.py                                   # 全流程；設計上會跳過已完成且有效的階段（CPU 測試驗證過，正式執行未用這條）
python3 run.py --stage prepare                   # 已鎖定時只驗證 LOCK，不會覆寫
python3 run.py --stage train --method ddpo       # 從最新的完整 checkpoint 自動續跑
python3 run.py --stage train --method diffusion_nft
python3 run.py --stage inference --model baseline   # 另有 ddpo / diffusion_nft
python3 run.py --stage eval
python3 run.py --stage blind_test
python3 run.py --stage plot
python3 run.py --stage human_eval                # 收到人評回覆後執行
```

訓練中斷時，同一指令會從 `latest` 續跑。若設定、程式、資料 LOCK 或 LoRA 初始化不符，續跑會被拒絕；被取代的紀錄移到 `discarded/`，不刪除。
