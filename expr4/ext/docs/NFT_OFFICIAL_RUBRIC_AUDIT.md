# DiffusionNFT 對齊稽核：官方實作 / Rubric 論文 / 本專案(2026-12-20)

**結論(先讀這段)**

1. **NFT 核心公式與官方逐行一致**:`temporal_nft/tnft/objective.py` 的隱式正負策略、optimality 權重 `r`、adaptive weighting(fp64、detached、clip 1e-5)、`A_max/β` 倍率、參考項形式、old policy 的 soft update(`decay_type=1`),以及「從 old policy 取 rollout」都與 NVlabs commit `cbb14f84` 相同。品質劣化**不是公式移植錯誤**造成的。
2. **真正的差異在「批次統計量與訓練設定」**。依我們的判斷，可能放大劣化的程度由高到低：
   (a) 每次 optimizer step 只用 1 個 prompt × 4 首 × 4 個 timestep = 16 項，官方是 10,368 項，Rubric 是 1,248 項;
   (b) advantage 用 G=4 的**組內** std 正規化，官方與 Rubric 都用跨 prompt 的 batch/global std;
   (c) 訓練 timestep 只取 50 步網格的 8%(官方 90%、Rubric 97.5%),而且 shift=1 的均勻網格比官方 SD3 shift=3 網格多放了權重在小 t;
   (d) 參考項 1e-4 與官方相同，但比 Rubric 的 1e-3 弱 10 倍，兩者相對於 policy 項都很弱;
   (e) 沒有 EMA 評估權重;
   (f) 訓練長度 200 輪,Rubric 預先固定在 125 次更新，論文也報告 50–100 次之後會退化。
3. **任務前提更正**:本機 `TemporalDiffusionNFT` **不是** ACE-Step v1,而是 **ACE-Step 1.5 SFT**(`acestep-v15-sft`,30 秒)。本專案目前**沒有任何 ACE-Step v1 的 NFT 實作**,v1 對照組必須新部署。
4. Rubric 論文(arXiv 2610.03589)**沒有釋出程式碼**,也**沒有報告 FAD、KL 或頻譜重心**,只報告 CLAP、SongEval、Audiobox-Aesthetics 和聽測。所以我們的劣化指標無法和論文直接比較。
5. 建議兩個臂(細節見 §6):
   - **official-like**:`group_size 24`、`advantage pooled`、`train_timesteps_per_sample 49`、`learning_rate 3e-4`,其餘維持正式設定;
   - **Rubric-like 近似**:`advantage pooled`、`learning_rate 3e-4`、`nft.reference_coefficient 1e-3`、`train_timesteps_per_sample 49`、`rounds 125`。

   兩者都只用 `ext/train_variant.py` 既有的 override,不需要新程式碼。若要嚴格對齊(每次更新 8 個 prompt 搭配 batch std、LoRA r32/α64 Gaussian 初始化、EMA 評估),需要新程式碼。TemporalDiffusionNFT 的 R2 路徑已有可移植的實作。

---

## 0. 來源與版本

| 來源 | 版本 / 位置 | 查證方式 |
|---|---|---|
| 官方程式 | https://github.com/NVlabs/DiffusionNFT,commit `cbb14f84b8312b620390dfcbe2fab69c1383b104`(2026-02-10,`main` 的最新 commit;前 4 個 commit 都只改 README/assets) | 由 raw.githubusercontent 抓 `scripts/train_nft_sd3.py`、`config/nft.py`、`config/base.py`、`flow_grpo/stat_tracking.py`、`flow_grpo/ema.py`、`flow_grpo/diffusers_patch/pipeline_with_logprob.py` 逐行讀。`temporal_nft/third_party/DiffusionNFT/train_nft_sd3.py` 與上游逐行相同(只差 CRLF) |
| DiffusionNFT 論文 | arXiv 2509.16117(v1 2025-09-19,v2 2026-02-16) | v2 的 Appendix「Training Configurations」與 v1 文字相同 |
| Rubric 論文 | 「Rubric-Based Optimization for Text-to-Music Generation」,arXiv 2610.03589(v1 2026-10-02,v2 2026-10-05) | 讀 v2 HTML 全文;A.5、A.7、A.10 三節與 v1 逐字相同。論文、A.11 與網路搜尋都找不到程式碼連結 |
| 本專案 expr4 | 本 repo commit `514c39c5`。NFT 相關檔(`expr4/algorithms/diffusion_nft.py`、`expr4/train.py`、`expr4/configs/expr4.yaml`、`temporal_nft/tnft/*.py`)最後修改於 `88844229`,工作樹乾淨。`expr4/ext/train_variant.py` 在工作樹有未提交修改，引用的是工作樹版本 | 直接讀 |
| TemporalDiffusionNFT | 本機研究 repo(無公開 remote,HEAD `0bba4011`);公開同步版是本 repo 的 `temporal_nft/`(同步 commit `d26670d7`,`tnft/objective.py` 兩邊相同) | 直接讀;README 與 GCCA `configs/rollout.yaml` 第 4 行 `model_config: acestep-v15-sft` |
| ACE-Step v1 | https://github.com/ace-step/ACE-Step,`main` `2571b814` | 讀 `acestep/models/attention.py`(diffusers `Attention`,有 `added_kv_proj_dim`)、`acestep/models/config.json`(24 層、inner_dim 2560、8 個 latent channel)、`pipeline_ace_step.py` 預設值(Euler、shift 3.0、60 步、guidance 15 APG) |

以下「官方 Lxxx」指 `scripts/train_nft_sd3.py@cbb14f84` 的行號;`base Lxx`、`nft Lxx` 指 `config/base.py`、`config/nft.py`。

---

## 1. 官方 DiffusionNFT(程式為準)

### 1.1 目標函式(官方 L908–970)

- 前向加噪:`t = timesteps/1000`(L864),`xt = (1-t)·x0 + t·noise`(L870)。每個 (樣本, timestep) 都重抽一次 `noise = randn_like`(L868)。`x0` 是 old policy 取樣得到的 clean latent(`latents[:, -1]`,L674)。
- 三次前向:`old_prediction`(切到 `old` adapter,`no_grad`,L873–883)、`forward_prediction`(`default` adapter,有梯度，L886–892)、`ref_forward_prediction`(`disable_adapter()`,也就是 base,L894–907)。
- 權重映射:`advantages_clip = clamp(A, ±adv_clip_max)`(L910–914);`adv_mode="all"` 時不再處理(nft L62、L915–925);`r = clamp((A_clip/adv_clip_max)/2 + 0.5, 0, 1)`(L928–929)。
- 隱式策略:`v+ = β·v_θ + (1−β)·v_old`,`v− = (1+β)·v_old − β·v_θ`(L934–937)。
- adaptive weighting:`w± = mean_{C,H,W}|x̂0± − x0|`,以 fp64、`no_grad` 計算並 `clip(min=1e-5)`;`L± = mean_{C,H,W}((x̂0± − x0)² / w±)`(L939–957)。
- `policy_loss = mean( adv_clip_max · [ r·L+/β + (1−r)·L−/β ] )`(L959–960)。
- 參考項:`kl_div_loss = mean_{C,H,W}(v_θ − v_ref)²`,`loss += config.train.beta · mean(kl)`(L966–970)。這裡的 `train.beta`(註解寫「kl ratio」)和混合係數 `config.beta` 是兩個不同的參數。
- **論文正文與 Algorithm 1 都沒有這個參考項**,只出現在程式碼裡。

### 1.2 超參數(SD3.5-M)

| 項目 | 值 | 位置 |
|---|---|---|
| NFT 混合係數 `config.beta` | 1.0(`_get_config` 預設);`sd3_ocr`、`sd3_multi_reward` 用 0.1 | nft L61、L77、L137 |
| 參考項 `train.beta` | 1e-4 | nft L24(base L89 相同) |
| `adv_clip_max` | 5 | base L84 |
| advantage | `PerPromptStatTracker(global_std=True)`:`A = (R − mean_prompt) / (std(所有本 epoch 的 reward) + 1e-4)` | base L57;官方 L507–508、L750;`stat_tracking.py` L26–31 |
| group size / 每 epoch prompt 數 | 24 / 48,每 epoch 共 1,152 個樣本 | nft L28–29 |
| 每 epoch 的 optimizer step | 1(`gradient_step_per_epoch=1`;8 GPU × bsz 9 × 16 次累積);OCR 為 2 | nft L31–47、L75 |
| loss 縮放 | `loss / (gradient_accumulation_steps · num_train_timesteps)`;DDP 再跨 8 卡平均，等於對 1,152 × 9 項取平均 | 官方 L801、L983 |
| grad clip | `clip_grad_norm_(…, 1.0)`(fp16 時先 unscale) | base L79;官方 L994–996 |
| 優化器 | AdamW,lr 3e-4,β=(0.9, 0.999),weight decay 1e-4,eps 1e-8,學習率固定 | base L66–74;官方 L452–460 |
| LoRA | r=32,α=64(α/r=2),`init_lora_weights="gaussian"`(A ~ N(0, 1/r),B=0);目標為 `attn.{to_q,to_k,to_v,to_out.0,add_q_proj,add_k_proj,add_v_proj,to_add_out}` | 官方 L420–432 |
| 訓練 timestep | `num_train_timesteps = int(num_steps · 0.99)`,10 步時為 9。每個樣本把取樣網格隨機排列後取前 9 個(L810–816)。timestep 就是 sampler 的網格(`scheduler.timesteps`,L662) | base L87;官方 L569 |
| 取樣網格 | SD3 `FlowMatchEulerDiscreteScheduler`(shift 3.0)。10 步時 t ≈ 1.0、0.96、0.91、0.86、0.79、0.71、0.60、0.46、0.28、0.009,**70% 在 t > 0.5**(附錄 B 推導) | pipeline `retrieve_timesteps` |
| rollout | **old adapter**(L640),`guidance_scale=1.0`(nft L64 覆蓋 L22 的 4.5),`deterministic=True`,`solver="dpm2"`(2 階 ODE),10 步;`sd3_multi_reward` 為 25 步(論文寫 40 步，與 config 不一致) | 官方 L640–659;nft L20、L64–66、L136 |
| CFG | 全程不用 CFG:rollout、訓練、評估都是 guidance 1.0。L839–851 在 guidance > 1 時把 embeds 加倍，但 latent 沒有加倍，看起來無法執行(未實測)。官方實際上只支援不用 CFG 的訓練 | nft L64;官方 L839–851、eval L273 |
| old policy | `decay = min(0.001·global_step, 0.5)`(type 1);`old ← decay·old + (1−decay)·θ`,每 epoch 結束更新一次。type 2(OCR)是 flat 75、斜率 0.0075、上限 0.999 | 官方 L169–189、L1034–1039 |
| EMA | `EMAModuleWrapper(decay=0.9)`,實際衰減 `min((1+s)/(10+s), 0.9)`,每次 optimizer step 更新一次;**評估與存 checkpoint 都用 EMA 權重** | base L92;官方 L565–567、L1024–1029、L220–221、L342–345;`ema.py` L25–26 |
| 精度 | fp16 autocast + GradScaler,tf32 開 | base L23–25;官方 L384–390 |
| inner epoch | 1 | base L82 |
| 評估 | 40 步一階 flow ODE,guidance 1.0,用 EMA 權重 | nft L21;官方 L267–282 |

論文的對應敘述(arXiv 2509.16117 App.「Training Configurations」):48 groups × G=24、LoRA α=64/r=32、lr 3e-4、「forward noising and loss computation are performed exactly on the corresponding sampling timesteps」、單一 reward 時 `β=1`、`η_i = min(0.001 i, 0.5)`。§4.3 的消融指出：給大 t 較高權重比較穩定，而 `w(t)=1−t`(偏重小 t)會崩潰;η=0(完全 on-policy)會不穩定;β 接近 1 最穩定。

---

## 2. Rubric 論文(arXiv 2610.03589v2)

### 2.1 設定(皆已查證)

| 項目 | 論文內容 | 位置 |
|---|---|---|
| 生成模型 | **ACE-Step v1 3.5B**(`ACE-Step-v1-3.5B`),基底凍結,LoRA | §3.1、A.9、A.10 |
| reward | ALM rubric(Music Flamingo、Qwen2-Audio-7B、Qwen3-Omni-30B-A3B,greedy、溫度 0)。7 個維度的權重為 0.25/0.15/0.10/0.10/0.15/0.15/0.10;每個維度的分數 ÷10 後加權平均，落在 [0,1] 後交給 NFT。有 joint(一次問 7 維)與 dimension-wise(每維一次)兩種 prompting | §4.1、A.2、A.12 |
| 正規化 | `A_i = (r_i − r̄_c)/(σ_r + ε)`:**在 prompt 組內置中，除以 batch 層級的 std**(A.10 寫「batch-wide standard deviation」);`A_max = 5`;`ρ_i = clip(A_i/(2A_max) + 1/2, 0, 1)` | A.5 式 (7)、A.10 |
| 目標函式 | `L = E[A_max(ρ ℓ+ + (1−ρ) ℓ−)] + β_KL E‖v_θ − v_ref‖²`,其中 `v+ = v_θ`、`v− = 2v_old − v_θ`(即 β=1)、`ℓ± = ‖x_t − t v± − x0‖² / ω̄±`(ω̄ 是 detached 的平均絕對誤差) | A.5 式 (8) |
| 參考項 | **β_KL = 1e-3**(官方預設的 10 倍) | A.5、A.10 |
| NFT 混合係數 | 1 | A.10 |
| old policy | 每輪後 `θ_old ← dθ_old + (1−d)θ`,`d = min(1e-3·step, 0.5)`,與官方 type 1 相同 | A.10 |
| LoRA | r=32,α=64,Gaussian 初始化。目標與官方 SD3 清單逐字相同(to_q/k/v/out.0、add_q/k/v_proj、to_add_out),剛好對應 ACE-Step v1 的 diffusers `Attention` 命名(self-attn + cross-attn) | A.10 |
| 優化 | AdamW lr 3e-4、β=(0.9, 0.999);weight decay、eps **未寫**;grad clip 1.0;**fp32**;seed 42;**adapter 權重有 EMA**(衰減率與用途未寫) | A.10 |
| 取樣 | **DPM-solver 40 步、guidance 1.0**(不用 CFG) | A.10 |
| 訓練 timestep | 「one inner epoch per sampling round on 99% of the sampled timesteps」,即 40 步取 39 個 | A.10 |
| G / 每次更新 prompt 數 / 長度 / 更新次數 | MusicCaps:**4 / 8 / 30 s / 125**(另有一個 200 次更新的早期 MF run);tempo/key/instrument:24 / 48 / 15 s / 60、50、30 | A.10 表 |
| 資料 | MusicCaps 切成 4,416 訓練 / 552 驗證 / 553 測試;沒有提供切分檔 | §3.3.1 |
| 評估 | 每條測試 caption 生成 2 首(30 s,與 base 同 seed),指標是每個 caption 的 delta。**NFT 一律評估第 125 次更新的 checkpoint**(事先固定) | A.7 |
| 指標 | CLAP(「music-trained」,未寫明 checkpoint)、SongEval(5 維平均)、Audiobox-Aesthetics(4 軸平均)、7 人聽測。**沒有 FAD、KL、頻譜指標** | §3.3.2、§4.5 |

### 2.2 報告的 NFT 結果(Table 3,125 次更新，相對未訓練 ACE-Step v1)

未訓練基準(NFT 評估設定):CLAP 0.22、SongEval 1.96、Audiobox 6.32(Table 4)。DPO 的基準是 0.17–0.18、2.21、6.25,兩組不同，推測 NFT 評估用的是 guidance 1、40 步的設定(推論，論文未明寫)。

| Rater / prompting | ΔCLAP | ΔSongEval | ΔAudiobox |
|---|---:|---:|---:|
| Music Flamingo joint | −0.0392 | −0.2249 | −0.9210 |
| Music Flamingo dim-wise | +0.0127 | +0.0528 | +0.1917 |
| Qwen2-Audio joint | −0.0576 | +1.1983 | +0.8848 |
| Qwen2-Audio dim-wise | −0.0753 | +0.6062 | +0.5142 |
| Qwen3-Omni joint | +0.0080 | +0.0204 | +0.4183 |
| Qwen3-Omni dim-wise | +0.0180 | +0.1057 | +0.3385 |

聽測(Qwen3-Omni dim-wise 對未訓練模型):36/52(69%,95% 區間 48–89%,sign test p=0.008)。

**論文自己記錄的失敗模式**:
- Music Flamingo joint:98% 的片段 7 維同分，整體崩壞。
- Qwen2-Audio:CLAP 掉約 1/4–1/3。
- 200 次更新的 MF run:第 50、100 次比第 150、200 次好，但 rater 分數仍在上升。
- 屬性任務:曲線在第 20–40 次更新見頂;rubric 條件到第 30 次已跌回起點以下。

所以 Rubric 論文的正面結果建立在**很短且事先固定的訓練預算**上，論文也承認更長的訓練會出現 reward hacking。

### 2.3 論文模糊或缺漏之處

1. rollout 用哪個策略：式 (5) 寫 `x_i ~ π_θ`(目前策略),但同一節又定義了 v_old,A.10 稱為「lagging copy」。官方是用 old 取樣。推測與官方相同，但無法確認。
2. timestep 數量:A.5 寫「each candidate we draw a flow-matching time t」(單一 t),A.10 寫 99% 的取樣 timestep。以 A.10 為準(39 個)。
3. ‖·‖² 是加總還是平均：官方程式兩項都用逐元素平均。若論文是加總,1e-3 的實際強度會差一個「latent 元素數」的倍數。1e-3 是官方 1e-4 的 10 倍、量級合理，推測是平均。
4. 每次更新的 optimizer step 數與梯度累積方式未寫(推測與官方相同，每輪 1 步)。
5. EMA 的衰減率、是否用於評估未寫(官方是 0.9、用於評估)。
6. weight decay、eps、std 用母體或樣本、ε 的值都未寫。
7. DPM-solver 的時間網格與 shift 未寫(ACE-Step v1 預設 shift 3.0)。
8. CLAP 用哪個 checkpoint 未寫;MusicCaps 切分檔未提供。

---

## 3. 本專案的實作

### 3.1 expr4(ACE-Step 1.5 Base,正式 A3)

- **目標函式**:`expr4/algorithms/diffusion_nft.py` L54–55 呼叫 `temporal_nft/tnft/objective.py` 的 `nft_loss`(L9–38)。L24–25 是 v±,L28–30 是 fp64 detached 分母 + `clamp_min(1e-5)`,L34 是 `adv_clip/β · mean(r·lp + (1−r)·ln)`,L35–36 是 `c·mean(v_θ − v_ref)²`。**與官方 L934–970 等價**(逐元素平均的 reduction 也相同)。
- **權重**:`nft_weights` 為 `clamp(0.5 + A/(2·adv_clip), 0, 1)`(diffusion_nft.py L26–29),等價於先把 A 裁到 ±5 再映射。
- **advantage**:`group_advantages` 為 `(R − mean)/(population std + 1e-4)`,**只在單一 prompt 的 4 首之內計算**(`expr4/algorithms/__init__.py` L32–41;`train.py` L406)。G=4 時 |A| ≤ √3 ≈ 1.73,所以 r ∈ [0.327, 0.673]。官方用 global std,|A| 可以到 5。
- **每輪流程**:1 個 prompt、G=4(`train.py` L205–206 寫死);rollout 用 old policy 的 stock Euler ODE(`train.py` L368 → `tnft/generator.py` L60–69,bf16 autocast)。訓練 timestep 是 `randperm(50)[:4]`(`train.py` L347–350),每個 (k, j) 用固定 seed 的雜訊(L352–354)。每個 (clip, t) 做一次 backward,loss 除以 G·4(diffusion_nft.py L58),然後做一次 `clip_grad_norm_(1.0)`、一次 AdamW step、一次 `update_old(round, type 1)`(L65–69;`generator.py` L83–96,`d = min(0.5, 0.001·r)`,r 從 1 開始，與官方 `global_step` 一致)。
- **velocity**:只用條件分支，沒有 CFG、APG 或 momentum(`generator.py` L71–81)。v_ref 是初始 LoRA(B=0,等於 base,由 `zero_effect_check` 驗證);v_old 是 `old_state`。
- **設定**(`expr4/configs/expr4.yaml`):
  - 10 s(L8)、lr 1e-4(L23)、200 輪 × 1 prompt × G 4(L24–26);
  - 50 步、shift 1.0、guidance 1.0(L32–34),時間網格為 `linspace(1,0,51)`(GCCA `policy.py` L79–83),t > 0.5 的比例是 50%;
  - LoRA r8/α8(α/r=1),目標為 q/k/v/o_proj,A 用 kaiming_uniform(a=√5)(PEFT 預設;GCCA `policy.py` L154–174);
  - AdamW wd 0.01、β (0.9, 0.999)、eps 1e-8、學習率固定(L38–39;`train.py` L183–185);grad clip 1.0(L40);
  - bf16 autocast、LoRA master 用 fp32、tf32 關(L41);
  - `train_timesteps_per_sample` 4(L42);advantage clip 5、eps 1e-4(L43);
  - NFT β=1、c=1e-4、`old_decay_type` 1(L54–57);
  - **沒有 EMA**,驗證與評估都用當下的 LoRA。
- **extension 可用的 override**(`ext/train_variant.py` L308–319):`seed`、`learning_rate`、`nft.reference_coefficient`、`nft.old_decay`(只能設 none)、`train_timesteps_per_sample`、`group_size`、`rounds`、`advantage`(group_std | pooled | shrink | rank)、`adaptive_reference`、`timestep_sampling`(uniform | stratified)、`reward_correction` 等。**不支援**:每輪多個 prompt、LoRA 的 r/α/目標/初始化、NFT β、EMA、取樣步數/shift/長度、weight decay。
- `ext/estimators.py` 的 `pooled` 是「過去所有輪的組內母體變異數的平均」。它**不含 prompt 之間的變異**,所以通常比官方 global std 或 Rubric batch std 小,|A| 會偏大。

### 3.2 TemporalDiffusionNFT(**ACE-Step 1.5 SFT**,不是 v1)

- 模型是 `acestep-v15-sft`(GCCA `configs/rollout.yaml` L4;README 寫「ACE-Step1.5 SFT LoRA」),30 秒,AIME/MERT 逐秒 reward。
- `tnft/objective.py` 與 expr4 用的檔案相同(standard credit 時等於官方)。
- 三組設定(`temporal_nft/configs/`):

| 設定 | 檔案 | 主要差異 |
|---|---|---|
| R0 | `standard_nft.json` | lr **1e-5**、r8/α8、50 步、shift 1、guidance 1、ts 4、G 4、1 prompt、c 1e-4、wd 0.01 |
| R1 | `rubric_r1.json` | lr 1e-4、r16/α32、40 步、ts 8 |
| R2(Rubric 對齊) | `rubric_r2.json` | lr 3e-4、r32/α64、40 步、ts 39、c 1e-3、**每次更新 8 個 prompt**、`batch_std: raw`、abort:5 次更新的參考偏差平均 > 0.05 |

  `pilot.json` 用 guidance 7,只是工程診斷，不是基線。
- R2 的多 prompt 路徑在研究 repo 的 `scripts/train.py` L121–280:batch 原始 std、每個 prompt 組內置中、microbatch-1 累積、一次 AdamW step、`update_old(update+1)`(L584–597)。
- **R2 的歷史證據**(研究 repo `docs/RUBRIC_R2_TRACE_AUDIT_2026-12-13.md`,s42,30 s,AIME reward):
  - lr 3e-4 時，第 10 輪的 reference velocity MSE:A3 0.0468,時序 A6 0.486(觸發安全中止);
  - 降到 lr 1e-4 後分別是 0.0037 / 0.0094;
  - 原 lr 下 A6−A3 的 Audiobox PQ 為 −1.39 [−1.73, −1.06]。
  - 也就是說，在 ACE-Step 1.5 上直接套 Rubric 的 lr/LoRA 尺度，參考偏移會快一個數量級。這對 v1 vs 1.5 的研究問題是重要的先驗。

---

## 4. 逐項對照表

符號：✔ 一致;≈ 意義相容但實作不同;✘ 不一致;? 論文未寫。「影響」是我們對品質劣化的影響評估(高/中/低)。

| 項目 | 官方 DiffusionNFT(cbb14f84) | Rubric 論文(2610.03589) | 本專案 expr4(1.5 Base) | 本專案 TDNFT(1.5 SFT;R0 / R2) | 一致? | 影響 |
|---|---|---|---|---|---|---|
| 目標函式 | `A_max/β·[r L+ + (1−r) L−] + c·‖v−v_ref‖²`(L959–970) | 同式，β=1(A.5 式 8) | 同(`objective.py` L24–36) | 同 | ✔ | — |
| v± 構造 | `β v_θ + (1−β) v_old`;`(1+β) v_old − β v_θ` | `v+ = v_θ`、`v− = 2v_old − v_θ` | 同(β=1) | 同(β=1) | ✔ | — |
| NFT β | 1.0(OCR、multi-reward 用 0.1) | 1 | 1.0 | 1.0 | ✔ | — |
| r 映射 / adv clip | `clamp(0.5 + clip(A,±5)/10, 0, 1)` | 同，A_max 5 | 同(L26–29) | 同 | ✔ | — |
| advantage 正規化 | 每個 prompt 置中 / **本 epoch 1,152 個 reward 的 global std** + 1e-4 | 每個 prompt 置中 / **batch std**(32 個,8 個 prompt) | 每個 prompt 置中 / **組內 4 個的母體 std** + 1e-4 | R0:組內;R2:batch 原始 std(32) | ✘(expr4、R0);≈(R2) | **高** |
| 每次 step 的 (樣本×t) 項數 | 1,152 × 9 = 10,368 | 32 × 39 = 1,248 | 4 × 4 = **16** | R0 16;R2 1,248 | ✘ | **高** |
| adaptive weighting | `mean|x̂0−x0|`,fp64,detached,min 1e-5 | 「mean absolute reconstruction error」,detached | 同 | 同 | ✔ | — |
| old-policy 衰減 | `min(0.001·step, 0.5)`,每 epoch 一次 | 同 | 同(r 從 1 開始;200 輪時 d=0.2) | 同 | ✔ | — |
| rollout 策略 | **old** adapter | 式 (5) 寫 π_θ(模糊) | old(`sample(old=True)`) | old | ✔ / ? | 低 |
| 參考 / KL 定義 | `mean_{CHW}(v_θ − v_base)²`,base = adapter 關閉 | `‖v_θ − v_ref‖²`(sum 或 mean 未寫) | `mean(v_θ − v_ref)²`,v_ref = 初始 LoRA(= base) | 同 | ✔ / ? | — |
| 參考係數 | **1e-4**(論文未提) | **1e-3** | 1e-4(ext 有 T33 adaptive、`P2_REF_dose*`) | R0 1e-4;R2 1e-3 | ✔ 官方 / ✘ Rubric | 中 |
| grad clip | 1.0 | 1.0 | 1.0 | 1.0 | ✔ | — |
| loss 縮放 | ÷(累積次數 × timestep 數),即取平均 | ? | ÷(G × timestep 數),即取平均 | 同 | ✔ | — |
| 每輪 optimizer step | 1(OCR 2) | 1(推測) | 1 | 1 | ✔ | — |
| timestep 取樣 | sampler 網格，每個樣本 `randperm` 取 99%(10 步取 9) | 40 步取 39(99%) | 50 步取 **4**(8%) | R0 4/50;R2 39/40 | ✘ | 中–高 |
| timestep 分布 | SD3 shift 3,**70–75% 在 t>0.5** | DPM 網格未寫(v1 預設 shift 3) | shift 1 均勻，50% 在 t>0.5,t_min 0.02 | shift 1 | ✘ | 中 |
| rollout sampler / 步數 | DPM2 ODE,10 步(multi 25) | DPM-solver,40 步 | stock Euler ODE,50 步 | R0 50;R2 40(Euler) | ≈ | 低 |
| CFG(rollout / loss / eval) | 1.0 / 不用 / 1.0 | 1.0 / ? / ?(推測 1.0) | 1.0 / 不用 / 1.0 | 1.0 / 不用 | ✔ | — |
| group size G | 24 | 4(屬性任務 24) | 4 | 4 | ✘ 官方 / ✔ Rubric | 中 |
| 每次更新 prompt 數 | 48 | 8(屬性任務 48) | **1** | R0 1;R2 8 | ✘ | 高(與正規化相關) |
| LR | 3e-4 | 3e-4 | **1e-4** | R0 1e-5;R2 3e-4 | ✘ | 中(方向是更保守) |
| LoRA r / α(α/r) | 32 / 64(2) | 32 / 64(2) | 8 / 8(1) | R0 8/8;R2 32/64 | ✘ | 中 |
| LoRA 目標 | SD3 attn 8 種投影 | v1 attn 8 種投影(與官方同名) | 1.5 decoder 的 q/k/v/o_proj | 同 expr4 | ≈(架構不同) | 低–中 |
| LoRA A 初始化 | Gaussian N(0, 1/r)(r32 時 std 0.031) | Gaussian | kaiming_uniform,std ≈ 1/√(3·fan_in) ≈ 0.011–0.015 | 同 expr4 | ✘ | 低 |
| AdamW wd / eps | 1e-4 / 1e-8 | ? / ? | 0.01 / 1e-8 | 0.01 | ✘ | 低(200 步只縮小 ~0.02%) |
| EMA | decay ≤ 0.9,**評估與存檔都用 EMA** | 有(細節未寫) | **無** | 無 | ✘ | 中–低 |
| 精度 | fp16 autocast + GradScaler,tf32 | fp32 | bf16 autocast、fp32 master、tf32 關 | 同 | ✘ | 低 |
| 片段長度 | 512² 影像 | 30 s(屬性任務 15 s) | **10 s** | 30 s | ✘ | 中(reward 與可比性) |
| 訓練長度 | 單一 reward 約 1k step;multi 約 1.6k | **125**(事先固定);早期 run 200 | 200(ext 400/600) | 20–80 輪 | ✘ | **高**(論文自己顯示 >100 會退化) |
| 每次更新的取樣量 | 1,152 | 32 | 4 | R0 4;R2 32 | ✘ | 見上 |
| reward | 影像 RM(GenEval 等) | ALM rubric,[0,1] | M3(Robust_RM) | AIME/MERT 逐秒 | ✘(研究範圍) | **高**(X05/X06 的頻譜誘因) |
| 生成模型 | SD3.5-M 2.5B | ACE-Step v1 3.5B | ACE-Step 1.5 Base | ACE-Step 1.5 SFT | ✘(研究範圍) | 未知(v1 vs 1.5 研究要回答) |
| 評估指標 | GenEval、PickScore 等 | CLAP、SongEval、Audiobox、聽測 | M3、CLAP、FAD、KL-PaSST、頻譜等 | RM、Audiobox、CLAP | ✘ | 可比性 |

---

## 5. 可能解釋品質劣化的不一致之處(依可能性排序)

正式 A3 在第 200 輪的 ΔFAD 為 +5.89 [4.07, 7.18],ΔKL-PaSST 為 +0.523 [+0.343, +0.710](`P1A_LEARNING_CURVE_AND_REWARD_HACKING.md`)。reward 端的頻譜誘因(X05/X06)是另一條主線，本節只列**演算法與設定端**可能的放大因子。

1. **每步梯度的訊雜比極低(16 項 vs 1,248 / 10,368 項)**。
   - 機制:AdamW 會把每步位移正規化到約 lr 的量級。梯度以雜訊為主時，參數做隨機遊走(位移約 ∝ lr·√N),但 reward 方向的位移 ∝ lr·N·(μ/σ)。偏離 base 的那部分不受 reward 約束，會反映在 FAD/KL 上。
   - 同樣的 sample 數下，我們做的 optimizer step 數是 Rubric 的 8 倍、官方的 288 倍。
   - 可檢驗：既有 override `group_size`、`train_timesteps_per_sample`(T14/T43 用 ts 16、T15–T24 做 G 掃描，結果本文未審)。
2. **組內 std 正規化(G=4、單一 prompt)**。
   - 機制：每一輪不論 M3 的差異多小都會被放大成單位變異數的 advantage,|A| 最大可到 √3。M3 對細微頻譜差異的偏好(若存在)每輪都會以「滿額」強度推進，reward 雜訊也一樣。
   - 官方和 Rubric 的分母含 prompt 之間的變異，組內差異小的 prompt 只會得到很小的 |A|,接近 0.5 的「拉回 old」。
   - 可檢驗:`advantage: pooled`(近似，但 |A| 偏大);精確做法需要每次更新多個 prompt 並用 batch std(code)。
3. **訓練長度超過 Rubric 的停止點**。論文的 MF run 在 50/100 次比 150/200 次好，屬性任務在 20–40 次見頂。我們的 200 輪是 Rubric 預算的 1.6 倍，又沒有 EMA。可檢驗：比較第 50/100/125 輪的 checkpoint(正式 run 有 0/50/100/150/200)。
4. **timestep 子集太小，且偏重小 t**。
   - 只取 4/50 個 timestep 會增加變異(與第 1 點相乘)。
   - shift 1 的均勻網格只有 50% 在 t>0.5,官方 SD3 網格是 70–75%。論文指出偏重小 t 的加權會崩潰，而小 t 主導細節與高頻(推測與頻譜重心改變有關，**尚未驗證**)。
   - 可檢驗:`timestep_sampling: stratified`(只降低變異);偏重大 t 的訓練分布需要 code。
5. **參考項太弱**。
   - c=1e-4 時,`2c(v−v_ref)` 遠小於 policy 項 `A_max/β · 2t(2r−1)e/w` 的量級，參考項在偏差很大之前幾乎不起作用。官方的實際約束主要來自「r=0.5 拉回 v_old」與 soft update。
   - Rubric 用 1e-3,但也只是弱約束。
   - 可檢驗:`nft.reference_coefficient`、`adaptive_reference`(T33 與 P2_REF_dose 系列已在做)。
6. **沒有 EMA**。官方評估的是約 10 步平均的權重，能平滑單步雜訊。這需要 code:trainer 要維護 EMA 狀態並存進 checkpoint,事後無法從現有 checkpoint 重建。
7. **LoRA 尺度與 LR**。我們的 lr×(α/r) 是官方的 1/6,A 的初始化也較小，所以每步更保守，**不是過衝的原因**。但在相同的雜訊梯度下，這只改變漂移的速度，不改變它的方向性。TDNFT R2 證據顯示，在 1.5 上套用 Rubric 的尺度會讓參考偏移快約 10 倍。
8. **低影響的差異**:bf16 vs fp32/fp16(在 v_θ=v_old 時，梯度是 `(2r−1)·2t·e/w`,與 v_θ−v_old 的精度無關)、weight decay 0.01、kaiming 初始化、Euler vs DPM2 sampler。

---

## 6. 建議的兩個臂

共同原則：基底、M3、10 s、prompt 順序、驗證與評估流程都維持正式設定。無法對齊的變數都寫進 PREREG。每個臂都預先登記參考偏差的 abort 規則(建議沿用 TDNFT R2 的 `abort_reference_deviation 0.05`、窗口 5 次更新;或沿用正式 guard 只警告不中止，二選一並寫明)。

### 6.1 official-like 臂(只用 ext override,可立即部署)

```yaml
overrides:
  group_size: 24                    # 官方 G
  advantage: pooled                 # 近似官方 global std(偏小，見 §3.1)
  train_timesteps_per_sample: 49    # int(0.99*50),官方 timestep_fraction
  learning_rate: 3.0e-4             # 官方 lr(注意 α/r=1,名目上是官方的一半)
  rounds: 200                       # 或以 sample 預算對齊
  # 正式設定已等於官方的項目:beta 1、reference_coefficient 1e-4、old_decay_type 1、
  # adv clip 5、max_grad_norm 1、guidance 1、rollout 用 old policy
```

- 每輪計算量:24 首 rollout(1,200 NFE)+ 24×49×3 = 3,528 次前向 + 1,176 次 backward。正式設定是 200+48 次前向、16 次 backward,大約是 50–70 倍。
- 預算不足時用 lite 版:`train_timesteps_per_sample 16` 搭配 `timestep_sampling stratified`,並標記為計算量偏差。
- 仍然不一致的項目：每輪 1 個 prompt(官方 48)、LoRA r8/α8 + kaiming、q/k/v/o 目標、無 EMA、Euler 50 步 shift 1(官方 DPM2 10 步 shift 3)、bf16、wd 0.01、10 s。
- 嚴格版需要的 code:每次更新多個 prompt + batch std、LoRA r32/α64 + Gaussian 初始化、EMA(`min((1+s)/(10+s), 0.9)`,用於評估與存檔)。

### 6.2 Rubric-like 近似臂

**(a) 只用 override,可立即部署**

```yaml
overrides:
  advantage: pooled                   # 近似 batch-wide std(Rubric σ_r)
  learning_rate: 3.0e-4
  nft.reference_coefficient: 1.0e-3   # Rubric β_KL
  train_timesteps_per_sample: 49      # ≈ 99%(Rubric:40 步取 39)
  rounds: 125                         # Rubric 事先固定的預算;checkpoint 加上 50/100/125
  # G 4、β 1、old decay type 1、adv clip 5、grad clip 1、guidance 1 都已一致
```

缺點：每次更新只有 4 首(Rubric 是 32 首),梯度雜訊的變異數約是 Rubric 的 8 倍(以 sample 數計)。依 TDNFT R2 的證據，這個臂偏移的風險高，必須帶 abort。

**(b) 嚴格版(需要 code,下一波)**

- 把 TDNFT 的 `prompts_per_update=8` + `batch_std: raw` 路徑(研究 repo `scripts/train.py` L121–280,有測試)移植到 expr4 trainer;
- LoRA r32/α64 + Gaussian 初始化;EMA;40 步(DPM-solver,或記錄為 Euler 偏差);fp32(或記錄為 bf16 偏差);
- 長度改 30 s 要先確認 M3 對 30 s 的支援，否則記錄為 10 s 偏差;
- 在 ACE-Step v1(新部署)與 1.5 Base 上各跑一次，才能區分模型版本的效應。
- **不得宣稱是 Rubric 的完整重現**:reward 不同(M3 vs ALM rubric)、prompt 不同、評估指標也不同。

### 6.3 與 v1 vs 1.5 研究的關係

expr4 正式 A3 與 Rubric 之間**至少有 11 個因素同時不同**:模型版本、reward、參考係數、lr/LoRA、每次更新的樣本數、std 正規化、timestep 數與分布、sampler/步數、長度、訓練長度、EMA。要回答「劣化是否來自模型版本」,至少要在 v1 與 1.5 上用**同一組** Rubric-like(b) 超參數各跑一次，其他因素用 §6.1/§6.2 的臂逐一拆開。建議評估時另外補上 SongEval 與 Audiobox-Aesthetics,才能與論文直接比較。

---

## 7. 信心與不確定性

- **高**:
  - 官方程式碼的事實(pinned commit 逐行讀過，行號已列);
  - Rubric 論文 A.5/A.7/A.10 的文字(v1 與 v2 相同);
  - 本專案程式碼的事實;
  - TDNFT 是 1.5 SFT 而不是 v1。
- **中**:Rubric 的模糊項(§2.3)。我們推測它沿用官方預設：從 old 取樣、mean reduction、EMA 用於評估、每輪 1 步。
- **中–低**:§5 的排序。這些是機制上的假設，尚未用受控實驗驗證。第 1、2 點可以用既有 override 直接檢驗，第 4 點中「小 t 與頻譜重心」的連結純屬推測。
- **推導值**:SD3 網格(附錄 B)是用 diffusers `FlowMatchEulerDiscreteScheduler` 的公式自行計算(shift 3.0,無 dynamic shifting),沒有實際執行 diffusers。
- **未做的事**:沒有在 GPU 上實測任何設定;沒有審閱 T14–T24 等既有 ext 臂的結果;沒有向 Rubric 作者索取程式碼或資料切分。

---

## 附錄 A:數量推導

- G=4 的母體 std 正規化下,Σ A_i² = G,所以 max|A| = √(G−1) = 1.732,r ∈ [0.327, 0.673]。G=24 時 max|A| = 4.80。
- 官方每次 step 有 48×24 = 1,152 個樣本 × 9 個 timestep = 10,368 項;Rubric 是 8×4×39 = 1,248 項;expr4 是 1×4×4 = 16 項。
- 若梯度以雜訊為主，梯度 std 的比值約為 √(項數比):官方對 expr4 約 25 倍，Rubric 對 expr4 約 8.8 倍(不同 timestep 之間並非獨立，這是上界式的估計)。
- lr×(α/r):官方與 Rubric 為 6e-4,expr4 為 1e-4,TDNFT R0 為 1e-5,TDNFT R2 為 6e-4。
- LoRA A 的初始 std:Gaussian r32 為 0.03125;kaiming_uniform(a=√5) 為 1/√(3·fan_in),fan_in 1536–2560 時約 0.011–0.015。

## 附錄 B:取樣網格(用於訓練 timestep)

- SD3(shift 3),10 步：1.000、0.960、0.913、0.858、0.790、0.707、0.602、0.465、0.278、0.009(70% 在 t>0.5)。
- SD3(shift 3),40 步:75% 在 t>0.5。
- expr4(shift 1),50 步，訓練用索引 0–49:t = 1.00, 0.98, …, 0.02(50% 在 t>0.5)。
