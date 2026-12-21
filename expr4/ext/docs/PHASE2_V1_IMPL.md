# Phase 2：ACE-Step v1 backend 實作紀錄（v1 vs 1.5 DiffusionNFT 對照）

**狀態：** 程式、環境與 YAML 已完成，等待獨立審查；GPU smoke 尚未執行。
**範圍：** 只新增 v1 路徑。舊有 1.5 路徑的訓練 fingerprint 逐位元不變（110 個 YAML／smoke variant，見「驗證」）。
**依據：** `PHASE2_V1_VS_15_PREREG.md` 第 B 節；`V1_INVENTORY.md` 方案 (a)；`NFT_OFFICIAL_RUBRIC_AUDIT.md`。

## 1. 環境（叢集 `$ACESTEP_V1_ROOT`，預設為 `<EXPR4_ROOT>/../acestep_v1/`）

| 項目 | 內容 |
| --- | --- |
| `weights/` | HF `ACE-Music/ACE-Step-v1-3.5B` @ `82cd0d7b6322bd28cd4e830fe675ddb6180ce36c`（Apache-2.0，未 gated），14 個檔案，8,275,795,939 bytes，唯讀 |
| `weights_manifest.json` | 每個檔案的 sha256 與大小（LFS 檔另與 HF metadata 比對）。檔案本身 sha256 = `5a360f6d…c945`，寫死在 `V1_ACESTEP.weights_manifest_sha256`。重啟後已整包重算 sha256：14/14 相符、無多餘檔案（`logs/reverify_20261220T071944Z.json`） |
| `repo/` | GitHub `ace-step/ACE-Step` @ `2571b814cadfee592e10db0daa14a629148981e9`，唯讀。policy 會用到 13 個上游檔案，sha256 寫死在 `UPSTREAM_SHA256`，載入時逐一重算比對 |
| `pydeps/` | `uv pip install --target --no-deps`，只裝 gcca venv 沒有的 22 個套件：pypinyin、py3langid、hangul-romanize、num2words、spacy 3.8.4，以及它們的依賴。constraints 檔鎖定 gcca venv 的版本。gcca venv 前後的 freeze 相同（sha256 `016b6b2c…`），**沒有安裝任何東西到 gcca venv** |
| `env_manifest.json` | 登入節點的 import 檢查結果：alias import 不改 torch 全域旗標、pydeps 沒有遮蔽 venv 套件、50 步 scheduler grid、`[Instrumental]` 歌詞 id（簡化路徑與上游完整路徑一致）、UMT5 tokenizer 可載入 |

**路徑：** 優先讀 `$ACESTEP_V1_ROOT`，否則用 `<$EXPR4_ROOT>/../acestep_v1`。controller 的 env 不需要修改。

**pydeps 的用法：** policy 本身不載入這些語言套件。歌詞固定為 `[Instrumental]`，token id 寫死為 `[261, 259, 1, 718, 1951, 763, 56, 1, 2]`。這組 id 由兩處驗證：

- `env_manifest.json` 中，上游 `tokenize_lyrics`（VoiceBpeTokenizer＋LangSegment）的結果與簡化路徑相同；
- S1 smoke 在**另一個 process** 執行上游 tokenizer 並比對。該 process 用 `-I` 啟動，pydeps 接在 `sys.path` 尾端。

因此 spacy、thinc 等不會進入訓練／生成的 process。

## 2. 程式變更（`expr4/`，基準為 a40457c）

| 檔案 | 變更 |
| --- | --- |
| `algorithms/v1_config.py`（新） | 輕量模組，沒有模型或 GCCA 的 import：pinned 身分、`V1_ACESTEP` 區塊、`v1_train_section`、frame／長度／裁切、latent 排列換算、`v1_root` |
| `algorithms/policy_v1.py`（新） | `ExprV1Policy`、權重與上游驗證、alias import、PEFT 注入、`build_policy_v1`、`code_record` |
| `ext/train_variant.py` | 新增 override `backend: acestep_v1`（僅限 NFT，值不對即拒絕）。v1 run 會：建 v1 policy；自產 round 0（零效果檢查後，以 B=0 生成驗證集）；在 checkpoint code record 加入 `policy_v1.py`、`v1_config.py`、上游 sha 清單的 hash 與 manifest sha |
| `ext/gen.py` | `sampler()` 若遇到 policy 自帶的 `sampler_override` 則改用它；`_policy()` 遇 v1 config 時建 v1 policy（共用 `inference._POLICY` 快取） |
| `ext/run_ext.py` | 新 handler `v1_smoke`；`CODE_FILES` 加入 `policy_v1.py`、`v1_config.py`；`gen_eval` YAML 可寫頂層 `backend: acestep_v1`（resolve 時先換成 v1 train 區塊）。訓練 YAML 頂層寫 backend 會被拒絕，必須放在 `overrides` |
| `ext/v1_smoke.py`（新） | S1／S2／S3 smoke handler |
| `ext/experiments/P2_V1_*.yaml`（新，5 個） | 見第 6 節 |
| `tests/test_policy_v1.py`、`tests/v1_fakes.py`、`tests/test_policy_v1_upstream.py`、`tests/data/legacy_train_fingerprints.json`（新） | 見第 7 節 |

**未修改：** `algorithms/policy.py`、`train.py`、`common.py`、`inference.py`、`algorithms/diffusion_nft.py` 與 tnft 均未修改。正式 1.5 Trainer 的 code record 不變。

**影響：** `ext/train_variant.py` 的 hash 改變。因此**用新 bundle 去 resume 舊 bundle 的 ext run，會被既有的 code 檢查拒絕**。v1 項目應用獨立的 reviewed bundle，舊 run 繼續用原 bundle。

## 3. 與 1.5 的語意對應

| 介面 | v1 實作 |
| --- | --- |
| LoRA | r 8、α 8、dropout 0，目標為 24 個 block 的 `attn` 與 `cross_attn` 的 `to_q`、`to_k`、`to_v`、`to_out.0`（共 192 個模組）。`add_q/k/v_proj` 與 `to_add_out` 不加 adapter；S1 用 hook 檢查它們在 DiT 呼叫中從未被執行 |
| LoRA dtype／init | adapter 為 fp32。1.5 的 `get_peft_model` 以 autocast_adapter_dtype 轉成 fp32，叢集 smoke 記錄 `init_dtype=float32`。v1 用 `inject_adapter_in_model` 後明確轉 fp32，結果相同。A 由 `GuidedPolicy.init_lora`（同一函式物件）以 CPU generator、seed 42、名稱排序做 kaiming_uniform；B = 0 |
| capture／assign／use_state／update_old | 直接綁定 `tnft.generator.NFTGenerator` 的原函式，未重寫。old decay 為 type 1：d = min(.5, .001·step) |
| 精度 | 底座權重 bf16。`sample` 與 `velocity` 在 bf16 autocast 下執行（同 1.5）。text encode 與 DCAE decode 照 v1 pipeline，用 bf16、無 autocast。tf32 關閉 |
| 取樣器 | 照搬 v1 `text2music_diffusion_process` 的非 CFG 分支：上游 `FlowMatchEulerDiscreteScheduler(1000, shift 3.0)`、`set_timesteps(50)`；noise 為 `randn_tensor((1,8,16,108), [Generator(device).manual_seed(seed)], bf16)`；每步一次條件式 decode，timestep = σ·1000（float32）；`scheduler.step(omega=0)` |
| `policy.ts` | 即時 scheduler 的 `sigmas`（51 點，ts[0]=1，ts[50]=0），必須與寫死的 `TS50` 逐位元相同。NFT 的 t=ts[j] 經 ×1000 後與 `scheduler.timesteps[j]` 逐位元相同（S1 檢查；上游 tiny-model 測試另驗 velocity 等於取樣器的 DiT 呼叫） |
| latent 排列 | v1 為 [1,8,16,T]，trainer 看到的是 [1,T,128]（`permute(0,3,1,2).reshape`）。`nft_loss` 對所有元素取平均，排列方式不影響 loss |
| 條件 | UMT5 last_hidden_state（max_length 256）、speaker 為 zeros(1,512)、歌詞 id 如上，交給 `transformer.encode`。`enc` 為 bf16，`enc_m` 保持 float32（與上游相同，不轉型） |
| round 0 | 正式 `_shared_round0` 是 1.5 的音檔，不能沿用。v1 run 在自己的 `val/round_000` 先做零效果檢查，再以 reference state 生成 20 首，COMPLETE.json 標記 `backend` |
| DitProbe | `policy.model.decoder` 為包住 `transformer.decode` 的 nn.Module，一律以 kwargs 呼叫。CFG 1 時應為 `dit_calls=50`、`dit_rows="1"`、`uncond_null=""`，既有 `dit_ok` 不需修改 |
| DDPO | 不支援（v1 沒有 Flow-SDE rollout）。`backend` 配 DDPO 會被拒絕；`trajectory` 會丟出 NotImplementedError |

## 4. 無法對齊的變數（必須在結果中註明）

| # | 變數 | ACE-Step 1.5（現有實驗） | ACE-Step v1（本研究） |
| --- | --- | --- | --- |
| 1 | 架構與規模 | 1.5 Base DiT（GQA attention），latent 25 frame/s | 3.5B linear-attention DiT（24 block、2560 維），latent [8,16,T]，約 10.77 frame/s，10 s 約 108 個 token |
| 2 | 文字編碼器 | Qwen3-Embedding | UMT5-base（768 維），另有 speaker（0）與歌詞 conformer 分支 |
| 3 | LoRA 參數數量 | 5,505,024（q/k/v/o_proj） | 預估 192 × 8 × (2560+2560) = 7,864,320。實際值由 S1 記錄（`lora_layout.n_params`） |
| 4 | vocoder 頻寬 | 1.5 VAE | v1 的 mel vocoder 上限約 16 kHz。centroid、rolloff、hf_ratio 與 1.5 不可直接比較，只看各自相對 Base 的變化 |
| 5 | shift | 1.0 | 3.0（v1 pipeline 寫死）。grid 前段較密，74% 的步落在 t>0.5 |
| 6 | Euler omega | 無 | 0（不做均值縮放）。ω'=1，但上游 step 會在 bf16 計算 (dx−m)+m，與純 Euler 有捨入差異。我們照用上游 step |
| 7 | 長度 | 250 frame，剛好 10 s | 108 frame 解碼成約 10.031 s（48 kHz 約 481,489 samples），**從尾端裁到 480,000**（約 31 ms）。見第 5 節 |
| 8 | noise | 1.5 的 latent 形狀 | 相同的 `seed_for` 整數，但形狀不同，**不是同一組 noise**，只對齊 seed ID |
| 9 | autocast | 1.5 stock 在 autocast 下 | v1 stock pipeline 不用 autocast。本實作的 decode 在 autocast 下執行（為了配合 fp32 LoRA），因此「v1 Base」與上游 pipeline 輸出有數值差異（非逐位元） |
| 10 | guidance | CFG 1 | CFG 1。v1 的 APG／ERG 路徑不在本研究範圍，`sampler_override` 拒絕 CFG≠1 |
| 11 | round 0 | 共用 `_shared_round0` | 每個 v1 run 自產，seed 相同 |
| 12 | 歌詞 | `[Instrumental]` 交給 1.5 的歌詞路徑 | 相同字串，經 v1 歌詞 tokenizer 得 9 個 id（含 2 個 `[UNK]`，為上游行為） |
| 13 | M3 與評估 | M3、CLAP、KL-PaSST、FAD、spectral | 完全相同（同一套 D100、同一個 evaluator） |

## 5. 預註冊偏差：尾端裁切

Expr4 的 `check_audio` 要求每首剛好 `duration_s × 48000` 個 sample，而且「不 pad、不裁切」。v1 的長度粒度是 1 frame = 4096/44100 ≈ 92.9 ms：

- 107 frame 只有 477,031 個 sample，不到 10 s；
- 108 frame 有 481,489 個 sample。

因此 v1 一律生成 108 frame，然後**只保留前 480,000 個 sample**（`v1_config.trim_tail`）。若解碼結果短於 480,000，直接拒絕。

- 每首實際解碼長度記在 `policy.last_decode_samples`，S1 也會記錄。
- 被裁掉的是最後約 31 ms，不經過 M3 或任何指標。
- 這是 v1 組專屬的偏差，1.5 組不受影響。

## 6. 實驗 YAML

| ID | 類型／卡 | 內容 | controller |
| --- | --- | --- | --- |
| `P2_V1_smoke_5090` | v1_smoke／lane 0 | S1–S3。limits 用卡的容量（30／31.5 GB） | 45 min、48 GB、8 CPU、after [] |
| `P2_V1_smoke_ws2` | v1_smoke／lane 1 | 同上。limits 15.0／15.5 GB（prereg：5070 Ti 峰值 ≤15 GB）；`ws2_shared_clap: true` | 75 min、48 GB、8 CPU、after [] |
| `P2_V1_base_evd` | gen_eval／lane 0 | v1 Base，D100 × k0、CFG 1、50 步；m3、clap、kl、fad、spectral，含 embeddings。另與 X01 的 1.5 Base 做描述性比較 | 45 min、40 GB、8 CPU、after [smoke_5090] |
| `P2_V1_nft_formal_s42` | train_variant／lane 0 | `backend: acestep_v1`，c_ref 1e-4，200 輪，最後做 EVD | 105 min、40 GB、6 CPU |
| `P2_V1_nft_strong_s42` | train_variant／lane 0 | 同上，c_ref 1 | 105 min、40 GB、6 CPU |

兩個訓練組的 `after` 均為 [smoke_5090, smoke_ws2, base_evd]，即 prereg 的「短程 → 200 輪」gate。

**時間估計依據：**

- **1.5 對照：** 1.5 的 NFT 200 輪＋EVD 在 5090 上約 51 分鐘（`minutes_estimate` 51）。
- **v1 額外成本：** 自產 round 0（20 首），以及每次載入時約 8.3 GB 的整包 sha256（約 1–2 分鐘）。
- **安全係數：** v1 每首生成時間尚未實測，乘以約 1.35，估 70 分鐘；controller 為 ceil(1.5×70) = 105。
- **smoke 估計：** S3 兩次各 3 輪（約 52 首生成＋評分），5090 約 30 分鐘、5070 Ti 約 50 分鐘。
- **修正：** S1 會記錄每首秒數，coordinator 可據此調整。

## 7. Smoke 驗收標準（`ext/v1_smoke.py`，全部通過才 PASS）

各階段依序執行；前一階段失敗，後面不執行（記為 `sX_ran: false`）。

**S1：**

- `gpu_type`：卡型與 YAML 相符。
- `s1_lyric_ids_match_upstream`：policy 的歌詞 id 與另一 process 中上游 tokenizer 的結果相同。
- `s1_vocab_sha256`。
- `s1_grid_is_TS50`。
- `s1_train_timestep_equals_sampler`：t·1000 與 `scheduler.timesteps` 逐位元相同。
- `s1_lora_layout`：24 個 block、192 個模組，只有 attn／cross_attn 的四種投影，add_* 沒有 adapter。
- `s1_lora_fp32_trainable_only`。
- `s1_add_proj_off_compute_path`：add_* 在 DiT 呼叫中被執行 0 次。
- `s1_lora_zero_effect`：B 全為 0，速度相對差 ≤ 1e-5。
- `s1_clips_10s_48k`：2 首，每首 480,000 samples。
- `s1_clips_not_silent`。
- `s1_tail_cut_lt_50ms`。
- 只記錄、不判定：同 seed 重生成的最大差、VRAM、每首秒數。

**S2：**

- `s2_m3_finite`。
- `s2_gpu_used_le_<limit>`：由 nvidia-smi 量測整張卡的用量，含同卡上的 M3 server。

**S3：** 跑兩次 `train_variant.run_smoke`，先用 mock RM，再用 M3。每次都是 `{backend: acestep_v1, rounds: 3}` 經 ExtTrainer 訓練，並在第 2 輪後做 resume 測試。

- `s3_*_pass`。
- `*_nft3_resume_restores_state`。
- `*_run_verified`、`*_counts`。
- `*_grad_finite_nonzero`、`*_rewards_finite`、`*_one_step_per_round`。
- `*_trainer_vram_le_<limit>`、`*_gpu_used_le_<limit>`。

## 8. 驗證

- **本機（Windows，torch 2.7.1，沒有 peft／diffusers）：** `tests/test_policy_v1.py` 共 15 項，用 fake v1 模型（24 block）跑真的 policy、trainer 與 `nft_update`。涵蓋：
  - 長度／裁切；
  - latent 排列互逆；
  - TS50 等於上游 scheduler 公式；
  - backend override 的解析與拒絕；
  - **110 個舊 fingerprint 逐位元不變**（與 a40457c 基準計算的 `tests/data/legacy_train_fingerprints.json` 比對）；
  - 5 個 YAML 的 plan、lane 與上限；
  - policy 介面：seeded fp32 init、零效果、梯度只流向 LoRA、取樣決定性、DitProbe；
  - NFT 更新；
  - ExtTrainer 端到端（自產 round 0、code record）；
  - resume smoke；
  - S1 handler。
- **叢集登入節點（CPU，gcca venv）：** `tests/test_policy_v1_upstream.py` 用真的上游 alias import、真的 PEFT 注入 tiny 隨機初始化的 `ACEStepTransformer2DModel`、真的 scheduler step 與 randn_tensor。另驗 velocity 與取樣器的 DiT 呼叫逐位元相同。
- **未驗證（需要 GPU smoke）：** 真實權重載入、bf16 autocast 下的數值、VRAM、每首生成時間、M3 在 v1 音訊上的行為、5070 Ti 的 15 GB 上限。
