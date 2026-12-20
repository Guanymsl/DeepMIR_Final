DISPOSITION: ADOPT_AFTER_FIXES
CHECKS: math=PASS code=FAIL baseline_unchanged=PASS tests=PASS

# 嘉元 `feat/nft-rubric-alignment`(9954a3b)獨立審查：數學 + 工程

- 審查日期：2026-12-20(台灣時間)
- 審查者：Claude(Opus 5.5)subagent。不是作者；與主研究對話同一模型家族，因此「獨立」只指沒有參與撰寫這份程式碼，也沒有先看作者以外的結論。
- 審查對象：`origin/feat/nft-rubric-alignment` 唯一的新 commit `9954a3b`(parent `af68e29`),共 10 個檔案,+2078/−39 行。
- 對照基準：`af68e29`(分支起點)、`c5fdfe1`(主研究 `codex/expr4-phase2` 目前 HEAD,多了 25n–25p)、官方 NVlabs/DiffusionNFT `cbb14f84`(repo 內 `temporal_nft/third_party/DiffusionNFT/train_nft_sd3.py`,未修改的上游檔)、我們的 `expr4/ext/docs/NFT_OFFICIAL_RUBRIC_AUDIT.md`(Rubric 論文 arXiv 2610.03589 逐項比對)。
- 主 worktree 全程唯讀：只用 `git diff`、`git show`、`git archive`、legacy `git merge-tree`(不寫入物件)。沒有 checkout、沒有 commit、沒有 push、沒有連叢集。

證據標記：**[C]** 程式碼明確顯示(附 `檔案:行號`);**[R]** 我實際執行驗證過;**[I]** 推斷;**[U]** 無法查證。
行號：嘉元的檔案以 `9954a3b` 為準;官方以 `train_nft_sd3.py@cbb14f84` 為準。

---

## 0. 結論摘要

1. **數學沒有錯。** NFT 目標函式檔 `temporal_nft/tnft/objective.py` 完全沒動(sha256 釘選仍通過)[R]。新增的 `batch_std` 和官方 `PerPromptStatTracker(global_std=True)`、Rubric A.5/A.10 的形式一致：每個 prompt 組內置中，除以整批的母體 std 再加 1e-4,最後裁到 ±5 [C]。loss 是對 P·G·t 個 (clip, t) 項取平均，每輪一次 clip、一次 step、一次 old 更新，和官方相同 [C]。EMA 衰減式與官方 `flow_grpo/ema.py` L25–26 相同，只差起始步數 1 步(可忽略)[C]。
2. **baseline 不變。** 所有新選項關閉時，訓練路徑與 af68e29 逐行等價 [C];正式、T33、DDPO-dual 的 fingerprint 和 ≥80 份既有 YAML 的 expected counts 都不變 [R]。例外有兩個：EVD 紀錄多了兩個 key;`policy.py` 與 `train_variant.py` 的 code hash 改變，所以舊 run 不能用新程式 resume。
3. **工程上有一個必定發生的 bug。** `P2_RUB_full_s42`(fp32)在 policy 建構時會當掉:`policy.py:203` 對 GCCA 的唯讀 property `decoder_dtype` 賦值。我用真實的 `Expr4Policy` 加上本機 GCCA `GuidedPolicy` 類別重現了這個錯誤，也驗證刪掉這一行即可修好 [R]。
4. **另一個會讓結果默默失真的 bug。** `run_smoke`(variants 型的 hook smoke)以及「呼叫端自帶 policy」的路徑，都只用正式設定建一次 policy,之後只重設 LoRA 數值。於是 `lora.r/alpha/target_modules`、`acestep.steps/shift`、`precision` 都不會生效，而且不會報錯 [C]。因此真模型 smoke 必須走獨立的 train_variant item(`--limit-rounds 3`)。
5. **研究設計風險(推斷):** 嘉元稱為「保守」的 lr 1e-4,在權重空間的每步位移仍約是已崩潰 approx 臂的 2.8–3.7 倍;lr 3e-4 版約是 8.5–11 倍(來自 LoRA r32/α64 + Gaussian 初始化，見 §5.2)。他的 YAML 相對 approx 臂同時改了 ≥12 個旋鈕，其中「每次更新的樣本 ×8」偏向穩定,「有效步長 ×3–11」偏向不穩定，結果無法歸因。
6. **研究誠信:** `P2_RUB_full_lr1e4_rc_s42` 疊加的 RC(κ=1)已經**未通過**預註冊的離線 gate O2(`PHASE2_W25I_PREREG.md:89,95`)。依該文件第 56、107 行，沒有新的預註冊不得進 RL。
7. **與 c5fdfe1 的整合:** `train_variant.py` 有 3 段純文字衝突，都很容易解。我在 scratch 試合併並解衝突後，全套測試 298 passed / 106 skipped / 1 failed;唯一失敗是既有的環境依賴測試 [R]。語意上的地雷:v1 backend 與新旋鈕組合時，有幾個旋鈕不會生效(§3.4)。

**判定:ADOPT_AFTER_FIXES。** 不能「不修改」直接當 opt-in 併入，原因是合併衝突 + fp32 bug + smoke 路徑 bug。不過只要解完 3 段文字衝突，不動任何演算法碼,`P2_RUB_full_lr1e4_s42`(bf16)就能放進一個新的、隔離的 wave bundle,以獨立 item 加 `--limit-rounds 3` 做真模型 smoke(§8)。

---

## 1. 審查範圍與方法

- 讀過的檔案：完整 diff `git diff af68e29 9954a3b`(2443 行，存於 scratch `rubric.diff`)、兩份 README、`policy.py`、`estimators.py`、`train_variant.py`、三份 YAML、`test_rubric_nft_alignment.py`、`local_rubric_study.py`。
- 對照讀過的檔案:`algorithms/diffusion_nft.py`、`algorithms/__init__.py`、`train.py`(Trainer)、`tnft/objective.py`、`tnft/generator.py`、本機 GCCA `gcca_experiment/src/gcca/ace_step/policy.py`、官方 `train_nft_sd3.py`(L169–189、L420–460、L565–569、L700–1047),以及官方 `flow_grpo/ema.py`(由 raw.githubusercontent 讀取 @cbb14f84)。
- 執行過的內容(皆在 scratch,CPU,`CUDA_VISIBLE_DEVICES=-1`、`PYTHONUTF8=1`):
  - (A) 嘉元的測試;
  - (B) 分支既有測試;
  - (C) af68e29 基準;
  - (D) 試合併到 c5fdfe1 後的全套測試;
  - (E) c5fdfe1 基準;
  - (F/G) 設定 `GCCA_ROOT` 後的分支與基準;
  - 用真實 `Expr4Policy` 類別、只把 ACE-Step 載入換成假 DiT 的建構重現腳本(`scratchpad/rubric_tools/repro_policy.py`)。
- 官方 repo 只核對和嘉元修改有關的點(EMA、advantage、loss 縮放、timestep、LoRA、old decay),沒有重做整份 audit。

---

## 2. 數學審查

| # | 項目 | 嘉元實作 | 官方 DiffusionNFT | Rubric 論文 | Original Expr4 NFT | 判定 |
|---|---|---|---|---|---|---|
| M1 | 正/負隱式策略 v± | 未改：`tnft/objective.py:24–25`,`v+ = βv_θ+(1−β)v_old`、`v− = (1+β)v_old−βv_θ` [C] | L934–937 | A.5 式(8),β=1 | 同 | ✔ |
| M2 | policy loss、adaptive weight | 未改：`objective.py:26–34`。fp64 detached 平均絕對誤差,`clamp_min(1e-5)`,`A_max/β·mean(r·L+ + (1−r)·L−)` [C] | L939–960 | 同 | 同 | ✔ |
| M3 | β 覆寫 `nft.beta` | `train_variant.py` apply_overrides,驗證 >0,寫入 `tc.diffusion_nft.beta`;`nft_update` 讀 `ncfg["beta"]`(`diffusion_nft.py:54`)[C] | config.beta | β=1 | 1.0 | ✔(三份 YAML 都沒改) |
| M4 | reward → 最適機率 r | 未改 `nft_weights`:`clamp(0.5 + A/(2·5), 0, 1)`(`diffusion_nft.py:26–29`)[C] | L910–929 | ρ = clip(A/(2A_max)+½) | 同 | ✔ |
| M5 | advantage 正規化 `batch_std` | `estimators.py:36–50`:`centered = R − mean_b`,`σ = std(R.flatten, ddof=0)`(raw)或 `std(centered, ddof=0)`(prompt_centered),`A = clip(centered/(σ+eps), ±5)`;eps 取 `tc.advantage.eps` = 1e-4(`train_variant.py:910`)[C] | `stat_tracking.py` global_std:每個 prompt 置中 / `np.std(本 epoch 全部 reward)+1e-4`(ddof=0)[C,出處依我們 audit §1.2] | 組內置中 / batch-wide σ_r(A.5 式 7、A.10) | 只在 G=4 組內：`(R−mean)/(pop std+1e-4)`(`algorithms/__init__.py:32–41`) | ✔ raw 對齊 Rubric。prompt_centered 是新變體，官方與 Rubric 都沒有 |
| M6 | 同一批內重複 prompt | 以 slot b 分組 [C]。R×P = 1000 列、200 個 prompt 依序循環，同一輪的 8 個 prompt 不會重複 [C] | 以 prompt 文字合併 | ? | — | ✔(本設定下等價) |
| M7 | loss reduction 與梯度縮放 | `_run_batch_round` 把 P·G 個 item 一次交給 `nft_update`。後者每個 (clip, t) backward `loss/(len(items)·len(js))` = `/(32·39)`,一次 `clip_grad_norm_(1.0)`、一次 `opt.step()`、一次 `update_old(r)`(`diffusion_nft.py:58,65–69`;`train_variant.py:930`)[C] | `loss/(grad_accum·num_train_timesteps)`,也就是對 step 內所有樣本 × timestep 取平均(L801、L983);nft config 每 epoch 1 個 step | 推測同官方 | 每輪 16 項取平均 | ✔ |
| M8 | 參考項 c_ref | 未改公式;YAML 用 1e-3 [C] | train.beta = 1e-4 | β_KL = 1e-3 | 1e-4 | ✔(數值依 Rubric) |
| M9 | old policy 衰減 | 每輪(= 每個 optimizer step)一次 `update_old(r, type 1)`,`d = min(0.5, 0.001·r)`(`tnft/generator.py:84–96`)[C] | `return_decay(global_step, 1)`,每 epoch 一次(L1034–1039) | 同 | 同 | ✔ |
| M10 | EMA | `ema_decay_at(s) = min((1+s)/(10+s), d)`(`train_variant.py:330–333`),s 從 0 起算;每次 step 後在 CPU fp32 更新;初值是訓練開始時的初始 LoRA(`:749`、`:810–816`)[C] | `get_current_decay = min((1+s)/(10+s), decay)`(`ema.py` L25–26);呼叫 `ema.step(params, global_step)` 前 `global_step` 已經 +1(L1022 → L1029),所以第一次 s=1,d=2/11 [C] | 有 EMA,細節未寫 | 無 | ✔,只差一步(嘉元首步 d=0.10,官方 0.18;到 s≥80 都封頂 0.9)。可忽略 |
| M11 | EMA 用途 | `validate()` 與 `run_evd()` 在 `use_for_eval` 時**只**用 EMA 權重(`:1139–1151`、`:1375–1383`)[C] | 評估與存檔都用 EMA(L220–221、L342–345) | 未寫 | — | ✔ 對齊官方。但評估結果和其他 raw 權重臂不可直接比(§7) |
| M12 | timestep 取樣 | 每個 clip 對 `steps=40` 做 `randperm` 取 39 個;seed 由 (r, b, k) 決定(`train_variant.py:785–797`)[C] | 每個樣本對取樣網格 randperm,取 `int(0.99·num_steps)` 個(L569、L810–816) | 40 取 39 | 50 取 4 | ✔ |
| M13 | flow shift / 網格 | policy 由 `tc.acestep` 建構 `time_grid(K, shift)`,`t_s = s·t/(1+(s−1)t)`(GCCA `policy.py:79–83`)[C]。重現腳本測得 K=40,訓練網格中 t>0.5 的比例 = 0.750 [R] | SD3 shift 3 | 未寫(v1 預設 3) | shift 1,比例 0.50 | ✔。stock ACE-Step 1.5 sampler 在 shift=3 時的實際網格是否與 `time_grid` 完全相同 [U](本機沒有 ACE-Step 1.5 原始碼);NFT 從 x0 重新加噪，這不影響正確性 |
| M14 | 速度預測(fp32 路徑) | `policy.py:212–223` 與 `NFTGenerator.velocity`(`generator.py:71–81`)相同，只去掉 autocast [C] | — | fp32 | bf16 autocast | ✔(公式) |
| M15 | Gaussian LoRA 初始化 | `A ~ N(0, (1/r)²)`(std = 1/r),`B = 0`,每個參數由 seed 決定(`policy.py:52–66`)[C];實測 std 0.0304,1/r = 0.03125 [R] | PEFT `init_lora_weights="gaussian"` = std 1/r(L431) | Gaussian | kaiming_uniform(a=√5),std ≈ 1/√(3·d_in) | ✔ |
| M16 | prompt-contrastive | `R' = R(x, c_b) − α·mean_{b'≠b} R(x, c_{b'})`(`train_variant.py:880–897`)[C]。α=1 時，任何與文字無關的可加項 b(x) 都會被精確消去 | 無 | 無 | 無 | 數學正確。但它同時消去與文字無關的**真實品質**訊號，見下 |
| M17 | RC 在多 prompt 路徑 | 先對 `rewards_work` 做 `spectral_band_correction`,再算 advantage(`:902–905`)[C] | — | — | w25i 同式 | ✔ 公式。但 RC 本身 gate 未過(§7) |

**沒有找到符號、reduction 維度、除錯分母或 advantage 方向的錯誤。** advantage 方向：reward 高 → A>0 → r>0.5 → 權重落在 positive 項 → 把 v+ 拉向 x0,正確。

**M16 的補充 [I]:**
- X05 量到 M3 對「正確 vs 錯配文字」的分數差只有 +0.009。這個數字是 README 引用的，我沒有重算。
- 若此數字成立,`R'` 的變異幾乎都來自雜訊。`batch_std` 又會把它重新放大到單位變異數，等於在雜訊上訓練。
- 「零額外 rollout」屬實，但每輪要多做 32 × 7 = 224 次 M3 評分(reward 成本 ×8),所以不是零成本。

---

## 3. 工程審查

### 3.1 所有新選項關閉時，訓練路徑是否與舊碼相同(baseline_unchanged = PASS)

逐一核對新分支 [C]:

- `ExtTrainer.__init__`:P=1、advantage ≠ batch_std 時 `use_batch_path=False`(`:716`)。LOG_FIELDS 只在欄位真的改變時才覆寫(`:726–733`)。RC 與 AR 的欄位串接順序和舊碼相同。
- `round_seeds`、`timesteps`、`noise_seeds`:P=1 時 seed 的推導與舊碼逐字相同(`:778–807`)。
- `run_round`:`use_batch_path` 為 False 時走原路徑。新增的 `_update_ema`(ema None)與 `_check_abort_refdev`(None 時直接 return)都不會作用。
- `validate`:`ema_cfg is None` 時直接 `super()`。
- `shared_round0`:steps 50 / shift 1 / bf16 時走原分支;新增的 `or lora_changed` 為 False。
- `default_evd`:steps 取自 cfg,formal = 50,等於原本寫死的 50。
- `reset_policy`:kaiming 分支條件與舊碼等價。
- `policy.py`:`lora` dict 只濾掉 `init`(formal 沒有這個 key);`velocity`/`sample` 在 `_decoder_fp32` 為 False 時直接 `super()`。

測試佐證 [R]:嘉元的 `test_backward_compatibility_and_existing_yamls` 通過。它釘住正式 fingerprint `6dd49a65…`、T33 `14621412…`、DDPO-dual `27915475…`,以及 ≥80 份既有 YAML 的 expected counts。分支既有測試與 af68e29 的結果逐字元相同(§6)。

例外(不影響訓練):
- (a) `run_evd` 的紀錄對**所有** run 都多寫 `eval_lora_sha256`、`ema_used`,log 文字也改了(`:1393–1404`)。
- (b) `policy.py` 和 `train_variant.py` 的 sha 改變，正在跑的 run 若換成新程式碼會被 `load_state_dict` 拒絕 resume(`train.py:237–247` 檢查 code record)。所以**只能以新的 snapshot bundle 部署，不能熱換進執行中的 snapshot**。

### 3.2 Bug 與缺陷

| ID | 嚴重度 | 位置 | 內容 | 證據 |
|---|---|---|---|---|
| E1 | **阻擋(fp32 YAML)** | `expr4/algorithms/policy.py:203` | `self.decoder_dtype = torch.float32`。GCCA `GuidedPolicy.decoder_dtype` 是沒有 setter 的 `@property`(`gcca_experiment/src/gcca/ace_step/policy.py:181–183`),NFTGenerator/DDPOGenerator 都沒有覆寫，所以會丟出 `AttributeError: property 'decoder_dtype' of 'Expr4Policy' object has no setter`。叢集在 12/15 的 smoke manifest 記錄的 `policy_py_sha256` 是 `a946dd93adfe0215…`,與本機這份 GCCA 相同 | [R] 用真實 `Expr4Policy`、本機 GCCA 類別、假 DiT 重現：`P2_RUB_full_s42` 失敗,`P2_RUB_full_lr1e4_s42` 建構成功。刪掉這行後兩者都成功,`decoder_dtype` 自動回報 fp32 [R] |
| E2 | 阻擋(fp32 YAML,未驗證) | `policy.py:225–234` | fp32 路徑的 stock 取樣去掉了 bf16 autocast,但只有 `model.decoder` 轉成 fp32。condition encoder、文字編碼器、VAE 仍是 bf16,在 ACE-Step 內部可能出現 dtype 不符的 matmul 錯誤 | [U] 本機沒有 ACE-Step 1.5 原始碼(`third_party/ACE-Step-1.5` 只有 docs)。必須由真模型 smoke 驗證 |
| E3 | **阻擋(smoke 方法)** | `train_variant.py:1656–1671`(`run_smoke`)、`:1541–1544`(`run()` 帶入 policy)、`:1424–1461`(`reset_policy`) | policy 以正式 base config 建一次，之後只重設 LoRA 數值。`lora.r/alpha/target_modules`、`acestep.steps/shift`、`precision` 都**默默不生效**。具體後果:(i) Gaussian 以 r=32 的 std 1/32 灌進 r=8 的矩陣;(ii) trainer 用 `randperm(40)` 的索引去取 50 步、shift 1 的網格(只訓練到 t ≥ 0.22),rollout 仍是 50 步、shift 1;(iii) local round-0 被標成 steps 40 / shift 3,實際卻用 formal sampler 生成 | [C] |
| E4 | 中(整合) | `train_variant.py` apply_overrides、c5 的 backend 區塊 | 與 c5fdfe1 的 v1 backend 組合時:`precision: fp32` 只在 `Expr4Policy` 處理,`ExprV1Policy` 有自己的 `decoder_dtype`/`sample`/`velocity`(c5 `policy_v1.py:306–377`),所以被忽略;`lora.target_modules`、`acestep.*` 在 backend 之後套用，會覆蓋 `v1_config.v1_train_section`(c5 `v1_config.py:71–76`)設好的 V1 目標與網格 | [C] |
| E5 | 低 | `train_variant.py:487–490` | P=1 + `advantage: batch_std` 也會走 `_run_batch_round`,但 adaptive_g / prompt_sampling 的拒絕條件只在 P>1 時檢查。這兩者與 IW loss_scale 會被默默忽略 | [C] |
| E6 | 低 | `:880–905` vs `_rc_row_ok` `:1597–1617` | PC + RC 同時開時,`_rc_row_ok` 用 `raw_rewards` 重算 RC,但訓練實際是對 `raw − α·mismatch` 做 RC,所以 `rc_columns_consistent` 會判 FAIL。三份 YAML 都沒有這個組合 | [C] |
| E7 | 低 | `:1161` | local round-0 的觸發條件寫死 formal 值(50 / 1.0 / bf16),應改為與 base config 比較。round-0 的 COMPLETE.json 缺 `round`、`n`、`mean_m3`,格式與其他 round 不一致 | [C] |
| E8 | 低 | `policy.py:197` vs `train_variant.py:1440–1445` | 建構時的 Gaussian 值在 fp32 轉換前寫入，所以四捨五入到 bf16;`reset_policy` 的 Gaussian 分支則在 fp32 重新初始化。`run()` 一定會呼叫 `reset_policy`,所以實際訓練的初值是 fp32 版。結果有決定性，但「build-time init」的紀錄 ≠ 實際初值 | [C] |
| E9 | 低 | GCCA `policy.py:140` | `lora.alpha` 的驗證允許浮點數，但 GuidedPolicy 用 `int(alpha)` 建 LoRAConfig,非整數 α 會被默默截斷 | [C] |
| E10 | 低(可解釋性) | EVD | 40 步 / shift 3 的 run 用 40 步 / shift 3 做 EVD(`:1355–1358`,正確);但 GQ 比較所需的 Base(B=0)EVD 要在同一卡、同一 sampler 下重做，分支沒有提供這個 item | [C] |

### 3.3 dtype、device、seed、記憶體、時間

- **dtype:** bf16 路徑與舊碼相同。fp32 路徑見 E1、E2。LoRA master 與 EMA 都是 fp32;EMA 存在 CPU [C]。
- **device:** EMA、old、ref 狀態在 CPU(`capture()` 為 `.float().cpu()`,`generator.py:33`),每次 `use_state` 都在 CPU 與 GPU 間搬運。與舊碼同型 [C]。
- **seed 決定性:** rollout seed、timestep、noise 都由 `C.seed_for(…, r, b, k[, j])` 決定 [C]。嘉元的 e2e 測試只驗證 resume 後狀態被還原(ema/raw sha 相同),**沒有**比較「中斷再續跑」與「不中斷」到第 4 輪是否逐位元相同(`test_rubric_nft_alignment.py` 約 535–551 行)。所以 README 的「bit-exact resume」只部分被測到。
- **VRAM [C+I]:**
  - `nft_update` 每個 (clip, t) 各做一次 backward,計算圖立即釋放(`diffusion_nft.py:40–64`),VRAM 與 P、G、t 無關(`IMPL_NOTES_TRAIN.md:61` 也這樣記錄)。
  - 正式 NFT 實測 trainer 7.14 GB、整卡 10.91 GB(含 M3 伺服器,5070 Ti;`final_report.md` §5)。
  - r32 的 LoRA 有 22,020,096 個參數(正式 r8 為 5,505,024 的 4 倍)。fp32 參數 + 梯度 + Adam 約 0.35 GB。
  - **bf16 版兩張卡都放得下，不需要再做 micro-batch 或 gradient accumulation。**
  - fp32 decoder 的權重與 activation 都變 2 倍。DiT 參數量我沒查到;若照 README 的 2B,估 trainer 約 12–14 GB,整卡約 16–18 GB:5090 可以,5070 Ti 不安全 [I]。
  - README 寫的「需 48GB+」與這個分析不符。
- **CPU RAM:** 每輪暫存 32 首波形，約 123 MB,可忽略。checkpoint 含 lora、old、Adam×2、EMA,約 5 × 88 MB ≈ 0.44 GB(r8 的 4 倍);`latest` 每輪重寫一次 [I]。
- **時間 [I]:** 以正式 NFT 在 5070 Ti 的實測換算：每輪 rollout 6.07 s / 4 首 @50 步,update 2.69 s / 16 項(`P1A_LEARNING_CURVE_AND_REWARD_HACKING.md` §5)。
  - 嘉元 bf16 每輪：rollout 32 首 × 1.2–1.5 s ≈ 39–49 s,update 1248 × 0.168 s ≈ 210 s,合計 ≈ 250–260 s。125 輪約 8.7–9 h(5070 Ti),另加驗證與 EVD。
  - 5090 的倍率未量測，若約 1.7 倍，大約 5.3 h,和 YAML 的 `minutes_estimate 320` 相近。
  - 5070 Ti 會超過 `controller.minutes 480`。
  - fp32(`build_policy` 關閉 tf32,`policy.py` build_policy)估計再慢約 2 倍，可能超過 540 分鐘，只能依賴 `latest` 續跑。
  - approx 臂約 32 s/輪 ≈ 67 min,嘉元臂約是它的 7.8 倍。
  - **建議由 smoke 實測 s/輪後再設定 controller minutes。**

### 3.4 與 c5fdfe1(25n–25p)的衝突

- 用 `git merge-tree af68e29 c5fdfe1 9954a3b`(legacy,不寫物件)檢查：只有 `expr4/ext/train_variant.py` 有 3 段文字衝突 [R]:
  1. 模組 docstring 的 override 說明(約 L64);
  2. `apply_overrides` 的 `known` 集合(約 L320),取聯集並加入 `"backend"`;
  3. `shared_round0` 的 docstring。
- 合併後的程式順序是 v1 `_own_round0` 判斷在嘉元的 local round-0 判斷之前，語意正確 [C]。
- 在 scratch repo 依上述方式解衝突後，全套測試:298 passed / 106 skipped / 1 failed(環境依賴，與 c5 基準相同)[R]。
- 25n(adaptive reference s43/s44 只有 YAML)、25o(matched-LR 的 YAML 與文件)沒有程式碼衝突 [C]。
- 25l/25n 的 adaptive reference 控制器在多 prompt 路徑有接上(`:944–955`,與單 prompt 路徑同式)[C]。
- 25p 的 v1 backend 有語意地雷(E4)。

### 3.5 測試覆蓋缺口

- 嘉元的測試把 GCCA 的 `GuidedPolicy` 與 `tnft.ddpo.DDPOGenerator` 整個換成空殼(`test_rubric_nft_alignment.py:66–90`),改用自寫的 `StandaloneRFPolicy`。
  - 因此 `Expr4Policy` 的 fp32 路徑、真實 policy 上的 Gaussian 初始化、真實 sampler 的 local round-0、EVD steps 都**沒有被測到**。E1 就是這樣漏掉的。
- 測試會改寫全域 `sys.modules["gcca…"]`、`sys.modules["tnft.ddpo"]` 與 `algorithms.setup_paths`(同檔 `:59–93`)。合併後的全套測試仍然全過，沒有看到污染 [R],但這種寫法很脆弱。
- `local_rubric_study.py` 是合成環境，只能當工程證據，見 §7。

---

## 4. 修改分類

| 修改 | 位置 | 分類 |
|---|---|---|
| `batch_std`(raw) | `estimators.py:33–50` | official / Rubric alignment |
| `batch_std`(prompt_centered) | 同上 | 新變體(非官方) |
| `prompts_per_round > 1` 多 prompt 累積路徑 | `train_variant.py:852–960` | official / Rubric alignment(工程功能) |
| `acestep.steps` / `acestep.shift` 覆寫 | apply_overrides | hyperparameter(對齊 Rubric 網格) |
| `train_timesteps_per_sample: 39` | 既有 override | hyperparameter |
| adapter EMA + 評估用 EMA | `:330–333`、`:810–816`、`:1139–1151`、`:1375–1383` | official alignment |
| `nft.beta` 覆寫 | apply_overrides | hyperparameter 開放(正式值不變) |
| `c_ref = 1e-3` | YAML | hyperparameter(Rubric) |
| `abort_reference_deviation` | `:818–829` | 新安全機制(TDNFT R2 作法，非官方也非 Rubric) |
| `rounds: 125` | YAML | hyperparameter |
| LoRA r/α/target、Gaussian 初始化 | `policy.py:52–66,183,196–197` | official / Rubric alignment(含初始化方法) |
| `weight_decay` | apply_overrides | hyperparameter(官方) |
| `precision: fp32` | `policy.py:200–234` | hyperparameter(Rubric)——**含 bug E1** |
| `prompt_contrastive` | `:880–897` | **新方法** |
| RC 在多 prompt 路徑 | `:902–905` | 重用既有 w25i 方法(gate 未過) |
| steps/shift/precision 改變時生成 local round-0 | `:1153–1176` | 工程必要修正(避免誤用 50 步快取) |
| `default_evd` 依 cfg 取 steps | `:1355–1358` | 工程修正(避免 40 步 run 被 50 步評估) |
| `reset_policy` 的 Gaussian 分支 | `:1440–1445` | 工程 |
| 既有 bug 的修正 | — | **無**(README 稱為「缺失作法」,不是 bug) |

---

## 5. 旋鈕差異：嘉元三份 YAML vs 已崩潰的 `P2_RUB_approx_ws2_s42`

approx 臂的結果(caller 提供;repo 內沒有提交的結果檔，我無法獨立查證 [U]):相對 Base,FAD +13.5、CLAP −.23、M3 −3.36(reward 與品質同時下降)。

### 5.1 對照表

`J-full` = `P2_RUB_full_s42`,`J-1e4` = `P2_RUB_full_lr1e4_s42`,`J-rc` = `P2_RUB_full_lr1e4_rc_s42`。官方與 Rubric 的值取自 `NFT_OFFICIAL_RUBRIC_AUDIT.md` §1.2、§2.1。

| # | 旋鈕 | approx(崩潰) | 嘉元 J-full / J-1e4 / J-rc | 官方 | Rubric 論文 |
|---|---|---|---|---|---|
| 1 | 每次更新的 prompt 數 P | 1 | 8 | 48 | 8 |
| 2 | G | 4 | 4 | 24 | 4 |
| 3 | 每次更新的樣本數 | 4 | 32 | 1,152 | 32 |
| 4 | advantage 正規化 | pooled:組內置中 / √(歷史各輪組內變異數的平均)(`estimators.py:74–76,147–160`),**不含 prompt 間變異** | batch_std raw:組內置中 / 32 首的母體 std(含 prompt 間變異) | 組內置中 / 1,152 首的 global std | 組內置中 / batch-wide σ_r |
| 5 | sampler 步數 | 50(Euler) | 40(Euler) | 10(DPM2;評估 40) | 40(DPM-solver) |
| 6 | shift | 1.0 | 3.0 | 3.0 | 未寫(v1 預設 3) |
| 7 | 每首訓練 timestep 數 | 39/50(78%) | 39/40(97.5%) | 9/10 | 39/40 |
| 8 | 訓練 t>0.5 的比例 | 50% | 75% | 約 70% | ?(shift 3 時 75%) |
| 9 | 每次更新的 (clip, t) 項數 | 156 | 1,248 | 10,368 | 1,248 |
| 10 | lr | 3e-4 | 3e-4 / 1e-4 / 1e-4 | 3e-4 | 3e-4 |
| 11 | LoRA r/α(α/r) | 8/8(1) | 32/64(2) | 32/64(2) | 32/64(2) |
| 12 | LoRA A 初始化 | kaiming_uniform,std ≈ 0.011–0.015 | Gaussian,std 1/32 = 0.031 | Gaussian(1/r) | Gaussian |
| 13 | LoRA 目標 | q/k/v/o_proj | 同(未覆寫) | SD3 8 種 attn 投影 | v1 8 種 attn 投影 |
| 14 | 估計的每步權重位移(approx = 1)[I] | 1 | **≈8.5–11 / 2.8–3.7 / 2.8–3.7** | — | — |
| 15 | weight decay | 0.01 | 1e-4 | 1e-4 | 未寫 |
| 16 | 精度 | bf16 autocast | fp32 / bf16 / bf16 | fp16 + scaler,tf32 | fp32 |
| 17 | c_ref | 1e-3 | 1e-3 | 1e-4 | 1e-3 |
| 18 | NFT β / old decay | 1 / type 1 | 1 / type 1 | 1 / type 1 | 1 / 同 |
| 19 | EMA 評估 | 無 | 0.9 warm-up,驗證與 EVD 只用 EMA | 0.9,評估與存檔 | 有，細節未寫 |
| 20 | 更新次數 | 125 | 125 | 約 1k | 125 |
| 21 | 總樣本數 | 500 | 4,000 | 約 1.15M | 4,000 |
| 22 | prompt 使用方式 | 125 個不重複 | 1,000 列循環使用 200 個 prompt(每個 5 次,`prompt_order: repeat`) | 每 epoch 48 個 | 4,416 個中取 1,000 個不重複 |
| 23 | abort guard | 無(只警告) | refdev 5 輪平均 > 0.05 即中止 | 無 | 無 |
| 24 | reward correction | 無 | 無 / 無 / **RC κ=1** | — | — |
| 25 | RM / 長度 / 骨幹 | M3 / 10 s / 1.5 Base | 同 | 影像 RM / — / SD3.5-M | ALM rubric / 30 s / v1 3.5B |
| 26 | 卡 | 5070 Ti(lane 1) | lane 0(5090) | — | — |
| 27 | rollout seed 推導 | (r, k) | (r, b, k) | — | seed 42 |
| 28 | EVD sampler | 50 步 / shift 1 | 40 步 / shift 3(需要同 sampler 的 Base) | — | — |

### 5.2 第 14 項的推導(推斷)

第一步 Adam 近似為 sign 更新。B₀ = 0,所以第一步 A 的梯度為 0,只有 B 會動。

ΔW₁ = (α/r)·ΔB·A,其中 ΔB ≈ −lr·sign(·),因此

  ‖ΔW₁‖_F ≈ lr·(α/r)·√(d_out·r·d_in)·σ_A

兩種設定代入:
- 嘉元:2·√32·(1/32) = 0.354
- approx:1·√8·(1/√(3 d_in))

比值 = (lr_J / lr_a) × 0.125 × √(3 d_in)。d_in 取 1536–2560(audit 附錄 A)時，比值 = (lr 比) × 8.5–11。

外部旁證：研究 repo 的 `RUBRIC_R2_TRACE_AUDIT_2026-12-13`(audit §3.2 引述)在 ACE-Step 1.5 上用 lr 3e-4、r32/α64,參考偏移快約 10 倍;lr 3e-4 → 1e-4 時,refdev 0.0468 → 0.0037(約隨 lr² 變化)。不過那是 30 s 的 SFT 模型、AIME reward,不同設定。

因此我預期:
- **J-full 很可能在前 10–20 輪就觸發 refdev 0.05 的 abort;**
- J-1e4 也**不比 approx 保守**。

### 5.3 哪些差異最可能解釋「崩潰或不崩潰」(推斷，依可能性排序)

1. **#3/#9 每次更新的樣本數(4 → 32):** 梯度雜訊的 std 約降為 1/√8,偏向穩定。approx 用 lr 3e-4 加上只有 4 個樣本，是 audit §5 第 1 點所說的「雜訊主導 + AdamW 隨機遊走」情境，是最可能的崩潰主因。
2. **#10–14 有效步長(LoRA 參數化 × lr):** J-full 約 10 倍、J-1e4 約 3 倍，偏向**不穩定**，方向與第 1 點相反。
3. **#5–8 網格與覆蓋(shift 3,97.5%):** 把梯度移到大 t。官方 §4.3 的消融顯示偏重大 t 較穩定，偏向穩定。但它同時改變了 Base 的生成分佈，使評估產生混淆。
4. **#4 pooled → batch_std raw:** Adam 對梯度整體縮放不敏感。主要效果是 |A| 變小後,c_ref 項相對變強;兩者在 prompt 間的權重都不做等化。方向不明確，可能略偏穩定。
5. **#22 prompt 重複 5 次:** 有過擬合訓練 prompt 的風險。
6. #19 EMA 只影響評估，救不了訓練軌跡本身的崩潰(approx 的 M3 −3.36 是軌跡層級的現象)。#15、#16 的先驗影響都很低。

結論：相對崩潰臂同時改了 ≥12 個旋鈕，而且 1、3 偏穩定,2 偏不穩定。**不論嘉元臂的結果如何，都不能歸因到任何單一作法**;它只能當作「整包 all-in pilot」。

---

## 6. 測試結果(CPU,`CUDA_VISIBLE_DEVICES=-1`,`PYTHONUTF8=1`,Python 3.11.9、torch 2.7.1)

| 執行 | 樹 | 結果 |
|---|---|---|
| A | 9954a3b,只跑 `test_rubric_nft_alignment.py` | **3 passed**(44 s) |
| B | 9954a3b,既有測試(排除 A) | 295 passed / 88 skipped / 1 failed |
| C | af68e29 基準 | 進度字串與 B 逐字元相同(同位置的 1 個 F、相同的 skip);session 結束時 pytest tmpdir 清理觸發 Windows access violation,exit 139,屬環境問題 |
| E | c5fdfe1 基準 | 295 passed / 106 skipped / 1 failed |
| D | **試合併**(c5fdfe1 + 9954a3b,解 3 段衝突) | **298 passed / 106 skipped / 1 failed** |
| F/G | 設 `GCCA_ROOT`(本機 gcca_experiment)後的分支 / 基準 | 兩棵樹都在第 50 個測試後，以**相同的** Windows access violation 崩潰(exit 139,當時在 import 的檔案系統 stat 中)。屬於環境問題，沒有可比結果，所以 GCCA 相依的 88–106 個測試仍視為 skip |

- 唯一失敗的測試在所有樹都相同:`test_ext_train_estimators.py::test_nft_weights_of_any_estimator_in_range`。它在沒有設定 `GCCA_ROOT` 時 import `algorithms.diffusion_nft`,而 `setup_paths` 會直接拋錯。這是環境依賴，不是 regression。
- skip 主要是「GCCA project not found」與「需要 CUDA / EXPR4_TEST_GPU」。
- 第一次執行時我誤用 `CUDA_VISIBLE_DEVICES=""`。這個 torch 版本會回報 `is_available()=True` 但 device_count = 0,導致 A 出現 1 個假失敗。改用 `-1` 後 3/3 通過。
- 額外的 [R]:真實 `Expr4Policy` 建構重現(§3.2 E1);fp32 修正後建構成功。
- **合成結果只能當工程證據，不能當音樂生成證據。**

---

## 7. 研究誠信與宣稱

1. **RC gate:** `PHASE2_W25I_PREREG.md:89` 寫明「RC(κ=1)未通過 O2,依規不進 RL」。第 95 行：正式 NFT u200 的 Δr′ CI 上界未 < 0。第 107 行：任何 RC 修訂都要先另行預註冊，並用新樣本重驗。**J-rc 不可部署。**
2. **合成 SpectralGuard 不是 RC,而且是循環論證。** `local_rubric_study.py:239,271` 的 guard 直接懲罰隱藏的 `hi` 通道。但 true quality 的高頻項也是用同一個 `hi` 定義的(`:242`),等於擁有 oracle。「SpectralGuard 真實品質最高」因此不能外推到 w25i RC 或 M3。
3. **合成 PromptContrast 的勝利是建構出來的。** 合成 RM 的低通項是與文字完全無關的可加項(`:274`),α=1 必然代數消去。真實 M3 的偏誤是否與文字無關，尚未驗證。
4. **合成對照沒有對齊。** Baseline 是 1/10 timestep、80 輪、lr 1.5e-2(`:394–396`),不是 Expr4 正式的 4/50。註解寫「matched total sample budget 320」,但 `RUB_SAFE` 是 20 輪 × 32 = 640 個樣本(`:397–401`)。
5. **命名。** README 寫「嚴格對齊 Rubric 6 項」。但 reward、長度、骨幹、sampler(Euler vs DPM-solver)、prompt 集合與重複方式、LoRA 目標都不同，只能稱為「Rubric 作法對齊的近似」,不得稱為重現(與 `PHASE2_V1_VS_15_PREREG.md:56` 的命名限制一致)。
6. **「保守 lr」與「零額外成本」兩個說法不成立。** 見 §5.2 與 M16。
7. **EMA 評估。** EVD 只評 EMA 權重，其他臂評 raw 權重，兩者不可直接比較。建議兩種都評。EMA 不改變訓練軌跡，所以同一個 run 可以配對比較。

---

## 8. 判定

### (a) 能否不修改就當 opt-in 變體併入新的 wave bundle 做 1–3 updates smoke?

**不能「不修改」併入。** 原因:
- 與 c5fdfe1 有 3 段文字衝突;
- fp32 YAML 必定當掉(E1);
- variants 型的 hook smoke 會默默不套用新旋鈕(E3)。

**最小可行路徑(只解文字衝突，不動演算法碼):**
- 在**新的、隔離的** snapshot bundle 中，用獨立 train_variant item 跑 `P2_RUB_full_lr1e4_s42`(bf16):
  `python3 ext/run_ext.py --exp P2_RUB_full_lr1e4_s42 --limit-rounds 3`
- 這條路徑走 `build_policy(p["cfg"])`(`train_variant.py:1538–1540`),會套用全部旋鈕。limited run 會被標為 plumbing,真 run 前會被移開(`:1463–1475`)。
- 驗收項目:
  - zero-effect 檢查(B=0);
  - K=40,t>0.5 比例 0.75;
  - LoRA 可訓練參數 = 22,020,096;
  - 每輪 1 個 optimizer step、1,248 次 backward;
  - grad 與 reward 都是有限值;
  - 記錄 trainer 與整卡的峰值 VRAM;
  - s/輪(用來設定 controller minutes);
  - EMA step 依序遞增;
  - local round-0 生成;
  - EVD 使用 40 步與 EMA;
  - 另外以中斷重跑做一次 resume 還原檢查。
- **fp32 YAML 要等 F1 修正後才能 smoke**,而且 smoke 必須涵蓋 stock 取樣(E2)。**RC YAML 不跑。**

### (b) 必修清單(最小)

| # | 檔案:行號 | 怎麼修 |
|---|---|---|
| F1 | `expr4/algorithms/policy.py:203` | 刪除 `self.decoder_dtype = torch.float32`。`model.decoder.float()` 之後 property 會自動回報 fp32(已在 scratch 驗證) |
| F2 | `expr4/ext/train_variant.py:1424–1461`(被 `:1544`、`:1671` 呼叫) | 在 `reset_policy` 開頭加一致性 guard:`policy.K == steps`、`time_grid_ok(policy, steps, shift)`(`policy.py` 已有此函式)、`policy.lora_cfg` 的 r/alpha/target_modules 與 cfg 相同、`getattr(policy, "_decoder_fp32", False) == (precision == "fp32")`;不符就 `NonRetryableError`。或在 `run_smoke`(`:1656–1671`)發現不符時，為該 variant 重建 policy |
| F3 | `expr4/ext/train_variant.py`(合併到 c5fdfe1 時) | 解 3 段文字衝突:docstring 兩段都保留;`known` 取聯集並加入 `"backend"` |
| F4 | `expr4/ext/train_variant.py` apply_overrides(c5 backend 區塊之後) | `backend: acestep_v1` 與 `precision`、`lora.init`、`lora.target_modules`、`acestep.steps/shift` 同時出現時一律拒絕(或另外實作 v1 支援) |
| F5 | `P2_RUB_full_lr1e4_rc_s42.yaml` | 不納入 bundle;要做須先另立 RC 預註冊(W25I:107) |
| F6 | 新 item(解讀結果所需，不阻擋 smoke) | 同卡、40 步 / shift 3 的 Base(B=0)EVD;最終 checkpoint 同時評 raw 與 EMA |

**建議(不阻擋):**
- E5:在 `use_batch_path` 時拒絕 adaptive_g 與 prompt_sampling(`:487–490`)。
- E6:PC + RC 互斥。
- E7:round-0 的觸發改為與 base config 比較(`:1161`)。
- EMA 起始 s 改為 1,與官方一致(`:810–816`)。
- 補一個「中斷 vs 不中斷」逐位元相同的 resume 測試。
- 依 smoke 實測值修正 YAML 的 `minutes` 與 `mem_gb`。
- README 的 48GB、「嚴格對齊」、「保守」、「零額外成本」等措辭需要修改。

### (c) 最小變更消融順序(相對 Original NFT,每次只改一個旋鈕)

Original NFT = P1、G4、group_std、50 取 4、shift 1、lr 1e-4、r8/α8 kaiming、c 1e-4、200 輪、無 EMA、bf16、wd 0.01。

0. **工程 smoke**:J-1e4 以 `--limit-rounds 3` 跑(§8a)。
1. **EMA 只用於評估**:不改變訓練軌跡。之後所有新臂都開 EMA 並雙重評估(raw + EMA),不需要額外訓練成本。
2. **P 1 → 8,維持 group_std**:每次更新的樣本數，檢驗 H1(雜訊)。維持 200 輪，即更新次數不變。
3. **+ batch_std raw**:相對第 2 步只改正規化。
4. **timestep 4 → 39/50(shift 1)**:覆蓋率。T14/T43(ts 16)已有部分資料。
5. **steps 50 → 40 + shift 1 → 3**:網格。需要同 sampler 的 Base EVD(F6)。
6. **c_ref 1e-4 → 1e-3**:先查既有的 `P2_REF_dose*` 是否已涵蓋。
7. **LoRA r32/α64/Gaussian**:跑兩格。
   - 「等效步長」格：lr ≈ 1e-4 / 9.8 ≈ 1e-5;
   - 「名目 lr」格:lr 1e-4。
   這樣才能把參數化本身與步長分開。
8. **lr 1e-4 → 3e-4**:沿用 wave 25o 的 matched-LR 格。
9. **200 → 125 輪**:在 checkpoint 清單加入 125 即可，不需另跑。
10. **wd 0.01 → 1e-4、fp32**:最後做(先驗影響低,fp32 很貴)。
11. **整包組合(J-1e4)**:當作 all-in pilot,標記為 exploratory。

**解釋 approx 崩潰的最短診斷(建議優先於 7–11):**
- `P2_RUB_approx` 只改 `prompts_per_round: 8`(保留 pooled;多 prompt 路徑支援 pooled,`:916–923`),直接在崩潰設定上檢驗 H1。
- 另一格是 approx 只把 lr 降到 1e-4,檢驗步長。

全部以 s42 單 seed 篩選，依既有規則：晉級才加 s43/s44,不挑 seed、不挑 checkpoint。

---

## 9. 未驗證的部分

- 真實 ACE-Step 1.5 + M3 上的任何執行。VRAM、s/輪、數值穩定性都是由正式 run 的實測換算而來 [I]。
- fp32 stock 取樣的 dtype 相容性(E2)[U]。
- ACE-Step 1.5 stock sampler 在 shift=3 時的實際網格是否等於 GCCA `time_grid`[U]。
- 叢集上目前的 GCCA `policy.py` 是否仍為 `a946dd93…`:12/15 的 smoke manifest 是，之後沒有確認。
- approx 臂的數字與 refdev 軌跡:caller 提供,repo 內沒有結果檔 [U]。
- ACE-Step 1.5 DiT 的 d_in 與參數量(§5.2 用 audit 的 1536–2560 範圍)[U]。
- M3 文字敏感度 +0.009(X05):來自 README 引述，我沒有重算。
- 需要 GCCA 或 CUDA 的既有測試(88–106 個 skip)沒有執行。設定 `GCCA_ROOT` 的嘗試因 Windows 環境崩潰而失敗，基準樹也同樣崩潰。

## 附錄：scratch 位置

- `<scratch>/rubric_review/`（審查用 scratch，已備份到叢集的本機備份 tar）:
  - 解出的三份樹:`rubric_src\`、`base_src\`、`c5_src\`;
  - 試合併 repo:`merge_repo\`(已解衝突，未 commit);
  - E1 修正的驗證副本:`rubric_patched\`;
  - diff:`rubric.diff`;
  - `mergetree.txt`;
  - 各測試 log:`A_*.log` 到 `G_*.log`。
- 重現腳本:`<scratch>/rubric_tools/repro_policy.py`（審查用 scratch，已備份到叢集的本機備份 tar）;解衝突腳本：同資料夾的 `resolve.py`。

## 追加(12/20 數值稽核)

- `abort_reference_deviation`(5 輪平均 > 0.05)依據的是逐輪、單一 prompt 的 on-policy 指標。正式設定的 s43(c=1e-4)在第 191 輪到過 .66,但它在固定 Base bank 上的 drift 並不特殊(`ext/docs/NUMERICAL_AUDIT_2026-12-20.md` A2/A3)。採用這個 guard 前，要先決定它要擋的是 on-policy 樣本偏移還是參數 drift,並預先登記中止後的處理方式。列為 F7(設計問題，不是程式錯誤)。

