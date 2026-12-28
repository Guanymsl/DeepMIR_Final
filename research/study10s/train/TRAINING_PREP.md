# 10 秒 A3(NFT)/ A1(DDPO)訓練準備

**狀態(2026-12-15 晚):**
- 設定檔、wrapper、篩選規則、CPU 測試(10/10)、MOCK 端到端 SMOKE 完成;已經過獨立審查(sonnet,fresh context),RISK 項目已修或寫入下方。
- 真模型 GPU smoke 未跑：叢集連不上;本機沒有 ACE-Step 權重，筆電 6 GB 也放不下(30 秒峰值 8.6 GiB)。
- 新 RM 未交付，所以沒有任何訓練結果。

**規則:** `scripts/train.py`、`tnft/credit.py` 與 TemporalDiffusionNFT 的任何檔案都沒有修改。

## 1. 檔案

| 檔案 | 用途 |
|---|---|
| `configs/nft_10s.json`、`configs/ddpo_10s.json` | 由 `standard_nft.json`(sha256 `9cbb0016…`)衍生 |
| `train10.py` | 啟動 wrapper(以模組匯入未修改的 train.py,在記憶體中接 RM) |
| `screen_rules.py` | 訓練 log 旗標與學習率選擇規則 |
| `score_dir.py` | 用任一 adapter 為 gen10 輸出打分(篩選、BoN 用) |
| `test_train_prep.py` | CPU 測試:`python ../rm/minitest.py test_train_prep.py` → 10/10 PASS |
| `smoke/mock_e2e.py` | MOCK 端到端 SMOKE(假 decoder + MockRM,筆電 GPU) |
| `smoke/gpu_smoke_real.sh`、`smoke/check_run.py` | 真模型 GPU smoke 腳本與檢查(待叢集) |
| `patches/reviewed_reward_plugin.patch` | 可選的乾淨接法，**未套用**,需獨立審查 |

## 2. 設定(與 standard_nft.json 的差異)

- **只改這些鍵:**
  - `duration` 30 → 10.0;
  - `lambda_local` 1.0 → 0.0;
  - `learning_rate` → null(必須用 `--lr` 指定);
  - `updates` 40 → 160(篩選長度);
  - `reward_checkpoint` 與 `_sha256` → null(直接以 `--reward aime` 跑 train.py 會失敗，不會默默用舊 RM)。
- **新增的鍵:**
  - `validation_pool = gradient_eval`(讓 train.py:417-419 的 ytid 洩漏 assert 檢查 train 對 dev);
  - `abort_reference_deviation 0.05`、`abort_window_updates 20`;
  - 說明欄位;
  - A1 另外明寫 `ddpo_passes 2`、`ddpo_clip 1e-4`、`ddpo_kl_beta 0.04`。
- **不變的鍵:** group 4、50 steps、shift 1.0、guidance 1.0、`train_timesteps_per_sample 4`、AdamW wd 0.01、`max_grad_norm 1.0`、`nft_beta 1`、`adv_clip 5`、`reference_coefficient 1e-4`、`old_decay_type 1`、LoRA r8/α8 q,k,v,o、dropout 0、`credit_resolution_seconds 1`、`prompt_pool policy_train`。
- **`check_config()` 拒絕的情況:** duration ≠ 10;λ ≠ 0;出現 `lambda_schedule`、`reward_noise` 或 `prompts_per_update`;mapping ≠ clip;smoothing ≠ none;normalization ≠ global;validation_pool ≠ gradient_eval;設定了 reward_checkpoint;arm 與 method 不符;與 standard_nft.json 有其他差異。

## 3. 程式檢查(file:line,TemporalDiffusionNFT 本機版,VERSION d26670d)

| 項目 | 證據 | 10 秒結論 |
|---|---|---|
| 潛空間形狀 | `gcca/ace_step/blocks.py:9-10`(25 latent frames/s);30 秒 log 為 `[1,750,64]`;train.py:659 實測 frame 數，不假設 | 10 秒 = `[1,250,64]`(MOCK SMOKE 實測) |
| valid mask | bridge mask 全 True;`train.py:645` aggregate;`credit.py:194-219` frame_map 回傳 valid;`objective.py:18-22` frame_valid | 全部有效 |
| frame_map 10 bin | `credit.py:185-191`:bins 必須 = ceil(duration / bin_seconds) = 10,frame 中心對齊;train.py:660、668 | 每 bin 25 frame、質量各 0.1(測試) |
| Flow Matching | `objective.py:3-5`:x_t = (1−t)x0 + tε,v = ε − x0;train.py:691-694 以種子化噪音建 x_t,t 取自 `gen.ts[j]`(50 步 grid,shift 1) | 與 duration 無關 |
| 取樣器 | NFT:stock Euler ODE、guidance 1、無 APG(`generator.py:60-69`,record train.py:428)。DDPO:Flow-SDE noise 0.7(`rollout.yaml:9`、`policy.py:324-331`),`n_blocks = int(duration)`(`ddpo.py:33`) | DDPO 10 個 1 秒 block(與 bridge 10 bin 相符) |
| NFT 正負目標 | `objective.py:24-36`:正 = β·cur + (1−β)·old,負 = (1+β)·old − β·cur(β = 1);分母 detach(fp64);policy = adv_clip/β · avg(w·lp + (1−w)·ln) | w ∈ [0,1] 每首一個值 |
| credit → 權重 | `credit.py:58-63`:standard 的 local = 0;`:122,126`:w = clamp(0.5 + a/(2·adv_clip)) | G = 4 時 \|a\| ≤ √3,w ∈ [0.33, 0.67],不飽和 |
| DDPO log-prob parity | `ddpo.py:95-107`:更新前在訓練 layout 重算 old log-prob,\|rollout − recompute\| / 元素 ≤ `PARITY_LIMIT 1e-2`(`:62`);`:122-128`:第一個 pass 的 log-ratio 必須 ≤ clip/2 | MOCK:parity 0、first-pass 0 |
| PPO clipping | `ddpo.py:50-56` 逐元素 surrogate;clip 1e-4、2 passes(`:27`);ratio = 每元素平均 log-ratio(`:119`) | 與 duration 無關 |
| old policy | NFT:`generator.py:84-96` EMA,decay = min(0.5, 0.001·step);train.py:710 在 opt.step 之後更新。DDPO:每組重算 old(ddpo.py:95-107),無 EMA(train.py:684) | 160 次更新時 decay ≤ 0.16 |
| reference 正則 | NFT:reference_state = 初始 LoRA(`generator.py:27`),`objective.py:35-36` 係數 1e-4。DDPO:轉移 KL(`ddpo.py:141`)× 0.04 | 同 30 秒 |
| AdamW + LoRA | train.py:421 AdamW(lora_params, lr, wd 0.01);fp32 master(`generator.py:25-26`);LoRA 初始化 A = kaiming、B = 0(`policy.py:153-174`) | 同 30 秒 |
| 梯度裁剪 | NFT:train.py:708(max 1.0);DDPO:每個 pass 一次(`ddpo.py:155`) | 同 30 秒 |
| checkpoint / resume | train.py:485-490(LoRA、old、AdamW、RNG、elapsed、樣本數);RNG 為 torch/cuda/numpy/python 四種(`:315-322`);resume 要求 record 完全相同並截掉 checkpoint 之後的 log(`:453-469`);fork 精確延伸(`:433-452`) | MOCK:4 次不中斷 = 2 + resume 2,log 逐位元相同 |
| reward 正規化 | `credit.py:52-60`:組內(G = 4)母體 SD + 1e-4,優勢 clip 5;DDPO 另外 clamp(`ddpo.py:85`);B = 1 時無 batch 正規化 | 對 RM 尺度不變。組內分數差接近重複打分噪音時，優勢就是噪音;所以 RM 驗收第 3、4 項必須 PASS |
| train / eval 分離 | train.py:417-419 洩漏 assert(policy_train 對 gradient_eval);splits10 也檢查;gen10 禁開凍結集;評估種子 `seed_for("study10s",…)` 與訓練 rollout 種子(`train.py:629`)不同 | `--validation-prompts 0`,dev_screen 評估另跑 |
| temporal credit 關閉 | A3:method standard(local ≡ 0);A1:`DDPO_CREDIT['ddpo'] = 'standard'`(train.py:57)且 `lam = 0`(`ddpo.py:84`);無 lambda_schedule(train.py:393-395);無 smoothing(:652-658);placebo none | MOCK:`temporal_weight_sd = 0`、`local_advantage_rms = 0`、λ_eff = 0 |
| RM 寫死 | train.py:19、380、416;reward.py:54-57;呼叫點不傳 prompt(:360、:546、:639) | 用 wrapper 解決(見 `docs/RM_INTEGRATION.md`) |

**A3 / A1 路徑上寫死 30 秒或須注意的地方:**
- **train.py:655-656:** multiscale smoothing 要求 30 bin。只在 smoothing 開啟時觸發，10 秒設定不會走到(check_config 禁止)。`credit.py:165-167` 的 scale (…, 15, 30) 同理不使用。
- **只用於 30 秒正式評估(本研究不用、不改):**
  - holdout.py:73、91、114、122 的 `duration == 30`;
  - evaluate_audiobox.py:22、learning_curves.py:37 的 `lane{N}_30s`;
  - 報告腳本的 `len(r)==30`;
  - eval_std/core.py 的 `DUR = 30`(`load()` 拒收非 30 秒)。
- **GCCA `rollout.yaml`:**
  - duration 20 會被 generator.py:17 覆寫;
  - `n_blocks 4` 只有 DDPO 覆寫(ddpo.py:33),NFT 不使用。
- **train.py 內建 `evaluate()`(:348-372):** 預設用 pilot_val;若改成 gradient_eval,會取檔案順序前 N 個，與 dev_panel / dev_screen 重疊。所以 wrapper 強制 `--validation-prompts 0`。
- **DDPO 的中止保護在未修改的 trainer 中無效:** DDPO 的 `deviations = []`(train.py:677),所以 `reference_deviation = None`(:720),保護(:515)永遠不觸發。wrapper 把 DDPO 的轉移 KL 放進該欄位;MOCK 驗證會在第 2 次更新中止。
- **Windows:** train.py:351、417、418 的 `read_text()` 沒指定編碼，在本機 cp950 讀 UTF-8 manifest 會失敗(SMOKE 以 `-X utf8` 處理)。叢集 Linux 不受影響。
- **版本差異:** DDPO s46 prereg 提到叢集上 guarded train.py `a36c1853`,本機是 `e1c611b1`。wrapper 釘住本機雜湊;叢集版不同就必須重新審查(`--allow-source-drift` 只限 SMOKE)。
- **fork 延伸的前提:** resolved config 內含 train10.py 與 reward_adapter.py 的 sha256。篩選開始後這兩個檔案(連註解)都不能再改，否則 `--fork-from` 會以 `config` 拒絕 160 → 640 的精確延伸。
- **DDPO 門檻未校準:** 中止門檻 0.05 沿用先前叢集 DDPO guard(轉移 KL 20 次平均)。但 30 秒 lr 3e-4 的健康 KL 約 7e-4,所以對 A1 而言 0.05 與 UNSTABLE 0.02 都偏寬(約 30–70 倍)。只能擋崩潰，不能當早期預警;篩選時同時人工看 KL 曲線。

## 4. 學習率篩選計畫(需使用者另行授權 GPU 分鐘數;PLAN_10S §7)

**前提:** 團隊 RM 通過 `rm_validation.py`(ACCEPT + FREEZE)。

- **網格:** NFT(A3)1e-5 / 4e-5 / 1e-4;DDPO(A1)1e-4 / 3e-4 / 6e-4。
- **共同設定:** 訓練 seed 42,同一張 RTX 5070 Ti。
- **每個 run:**
  - 160 次更新 × G = 4 = **640 個生成樣本**,6 個 run 共 3840;
  - DDPO 每組 2 個 optimizer pass(optimizer_updates = 320);
  - milestones 80 / 160。
- **評估:**
  - 只用 dev_screen,固定取前 96 個 prompt(`gen10.py --split dev_screen --k 1 --max-prompts 96`,種子 `gen_seed(id, 0)`);
  - 用 `score_dir.py --rm team` 打分;
  - A0 在同樣 96 個 prompt 上跑一次，逐 prompt 配對;
  - dev_panel 與 final_test 不碰。

**指令(每個 lr 一組):**
```
python train10.py --arm A3 --lr 4e-5 --rm team --rm-freeze <FREEZE.json> --seed 42 --milestones 80 160 --tag s10_A3_lr4e-5_s42
python ../code/gen10.py --arm s10A3lr4e5 --state <TNFT>/results/s10_A3_lr4e-5_s42/state.pt --split dev_screen --k 1 --max-prompts 96 --out <…>/study10s/screen
python score_dir.py --dir <…>/study10s/screen/s10A3lr4e5 --rm team --rm-freeze <FREEZE.json> --out <…>/s10A3lr4e5_team.json
python -c "import screen_rules as s; print(s.summarize_run('<TNFT>/results/s10_A3_lr4e-5_s42','A3'))"
```

**GPU-min 估計(RTX 5070 Ti):**
- **依據(30 秒實測):** NFT 每次更新 15.8 s(G = 4);DDPO 每次更新 17.98 s(含 checkpoint;DDPO s46 prereg)。
- **假設:**
  - 每次更新約 1 s 固定開銷(checkpoint、Python);
  - 其餘(DiT 前向/反向、VAE、MERT 類 RM)約與 frame 數成正比(250 / 750 = 1/3);attention 的二次項只會讓它更快。
  - 所以 10 秒 NFT 約 1 + 14.8/3 ≈ 5.9 s,取 6.5 s(範圍 5–8);DDPO 約 1 + 17/3 ≈ 6.7 s,取 7 s(範圍 6–9)。
  - 生成 1 首 10 秒 clip 約 7 s(gen10 計畫：320 首 30–45 分);團隊 RM 的成本未知，另加。
  - 30 秒計時的出處:15.8 s 來自 5070 Ti 上的 30 秒 NFT log(本機 `rm_robustness_2026-12-14/ttr/private_logs/*/train_log.jsonl`,中位數 15.7–15.9 s,峰值 8.6 GiB);17.98 s 引自 `ddpo_s46/DDPO_S46_PREREG.md` §10。

| 項目 | 每個 run | 3 + 3 個 run |
|---|---|---|
| NFT 訓練 160 次 × 6.5 s + 載入 2 分 | 約 19 分(15–23) | 57 |
| DDPO 訓練 160 次 × 7 s + 載入 2 分 | 約 21 分(18–26) | 63 |
| dev_screen 評估 96 首 × 7 s | 約 11 分 | 67 |
| A0 參照 96 首 | — | 11 |
| **篩選合計** | | **約 200 GPU-min(160–250)** |
| 之後：選定 lr 以 `--fork-from` 精確延伸到 640 次更新(2560 樣本，與 30 秒公平預算相同) | NFT 約 52 + 2 分、DDPO 約 56 + 2 分(含載入) | 約 115 |

**停止規則(`screen_rules.py`,事先寫定):**
- **硬中止(訓練中):**
  - 非有限 loss 或梯度(train.py 內建);
  - 20 次更新平均 reference deviation > 0.05(NFT);
  - DDPO 轉移 KL 的 20 次平均 > 0.05(wrapper);
  - `--deadline-epoch`。
- **事後旗標:**
  - **NOT_MOVING:**
    - A3:最後 20 次的 reference_deviation < 1.2 × 前 20 次(30 秒 A3 在 lr 1e-5 時，第 141–160 次仍停在數值底線 1.46e-4,第 621–640 次才升到 7.7e-4);
    - A1:最後 20 次 KL < 2e-4 且 clip 比例 = 0(**先前的失敗：DDPO lr 1e-5 時 KL ≤ 1.7e-4、clip 0,幾乎沒動;lr 3e-4 時 KL 7e-4、clip 4.8% 才開始學**)。
  - **UNSTABLE:** reference deviation 或 KL > 0.02,或 clip 比例 / saturation > 0.5。
- **dev_screen 崩壞保護:** 靜音比例、尾端靜音秒數、clipping 比 A0 差超過門檻 → 取消資格。門檻需在看分數前寫入 prereg。
- **選擇:**
  - 合格且非 NOT_MOVING 的 run 中，取配對 ΔRM(對 A0)平均最大者;
  - 若最佳與第二名差異的 95% CI 含 0,取**較小**的 lr;
  - 全部 NOT_MOVING → 回報「沒有 lr 讓 policy 動」,不硬選;
  - 另報 Audiobox PQ 等非 RM 指標作 hacking 檢查。
- **DDPO 網格提醒:** 1e-4 在 30 秒曾屬「勉強動」區間。若 1e-4 與 3e-4 都 NOT_MOVING,應先回報，不要擅自加大網格。

## 5. SMOKE(都不是結果)

- **MOCK 端到端(已跑，`smoke/_run/20261215_184323/SMOKE_REPORT.json`,SMOKE PASS;審查修正後重跑):**
  - 位元相同的 trainer 副本 + 64×64 假 decoder(rank-8 LoRA)+ MockRM,筆電 RTX 4050,已取得 GPU 鎖，記憶體 < 200 MiB;
  - A3:latent `[1,250,64]`、10 個常數 bin、`temporal_weight_sd = 0`、`local_advantage_rms = 0`、resume 逐位元相同、改 lr 續跑被拒;
  - A1:parity 0、λ_eff 0、KL 寫入 reference_deviation、中止保護在第 2 次觸發。
- **真模型 GPU smoke(待叢集):**
  - `TNFT_ROOT=… GCCA_ROOT=… bash smoke/gpu_smoke_real.sh`:A3 2 + 2(resume)、A1 3 次更新、gen10 2 首、score_dir;
  - 約 10 GPU-min,RM 用舊 RM(REFERENCE,只測管線);
  - 需經 controller 與獨立審查。
- **筆電不跑真模型的原因:** 本機沒有 ACE-Step 1.5 權重(`gcca_experiment/checkpoints` 不存在),VRAM 也不足。

## v2 修訂(2026-12-15;初稿約 23:00,23:42 依獨立審查改成 filter v2 的數字)
以下修訂優先於上文的對應段落。v1 段落保留作紀錄。
1. **訓練 prompt = train_instr v2(1314 個器樂 prompt)。**
   - configs 的 `prompt_pool` = `study10s_train_instr_v2`。
   - `train10.py`(wrapper v2)啟動時用 instrumental_filter_v2(sha256 f9a83b7c…,已釘住)從 policy_train 決定性導出 `GCCA/data/manifests/prompts/study10s_train_instr_v2.json`,並驗證三個雜湊:
     - id 清單 0999dc1c…;
     - 檔案內容(含 caption)5b66cee2…,以精確 LF 位元組寫入，所以各作業系統相同，叢集上已驗證;
     - filter 本身。
   - 已有檔案內容不同時拒絕覆寫;暫存檔名含 pid。
   - train.py 未改動，照常記錄 prompt 檔的 sha256(train.py:426)。
   - `check_config` 另外要求 instrumental = true、lyrics = "[Instrumental]"。
2. **lr 篩選只用 dev_screen_instr v2 的全部 78 個 prompt**(v1 是 80 個;v2 刪掉 2 個要求人聲的)。k = 0,A0 在同樣 78 題上配對。
   - `score_dir.py --expect-split dev_screen_instr_v2` 會檢查資料夾內 prompt 集合的雜湊，不符就拒絕。
   - 生成 bundle 要釘 v2 雜湊 a41683cc…(Phase 20 打包中)。
3. **`screen_rules.py` v2 / v2.1**(看任何篩選資料之前改寫):
   - 缺少 guard 結果 → 不合格(任何 bool 型別都接受);
   - delta 有 NaN → 不合格;各 run 的 delta 長度不同 → 整體不選;
   - 最後一次更新小於預計更新數 → INCOMPLETE;
   - log 缺少 deviation 或 KL 欄位 → MISSING_METRIC;
   - 窗口依 update 編號選取，重複列只保留最後一份;
   - 平手規則：與最佳 run 比較所有 moving run,在最佳與所有平手者中取最小 lr;
   - A3 前段窗取第 2–21 次更新;
   - 寫明 TOO_SHORT,以及 A3(velocity MSE)與 A1(transition KL)的門檻單位不同、不能換算(必須另附共同尺度偏離報告)。
   - FAIR_COMPARISON_SPEC §7 八點中:1、2、4、5、6、8 已處理;3 用文件與共同尺度報告處理;7(A1 分支未用真實 log 驗證)要等 A1 smoke 的真實 log。
4. **A1 的 reference_deviation 欄位存的是 transition KL**,與 A3 欄位意義不同，報告不得直接比較數值(DDPO_VS_NFT.md §6.1)。
5. **計算量:**DDPO 每次更新是 NFT 的 1.10×(5070 Ti)/ 1.17×(5090)秒(30 秒實測，REAL_CHECK.md),backward 與 AdamW 步數是 2 倍。正式比較同時報告「reward 對 rollout 數」與「reward 對 GPU 秒數」兩條曲線，所有 run 用同一型號 GPU。
- **測試:**`test_train_prep.py` 14/14 通過，新增 v2 / v2.1 篩選規則、train_instr 導出與內容雜湊、score_dir split 檢查。
- **mock smoke:**改釘 filter v2 並加上 v2.1 修正後重跑，結果 SMOKE PASS(train_instr n = 1314,雜湊相符;log 在 smoke/_mock_e2e_v21.log)。
