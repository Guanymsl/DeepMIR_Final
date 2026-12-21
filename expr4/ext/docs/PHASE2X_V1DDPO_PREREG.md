# 預註冊：ACE-Step v1 3.5B 上的正式 DDPO（Flow-SDE），補齊 backbone × method 描述性對照（2026-12-21）

**狀態：** 在任何 v1 DDPO 真實模型結果出現之前寫定。目前只有 CPU 假模型測試（`tests/test_v1_ddpo.py`），那是程式正確性檢查，不是結果。
**固定條件：** M3 Reward Model 不變；評估只用 D100 開發集；最終保留集維持凍結、不讀取；GQ 門檻不變；
1.5 的所有實驗與正式結果不受影響（既有 YAML 解析逐位元相同，見實作文件）。
實作說明：`PHASE2X_V1DDPO_IMPL.md`。v1 backend 本身：`PHASE2_V1_IMPL.md`、`PHASE2_V1_VS_15_PREREG.md`。

## 1. 問題

把 1.5 的正式 DDPO 配方（A1）原樣套到 ACE-Step v1 3.5B 上，D100 品質相對 v1 Base 會怎麼變？
這一格補上「v1 × DDPO」，讓 backbone（v1／1.5）× method（DDPO／NFT）四格都有數字。
這是**描述性**比較：v1 與 1.5 之間的差異不能解讀為因果（見第 8 節）。

## 2. 組別（標註）

| ID | 標註 | 內容 |
| --- | --- | --- |
| `P2_V1D_smoke` | SMOKE（不是結果） | 3 輪正式 DDPO、M3、resume 測試、零 parity event gate；不做 EVD |
| `P2_V1D_ddpo_formal_s42` | full DDPO；1.5 正式配方在另一個 backbone 上的 reproduction；有效逐步雜訊與 KL **未對齊**（第 4 節） | A1：lr 6e-4、kl_beta .04、clip 1e-4、flow_sde 雜訊 .7、一個 inner epoch、G 4、每 clip 4 個 timestep、200 輪；r200 做 D100 EVD |
| `P2_V1D_ddpo_formal_s43`、`_s44` | 同上，只換 seed（`overrides.seed`：LoRA init seed，以及 seed salt；salt 會同時改變 rollout seed 與每個 clip 抽到的訓練 timestep） | 依 Gate R 自動接續 |
| `P2_V1_base_evd`（既有，不重跑） | 對照組 | v1 Base 在 5090 上的 D100 EVD |
| `P2_V1_nft_formal_s42`–`s44`（既有，不重跑） | 參考 | v1 正式 NFT |
| 1.5 正式 DDPO／NFT／Base（既有，不重跑） | 參考 | 卡別照原紀錄標註 |

三個 seed 都在 lane 0（RTX 5090），和 `P2_V1_base_evd` 同卡。

## 3. 方法（寫定，不因結果改動）

- **轉移：** GCCA `GuidedPolicy.transition` 的 Flow-SDE，原樣綁定，不重寫。用 v1 自己的時間格點 `policy.ts`
  （upstream FlowMatchEulerDiscreteScheduler 的 sigmas，shift 3，50 步，ts[0] = 1，ts[50] = 0）。
  令 t = ts[k]、dt = ts[k+1] − t、a = .7，則
  s = a·sqrt(t / (1 − t′))（t ≥ 1 時 t′ = ts[1]，否則 t′ = t）、
  mean = x(1 + s²dt/(2t)) + v(1 + s²(1−t)/(2t))dt、std = s·sqrt(−dt)、x_{k+1} = mean + std·ε_k。
  v1 的 flow 慣例和 1.5 相同（x_t = (1−t)x_0 + t·ε，v = ε − x_0），所以公式直接適用。
  a = 0 時 mean 退化為 v1 sampler 本身的 Euler 步（omega 0）。所有 k < 50 都有 t_k > 0，最後一步的 std 是有限正值。
- **log-prob：** 對全部 T×128 個元素取 log N(x_{k+1}; mean, std²) 之和（逐元素 fp32，總和 fp64）。
  ddpo.py 的 replay 檢查、parity 規則、first-pass 上限、KL（Flow-GRPO 形式）都沿用 1.5 正式值，一字不改。
- **雜訊：** x_0 用 v1 ODE sampler 對同一個 seed 的初始抽樣，所以 DDPO rollout 和同 seed 的 v1 ODE 片段起點相同。
  ε_k 由 `Generator(noise_seed(seed))` 依步序抽出，與 `PolicyExtras.replay_noise` 重建的完全一致。
- **速度場：** 和 v1 NFT 訓練呼叫的 DiT 相同（bf16 autocast，timestep = t·1000，float32），只用 conditional（CFG 1）。
- **validation、round 0、EVD：** 保留 v1 的 ODE sampler，和 1.5 DDPO 保留原生 ODE 的做法相同。

## 4. 對齊與無法對齊

**已對齊：** prompts（訓練集、D100）、seed 方案、CFG 1、50 步、A1 的全部超參數、replay／parity 規則、評估流程與指標。

**無法對齊：** `PHASE2_V1_IMPL.md` §4 表中兩個 backbone 不同的 11 項全部適用：第 1–9、11、12 項，包括架構與規模、
文字編碼器、LoRA 參數量與目標模組、vocoder 頻寬、shift 3、omega 0、108 frame 生成後裁尾約 31 ms、
相同 seed 不代表相同 noise、autocast、round 0、歌詞 token。第 10 項（CFG 1）與第 13 項（評估）兩邊相同。
DDPO 另外多兩項：

- **逐步雜訊不同：** 在相同 a = .7 下，v1 的 shift-3 格點給出 std 中位數 .152、最小值 .0063（最後一步）；
  1.5 的線性格點則是中位數 .101、最小值 .0141。
- **KL 權重不同：** KL 項的權重 1/(2std²) 平均在 v1 是 285，在 1.5 是 179。所以同一個 β = .04 在兩個 backbone 上
  是不同強度的正則化。clip 1e-4 作用在逐元素平均的 log-ratio 上，元素數 T×C 也隨 backbone 而不同。

**另需註明（兩個 backbone 都有，不計入上述差異）：** DDPO rollout 的狀態是 fp32；v1 ODE sampler（validation、EVD）
的狀態是 bf16，且上游 step 以 bf16 捨入（`PHASE2_V1_IMPL.md` 第 6 項）。所以 a = 0 時「等於 v1 Euler 步」只在數學上成立，
數值上不是逐位元相同。1.5 也有同樣的不對稱（fp32 rollout 對原生 ODE），因此只影響描述框架，不影響 backbone 間比較的定位。

本實驗**不**嘗試匹配有效雜訊或 KL。這一格的定位是「正式配方的 reproduction」，不是「匹配條件下的 method 比較」。

## 5. Smoke gate（`P2_V1D_smoke`，全部成立才 PASS）

- run 資料夾驗證通過，計數等於預期；
- 每輪梯度有限且 > 0；reward 有限；每輪恰好一次 optimizer step；
- resume 後完整還原狀態：LoRA、old／reference、optimizer、scheduler、RNG、guards、parity、ext_state、計數；
- DDPO parity event 總數 = 0（`ddpo_gates.parity_events_max: 0`，門檻 = `train.ddpo.parity.record_above` = 1e-2）；
- trainer reserved VRAM ≤ 30 GB，整卡用量 ≤ 31.5 GB（5090）。

以下只記錄、不設門檻：`logprob_check_max`、`ddpo_mean_gap_max`、`ddpo_first_pass_max`、平均 `ddpo_kl`。
另外，ddpo.py 遇到時間格點或 std 不符、parity gap > 5e-2、first-pass log-ratio > 5e-5 時，會直接中止該 run（FAIL）。

## 6. 機械式 gate 與停止規則（controller 依 `after` 執行）

- **Gate F（s42 開跑）：** `P2_V1D_smoke` PASS、`P2_V1_smoke_5090` PASS、`P2_V1_base_evd` PASS，
  且 Phase 3 lane-0 barrier（`P3X_TEST_R0/R1/R2_s44`）已結束。
- **Gate R（s43、s44 開跑）：** `P2_V1D_ddpo_formal_s42` 的 STATUS 為 PASS，也就是 200 輪訓練驗證通過、計數等於預期、
  EVD 驗證完成，且 replay guard 全程沒有觸發中止。此外依賴 `P2_V1D_smoke` 與 `P2_V1_base_evd` PASS，並繼承 barrier。
  **Gate R 刻意與結果無關**：無論 s42 對 Base 的 GQ 結果如何都會跑。這和 `PHASE2_V1_VS_15_PREREG.md` 的 NFT 擴展 gate
  不同（那裡要求 GQ 通過或方向相反）。理由：這一格的目的是完成描述性的 3-seed 表格，依結果決定是否複製會造成選擇性複製偏差。
  代價是多 2 個約 55 分鐘的 run。
- **停止：** 任何 ReplayError／NonRetryableError 都記為 FAIL，不改設定重試（controller 只做同輸入的技術重試）。
  s42 若 FAIL，s43／s44 就不會跑。本預註冊**不**因結果追加任何調參組（β 掃描、雜訊匹配、更長訓練都不在範圍內）；
  若要追加，必須另立預註冊。

## 7. 報告內容

- **每個 seed 對 `P2_V1_base_evd`（同卡）：** GQ（strict）判定，以及 CLAP、FAD、KL-PaSST、M3 的 prompt 配對 bootstrap
  95% CI。使用既有的 `phase2_quality_gate.quality(metrics, strict=True)`、`independent_gain()` 與同一套 bootstrap。
  GQ 定義見 `PHASE2_W25R_PREREG.md` §1：CLAP 下界 ≥ −.01、FAD 上界 ≤ +.50、KL-PaSST 上界 ≤ +.05，且至少一項獨立改善。
- **訓練診斷（每個 run）：** `logprob_check_max`、parity event 數、`ddpo_mean_gap_max`、`ddpo_first_pass_max`、
  `ddpo_kl`、clip fraction、reference deviation、val M3 逐輪軌跡、s/round、峰值 VRAM。
- **描述性 2×2 表：** 四格各自相對同 backbone Base 的差值，並標註卡別：
  (v1, 1.5) × (DDPO, NFT)。1.5 的列沿用既有紀錄，卡別照原紀錄（5090 或 5070 Ti）。
- 每個 seed 都要報，不挑選；FAIL 的 run 也要報（含失敗原因）。

## 8. 不主張

- v1 與 1.5 的差異**只是描述性的，不是因果的**：兩者在第 4 節所列的 13 個變數（11 + 2）上同時不同，
  任何差異都不能歸因於其中單一因素（例如「v1 比較適合 DDPO」）。
- 不主張 DDPO 與 NFT 在 v1 上的優劣，只報各自相對 v1 Base 的 GQ。
- 不主張有效 KL 或雜訊已匹配。
- CPU 假模型測試不是證據，任何文件都不得把它當結果引用。
- 最終保留集不讀取、不評估。

## 9. 算力估計（lane 0，RTX 5090）

**依據：** 遠端唯讀讀取既有的 v1 正式 NFT 紀錄。

- `P2_V1_nft_formal_s42` 每輪 9.65 s（rollout 6.58 s、update 2.94 s）、訓練 2358 s、EVD 220 s、總計 2599 s，峰值 13.1 GB。
- s43 每輪 9.69 s；s44 總計 2522 s。
- 1.5 在同一張 5070 Ti 上，正式 DDPO 與 NFT 的 rollout 時間比為 7.48 / 6.07 = 1.23。

**推算：**

- v1 DDPO rollout ≈ 6.58 × 1.23 = 8.1 s，update 沿用 v1 NFT 的 2.94 s（保守；1.5 上 DDPO update 比 NFT 少 17%），
  每輪 ≈ 11.2 s，200 輪 ≈ 2240 s。
- 加上 validation 與其他開銷 ≈ 430 s（v1 NFT 實測：2358 − 200 × 9.65），EVD ≈ 220 s，載入約 100 s，合計 ≈ 50 分鐘。
- `minutes_estimate` 取 55，controller `minutes` = 3 × 55 = 165。
- Smoke：載入加完整權重 sha 檢查約 2–3 分鐘、round-0 與 round-3 validation 各約 1.5 分鐘、3 輪約 35 s，
  估 10 分鐘，controller 上限 30。
- **合計預估：** 10 + 3 × 55 = 175 分鐘 ≈ 2.9 GPU-hours（controller 上限合計 525 分鐘）。
