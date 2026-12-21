# Wave 25i 預註冊：M3 頻譜支持修正、timestep 分層、B3 跨 seed（2026-12-20 約 02:10 台灣時間）

本文件在任何新訓練或新離線驗證結果產生前凍結。資料仍限 D100 開發集，最終保留集維持凍結。預算沿用 Phase 2 的 96 GPU-hours 與 56 條新增正式訓練軌跡上限。

## 依據與既有矩陣核對

- **NFT 退化有一致的頻譜特徵。**
  - Base 在 D100 的 `log2(rolloff85+1)` 中位數為 11.36，centroid 約 1,755 Hz。
  - 正式 NFT u200、R03 與 1686 的均值為 9.37–9.59，centroid 約 570–620 Hz，約九成 clip 低於 Base 的第 10 百分位。
  - DDPO 與 `c=1` 的 modern 臂維持在 Base 範圍內。
- **M3 對生成音訊的頻譜操弄反應不一致。**
  - X05 的來源交互已在不相交的 68 題上複現：恢復 loudness 後為 +.304 [.217,.397]。
  - X05 劑量資料顯示，對 Base 音訊做 6 kHz 低通時 M3 上升（−.828 → −.697），≤2 kHz 時則大幅下降。
  - 因此 M3 只在 Base 頻譜支持內有一定可信度，NFT 的更新把輸出推到 M3 未經驗證的區域。
- **已完成或已被否證的方向不重做。**
  - 更多 training timesteps（T43 16、T45 8）使品質更差。
  - advantage 估計器 shrink／rank／pooled 已由 T25–T28 等完成。
  - NFT 的 `advantage.clip` 同時是權重斜率和 loss 倍率，改它等同改步長，和 Q4 的 LR 因子重疊。因此「rubric 式 normalization scale」本波不另開訓練臂。
- **training CFG 暫不進 RL。** 目前 NFT loss 的 current／old／ref velocity 都是單一條件分支。若 rollout 用 CFG>1，樣本會來自 APG 引導的 ODE，與 loss 不一致（off-policy）。PREREG P3 早已要求先完成相容性證明；本波只記錄，不送 GPU。
- **temporal credit 暫不做。** M3 只給整段單一分數，沒有分段 reward；先前長片段的研究也顯示尾段 RM 偏差。本波不送 GPU。

## RC：M3 頻譜支持修正（主要新方法）

訓練 reward 由 M3 改為：

`r'(x) = M3(x) − κ · [max(0, τ_lo − φ(x)) + max(0, φ(x) − τ_hi)]`

| 參數 | 設定 |
| --- | --- |
| φ(x) | `log2(rolloff85_hz + 1)`，用 `eval.spectral_metrics` 的正式頻譜函數，輸入是 48 kHz rollout 的 mono 平均 |
| τ_lo、τ_hi | **9.7243**、**12.7784**，即 X01 Base D100 100 段的第 5 與第 95 百分位，約 845 Hz 與 7.0 kHz |
| κ | **1.0** M3 單位／octave，單一事先固定值，不調參 |

- 帶內的 reward 與 M3 完全相同，只有離開 Base 頻譜支持才被扣分。
- 修正只用於計算 advantage。validation 與所有評估仍用原始 M3，訓練 log 同時記錄原始 M3、φ 與扣分。

**離線驗收（不用 GPU，必須全部通過才送 RL）：**

- **O1 保真：**
  - Base D100 中無扣分的 clip 比例 ≥ .85。
  - X06 Base 候選池在各 prompt 內 r′ 與 M3 的 Spearman 平均 ≥ .95。
- **O2 偵測退化：**
  - 在正式 NFT u200、R03、1686 的 D100 clip 上，扣分 > 0 的比例都 ≥ .50。
  - 每一臂 `r′(NFT) − r′(Base)` 的成對均值都低於同組的 M3 成對差，且 95% CI 上界 < 0。
- **O3 不懲罰保品質的解：** `c=1` modern 臂（1694）的扣分比例 ≤ .25。
- **描述（不作門檻）：**
  - 68 題複驗集的 lp4k_loudness 來源交互；
  - X05 劑量序列在 r′ 下的變化。
  - 已知限制：帶內的輕度變暗偏好（例如 6 kHz）不會被修正。

**RL 驗收（RC s42，200 輪，5070 Ti 同卡）。** 主要比較為 RC 對同卡 Base，須同時滿足：

- 原 GQ：CLAP 下界 ≥ −.01、FAD 上界 ≤ +.50、KL-PaSST 上界 ≤ +.05，加至少一項獨立品質改善；
- 原始 M3 成對差的 95% 下界 > 0。

次要比較為 RC 減同卡弱 reference 對照（品質恢復），以及 RC 減同卡 `c=1`（看是否在相近品質下保有更多 M3）。通過才在下一波加 s43／s44 複驗；未通過即停在此 gate。

## 5070 Ti 同卡 s42 小矩陣（每臂 200 輪，LR 1e-4，G4，CFG1）

| 臂 | 唯一改變 | 用途 |
| --- | --- | --- |
| `P2_WS2_ctrl_weak_s42_u200` | 無（c_ref 1e-4，即 1686 設定） | 同卡對照，兼作 1686 的硬體重跑 |
| `P2_WS2_strong_s42_u200` | `nft.reference_coefficient: 1.0` | 同卡 KL 類基準 |
| `P2_WS2_RC_s42_u200` | RC 修正 | 主要新方法 |
| `P2_WS2_TS_s42_u200` | `timestep_sampling: stratified` | timestep 分層 |

- **timestep 分層：** 每個 clip 仍抽 4 個 timestep，但把 0–49 等分成 4 層，每層抽一個，種子規則不變。
- **分層的問題：** 降低 timestep 抽樣變異能否減輕退化。驗收比照 RC 的次要比較，只作描述。
- **hook 煙霧測試：** `P2_WS2_hook_smoke` 先在 5070 Ti 上各跑 3 輪 RC 與分層，四臂都等它 PASS 才送件。

## B3 跨 seed 重現（5090）

- **對象：** 對 Q4 的 s43、s44 高 LR 弱 reference（c=1e-4）與高 LR 強 reference（c=1）四個已 PASS 的 200 輪臂，重做 B3 的真模型梯度分解。
- **設定：** 4 個固定 prompts、checkpoint 0／50／200、AdamW replay，與 s42 相同。
- **程式改動：** 允許指定 run 目錄與該 run 的 overrides。程式版本檢查改為比對訓練該 run 的 extension runtime；其餘驗證不放寬。
- **重現標準（描述）：**
  - c=1e-4 時，reference／policy 加權梯度比 < .1%，一步位移差 < 1%；
  - c=1 時，一步位移差 > 10%。

## 預算

- 新增 4 條訓練軌跡，加煙霧測試與 4 個 B3 診斷。
- 保守預留約 7.5 GPU-hours（時限加總），預估實際約 3 小時。
- 加上既有可達承諾，仍在 96 小時上限內。
- RC 若通過 gate，s43／s44 複驗另需約 1.4 GPU-hours，下一波再部署。

## 離線驗收結果（約 02:17 台灣時間，預註冊門檻原樣套用）

**RC（κ=1）未通過 O2，依規不進 RL。**

| 檢查 | 結果 | 門檻 | 判定 |
| --- | --- | --- | --- |
| O1 Base 無扣分比例 | .90 | ≥ .85 | 通過 |
| O1 X06 Base 池 prompt 內 Spearman 平均（最小值） | .971（.851） | ≥ .95 | 通過 |
| O2 正式 NFT u200 | 扣分比例 .80；ΔM3 +.242 [−.057,+.530] → Δr′ −.189 [−.508,+.116] | 扣分比例 ≥ .50、Δr′ < ΔM3、CI 上界 < 0 | **CI 上界未 < 0** |
| O2 R03 | 扣分比例 .69；ΔM3 −.343 → Δr′ −.640 [−.990,−.304] | 同上 | 通過 |
| O2 1686 | 扣分比例 .62；ΔM3 −.548 → Δr′ −.810 [−1.176,−.449] | 同上 | 通過 |
| O3 `c=1`（1694）扣分比例 | .13（平均扣分 .041） | ≤ .25 | 通過 |

- **描述性結果：**
  - DDPO 正式臂的扣分比例為 .14。
  - X06 池的扣分比例：Base .18、DDPO .18、NFT .69。
  - 68 題的 lp4k_loudness 來源交互由 M3 的 +.304 [.216,.398] 變為 r′ 的 +.277 [.180,.379]，符合預期的限制：帶內的變暗偏好沒有被修正。
- **處置：**
  - `P2_WS2_RC_s42_u200` 與只為 RC 而設的 `P2_WS2_strong_s42_u200` 本波不部署。
  - 同卡對照 `P2_WS2_ctrl_weak_s42_u200` 與 `P2_WS2_TS_s42_u200` 照預註冊部署。
  - 任何 RC 修訂（例如改 κ）都要先另行預註冊，並用未參與本次判定的新樣本重驗，不可就地改門檻或參數。

腳本：`ext/analysis/p2_rc_offline.py`；結果：`tmp/expr4_phase2_inputs/paired20/rc_offline_validation.json`。

## 更正與部署紀錄（10:00 台灣時間）

- **時間戳更正：** 原標題誤寫為 03:30、03:50，實際約為 02:10 與 02:17。檔案系統只保留最後寫入時間，無法獨立證明凍結先於離線計算。保守起見，RC 依門檻未排程，已部署的項目都不依賴這個 gate 的結果。
- **獨立審查：** ADOPT，報告 sha256 `a8ce266f…`，審查者記錄為 Claude-independent。
- **審查者確認的幾點：**
  - 兩個 hook 未啟用時完全不改變行為；
  - φ 與離線 per-clip 逐位元一致；
  - ctrl 臂的訓練指紋與 1686 相同；
  - O1–O3 可重現。
- **TS 臂的附帶效果：** 四層各含 12／13／12／13 個 timestep，每個 timestep 被抽中的機率是 1/12 或 1/13，而非 4/50。因此 TS 是「分層抽樣，加上約 ±4% 的 timestep 權重偏移」，報告時要一併說明。
- **部署工具：** `p24.py` 原本只接受 Codex 審查者標頭。本波新增一條明確記錄的路徑：review JSON 寫為 reviewer `Claude-independent`、author `Claude`，並帶上現行 gates.py 的 2026-12-14 使用者授權字串（`gates.independent_review` 本來就接受這條路徑，且會在 reviews/ 內重驗報告 sha）。Phase 2 授權另存於 `phase2_authorization` 欄位。
- **驗證：** 先以真實審查報告完成一次離線模擬部署（部署、重複拒絕、回復皆通過）。
- **部署：** 2026-12-20 01:56Z 完成，plan 改為 `501d34b4`，新增 3 項，未改控制器程式。

## B3 跨 seed 部署紀錄（wave 25j，2026-12-20 02:19Z）

- **runtime：** bundle `expr4_phase2_b3_xseed_runtime_v1`，manifest `141e1da6…`。它是 wave 25f bundle（訓練那四個 run 的程式）的副本，`ext_code_record()` 與 checkpoint 內的 code map 逐鍵相同（record hash `71d328fa`）。改動只有以下三處：
  - `ext/nft_checkpoint_step.py` 新增延伸 run 目標路徑：YAML 的 `run` 與 `run_overrides` 必須和該 run 的 YAML、PASS STATUS、fingerprint 一致，且不允許 retry lineage；s42 路徑行為不變；
  - 4 個 YAML；
  - 測試。
- **對象：** `P2_Q4_high_{weak,strong}_s{43,44}_u200`，c=1e-4 與 c=1 兩種 replay，設計與 s42 v2 相同（4 個固定 prompt、round 0/50/200、tolerance .05）。
- **獨立審查：** ADOPT（Claude-independent，報告 sha `f44981de…`）。審查者自行在叢集載入未被作者 helper 檢查過的 round-50 checkpoint，fingerprint 與 code map 都相符。
- **已知風險：** c=1 replay 在真模型上的線性度尚未測過；若超出 tolerance，該 item 會明確 FAIL，不會寫入錯誤數字。
- **repo 版本差異：** repo HEAD 的 `train_variant.py` 帶 25i hook，`ext_code_record()` 與 25f 不同，因此這四個 item 只能從 25j bundle 執行，從 HEAD 執行會被 code-map guard 拒絕。
