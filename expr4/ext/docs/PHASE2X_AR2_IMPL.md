# Phase 2X-AR2 實作紀錄

## 檔案
- `expr4/ext/adaptive_ref_v2.py`（新）：純 python；`settings`、`step`、`replay`、`deadband`；控制器 `pi_rl`、`pi_ema_db`。
- `expr4/ext/train_variant.py`（+23 行）：`AR_V2_CONTROLLERS`；`adaptive_reference_settings`（V2 分支，僅當 controller 為 V2 時才 import 新模組）；`adaptive_reference_replay`（V2 轉發）；`ExtTrainer.__init__`（V2 時 `dual_ctl` 多一個 `ema_D`）；`controller_step`（V2 分支）；`_code_record`（僅 V2 run 才記錄 `adaptive_ref_v2.py` 的 sha256）。
- `expr4/ext/analysis/p2x_ar2_gate.py`（新）：預註冊閘門。
- `expr4/ext/experiments/P2X_AR2_*.yaml`（7）、`expr4/ext/gated/P2X_AR2_*_s43/_s44.yaml`（4，閘門通過後才移入 experiments）。
- `expr4/tests/test_adaptive_reference_v2.py`（新）。
- `expr4/ext/docs/PHASE2X_AR2_PREREG.md`。

## 設計
- 現有模式：未動 `AR_KEYS`、`AR_CONTROLLERS`、`controller_update`、`DUAL`；V2 鍵（step_max、ema_alpha、deadband）對舊控制器仍是 unknown key（舊錯誤訊息不變）。
- 狀態：`dual_ctl` 對 V2 多 `ema_D`（checkpoint 的 ext_state 帶它；舊控制器的 ext_state 不變）。訓練 log 欄位不變（`dual_D` = 該控制器實際使用的訊號、`dual_error` = 原始 e，不含死區）。
- 法則細節與動機證據見 PREREG §2–3。

## Trainer 摘要影響（規則 5）
`train_variant.py` 本身在 `EXT_CODE` 裡，所以**任何**對它的修改都會改變所有 `train_variant` 類 run 的 `ext_code_record()` 與 `code_sha256`（包含既有方法路徑）；這是無法避免的後果。
已避免的是：新模組 `adaptive_ref_v2.py` 沒有被加進 `EXT_CODE`，非 V2 run 不依賴它；V2 run 才在 trainer 的 `_code_record` 記錄它。`train_fingerprint`（解析後 config 的指紋）與既有 YAML 的 resolved config 完全不變（GOLD 測試）。
請 lead 注意：若要讓**已部署的既有 run**的 `code_sha256` 與部署當時一致，這個 commit 與同樣動 `train_variant.py` 的其他軌道需合併後再統一部署。

## 測試（實驗室 CPU，rc=0 且 pytest 摘要行）
見最終回報（含各檔摘要行）。
- `test_adaptive_reference_v2.py`：控制器序列（有界、速率限制、下限、開環階躍無單調反轉、玩具閉環 delay 0/3/5/10 無極限環）、死區與 EMA 遞迴、pi_rl 在不受限時等於舊 pi、解析驗證、NFT only、現有模式 GOLD 位元組一致（formal DDPO、formal NFT、legacy DDPO dual、4 個現有 YAML 的指紋與 train 區塊 sha256；GOLD 由 b1ba8eb 的程式算出）、舊路徑不 import V2、YAML 載入與 plan、trainer 與 replay 對拍、checkpoint 往返、閘門腳本（通過與各種失敗）。

## 未驗證／風險
- 未做 GPU 實跑；`P2X_AR2_smoke` 是第一次真實模型驗證。
- 玩具閉環只用靜態增益 plant；真實漂移是累積位移，可能仍會振盪——這正是 s42 要檢驗的。
- 下限 0.1、step_max 0.25、deadband 0.25、α 0.3 取自觀察到的有界 run 邊界與延遲算術，沒有掃描；結果不佳不可事後調參。
- 5070 Ti 的 d12 s42 PI 控制組是新跑，與 25n 的 5090 s42 不同卡，不可互相取代。
