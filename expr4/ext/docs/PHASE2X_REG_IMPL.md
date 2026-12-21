# Phase 2X-REG 實作紀錄：matched regularization（DDPO vs NFT）

**狀態：** 程式、測試、YAML 完成（branch `codex/x-reg`，未 push）；lab CPU 測試結果見 §3；GPU smoke 尚未執行。
預註冊：`PHASE2X_REG_PREREG.md`。舊草稿（`tmp/expr4_reg_math`，基於舊版 train_variant）只作參考，逐段移植到目前的
樹上，沒有覆蓋任何現有檔案。

## 1. 改動檔案

| 檔案 | 內容 |
|---|---|
| `ext/reg_match.py`（新） | `reference_term` 的解析（`resolve_reference_term`，嚴格鍵、正有限值、只與 seed / learning_rate / rounds / prompt_order 併用）、w_k = b_k²/(2σ_k²)（由 policy 自己的 `transition` 以 float64 探測，並與設定 grid 比對）、係數 `coefficients`、`ddpo_update_reg` / `nft_update_reg`（正式 update 的逐行複本，只把 reference term 換成可插拔；reg/coefs 為 None 時逐位元等於正式版）、`trainer_update`、`log_row`、`log_checks`、`code_record` |
| `ext/train_variant.py` | `known` 加 `reference_term`（:399）；`apply_overrides` 解析並記入 `train.ext`（:574-577）；`ExtTrainer.__init__` 只在 reg run 加 4 個 log 欄位並計算 c_k（:686-695）；`_code_record` 只在 reg run 加入 reg_match.py（:744-746）；`update` override，無 reg 時直接呼叫 `Trainer.update`（:749-754）；`run_round` 寫入 reg 欄位（:1024-1026）；`verify_run`、`_log_checks` 的 reg 檢查（:1255-1258、:1599-1601）；`run_smoke` 的選用 `reg_ckpt_diag` 段（:1701-1707） |
| `ext/run_ext.py` | handler `reg_ckpt_diag`（:69）、`TRAINER_CODE["reg_ckpt_diag"]`（:95）、`OPTIONAL_TRAINER_CODE` + `optional_code`（:98、:122）、`code_sha256(kind, extra=())`（:133；extra 為空時與舊公式相同）、`run_experiment` 傳入 `optional_code(exp)`（:251） |
| `ext/reg_ckpt_diag.py`（新） | checkpoint 診斷（prereg §6）：target 解析與 provenance、共同 bank、逐 pair 梯度、形狀係數、真 AdamW step、parity gate、輸出；`smoke()` 供 P2X_REG_smoke 使用 |
| `ext/experiments/P2X_REG_*.yaml`（7 個新） | smoke、五個 arm、diag（prereg §5） |
| `tests/test_reg_match.py`、`tests/test_reg_ckpt_diag.py`（新） | 見 §3 |
| `tests/data/xreg_baseline_resolution.json`（新） | base commit b1ba8eb 時 148 個條目（正式設定、兩方法無 override、每個 train_variant YAML / variant）的 train fingerprint、canonical train sha256、expected counts；在修改前產生 |

## 2. 設計重點

- **opt-in：** 沒有 `reference_term` 時，resolved config、fingerprint、log 欄位、checkpoint code record、update 路徑全部不變
  （回歸測試對 148 個條目逐位元比對）。
- **Trainer digest：** reg_match.py 不在 `CODE_FILES`、`TRAINER_CODE["train_variant"]`、`EXT_CODE` / `ext_code_record()`。
  只在 (i) reg run 的 checkpoint code record、(ii) 使用 `reference_term` 的 YAML 的 run_ext `code_sha256`
  （`optional_code`）、(iii) `reg_ckpt_diag` type 出現。**但** train_variant.py 與 run_ext.py 本身有改，所以所有
  train_variant / checkpoint / p3 類 run 的 `ext_code_record()` 與 run_ext `code_sha256` 都會變：進行中的 run 不能用
  新 bundle 續跑（`Trainer.load_state_dict` 會拒絕），既有 PASS 的 run_ext idempotent shortcut 不再適用（code_sha256
不同，handler 會再被呼叫）；B3 類對舊
  checkpoint 的 code rule 要以 orchestration 例外處理（train_variant.py 屬 ORCHESTRATION）。須以新 bundle 部署。
- **DDPO 形式：** 精確 KL 永遠照算並記為 `ddpo_kl` / `reference_deviation`，所以三個 DDPO arm 的 drift 量相同；
  reg velocity 來自同一次 reference `log_probability` 呼叫（out[3]）。`kl_beta_used` 在常數形式留空、在加權形式
  寫 β_eff；NFT reg run 的 `reference_coefficient_used` 留空，實際係數平均在 `reg_coef_mean`。
- **log 檢查：** `reg_columns_consistent`（每輪 reg_coef_mean 等於由設定 grid 重算的 c_k 平均，rel 1e-9）；DDPO 加權
  形式另有 `reg_equiv_kl_parity`（每輪 reg_term = β_eff·ddpo_kl，rel 1e-3 + 1e-12）。失敗即 verify_run FAIL。
- **diag：** target 允許 `overrides: {}`（既有 `extension_target` 不允許），其餘 provenance 與 B3 相同；code rule 為同檔案
  集合 + 非 ORCHESTRATION 檔逐檔相同。缺 target 時其餘照跑並 FAIL。所有門檻為程式常數（YAML 不同即拒絕）。

## 3. 測試結果（lab CPU，`pytest -q`，rc）

提交 3268442 的樹（之後只加本文件），lab CPU（torch 2.10.0+cu128，CUDA 關閉）：

| 檔案 | 結果 | rc |
|---|---|---|
| test_reg_match（新） | 21 passed | 0 |
| test_reg_ckpt_diag（新） | 6 passed | 0 |
| test_phase3_port / test_phase3_math / test_phase2_w25r_gates | 7 / 11 / 76 passed | 0 / 0 / 0 |
| test_ext_train_variant | 14 passed, 1 skipped（只有 win32 的 pre-hook 參考值，既有） | 0 |
| test_ext_infer | 1 failed, 21 passed：`test_handlers_cover_contract`；base commit b1ba8eb 上同樣 1 failed, 21 passed | 1 |
| test_ext_train_yaml / test_phase2_w25s_numerics / test_ddpo_checkpoint_step / test_nft_checkpoint_step | 135 / 63 / 19 / 7 passed | 0 |
| test_ext_train_smoke / test_policy_v1 / test_ext_train_estimators / test_ext_train_sampling | 1 / 15 / 6 / 6 passed | 0 |
| test_adaptive_reference_ctrl / test_matched_filter_probe / test_phase2_ddpo_configs / test_phase2_w25i_hooks / test_phase3_trainer | 55 / 2 / 2 / 18 / 6 passed | 0 |

新測試涵蓋：grid 權重閉式與已知值、t = 1 邊界；fake policy（latent [1, 250, 64]，fp32）上逐 pair KL = w·MSE；(c) 對正式
DDPO 的 loss／梯度 parity（prereg §4.2 容差，advantage 0 與非 0、kl_beta 與 grid_mean 兩種寫法）；無 reg 與 NFT 常數
係數逐位元相同；(b) 常數係數梯度；NFT profile（§4.4，依 §10 修正後的比較對象）；override 解析與拒絕組合；148 條
回歸；digest 規則；3 輪 ExtTrainer 上 (c) 追蹤 (a)（§4.5）；(b)(e) 的 log 欄位與 log 檢查（含反例）；YAML id／barrier／
expected；diag 在五個 CPU arm 上 PASS、缺 target 時 FAIL 且保留輸出、各項拒絕；P2X_REG_smoke YAML 在 CPU 端到端 PASS
（含 resume 與 diag smoke）。

第一次 lab 執行時 §4.4 原設計失敗（rel 3.0e-5 > 1e-5），原因與修正見 prereg §10；容差未改。

獨立審查：另一個 Claude subagent（只讀，未看本文件的結論），結論 PASS（無阻擋問題），提出的 should-fix 已全部採納
（YAML parity_tolerance 必須等於常數、G1 補 (c) 非 PASS、移除不存在的文件引用、digest 測試加強、log_checks guard、
diag old log-prob 改 grad mode、docstring 用詞）；部署須用新 bundle 的提醒寫在 §2。

## 4. 未驗證／風險

- GPU 上尚未執行：真 bf16 DiT 上的 `reg_equiv_kl_parity`、diag parity 與 VRAM 由 P2X_REG_smoke 首次檢查。
- 時間估計來自既有 5090 run（DDPO 2381 s、NFT 2300 s 含 EVD）；diag 30 分鐘為推算（每 pair 約 5 次 forward + 2–3 次
  backward）。
- 部署須用新 bundle（見 §2）；controller 的 after / after_ended 語意沿用既有 YAML 慣例，本 repo 無法測試。
- `test_ext_infer.py::test_handlers_cover_contract` 在 base commit 就因 P3 handler 失敗（見 §3）；新增 handler 不改變其狀態。
