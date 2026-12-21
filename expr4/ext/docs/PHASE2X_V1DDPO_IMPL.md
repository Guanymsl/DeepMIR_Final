# 實作：ACE-Step v1 的 Flow-SDE DDPO（2026-12-21）

預註冊：`PHASE2X_V1DDPO_PREREG.md`。v1 backend 本身：`PHASE2_V1_IMPL.md`。分支 `codex/x-v1ddpo`（自 b1ba8eb 分出）。

## 1. 變更檔案

| 檔案 | 變更 |
| --- | --- |
| `algorithms/policy_v1_ddpo.py`（新） | `ExprV1DDPOPolicy(ExprV1Policy)`：`trajectory`、`log_probability`、`rollout`、`identity`；`build_policy_v1_ddpo`、`code_record` |
| `ext/train_variant.py` | `ddpo` + `backend: acestep_v1` 的路由（見第 3 節）；其他路徑不變 |
| `tests/test_v1_ddpo.py`（新） | 11 個 CPU 測試（假 v1 模型） |
| `tests/data/v1ddpo_baseline_resolution.json`（新） | b1ba8eb 上產生的 175 筆解析紀錄（train fingerprint + 解析後 train 區段的 sha256） |
| `tests/test_policy_v1.py` | 改一個斷言：`apply_overrides(cfg, "ddpo", {"backend": "acestep_v1"})` 原本預期 raise，現在預期成功且 `train.ddpo` 不變；另加一個「未驗證 override 必須被拒」的斷言 |
| `ext/experiments/P2_V1D_*.yaml`（新，4 個） | smoke、formal s42／s43／s44 |
| `ext/docs/PHASE2X_V1DDPO_PREREG.md`、本文件（新） | |

**未改動：** `algorithms/policy_v1.py`、`algorithms/ddpo.py`、`algorithms/policy.py`、`train.py`、`ext/run_ext.py`、
GCCA、上游 v1 檔案、`ORDER.json`。`policy_v1.py` 的 docstring 與 `ExprV1Policy.trajectory` 仍寫「v1 沒有 DDPO」：
對 `ExprV1Policy` 這個類別而言仍然成立。DDPO 只存在於子類別，且 `policy_v1.py` 在 run_ext `CODE_FILES` 裡，所以刻意不動它。

## 2. 設計

- `transition` 與 `noise_seed` 直接綁定 GCCA `GuidedPolicy` 的函式，不重寫。`gaussian_logp_elements`、`block_sums`、
  `block_bounds`、`Trajectory` 也都從 GCCA 匯入。
- rollout 與 replay 的計算順序完全相同：`velocity` → `transition` → `gaussian_logp_elements` → `.double().sum(dim=(1, 2))`。
  這和 GCCA 的 rollout 與 `recompute_step` 一致，所以 CPU 上 rollout 與 replay 的 log-prob 逐位元相同。
- x_0 與 v1 ODE sampler（`_sample_latent`）的初始抽樣相同：同一個 generator、同形狀、同 dtype（bf16 → fp32 無損）。
  ε_k 依步序由 `Generator(noise_seed(seed))` 在 policy device 上抽出，和 `PolicyExtras.replay_noise` 重建的相同。
- `stds` 存 Python float，所以 `ddpo.py` 的 std 完全相等檢查有效；`timesteps == policy.ts`。
- 建構時拒絕 `transition != flow_sde`（`ace_renoise` 是 1.5 專屬）以及非有限或 ≤ 0 的 `noise_level`；
  每次 rollout 前檢查格點（ts[0] = 1、嚴格遞減、ts[K−1] > 0）。
- validation、round 0、EVD 使用繼承來的 v1 ODE sampler（`sample`／`generate`），沒有改動。
- `prompt_emb` 取 v1 encoder 輸出（text + speaker + lyric token）的 masked mean，GCCA 取的是 text hidden states。
  `ddpo.py` 不讀這個欄位。
- `policy_id = lora_sha256()[:16]`：每個 trajectory 算一次，約 31 MB GPU→CPU，每輪 4 次。估計每個 run 增加不到 1–2 分鐘，
  在 3 倍 minutes 餘裕內。

## 3. train_variant 路由（只在新的選擇性輸入下生效）

- `apply_overrides`（約 :408–414）：`method == "ddpo"` 且有 `backend` 時，只允許 `V1_DDPO_OVERRIDES` =
  {backend, seed, rounds, prompt_order, kl_beta, learning_rate}，其餘一律拒絕。這個輸入以前會 raise，
  所以沒有任何以前有效的解析會改變。NFT + backend 仍走原本的 `need("diffusion_nft", ...)` 與 PORTED_KEYS 拒絕規則。
- `ExtTrainer._code_record`（約 :727–729）：只有 v1 + ddpo 的 run 才額外記錄 `algorithms/policy_v1_ddpo.py`。
- `run()`（約 :1479）：v1 + ddpo 時改用 `build_policy_v1_ddpo`；v1 NFT 與 1.5 仍用原本的 builder。
- `run_smoke`（約 :1618–1630）：
  - 全部 variant 都是 v1 時，以 base init seed 建 v1 policy（任一 variant 為 ddpo 就用 DDPO 類別）；
  - 1.5 與 v1 variant 混用時拒絕；
  - `ddpo_gates` 只接受「全部 variant 都是 v1 DDPO」的 smoke；
  - 既有 smoke 沒有 v1 variant，`v1_smoke` 自己傳入 policy，所以都不會進入新分支。
- `_log_checks(..., ddpo_gates=None)`（約 :1563–1595）：預設 None，既有 smoke 行為不變。
  有設定時檢查 parity event 總數 ≤ `parity_events_max`，其餘只記錄。
- `policy_config_problems`（約 :1351）：v1 policy 若帶 `noise_level`，其 (transition, noise_level) 必須等於設定值。

## 4. 逐位元相同的證據

`test_existing_yamls_resolve_byte_identically` 用 `resolution_records()` 重新解析下列項目，比對 b1ba8eb 上
以同一函式產生的 175 筆 gold，結果完全相同：

- formal config，以及正式 DDPO／正式 NFT（無 override）；
- 每個 train_variant YAML 與其 smoke variant；
- 每個 p3_train YAML（經 `P3_OVERRIDES`）。

除 gold 外只多出 4 筆，正是新 YAML 的 4 個 id。指名檢查的項目包括 `formal_ddpo`、`formal_nft`、`P2_DDPO_kl02`、
`P2_DDPO_formal_s43_u600`、`P2_V1_nft_formal_s42`、`P3X_R0_s43_S1`。既有的 `test_legacy_fingerprints_byte_identical`
（110 筆）與 `test_pre_port_yamls_resolve_exactly_as_before`（146 筆）也照樣通過。

## 5. Code digest 的影響（必須在部署前知道）

- `policy_v1_ddpo.py` 只在 v1 DDPO run 中記錄：checkpoint code record 與 STATUS 的 policy identity。
  它**不在** run_ext `CODE_FILES`／`TRAINER_CODE` 裡，所以既有方法路徑的 digest 不依賴新模組。
  代價是 run_ext 的「前一次 PASS 就不重算」捷徑不會察覺之後對它的修改（`algorithms/ddpo.py` 也一樣）；trainer checkpoint 會察覺。
- **無法避免：** 路由必須寫在 `train_variant` handler 裡，所以 `ext/train_variant.py` 的內容 hash 一定會變。影響如下：
  - `ext_code_record()` 寫進每個 ExtTrainer 與 P3Trainer 的 checkpoint。程式拉到叢集後，**尚未完成**、
    checkpoint 由舊程式寫入的 train_variant 或 p3_* run 一旦需要 resume，`Trainer.load_state_dict` 會以 code 不符拒絕。
    已在執行中的 process 不受影響，因為模組已載入記憶體，只有之後的重試或 resume 會被拒。
  - `run_ext.code_sha256` 會變，影響這些類型：train_variant、nft／ddpo_checkpoint_step、v1_smoke、refdev_unified、
    b3_linearity_replay、全部 p3_*。之前 PASS 的項目若被重新呼叫，會重算而不是直接沿用。
  - 1.5 與 v1 NFT run 的 code record **鍵**不變，但 `ext/train_variant.py` 的**值**會變。
    所以「code record 相同」只在結構上成立。
  - **部署建議：** 等所有進行中的 P3X p3_train 與 P3X_TEST 項目，以及任何未完成的 train_variant run 結束後，
    再把這份程式拉到叢集。`after_ended` barrier 管的是 job 順序，不管程式何時拉取。

## 6. 測試結果（實驗室主機，CPU，nice，`CUDA_VISIBLE_DEVICES=`）

判定只看 pytest 摘要行加 rc。以下為最終程式碼的完整重跑結果。

| 測試檔 | 摘要行 | rc |
| --- | --- | --- |
| `test_v1_ddpo.py`（新） | 11 passed | 0 |
| `test_policy_v1.py` | 15 passed | 0 |
| `test_policy_v1_upstream.py` | 3 skipped（需要已部署的 v1 tree `$ACESTEP_V1_ROOT`，沙箱沒有；`policy_v1.py` 與上游檔案未改動） | 0 |
| `test_ext_train_variant.py` | 14 passed, 1 skipped | 0 |
| `test_ext_train_smoke.py` | 1 passed | 0 |
| `test_ext_train_yaml.py` | 135 passed | 0 |
| `test_trainer_algorithms.py` | 10 passed | 0 |
| `test_phase3_port.py` | 7 passed | 0 |
| `test_phase3_math.py` | 11 passed | 0 |
| `test_phase2_w25r_gates.py` | 76 passed | 0 |
| `test_adaptive_reference_ctrl.py` | 55 passed | 0 |
| `test_ddpo_checkpoint_step.py` | 19 passed | 0 |
| `test_nft_checkpoint_step.py` | 7 passed | 0 |
| `test_ext_train_estimators.py` | 6 passed | 0 |
| `test_ext_train_sampling.py` | 6 passed | 0 |
| `test_phase2_ddpo_configs.py` | 2 passed | 0 |
| `test_phase2_w25i_hooks.py` | 18 passed | 0 |
| `test_phase2_w25s_numerics.py` | 63 passed | 0 |
| `test_ext_infer.py` | **1 failed**, 21 passed（`test_handlers_cover_contract`） | 1 |

`test_ext_infer.py` 的失敗是既有問題：在未修改的 b1ba8eb 上執行，同一個測試以相同方式失敗
（1 failed, 21 passed，rc 1），原因是 `run_ext.HANDLERS` 多了 p3_* handler。本變更沒有動 `run_ext.py`，所以未修，記為 FAIL。

## 7. 尚未解決的風險

- CUDA 上 rollout 與 replay 是否一致（bf16 autocast 下的非決定性）只能由 `P2_V1D_smoke` 的零 parity event gate 實測；
  CPU 測試只證明程式路徑逐位元一致。1.5 DDPO 在 CUDA 上的實測是 `logprob_check_max` ≤ .005、parity event 0。
- 速度與 VRAM 是推算值（見預註冊第 9 節），還沒有 v1 DDPO 的實測。
- `test_ext_infer.py::test_handlers_cover_contract` 在 b1ba8eb 上就已經失敗（run_ext 多了 p3_* handler），與本變更無關，未修。
- gold 檔是我在 b1ba8eb 上產生的；獨立審查只確認了檔案內容，沒有重新產生。

## 8. 獨立審查

審查者是另一個 Claude subagent，唯讀；它沒有執行測試，也沒有重新產生 gold 檔。判定 PASS，沒有 blocking issue。
處理方式：

- SHOULD-FIX「缺少本文件」：已補上。
- SHOULD-FIX「`train_variant.py` 的 hash 變動影響進行中的 run」：無法避免，影響已寫進第 5 節並附部署建議。
- 已修正的 NIT：
  - 測試中的私人路徑 regex 改為通用樣式，不再含任何使用者名稱；
  - x0 檢查改為攔截 `_sample_latent` 內實際的抽樣；
  - `_ddpo_kl_mean` 的分母改為非空值的個數；
  - 預註冊補充 seed salt 會改變訓練 timestep，以及 fp32 rollout 對 bf16 ODE 的精度不對稱。
- 只記錄、未改的 NIT：
  - 每個 trajectory 都計算 `lora_sha256`；
  - `prompt_emb` 的定義與 GCCA 不同；
  - `policy_v1_ddpo.py` 不在 run_ext digest 裡。
