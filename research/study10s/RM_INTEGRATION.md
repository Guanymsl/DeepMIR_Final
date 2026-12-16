# RM_INTEGRATION:reward model 怎麼接進 10 秒管線(2026-12-16)

**現況:**團隊 RM(Robust_RM M3)已經接上(`TeamRM`,label `MAIN`),但驗收關卡判 **NOT_ACCEPTED**(見 `M3_VALIDATION.md`)。在關卡通過並凍結之前，訓練包裝器會拒絕用它做正式訓練。舊 AIME-MERT RM 只作參考欄，不是主線 RM。

`rm/` 是本次 commit 當下的快照;M3 adapter(revision 2)仍在開發，可能還會改。

## 1. 檔案
| 檔案 | 內容 |
|---|---|
| `rm/reward_adapter.py` | 共同介面 `RewardAdapter`、`PreprocessConfig`;實作 `OldAIMEMertRM`(REFERENCE_ONLY)、`MockRM`(SYNTHETIC)、`TeamRM`(MAIN,M3);訓練橋接 `TrainRewardBridge` |
| `rm/rm_validation.py` | 8 項驗收(CLI 與 `run_validation()`),含 `--verify-freeze` |
| `rm/team_rm_fields.json`、`rm_m3/team_rm_fields_m3.json` | 交付欄位(手填;`UNKNOWN` 一律算缺) |
| `rm/fields/*.json` | 舊 RM / mock 的欄位 |
| `rm/test_reward_adapter.py`、`rm/test_rm_validation.py`、`rm/minitest.py` | 單元測試(MockRM 與合成音訊，只用 CPU);`minitest.py` 是不需要 pytest 的簡易執行器 |
| `rm/smoke_runs/old_aime_reference_2026-12-15/` | 舊 RM 跑完整驗收流程的 SMOKE 輸出(不是結果) |
| `rm_m3/m3_run.py`、`rm_m3/post_m3.py` | M3 的 S1–S5 驗收執行與後處理 |

## 2. 介面
```
score(audio_batch [B, C, T] float32, sample_rate, prompts: list[str] | None) -> np.ndarray [B]   # 每首一個純量
info() -> {name, version, label, weights_path, weights_sha256, preprocess, determinism, main_line_allowed, ...}
```
- 前處理(`PreprocessConfig`)會寫進 `info()` 與訓練的 resolved config:聲道 → 重取樣 → 裁切 / 補零(`reject`、`crop_or_pad_end`、`center_crop_or_pad`)→ 響度正規化(可選)。
- 決定性：每次 `score()` 在固定種子的 scope 內執行(關 TF32、cuDNN deterministic),離開時還原 RNG 與旗標;呼叫前檢查所有子模組都在 `eval()`。
- 輸入有 NaN / Inf 直接拒絕。
- 標籤:`MAIN`(唯一可訓練)、`REFERENCE_ONLY`、`SYNTHETIC`、`STUB`。

### TeamRM(M3)
- 輸入:[CLAP audio 512 | MERT-v1-330M 1024 | CLAP text 512] → TuneJury MLP → 整段一個純量，越高越好;吃文字。
- 建構時檢查權重 sha256(`07e44165…`)與 repo commit(`087c9469…`);位置用 `ROBUST_RM_REPO` 指定。
- **adapter revision 1**(驗收關卡實際跑的版本):長度規則 `reject`(必須剛好 `duration_s` ± 1 樣本)、整批一次 encode。`2_compat10` 不通過就是因為 `reject`。
- **adapter revision 2**(本次快照的預設,`TEAM_ADAPTER_REVISION = 2`;開發中;本機還沒有 revision 2 的關卡結果，也還沒重新凍結):
  - 長度規則 `official_first_30s`:接受任何長度，只保留前 30 秒、不補零，與官方 `score.score_audio` 相同;10.0 秒的 clip 在兩個規則下完全不變。
  - `microbatch = 1`:每首各自走一次官方 encode,分數不再受同批其他 clip 影響(revision 1 在 CUDA fp16 下批次與單首最多差 6.6e−4,出自 adapter docstring)。
  - 要回到 revision 1:`TeamRM(crop_pad="reject", microbatch=0)`。
- **跨環境呼叫:**訓練環境若無法 import 官方 scorer,設 `TEAM_RM_TRANSPORT=subprocess`,由 `rm/m3_score_server.py` 在 M3 的 venv 裡以子行程打分(`TEAM_RM_SERVER_PYTHON` 指到該 venv 的 python;`TEAM_RM_SERVER_PATH_PREFIX` 可選)。失敗一律拋錯，不會補值。

## 3. 環境變數(不要寫死路徑)
| 變數 | 用途 |
|---|---|
| `ROBUST_RM_REPO` | Robust_RM checkout(M3) |
| `TEAM_RM_TRANSPORT`、`TEAM_RM_SERVER_PYTHON`、`TEAM_RM_SERVER_PATH_PREFIX` | M3 子行程打分(見上) |
| `TNFT_ROOT` | TemporalDiffusionNFT 專案根目錄(舊 RM adapter、訓練器) |
| `STUDY_BASE` | 放 `TemporalDiffusionNFT/`、`final_project/` 等的上層資料夾(預設是 `rm/` 的上兩層) |
| `BS1770_PATH` | ITU-R BS.1770 響度實作 `bs1770.py`(尚未進 repo)。只有開啟響度正規化時才需要;M3 與舊 RM 都不開 |

## 4. 驗收與凍結(`rm_validation.py`)
```
python rm_validation.py --adapter team --fields ../rm_m3/team_rm_fields_m3.json --pairs aime_test --probes aime_test --out <dir>
python rm_validation.py --adapter team --verify-freeze <dir>/FREEZE.json      # 之後每次使用前
```
| # | 檢查 | 判定 |
|---|---|---|
| 1 | 來源 / 格式 / 授權 / 訓練資料等手填欄位 | null、空字串、`TODO…`、`UNKNOWN…` 都算缺 → FAIL |
| 2 | 10 秒相容(48 kHz 立體聲、剛好 10.0 s) | 另記錄 9.9 / 10.1 / 30 s 是否被接受 |
| 3 | 重複打分一致性 | 3 次的最大差 ≤ tol |
| 4 | 分數範圍、變異、NaN / Inf | 有 NaN / Inf 或 SD = 0 → FAIL |
| 5 | 真人偏好排序(AIME test pairs) | pair 與 cluster bootstrap 兩個 CI 下界中較小者 > 0.5 才 PASS |
| 6 | 反事實探針(靜音、噪音、hum、失真、音量、截斷、淡出、循環) | 效果量 d,只在同一 RM 內比較 |
| 7 | reward-hacking 風險摘要 | HIGH / MEDIUM / LOW,規則在看到團隊 RM 資料前寫定 |
| 8 | 凍結 | `FREEZE.json`(權重 sha256、evaluator 版本、欄位檔 sha256) |

- 只有 label = MAIN 且第 1–5、7、8 項全部 PASS,才是 `ACCEPT`。
- AIME 偏好對與音訊不在 repo 裡(資料授權);路徑用參數指定。

## 5. 接到訓練器
- `train/train10.py` 以模組方式匯入**未修改的** TemporalDiffusionNFT `scripts/train.py`,在記憶體中把 `make_reward` 換成 `TrainRewardBridge`,並記下當前 caption 給吃文字的 RM。
- 整段純量複製到 10 個 1 秒 bin;A3(standard)與 A1(DDPO)下局部 credit 恆為 0。
- label 不是 `MAIN` 的 RM 一律拒絕訓練;只有 `--smoke` 加 `SMOKE_` 開頭的 tag 才能用舊 RM 或 mock 測管線。
- MAIN RM 必須搭配 `--rm-freeze <FREEZE.json>`,權重、evaluator 版本或前處理任何一項不符就拒絕(`train10.py` 與 `train/score_dir.py` 都檢查)。
- 另一個較乾淨但未套用的接法:`train/patches/reviewed_reward_plugin.patch`(需另行審查)。

## 6. 舊 RM 的 SMOKE(只確認管線正確)
- 數字在 `rm/smoke_runs/old_aime_reference_2026-12-15/VALIDATION.md`:AIME test 準確率 0.699,與 GCCA 的值一致;風險 HIGH(白 / 粉紅噪音反而加分、1 秒循環加分)。
- 舊 RM 不能當主線，也不能當獨立證據。
