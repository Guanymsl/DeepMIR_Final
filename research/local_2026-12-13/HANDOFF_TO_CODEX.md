# HANDOFF_TO_CODEX:Claude 本機研究兩階段(2026-12-12 23:50 – 12-13 12:30)

**結果**:兩階段的報告、數學推導、程式、測試、原始統計、驗收紀錄、失敗紀錄與 ledger 都在本目錄。全部測試通過(見 §4)。patch 都沒有套用到正式訓練程式。
本機研究只用 RTX 4050 筆電、CPU,以及學校 CPU 叢集(只有合成 Monte Carlo)。沒有操作實驗室 GPU,也沒有讀取 prompts 301–600。

- **Codex 是唯一 active executor。** 這裡的東西都是「待審查候選」。本 branch 只新增 `research/local_2026-12-13/`,沒有改動 repo 其他檔案。
- 兩階段原本各自是本機 git repo,沒有 push:
  - `overnight_local_2026-12-13` @ 8142c4e
  - `local_phase2_2026-12-13` @ 90080fd
- 這裡是經過隱私處理的公開版(§6)。未處理的原版與私有檔案留在本機,見 §7 與 `LOCAL_ONLY_MANIFEST.json`。
- 子目錄內的文件是當時的快照,內容不再改寫。之後的更正與 Codex 的審查意見集中在本檔 §8。

## 1. 建議 Codex 優先整合(依序)

1. **λ 非零下限**(不需新程式,用 c015f9d 的 `lambda_schedule`)
   - 設定:`{"mode": "linear", "knots": [[260, 1.0], [340, 0.25]]}`;另一個選項是固定 λ = 0.25。
   - 依據:
     - 夜間 E8/E9:10 個配對 seed,A6 的 body 優勢在 0-based 第 278–425 次更新達到峰值,之後退化;
     - Phase II 合成訓練 S1;
     - A12 Monte Carlo(L2b/L2′/L2c):λ = 0.25 時,Adam 平衡誤差比 0.998–1.065(`phase2/results/a12_tables.md`)。
   - 數學:`phase2/math/MATH_PHASE2.md` 命題 L2、L2b、L2′、L2c。
   - 測試:`phase2/patches/check_lambda_schedule_knots.py`。
2. **c015f9d 的首 knot 預算檢查**
   - 問題:首 knot ≥ run 預算時,schedule 被接受但永遠不生效。
   - 我只提出審查意見;Codex 已在本機 train.py 加上檢查(未提交)。
3. **評估協議**(不需訓練):每次評估同時報告三項:
   - 整首;
   - 尾段權重 0.25;
   - 前 24 秒;

   並加上反事實轉換健康檢查。依據:`phase2/LOCAL_PHASE2_RESULTS.md` §4。
4. **`reward_time_weights`**(訓練 reward 尾段權重 0.25)
   - 檔案:`phase2/patches/reward_time_weights.py`、`.diff`,7/7 測試。
   - 證據:可利用的尾段分數少 62%;Audiobox PQ ρ 從 0.444 升到 0.504。
   - 理論:W1′ 給出 w* = 0.18–0.28。
   - **先處理 §8 的長度/mask 正規化問題,再上 GPU。**
5. **`drift_trigger_monitor`**(只記錄、不改 λ)
   - 檔案:`phase2/patches/drift_trigger_monitor.py`。
   - 驗證:與 33 個 run 的離線規則逐一相同,續跑結果一致。
   - 留一 seed:adaptive 觸發 10/10,但控制組也有 8/16 觸發。只適合當監測。
6. **`position_shape` / PNstable**
   - 檔案:`phase2/patches/credit_position_shape.py`、`.diff`,9/9 測試。
   - 保持離線候選:異質 temporal mass 下欄約束不成立,見 §8。
7. **本機自動實驗 runner**:`phase2/runner/`(已修復,6 組測試)。只在 Codex 想用筆電排隊時才需要。

**不建議投入正式算力**:
- 能量校正、MuQ ensemble reward:負結果。
- 夜間的 reliability-aware credit、Body Gate、每次更新的 adaptive λ:已被削弱。
- 夜間的 `patches/lambda_schedule.py`:已作廢,被 c015f9d 取代。

## 2. 指定的七項成果

| 項目 | 程式/patch | 測試 | 推導/結果 |
|---|---|---|---|
| 1. reward_time_weights | `phase2/patches/reward_time_weights.py`、`.diff` | `test_reward_time_weights.py` 7/7 | `phase2/math/MATH_PHASE2.md` 命題 R1、W1、W1′;`phase2/LOCAL_PHASE2_RESULTS.md` §4 |
| 2. position_shape / PNstable | `phase2/patches/credit_position_shape.py`、`.diff` | `test_position_shape.py` 9/9 | `phase2/math/P0_position_normalization.md`;`phase2/scripts/p0_posnorm.py`;`phase2/results/p0_posnorm.json` |
| 3. drift_trigger_monitor | `phase2/patches/drift_trigger_monitor.py` | `test_drift_trigger_monitor.py` | `phase2/scripts/t1_trigger_cv.py`;`phase2/results/t1_trigger_cv.json`;命題 T1(定性) |
| 4. λ schedule 審查與測試 | — | `phase2/patches/check_lambda_schedule_knots.py`(2,000 組隨機 schedule 性質測試 + 建議 knots) | `phase2/LOCAL_PHASE2_HANDOFF_TO_CODEX.md` 第四節;夜間 `overnight/patches/README.md`(作廢說明) |
| 5. 非零 λ 下限推導 | `phase2/a12/*.py`、`*.sbatch`;`phase2/scripts/math_phase2.py`、`s1_synth.py` | A12:264/264 任務 COMPLETED | `phase2/math/MATH_PHASE2.md` L1(更正後)、L2、L2b、L2′、L2c;`phase2/results/a12_tables.md`、`a12_l2*.json`、`s1_synth_*.json` |
| 6. Rubric R2 穩定性 | `phase2/scripts/r2_offline.py`、`adam_scaling_check.py` | 數值檢查通過 | `phase2/math/R2_adam_drift.md`(A1–A4);`phase2/results/r2_offline.json`;結論是非因果性的 |
| 7. 本機自動實驗 runner | `phase2/runner/runner.py`、`jobkit.py` | `test_runner.py`(6 組) | `phase2/FAILURE_LOG.md`(修復經過) |

## 3. 檔案索引

完整清單與每個檔案的 SHA-256 在 `FILE_INDEX.md`。

### `overnight/`(2026-12-12 23:50 – 12-13 11:00)

- **報告與交接**
  - `OVERNIGHT_LOCAL_RESEARCH_REPORT.md` / `.pdf`(7 頁);
  - `OVERNIGHT_HANDOFF_TO_CODEX.md`;
  - `OVERNIGHT_RESULTS.md`、`OVERNIGHT_STATUS.md` / `.pdf`、`OVERNIGHT_RUN_PLAN.md`。
- **紀錄**:`OVERNIGHT_EXPERIMENT_LEDGER.json`、`FAILURE_LOG.md`(第 12 項是獨立驗收發現與修正)、`RESOURCE_USAGE.json(l)`。
- **`scripts/`**
  - E1 RM 壓力測試;
  - E2 MuQ-MuLan、E2b Audiobox;
  - E3 reward 校正;
  - E4 credit 重播;
  - E5 退火/Body gate;
  - E6 可靠度/A8;
  - E8 訓練軌跡、E9 觸發器、E10 預算比較;
  - 圖、報告建置;
  - `fetch_*_remote.py`(叢集唯讀匯出,路徑改由環境變數提供)。
- **`results/`**:各實驗原始輸出。`all_logs_budget2560.json` 以 gzip 存放;`e1_rm_stress.jsonl`、`smoke_e1.jsonl` 與 `audiobox_existing.json` 的 clip id 已假名化。`results/fig/` 是圖。
- **`patches/`**:夜間的 λ schedule patch 與測試,**已作廢,請勿套用**。

### `phase2/`(2026-12-13 上午 – 12:10)

- **報告與交接**
  - `LOCAL_PHASE2_REPORT.md` / `.pdf`(24 頁);
  - `LOCAL_PHASE2_HANDOFF_TO_CODEX.md`、`LOCAL_PHASE2_RESULTS.md`。
- **紀錄**:`LOCAL_PHASE2_LEDGER.json`(13 筆)、`FAILURE_LOG.md`、`RESOURCE_USAGE.jsonl`、`queue.json`。
- **`math/`**:`MATH_PHASE2.md`(R1、L1、L2、L2b、L2′、L2c、W1、W1′、T1)、`P0_position_normalization.md`、`R2_adam_drift.md`。
- **`patches/`**:三個候選 patch、兩份 diff、測試,以及 `credit_HEAD_9ad3b1f.py`(diff 的基準;與 repo 中 `temporal_nft/tnft/credit.py` 位元組相同)。
- **`scripts/`**
  - R1 RM 反事實轉換;
  - M1–M3 MuQ;
  - P0 position normalization;
  - S1 合成訓練;
  - R2 離線分析;
  - T1 觸發器交叉驗證;
  - 數學數值檢查(`math_phase2.py`、`w1_ar_correction.py`、`r1_offset_invariance.py`、`r1_offset_batch_credit.py`、`adam_scaling_check.py`);
  - 圖、報告建置、ledger。
- **`a12/`**:A12 Monte Carlo 程式、sbatch、彙整程式、README。`fetched/out*/` 是 264 個任務的原始 JSON;Slurm `*.out` 被 repo `.gitignore` 排除,內容與 JSON 重複。
- **`results/`**:R1(clip id 已假名化)、S1、A12、W1′、P0、T1、R2 的原始統計與測試輸出。
- **`fig/`**:
  - 真實音訊代理圖:`real_*.png`;
  - 合成/Monte Carlo 圖:`synthetic_*.png`、`mc_*.png`。

  兩類圖分開標示。

### `verification/`

- `PHASE2_INDEPENDENT_VERIFICATION.md`:Phase II 獨立驗收原始紀錄,共 0 嚴重、3 中、7 小、1 風格,全部已修正。修正對照見 §9。
- `phase2_checks/`:驗收者的獨立重算程式(W1′ 交叉項、L1 人為假象、s² 偏誤)。
- `phase2_test_outputs/`:驗收時的測試輸出。
- `SYNC_TEST_RUN_2026-12-13.md`:本次同步前重跑的全部測試。
- `SYNC_PRIVACY_AUDIT.md`:本次同步的獨立隱私與完整性稽核,以及修正對照。
- 夜間階段的驗收:報告是在對話中回傳的,沒有獨立檔案。發現與修正記在 `overnight/FAILURE_LOG.md` 第 12 項;E8、E9、E1、E2b、E10 的數字已從原始資料重算吻合。

### 其他

- `LOCAL_ONLY_MANIFEST.json`:未公開項目的本機位置與 SHA-256。這份清單本身可以公開:只有相對路徑、雜湊與方法說明,沒有私有內容。

## 4. 測試結果(2026-12-13 12:27,Python 3.11.9,numpy 2.2.6)

| 測試 | 環境 | 結果 |
|---|---|---|
| `phase2/patches/test_reward_time_weights.py` | 公開樹 | ALL PASSED (7) |
| `phase2/patches/check_lambda_schedule_knots.py` | 公開樹 + 同層 `TemporalDiffusionNFT` checkout | ALL PASSED |
| `phase2/runner/test_runner.py` | 公開樹 | exit 0(6 組) |
| `overnight/patches/run_tests.py` | 公開樹 | ALL PASSED(作廢 patch 的紀錄) |
| `phase2/patches/test_position_shape.py` | 本機布局(需私有輸入) | ALL PASSED (9/9) |
| `phase2/patches/test_drift_trigger_monitor.py` | 本機布局 | ALL PASSED |
| `phase2/scripts/r1_offset_invariance.py` | 本機布局 | ALL PASSED |
| `phase2/scripts/r1_offset_batch_credit.py` | 本機布局,唯讀匯入 Codex 工作副本的 `credit.py` | ALL PASSED(最大差 1.4e-15) |
| `reward_time_weights.diff`、`credit_position_shape.diff` | TNFT HEAD 0273bc3,`git apply --check --cached`(唯讀) | 兩份都 OK |

「本機布局」的意思是:這些測試透過 `scripts/c2.py` 在 import 時讀取 `development_ids.json` 與 `gradient_eval.json`,或讀取 Codex 稽核目錄的 rollouts。這些檔案沒有公開(§7)。

## 5. 重現指令

**目錄布局**:兩個子目錄要放回原本的本機布局,並與 `TemporalDiffusionNFT/`、`codex_independent_audit/`、`gcca_experiment/` 同層:
- `overnight/` → `overnight_local_2026-12-13/`;
- `phase2/` → `local_phase2_2026-12-13/`。

**檔案準備**:
- 先解壓:`gzip -dk overnight/results/all_logs_budget2560.json.gz`。
- 公開結果中的 clip id 是假名。需要對回原始 id 時,用私有的 `clip_id_map.json`。

**CPU、純離線**:除了 results/ 內的檔案,還會讀取 `LOCAL_ONLY_MANIFEST.json` 列出的本機輸入(Codex 稽核目錄、gcca manifest、生成音訊)。換機器時,這些輸入要放在同樣的相對位置:

```
# overnight(在 overnight_local_2026-12-13/ 下)
python scripts/e3_reward_correction.py ; python scripts/e4_credit_replay.py ; python scripts/e5_anneal_gate.py
python scripts/e6_reliability_a8.py ; python scripts/e8_trajectory.py ; python scripts/e9_triggers.py ; python scripts/e10_budget_compare.py
python scripts/analyze.py ; python scripts/fig_e1_tail.py ; python scripts/fig_e9.py
# phase2(在 local_phase2_2026-12-13/ 下)
python scripts/r1_analysis.py ; python scripts/m2_muq_analysis.py ; python scripts/p0_posnorm.py ; python scripts/t1_trigger_cv.py
python scripts/r2_offline.py ; python scripts/adam_scaling_check.py ; python scripts/math_phase2.py ; python scripts/w1_ar_correction.py
python scripts/s1_synth.py --grid main --procs 6     # 另有 floor / ref / momentum / smoke;合成實驗
python scripts/s1_analysis.py
python scripts/make_figs.py ; python scripts/make_figs.py --mc ; python scripts/a12_tables.py
```

**需要 GPU 與 RM/MuQ 權重**(筆電 4050 即可;原本由 `runner/runner.py` 依 `queue.json` 排隊執行):

```
python scripts/e1_rm_stress.py [--limit N]          # overnight,E1
python scripts/e2_muq_quality.py                    # overnight,E2
python scripts/r1_rm_transforms.py [--limit N]      # phase2,R1
python scripts/m1_muq_embed.py ; python scripts/m3_muq_transforms.py   # phase2,MuQ 快取 → cache/(私有)
```

**A12 Monte Carlo**(任何 Slurm CPU 叢集;只用標準庫,不需要 NumPy):

```
cd local_phase2_2026-12-13/a12 && mkdir -p logs    # sbatch 的 --output=logs/...;git 不追蹤空目錄,必須先建立
sbatch --array=0-131%16 run_lambda_mc.sbatch ; sbatch --array=0-131%16 run_shared_mc.sbatch
# 等全部任務 COMPLETED(squeue 清空)後再彙整:
python collect.py out ../results/a12_l2.json ; python collect_shared.py out_shared ../results/a12_l2_shared.json
```

**叢集唯讀匯出**(夜間;在叢集上執行):

```
TNFT_REMOTE_RESULTS=<results 目錄> python fetch_all_logs_remote.py
```

**報告**:`PYTHONIOENCODING=utf-8 python scripts/build_report.py <md>`(pandoc + XeLaTeX);Phase II 先執行 `scripts/assemble_report.py`。

## 6. 隱私處理(push 前已檢查)

**全樹掃描**:
- 私有路徑、主機名、使用者帳號、IP、組員姓名、email:0 筆命中。
- 憑證樣式(password/secret/api_key/token/private key/hf_/ghp_):只有兩處文字「publickey,password」,那是 ssh 錯誤訊息裡的驗證方式名稱,不是憑證。
- 獨立稽核也檢查了 PDF 文字層與 metadata、gz 內容、PNG tEXt chunk;並用 3 組 id 來源比對原始 clip id,命中 0(`verification/SYNC_PRIVACY_AUDIT.md`)。

**已處理的項目**:
- 本機絕對路徑:3 個 log 改成 `<WORKSPACE>`、`<PYTHON>`、`<TMP>`。
- 叢集結果路徑:3 個 `fetch_*_remote.py` 改由環境變數 `TNFT_REMOTE_RESULTS` 提供。
- 兩個 cp950 log 轉成 UTF-8。
- **MusicCaps clip id 假名化**:
  - 64 個 id 換成 `mc_` + HMAC-SHA256 前 12 碼,金鑰只在本機;
  - 涉及 4 個檔案、11,820 處;
  - 兩個條件名剛好符合 id 格式,已排除不處理。
- PDF 文字層掃描:0 筆原始 id、0 筆私有字串。

**沒有公開的內容**:音檔、模型權重、`*.npz` / `*.npy` 嵌入、Codex 的 run 日誌副本,以及開發集與驗證池的 id 清單。

**最終保留集**:
- 文件中只有「未讀取 301–600」這類協議敘述。這句話已出現在 repo 的 `notes/temporal_nft_report_2026-12-12.md`。
- 沒有任何保留集內容。

## 7. 尚未同步的項目、原因與位置

雜湊見 `LOCAL_ONLY_MANIFEST.json`。`<WORKSPACE>` 是含有 `final_project` checkout 的資料夾。Codex 在同一台機器上可以直接讀取。

| 項目 | 本機位置 | 原因 |
|---|---|---|
| 假名對照表與金鑰 | `research_private_2026-12-13/clip_id_map.json`、`pseudonym_key.hex` | 公開後即可還原評估切分成員 |
| 未處理的兩個本機 repo(完整 git 歷史) | `overnight_local_2026-12-13/`(8142c4e)、`local_phase2_2026-12-13/`(90080fd) | 含原始 clip id 與本機路徑 |
| MuQ 嵌入快取 | `local_phase2_2026-12-13/cache/*.npz`(3 檔) | 由生成音訊衍生的研究資料;repo 也排除 `*.npz` |
| R1 run 日誌唯讀副本 | `local_phase2_2026-12-13/cache/r1logs/`(4 檔) | Codex 的資料,含叢集設定 |
| 外部輸入(13 檔,逐檔 SHA-256) | `codex_independent_audit/`(rollouts、development_ids、intact_offset_pairs、quality1280 與 validation2560 的 scores、rubric320 與 sunday_live_0408 的 train_log)、`gcca_experiment/data/manifests/`(gradient_eval.json、musiccaps_all.csv) | 不是本研究產物;含 run 資料、叢集路徑或切分 id |
| A12 Slurm `*.out`(264 檔) | `local_phase2_2026-12-13/a12/fetched/logs/` | repo `.gitignore` 排除 `*.out`;內容與已公開的 JSON 相同 |
| 生成音訊(2 個目錄,清單摘要) | `TemporalDiffusionNFT/results/laptop_regen/`(652 檔)、`codex_independent_audit/takeover_2026-12-12/audiobox_local/`(457 檔) | 音檔不公開 |
| 模型權重 | gcca RM head(程式內固定 SHA-256 cd81ecea…)、MuQ-MuLan-large(Hugging Face snapshot 2e01c79…) | 權重不公開 |

## 8. 已知問題與 Codex 已提出的審查意見

以下摘要 Codex 本機未提交文件 `docs/PHASE2_INTEGRATION_2026-12-13.md` 對 Phase II 的審查(12:27 讀取,唯讀)。這些意見會改變上面的優先順序判讀。

**資料隔離**:Phase II 第六節的待辦「gradient_eval 與最終保留集是否不相交」,Codex 已檢查,交集 0,PASS。

**reward_time_weights**:
- 等長、完整 mask 時,只差共同尺度與 epsilon。
- 長度或 mask 不同時,正規化不一致。例:每秒原始分數都是 1,含尾段的樣本得到 0.85,尾段全缺的樣本得到 1.00。
- 四臂比較前,要明確定義整首正規化與 local 定義。

**PNstable**:
- 完整 mask 且共享時間權重時,殘差 < 6e-15。
- 各曲目 temporal mass 不同時,欄和殘差可達 0.595。patch 只拒絕 partial mask,沒有涵蓋這種情況。
- R2 入口也拒絕非 global 正規化。所以只保留為離線候選。

**命題 R1(逐秒共同 offset 不變)**:
- 適用於 A3 與共享 temporal mass 的 A6,實測差 ≤ 3.4e-16。
- 不能推廣到 clip-centered 或 direct-additive:反例的 mixture weight 差 0.678。異質 row mass 也會破壞這個前提。

**隨機來源**:
- RM 反事實轉換使用 Python 鹽化 hash,而且同一 prompt 共用一條 RNG 流。MuQ 轉換使用 CRC32。所以 RM 與 MuQ 看到的隨機刺激不同,兩者的 ensemble 只能算探索性結果。
- 建議往後用穩定的 SHA256,依 prompt、條件、重複切流,讓所有評分器使用同一刺激。

**Codex 的其他重算**:
- A12 表格每格吻合。
- W1′ w* = 0.178267,與格點搜尋吻合。
- 反事實區間已改用 prompt 群集重抽樣;噪音提分與截斷降分仍分得開。
- 觸發器維持 monitor-only;R2 的 608–736 首是外推。

**我這邊的其他限制**:
- 尾段權重的真人聽測沒有做。
- 合成模型沒有真實的長期劣化機制。
- s50 switch 在 1920/2560 是否仍保留增益,需要 checkpoint 音訊,本機無法生成。

## 9. 修正紀錄(獨立驗收 → 修正)

Phase II 的驗收結果:0 嚴重、3 中、7 小、1 風格,全部已在 90080fd 前修正。詳見 `phase2/FAILURE_LOG.md` 11:55 的三列與 `verification/PHASE2_INDEPENDENT_VERIFICATION.md`。

1. **W1′ 漏了前段–尾段交叉項 2wC。**
   - 更正為 w* = (S_b − 4C)/(4(S_t + 36B) − C):用估計的 s² 時是 0.178,修正去均值偏誤(÷0.598)後是 0.277。
   - 原本的 0.30 是錯的。
2. **L1「直接重播在 λ ≈ 0.5 達峰」撤回。**
   - iid G = 4 資料也出現同樣的形狀,是 pooled Pearson 搭配逐組 σ 的人為假象。
3. **R2 的因果措辭改成非因果。**
4. **calib70 的比較基準更正為「相對 A3」。**
   - 相對固定 A6 的平均差是 +0.17 / +0.26,沒有 CI。
5. **「|d| < 0.02」改成檢定力不足。**
   - body×2 實際是 −0.024 / −0.080。
6. **T1 降為定性。**
   - 閉式解忽略了 u ≥ W 的情況,解釋不了控制組在 452–599 觸發。
7. **尾段占比更正。**
   - 只看前 24 秒時是 65% / 91%;縮小 47% / 64% 是尾段權重 0.25 帶來的效果。
8. **R1 的 batch_credit 補了數值測試。**
9. **FAILURE_LOG 的 R2 範圍更正為 0.82–0.93。**
10. **patch 文件的斷掉引用已修正。**
11. **風格修正。**

夜間階段的驗收:數字全部吻合,敘述問題已修正(`overnight/FAILURE_LOG.md` 第 12 項)。
