# research_ext:七個延伸研究(Studies 1–7)

2026-12-15 完成第一輪(**本機 CPU、固定種子、無 GPU**);第 10–11 節(需要團隊新 RM 的部分)在各 RECORD 中標為待做,見 `../docs/STUDIES_REMAINING_WORK.md`。
所有真實資料的數字來自**舊 RM(30 秒 A0/log 資料)或 10 秒 instrumental A0 池**,各 RECORD 內逐項標了來源;**不是 M3 正式訓練結果**。

| Study | 資料夾 | 主題 | 內容 |
|---|---|---|---|
| 1 | `study1_group_size/` | group size G | RECORD(推導)、預先登記、閉式解、G* Monte Carlo、真實 log 的 G 曲線與時間模型 |
| 2 | `study2_shrinkage_advantage/` | shrinkage 與 advantage 估計 | 共用函式庫 `advlib.py`、MC(advantage、gradient)、弱極限幾何、真實池 |
| 3 | `study3_best_of_n/` | Best-of-N | 索引,實體檔案在 `../math/bon/` |
| 4 | `study4_adaptive_group_size/` | adaptive G(固定 rollout 預算) | 配置模擬、取樣停止偏誤(真實 log) |
| 5 | `study5_reward_uncertainty/` | reward 不確定性 | 合成(S5-A/B/C)、舊 RM MC-dropout 真實資料、`data_anon/`(逐列索引,無 id) |
| 6 | `study6_adaptive_reference_constraint/` | 自適應參考約束 | 控制器穩定性、閉環模擬、真實 log 重播 |
| 7 | `study7_prompt_sampling/` | prompt 取樣 | importance weight 模擬、prompt 統計(僅彙總;無 id、無 caption) |

每個資料夾:`RECORD.md`(研究問題、文獻、推導與證明、結果、誠實的否定結果)、`PREDICTIONS_PREREG.md` + `PREREG_HASH.txt`(先於實驗的預測)、程式、`results/`(CSV/JSON/log)、測試。

## 隱私處理(此公開版與本機原版的差異)

- 全文以 `frozen_candidate_list` 取代 frozen holdout 的真實檔名;因此 `PREREG_HASH.txt` 記的是**原始檔**的雜湊,與本目錄中改名後的 `PREDICTIONS_PREREG.md` 不會逐位元吻合(只差這個字串)。
- log 中的本機絕對路徑改為 `<local path removed>`;`advlib.py` 內一個 Gauss-Hermite 權重變數改名為 `wts`(無數值差異)。
- `_private_cache/` 沒有公開:`study5` 的 MC-dropout 快取以逐列索引形式放在 `study5_reward_uncertainty/data_anon/`(列順序對應私有 baseline 表,無 id);`study7` 的 CLAP 文字 embedding 與 k = 8 cluster 標籤(對應 prompt 次序)**僅留本機**。
- 沒有 prompt id、prompt 文字、音訊、權重。

## 能否在 repo 內重跑

- 純模擬與閉式解(Study 1 的 `closed_forms_G.py`、`gstar_mc.py`,Study 2 的 `mc_*.py`,Study 4 的 `alloc_sim.py`,Study 5 的 `s5_synthetic.py`,Study 6 的 `s6_sim.py`、`s6_checks.py`,Study 7 的 `s7_sim.py`、`s7_extra.py`):不需要私有資料,在 `research/study10s/` 內即可跑(函式庫相依 `../math/estimators/estimators.py`)。
- 真實資料部分(`real_pool.py`、`real_G_curve.py`、`s5_real_oldrm.py`、`s7_prompt_data.py` 等)需要私有逐首表與 split 檔(含 prompt id),**不在 repo**;其輸出彙總已放在各 `results/`。`math/data/trainlog_noids.csv` 等無 id 資料在 `../math/data/`。
- 驗證:2026-12-16 在只含 `math/` 與 `research_ext/` 的乾淨副本中重跑 `study1_group_size/closed_forms_G.py`、`study6.../s6_checks.py` 與 Study 1/4/5/6/7 的測試,全數通過(Study 2 的 `test_advlib.py` 只重跑了 `test_suite_invariants` 與隱私測試)。
- 單元測試:`python test_advlib.py`、`test_glib.py`、`test_alloclib.py`、`tests/test_s5.py`、`tests/test_s6.py`、`tests/test_s7.py`;隱私測試在沒有私有表時自動略過。
