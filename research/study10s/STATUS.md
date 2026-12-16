# STATUS:10 秒研究(Track A)與 seed-46 結果(2026-12-16 下午更新)

**一句話：**M3 已整合進訓練環境(子行程傳輸,與官方環境逐位元相同),Phase 22 正式管線 2026-12-16 03:57Z 上線並已跑到 LR 篩選。**目前沒有任何訓練結果、沒有任何 10 秒 checkpoint。**M3 的預先登記關卡仍是 NOT_ACCEPTED(v1 與 v2),正式訓練依使用者的書面授權進行(`docs/M3_TRAINING_WAIVER_2026-12-16.md`),所有結果都標「M3 (gate NOT_ACCEPTED; licence fields pending)」。所有數字都是實測;還沒做的標 Pending。

## 已完成
| 項目 | 結果 | 位置 |
|---|---|---|
| 純器樂規則 | filter v2;train_instr 1314、dev_panel_instr 20、dev_screen_instr 78;最終集規則已預先固定，最終集未開啟 | `docs/INSTRUMENTAL_COMPLIANCE.md` |
| 10 秒 A0 Baseline(20 題器樂,k = 0) | PQ 7.510、CE 6.378、CU 7.597、PC 4.436、CLAP unfused 0.434、CLAP HW3 0.261、MuQ 0.178、KL-PaSST 1.448 / 5.157 | `docs/BENCHMARK_10S.md` (b) |
| BoN 候選池(20 題 × 16 首) | 已生成並評估。舊 RM 選擇器(探索):Best-of-16 讓 PQ +0.48 [+0.27, +0.70]、CE +0.88 [+0.50, +1.20],CLAP-m 與 MuQ 不顯著 | `docs/BENCHMARK_10S.md` (d)、`math/bon/` |
| 生成音檔人聲檢查 | 320 首中 PaSST 0 首、CLAP 14 首(4.4%,約等於誤報率);沒有刪除或重生成 | `docs/INSTRUMENTAL_COMPLIANCE.md` §3 |
| M3 驗收(只打分,adapter revision 1) | **NOT_ACCEPTED**(v2 結果見 `M3_INTEGRATION.md`,仍 NOT_ACCEPTED):`1_fields`、`2_compat10` FAIL;ranking / hacking WARN;M3 幾乎不看文字(S3)、會獎勵 4–6 kHz 低通(S5) | `M3_VALIDATION.md` |
| M3 當 BoN 選擇器(預先登記主要臂) | R(N) = 0.56 / 0.97 / 1.28 / 1.54(N = 2 / 4 / 8 / 16),R16 在預測帶內 | `math/bon/bon_m3_primary_instr20.json` |
| Reward-hacking 監測規則 | 在任何 M3 訓練結果出現前寫定(文字對齊、Audiobox、頻寬、多樣性) | `docs/REWARD_HACKING_MONITOR_PREREG.md` |
| 評估器 robustness battery | Audiobox 可反駁雜訊與 1 秒循環 exploit,但 PQ / CU 會獎勵截斷;MuQ 不能當 reward-hacking 反證 | `robustness/EVALUATOR_ROBUSTNESS.md` |
| RM adapter 與 8 項驗收 / 凍結 | 介面、MockRM、舊 RM、TeamRM(M3) | `RM_INTEGRATION.md`、`rm/` |
| 10 秒 NFT / DDPO 訓練包裝器 | v2 / v2.1:器樂 prompt、fail-closed lr 篩選規則;mock 端到端 SMOKE PASS | `TRAINING_GUIDE.md`、`train/` |
| DDPO 與 NFT 的理論比較、公平比較規格 | 獨立檢查 PASS | `math/ddpo_vs_nft/` |
| G = 4 advantage 估計器研究 | 結論：維持現行估計器;EB-running 的梯度 ESS +23.1% [22.6, 23.7],但換算成每次更新的進度最多約 +11%,要約 40 對以上的 seed 才量得到 | `math/estimators/RECOMMENDATION.md` |
| Best-of-N 理論與預先登記預測 | 獨立檢查 PASS | `math/bon/` |
| MQAScore 音樂池稽核 | 10 秒正式 MQA 只能用 320 首器樂池 | `docs/MQA_POOL_AUDIT.md` |
| Track B seed 46:DDPO 公平基準 | 「R0A6 勝過 DDPO」不成立(ΔPQ −0.136 [−0.285, +0.017]);CE −0.247 [−0.446, −0.062] | `track_b_s46/DDPO_S46_RESULTS.md` |
| Track B seed 46:MQAScore(描述性) | 13 個對比中 2 個 CI 不含 0(DMA6 − A6、PD3A6 − A6);沒有看到 DDPO 的優勢 | `track_b_s46/mqa_s46_paired.txt`、`../milestone/BENCHMARK.md` §3.8 |

## 進行中
| 項目 | 狀態 |
|---|---|
| **Phase 22 Track A 正式管線**(`PHASE22_PIPELINE.md`) | 03:57Z 部署。前兩個 M3 smoke 只因 launcher 的一個 bug FAIL(`trainer_pin_ok` 沒寫出);phase 22b 修好,04:48Z 部署,重跑的 smoke PASS。**兩張 RTX 5070 Ti 的 LR 篩選約 05:05Z 開始跑**(A3:1e-5 / 4e-5 / 1e-4;A1:1e-4 / 3e-4 / 6e-4),還沒有任何分數或 checkpoint。之後依序:選 lr、u160 面板與評估、fork 到 640、u640 面板與評估 |
| 30 秒 Track B(Temporal) | 繼續在 RTX 5090 上跑,與 Track A 分開 |
| resume 測試(Phase 20c) | 新測試改成從同一中途狀態續跑;v2 smoke PASS(`PHASE22_PIPELINE.md` §4) |
| G = 2…32 生成時間與 VRAM(G-bench) | bundle 已建,CPU 測試 82/82 通過;本機沒有 GPU 結果 |
| 梯度庫(Phase 21) | 打包 / 審查中;依使用者最終指示不阻塞 Phase 22 |
| Studies 1–7 | 第一輪完成;20 題 / splits v2 重跑中。含 prompt 層級統計,要先做隱私整理,**本次沒有公開** |

## M3 整合(新,`M3_INTEGRATION.md`)
- adapter revision 2:逐首 encode、對齊官方長度規則;320 首池上與 revision 1 逐位元相同。
- 訓練環境走子行程:與 M3 環境的 revision 2 逐位元相同(320/320,最大差 0.0);overlay 路線過了 5e-3 容忍度(最大 3.07e-3)但不逐位元,不採用。
- 關卡 v1 → v2:`2_compat10` FAIL → PASS(原因是批次不變性,不是長度拒絕);`1_fields` 仍 FAIL(缺 `licence_weights`、`licence_training_data`,只有 M3 作者能補,見 `docs/TEAMMATE_REQUEST_M3.md`);ranking 0.696 WARN、hacking WARN。**判定 NOT_ACCEPTED。**
- 沒做:TuneJury 預訓練 prompt 的重疊比對;真正的 `train10.py` 訓練結果(只有 smoke)。

## Pending / 卡住的
- **M3 作者回覆兩項授權欄位**(權重授權、訓練資料授權)。若回覆顯示授權不允許此用途,受影響的訓練與結果撤回並記錄。
- **A3 / A1 正式 checkpoint 與正式 Best-of-N:**LR 篩選進行中;結果出來前沒有 checkpoint。
- 10 秒 MQAScore(320 首器樂池)、A0 在 dev_screen_instr 78 題上的參照面板(Phase 22 內已含 k = 0 的 A0 篩選參照)、BoN 擴池到 N = 32:待打包(`docs/RESOURCE_BUDGET.md`);Phase 22 刻意不含 MQAScore。
- 老師指定的三項必測指標:尚未確認(候選:FD-VGGish、KL-PaSST、CLAP HW3)。
- 最終集開啟前要先完成 instrumental_filter_v3(對現有 train / dev 判定沒有影響)。

## 單元測試(上一次公開 9ef00db 時重跑;本次只新增文件,沒有改程式,未重跑)
**132 passed、2 skipped、0 failed**(2026-12-16 上午，在本 commit 的公開版檔案上執行;每個檔案各自一個 Python 行程，不寫 bytecode)。

| 測試檔 | 結果 |
|---|---|
| `code/test_bon10.py`、`code/test_splits10.py`、`code/test_instrumental_filter.py` | 3 + 4 + 3 passed(`test_splits10` 需要 `GCCA_ROOT`) |
| `rm/test_reward_adapter.py` | 17 passed,1 skipped(子行程測試只在 Linux 執行) |
| `rm/test_rm_validation.py` | 9 passed |
| `train/test_train_prep.py` | 14 passed(需要 `TNFT_ROOT`) |
| `math/bon/test_bon_theory.py`、`math/estimators/test_estimators.py` | 24 + 24 passed |
| `eval/test_eval10.py`(unittest) | 12 passed |
| `robustness/test_battery.py`(unittest,`BATTERY_SKIP_MODELS=1`,不載入評估模型) | 22 passed,1 skipped |

- 本機沒有 pytest:pytest 風格的檔案用 `rm/minitest.py` 的規則執行(另補 `monkeypatch`、`approx`、`skipif`)。
- `train/test_train_prep.py` 有一個過時的斷言已更新:M3 到貨前 `TeamRM` 是 stub(`NotImplementedError`);現在沒有 Robust_RM checkout 時會是 `FileNotFoundError`,有 checkout 但沒有 `--rm-freeze` 時是 `SystemExit`。三種情況都代表「不會用未驗收的 RM 訓練」。

## 資源
- 使用者已取消 GPU 分鐘上限(ledger 繼續記帳，只用於報告);controller 期限延到 2026-12-18 10:00(+08),由 Phase 20 部署時寫入(`docs/RESOURCE_BUDGET.md`)。
- 所有 GPU 工作經過單一 controller 排程，新項目都要獨立審查。

## 數字來源
本文件的數字分別出自:`docs/BENCHMARK_10S.md`、`docs/INSTRUMENTAL_COMPLIANCE.md`、`M3_VALIDATION.md`(來源見該檔)、`math/bon/bon_m3_primary_instr20.json`、`math/estimators/RECOMMENDATION.md`、`track_b_s46/`。Phase 20 smoke 的數字出自本機 controller 紀錄 `controller_maintenance_2026-12-14/phase20c_candidate/DESIGN_P20C_RESUME_TEST.md`;G-bench 出自 `controller_maintenance_2026-12-14/phase20b_candidate/BUNDLE_NOTES.md`(controller 檔案含叢集資訊，不公開)。

## 最新 commit
本次公開的 commit sha 以 `git log -1` 為準(上一次公開:9ef00db)。

## 組員現在可以用的
- A0 baseline 數字與 BoN 候選池(`docs/BENCHMARK_10S.md`);評估套件(`EVALUATION_GUIDE.md`);RM 介面與驗收(`RM_INTEGRATION.md`、`M3_INTEGRATION.md`)。
- 預先登記:`docs/PREREG_P22_TRACK_A.md`、`docs/SCREEN_GUARD_PREREG_2026-12-16.md`、`docs/REWARD_HACKING_MONITOR_PREREG.md`。
- 給 M3 作者的問題清單:`docs/TEAMMATE_REQUEST_M3.md`;欄位證據:`docs/M3_FIELDS_EVIDENCE.md`。
