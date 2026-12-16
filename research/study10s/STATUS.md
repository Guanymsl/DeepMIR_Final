# STATUS:10 秒研究(Track A)與 seed-46 結果(2026-12-16 上午)

**一句話：**不依賴主線 RM 的工作大多已完成;團隊 RM(M3)已到並驗收，但關卡判 NOT_ACCEPTED,所以**還沒有任何正式的 10 秒 checkpoint**,A3 / A1 正式訓練與正式 Best-of-N 都還沒開始。所有數字都是實測;還沒做的標 Pending。

## 已完成
| 項目 | 結果 | 位置 |
|---|---|---|
| 純器樂規則 | filter v2;train_instr 1314、dev_panel_instr 20、dev_screen_instr 78;最終集規則已預先固定，最終集未開啟 | `docs/INSTRUMENTAL_COMPLIANCE.md` |
| 10 秒 A0 Baseline(20 題器樂,k = 0) | PQ 7.510、CE 6.378、CU 7.597、PC 4.436、CLAP unfused 0.434、CLAP HW3 0.261、MuQ 0.178、KL-PaSST 1.448 / 5.157 | `docs/BENCHMARK_10S.md` (b) |
| BoN 候選池(20 題 × 16 首) | 已生成並評估。舊 RM 選擇器(探索):Best-of-16 讓 PQ +0.48 [+0.27, +0.70]、CE +0.88 [+0.50, +1.20],CLAP-m 與 MuQ 不顯著 | `docs/BENCHMARK_10S.md` (d)、`math/bon/` |
| 生成音檔人聲檢查 | 320 首中 PaSST 0 首、CLAP 14 首(4.4%,約等於誤報率);沒有刪除或重生成 | `docs/INSTRUMENTAL_COMPLIANCE.md` §3 |
| M3 驗收(只打分) | **NOT_ACCEPTED**:`1_fields`、`2_compat10` FAIL;ranking / hacking WARN;M3 幾乎不看文字(S3)、會獎勵 4–6 kHz 低通(S5) | `M3_VALIDATION.md` |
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
| **真模型 GPU smoke(controller Phase 20,A3 與 A1 各一個 job)** | **兩個 job 都 FAIL,唯一失敗的是 `resume_parity`;其他 17 項 arm 檢查都通過。**原因已查明：取樣(no-grad forward)逐位元決定，但 backward(以及 A1 的 grad-mode forward)每次執行不完全相同，AdamW 再把接近 0 的梯度差放大成 O(lr) 的步長差。所以兩個獨立、未中斷的 run 在第 4 次更新就已經差到整個移動量的大小(A3:u8 最大差 3.30e−4,移動量 3.18e−4;第 1 次更新只有 `gradient_norm` 不同,0.0113974 對 0.0113940)。原本「差異 ≤ 移動量 1%」的規則對任何兩個獨立 run 都不可能通過，這個 FAIL 不代表 resume 有 bug。**修正版測試(Phase 20c)**改成從同一個中途狀態續跑，並檢查 rollout 欄位逐位元相同、梯度範數相對差 ≤ 1e−2、AdamW step 正確延續、參數差不超過重跑雜訊;正在實作與審查，尚未部署 |
| G = 2…32 生成時間與 VRAM(G-bench) | bundle 已建，CPU 測試 82/82 通過;本機沒有 GPU 結果 |
| 梯度庫(estimator × G × reward 不確定性的真實模型梯度) | controller Phase 21 打包 / 審查中 |
| M3 adapter revision 2(長度規則對齊官方、逐首 encode、子行程打分) | 開發中;本機還沒有它的關卡結果(`RM_INTEGRATION.md`) |
| Studies 1–7(group size、shrinkage、adaptive G、reward 不確定性、參考約束、prompt 取樣) | 第一輪完成;20 題 / splits v2 重跑中。這批檔案含 prompt 層級的統計，要先做隱私整理，**本次沒有公開** |

## Pending(被擋住的)
- **A3 / A1 的 lr 篩選與正式訓練、正式 Best-of-N:**需要主線 RM 通過驗收並凍結。M3 的處理方式需要使用者決定(`M3_VALIDATION.md`)。**目前沒有任何正式的 10 秒 checkpoint。**
- 10 秒 MQAScore(320 首器樂池)、A0 在 dev_screen_instr 78 題上的參照面板、BoN 擴池到 N = 32:待打包(`docs/RESOURCE_BUDGET.md`)。
- 老師指定的三項必測指標：尚未確認(候選:FD-VGGish、KL-PaSST、CLAP HW3,三項都已實作)。
- 最終集開啟前要先完成 instrumental_filter_v3(審查者自編 38 句中 v2 錯 22 句;對現有 train / dev 判定沒有影響)。
- 30 秒 Track B 剩下的 seed-42 項目在等 RTX 5090。

## 本次公開時重跑的單元測試(CPU,公開版程式)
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
