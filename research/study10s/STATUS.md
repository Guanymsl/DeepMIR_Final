# STATUS:10 秒研究(Track A)與 seed-46 結果(2026-12-16 晚更新)

**一句話：**Track A 的 LR 篩選與 u160 評估已完成。NFT(A3,lr 1e-4)的 M3 增益很大(+0.61),但頻寬明顯下降，觸發預先登記的 DEGENERATE,依原規則 **Stopped by rule**(u640 不跑)。DDPO(A1,lr 6e-4)M3 小幅上升(+0.085)但 PQ / CU / CLAP / MuQ 下降，標 OVEROPT_SUSPECT,依原規則繼續;正式訓練第一次在第 349 次更新被數值檢查(rollout/recompute parity)中止(工程失敗，紀錄保留);經審查的重跑 **u640 PASS**:M3 +0.680、PQ +0.324、CE +0.645,但 CLAP −0.039、MuQ −0.069、多樣性 0.85(放寬的 parity 容忍一次都沒用到)。**Best-of-N(N = 1…32,四個模型)Completed**:A0 Best-of-32 在 M3 / CE / CLAP 仍勝過 DDPO u640 單次生成。詳見 `results/PHASE22D_RESULTS.md`。DEGENERATE 的絕對門檻有校準缺陷(A0 本身 51.9% 片段低於 4 kHz),已列入負面結果;規則不改。M3 關卡仍是 NOT_ACCEPTED,所有結果標「M3 (gate NOT_ACCEPTED; licence fields pending)」。最新數字一律看 `results/auto/BENCHMARK_10S_AUTO.md`(由 controller 結果自動產生);接手看 `TAKEOVER_RUNBOOK.md`。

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
| **LR 篩選(78 題)** | A3:1e-5 / 4e-5 / 1e-4 → ΔM3 +0.009 / +0.116 / +0.572,選 1e-4;A1:1e-4 / 3e-4 / 6e-4 → −0.007 / −0.013 / +0.099,選 6e-4;都在網格邊緣，所有 guard 通過 | `results/auto/BENCHMARK_10S_AUTO.md` |
| **u160 開發面板評估(20 題 × 16 首，配對 A0)** | A3:M3 +0.613 [+0.510, +0.729]、bw30 −1799 Hz、CE +0.43、CU +0.26 → DEGENERATE,Stopped by rule;A1:M3 +0.085 [+0.013, +0.169]、PQ −0.14、CU −0.26、CLAP −0.020、MuQ −0.029 → OVEROPT_SUSPECT,繼續 | `results/track_a/U160_RESULTS.md` |
| **u160 checkpoint 清單** | A3 / A1 各一個(sha256、設定、訓練預算) | `results/auto/CHECKPOINT_MANIFEST.md` |
| G-bench(G = 2…32,RTX 5070 Ti) | 每首 1.51–1.52 s,與 G 無關;峰值 6.53 GiB;依序生成，成本對 G 線性 | `docs/EXPERIMENT_MATRIX.md` |
| Track B seed 46:DDPO 公平基準 | 「R0A6 勝過 DDPO」不成立(ΔPQ −0.136 [−0.285, +0.017]);CE −0.247 [−0.446, −0.062] | `track_b_s46/DDPO_S46_RESULTS.md` |
| Track B seed 46:MQAScore(描述性) | 13 個對比中 2 個 CI 不含 0(DMA6 − A6、PD3A6 − A6);沒有看到 DDPO 的優勢 | `track_b_s46/mqa_s46_paired.txt`、`../milestone/BENCHMARK.md` §3.8 |

## 進行中
| 項目 | 狀態 |
|---|---|
| **A1(DDPO)正式訓練 u160 → u640** | **Completed**(重跑):第一次在第 349 次更新因 parity 0.0128 > 1e-2 中止(Failed,紀錄保留);重跑 `t22_formal_a1_r2`(獨立審查 ADOPT)PASS,逐次 parity 最大 5.5e-3,放寬的容忍範圍 0 次使用。u640 面板與評估 PASS。A3 的 u640 三個項目 Stopped by rule | `results/track_a/A1_U160_U640.md`、`results/PHASE22D_RESULTS.md` §1 |
| **phase22d:BoN 擴池到 N = 32(RTX 5090)** | **Completed**:A0、A3 u160、A1 u160、A1 u640 各 32 首 × 20 題，全部 M3 評分與分析完成。A1 u640 的生成項目第一次因啟動順序錯誤在 0.2 秒失敗(紀錄保留),phase 22e 重試(獨立審查 ADOPT)PASS | `results/bon/BON_RESULTS.md`、`results/PHASE22D_RESULTS.md` §2–5 |
| 30 秒 Track B(Temporal) | 繼續在 RTX 5090 上跑,與 Track A 分開 |
| resume 測試(Phase 20c) | 新測試改成從同一中途狀態續跑;v2 smoke PASS(`PHASE22_PIPELINE.md` §4) |
| 梯度庫(Phase 21) | **Failed**:gradbank_v1_A / B 產物格式不符 controller 驗收;資料是否可用待查(`TAKEOVER_RUNBOOK.md` §C-7) |
| Studies 1–7 | 第一輪完成並公開(隱私整理後，prompt 改匿名編號):`research_ext/`;剩餘工作的做法與指令:`docs/STUDIES_REMAINING_WORK.md` |

## M3 整合(新,`M3_INTEGRATION.md`)
- adapter revision 2:逐首 encode、對齊官方長度規則;320 首池上與 revision 1 逐位元相同。
- 訓練環境走子行程:與 M3 環境的 revision 2 逐位元相同(320/320,最大差 0.0);overlay 路線過了 5e-3 容忍度(最大 3.07e-3)但不逐位元,不採用。
- 關卡 v1 → v2:`2_compat10` FAIL → PASS(原因是批次不變性,不是長度拒絕);`1_fields` 仍 FAIL(缺 `licence_weights`、`licence_training_data`,只有 M3 作者能補,見 `docs/TEAMMATE_REQUEST_M3.md`);ranking 0.696 WARN、hacking WARN。**判定 NOT_ACCEPTED。**
- 沒做:TuneJury 預訓練 prompt 的重疊比對;真正的 `train10.py` 訓練結果(只有 smoke)。

## Pending / 卡住的
- **M3 作者回覆兩項授權欄位**(權重授權、訓練資料授權)。若回覆顯示授權不允許此用途,受影響的訓練與結果撤回並記錄。
- **NFT 後續:**原始 A3 不恢復;探索性實驗與新版監測規則的設計在 `docs/NFT_MONITOR_V2_DESIGN.md`,需研究負責人批准。
- **盲聽、10 秒 MQAScore、七項研究的 GPU 訓練:**Pending(`docs/EXPERIMENT_MATRIX.md`)。
- 10 秒 MQAScore(320 首器樂池)、A0 在 dev_screen_instr 78 題上的參照面板(Phase 22 內已含 k = 0 的 A0 篩選參照):待打包(`docs/RESOURCE_BUDGET.md`);BoN 擴池到 N = 32 由 phase22d 處理;Phase 22 刻意不含 MQAScore。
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
- 使用者已取消 GPU 分鐘上限(ledger 繼續記帳，只用於報告);controller 期限已延到 **2026-12-20 06:00(+08)**(phase22d)。所有項目都有結果、或期限到了且沒有工作在跑時,controller 會自動建立 DONE 並永久停止;之後要跑新項目需經審查的部署並手動重新啟用。
- 所有 GPU 工作經過單一 controller 排程，新項目都要獨立審查。

## 數字來源
本文件的數字分別出自:`docs/BENCHMARK_10S.md`、`docs/INSTRUMENTAL_COMPLIANCE.md`、`M3_VALIDATION.md`(來源見該檔)、`math/bon/bon_m3_primary_instr20.json`、`math/estimators/RECOMMENDATION.md`、`track_b_s46/`。Phase 20 smoke 的數字出自本機 controller 紀錄 `controller_maintenance_2026-12-14/phase20c_candidate/DESIGN_P20C_RESUME_TEST.md`;G-bench 出自 `controller_maintenance_2026-12-14/phase20b_candidate/BUNDLE_NOTES.md`(controller 檔案含叢集資訊，不公開)。

## 最新 commit
本次公開的 commit sha 以 `git log -1` 為準(上一次公開:f084491)。

## 組員現在可以用的
- A0 baseline 數字與 BoN 候選池(`docs/BENCHMARK_10S.md`);評估套件(`EVALUATION_GUIDE.md`);RM 介面與驗收(`RM_INTEGRATION.md`、`M3_INTEGRATION.md`)。
- 預先登記:`docs/PREREG_P22_TRACK_A.md`、`docs/SCREEN_GUARD_PREREG_2026-12-16.md`、`docs/REWARD_HACKING_MONITOR_PREREG.md`。
- 給 M3 作者的問題清單:`docs/TEAMMATE_REQUEST_M3.md`;欄位證據:`docs/M3_FIELDS_EVIDENCE.md`。
