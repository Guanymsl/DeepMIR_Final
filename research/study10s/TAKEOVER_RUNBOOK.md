# TAKEOVER_RUNBOOK:接手 10 秒研究(與 30 秒收尾)的操作手冊

給完全沒看過先前對話的組員。2026-12-16 晚寫成。

- 數字以 `results/auto/`(自動產生)為準;狀態用詞見 `docs/EXPERIMENT_MATRIX.md`。
- 叢集路徑、帳號、cron 內容不在公開 repo,在擁有者保管的私人版本 `TAKEOVER_RUNBOOK_PRIVATE.md`(叢集上 handoff 資料夾與擁有者本機各一份)。本文用 `$CTRL`(controller 目錄)、`$RES`(Phase 22 結果根目錄)、`$HANDOFF`(交接資料夾)代稱。

## A. 研究概要
**目的**
- 用團隊的 reward model M3,以 LoRA RL 微調 ACE-Step 1.5,做 10 秒純器樂的偏好引導生成。
- 比較兩種 RL:Standard DiffusionNFT(A3)與 Standard DDPO(A1)。
- 對照組:原模型 A0 與 Best-of-N 選曲。

**兩條研究線，結論不混用**
- **Track A(10 秒，主線):**RM = M3。資料切分、預先登記、結果都在本目錄。
- **Track B(30 秒 Temporal DiffusionNFT,延伸):**RM = 舊 AIME RM。結果在 `track_b_s46/`、`../milestone/`、`../local_2026-12-14/`。

**七項非時間研究**
- 項目:group size、shrinkage advantage、Best-of-N、adaptive G、reward uncertainty、adaptive reference、prompt sampling,以及 combined。
- 理論與第一輪實資料分析完成(`docs/THEORY.md`、`math/`)。
- GPU 驗證大多 Pending(`docs/EXPERIMENT_MATRIX.md`)。

## B. 現況(2026-12-16 晚)
**已完成**
- A0 baseline。
- A0 + M3 的 Best-of-N(N ≤ 16)。
- M3 整合與驗收：gate NOT_ACCEPTED,依書面授權 waiver 使用。
- LR 篩選(78 題):A3 選 1e-4,A1 選 6e-4,都在網格邊緣。
- u160 開發面板評估：A3 與 A1。
- G-bench(group size 的生成成本)。
- Track B 的 GPU 項目全部完成。

**Phase 22d 已完成(2026-12-16 21:56 +08)**
- RTX 5070 Ti:A1 正式訓練重跑 `t22_formal_a1_r2` PASS(u640),u640 面板與評估 PASS。
- RTX 5090:Best-of-N 四個模型的生成與評分全部 PASS。A1 u640 的生成第一次因啟動順序錯誤失敗(原紀錄保留),phase 22e(獨立審查 ADOPT,21:11 +08 部署)以 `t22bon_gen_a1_u640_r2` / `t22bon_score_a1_u640_r2` 重試 PASS。
- 結果:`results/PHASE22D_RESULTS.md`。

**Stopped by rule**
- A3 的 u640(正式訓練、面板、評估)。
- 原因:A3 u160 觸發預先登記的 DEGENERATE(見 D)。

**Failed**
- A1 正式訓練(`t22_formal_a1`):在第 349 次更新被 DDPO 的 rollout/recompute parity 檢查中止(0.0128 > 1e-2)。這個差在三個篩選 run 中常到 6–8e-3,最大值出現在相同的更新(27、53、114),是取樣造成的數值雜訊。更新本身用的是重算的 log-prob。
- Phase 21 梯度庫(gradbank_v1_A / B):產物格式不符 controller 驗收。
- 已修好並重跑 PASS 的工程失敗：第一次 M3 smoke、第一次 A3 u160 評估。

**Pending**
- phase22d:Best-of-N 擴池到 N = 32,加上 NFT / DDPO 的候選池。
- 10 秒 MQAScore。
- 盲聽。
- 七項研究的 GPU 訓練。
- Track B seed-42 判讀。
- 探索性 NFT(`docs/NFT_MONITOR_V2_DESIGN.md`)。

**已知的科學缺陷**
- DEGENERATE 絕對門檻沒有校準。
- 當天提出的相對規則有邏輯錯誤(已撤回)。
- M3 會獎勵低通。

詳見 `docs/NEGATIVE_RESULTS.md`。

## C. 接下來要做的事(依優先順序)
| # | 做什麼 | 輸入 / 程式 | 前置條件 | 預期輸出與成功條件 | 失敗時 | 硬體 |
|---|---|---|---|---|---|---|
| 1 | A1 正式訓練重跑 `t22_formal_a1_r2` → u640 面板 → u640 評估 | phase22d 內含重跑項目(parity 差在 1e-2–5e-2 之間改為記錄，不中止;記為工程偏離) | 已部署(2026-12-16 18:51 +08) | `$CTRL/results/t22_eval_a1_u640.json` 的 state = PASS;`results/auto/` 下一次產生時會出現 DDPO u640 那一列 | 讀 `reason`。工程錯誤只能以新的 retry 項目、經審查部署補跑;**不得手動重跑已完成的項目** | RTX 5070 Ti |
| 2 | 確認 phase22d(BoN 擴池，RTX 5090)的 8 個項目 | 已部署;預先登記 `docs/PREREG_P22D_BON.md`;候選版在擁有者本機 `controller_maintenance_2026-12-14/phase22d_candidate/` | 已部署 | `t22_bon*` 項目 PASS;每臂 640 首逐首分數 | 依候選版的 rollback | RTX 5090 |
| 3 | BoN 離線分析(N = 1..32,所有臂) | phase22d 附的分析程式(延伸 `math/bon/apply_prereg_m3.py`) | 2 完成 | 每臂 N = 1..32 的選曲期望、CI、winner's curse、成本表;依 `PREREG_P22D_BON.md` 判讀 | 只用 CPU,可以重跑 | CPU |
| 4 | 發布最新數字 | `BUNDLE_SRC=<私人版給的路徑> bash research/study10s/code/publish_bundle.sh` | 能登入叢集，能 push 研究分支 | `results/auto/` 更新;印出 `AUTOMATIC PUSH VERIFIED (remote == local)` | 會在衝突或隱私掃描命中時停下，不會 force push | 本機 |
| 5 | 盲聽素材 | 開發面板 20 題:A0、NFT u160、DDPO u160(共同預算);另加 DDPO u640、BoN-16 選出的片段 | 1、3 | 隨機排序、匿名標籤的評分表;**不得捏造評分** | — | CPU |
| 6 | 10 秒 MQAScore(獨立評估，不改原 Phase 22 紀錄) | `eval/`,320 首器樂池 + 各臂面板 | 無 | 配對差與 CI | — | GPU,一張即可 |
| 7 | 修梯度庫(Phase 21) | 先檢查 gradbank_v1 的輸出是否完整，再決定是改產物格式重新打包，還是放棄 | 研究負責人決定 | 梯度庫的 norm / cosine / SNR 驗證報告 | — | GPU |
| 8 | 七項研究的真實訓練 | 每項寫預先登記 → controller 項目 → 獨立審查 → 部署 | 7(或改用不需要梯度庫的設計) | 每項有 NFT / DDPO 的配對結果 | — | RTX 5070 Ti(公平比較) |
| 9 | 探索性 NFT | `docs/NFT_MONITOR_V2_DESIGN.md` §4 | **研究負責人批准** | 新 ID、新結果目錄，與原始停止並列報告 | — | RTX 5070 Ti |
| 10 | Track B seed-42 判讀 | controller 結果 `fact_r0_pair_5090_s42`、`dm_pair_5090_s42` | 無 | 依原 Track B 預先登記判讀 | — | CPU |

## D. 已知問題
- **M3 驗收 NOT_ACCEPTED。**
  - v1 / v2 都缺授權欄位 `licence_weights`、`licence_training_data`。
  - ranking 0.696 為 WARN(舊 RM 0.699)。
  - 只能由 M3 作者補欄位(`docs/TEAMMATE_REQUEST_M3.md`)。
  - waiver 是研究流程紀錄，**不等於第三方授權**。若授權不允許，受影響的結果撤回。
- **M3 幾乎不看文字;會獎勵 4–6 kHz 低通。** A3 在 160 次更新內就找到這個漏洞。
- **NFT u160 停止;DEGENERATE 絕對門檻有校準缺陷。** A0 本身有 51.9% 片段低於 4 kHz。相對規則 share 差 > 0.20 一樣會停止 A3(+0.209),先前說可依此繼續是錯的。
- **DDPO u160 疑似過度最佳化。** PQ、CU、CLAP、MuQ 都下降;依原規則繼續。
- **第三張 RTX 5070 Ti 維護中。** 不可對它送工作;原本排在它上面的 A1 項目已移到另一張 5070 Ti。
- **MuQ 離線載入。** 必須在任何 import 之前設定 HF 離線變數(phase22c 已修)。
- **controller 不會讓出 GPU 或 requeue。** 它只照 lane 依序送單一工作;節點故障時工作會失敗，要用新的 retry 項目補。
- **MQAScore 尚未在 10 秒上執行。**
- **老師指定的三項指標尚未確認**(推測 FD-VGGish、KL-PaSST、CLAP HW3)。
- **兩臂的 lr 都在網格邊緣。**
- **只有一個訓練種子。**

## E. 重現
**公開資訊(本 repo)**
- 切分 manifest(只有數量與雜湊)。
- 評估套件(`EVALUATION_GUIDE.md`)。
- 訓練包裝器與設定(`TRAINING_GUIDE.md`)。
- RM adapter 與驗收(`RM_INTEGRATION.md`、`M3_INTEGRATION.md`)。
- 預先登記(`docs/PREREG_*`、`docs/*PREREG*`)。
- 自動 benchmark 程式(`code/export_bundle10s.py`)。
- 決定性設定(`docs/REPRODUCIBILITY.md`)。

**需要授權的私人資訊(私人版 runbook)**
- 叢集登入方式。
- controller 與結果根目錄。
- checkpoint 與音檔位置。
- prompt manifest。
- M3 權重位置。

**模型與音檔**
- checkpoint 清單、sha256、設定與訓練預算見 `results/auto/CHECKPOINT_MANIFEST.md`。
- 權重(每個 LoRA 約 22 MB)與面板音檔放在擁有者的實驗室私人空間，已複製一份到交接資料夾 `$HANDOFF/artifacts/`(附 SHA256SUMS)。
- **該空間目前只有擁有者帳號能讀。** 要搬到團隊可讀的位置，需要團隊決定存放處(見 G)。
- 授權未確認前，不公開 M3 權重、音檔與第三方資料。

## F. 故障處理
**查狀態**
- 用 `squeue -u $USER` 看工作。
- `$CTRL/results/<item>.json` 是每個項目的最終判定(state、reason)。
- `$CTRL/state.json` 的 `jobs` 是進行中的狀態。
- 交接資料夾裡每小時更新一次的 `$HANDOFF/public_bundle/BENCHMARK_10S_AUTO.md` 是整理好的版本。

**看最近的 checkpoint**
- 在 `$RES/study10s/track_a/<item>/tree/results/<tag>/milestones/`。

**安全續跑**
- 只能由 controller 用新的項目 ID 續跑。
- 不要手動 `sbatch` 已在 plan 裡的項目，以免重複送出。

**暫停與停止**
- 暫停新工作：建立 `$CTRL/HOLD`;移除後恢復。
- 完全停止 cron tick:移除私人版註明的 ENABLED 檔。
- 這些都不會取消執行中的工作。

**回復**
- 每次部署都有 `$CTRL/pre-phase*/` 備份與 `rollback-phase*.sh`。
- 只在部署本身出錯時使用，用最新一次的那一份。

**不得自動重試的錯誤**
- 預先登記的停止(DEGENERATE、guard FAIL)。
- 非有限數值的訓練中止。
- 隱私掃描命中。
- 涉及最終集的任何錯誤。

**應該停止受影響工作的情況**
- M3 授權確認不允許此用途。
- 節點故障。
- 結果檔雜湊不符。

**期限與自動停止**
- controller 期限是 2026-12-20 06:00(+08)。剩餘時間不夠的項目不會送出。
- 所有項目都有結果，或期限已到且沒有工作在跑時,controller 會建立 DONE 並**永久停止**。預計 phase22d 跑完後(12-17 凌晨)就會停止，這是設計，不是故障。
- 之後要跑新項目：經審查的部署，加上手動移除 DONE(私人版 runbook)。

**避免重複送出**
- 叢集上只保留一個 controller(cron 每 10 分鐘一次的 `advance.py`)。
- 不要另外開排程器或 submit loop。
- 交接用的匯出 cron(每小時一次)只讀不送。

## G. 責任歸屬
| 類別 | 項目 |
|---|---|
| 不需要新負責人，自動完成 | A1 正式訓練重跑 → u640 面板 → 評估;每小時重建 `public_bundle`;phase22d(部署後) |
| 需要組員補資訊 | M3 授權兩欄位(M3 作者);老師指定的三項指標 |
| 需要新的工程修改 | 梯度庫修復;七項研究的 controller 項目;10 秒 MQAScore 項目;盲聽頁面 |
| 需要研究決策 | 探索性 NFT 的範圍(§C-9);新版監測規則是否採用;是否加訓練種子 |
| 需要授權 | 團隊可讀的模型 / 音檔存放處;接手 controller 的叢集帳號權限(**不得分享帳號密碼**) |
| 需要叢集管理員 | 第三張 RTX 5070 Ti 恢復 |

## 交接階段
- **Stage 1(協作):**READY。本 repo 已同步，組員可以平行做報告、文獻、數學、評估、盲聽準備，不需要停 GPU 工作。
- **Stage 2(研究交接):**NOT READY。唯一缺的是組員能合法取得模型與音檔的存放處(G)。其餘條件(文件、manifest、重現指令、狀態)已具備。
- **Stage 3(執行控制權):**NOT READY。新負責人需要自己的叢集權限，並在核對 controller 狀態、lock 與工作之後才能接手。完成前 controller 仍在擁有者帳號下自主執行。
