# research/study10s:10 秒研究(2026-12-15 起)

依 12/15 meeting 結論，期末專題的正式生成與訓練改為 10 秒、只用純器樂 prompt(Track A)。正式組別:A0 Baseline、A3 標準 DiffusionNFT、A1 DDPO、Best-of-N(N = 1–16)。30 秒 Temporal DiffusionNFT 延伸研究(Track B)另行收尾，紀錄與結論不混用，成果在 `../local_2026-12-14/`、`../milestone/` 與本目錄的 `track_b_s46/`。

**現況(2026-12-16 晚):**LR 篩選與 u160 評估完成。NFT u160 被預先登記的 DEGENERATE 規則停止;DDPO 正式訓練到 u640 進行中。最新數字在 `results/auto/`,接手看 `TAKEOVER_RUNBOOK.md`。細節見 `STATUS.md`。

## 先讀
| 檔案 | 內容 |
|---|---|
| `TAKEOVER_RUNBOOK.md` | 接手手冊：現況、下一步指令、故障處理、責任歸屬 |
| `results/auto/` | 由 controller 結果自動產生的 benchmark 與 checkpoint 清單 |
| `STATUS.md` | 已完成 / 進行中 / 被擋住的項目，以及本次重跑的測試 |
| `TEAM_HANDOFF.md` | 給組員：現在能用什麼、需要組員提供什麼 |
| `M3_VALIDATION.md` | M3 驗收結果與 NOT_ACCEPTED 的原因 |
| `RM_INTEGRATION.md` | RM 介面、adapter、驗收與凍結、接到訓練器 |
| `TRAINING_GUIDE.md` | A3 / A1 訓練與 lr 篩選 |
| `EVALUATION_GUIDE.md` | 客觀指標與評估指令 |
| `PLAN_10S.md` | 研究計畫(12/15 18:20 版;其中的 GPU 預算上限後來已取消) |

## 資料夾
| 資料夾 | 內容 |
|---|---|
| `docs/` | Baseline 表(`BENCHMARK_10S.md`)、方法、實驗矩陣、理論索引、負面結果、重現方式、資源、器樂規則與合規檢查、MQA 音樂池稽核、reward-hacking 監測規則 |
| `results/` | A0 器樂池的匿名逐首指標、器樂切分的公開 manifest(只有數量與雜湊) |
| `code/` | 切分與種子、10 秒生成、器樂 filter(v2 與 v1)、BoN 精確期望、測試 |
| `eval/` | 評估套件(Audiobox、CLAP、MuQ、KL-PaSST、FD-VGGish、訊號、人聲檢查)、配對統計、測試 |
| `rm/`、`rm_m3/` | RM adapter(含 M3)、8 項驗收、M3 驗收執行程式與欄位檔 |
| `robustness/` | 評估器對音訊反事實的穩健性 battery |
| `train/` | 10 秒訓練包裝器、lr 篩選規則、設定檔、smoke 腳本、測試 |
| `math/bon/` | Best-of-N 理論、預先登記預測、舊 RM 與 M3 選擇器的結果 |
| `math/estimators/` | G = 4 advantage 估計器研究(建議：維持現行估計器) |
| `math/ddpo_vs_nft/` | DDPO 與 DiffusionNFT 的推導、實資料檢查、公平比較規格 |
| `track_b_s46/` | 30 秒 Track B seed 46:DDPO 公平基準、TTR 配對、MQAScore(不得與 10 秒結果混用) |

- 文件裡的檔案位置都以 `research/study10s/` 為起點(例如 `math/bon/`);`../` 開頭的指向 `research/` 底下的其他資料夾。
- 需要的外部資源都用環境變數指定(`TNFT_ROOT`、`GCCA_ROOT`、`ROBUST_RM_REPO`、`ACESTEP_CHECKPOINTS_DIR`、`STUDY10S_MUSICCAPS_ZIP` 等),見各 guide。
- 公開版把凍結最終集的檔名換成佔位名 `frozen_candidate_list`;節點名稱與實驗室路徑已移除。
- `FILE_INDEX.md`:每個檔案的大小與 sha256。
