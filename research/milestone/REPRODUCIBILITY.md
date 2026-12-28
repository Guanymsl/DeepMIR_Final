# Reproducibility 與技術附錄

> 這份文件說明公開 repo 裡有什麼、對應哪些方法，以及重現需要什麼。所有路徑都相對於 repo 根目錄(`Guanymsl/DeepMIR_Final`,branch `claude/local-research-20261213`)。標「私有」的東西不在公開 repo:可能含叢集路徑、音檔、權重或 prompt 清單。

## 1. Repository 結構

| 路徑 | 內容 |
|---|---|
| `temporal_nft/` | Temporal DiffusionNFT 程式。`tnft/credit.py` 是時間 credit,`tnft/objective.py` 是 NFT 損失,`tnft/ddpo.py` 是 DDPO,`tnft/reward.py` 與 `reward_noise.py` 是 RM 介面與 reward 擾動,`tnft/generator.py` 是 ACE-Step 介面,`tnft/runtime.py`;另有 `configs/`(pilot、standard_nft、rubric_r1/r2)、`scripts/`、`tests/`,以及說明來源的 `PROVENANCE.md` |
| `scripts/` | 早期 DDPO / temporal DDPO 訓練(`ddpo_train.py`、`ddpo_temporal_train.py`)、credit assignment、評估生成(`gen_eval.py`)、KL 統計 |
| `rm/` | RM 特徵與 Audiobox / CLAP / MERT 特徵擷取 |
| `notes/` | 方法說明(`temporal_nft.md`、`paper_methods.md`、`time_series_reward.md`)、12/11 與 12/12 研究報告(md + pdf)、早期 local credit 報告 |
| `research/local_2026-12-13/` | Claude 12/12–12/13 夜間研究與 Phase II / III:合成實驗、驗證、交接給 Codex |
| `research/local_2026-12-14/` | 12/14–12/15 的大部分工作，包括評估協定、Phase IV、RM robustness(factorial、T3、時間信任域、DDPO s46 預先登記、benchmark 分析)、real gradient D1、fairness panel,以及 controller 維護摘要 |
| `research/local_2026-12-15/` | 12/15 報告(meeting brief、15:00 報告 PDF 與 tex、圖)、資源分配 |
| `research/milestone/` | 本累積報告(README、EXECUTIVE_SUMMARY、RESEARCH_TIMELINE、METHODS、BENCHMARK、NEGATIVE_RESULTS、REPRODUCIBILITY、RESEARCH_MILESTONE、PDF、evidence/) |

每個 `research/local_*` 資料夾都有 `FILE_INDEX.md`(每個檔案的 sha256)和 `LOCAL_ONLY.json`(刻意不公開的檔名清單)。

## 2. 方法 → 實作檔案

| 方法 | 主要實作 | 設定 / 預先登記 |
|---|---|---|
| A1 DDPO | `temporal_nft/tnft/ddpo.py`;早期版本 `scripts/ddpo_train.py` | 公平調參:`research/local_2026-12-14/fairness_panel/`;seed 46:`research/local_2026-12-14/rm_robustness/ddpo_s46/DDPO_S46_PREREG.md` |
| A2 Temporal DDPO | `scripts/ddpo_temporal_train.py` | 見 METHODS.md |
| A3 NFT / A6 temporal NFT | `temporal_nft/tnft/objective.py`、`tnft/credit.py` | `temporal_nft/configs/*.json` |
| R0-body | 在 credit 之前改寫 reward(launcher 包裝，不改訓練檔) | `rm_robustness/FACTORIAL_PREREG.md`;分析程式 `rm_robustness/factorial_analysis/` |
| DMA6 / PDA6(T3) | 降 lr / dual reference 約束(launcher 包裝) | `rm_robustness/update_scale/T3_PREREG.md`、`t3_analysis.py` |
| PD3A6 / M23A6 | 時間信任域包裝(只改懲罰，不改訓練檔)。launcher 程式含叢集路徑，私有 | `rm_robustness/ttr/TTR_PAIR_PREREG.md`、`TTR_M2_METHOD.md`、`ADAM_CONSTRAINT_DYNAMICS.md` |

## 3. 固定的協定
- **生成器:**ACE-Step 1.5 SFT。sampler、步數、CFG 全程固定;只訓練 LoRA。
- **RM:**凍結的逐秒 RM,權重 sha256 `cd81ecea…ecb2a2`(見 `temporal_nft/README.md`)。訓練與評估都不改 RM。
- **評估 prompt:**24 個 development prompt。每臂每 prompt 一首 30 秒音樂;同一家族內用相同生成種子，以 (prompt, generation seed) 配對。
- **保留集:**final 保留集(frozen_candidate_list)從未讀取或使用。
- **硬體(依面板而異，細節見 BENCHMARK.md §1 與 §8):**
  - seed 46 家族全部在 RTX 5070 Ti。
  - seed 42 的 A0 / A3 / A6 量測面板在 RTX 5070 Ti 生成;seed 42 的 DDPO 公平調參面板與 seed 43 / 44 的長訓練面板在 RTX 5090。
  - 同一個 checkpoint 換卡重新生成，逐首 PQ 的標準差約 0.11(最大 0.47),MuQ 有 −0.009 的小偏移。所以只在同卡、同家族的面板內做配對比較。
  - 評估在叢集 CPU 與筆電 RTX 4050。

## 4. 評估器版本

| 指標 | 模型 / 設定 |
|---|---|
| Audiobox Aesthetics PQ / CE / CU / PC | 固定版本的 audiobox-aesthetics,整首(逐窗平均);分窗分析另用 10 秒與 5 秒窗 |
| MuQ-MuLan 文字相似度 | `OpenMuQ/MuQ-MuLan-large`,整首 embedding 對 caption |
| CLAP(sidecar) | `laion/clap-htsat-unfused` revision 8fa0f1c,[10 s, 20 s),float 波形，caption 截 77 token |
| CLAP_center10s_music(叢集) | `laion_clap` HTSAT-base `music_audioset_epoch_15_esc_90.14.pt`,fadtk 前處理(int16 再量化),[10 s, 20 s) |
| FAD / FD | VGGish、MERT(第 12 層，每 10 frame 取 1)、CLAP(fadtk);reference 是 MusicCaps 統計 |
| 多樣性 | 跨 prompt MuQ embedding 的平均兩兩 cosine 距離 |
| 取消淡出 | 最後 1 秒相對主體 $>-10$ dB 的比例 |
| MQAScore | HW3 協定(Qwen3-4B 抽標籤 + Music Flamingo 問答);GPU 評估 job 打包中(Pending) |

## 5. 統計方法
- **主要:**配對 prompt bootstrap,$B=10000$,95% percentile 區間;每個對比用自己的 RNG,種子由 sha256(對比名稱)決定。
- **多樣性:**bootstrap(排除同一 prompt 的配對)加 label-swap 置換檢定。
- **多重比較:**每個家族把「方法 − A0」的檢定一起做 Holm 校正(sign-flip 置換 20000 次)。
- **跨 seed:**DerSimonian–Laird random effects;另在 A12 用純 Python 獨立重算(`rm_robustness/benchmark/meta_pure.py`)。
- **預先登記:**所有預先登記文件都在 `rm_robustness/*PREREG*.md`、`update_scale/T3_PREREG.md`、`ttr/TTR_PAIR_PREREG.md`、`ddpo_s46/DDPO_S46_PREREG.md`。事後的補充分析一律在文件中標註，並附程式雜湊。

## 6. 重現步驟(摘要)
1. **CPU 測試:**`temporal_nft/` 有 27 項 CPU 測試;其中 2 項要先設好 `GCCA_ROOT`。
2. **重算統計:**用 `research/milestone/evidence/` 的匿名 CSV / JSON 可以重算所有統計，不需要 GPU。`benchmark/*.py` 與 `factorial_analysis/*.py` 是對應的分析程式。
3. **重新訓練:**需要私有的 GCCA 生成 / RM 程式與權重、ACE-Step 權重，以及 Slurm 叢集。controller 只有摘要公開(`research/local_2026-12-14/CONTROLLER_MAINTENANCE_2026-12-14.md`),因為程式含主機資訊。

## 7. 狀態清單(2026-12-15 下午)

| 狀態 | 項目 |
|---|---|
| 完成 | 量測(固定狀態偏離)、factorial seed 46(四格)、T3 seed 46、跨 seed 統合、Holm、分窗 / 細窗 Audiobox、試聽包、資源盤點 |
| 執行中 | TTR 配對 PD3A6 / M23A6(約 15:45 結束);A12 的 robust reward estimator、credit 與 Adam 模擬;實驗室 CPU 的 CLAP 2×2 與結尾時頻分析 |
| 已部署、等待 GPU | DDPO seed 46(TTR 結束後自動開始，約 19:30 完成) |
| 準備中 | MQAScore GPU 評估(需獨立審查) |
| 等待 RTX 5090 | factorial seed 42(正式驗收需要);T3 seed 42 依研究優先序讓位 |
| 失敗 / 保留紀錄 | 4 個 controller job(REVIEW);PDA6 匹配失敗;12/14 晚 GPU 閒置約 10 小時 |

## 8. 已知限制與工程問題
- 每個設定只有一個訓練 seed(A6 − A3 例外：有 4 個 seed)。
- 每格 24 個 prompt。
- 不同 seed 家族用不同卡型。
- RM 是被最佳化的 reward,不是獨立證據;人工盲聽尚未收資料。
- KL-PaSST 因缺少合法 reference 而暫停。
- 兩個 factorial job 間的再生成不是逐位元相同(Audiobox 最大差 $1.1\times10^{-3}$)。
