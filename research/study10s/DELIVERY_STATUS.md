# DELIVERY_STATUS:研究成果交接逐項狀態(2026-12-16 22:40 +08)

狀態用詞:
- **已上傳**:檔案本身在本分支(`claude/local-research-20261213`,PR #2),列出路徑。
- **交接包**:不放 GitHub(授權或大小),在團隊交接包裡;交接包已建好並在作者筆電上逐檔驗過 sha256,擁有者經團隊儲存位置分享。**團隊儲存位置還沒決定**,所以組員目前還拿不到，這一點算未完成。
- **只在本機 / 只在叢集**:沒有公開，原因列出。
- **未完成**:還沒做。

清單、manifest 或存放位置不算交付;下表「已上傳」都是實際檔案。

## 1. 研究程式、訓練與評估程式、設定、獨立執行指令

| 項目 | 狀態 | 位置 / 原因 |
|---|---|---|
| Temporal DiffusionNFT 訓練器(含 A8 batch credit、λ 排程、microbatch、診斷腳本與 401 項測試) | 已上傳 | `temporal_nft/`(79 檔);9 個被 pin 的訓練器檔案與 `train10.py` 的 sha256 一致 |
| 上游 DiffusionNFT(Apache-2.0,未修改，只供對照) | 已上傳 | `temporal_nft/third_party/DiffusionNFT/` |
| 10 秒訓練 / 生成 / 評估 / RM adapter / M3 介面 / 穩健性 | 已上傳 | `research/study10s/{train,code,eval,rm,rm_m3,robustness}/` |
| Phase 22 工作邏輯，脫離 controller 獨立執行(篩選 → 選 lr → u160 → 面板 → 評估 → 正式 → Best-of-N,含 `--resume`) | 已上傳 | `research/study10s/pipeline/standalone.py`、指令表 `STANDALONE.md`;測試 79/0 |
| 分析程式(DDPO u640、Best-of-N 報表、自動 benchmark 匯出與發布腳本) | 已上傳 | `research/study10s/analysis/`、`code/export_bundle10s.py`、`code/publish_bundle.sh` |
| controller 的驗收與排程(`advance` / `gates` / `run_job`、部署與審查檔) | 只在本機與叢集 | 依指示不交接 controller;研究程式已可獨立執行 |
| 組員的 GCCA 專案(訓練與生成需要) | 未上傳 | 不是本分支的程式，且含 prompt manifest;`STANDALONE.md` 與 `env/` 寫明要另外取得 |
| 以真實 GPU 從頭重跑獨立流程(160 / 640 次更新) | 未完成 | 只做了靜態、dry run、CPU 與 mock 端到端檢查(筆電 GPU mock smoke PASS) |

## 2. 七項研究：數學推導、證明、模擬、離線分析、圖表

| 項目 | 狀態 | 位置 / 原因 |
|---|---|---|
| Study 1–7 的推導、模擬程式、離線結果與圖(prompt 改為匿名編號) | 已上傳 | `research/study10s/research_ext/`(81 檔)、`math/`、索引 `docs/THEORY.md` |
| 七項研究剩餘工作的實作方法與執行指令(NFT / DDPO 分開) | 已上傳 | `docs/STUDIES_REMAINING_WORK.md` |
| Study 5 的執行紀錄、Study 7 的 CLAP 文字嵌入與分群標籤 | 只在本機 | 與私有 prompt 分割逐列對齊，嵌入由 caption 算出 |
| Phase 21 梯度庫資料 | 未完成 | controller 結果 FAIL,資料還沒檢查 |

## 3. 已完成實驗的 Benchmark、CSV、JSON、統計與負面結果

| 項目 | 狀態 | 位置 |
|---|---|---|
| 10 秒 Track A 自動 benchmark(A0、NFT u160、DDPO u160 / u640、LR 篩選、旗標、項目狀態) | 已上傳 | `results/auto/`(含 SHA256SUMS 與隱私掃描紀錄) |
| DDPO u160 → u640 分析 | 已上傳 | `results/track_a/A1_U160_U640.md/.json`、`results/PHASE22D_RESULTS.md` §1 |
| Best-of-N(四個模型,N = 1…32,全部預先登錄 endpoint) | 已上傳 | `results/bon/`、`results/PHASE22D_RESULTS.md` §2–5 |
| 負面結果與工程失敗(含 DEGENERATE 門檻校準缺陷、u349 parity 中止、BoN 啟動順序錯誤) | 已上傳 | `docs/NEGATIVE_RESULTS.md` |
| 30 秒 Track B 已完成項目的彙總(尚未解讀) | 已上傳 | `research/track_b/` |
| 逐首、以 prompt id 為鍵的原始表 | 只在本機與叢集 | 含 prompt id |

## 4. 10 秒與 30 秒研究值得保留的成果(含先前未發布的分析)

| 項目 | 狀態 | 位置 / 原因 |
|---|---|---|
| 12/13–12/15 的本機研究、報告、評估審查、RM 穩健性、cross-RM 公開特徵、M3 結果 | 已上傳 | `research/local_2026-12-13/`、`local_2026-12-14/`、`local_2026-12-15/`(各有 `FILE_INDEX.md`,標明 30 秒舊 RM / 10 秒 M3) |
| 含 prompt id 的逐首資料、特徵快取(npz)、聽測包、controller 操作紀錄 | 只在本機 | 隱私或屬於操作檔 |
| 叢集上的逐次訓練紀錄與評估報告原檔 | 只在叢集 | 逐次紀錄含 prompt id;彙總已上傳 |

## 5. 模型 checkpoint(含續訓狀態、設定、SHA256、取得方式)

| 項目 | 狀態 | 位置 / 原因 |
|---|---|---|
| 清單:229 個 checkpoint(10 秒 7 個、30 秒 222 個)的設定、sha256、大小、續訓狀態、評估狀態 | 已上傳 | `MODEL_CHECKPOINTS.md` |
| 權重本身(13.6 GB)、76 個續訓狀態 `state.pt`、每個 run 的 manifest / summary / 訓練紀錄 / model card | 交接包 | 不放 GitHub:M3 授權未確認，且檔案大。交接包 `SHA256SUMS` 共 11,809 檔，筆電副本全部重算一致 |
| 其餘 153 個 30 秒 seed 掃描 run 的 `state.pt` | 只在叢集 | 交接包只收最終權重(分級 W) |
| 64 個 40 次更新篩選 / pilot / smoke run | 未收 | 不屬於報告引用的結果 |
| M3 權重、ACE-Step 與各評估模型權重 | 未上傳 | 只在 `env/models.json` 列出版本與 sha256;M3 再散布授權待確認 |

## 6. 資料集、環境、依賴、重現說明

| 項目 | 狀態 | 位置 / 原因 |
|---|---|---|
| 依賴清單(訓練器、M3、評估三個環境)、Python / CUDA / torch 版本、模型版本與 sha256 | 已上傳 | `research/study10s/env/` |
| 資料分割重建方法與雜湊 | 已上傳 | `env/README.md` §3、`results/SPLITS_MANIFEST_instr_v2_public.json`、`SPLITS_MANIFEST_public.json` |
| prompt 文字與 id 對照、凍結測試集 | 不公開 | 隱私與凍結規則;凍結測試集從未開啟 |
| 外部相依 `BS1770_PATH` 的響度模組 | 未上傳 | `env/README.md` 寫明替代方式 |

## 7. 評估與盲聽音檔、生成設定

| 項目 | 狀態 | 位置 / 原因 |
|---|---|---|
| 正式評估音檔 92 組(17.5 GB):10 秒 A0 面板、u160 / u640 面板、Best-of-N 候選池、30 秒評估集 | 交接包 | 每組附 `GENERATION_SETTINGS.json`(seed 規則、設定雜湊;prompt 只用匿名編號) |
| 盲聽包 5 組(0.7 GB,含答案檔，不可給受測者) | 交接包 | 同上 |
| 生成設定的公開說明 | 已上傳 | `STANDALONE.md`、`PHASE22_PIPELINE.md`、`docs/PREREG_P22D_BON.md` |

## Phase 22d 實驗

| 項目 | 狀態 |
|---|---|
| DDPO 正式重跑 u640、面板、全部客觀評估 | Completed(結果已上傳) |
| u160 → u640 的 reward、品質、文字對齊、頻譜、多樣性變化 | Completed(已上傳) |
| 放寬的 parity 容忍是否影響結果 | Completed:一次都沒用到(最大 5.5e-3 < 1e-2) |
| 原始失敗紀錄 | 保留，未覆蓋 |
| Best-of-N 四個模型 N = 1…32:M3、全部客觀指標、頻譜與多樣性、CI、成本、數學預測對照、與 RL 比較 | Completed(已上傳) |
| 叢集每小時自動整理(Best-of-N / u640 分析 + 公開 bundle) | 運作中;推上 GitHub 需手動執行 `code/publish_bundle.sh`(叢集沒有推送憑證) |

## 需要人決定的事

- 團隊儲存位置(交接包 30 GB 要放哪裡、誰可讀)。
- M3 授權欄位(決定權重能否公開、gate 能否改為 ACCEPTED)。
- 教師指定的三項評估指標。
- 30 秒 fork 審查是否納入新版 `credit.py` 雜湊(`temporal_nft` 測試中 1 項已知失敗的原因)。
