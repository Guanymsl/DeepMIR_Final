# M3 資料授權與訓練/評估重疊稽核(2026-12-26,只看本機檔案)

**結論:PARTIAL。** 授權缺口已列清。M3 微調 prompt 與我方 prompt(train 200 / val20 / D100 / test100)**已補比,沒有重疊**(見 2.1,同日在叢集上只比文字、只輸出筆數)。仍缺:TuneJury 預訓練 prompt 的比對(要下載,未核准)與幾項授權。
路徑皆相對於課程資料夾。縮寫:`EV`=deepmir_local_research_wt/research/study10s/docs/M3_FIELDS_EVIDENCE.md;`FJ`=study10s_2026-12-15/rm_m3/team_rm_fields_m3_v2.json;`SM`=robust_rm_m3/repo/study/split_manifest.json;`E4`=expr4_phase3_wt/expr4;`TEX`=expr4_phase3_wt/notes/final_report_20261229/ismir/report_ismir.tex。
EV、FJ 是早期稽核檔(不在指定資料夾,但被盤點報告引用)。授權原文存在標為私有的資料夾,本次未開啟,所以下列授權字串是**轉引 EV**。

## 1. 授權

| 元件 | 在 M3 的角色 | 本機記載 | 出處 | 缺口 |
|---|---|---|---|---|
| MERT-v1-330M | 音訊 encoder(凍結) | cc-by-nc-4.0 | EV:22 | 非商用 |
| LAION-CLAP 權重 | 音訊+文字 encoder(凍結) | cc0-1.0 | EV:23 | - |
| laion_clap 程式 | 載入 CLAP | CC0 1.0 | EV:24 | - |
| roberta-base | CLAP 文字塔 | mit | EV:25 | - |
| bert-base-uncased、bart-base 的 tokenizer/config | 列在 core 下載清單 | **未記載** | robust_rm_m3/repo/study/sources.json:101-135 | 缺 |
| 官方 TuneJury head | 起始權重 | CC BY-NC 4.0 | EV:60-66 | 非商用、需標示 |
| M3 權重與 Robust_RM 程式 | 成品 | **沒有 LICENSE 檔,README 沒寫** | EV:58-59;FJ:8 | 缺,要問提供者 |
| Music Arena | 微調 308/77 對 | cc-by-4.0 | EV:73;FJ:10 | 卡片讀的是 main,未釘版本;部分系統音訊未公開釋出;各生成系統輸出的使用條款未記載 |
| AIME | TuneJury 預訓練 | CC-BY-4.0 | EV:75 | - |
| MusicPrefs | TuneJury 預訓練;M3 測試 | **卡片沒寫授權** | EV:76 | 缺 |
| SongEval | TuneJury 預訓練 | **沒查** | EV:77 | 缺 |
| CMI-Pref | 只做 M3 測試 | cc-by-nc-sa-4.0 | EV:78 | 非商用、相同方式分享 |
| MUSDB18-HQ | 只做 M3 降質測試 | 只有 DOI,**沒寫授權** | robust_rm_m3/repo/robust_rm/musdb_data.py:16 | 缺 |
| MusicCaps | 我方 prompt 來源(非 M3) | CC BY-SA 4.0(我方筆記,非原始卡片) | rm_robustness_2026-12-14/mqa/MQA_EVAL_PLAN.md:141 | 原始卡片未存證 |

- EV:18 整體判定 backbone 為 CC-BY-NC-4.0(取最嚴者);閘門缺 `licence_weights`、`licence_training_data` 兩欄(EV:3-5)。
- from memory, unverified:MUSDB18-HQ 限學術/非商用;MusicPrefs 部分 prompt 取自 MusicCaps 類描述。兩者都需回原始頁面確認。

## 2. M3 訓練/驗證 prompt 與我方清單

| 比對 | 狀態 | 出處 |
|---|---|---|
| M3 微調 prompt vs RL train 200 / val20 / D100 / test100 | **完全相同 0、近似(≥ 0.8)0,最高 0.26**(2.1) | E4/configs/data.yaml:13-17(路徑走環境變數) |
| 同上 vs 早期研究的器樂清單(1314/78/20) | 完全相同 0、正規化相同 0 | EV:42-44;FJ:14 |
| TuneJury 預訓練(約 17.5K 對)prompt vs 任何我方清單 | **未比對**(清單不在本機) | EV:49-54 |

- 第二列是**另一組切分**,不能當成 Expr4 的證據;它也沒做近似重複檢查。
- 歌曲層級:M3 微調音訊是 Music Arena 的模型生成檔(SM:30838 起的 urls),我方參考音訊是 MusicCaps 的 YouTube 片段(E4/results/final_report.md:42-43)。來源不同,但沒做音訊指紋比對;TuneJury 預訓練音訊未檢查。
- 需要的檔案:`$EXPR4_ROOT/data/{train,val,test}.csv`、`$EXPR4_ROOT/ext/data/dev.csv`(含 LOCK;E4/ext/devset.py:12-15),應在跑 Expr4 的叢集/GPU 工作站;另需 TuneJury `data/splits/`(公開庫,要下載,EV:50-52)。
- 拿到後執行(只印筆數):`python -I overlap.py <SM> train=train.csv val20=val.csv test100=test.csv D100=dev.csv`;腳本在本次 session 暫存區 rm_audit/(暫存區可能被清掉)。

### 2.1 補做的比對(2026-12-25T18:01Z)
小寫與空白正規化;數字 = 每組最高的 token Jaccard。所有組合完全相同都是 0,達到 0.8 的也都是 0。`caption` 與 `gen_prompt` 兩欄結果相同。

| 我方 | M3 微調(218) | CMI-Pref(381) | Music Arena 測試(75) | MusicPrefs(101) |
|---|---|---|---|---|
| train 200 | 0.25 | 0.23 | 0.16 | 0.46 |
| val20 | 0.25 | 0.19 | 0.16 | 0.51 |
| D100 | 0.24 | 0.20 | 0.19 | **0.73** |
| test100 | 0.26 | 0.19 | 0.16 | 0.35 |

- D100 有 1 筆與 MusicPrefs 的 prompt 相似度 0.73。MusicPrefs 也在 TuneJury 的預訓練來源裡,所以預訓練的重疊不能排除。
- 我方四組之間 YouTube id 重疊都是 0;文字最高相似度:train–D100 0.75、train–test100 0.57、D100–test100 0.58、其餘 ≤ 0.53。達到 0.8 的是 0 筆。
- 腳本:`rm_overlap.py`。只比文字,沒有比音訊,也沒有讀任何分數。

### 附:M3 資料內部(本次實算,小寫+空白正規化;近似=token Jaccard >= 0.8)

| A(唯一 prompt 數) | B | 完全相同 | 近似(A 中筆數) |
|---|---|---|---|
| train (178) | validation (60) | 20 | 27 |
| train+val (218) | 測試 Music Arena (75) | 5 | 8 |
| train+val (218) | 測試 CMI-Pref (381) | 1 | 1 |
| train+val (218) | 測試 MusicPrefs (101) | 0 | 0(最高 0.33) |

- validation 77 對中有 36 對的 prompt 在 train 出現過;train/val/test 之間音訊 hash 與 group 重疊都是 0(SM 全檔)。所以 M3 的 validation PA 不是「未見 prompt」的成績。
- 對數 308(82+84+142)與 77(21+20+36)與 SM 相符;原字串唯一 prompt 225,與 EV:44 相符。

## 3. 我方清單彼此之間

| 比對 | 影片 id | caption 完全相同 | 近似重複 | 依據 |
|---|---|---|---|---|
| train 200 / val20 / test100 | 不重疊 | 不重疊(去標點後) | **沒查過** | E4/dataset.py:198-199、651-652(assert);E4/results/final_report.md:82;E4/results/VERIFY_FINAL_REPORT.md:20 |
| D100 vs 上三者 | 排除 | 排除 | **沒查過** | E4/ext/devset.py:114-126、140-142、158-170、231-232 |

- 這是**依程式與既有紀錄**的結論;CSV 不在本機,本次沒有重算。D100 沒找到對應的獨立驗證紀錄。
- 計數:200/20/100,320 個唯一 id(E4/results/dataset_statistics.json:5-11);test100 中 36 筆來自 train 側(同檔:33-38)。
- 音訊近似重複(指紋相關 > 0.995,E4/configs/data.yaml)只在 test 挑選迴圈內比(E4/dataset.py:577、612-615、622;門檻 E4/configs/data.yaml:36),train/val 對 test 沒有音訊比對。

## 4. 報告目前的說法

| 說法 | 出處 | 判定 |
|---|---|---|
| M3 = TuneJury head + 凍結 CLAP/MERT,308/77 Music Arena 對微調 | TEX:173 | 支持(SM;FJ:5、11) |
| AIME 0.696 可能偏樂觀,因 TuneJury 訓練來源含 AIME | TEX:173 | 支持「有污染可能」(EV:82-83;FJ:13);是否真重疊沒比對 |
| 閘門 NOT_ACCEPTED,因授權欄位缺 | TEX:173;E4/configs/expr4.yaml:73 | 支持(EV:3-5;FJ:8、10) |
| 200/20/D100/test100 之間沒有共用 YouTube id | TEX:193 | 支持(依第 3 節,程式層級) |
| 36 筆 test prompt 來自訓練側 | TEX:193 | 支持 |
| test100 凍結、從未用於挑選 | TEX:193 | 本次範圍外,未驗 |
| M3 微調 prompt 與我方 prompt 不重疊 | 報告沒寫 | **可以寫**,但只限 M3 的微調資料;TuneJury 預訓練資料沒比過 |
| 各資料集/encoder 授權與非商用限制 | 報告沒寫 | 審查者要求的話需補 |

建議補句(英文):"M3 inherits non-commercial terms from MERT and the TuneJury head (CC BY-NC 4.0); licences of the M3 weights and of part of the pre-training data are unstated. None of the 218 prompts used to fine-tune M3 occurs in our four prompt sets (highest token overlap 0.26); overlap with TuneJury's pre-training prompts was not checked."
