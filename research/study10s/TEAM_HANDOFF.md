# TEAM_HANDOFF:給組員的交接(10 秒研究，2026-12-16 下午更新)

**先講結論:**
1. M3 已整合進訓練環境(子行程傳輸,與官方環境逐位元相同),Phase 22 的 Track A 正式管線已上線,**LR 篩選 2026-12-16 約 05:05Z 開始在兩張 5070 Ti 上跑。目前沒有任何訓練結果、沒有 10 秒 checkpoint。**(`PHASE22_PIPELINE.md`、`M3_INTEGRATION.md`)
2. M3 的預先登記關卡 v1、v2 都是 **NOT_ACCEPTED**:`2_compat10` 已修到 PASS;`1_fields` 還缺兩個授權欄位;ranking 0.696 與 hacking 為 WARN;M3 幾乎不看文字、會獎勵 4–6 kHz 低通。
3. 因為使用者指示不等一般工程批准,正式訓練依書面授權(`docs/M3_TRAINING_WAIVER_2026-12-16.md`)用 M3 進行;所有結果都標 "M3 (gate NOT_ACCEPTED; licence fields pending)",reward-hacking 監測規則已在任何訓練結果之前寫定。
4. 10 秒 A0 Baseline 與 Best-of-N 候選池已有實測結果,可直接引用(`docs/BENCHMARK_10S.md`)。
5. 30 秒 seed-46 的 DDPO 公平基準:「R0A6 勝過 DDPO」不成立(`track_b_s46/`)。

## 需要 M3 作者(Robust_RM)提供的事
請看 `docs/TEAMMATE_REQUEST_M3.md`,要點:
| 項目 | 為什麼需要 | 備註 |
|---|---|---|
| M3 權重(`M3_best.pt`)的授權,以及是否可在公開 repo / 報告中再散布分數 | 關卡 `1_fields` 的 `licence_weights` | Robust_RM repo 沒有 LICENSE;M3 由 TuneJury(CC-BY-NC-4.0)初始化 |
| 訓練資料各來源的授權(MusicPrefs 卡片沒寫授權、SongEval 資料未查) | `licence_training_data` | 我們不會自行捏造 |
| (選擇性)TuneJury 預訓練是否含 AIME 測試對或 MusicCaps caption 當 prompt | 澄清 `5_ranking` 的汙染疑慮與 prompt 重疊缺口 | 我們已查 M3 自己的 prompt:0 筆重疊 |

若回覆顯示授權不允許我們的用途,受影響的訓練與結果撤回並記錄。另外還需要使用者確認老師指定的三項必測指標(目前推測 FD-VGGish、KL-PaSST、CLAP HW3)。

## 現在就能用的東西
- **A0 Baseline 數字:**`docs/BENCHMARK_10S.md` 表 (b);逐首匿名數據 `results/A0_instr20_perclip_anonymised.csv`。
- **器樂切分:**數量與 id 雜湊在 `results/SPLITS_MANIFEST_instr_v2_public.json`;有 gcca prompt manifest 的人可以用 `code/instrumental_filter.py` 重建並核對雜湊。
- **評估套件:**`EVALUATION_GUIDE.md`。
- **M3 整合、關卡 v1 / v2 數字、授權欄位證據:**`M3_INTEGRATION.md`、`docs/M3_FIELDS_EVIDENCE.md`。
- **預先登記(訓練結果出來前寫定):**`docs/PREREG_P22_TRACK_A.md`、`docs/SCREEN_GUARD_PREREG_2026-12-16.md`、`docs/REWARD_HACKING_MONITOR_PREREG.md`。
- **RM 介面與驗收:**`RM_INTEGRATION.md`。要接新的 RM,實作 `RewardAdapter`,跑 `rm/rm_validation.py`,通過後凍結。
- **訓練:**`TRAINING_GUIDE.md`(需要 TemporalDiffusionNFT、gcca_experiment、ACE-Step 權重)。
- **理論:**`docs/THEORY.md`(BoN、advantage 估計器、DDPO 對 NFT)。
- **負面結果與撤回的說法:**`docs/NEGATIVE_RESULTS.md`。

## 注意事項
- 10 秒(Track A)與 30 秒(Track B)的數字不能混用;排名只在同一張卡、同一個 seed 內比較。
- 舊 AIME RM 只當參考，不能當獨立證據。主線 RM 只作訓練目標與 BoN 選擇器。
- 凍結的最終測試集(第 301–600 項)從未開啟;程式會拒絕讀取。公開版程式用佔位名 `frozen_candidate_list`,所以 `code/instrumental_filter.py` 的雜湊和部署版不同(判斷邏輯相同);公開版 `train/train10.py` 兩個雜湊都接受。
- 公開資料只有彙總與匿名逐首表;prompt、caption、id、音檔、權重都不在 repo 裡。

## 本次沒有公開、留在本機的
- 私有結果與資料(含 id 的逐首表、M3 原始輸出、prompt manifest、音檔)。
- Studies 1–7 的紀錄(含 prompt 層級統計，待隱私整理)。
- 估計器研究用的大型匯出檔(`math/data/`,約 30 MB);`math/estimators/` 的程式需要它才能重跑實資料部分。
- controller 的部署 bundle、叢集與本機啟動腳本、執行 log。
